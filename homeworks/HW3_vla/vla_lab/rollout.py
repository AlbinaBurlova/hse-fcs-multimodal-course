"""Closed-loop rollouts of SmolVLA in LIBERO with full control over the flow sampler."""

from __future__ import annotations

import copy
import math
from numbers import Integral
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

from .env import bowl_on_plate, make_env, reset_to, task_instruction
from .policy import ACTION_DIM, VLA, ablate

# schedule(num_steps, batch_size, progress, generator) -> (B,) long tensor of step indices
Schedule = Callable[..., torch.Tensor]
ROLLOUT_NOISE_PROTOCOL = "separate_initial_exploration_v1"


@dataclass
class ChunkRecord:
    """What the policy saw and did at one re-planning point (kept only if keep_obs=True)."""

    t: int  # env step at which the chunk was sampled
    obs: dict | None  # raw LiberoEnv observation (uint8 images), for offline work and fine-tuning
    chunk_norm: np.ndarray  # (H, 7) normalized chunk as sampled
    executed_norm: np.ndarray  # (n_exec, 7) normalized actions actually sent to the env
    noise_step: int  # -1 = no exploration noise
    log_prob: float  # 0 when noise_step == -1


@dataclass
class Episode:
    task_id: int
    init_state_id: int
    instruction: str
    seed: int
    success: bool
    steps: int
    seconds: float
    policy_seconds: float
    n_chunks: int
    actions: np.ndarray  # (T, 7) env actions
    eef: np.ndarray  # (T + 1, 3) end-effector positions
    outcome: dict = field(default_factory=dict)  # bowl_on_plate() at the end
    frames: list = field(default_factory=list)  # agentview frames (model orientation) if recorded
    chunks: list = field(default_factory=list)  # ChunkRecord list if keep_obs
    reached: dict = field(default_factory=dict)  # bowl predicates reached at least once before termination

    def summary(self) -> dict:
        return {
            "task_id": self.task_id,
            "init_state_id": self.init_state_id,
            "seed": self.seed,
            "success": self.success,
            "steps": self.steps,
            "seconds": round(self.seconds, 2),
            "policy_seconds": round(self.policy_seconds, 2),
            "n_chunks": self.n_chunks,
            **{f"on_plate_{k}": v for k, v in self.outcome.items()},
            **{f"reached_{k}": v for k, v in self.reached.items()},
        }


def _frame(obs) -> np.ndarray:
    # LiberoEnv returns upside-down images; flip so that videos look natural (as the model sees them).
    return np.ascontiguousarray(obs["pixels"]["image"][::-1, ::-1])


def run_episode(
    vla: VLA,
    task_id: int,
    init_state_id: int = 0,
    *,
    env=None,
    instruction: str | None = None,
    num_steps: int = 10,
    n_action_steps: int = 10,
    schedule: Schedule | None = None,
    sigma: float = 0.0,
    step_fn=None,
    log_prob_fn=None,
    drop: str | None = None,
    seed: int = 0,
    max_steps: int | None = None,
    record_video: bool = False,
    keep_obs: bool = False,
    batch_hook: Callable[[dict], dict] | None = None,
) -> Episode:
    """Run one episode.

    * ``instruction`` overrides the task's own text (paraphrases, counterfactuals);
    * ``schedule`` + ``sigma`` + ``step_fn`` / ``log_prob_fn`` add exploration noise at one flow step
      per chunk (Part 4); without them the only randomness is the initial flow noise, seeded by ``seed``;
    * ``drop`` hides a modality (Part 2), ``batch_hook`` lets you edit the policy batch freely
      (for example, perturb images).
    """
    for name, value in (("num_steps", num_steps), ("n_action_steps", n_action_steps)):
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if n_action_steps > vla.chunk_size:
        raise ValueError(f"n_action_steps must not exceed chunk_size={vla.chunk_size}")
    if max_steps is not None and (not isinstance(max_steps, Integral) or isinstance(max_steps, bool) or max_steps < 1):
        raise ValueError("max_steps must be a positive integer or None")
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")
    if sigma > 0 and (schedule is None or step_fn is None or log_prob_fn is None):
        raise ValueError("sigma > 0 requires schedule, step_fn and log_prob_fn")
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if instruction is None:
        instruction = task_instruction(task_id)
    own_env = env is None
    if own_env:
        env = make_env(task_id)
    try:
        max_steps = env._max_episode_steps if max_steps is None else max_steps
        # Separate RNG streams pair initial flow noise across strategies without coupling it to exploration.
        gen = torch.Generator(device=vla.device).manual_seed(int(seed))
        exploration_gen = torch.Generator(device=vla.device).manual_seed(int(seed) ^ 0x5A17C9E3)
        cpu_gen = torch.Generator().manual_seed(int(seed) ^ 0x3CB40F29)
        t_start = time.perf_counter()
        obs, _ = reset_to(env, init_state_id, seed=int(seed))
        queue: list[np.ndarray] = []
        actions, eef, frames, chunks = [], [obs["robot_state"]["eef"]["pos"].copy()], [], []
        policy_time, n_chunks, success = 0.0, 0, False
        max_chunks = int(np.ceil(max_steps / n_action_steps))
        outcome = bowl_on_plate(env)
        reached = dict(outcome)

        for t in range(max_steps):
            if record_video:
                frames.append(_frame(obs))
            if not queue:
                t0 = time.perf_counter()
                batch = vla.make_batch(obs, instruction)
                batch = ablate(batch, drop)
                if batch_hook is not None:
                    batch = batch_hook(batch)
                k = None
                if sigma > 0:
                    k = schedule(num_steps, 1, n_chunks / max_chunks, cpu_gen)
                sample = vla.sample_chunk(
                    batch,
                    num_steps,
                    noise_step=k,
                    sigma=sigma,
                    n_exec=n_action_steps,
                    step_fn=step_fn,
                    log_prob_fn=log_prob_fn,
                    generator=gen,
                    exploration_generator=exploration_gen,
                )
                chunk_norm = sample.actions[:, :, :ACTION_DIM]
                chunk_env = vla.unnormalize(chunk_norm)[0]
                if not np.isfinite(chunk_env).all():
                    raise ValueError("Policy produced NaN/Inf actions. Check the sampler and training loss before running the simulator.")
                if vla.device.type == "cuda":
                    torch.cuda.synchronize()
                policy_time += time.perf_counter() - t0
                queue = list(chunk_env[:n_action_steps])
                if keep_obs:
                    cn = chunk_norm[0].float().cpu().numpy()
                    chunks.append(
                        ChunkRecord(
                            t=t,
                            obs=copy.deepcopy(obs),
                            chunk_norm=cn,
                            executed_norm=cn[:n_action_steps],
                            noise_step=int(sample.noise_step[0]),
                            log_prob=float(sample.log_prob[0]) if sample.log_prob is not None else 0.0,
                        )
                    )
                n_chunks += 1
            action = queue.pop(0)
            obs, _, terminated, truncated, info = env.step(action)
            actions.append(action)
            eef.append(obs["robot_state"]["eef"]["pos"].copy())
            # Check every step: an instructed bowl may briefly reach the plate and later move away.
            outcome = bowl_on_plate(env)
            reached = {name: reached[name] or value for name, value in outcome.items()}
            success = success or bool(info.get("is_success", False))
            if terminated or truncated:
                break

        if record_video:
            frames.append(_frame(obs))
        if keep_obs:
            last = chunks[-1]
            last.executed_norm = last.executed_norm[: len(actions) - last.t]
        return Episode(
            task_id=task_id,
            init_state_id=init_state_id,
            instruction=instruction,
            seed=int(seed),
            success=success,
            steps=len(actions),
            seconds=time.perf_counter() - t_start,
            policy_seconds=policy_time,
            n_chunks=n_chunks,
            actions=np.asarray(actions, dtype=np.float32),
            eef=np.asarray(eef, dtype=np.float32),
            outcome=outcome,
            frames=frames,
            chunks=chunks,
            reached=reached,
        )
    finally:
        if own_env:
            env.close()



def evaluate(
    vla: VLA,
    task_ids,
    init_state_ids,
    *,
    seeds=(0,),
    verbose: bool = True,
    **kwargs,
) -> list[Episode]:
    """Run every (task, init state, seed) combination, reusing one env per task."""
    episodes = []
    for task_id in task_ids:
        env = make_env(task_id)
        try:
            for init_id in init_state_ids:
                for seed in seeds:
                    ep = run_episode(vla, task_id, init_id, env=env, seed=seed, **kwargs)
                    episodes.append(ep)
                    if verbose:
                        print(
                            f"task {task_id} init {init_id:2d} seed {seed}: "
                            f"{'SUCCESS' if ep.success else 'fail   '} {ep.steps:3d} steps, {ep.seconds:5.1f}s"
                        )
        finally:
            env.close()
    return episodes


def to_frame(episodes: list[Episode], **extra):
    """Episodes -> pandas DataFrame (one row per episode), with extra constant columns."""
    import pandas as pd

    df = pd.DataFrame([ep.summary() for ep in episodes])
    for k, v in extra.items():
        df[k] = v
    return df
