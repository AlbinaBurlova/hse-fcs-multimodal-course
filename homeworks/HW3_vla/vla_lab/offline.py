"""Versioned, pickle-free episode packs for reproducible notebook resume.

Version 2 preserves measured episode metadata, trajectories and chunk transitions.
Legacy observation-only packs remain readable; missing measurements are marked
unknown instead of being reported as zero seconds, zero motion or no exploration.
"""

from __future__ import annotations

import json
import os
import warnings
import tempfile
from pathlib import Path

import numpy as np

from .rollout import ChunkRecord, Episode

_STATE_KEYS = {
    "eef_pos": ("eef", "pos"),
    "eef_quat": ("eef", "quat"),
    "eef_mat": ("eef", "mat"),
    "gripper_qpos": ("gripper", "qpos"),
    "gripper_qvel": ("gripper", "qvel"),
    "joints_pos": ("joints", "pos"),
    "joints_vel": ("joints", "vel"),
}


def save_pack(episodes: list[Episode], path: str | Path) -> Path:
    """Store keep_obs=True episodes without losing timings, outcomes or executed commands.

    Version 2 uses numeric arrays and JSON strings only; loading never enables pickle.
    """
    rows = [(i, c) for i, ep in enumerate(episodes) for c in ep.chunks]
    if not rows:
        raise ValueError("episodes have no chunk records: run them with keep_obs=True")
    n_exec = np.asarray([len(c.executed_norm) for _, c in rows], dtype=np.int64)
    arr = {
        "format_version": np.asarray(2, dtype=np.int64),
        "img_scene": np.stack([c.obs["pixels"]["image"] for _, c in rows]),
        "img_wrist": np.stack([c.obs["pixels"]["image2"] for _, c in rows]),
        "chunk_norm": np.stack([c.chunk_norm for _, c in rows]).astype(np.float32),
        "n_exec": n_exec,
        "executed_norm": np.concatenate([np.asarray(c.executed_norm, dtype=np.float32) for _, c in rows], axis=0),
        "executed_offsets": np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(n_exec)]),
        # -2 is a storage sentinel for metadata absent in a legacy observation pack.
        "noise_step": np.asarray([-2 if c.noise_step is None else c.noise_step for _, c in rows], dtype=np.int64),
        "log_prob": np.asarray([c.log_prob for _, c in rows], dtype=np.float64),
        "t": np.array([c.t for _, c in rows]),
        "episode": np.array([i for i, _ in rows]),
        "ep_task_id": np.array([ep.task_id for ep in episodes]),
        "ep_init_state_id": np.array([ep.init_state_id for ep in episodes]),
        "ep_seed": np.array([ep.seed for ep in episodes]),
        "ep_success": np.array([ep.success for ep in episodes]),
        "ep_steps": np.array([ep.steps for ep in episodes]),
        "ep_instruction": np.array([ep.instruction for ep in episodes]),
        "ep_seconds": np.asarray([ep.seconds for ep in episodes], dtype=np.float64),
        "ep_policy_seconds": np.asarray([ep.policy_seconds for ep in episodes], dtype=np.float64),
        "ep_n_chunks": np.asarray([ep.n_chunks for ep in episodes], dtype=np.int64),
        "ep_outcome": np.asarray([json.dumps(ep.outcome, sort_keys=True, default=lambda value: value.item()) for ep in episodes]),
        "ep_reached": np.asarray([json.dumps(ep.reached, sort_keys=True, default=lambda value: value.item()) for ep in episodes]),
    }
    for i, episode in enumerate(episodes):
        arr[f"ep_{i}_actions"] = np.asarray(episode.actions, dtype=np.float32)
        arr[f"ep_{i}_eef"] = np.asarray(episode.eef, dtype=np.float32)
        arr[f"ep_{i}_frames"] = (np.stack(episode.frames).astype(np.uint8) if episode.frames
                                  else np.empty((0,), dtype=np.uint8))
    for name, (a, b) in _STATE_KEYS.items():
        arr[name] = np.stack([np.asarray(c.obs["robot_state"][a][b]) for _, c in rows])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".tmp", delete=False) as handle:
            pending = Path(handle.name)
            # A binary handle avoids NumPy silently appending .npz to the temporary path.
            np.savez_compressed(handle, **arr)
            handle.flush()
            os.fsync(handle.fileno())
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
    return path


def load_pack(path: str | Path) -> list[Episode]:
    """Load measured episodes, or legacy observations with explicitly unknown metadata.

    In a legacy pack, ``noise_step=None`` and ``log_prob=nan`` mean "not recorded";
    they must not be interpreted as a deterministic transition. Actions/end-effector
    trajectories are NaN arrays of the expected lengths when no trace was stored.
    """
    # NPZ decompresses an entire array on every access. Read each camera stream once per pack.
    with np.load(path, allow_pickle=False) as archive:
        z = {key: archive[key] for key in archive.files}
    version = int(z.get("format_version", 1))
    if version not in (1, 2):
        raise ValueError(f"Unsupported episode pack version {version}")
    if version == 1:
        warnings.warn("Legacy observation pack: timings, trajectories, bowl outcomes and exploration metadata were not recorded; missing measurements are unknown.",
                      RuntimeWarning, stacklevel=2)
    else:
        required = {"executed_norm", "executed_offsets", "noise_step", "log_prob", "ep_seconds",
                    "ep_policy_seconds", "ep_n_chunks", "ep_outcome", "ep_reached"}
        required.update(f"ep_{i}_{field}" for i in range(len(z["ep_task_id"])) for field in ("actions", "eef", "frames"))
        missing = required.difference(z)
        if missing:
            raise ValueError(f"Incomplete version-2 episode pack; missing arrays: {sorted(missing)}")
    episodes = []
    for i in range(len(z["ep_task_id"])):
        idx = np.flatnonzero(z["episode"] == i)
        chunks = []
        for j in idx:
            state: dict = {"eef": {}, "gripper": {}, "joints": {}}
            for name, (a, b) in _STATE_KEYS.items():
                state[a][b] = z[name][j]
            obs = {"pixels": {"image": z["img_scene"][j], "image2": z["img_wrist"][j]}, "robot_state": state}
            cn = z["chunk_norm"][j]
            if version == 2:
                start, end = z["executed_offsets"][j : j + 2]
                executed = z["executed_norm"][int(start) : int(end)]
                if len(executed) != int(z["n_exec"][j]):
                    raise ValueError("Inconsistent executed-command offsets in episode pack")
                k = int(z["noise_step"][j])
                noise_step = None if k == -2 else k
                log_prob = float(z["log_prob"][j])
            else:
                # Original packs stored the sampled chunk and the number of its executed prefix actions.
                executed = cn[: int(z["n_exec"][j])]
                noise_step, log_prob = None, float("nan")
            chunks.append(ChunkRecord(t=int(z["t"][j]), obs=obs, chunk_norm=cn, executed_norm=executed,
                                      noise_step=noise_step, log_prob=log_prob))
        steps = int(z["ep_steps"][i])
        episodes.append(Episode(
            task_id=int(z["ep_task_id"][i]), init_state_id=int(z["ep_init_state_id"][i]), instruction=str(z["ep_instruction"][i]),
            seed=int(z["ep_seed"][i]), success=bool(z["ep_success"][i]), steps=steps,
            seconds=float(z["ep_seconds"][i]) if version == 2 else float("nan"),
            policy_seconds=float(z["ep_policy_seconds"][i]) if version == 2 else float("nan"),
            n_chunks=int(z["ep_n_chunks"][i]) if version == 2 else len(chunks),
            actions=z[f"ep_{i}_actions"] if version == 2 else np.full((steps, 7), np.nan, np.float32),
            eef=z[f"ep_{i}_eef"] if version == 2 else np.full((steps + 1, 3), np.nan, np.float32),
            outcome=json.loads(str(z["ep_outcome"][i])) if version == 2 else {},
            reached=json.loads(str(z["ep_reached"][i])) if version == 2 else {},
            frames=[frame for frame in z[f"ep_{i}_frames"]] if version == 2 else [],
            chunks=chunks,
        ))
    return episodes
