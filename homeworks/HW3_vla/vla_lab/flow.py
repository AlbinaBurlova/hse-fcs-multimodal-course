"""Flow-matching integration with optional exploration noise at one step.

Conventions follow LeRobot / openpi (see lerobot/policies/common/flow_matching.py):

* t = 1 is pure Gaussian noise, t = 0 is the action chunk;
* x_t = t * noise + (1 - t) * action, the model predicts the velocity v = noise - action;
* forward Euler with dt = -1 / K: x <- x + dt * v.

Step index k = 0 is the first step (at t = 1, right next to the noise, "early"),
k = K - 1 is the last one (next to the final action, "late").

The stochastic step and its log-probability are written by students (Part 3) and
passed in as ``step_fn`` / ``log_prob_fn``; this module only wires them into the loop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from typing import Callable

import torch
from torch import Tensor

VelocityFn = Callable[[Tensor, float], Tensor]
# step_fn(x_t, v_t, dt, sigma, noise_mask, generator) -> (x_next, mean)
StepFn = Callable[..., tuple[Tensor, Tensor]]
# log_prob_fn(x, mean, sigma, mask) -> (B,)
LogProbFn = Callable[..., Tensor]


@dataclass
class FlowSample:
    """Result of one flow integration for a batch of B chunks of shape (H, D)."""

    actions: Tensor  # (B, H, D), x at t = 0
    noise_step: Tensor  # (B,) long, -1 where no exploration noise was injected
    x_before: Tensor | None = None  # (B, H, D) x_k right before the stochastic step
    x_after: Tensor | None = None  # (B, H, D) x_{k+1} sampled by the stochastic step
    mean: Tensor | None = None  # (B, H, D) mean of the stochastic transition
    log_prob: Tensor | None = None  # (B,) log N(x_after; mean, sigma^2) over noise_mask
    sigma: float = 0.0
    trajectory: list[Tensor] | None = None  # K + 1 tensors: x_1 (noise), x after step 0, ..., x_0


def euler_step(x_t: Tensor, v_t: Tensor, dt: float) -> Tensor:
    """Deterministic forward-Euler step."""
    return x_t + dt * v_t


def as_step_tensor(noise_step: int | Tensor | None, batch_size: int, device) -> Tensor:
    """Normalise ``noise_step`` (None, int or (B,) tensor) to a (B,) long tensor, -1 = no noise."""
    if noise_step is None:
        return torch.full((batch_size,), -1, dtype=torch.long, device=device)
    if isinstance(noise_step, bool):
        raise ValueError("noise_step must contain integer step indices, not booleans")
    if isinstance(noise_step, Integral):
        return torch.full((batch_size,), int(noise_step), dtype=torch.long, device=device)
    noise_step = torch.as_tensor(noise_step, device=device).reshape(-1)
    if noise_step.is_floating_point() or noise_step.is_complex() or noise_step.dtype == torch.bool:
        raise ValueError("noise_step must contain integer step indices")
    noise_step = noise_step.long()
    if noise_step.numel() == 1:
        noise_step = noise_step.expand(batch_size)
    if noise_step.shape[0] != batch_size:
        raise ValueError(f"noise_step has {noise_step.shape[0]} entries for a batch of {batch_size}")
    return noise_step


def integrate(
    velocity_fn: VelocityFn,
    noise: Tensor,
    num_steps: int,
    *,
    noise_step: int | Tensor | None = None,
    sigma: float = 0.0,
    noise_mask: Tensor | None = None,
    step_fn: StepFn | None = None,
    log_prob_fn: LogProbFn | None = None,
    generator: torch.Generator | None = None,
    record_trajectory: bool = False,
) -> FlowSample:
    """Integrate the flow from noise (t = 1) to actions (t = 0) in ``num_steps`` Euler steps.

    If ``sigma > 0`` and ``noise_step`` is given, the step with that index (per batch element)
    is replaced by ``step_fn`` (a Gaussian transition), and ``log_prob_fn`` scores the sample.
    ``noise_mask`` (broadcastable to ``noise``) marks the coordinates that receive noise and
    count in the log-probability, e.g. only the 7 real action dims of a chunk padded to 32.
    """
    if isinstance(num_steps, bool) or not isinstance(num_steps, Integral) or num_steps < 1:
        raise ValueError("num_steps must be a positive integer")
    if not torch.is_tensor(noise) or noise.ndim != 3 or min(noise.shape) < 1 or not noise.is_floating_point():
        raise ValueError("noise must be a floating-point tensor of shape (B, H, D) with nonempty dimensions")
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")
    bsize = noise.shape[0]
    steps = as_step_tensor(noise_step if sigma > 0 else None, bsize, noise.device)
    stochastic = bool((steps >= 0).any())
    if stochastic and (step_fn is None or log_prob_fn is None):
        raise ValueError("sigma > 0 needs step_fn and log_prob_fn (you write them in Part 3).")
    if bool(((steps < -1) | (steps >= num_steps)).any()):
        raise ValueError(f"noise_step must be in [0, {num_steps - 1}] or -1, got {steps.tolist()}")
    if noise_mask is None:
        noise_mask = torch.ones_like(noise, dtype=torch.bool)
    if noise_mask.dtype != torch.bool or noise_mask.device != noise.device:
        raise ValueError("noise_mask must be boolean and on the same device as noise")
    noise_mask = noise_mask.expand_as(noise)

    dt = -1.0 / num_steps
    x = noise
    traj = [x] if record_trajectory else None
    x_before = torch.zeros_like(noise) if stochastic else None
    x_after = torch.zeros_like(noise) if stochastic else None
    mean_k = torch.zeros_like(noise) if stochastic else None

    for k in range(num_steps):
        t = 1.0 + k * dt
        v = velocity_fn(x, t)
        if v.shape != x.shape:
            raise ValueError(f"velocity_fn returned shape {tuple(v.shape)}, expected {tuple(x.shape)}")
        x_det = euler_step(x, v, dt)
        hit = steps == k
        if bool(hit.any()):
            x_sto, mean = step_fn(x, v, dt, sigma, noise_mask, generator)
            if x_sto.shape != x.shape or mean.shape != x.shape:
                raise ValueError("step_fn must return (x_next, mean), both with the same shape as x")
            sel = hit.view(-1, *([1] * (x.ndim - 1)))
            x_before = torch.where(sel, x, x_before)
            x_after = torch.where(sel, x_sto, x_after)
            mean_k = torch.where(sel, mean, mean_k)
            x = torch.where(sel, x_sto, x_det)
        else:
            x = x_det
        if record_trajectory:
            traj.append(x)

    log_prob = None
    if stochastic:
        log_prob = log_prob_fn(x_after, mean_k, sigma, noise_mask)
        if log_prob.shape != (bsize,):
            raise ValueError(f"log_prob_fn must return shape ({bsize},), got {tuple(log_prob.shape)}")
        log_prob = torch.where(steps >= 0, log_prob, torch.zeros_like(log_prob))
    if not bool(torch.isfinite(x).all()) or (log_prob is not None and not bool(torch.isfinite(log_prob).all())):
        raise FloatingPointError("Flow integration produced non-finite actions or log-probabilities")
    return FlowSample(
        actions=x,
        noise_step=steps,
        x_before=x_before,
        x_after=x_after,
        mean=mean_k,
        log_prob=log_prob,
        sigma=float(sigma),
        trajectory=traj,
    )


def uniform_noise_step(num_steps: int, batch_size: int, progress: float = 0.0, generator=None) -> Tensor:
    """Baseline exploration schedule: k ~ U{0, ..., K-1}, independent of ``progress``.

    Every schedule in Part 4 has this signature. ``progress`` in [0, 1] is how far the
    episode has gone (chunk index / max chunks), so a schedule may change over the episode.
    """
    return torch.randint(0, num_steps, (batch_size,), generator=generator)
