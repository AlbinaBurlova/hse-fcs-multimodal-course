"""Automatic checks for the functions students write in the notebook.

Each ``check_*`` takes the student's function, runs it on small synthetic inputs with known answers
(no simulator, no model) and prints ✅ or raises AssertionError with a hint.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .flow import integrate


def _ok(name: str):
    print(f"✅ {name}: all checks passed")


def _close(a, b, atol=1e-5, rtol=1e-5, msg=""):
    a = torch.as_tensor(a, dtype=torch.float64)
    b = torch.as_tensor(b, dtype=torch.float64)
    assert a.shape == b.shape, f"{msg} shape {tuple(a.shape)} != expected {tuple(b.shape)}"
    assert torch.allclose(a, b, atol=atol, rtol=rtol), f"{msg} got {a.flatten()[:6].tolist()}, expected {b.flatten()[:6].tolist()}"


# ----------------------------------------------------------------------------- Part 2
def check_attention_share(fn):
    att = {
        "scene": np.full((2, 2), 0.1),  # 0.4
        "wrist": np.full((2, 2), 0.05),  # 0.2
        "text": np.array([0.1, 0.1, 0.1]),  # 0.3
        "state": np.array([0.1]),  # 0.1
    }
    out = fn(att)
    assert set(out) == {"scene", "wrist", "text", "state"}, f"keys must be the four modalities, got {set(out)}"
    for k, v in {"scene": 0.4, "wrist": 0.2, "text": 0.3, "state": 0.1}.items():
        assert abs(float(out[k]) - v) < 1e-6, f"{k}: got {out[k]}, expected {v}"
    # Change both the total and the relative masses to rule out returning a fixed example.
    att2 = {"scene": np.zeros((2, 2)), "wrist": np.full((2, 2), 0.5),
            "text": np.array([1., 2.]), "state": np.array([1.])}
    out2 = fn(att2)
    for k, v in {"scene": 0., "wrist": 2 / 6, "text": 3 / 6, "state": 1 / 6}.items():
        assert abs(float(out2[k]) - v) < 1e-6, f"{k}: normalize each modality by the total attention mass"
    _ok("attention_share")


# ----------------------------------------------------------------------------- Part 3
def check_gaussian_log_prob(fn):
    torch.manual_seed(0)
    x, mean = torch.randn(3, 5, 4), torch.randn(3, 5, 4)
    mask = torch.ones_like(x, dtype=torch.bool)
    for sigma in (0.1, 0.5, 2.0):
        exp = torch.distributions.Normal(mean, sigma).log_prob(x).sum(dim=(1, 2))
        _close(fn(x, mean, sigma, mask), exp, msg=f"sigma={sigma}:")
    mask = torch.zeros(1, 5, 4, dtype=torch.bool)
    mask[:, :2, :3] = True
    exp = (torch.distributions.Normal(mean, 0.3).log_prob(x) * mask).sum(dim=(1, 2))
    _close(fn(x, mean, 0.3, mask), exp, msg="with a mask (only masked coordinates count):")
    lp = fn(x, x, 0.3, mask)
    assert lp.shape == (3,), "must return one log-prob per batch element, shape (B,)"
    _close(fn(x, mean, 0.3, torch.zeros_like(mask)), torch.zeros(3), msg="empty mask must sum to zero:")
    mu = mean.clone().requires_grad_(True)
    score = fn(x, mu, 0.3, mask)
    assert torch.is_tensor(score) and score.requires_grad, "keep the PyTorch graph with respect to mean"
    grad, = torch.autograd.grad(score.sum(), mu)
    _close(grad, (x - mu.detach()) / 0.3**2 * mask, atol=1e-4, msg="gradient with respect to mean:")
    _ok("gaussian_log_prob")


def check_stochastic_euler_step(fn):
    torch.manual_seed(0)
    x, v = torch.randn(2, 6, 4), torch.randn(2, 6, 4)
    dt, sigma = -0.1, 0.3
    mask = torch.zeros(1, 6, 4, dtype=torch.bool)
    mask[:, :, :3] = True
    mask = mask.expand_as(x)
    g = torch.Generator().manual_seed(1)
    x_next, mean = fn(x, v, dt, sigma, mask, g)
    _close(mean, x + dt * v, msg="mean must be the deterministic Euler step x + dt * v:")
    assert x_next.shape == x.shape
    _close(x_next[~mask], mean[~mask], msg="coordinates outside noise_mask must get no noise:")
    assert not torch.allclose(x_next[mask], mean[mask]), "masked coordinates must get noise"
    x_again, _ = fn(x, v, dt, sigma, mask, torch.Generator().manual_seed(1))
    _close(x_again, x_next, msg="same generator seed must give the same sample (use the generator!):")
    big = torch.zeros(4000, 6, 4)
    full = torch.ones_like(big, dtype=torch.bool)
    xs, m = fn(big, torch.zeros_like(big), dt, sigma, full, torch.Generator().manual_seed(2))
    std = (xs - m).std().item()
    assert abs(std - sigma) < 0.01, f"noise std must be sigma={sigma}, got {std:.4f}"
    assert abs((xs - m).mean().item()) < 0.01, "noise must have zero mean"
    eps = (xs - m).reshape(len(big), -1) / sigma
    cov = torch.cov(eps.T)
    assert (cov - torch.eye(cov.shape[0])).abs().max() < 0.12, "draw independent noise for each action coordinate"
    x0, m0 = fn(x, v, dt, 0.0, mask, g)
    _close(x0, m0, msg="sigma=0 must reduce to the deterministic step:")
    _ok("stochastic_euler_step")


def _toy_velocity(target, gain=1.0):
    # straight-line flow towards ``target``: v = (x - target) / t (exact for x_t = t*noise + (1-t)*target)
    def velocity(x, t):
        return gain * (x - target) / max(t, 1e-3)

    return velocity


def check_recompute_log_prob(fn, step_fn, log_prob_fn):
    torch.manual_seed(0)
    target = torch.randn(2, 8, 4)
    mask = torch.zeros(1, 8, 4, dtype=torch.bool)
    mask[:, :5, :3] = True
    K, sigma = 5, 0.2
    vel = _toy_velocity(target)
    for k in range(K):
        s = integrate(
            vel, torch.randn(2, 8, 4), K, noise_step=k, sigma=sigma, noise_mask=mask,
            step_fn=step_fn, log_prob_fn=log_prob_fn, generator=torch.Generator().manual_seed(k),
        )
        lp = fn(vel, s, K, mask, log_prob_fn)
        _close(lp, s.log_prob, atol=1e-4, msg=f"noise at step {k}: recomputed log-prob must match the stored one:")
        lp_new = fn(_toy_velocity(target, gain=1.3), s, K, mask, log_prob_fn)
        assert not torch.allclose(lp_new, s.log_prob), "a different velocity field must change the log-prob"
    _ok("recompute_log_prob")


# ----------------------------------------------------------------------------- Part 4
def check_schedule(fn, kind: str | None = None, num_steps: int = 10):
    """kind: 'early' (mostly small k), 'late' (mostly large k) or None (only validity checks)."""
    for progress in (0.0, 0.5, 1.0):
        k = fn(num_steps, 2000, progress, torch.Generator().manual_seed(0))
        assert torch.is_tensor(k) and k.dtype == torch.long, "must return a torch.long tensor"
        assert k.device.type == "cpu", "the schedule receives a CPU generator; return CPU indices"
        assert k.shape == (2000,), f"must return shape (batch_size,), got {tuple(k.shape)}"
        assert int(k.min()) >= 0 and int(k.max()) <= num_steps - 1, f"steps must be in [0, {num_steps - 1}]"
        k2 = fn(num_steps, 2000, progress, torch.Generator().manual_seed(0))
        assert torch.equal(k, k2), "same generator seed must give the same steps (use the generator!)"
        mid = (num_steps - 1) / 2
        if kind == "early" and num_steps > 1:
            assert k.float().mean() < mid, f"an early schedule should prefer small k (mean {k.float().mean():.2f})"
        if kind == "late" and num_steps > 1:
            assert k.float().mean() > mid, f"a late schedule should prefer large k (mean {k.float().mean():.2f})"
    for small_k in (1, 2):
        value = fn(small_k, 32, 0.5, torch.Generator().manual_seed(2))
        assert value.shape == (32,) and value.dtype == torch.long and value.device.type == "cpu"
        assert int(value.min()) >= 0 and int(value.max()) < small_k, f"invalid schedule for K={small_k}"
    _ok(f"schedule ({kind or 'custom'})")


def check_action_diversity(fn):
    a = torch.zeros(1, 4, 7)
    _close(fn(torch.cat([a, a, a])), 0.0, msg="identical chunks:")
    b = a.clone()
    b[0, 0, 0] = 3.0
    b[0, 1, 1] = 4.0
    _close(fn(torch.cat([a, b])), 5.0, msg="two chunks at L2 distance 5:")
    c = torch.zeros(1, 4, 7)
    c[0, 2, 2] = 5.0
    # pairs: a-b 5, a-c 5, b-c sqrt(9+16+25)
    _close(fn(torch.cat([a, b, c])), (5 + 5 + math.sqrt(50)) / 3, msg="three chunks (mean over pairs i<j):")
    x = torch.randn(6, 4, 7)
    _close(fn(2 * x), 2 * fn(x), msg="scaling all chunks by 2 must double the diversity:")
    _close(fn(x[torch.randperm(6)]), fn(x), msg="order of chunks must not matter:")
    try:
        fn(a)
    except ValueError:
        pass
    else:
        raise AssertionError("N < 2 has no pairs: raise ValueError")
    _ok("action_diversity")


def check_pass_at_n(pass_at_n, rescue_rate):
    s = np.array([[0, 0, 1], [0, 0, 0], [1, 1, 1], [0, 0, 0]], dtype=bool)
    assert abs(pass_at_n(s) - 0.5) < 1e-9, f"pass@N: got {pass_at_n(s)}, expected 0.5"
    det = np.array([False, False, True, True])
    assert abs(rescue_rate(det, s) - 0.5) < 1e-9, f"rescue rate: got {rescue_rate(det, s)}, expected 0.5"
    assert math.isnan(rescue_rate(np.ones(4, bool), s)), "rescue rate is undefined (nan) when nothing failed"
    s = np.array([[1, 0], [0, 0], [1, 0], [0, 1]], dtype=bool)
    assert abs(pass_at_n(s) - 0.75) < 1e-9, "count initial states with at least one success"
    assert abs(rescue_rate(np.array([False, False, True, False]), s) - 2/3) < 1e-9, "condition on initial failures"
    for empty in (np.empty((0, 3), bool), np.empty((2, 0), bool)):
        try:
            pass_at_n(empty)
        except ValueError:
            pass
        else:
            raise AssertionError("pass_at_n requires a nonempty S by N matrix")
        try:
            rescue_rate(np.zeros(len(empty), bool), empty)
        except ValueError:
            pass
        else:
            raise AssertionError("rescue_rate requires a nonempty S by N matrix")
    _ok("pass_at_n / rescue_rate")


# ----------------------------------------------------------------------------- Part 5
def _fake_episode(success, lengths, task_id=0, chunk=4):
    from .rollout import ChunkRecord, Episode

    chunks, t = [], 0
    for i, n in enumerate(lengths):
        ex = np.full((n, 7), float(i), np.float32)
        chunks.append(ChunkRecord(t=t, obs={"id": (task_id, i)}, chunk_norm=np.zeros((chunk, 7), np.float32),
                                  executed_norm=ex, noise_step=-1, log_prob=0.0))
        t += n
    return Episode(task_id=task_id, init_state_id=0, instruction="do it", seed=0, success=success, steps=t,
                   seconds=0.0, policy_seconds=0.0, n_chunks=len(lengths), actions=np.zeros((t, 7), np.float32),
                   eef=np.zeros((t + 1, 3), np.float32), chunks=chunks)


def check_build_finetune_dataset(fn):
    eps = [_fake_episode(True, [2, 2, 1]), _fake_episode(False, [2, 2]), _fake_episode(True, [2], task_id=1)]
    data = fn(eps, 4)
    assert len(data) == 4, f"expected one sample per chunk of the 2 successful episodes (3 + 1 = 4), got {len(data)}"
    assert all(s.obs["id"][0] in (0, 1) for s in data)
    first = data[0]
    assert first.target.shape == (4, 7) and first.is_pad.shape == (4,)
    np.testing.assert_allclose(first.target[:, 0], [0, 0, 1, 1], err_msg="target = the next H executed actions")
    last = [s for s in data if s.obs["id"] == (0, 2)][0]
    np.testing.assert_array_equal(last.is_pad, [False, True, True, True], err_msg="pad after the episode end")
    assert fn([], 4) == [], "no episodes must yield an empty dataset"
    assert fn([eps[1]], 4) == [], "unsuccessful episodes must not enter the training dataset"
    _ok("build_finetune_dataset")


def check_paired_outcomes(fn):
    """Evaluate matched outcomes by keys, including reordered, missing and repeated trials."""
    import pandas as pd

    before = pd.DataFrame({"task_id": [1, 1, 2, 2], "init_state_id": [10, 11, 10, 11],
                           "seed": [0, 0, 0, 0], "success": [False, True, False, True]})
    after = before.copy()
    after["success"] = [True, False, False, True]
    after = after.iloc[[2, 0, 3, 1]].reset_index(drop=True)
    expected = dict(n=4, before_rate=0.5, after_rate=0.5, delta_pp=0.0,
                    fail_to_success=1, success_to_fail=1, same_success=1, same_failure=1)
    result = fn(before, after)
    assert set(result) == set(expected), f"return these keys: {sorted(expected)}"
    for key, value in expected.items():
        assert abs(float(result[key]) - value) < 1e-9, f"{key}: expected {value}, got {result[key]}"
    all_success = after.assign(success=True)
    assert abs(fn(before, all_success)["delta_pp"] - 50.0) < 1e-9, "delta_pp is in percentage points"
    for left, right in ((before, after.iloc[:-1]),
                        (pd.concat([before, before.iloc[:1]]), after),
                        (before, pd.concat([after, after.iloc[:1]])),
                        (before, after.assign(seed=1)),
                        (before.iloc[:0], after.iloc[:0])):
        try:
            fn(left, right)
        except ValueError:
            pass
        else:
            raise AssertionError("reject missing pairs, duplicate keys, unmatched seeds and empty comparisons")
    _ok("paired_outcomes")
