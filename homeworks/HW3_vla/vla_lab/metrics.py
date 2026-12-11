"""Small statistics helpers. Success rates on 10-30 episodes are noisy: always show intervals."""

from __future__ import annotations

import math

import numpy as np


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion (well-behaved at 0% and 100%)."""
    if n < 0 or successes < 0 or successes > n:
        raise ValueError("successes and n must satisfy 0 <= successes <= n")
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    # Exact endpoints avoid tiny negative Matplotlib error bars at 0/n or n/n.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return (low, high)


def success_table(df, by, col: str = "success"):
    """Group a per-episode DataFrame and report n, success rate and its Wilson interval."""
    outcomes = df[col].map({True: 1, False: 0, "True": 1, "False": 0, "1": 1, "0": 0})
    if outcomes.isna().any():
        raise ValueError(f"{col!r} has missing or non-binary episode outcomes")
    df = df.assign(**{col: outcomes.astype(int)})
    g = df.groupby(by)[col].agg(["sum", "count"]).rename(columns={"sum": "successes", "count": "n"})
    g["rate"] = g["successes"] / g["n"]
    ci = [wilson_interval(int(s), int(n)) for s, n in zip(g["successes"], g["n"])]
    g["ci_low"] = [c[0] for c in ci]
    g["ci_high"] = [c[1] for c in ci]
    return g


def bowl_outcome_fractions(episodes):
    """Distribution of the four disjoint final bowl placements for each instruction condition."""
    import pandas as pd

    flags = episodes[["on_plate_target", "on_plate_other"]]
    if not flags.isin([False, True]).all().all():
        raise ValueError("Expected measured boolean plate predicates for both bowls in every episode")
    target, other = (flags[key].astype(bool) for key in flags)
    outcome = np.select([target & other, target, other], ["both", "target_only", "other_only"], default="neither")
    order = ["target_only", "other_only", "both", "neither"]
    return pd.crosstab(episodes["condition"], outcome, normalize="index").reindex(columns=order, fill_value=0)


def jerk(actions: np.ndarray) -> float:
    """Mean squared third difference of the translation part of an action sequence: lower = smoother."""
    a = np.asarray(actions)[:, :3]
    if len(a) < 4:
        return 0.0
    return float(np.mean(np.diff(a, n=3, axis=0) ** 2))


def path_length(eef: np.ndarray) -> float:
    """Length of the end-effector path in metres."""
    return float(np.linalg.norm(np.diff(np.asarray(eef), axis=0), axis=1).sum())
