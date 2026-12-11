"""Plots and videos for the notebook."""

from __future__ import annotations

import base64
import io

import numpy as np


def show_video(frames, fps: int = 20, width: int = 320):
    """Inline MP4 in a notebook from a list of HWC uint8 frames."""
    import imageio.v2 as imageio
    from IPython.display import HTML

    buf = io.BytesIO()
    imageio.mimwrite(buf, [np.asarray(f) for f in frames], format="mp4", fps=fps, macro_block_size=8)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return HTML(f'<video width="{width}" controls loop><source src="data:video/mp4;base64,{b64}" type="video/mp4"></video>')


def save_video(frames, path: str, fps: int = 20) -> str:
    import imageio.v2 as imageio

    imageio.mimwrite(path, [np.asarray(f) for f in frames], fps=fps, macro_block_size=8)
    return path


def frame_strip(frames, n: int = 6, ax=None, title: str | None = None):
    """n evenly spaced frames side by side."""
    import matplotlib.pyplot as plt

    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    strip = np.concatenate([frames[i] for i in idx], axis=1)
    ax = ax or plt.figure(figsize=(2.2 * n, 2.4)).gca()
    ax.imshow(strip)
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    return ax


def overlay_attention(image: np.ndarray, heat: np.ndarray, ax=None, title: str | None = None, alpha: float = 0.55):
    """Upsample a (g, g) attention grid to the image and draw it on top."""
    import matplotlib.pyplot as plt

    h, w = image.shape[:2]
    heat = np.asarray(heat, dtype=np.float32)
    heat = heat / (heat.max() + 1e-12)
    rep = np.kron(heat, np.ones((h // heat.shape[0], w // heat.shape[1])))
    ax = ax or plt.figure(figsize=(3, 3)).gca()
    ax.imshow(image)
    ax.imshow(rep, cmap="inferno", alpha=alpha, extent=(0, w, h, 0))
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9)
    return ax


def text_attention(tokens, weights, ax=None, title: str | None = None):
    """Bar chart of attention mass per instruction token."""
    import matplotlib.pyplot as plt

    weights = np.asarray(weights, dtype=np.float32)
    ax = ax or plt.figure(figsize=(max(6, 0.35 * len(tokens)), 2.5)).gca()
    ax.bar(range(len(tokens)), weights, color="#4C72B0")
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels([t.replace("Ġ", "").replace("▁", "") for t in tokens], rotation=70, fontsize=8)
    ax.set_ylabel("attention")
    if title:
        ax.set_title(title, fontsize=9)
    return ax


def plot_flow_trajectory(trajectory, dims=(0, 1, 2), step: int = 0, ax=None, labels=("x", "y", "z")):
    """How action ``step`` of the chunk moves from noise (t=1) to the final action (t=0), per dim."""
    import matplotlib.pyplot as plt

    traj = np.stack([np.asarray(x[0, step].float().cpu()) for x in trajectory])  # (K+1, D)
    k = len(trajectory) - 1
    t = 1.0 - np.arange(k + 1) / k
    ax = ax or plt.figure(figsize=(5, 3)).gca()
    for d, lab in zip(dims, labels):
        ax.plot(t, traj[:, d], marker="o", label=lab)
    ax.invert_xaxis()
    ax.set_xlabel("flow time t (1 = noise, 0 = action)")
    ax.set_ylabel("normalized action")
    ax.legend()
    return ax


def bar_with_ci(table, ax=None, title: str | None = None, color: str = "#4C72B0"):
    """Bar plot of success_table() output with Wilson intervals."""
    import matplotlib.pyplot as plt

    ax = ax or plt.figure(figsize=(max(4, 0.8 * len(table)), 3)).gca()
    x = np.arange(len(table))
    rate = table["rate"].to_numpy()
    err = np.stack([rate - table["ci_low"].to_numpy(), table["ci_high"].to_numpy() - rate])
    ax.bar(x, rate, yerr=err, capsize=4, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in table.index], rotation=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("success rate")
    if title:
        ax.set_title(title)
    return ax
