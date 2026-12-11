"""Headless LIBERO setup and helpers around LeRobot's LiberoEnv."""

from __future__ import annotations

import importlib.util
import os
import sys
from numbers import Integral
from functools import lru_cache
from pathlib import Path

SUITE = "libero_spatial"
# LIBERO-Spatial: every scene has two black bowls. akita_black_bowl_1 is the target of the task,
# akita_black_bowl_2 sits where the target of another task would be. Instruction of that other task
# therefore names bowl_2 in this scene: a clean counterfactual for language grounding (Part 2).
COUNTERFACTUAL_INSTRUCTION_TASK = {0: 1, 1: 6, 2: 8, 3: 9, 4: 9, 5: 3, 6: 7, 7: 9, 8: 1, 9: 7}
# Task 5 init states are broken for MuJoCo >= 3.4 (lerobot issue #4390); we pin 3.3.x and skip it anyway.
SKIP_TASKS = (5,)


NVIDIA_EGL_ICD = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")


def setup_headless(backend: str = "egl") -> None:
    """Select the off-screen OpenGL backend before MuJoCo is imported.

    Some GPU images have the NVIDIA EGL library but lack its glvnd vendor file. Register it
    to keep camera rendering on the GPU when the system allows writing the vendor configuration.
    """
    if backend not in {"egl", "osmesa", "glfw"}:
        raise ValueError("backend must be egl, osmesa or glfw")
    rendering_imported = any(name == "mujoco" or name.startswith("OpenGL") for name in sys.modules)
    for variable in ("MUJOCO_GL", "PYOPENGL_PLATFORM"):
        if rendering_imported and os.environ.get(variable) != backend:
            raise RuntimeError("OpenGL/MuJoCo уже импортирован с другим backend. Перезапустите kernel и вызовите setup_headless до импорта симулятора.")
        os.environ[variable] = backend
    if backend == "egl" and Path("/proc/driver/nvidia").exists() and not NVIDIA_EGL_ICD.exists():
        try:
            NVIDIA_EGL_ICD.parent.mkdir(parents=True, exist_ok=True)
            NVIDIA_EGL_ICD.write_text('{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}\n')
        except OSError as e:
            print(f"could not register NVIDIA EGL ({e}); check sim_speed() or restart with a supported rendering backend")


def sim_speed(task_id: int = 0, steps: int = 20) -> dict:
    """OpenGL renderer and wall time of one LIBERO env step (physics + both cameras)."""
    import time

    import numpy as np
    from OpenGL import GL

    if not isinstance(steps, Integral) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer")
    env = make_env(task_id)
    try:
        reset_to(env, 0)
        renderer = GL.glGetString(GL.GL_RENDERER)
        action = np.zeros(7)
        action[-1] = -1
        start = time.perf_counter()
        for _ in range(steps):
            env.step(action)
        sec = (time.perf_counter() - start) / steps
    finally:
        env.close()
    renderer = renderer.decode() if isinstance(renderer, bytes) else str(renderer)
    return {"renderer": renderer, "sec_per_step": round(sec, 4)}


def ensure_libero_config() -> Path:
    """Write ~/.libero/config.yaml so that `import libero.libero` does not stop on input()."""
    root = Path(os.environ.get("LIBERO_CONFIG_PATH", Path.home() / ".libero"))
    cfg = root / "config.yaml"
    if cfg.exists():
        return cfg
    spec = importlib.util.find_spec("libero.libero")
    if spec is None or spec.origin is None:
        raise ImportError("hf-libero is not installed (pip install 'lerobot[libero]').")
    bench = Path(spec.origin).parent
    root.mkdir(parents=True, exist_ok=True)
    paths = {
        "benchmark_root": bench,
        "bddl_files": bench / "bddl_files",
        "init_states": bench / "init_files",
        "datasets": bench.parent / "datasets",
        "assets": bench / "assets",
    }
    cfg.write_text("".join(f"{k}: {v}\n" for k, v in paths.items()))
    return cfg


@lru_cache(maxsize=None)
def get_suite(name: str = SUITE):
    ensure_libero_config()
    from lerobot.envs.libero import _get_suite

    return _get_suite(name)


def task_instruction(task_id: int, suite: str = SUITE) -> str:
    return get_suite(suite).get_task(task_id).language


def make_env(task_id: int, suite: str = SUITE, episode_length: int | None = None, hard_reset: bool = True):
    """One LIBERO env with the same observation format lerobot-eval uses.

    ``hard_reset=True`` rebuilds the scene on every reset (about 2 s slower). A soft reset leaks a
    little controller state from the previous episode (we measured ~1e-6 m in the end-effector after
    a 30-step episode), enough to make "same seed, same init state" episodes diverge. Keep it on
    whenever results must be reproducible.
    """
    ensure_libero_config()
    from lerobot.envs.libero import LiberoEnv

    return LiberoEnv(
        task_suite=get_suite(suite),
        task_id=task_id,
        task_suite_name=suite,
        episode_length=episode_length,
        obs_type="pixels_agent_pos",
        hard_reset=hard_reset,
    )


def reset_to(env, init_state_id: int, seed: int = 0):
    """Reset to one of the 50 fixed LIBERO init states (same id -> same scene layout)."""
    if not isinstance(init_state_id, Integral) or isinstance(init_state_id, bool) or init_state_id < 0:
        raise ValueError("init_state_id must be a nonnegative integer")
    states = getattr(env, "_init_states", None)
    if states is not None and init_state_id >= len(states):
        # LeRobot normally wraps this index modulo len(states), which could leak train starts into eval.
        raise ValueError(f"init_state_id={init_state_id} is outside the {len(states)} fixed initial states")
    env.init_state_id = int(init_state_id)
    return env.reset(seed=seed)


def bowl_on_plate(env) -> dict[str, bool]:
    """Which bowl is on the plate right now: the task target (bowl_1) or the other one (bowl_2)."""
    problem = env._env.env
    return {
        "target": bool(problem._eval_predicate(["on", "akita_black_bowl_1", "plate_1"])),
        "other": bool(problem._eval_predicate(["on", "akita_black_bowl_2", "plate_1"])),
    }
