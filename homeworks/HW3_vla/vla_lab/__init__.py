"""Helpers for the VLA homework with SmolVLA and LIBERO-Spatial on a Kaggle T4.

Target environment: lerobot 0.6.1, hf-libero 0.1.4, mujoco 3.3.7 (Python 3.12/3.13).
Standalone library regressions are checked on CPU; a complete GPU pilot must also
be run in the teaching environment before distributing the assignment.
"""

__version__ = "0.2.0"

from .env import COUNTERFACTUAL_INSTRUCTION_TASK, SKIP_TASKS, SUITE, make_env, setup_headless, task_instruction
from .flow import FlowSample, integrate, uniform_noise_step
from .offline import load_pack, save_pack
