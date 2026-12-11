"""Read the measured LIBERO-Spatial pilot and complete, instructor-recorded experiment grids."""

import json
from itertools import product
from pathlib import Path

import pandas as pd


# Locations in LIBERO's default libero_spatial task ordering:
# github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/benchmark/libero_suite_task_map.py
_BOWL_LOCATIONS = (
    "between the plate and the ramekin", "next to the ramekin", "from table center",
    "on the cookie box", "in the top drawer of the wooden cabinet", "on the ramekin",
    "next to the cookie box", "on the stove", "next to the plate", "on the wooden cabinet",
)


def spatial_instruction(task_id):
    """Instruction text without importing the simulator or looking up a remote dataset."""
    return f"pick up the black bowl {_BOWL_LOCATIONS[task_id]} and place it on the plate"


def recorded_grid(directory, name, grid):
    """Return a complete requested grid or an empty frame, never count an absent trial as a failure."""
    path = Path(directory) / f"{name}.csv"
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    keys = [json.dumps(config, sort_keys=True) for config in grid]
    selected = frame[frame["key"].isin(keys)]
    if selected["key"].duplicated().any() or set(selected["key"]) != set(keys):
        print(f"{path.name}: полных записей для выбранной сетки нет ({selected['key'].nunique()} из {len(keys)}).")
        return frame.iloc[:0].copy()
    print(f"{path.name}: {len(selected)} записанных эпизодов.")
    return selected.reset_index(drop=True)


def pilot_timing(directory, varying, default):
    """Hold the other integration setting constant on the two matched starts from task 0."""
    fixed = {"n_action_steps": "num_steps", "num_steps": "n_action_steps"}[varying]
    frame = pd.read_csv(Path(directory) / "pilot_timing.csv")
    return frame.loc[frame[fixed] == default].copy()


def recorded_grounding(directory, grid):
    """Select complete instructor trials by condition, across both historical CSV key formats."""
    path = Path(directory) / "part2_grounding.csv"
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path, keep_default_na=False)
    requested = pd.DataFrame(grid)
    keys = list(requested.columns)
    if not set(keys + ["on_plate_target", "on_plate_other"]).issubset(frame.columns):
        return pd.DataFrame()
    selected = requested.merge(frame, on=keys, how="inner")
    if len(selected) != len(requested) or selected.duplicated(keys).any():
        print("Для этих условий нет однозначного комплекта полных записей. Открываем опубликованный журнал.")
        return pd.DataFrame()
    return selected


def episode_log(directory, filename, grid):
    """Recover the printed per-episode outcomes for the exact grid, retaining only measured columns."""
    path = Path(directory) / "recorded" / filename
    if not path.is_file():
        return pd.DataFrame()
    runs = pd.read_csv(path)
    requested = pd.DataFrame(grid)
    rows = requested.merge(runs, on=list(requested.columns), how="left", validate="one_to_one")
    if rows["success"].isna().any():
        return runs.iloc[:0].copy()
    return rows


def paired_noise_rows(frame, strategies, tasks, starts, seeds, sigma):
    """Select complete paired trials so every displayed strategy has the same attempts per start."""
    keys = ["strategy", "task_id", "init_state_id", "seed"]
    expected = pd.MultiIndex.from_tuples(list(product(strategies, tasks, starts, seeds)), names=keys)
    selected = frame.loc[frame.sigma == sigma]
    selected = selected.set_index(keys)
    selected = selected[selected.index.isin(expected)]
    if selected.index.has_duplicates or not expected.difference(selected.index).empty:
        raise ValueError("Нужна полная сетка по стратегиям, задачам, начальным состояниям и seeds, без повторов.")
    return selected.loc[expected].reset_index()
