"""Resumable experiment grids. Completed trials are recorded in the run's output directory."""

from __future__ import annotations

import hashlib
import inspect
import json
import marshal
import os
import pickle
import secrets
import shutil
import tempfile
from pathlib import Path
from typing import Callable


def restore_kaggle_run(target: Path, inputs: Path) -> Path | None:
    """Restore this configuration from one attached output before writing a fresh run."""
    if target.exists() or not inputs.is_dir():
        return None
    matches = [folder / target.name for folder in inputs.rglob(target.parent.name)
               if (folder / target.name).is_dir()]
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError("Найдено несколько сохранённых прогонов с этими настройками. Оставьте в Input один нужный Output.")
    source = matches[0]
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        pending = Path(staging) / "run"
        # Input can be mounted read-only. Give new files and directories normal working permissions.
        for folder, _, files in os.walk(source):
            directory = Path(folder)
            destination = pending / directory.relative_to(source)
            destination.mkdir(parents=True, exist_ok=True)
            for name in files:
                shutil.copyfile(directory / name, destination / name)
        try:
            pending.rename(target)
        except OSError:
            if target.is_dir():
                return None
            raise
    return source


def implementation_id(settings: dict, *functions) -> str:
    """Separate notebook caches when the student's sampler, schedule or experiment settings change."""
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    seen = set()

    def add_function(fn):
        if id(fn) in seen:
            return
        seen.add(id(fn))
        try:
            implementation = inspect.getsource(fn).encode()
        except (OSError, TypeError):
            implementation = marshal.dumps(fn.__code__)
        digest.update(implementation)
        # A new closure can have identical source and different parameters (e.g. a chosen k).
        # Include literal globals as well: students often set the schedule's spread in its own cell.
        captured = inspect.getclosurevars(fn)
        constants = {k: v for k, v in captured.globals.items() if isinstance(v, (bool, int, float, str, tuple, list, dict))}
        state = (fn.__defaults__, fn.__kwdefaults__, captured.nonlocals, constants)
        try:
            digest.update(pickle.dumps(state, protocol=5))
        except (pickle.PicklingError, AttributeError, TypeError):
            # Opaque notebook state (e.g. a locally defined closure): run afresh instead of reusing an unrelated trial.
            digest.update(secrets.token_bytes(16))
        # A student's schedule may delegate to a helper. Its source can stay unchanged while
        # the helper changes from early to late, so include reachable Python functions too.
        dependencies = {**captured.globals, **captured.nonlocals}
        for name, dependency in sorted(dependencies.items()):
            if inspect.isfunction(dependency):
                digest.update(name.encode())
                add_function(dependency)

    for fn in functions:
        add_function(fn)
    return digest.hexdigest()[:24]


def _read_trials(path):
    """Read a complete checkpoint; do not silently reuse corrupted or repeated trials."""
    import pandas as pd

    try:
        frame = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError) as exc:
        raise ValueError(f"Повреждён файл результатов {path}. Восстановите сохранённую копию или удалите этот файл и повторите сетку.") from exc
    if "key" not in frame or frame["key"].isna().any() or frame["key"].duplicated().any():
        raise ValueError(f"В {path} отсутствуют ключи эпизодов или есть повторы. Проверьте файл перед продолжением.")
    try:
        if any(not isinstance(json.loads(key), dict) for key in frame["key"]):
            raise ValueError("trial key is not a configuration")
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"Повреждены ключи эпизодов в {path}.") from exc
    return frame


def _atomic_csv(frame, path):
    """Keep the previous checkpoint intact if writing the next one is interrupted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            pending = Path(handle.name)
            frame.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def run_grid(
    name: str,
    grid: list[dict],
    run_fn: Callable[..., dict],
    results_dir: str | Path,
    verbose: bool = True,
    offline_dir: str | Path | None = None,
):
    """Run missing configurations and checkpoint after each successfully completed trial.

    The caller owns the experiment identity (weights, settings and implementation), normally
    through a versioned results directory. Configuration keys within a grid must be unique.
    ``offline_dir`` reads a complete recorded grid; absent trials are never counted as failures.
    """
    import pandas as pd

    requested = [json.dumps(cfg, sort_keys=True) for cfg in grid]
    if len(set(requested)) != len(requested):
        raise ValueError("В сетке есть повторяющиеся конфигурации эпизодов.")
    if not requested:
        return pd.DataFrame(columns=["key"])
    keep = set(requested)
    if offline_dir is not None:
        src = Path(offline_dir) / f"{name}.csv"
        if not src.exists():
            raise FileNotFoundError(f"no offline results for {name!r} in {offline_dir}")
        frame = _read_trials(src)
        frame = frame[frame["key"].isin(keep)]
        if set(frame["key"]) != keep:
            raise ValueError(f"В {src} нет полной сетки: найдено {len(frame)} из {len(grid)} эпизодов.")
        print(f"{name}: offline mode, {len(frame)} runs taken from {src}")
        return frame.set_index("key", drop=False).loc[requested].reset_index(drop=True)

    path = Path(results_dir) / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = _read_trials(path) if path.exists() else None
    keys = set(old["key"]) if old is not None else set()
    todo = [cfg for cfg, key in zip(grid, requested) if key not in keys]
    if verbose:
        print(f"{name}: {len(grid) - len(todo)} runs cached, {len(todo)} to go")
    new_rows = []
    for i, cfg in enumerate(todo, 1):
        row = dict(run_fn(**cfg))
        row.update({f"cfg_{k}" if k in row else k: v for k, v in cfg.items()})
        row["key"] = json.dumps(cfg, sort_keys=True)
        new_rows.append(row)
        new = pd.DataFrame(new_rows)
        _atomic_csv(new if old is None else pd.concat([old, new], ignore_index=True), path)
        if verbose:
            short = {k: row[k] for k in ("success", "steps", "seconds") if k in row}
            print(f"  [{i}/{len(todo)}] {cfg} -> {short}")
    done = _read_trials(path)
    return done.set_index("key", drop=False).loc[requested].reset_index(drop=True)
