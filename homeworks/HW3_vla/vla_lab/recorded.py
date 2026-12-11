"""Display the published outputs of a recorded lab run."""

import json
from html import escape
from pathlib import Path


def show_recorded(baselines_dir, section: str) -> bool:
    """Display this section's recorded tables, plots and video. Return False when absent."""
    folder = Path(baselines_dir) / "recorded"
    manifest = folder / "manifest.json"
    if not manifest.is_file():
        return False
    entries = json.loads(manifest.read_text(encoding="utf-8"))["sections"].get(section, [])
    if not entries:
        return False
    for entry in entries:
        name = entry["file"]
        if Path(name).name != name:
            raise ValueError(f"Expected a filename in the recorded manifest: {name!r}")
        if not (folder / name).is_file():
            return False

    import pandas as pd
    from IPython.display import HTML, Image, Video, display

    print(f"Сохранённые результаты эксперимента · раздел {section}")
    for entry in entries:
        path = folder / entry["file"]
        label = entry["label"]
        if path.suffix == ".csv":
            frame = pd.read_csv(path)
            if entry.get("kind") == "episodes":
                display(HTML(f"<details><summary>{escape(label)} ({len(frame)})</summary>"
                             f"{frame.to_html(index=False, escape=True)}</details>"))
            else:
                print(label)
                display(frame)
        elif path.suffix == ".png":
            print(label)
            display(Image(filename=str(path)))
        elif path.suffix == ".mp4":
            print(label)
            display(Video(filename=str(path), embed=True, width=400))
        elif path.suffix == ".txt":
            print(label)
            print(path.read_text(encoding="utf-8").rstrip())
        else:
            raise ValueError(f"Unsupported recorded output: {path.name}")
        if entry.get("note"):
            print(entry["note"])
    return True
