"""Checkpoints that are either complete or not there.

Every checkpoint is a new folder `checkpoints/gen_XXXXX`. Only when all its files are written, `checkpoints/latest.json`
is replaced in one step by a version that names the folder and the hash of every file. A run that stops halfway a
checkpoint therefore continues from the previous one.
"""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import shutil
from typing import Any

from embodied_rl.b3.features import sha256_file

KEEP = 2  # Generations. The previous one stays until the next checkpoint is complete.


def _generations(root: Path) -> list[Path]:
    return sorted(root.glob("gen_*"))


def _publish(root: Path, latest: dict[str, Any]) -> None:
    temporary = root / ".latest.json.tmp"
    temporary.write_text(json.dumps(latest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(root / "latest.json")
    for old in _generations(root)[:-KEEP]:
        shutil.rmtree(old)


def write_checkpoint(root: Path, update: int, save_files: Callable[[Path], None]) -> dict[str, Any]:
    """Let `save_files(folder)` write everything into a new generation and make it the latest one."""
    folder = root / f"gen_{update:05d}"
    if folder.exists():  # Left behind by a run that stopped before the checkpoint was published.
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    save_files(folder)
    files = {path.name: sha256_file(path) for path in sorted(folder.iterdir())}
    latest = {"generation": folder.name, "update": update, "files": files}
    _publish(root, latest)
    return latest


def find_checkpoint(root: Path) -> tuple[Path, dict[str, Any]] | None:
    """The folder and description of the latest checkpoint, after checking every file. None when there is none."""
    if not (root / "latest.json").exists():
        return None
    latest = json.loads((root / "latest.json").read_text(encoding="utf-8"))
    folder = root / latest["generation"]
    for name, expected in latest["files"].items():
        if not (folder / name).exists() or sha256_file(folder / name) != expected:
            raise ValueError(f"Checkpoint {latest['generation']} is damaged: {name}.")
    return folder, latest


def mirror_run(run_dir: Path, mirror_dir: Path) -> None:
    """Copy the reports and the latest checkpoint, so that the run can continue from `mirror_dir` on another machine."""
    mirror_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted([*run_dir.glob("*.json"), *run_dir.glob("*.jsonl")]):
        shutil.copyfile(path, mirror_dir / path.name)
    mirror_checkpoint(run_dir / "checkpoints", mirror_dir / "checkpoints")


def mirror_checkpoint(root: Path, mirror_root: Path) -> None:
    """Copy the latest checkpoint of `root`, check every copied file against its hash, and only then publish it in
    `mirror_root`: a copy that stops halfway leaves the previous checkpoint as the latest one."""
    found = find_checkpoint(root)
    if found is None:
        return
    folder, latest = found
    target = mirror_root / folder.name
    target.mkdir(parents=True, exist_ok=True)
    for name, expected in latest["files"].items():
        if (target / name).exists() and sha256_file(target / name) == expected:
            continue  # Copied before: never written again, so a broken copy cannot damage a good checkpoint.
        temporary = target / f".{name}.tmp"
        shutil.copyfile(folder / name, temporary)
        if sha256_file(temporary) != expected:
            raise ValueError(f"The copy of {folder.name}/{name} differs from the original.")
        temporary.replace(target / name)
    _publish(mirror_root, latest)
