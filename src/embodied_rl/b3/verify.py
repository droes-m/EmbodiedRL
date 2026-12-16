"""Check a finished run from its files alone, without the process that made them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from embodied_rl.b3.checkpoints import find_checkpoint
from embodied_rl.b3.dataset import read_jsonl
from embodied_rl.b3.evaluate import official_items, official_report
from embodied_rl.b3.scenes import dataset_hash
from embodied_rl.b3.scores import score_items
from embodied_rl.b3.train import find_invalid_reasons


def verify_run(
    run_cfg: dict[str, Any],
    cfg: dict[str, Any],
    *,
    run_dir: Path,
    scenes: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Score the saved pushes again with the registered labels and compare everything with the report."""
    errors = []
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    if meta["run_config"] != run_cfg or meta["dataset_hash"] != dataset_hash(cfg):
        errors.append("The run used another config or dataset.")

    items = official_items(run_cfg, scenes["val"])
    for name in ("official", "official_classes"):
        saved = read_jsonl(run_dir / f"predictions_{name}.jsonl")
        if [(r["history_id"], r["kind"], r["direction"], r["color"]) for r in saved] != [
            (i.history_id, i.question["kind"], i.question["direction"], i.question["color"]) for i in items
        ]:
            errors.append(f"The {name} predictions are not exactly the official questions.")
            continue
        records = score_items(cfg, items, np.array([r["offset_mm"] for r in saved]))
        if records != saved:
            errors.append(f"Scoring the saved {name} pushes again gives other outcomes.")
        if official_report(run_cfg, cfg, records, scenes["val"], scenes["train"]) != report[name]:
            errors.append(f"The {name} scores do not follow from the saved pushes.")

    reasons = find_invalid_reasons(run_cfg, report, read_jsonl(run_dir / "metrics.jsonl"))
    errors += reasons
    if report["valid"] != (not reasons):
        errors.append("The report and its own checks disagree about whether the run is valid.")
    found = find_checkpoint(run_dir / "checkpoints")  # Also checks the hash of every file.
    if found is None or found[1]["update"] != run_cfg["training"]["total_updates"]:
        errors.append("There is no checkpoint of the last update.")

    result = {"valid": not errors, "errors": errors}
    (run_dir / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
