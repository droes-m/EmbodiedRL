"""Unit tests for Gate B1 dataset collection, split leakage guards, hashing, and mechanical audit."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from embodied_rl.b1.dataset import (
    audit_splits,
    collect_split,
    compute_dataset_hash,
    load_b1_config,
)


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "gate_b1.yaml"


def test_b1_collect_and_audit_clean_splits(tmp_path) -> None:
    """Collect small dev + val splits with RGB rendering and verify zero leakage & byte-identical t=0."""
    cfg = load_b1_config(CONFIG_PATH)
    s_dev = collect_split(cfg, "dev", out_dir=tmp_path / "b1", img_size=96, max_pairs=6, workers=1)
    s_val = collect_split(cfg, "val", out_dir=tmp_path / "b1", img_size=96, max_pairs=6, workers=1)
    assert s_dev["n_histories"] >= 12
    assert s_val["n_histories"] == 12

    report = audit_splits(cfg, ["dev", "val"], out_dir=tmp_path / "b1")
    assert report["zero_leakage_passed"] is True
    assert report["leakage_errors"] == []
    for sp in ("dev", "val"):
        sr = report["splits"][sp]
        assert sr["rgb_t0_mismatches"] == 0
        assert sr["reverse_order_deterministic"] is True
        assert sr["baseline_rgb_ridge_tracker"] is not None
        assert sr["oracle_success"] >= 0.75


def test_b1_leakage_detectors_catch_copied_root_and_hidden_clip_key(tmp_path) -> None:
    """Copying a root into another split or injecting labels into a clip .npz MUST fail audit."""
    cfg = load_b1_config(CONFIG_PATH)
    ds_dir = tmp_path / "b1_leak"
    collect_split(cfg, "dev", out_dir=ds_dir, img_size=64, max_pairs=4, workers=1)
    collect_split(cfg, "val", out_dir=ds_dir, img_size=64, max_pairs=4, workers=1)

    # 1) Inject a forbidden label array into one clip .npz
    dev_manifest = [
        json.loads(ln)
        for ln in (ds_dir / "splits" / "dev" / "manifest.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    first_clip = ds_dir / "splits" / "dev" / dev_manifest[0]["clip_file"]
    with np.load(first_clip) as arr:
        frames = arr["frames"]
        times_ms = arr["times_ms"]
    np.savez(first_clip, frames=frames, times_ms=times_ms, leaked_label=np.array([1]))

    rep1 = audit_splits(cfg, ["dev"], out_dir=ds_dir, verify_reverse_determinism=False)
    assert rep1["zero_leakage_passed"] is False
    assert any("forbidden label keys" in e for e in rep1["leakage_errors"])

    # Restore clean clip, then duplicate a dev root_id into val manifest
    np.savez(first_clip, frames=frames, times_ms=times_ms)
    val_manifest_path = ds_dir / "splits" / "val" / "manifest.jsonl"
    val_lines = val_manifest_path.read_text().splitlines()
    leaked_row = json.loads(val_lines[0])
    leaked_row["root_id"] = dev_manifest[0]["root_id"]
    val_lines[0] = json.dumps(leaked_row)
    val_manifest_path.write_text("\n".join(val_lines) + "\n")

    rep2 = audit_splits(cfg, ["dev", "val"], out_dir=ds_dir, verify_reverse_determinism=False)
    assert rep2["zero_leakage_passed"] is False
    assert any("root_id" in e and "leaked" in e for e in rep2["leakage_errors"])


def test_b1_dataset_hash_changes_on_preprocessing_or_physics_change() -> None:
    cfg1 = load_b1_config(CONFIG_PATH)
    h1 = compute_dataset_hash(cfg1)

    cfg2 = copy.deepcopy(cfg1)
    cfg2["video"]["img_size"] = 256
    assert compute_dataset_hash(cfg2) != h1

    cfg3 = copy.deepcopy(cfg1)
    cfg3["physics"]["contact_friction"] = 0.20
    assert compute_dataset_hash(cfg3) != h1


def test_b1_dev_mechanical_feasibility_meets_plan_gates(tmp_path) -> None:
    """Verify full 64-pair dev split (physics-only fast check) passes Gate 0 mechanical thresholds."""
    cfg = load_b1_config(CONFIG_PATH)
    collect_split(cfg, "dev", out_dir=tmp_path / "b1_mech", render=False, workers=1)
    report = audit_splits(cfg, ["dev"], out_dir=tmp_path / "b1_mech", verify_rgb_pairs=False)
    sr = report["splits"]["dev"]

    assert report["zero_leakage_passed"] is True
    assert sr["oracle_success"] >= 0.90
    assert all(d >= 0.80 for d in sr["no_history_bounds"]["disjoint_solvable_pairs_by_goal"])
    assert sr["both_goals_solvable_rate"] >= 0.80
    assert sr["no_history_bounds"]["overall_no_history_upper_bound"] <= 0.60
    assert sr["task_ready"] is True
