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


def test_b1_negative_audit_gates_fail_as_expected(tmp_path) -> None:
    """Negative regression tests for all 3 Astra Week 1.5 audit findings:
    1) Unmet headroom over enhanced RGB tracker MUST set task_ready=False (and CLI exits non-zero).
    2) 1-pixel tamper in a clip .npz without updating clip_hash MUST fail integrity & task_ready.
    3) Removing clip_file links MUST fail integrity & task_ready (0 pairs checked cannot pass).
    """
    import subprocess
    import sys

    cfg = load_b1_config(CONFIG_PATH)
    ds_dir = tmp_path / "b1_neg"
    collect_split(cfg, "dev", out_dir=ds_dir, img_size=96, max_pairs=8, workers=1)

    # 1) Impossibly high headroom requirement -> task_ready MUST be False & CLI exits non-zero
    strict_cfg = copy.deepcopy(cfg)
    strict_cfg["audit_gates"]["min_headroom_over_cheap_baseline"] = 0.50
    rep_hr = audit_splits(strict_cfg, ["dev"], out_dir=ds_dir, verify_reverse_determinism=False)
    assert rep_hr["splits"]["dev"]["gate_checks"]["headroom_over_strongest_cheap_ge_10pp"] is False
    assert rep_hr["splits"]["dev"]["task_ready"] is False
    assert rep_hr["all_splits_task_ready"] is False

    import yaml

    strict_cfg_path = tmp_path / "strict_b1.yaml"
    strict_cfg_path.write_text(yaml.safe_dump(strict_cfg, sort_keys=False), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "scripts/gate_b1.py", "audit", "--config", str(strict_cfg_path), "--split", "dev", "--out-dir", str(ds_dir), "--skip-reverse-check"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0, "CLI audit MUST exit non-zero when task_ready is False!"

    # 2) Tamper 1 pixel in one clip .npz without updating manifest clip_hash -> MUST fail!
    manifest_path = ds_dir / "splits" / "dev" / "manifest.jsonl"
    orig_manifest_text = manifest_path.read_text(encoding="utf-8")
    rows = [json.loads(ln) for ln in orig_manifest_text.splitlines() if ln.strip()]
    clip_path = ds_dir / "splits" / "dev" / rows[0]["clip_file"]
    with np.load(clip_path) as arr:
        orig_frames = arr["frames"].copy()
        times_ms = arr["times_ms"].copy()
    tampered = orig_frames.copy()
    tampered[0, 0, 0, 0] = np.uint8((int(tampered[0, 0, 0, 0]) + 1) % 256)
    np.savez(clip_path, frames=tampered, times_ms=times_ms)

    rep_tamper = audit_splits(cfg, ["dev"], out_dir=ds_dir, verify_reverse_determinism=False)
    assert rep_tamper["zero_leakage_passed"] is False
    assert rep_tamper["splits"]["dev"]["clip_hash_mismatches"] == 1
    assert rep_tamper["splits"]["dev"]["task_ready"] is False
    # Restore clean clip
    np.savez(clip_path, frames=orig_frames, times_ms=times_ms)

    # 3) Strip all clip_file references -> MUST fail (0 pairs verified cannot be GO!)
    stripped_lines = []
    for r in rows:
        r2 = dict(r)
        r2["clip_file"] = ""
        stripped_lines.append(json.dumps(r2))
    manifest_path.write_text("\n".join(stripped_lines) + "\n", encoding="utf-8")

    rep_missing = audit_splits(cfg, ["dev"], out_dir=ds_dir, verify_reverse_determinism=False)
    assert rep_missing["zero_leakage_passed"] is False
    assert rep_missing["splits"]["dev"]["rgb_pairs_checked"] == 0
    assert rep_missing["splits"]["dev"]["task_ready"] is False

    # Restore manifest, then verify 3 extra Astra Week 1.5 edge cases:
    manifest_path.write_text(orig_manifest_text, encoding="utf-8")

    # 4) Skipping determinism check MUST report None (not True) and keep task_ready=False
    rep_skip = audit_splits(cfg, ["dev"], out_dir=ds_dir, verify_reverse_determinism=False)
    assert rep_skip["splits"]["dev"]["reverse_order_deterministic"] is None
    assert rep_skip["splits"]["dev"]["gate_checks"]["reverse_order_deterministic"] is False
    assert rep_skip["splits"]["dev"]["task_ready"] is False

    # 5) Shifting clip times_ms by +100 ms MUST fail integrity & task_ready
    np.savez(clip_path, frames=orig_frames, times_ms=times_ms + 100)
    rep_shift = audit_splits(cfg, ["dev"], out_dir=ds_dir, verify_reverse_determinism=True)
    assert rep_shift["zero_leakage_passed"] is False
    assert rep_shift["splits"]["dev"]["clip_times_mismatches"] == 1
    assert rep_shift["splits"]["dev"]["task_ready"] is False
    np.savez(clip_path, frames=orig_frames, times_ms=times_ms)

    # 6) Deleting one history from both manifest and labels (incomplete pair) MUST fail integrity!
    labels_path = ds_dir / "splits" / "dev" / "labels.jsonl"
    orig_labels = labels_path.read_text(encoding="utf-8").splitlines()
    orig_man = orig_manifest_text.splitlines()
    manifest_path.write_text("\n".join(orig_man[:-1]) + "\n", encoding="utf-8")
    labels_path.write_text("\n".join(orig_labels[:-1]) + "\n", encoding="utf-8")
    rep_inc = audit_splits(cfg, ["dev"], out_dir=ds_dir, verify_reverse_determinism=True)
    assert rep_inc["zero_leakage_passed"] is False
    assert rep_inc["splits"]["dev"]["incomplete_roots"] == 1
    assert rep_inc["splits"]["dev"]["task_ready"] is False


def test_b1_dev_mechanical_feasibility_meets_plan_gates(tmp_path) -> None:
    """Verify full 64-pair dev split (physics-only) passes physics_ready while task_ready stays False without RGB."""
    cfg = load_b1_config(CONFIG_PATH)
    collect_split(cfg, "dev", out_dir=tmp_path / "b1_mech", render=False, workers=1)
    report = audit_splits(cfg, ["dev"], out_dir=tmp_path / "b1_mech", verify_rgb_pairs=False)
    sr = report["splits"]["dev"]

    assert report["zero_leakage_passed"] is True
    assert sr["oracle_success"] >= 0.90
    assert all(d >= 0.80 for d in sr["no_history_bounds"]["disjoint_solvable_pairs_by_goal"])
    assert sr["both_goals_solvable_rate"] >= 0.80
    assert sr["no_history_bounds"]["overall_no_history_upper_bound"] <= 0.60
    assert sr["physics_ready"] is True
    # Without RGB clips verified, task_ready MUST remain False!
    assert sr["task_ready"] is False
