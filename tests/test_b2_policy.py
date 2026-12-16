"""Comprehensive Gate B2 tests covering all Astra P0/P1 requirements & modular dual-stream invariants."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

from embodied_rl.b1.dataset import (
    compute_action_success_matrix_sha256,
    compute_selected_subset_digest,
    verify_feature_label_alignment,
)
from embodied_rl.b2.evaluate import (
    compare_prediction_batches,
    compute_direction_swap_counterfactual,
    compute_goal_swap_counterfactual,
    compute_video_permutation_specificity,
    evaluate_gate_b2_criteria,
    summarize_b2_predictions,
)
from embodied_rl.b2.prompts import (
    format_b2_goal_instruction,
    inspect_paraphrase_token_lengths,
    list_paraphrase_conditions,
    load_b2_config,
    split_b2_prompt_around_video_marker,
)
from embodied_rl.b2.train import build_b2_update_stream


HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
OFFSETS_49 = list(range(-144, 145, 6))


class _WhitespaceTokenizer:
    """Minimal deterministic tokenizer for pure-Python and tiny-Qwen3 CPU tests."""

    pad_token_id = 0
    eos_token_id = 1
    eos_token = "<eos>"
    pad_token = "<pad>"
    name_or_path = "mock-tok"
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [2 + (sum(ord(c) for c in tok) % 200) for tok in text.split()]
        if add_special_tokens:
            return [1] + ids
        return ids


def _make_synthetic_labels(
    n_roots: int = 20,
    *,
    split: str = "train",
    unsolvable_every: int = 0,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(n_roots):
        rid = f"{split}_lat_{i:05d}"
        for var in ("neg", "pos"):
            hid = f"{rid}_{var}"
            s0 = [False] * 49
            s1 = [False] * 49
            if not (unsolvable_every > 0 and i % unsolvable_every == 0):
                base = 10 + (i % 10) if var == "neg" else 30 + (i % 10)
                s0[base] = True
                s0[min(48, base + 1)] = True
                g1_idx = max(0, base - 4)
                s1[g1_idx] = True
                s1[min(48, g1_idx + 1)] = True
            rows.append(
                {
                    "root_id": rid,
                    "history_id": hid,
                    "split": split,
                    "pair_kind": "lateral",
                    "variant": var,
                    "shape_name": "id_block",
                    "hidden_state": {"y": 0.0, "vy": 0.2 if var == "pos" else -0.2},
                    "obs_labels": {"moving_up": var == "pos", "fast_speed": False, "rotating_cw": None},
                    "action_offsets_mm": list(OFFSETS_49),
                    "action_success": [s0, s1],
                }
            )
    return rows


# ── 1. Config, Prompt & Canonical Digest Tests (P0.3) ────────────────────────

def test_b2_config_dataset_hash_isolation(tmp_path: Path) -> None:
    import re

    b2_cfg, ds_cfg = load_b2_config("configs/gate_b2.yaml")
    assert b2_cfg["experiment_version"] == "b2_v0.1"
    assert b2_cfg["expected_dataset_hash"] == "932a8ea02942"
    assert ds_cfg["version"] == "b1_v0.1"

    # Guard against any 63-char copy/paste typo in canonical & pinned SHA-256 hashes
    canon = json.loads(Path(b2_cfg["canonical_reference_path"]).read_text(encoding="utf-8"))
    for sp, sdict in canon["splits"].items():
        for k, v in sdict.items():
            if k.endswith("_sha256"):
                assert isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v), f"Invalid canonical {sp}.{k}={v!r}"
    for k, v in b2_cfg.get("pinned_references", {}).items():
        if k.endswith("_sha256"):
            assert isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v), f"Invalid pinned {k}={v!r}"

    # Tampering expected_dataset_hash OR leaving it empty must fail loudly (P0.3C)
    bad = tmp_path / "bad_b2.yaml"
    bad.write_text(
        Path("configs/gate_b2.yaml").read_text(encoding="utf-8").replace("932a8ea02942", "deadbeef0000"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dataset_hash mismatch"):
        load_b2_config(bad)

    empty_h = tmp_path / "empty_hash_b2.yaml"
    empty_h.write_text(
        Path("configs/gate_b2.yaml").read_text(encoding="utf-8").replace('expected_dataset_hash: "932a8ea02942"', 'expected_dataset_hash: ""'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required non-empty"):
        load_b2_config(empty_h)


def test_b2_prompts_symmetric_and_no_offsets() -> None:
    b2_cfg, _ = load_b2_config("configs/gate_b2.yaml")
    tok = _WhitespaceTokenizer()
    conds = list_paraphrase_conditions(b2_cfg)
    assert conds == ["A1a_synonyms", "A1b_spatial_relation", "A1c_image_reference"]

    for mode in ["train", "goal_code", *conds]:
        for g in ("upper", "lower"):
            txt = format_b2_goal_instruction(b2_cfg, g, prompt_mode=mode, template_idx=0)
            assert "mm" not in txt.lower()
            assert "cm" not in txt.lower()
            p_ids, s_ids, tot = split_b2_prompt_around_video_marker(
                tok, txt, n_visual_tokens=144, n_motor_tokens=1, max_seq_len=256
            )
            assert tot == len(p_ids) + 144 + len(s_ids) + 1

    # Motor token must be counted in max_seq_len enforcement
    with pytest.raises(ValueError, match="sequence too long"):
        split_b2_prompt_around_video_marker(tok, "short", n_visual_tokens=144, n_motor_tokens=1, max_seq_len=145)

    lengths = inspect_paraphrase_token_lengths(b2_cfg, tok)
    for cname in conds:
        assert lengths[cname]["upper_minus_lower_tokens"] == 0


def test_exact_train_subset_digest() -> None:
    """Astra Test 1: detects changing even 1 root in the selected 250-root subset or 1 bit in action_success."""
    labels_300 = _make_synthetic_labels(n_roots=300, split="train")
    dig_a = compute_selected_subset_digest(labels_300, n_pairs=250)
    assert dig_a["n_pairs"] == 250
    assert dig_a["n_histories"] == 500

    # Replace root 249 with root 250 (same split size, different 250-root subset)
    alt = [r for r in labels_300 if r["root_id"] != "train_lat_00249"]
    dig_b = compute_selected_subset_digest(alt, n_pairs=250)
    assert dig_b["selected_root_ids_sha256"] != dig_a["selected_root_ids_sha256"]
    assert dig_b["selected_action_success_matrix_sha256"] != dig_a["selected_action_success_matrix_sha256"]

    # Flip 1 single boolean in action_success -> matrix digest changes immediately
    flipped = json.loads(json.dumps(labels_300))
    flipped[0]["action_success"][0][0] = not flipped[0]["action_success"][0][0]
    assert compute_action_success_matrix_sha256(flipped) != compute_action_success_matrix_sha256(labels_300)


def test_feature_label_mapping_corruption() -> None:
    """Astra Test 2: detects swapping feature rows between two histories (even with identical labels)."""
    labels = _make_synthetic_labels(n_roots=6, split="val")
    rng = np.random.default_rng(7)
    feats = {r["history_id"]: rng.standard_normal((4, 6, 6, 8)).astype(np.float16) for r in labels}
    meta = {
        "clip_mode": "full",
        "dataset_hash": "932a8ea02942",
        "split": "val",
        "backbone": "vjepa2_1_vit_large_384",
        "hub_revision": "rev",
        "manifest_fingerprint": "fp",
        "n_time": 4,
        "pool_grid": 6,
        "d_vis": 8,
        "shards": {"shard_0000.npz": {"sha256": "abc"}},
    }
    ok_rep = verify_feature_label_alignment(
        feats, meta, labels, expected_clip_mode="full", expected_dataset_hash="932a8ea02942", expected_split="val"
    )
    assert ok_rep["verified"] is True

    # Swap features of history 0 and history 1 -> binding hash MUST fail against reference!
    swapped = dict(feats)
    h0, h1 = labels[0]["history_id"], labels[1]["history_id"]
    swapped[h0], swapped[h1] = feats[h1], feats[h0]
    bad_rep = verify_feature_label_alignment(
        swapped,
        meta,
        labels,
        expected_clip_mode="full",
        expected_dataset_hash="932a8ea02942",
        expected_split="val",
        expected_binding_sha256=ok_rep["feature_id_binding_sha256"],
    )
    assert bad_rep["verified"] is False
    assert any("feature_id_binding_sha256 mismatch" in e for e in bad_rep["errors"])

    # Wrong clip_mode must fail immediately
    wrong_mode = dict(meta, clip_mode="repeat_first")
    wm_rep = verify_feature_label_alignment(feats, wrong_mode, labels, expected_clip_mode="full")
    assert wm_rep["verified"] is False

    # Adding an extra stray feature beyond the full split manifest MUST fail (P0.3C)
    extra_feats = dict(feats)
    extra_feats["stray_extra_hid"] = rng.standard_normal((4, 6, 6, 8)).astype(np.float16)
    ex_rep = verify_feature_label_alignment(
        extra_feats,
        meta,
        labels,
        expected_clip_mode="full",
        full_split_history_ids={r["history_id"] for r in labels},
    )
    assert ex_rep["verified"] is False
    assert any("extra history_ids" in e for e in ex_rep["errors"])

    # Missing pinned references when require_pinned_references=True MUST fail
    unpinned = verify_feature_label_alignment(
        feats, meta, labels, expected_clip_mode="full", require_pinned_references=True
    )
    assert unpinned["verified"] is False
    assert any("expected_shards_sha256" in e for e in unpinned["errors"])


# ── 2. Paired-Goal Stream & Epoch-Boundary Horizon (P0.4) ────────────────────

def test_paired_goal_stream_exact_750_updates_and_epoch_boundary() -> None:
    b2_cfg, _ = load_b2_config("configs/gate_b2.yaml")
    labels_500 = _make_synthetic_labels(n_roots=250, split="train")
    plans_full, audit = build_b2_update_stream(
        labels_500, b2_cfg, sampler_seed=101, total_updates=750, micro_batch=4, grad_accum=4
    )
    assert len(plans_full) == 750
    assert plans_full[-1].end_consumed_histories == 6000  # exact 12.0 epochs * 500 histories
    assert math.isclose(plans_full[-1].effective_epoch_end, 12.0, abs_tol=1e-9)
    assert audit["n_empty_updates"] == 0

    # Template balance per goal across 750 updates
    tgc = audit["template_goal_counts"]
    assert tgc["t0_g0"] == tgc["t1_g0"] == 3000
    assert tgc["t0_g1"] == tgc["t1_g1"] == 3000

    # Every microbatch of 4 contains 2 histories x {upper, lower} with shared template per history
    order_variants = set()
    for p in plans_full[:70]:
        for mb in p.microbatches:
            assert len(mb) == 4
            for pair_start in (0, 2):
                a, b = mb[pair_start], mb[pair_start + 1]
                assert a.history_id == b.history_id
                assert {a.goal_idx, b.goal_idx} == {0, 1}
                assert a.template_idx == b.template_idx
                order_variants.add((a.goal_idx, b.goal_idx))
    assert order_variants == {(0, 1), (1, 0)}  # both internal goal orders appear

    # Update 63 spans epoch 0 -> epoch 1 boundary (histories 496..504)!
    p63 = plans_full[62]
    assert p63.start_consumed_histories == 496
    assert p63.end_consumed_histories == 504
    # Resuming directly at start_update_idx=62 produces 100% identical plans for update 63..65
    plans_resumed, _ = build_b2_update_stream(
        labels_500, b2_cfg, sampler_seed=101, total_updates=65, micro_batch=4, grad_accum=4, start_update_idx=62
    )
    assert plans_resumed == plans_full[62:65]


# ── 3. Statistical Counterfactuals & Exhaustive GO Gate (P0.1, P0.2, P0.5) ──

def test_joint_root_bootstrap() -> None:
    """Astra Test 8: exact 0 pp on constant controller, exact 80 pp on 5-root unique fixture, proper joint-root CI."""
    # (a) 5-root unique winning action fixture -> M = I_5 -> S_actual=1.0, S_perm=0.2 -> exact 80.0 pp!
    labels_5 = _make_synthetic_labels(n_roots=5, split="val")
    preds_5 = []
    for r in labels_5:
        for g in (0, 1):
            sc = [-10.0] * 49
            win_i = r["action_success"][g].index(True)
            # Ensure ONLY this root's unique offset wins for this root
            r["action_success"][g] = [False] * 49
            unique_i = int(r["root_id"].split("_")[-1]) * 4 + (0 if r["variant"] == "neg" else 2) + g
            r["action_success"][g][unique_i] = True
            sc[unique_i] = 10.0
            preds_5.append(
                {
                    "root_id": r["root_id"],
                    "history_id": r["history_id"],
                    "goal_idx": g,
                    "scores_49": sc,
                }
            )
    rep5 = compute_video_permutation_specificity(preds_5, labels_5, n_permutations=2000, n_bootstrap=2000, seed=42)
    assert math.isclose(rep5["actual_success"], 1.0, abs_tol=1e-12)
    assert math.isclose(rep5["expected_permuted_success"], 0.2, abs_tol=1e-12)
    assert math.isclose(rep5["video_specificity_advantage_pp"], 80.0, abs_tol=1e-9)
    assert rep5["empirical_p_value"] > 0.0  # (1 + count) / (n + 1) never exact 0

    # (b) Constant controller -> exact 0.0 pp video specificity
    preds_const = [
        {"root_id": r["root_id"], "history_id": r["history_id"], "goal_idx": g, "scores_49": [1.0 if j == 24 else 0.0 for j in range(49)]}
        for r in labels_5
        for g in (0, 1)
    ]
    rep_c = compute_video_permutation_specificity(preds_const, labels_5, n_permutations=500, n_bootstrap=500, seed=42)
    assert math.isclose(rep_c["video_specificity_advantage_pp"], 0.0, abs_tol=1e-12)

    # (c) Imbalanced 2-category 200-root fixture (160 vs 40, Astra's exact P0.1 example!)
    labels_200 = _make_synthetic_labels(n_roots=200, split="val")
    preds_200 = []
    for r in labels_200:
        idx_num = int(r["root_id"].split("_")[-1])
        cat_action = 10 if idx_num < 160 else 35
        for g in (0, 1):
            r["action_success"][g] = [j == cat_action for j in range(49)]
            preds_200.append(
                {
                    "root_id": r["root_id"],
                    "history_id": r["history_id"],
                    "goal_idx": g,
                    "scores_49": [5.0 if j == cat_action else -5.0 for j in range(49)],
                }
            )
    rep200 = compute_video_permutation_specificity(preds_200, labels_200, n_permutations=2000, n_bootstrap=4000, seed=42)
    # Exact analytical delta = 1 - (0.8^2 + 0.2^2) = 0.32 = 32.0 pp; joint CI width must be ~12-14 pp (>10 pp)
    assert math.isclose(rep200["video_specificity_advantage_pp"], 32.0, abs_tol=1e-9)
    ci_width = rep200["ci95_high_pp"] - rep200["ci95_low_pp"]
    assert ci_width > 10.0, f"Joint-root bootstrap CI too narrow ({ci_width:.2f} pp) — donor uncertainty missing!"

    # Also verify goal-swap & dir-swap counterfactuals
    gs = compute_goal_swap_counterfactual(preds_5, labels_5, n_resamples=500, seed=42)
    assert math.isclose(gs["goal_swap_advantage_pp"], 100.0, abs_tol=1e-9)
    ds = compute_direction_swap_counterfactual(preds_5, labels_5, n_resamples=500, seed=42)
    assert math.isclose(ds["dir_swap_advantage_pp"], 100.0, abs_tol=1e-9)


def test_final_batch_parity_gate_and_exhaustive_decisions() -> None:
    """Astra Tests 9 & 10 + P0.2 integer boundary & duplicate detection + P0.5 strict INVALID_RUN."""
    b2_cfg, _ = load_b2_config("configs/gate_b2.yaml")

    def _base_inputs():
        tm = {
            "n_complete_roots": 200,
            "n_decisions": 800,
            "n_non_finite_records": 0,
            "overall_success": 0.65,
            "both_goals_disjoint_success": 0.45,
            "adjacent_action_pair_acc": 0.72,
        }
        bp = {
            "n_decisions": 800,
            "n_matched": 796,
            "n_success_primary": 480,
            "n_success_bs1": 484,
            "abs_success_diff_count": 4,
            "duplicate_keys": False,
            "key_mismatch": False,
            "argmax_match_rate": 796 / 800,
            "task_success_diff_pp": abs(480 / 800 - 484 / 800) * 100.0,  # 0.5000000000000004 in IEEE754!
        }
        gs = {"goal_swap_advantage_pp": 35.0, "ci95_low_pp": 28.0}
        vs = {"video_specificity_advantage_pp": 25.0, "ci95_low_pp": 18.0}
        tp = {"zero_drift": True, "frozen_llm_digest_unchanged": True}
        return tm, bp, gs, vs, tp

    # P0.2 exact 480/800 vs 484/800 boundary (0.5 pp) MUST pass in BOTH compare_prediction_batches AND evaluate_gate_b2_criteria!
    preds_a = []
    preds_b = []
    for i in range(800):
        hid = f"h_{i // 2:04d}"
        g = i % 2
        ok_a = i < 480
        ok_b = i < 484
        idx_a = 10 if i < 796 else 11
        idx_b = 10
        preds_a.append({"history_id": hid, "goal_idx": g, "chosen_idx": idx_a, "chosen_success": ok_a, "scores_49": [1.0 if j == idx_a else 0.0 for j in range(49)]})
        preds_b.append({"history_id": hid, "goal_idx": g, "chosen_idx": idx_b, "chosen_success": ok_b, "scores_49": [1.0 if j == idx_b else 0.0 for j in range(49)]})
    cmp_exact = compare_prediction_batches(preds_a, preds_b, min_argmax_match=0.99, max_success_diff_pp=0.5)
    assert cmp_exact["passed"] is True
    assert cmp_exact["abs_success_diff_count"] == 4
    assert cmp_exact["n_matched"] == 796

    # Duplicate key (801 records with 1 duplicate) MUST fail immediately!
    cmp_dup = compare_prediction_batches(preds_a + [preds_a[0]], preds_b, min_argmax_match=0.99, max_success_diff_pp=0.5)
    assert cmp_dup["passed"] is False
    assert cmp_dup["duplicate_keys"] is True

    # 1. All green (including exact 480 vs 484 integer parity!) -> GO_B2_SEMANTIC
    tm, bp, gs, vs, tp = _base_inputs()
    v = evaluate_gate_b2_criteria(
        task_metrics=tm, final_batch_parity=bp, goal_swap=gs, video_specificity=vs,
        train_sub_task_success=0.80, data_integrity_ok=True, b2_cfg=b2_cfg,
        text_preservation=tp, updates_executed=750, planned_total_updates=750,
    )
    assert v["decision"] == "GO_B2_SEMANTIC"
    assert v["gate_b2_passed"] is True
    assert v["failed_criteria"] == []

    # 2. Final batch parity fails (791/800 < 792) -> INVALID_NUMERICS
    tm, bp, gs, vs, tp = _base_inputs()
    bp["n_matched"] = 791
    bp["argmax_match_rate"] = 791 / 800
    assert evaluate_gate_b2_criteria(
        task_metrics=tm, final_batch_parity=bp, goal_swap=gs, video_specificity=vs,
        train_sub_task_success=0.80, data_integrity_ok=True, b2_cfg=b2_cfg,
        text_preservation=tp, updates_executed=750, planned_total_updates=750,
    )["decision"] == "INVALID_NUMERICS"

    # 2b. Final batch parity fails (5 net successes diff > 4) -> INVALID_NUMERICS
    tm, bp, gs, vs, tp = _base_inputs()
    bp["abs_success_diff_count"] = 5
    assert evaluate_gate_b2_criteria(
        task_metrics=tm, final_batch_parity=bp, goal_swap=gs, video_specificity=vs,
        train_sub_task_success=0.80, data_integrity_ok=True, b2_cfg=b2_cfg,
        text_preservation=tp, updates_executed=750, planned_total_updates=750,
    )["decision"] == "INVALID_NUMERICS"

    # 3. Missing/NaN train_sub, missing n_non_finite_records, text drift, frozen mutation, <750 updates, or planned_total_updates=None -> INVALID_RUN!
    for bad_case in ("none_train", "nan_train", "missing_nf", "text_drift", "frozen_mut", "short_updates", "none_planned", "missing_ci", "bad_data"):
        tm, bp, gs, vs, tp = _base_inputs()
        tr_s: float | None = 0.80
        ok_d = True
        upd_ex: int | None = 750
        upd_plan: int | None = 750
        if bad_case == "none_train":
            tr_s = None
        elif bad_case == "nan_train":
            tr_s = float("nan")
        elif bad_case == "missing_nf":
            del tm["n_non_finite_records"]
        elif bad_case == "text_drift":
            tp["zero_drift"] = False
        elif bad_case == "frozen_mut":
            tp["frozen_llm_digest_unchanged"] = False
        elif bad_case == "short_updates":
            upd_ex = 749
        elif bad_case == "none_planned":
            upd_ex = 749
            upd_plan = None
        elif bad_case == "missing_ci":
            gs["ci95_low_pp"] = None
        elif bad_case == "bad_data":
            ok_d = False
        res = evaluate_gate_b2_criteria(
            task_metrics=tm, final_batch_parity=bp, goal_swap=gs, video_specificity=vs,
            train_sub_task_success=tr_s, data_integrity_ok=ok_d, b2_cfg=b2_cfg,
            text_preservation=tp, updates_executed=upd_ex, planned_total_updates=upd_plan,
        )
        assert res["decision"] == "INVALID_RUN", f"Expected INVALID_RUN for {bad_case}, got {res['decision']}"

    # 4. Overfit diagnosis: train >= 85%, val < 45%
    tm, bp, gs, vs, tp = _base_inputs()
    tm["overall_success"] = 0.38
    assert evaluate_gate_b2_criteria(
        task_metrics=tm, final_batch_parity=bp, goal_swap=gs, video_specificity=vs,
        train_sub_task_success=0.92, data_integrity_ok=True, b2_cfg=b2_cfg,
        text_preservation=tp, updates_executed=750, planned_total_updates=750,
    )["decision"] == "OVERFIT_DIAGNOSIS"

    # 5. Kill frozen coupling: val < 30% AND train < 40%
    tm, bp, gs, vs, tp = _base_inputs()
    tm["overall_success"] = 0.22
    assert evaluate_gate_b2_criteria(
        task_metrics=tm, final_batch_parity=bp, goal_swap=gs, video_specificity=vs,
        train_sub_task_success=0.28, data_integrity_ok=True, b2_cfg=b2_cfg,
        text_preservation=tp, updates_executed=750, planned_total_updates=750,
    )["decision"] == "KILL_FROZEN_COUPLING"

    # 6. Goal integration failure
    tm, bp, gs, vs, tp = _base_inputs()
    tm["overall_success"] = 0.54
    gs["goal_swap_advantage_pp"] = 12.0
    assert evaluate_gate_b2_criteria(
        task_metrics=tm, final_batch_parity=bp, goal_swap=gs, video_specificity=vs,
        train_sub_task_success=0.70, data_integrity_ok=True, b2_cfg=b2_cfg,
        text_preservation=tp, updates_executed=750, planned_total_updates=750,
    )["decision"] == "NO_GO_GOAL_INTEGRATION"

    # 7. Video specificity failure
    tm, bp, gs, vs, tp = _base_inputs()
    tm["overall_success"] = 0.54
    vs["video_specificity_advantage_pp"] = 8.0
    assert evaluate_gate_b2_criteria(
        task_metrics=tm, final_batch_parity=bp, goal_swap=gs, video_specificity=vs,
        train_sub_task_success=0.70, data_integrity_ok=True, b2_cfg=b2_cfg,
        text_preservation=tp, updates_executed=750, planned_total_updates=750,
    )["decision"] == "NO_GO_VIDEO_INTEGRATION"

    # 8. Conditional GO B2.2: 50-60% with healthy goal, video, and adj
    tm, bp, gs, vs, tp = _base_inputs()
    tm["overall_success"] = 0.55
    assert evaluate_gate_b2_criteria(
        task_metrics=tm, final_batch_parity=bp, goal_swap=gs, video_specificity=vs,
        train_sub_task_success=0.72, data_integrity_ok=True, b2_cfg=b2_cfg,
        text_preservation=tp, updates_executed=750, planned_total_updates=750,
    )["decision"] == "CONDITIONAL_GO_B2_2"

    # 9. Edge cases -> NO_GO_REVIEW_REQUIRED
    tm, bp, gs, vs, tp = _base_inputs()
    tm["overall_success"] = 0.64
    tm["adjacent_action_pair_acc"] = 0.60
    assert evaluate_gate_b2_criteria(
        task_metrics=tm, final_batch_parity=bp, goal_swap=gs, video_specificity=vs,
        train_sub_task_success=0.75, data_integrity_ok=True, b2_cfg=b2_cfg,
        text_preservation=tp, updates_executed=750, planned_total_updates=750,
    )["decision"] == "NO_GO_REVIEW_REQUIRED"

    tm, bp, gs, vs, tp = _base_inputs()
    tm["overall_success"] = 0.29
    assert evaluate_gate_b2_criteria(
        task_metrics=tm, final_batch_parity=bp, goal_swap=gs, video_specificity=vs,
        train_sub_task_success=0.70, data_integrity_ok=True, b2_cfg=b2_cfg,
        text_preservation=tp, updates_executed=750, planned_total_updates=750,
    )["decision"] == "NO_GO_REVIEW_REQUIRED"

    # Unrounded check: 0.59999 must NOT round up to 0.60 GO!
    tm, bp, gs, vs, tp = _base_inputs()
    tm["overall_success"] = 0.59999
    assert evaluate_gate_b2_criteria(
        task_metrics=tm, final_batch_parity=bp, goal_swap=gs, video_specificity=vs,
        train_sub_task_success=0.70, data_integrity_ok=True, b2_cfg=b2_cfg,
        text_preservation=tp, updates_executed=750, planned_total_updates=750,
    )["decision"] == "CONDITIONAL_GO_B2_2"


def test_dynamic_cu_budget_guard_and_watchdog() -> None:
    import os
    import time

    b2_cfg, _ = load_b2_config("configs/gate_b2.yaml")
    spec = importlib.util.spec_from_file_location("colab_b2_train_job", Path("scripts/colab_b2_train_job.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Exact NVIDIA L4 passes: 4800s total = 4500s work + 300s margin (~3.67 CU <= 5.0 CU)
    l4_info = mod.compute_safe_runtime_cap_s(b2_cfg, gpu_name="NVIDIA L4, 23034 MiB")
    assert l4_info["effective_total_runtime_s"] == 4800
    assert l4_info["effective_work_runtime_s"] == 4500
    assert l4_info["worst_case_cu_including_margin"] <= 3.7

    # P0-B2: requesting 6000s MUST still be capped at YAML 4800s ceiling!
    l4_over = mod.compute_safe_runtime_cap_s(b2_cfg, gpu_name="NVIDIA L4, 23034 MiB", requested_total_runtime_s=6000)
    assert l4_over["effective_total_runtime_s"] == 4800
    assert l4_over["effective_work_runtime_s"] == 4500

    # Exact GPU token match REJECTS L40S and T4 (P0.8!)
    with pytest.raises(RuntimeError, match="GPU mismatch"):
        mod.compute_safe_runtime_cap_s(b2_cfg, gpu_name="NVIDIA L40S, 46068 MiB")
    with pytest.raises(RuntimeError, match="GPU mismatch"):
        mod.compute_safe_runtime_cap_s(b2_cfg, gpu_name="Tesla T4, 15360 MiB")

    # Explicitly configured A100 @ 6.0 CU/h is capped to 3000s total (2700s work + 300s margin = exact 5.0 CU)
    a100_cfg = json.loads(json.dumps(b2_cfg))
    a100_cfg["budget"]["required_gpu"] = "A100"
    a100_info = mod.compute_safe_runtime_cap_s(
        a100_cfg, gpu_name="NVIDIA A100-SXM4-40GB, 40960 MiB", requested_total_runtime_s=3600
    )
    assert a100_info["effective_total_runtime_s"] == 3000
    assert a100_info["effective_work_runtime_s"] == 2700
    assert a100_info["worst_case_cu_including_margin"] <= 5.0

    # Real watchdog MUST kill a sleeping subprocess promptly (P0.8!)
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        mod.run_cmd_with_watchdog(
            [sys.executable, "-c", "import time; time.sleep(5.0)"],
            env=dict(os.environ),
            work_deadline=time.monotonic() + 0.5,
        )
    assert (time.monotonic() - t0) < 2.5

    # Already-expired deadline raises TimeoutError immediately (never grants extra 60s!)
    with pytest.raises(TimeoutError):
        mod.run_cmd_with_watchdog(
            [sys.executable, "-c", "print('should not run')"],
            env=dict(os.environ),
            work_deadline=time.monotonic() - 1.0,
        )


# ── 4. PyTorch + Tiny-Qwen3 Dual-Stream, Gradient, Padding & Resume Tests ───

def _build_tiny_qwen3_policy(b2_cfg: dict[str, Any], ds_cfg: dict[str, Any], *, d_vis: int = 16, init_seed: int = 101, device: str = "cpu"):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from embodied_rl.b2.model import GateB2QwenPolicy

    torch.manual_seed(7)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=512,
    )
    llm = Qwen3ForCausalLM(cfg)
    tok = _WhitespaceTokenizer()
    small_b2 = json.loads(json.dumps(b2_cfg))
    small_b2["model"]["hidden_size"] = 32
    small_b2["model"]["projector_mid_dim"] = 16
    small_b2["model"]["motor_latent_dim"] = 16
    small_ds = json.loads(json.dumps(ds_cfg))
    small_ds["vision"]["spatial_pool_grid"] = 2
    small_ds["video"]["history_frames"] = 4  # n_time = 2 -> 2*2*2 = 8 visual tokens

    policy = GateB2QwenPolicy.from_config(
        small_b2,
        small_ds,
        d_vis=d_vis,
        device=device,
        llm_override=llm,
        tokenizer_override=tok,
        init_seed=init_seed,
    )
    return policy, small_b2, small_ds


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_parameter_count_exact_2557234() -> None:
    """Verify Astra's exact corrected parameter count (2,557,234 at D_vis=1024, H=2560)."""
    from embodied_rl.b1.model import build_visual_projector
    from embodied_rl.b2.interfaces import (
        build_action_decoder,
        build_motor_latent_encoder,
        build_motor_token_bank,
    )

    proj = build_visual_projector(d_vis=1024, hidden_size=2560, mid_dim=512, n_time=4, pool_grid=6)
    mtok = build_motor_token_bank(hidden_size=2560)
    menc = build_motor_latent_encoder(hidden_size=2560, latent_dim=256)
    adec = build_action_decoder("intercept_1d", latent_dim=256, n_actions=49)

    p_proj = sum(p.numel() for p in proj.parameters())
    p_mtok = sum(p.numel() for p in mtok.parameters())
    p_menc = sum(p.numel() for p in menc.parameters())
    p_adec = sum(p.numel() for p in adec.parameters())
    assert p_proj == 1_881_088
    assert p_mtok == 2_560
    assert p_menc == 660_736
    assert p_adec == 12_850
    assert p_proj + p_mtok + p_menc + p_adec == 2_557_234


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_frozen_backbone_input_gradients_and_text_preservation() -> None:
    """Astra Test 6 + anti-shortcut checks: frozen Qwen weights untouched, text logits 0.0 drift, input grads flow."""
    import torch

    from embodied_rl.b2.train import compute_b2_decision_losses

    b2_cfg, ds_cfg = load_b2_config("configs/gate_b2.yaml")
    policy, small_b2, _ = _build_tiny_qwen3_policy(b2_cfg, ds_cfg)

    audit = policy.trainable_parameter_audit()
    assert audit["llm_trainable_params"] == 0
    digest_before = policy.compute_frozen_llm_weight_digest()
    reg_qs = small_b2["prompts"]["language_regression_questions"]
    text_before = policy.forward_text_logits(reg_qs)

    # Anti-shortcut: context != None MUST be rejected
    with pytest.raises(ValueError, match="context=None"):
        policy.action_decoder.decode(torch.zeros(2, 16), context={"goal_id": 0})

    # Verify gradients flow through frozen backbone to VisualProjector AND ACTION_QUERY
    policy.train_mode()
    vis = torch.randn(2, 2, 2, 2, 16)
    instrs = [
        format_b2_goal_instruction(small_b2, "upper"),
        format_b2_goal_instruction(small_b2, "lower"),
    ]
    out = policy.forward_motor(vis, instrs)
    # Different goal text on same video changes motor logits!
    out_same_vis = policy.forward_motor(vis[:1].repeat(2, 1, 1, 1, 1), instrs)
    assert float((out_same_vis.logits[0] - out_same_vis.logits[1]).abs().max().item()) > 1e-6

    succ = torch.zeros(2, 49)
    succ[0, 10] = 1.0
    succ[1, 35] = 1.0
    losses = compute_b2_decision_losses(out.logits, out.offset_norm_pred, succ, OFFSETS_49)
    opt = torch.optim.AdamW(policy.parameter_groups(), lr=1e-2)
    opt.zero_grad()
    (losses["loss_total_per_item"].sum() / 2.0).backward()

    for mod_name, mod in (
        ("projector", policy.projector),
        ("motor_tokens", policy.motor_tokens),
        ("motor_encoder", policy.motor_encoder),
        ("action_decoder", policy.action_decoder),
    ):
        g_norm = math.sqrt(sum(float((p.grad ** 2).sum().item()) for p in mod.parameters() if p.grad is not None))
        assert math.isfinite(g_norm) and g_norm > 0.0, f"Zero or non-finite gradient in {mod_name}!"

    opt.step()
    # Frozen LLM weights & text-only lm_head logits remain 100% bit-identical!
    assert policy.compute_frozen_llm_weight_digest() == digest_before
    text_after = policy.forward_text_logits(reg_qs)
    assert float((text_after - text_before).abs().max().item()) == 0.0

    # P0-C: flipping 1 single bit in `model.layers.0.self_attn.q_proj.weight` MUST change the full streaming SHA-256!
    with torch.no_grad():
        q_param = dict(policy.llm.named_parameters())["model.layers.0.self_attn.q_proj.weight"]
        raw_u8 = q_param.data.view(torch.uint8).reshape(-1)
        raw_u8[0] = raw_u8[0] ^ 1
    digest_mutated = policy.compute_frozen_llm_weight_digest()
    assert digest_mutated != digest_before, "1-bit flip in layers.0.self_attn.q_proj.weight went undetected!"


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_motor_query_position_with_padding_and_batch_order() -> None:
    """Astra Test 7 + batch-order reversal: mixed prompt lengths with right-padding match bs=1 exactly."""
    import torch

    b2_cfg, ds_cfg = load_b2_config("configs/gate_b2.yaml")
    policy, _, _ = _build_tiny_qwen3_policy(b2_cfg, ds_cfg)
    policy.eval_mode()

    rng = np.random.default_rng(123)
    vis = torch.from_numpy(rng.standard_normal((4, 2, 2, 2, 16)).astype(np.float32))
    # Intentionally 4 strictly distinct prompt lengths to stress right-padding & query_positions!
    instrs = [
        "Up.",
        "Deflect the orange object into the green target nearest the top edge right now.",
        "Push lower target.",
        "Push the moving block carefully through the bottom green zone.",
    ]
    with torch.inference_mode():
        out_b4 = policy.forward_motor(vis, instrs)
        assert len(set(out_b4.query_positions)) == 4

        # Compare each item against batch_size=1
        for i in range(4):
            out_i = policy.forward_motor(vis[i : i + 1], [instrs[i]])
            diff = float((out_b4.logits[i] - out_i.logits[0]).abs().max().item())
            assert diff < 1e-5, f"Padding mismatch on item {i}: diff={diff}"

        # Reverse batch order & unreverse -> identical logits!
        out_rev = policy.forward_motor(vis.flip(0), list(reversed(instrs)))
        rev_diff = float((out_b4.logits - out_rev.logits.flip(0)).abs().max().item())
        assert rev_diff < 1e-5, f"Batch-order mismatch: diff={rev_diff}"


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_masked_loss_matches_full_batch_and_empty_microbatch() -> None:
    """Astra Tests 3 & 4: accumulated [4, 1, 0, 3] valid microbatches match single full-batch gradients identically."""
    import torch

    from embodied_rl.b2.train import B2DecisionSample, B2UpdatePlan, _step_one_update_plan, compute_b2_decision_losses

    b2_cfg, ds_cfg = load_b2_config("configs/gate_b2.yaml")
    policy_full, small_b2, _ = _build_tiny_qwen3_policy(b2_cfg, ds_cfg, init_seed=55)
    policy_acc, _, _ = _build_tiny_qwen3_policy(b2_cfg, ds_cfg, init_seed=55)

    rng = np.random.default_rng(99)
    # 16 decisions across 4 microbatches with valid counts [4, 1, 0, 3] = 8 valid total!
    valid_pattern = [
        [True, True, True, True],
        [True, False, False, False],
        [False, False, False, False],  # completely empty microbatch!
        [True, True, False, True],
    ]
    feats: dict[str, np.ndarray] = {}
    all_samples: list[B2DecisionSample] = []
    mbs: list[tuple[B2DecisionSample, ...]] = []
    for mb_i, pat in enumerate(valid_pattern):
        mb_list: list[B2DecisionSample] = []
        for j, is_ok in enumerate(pat):
            hid = f"h_{mb_i}_{j}"
            feats[hid] = rng.standard_normal((2, 2, 2, 16)).astype(np.float32)
            succ = [False] * 49
            if is_ok:
                succ[(mb_i * 7 + j * 3) % 49] = True
                succ[(mb_i * 7 + j * 3 + 1) % 49] = True
            s = B2DecisionSample(
                history_id=hid,
                root_id=f"r_{mb_i}_{j}",
                variant_dir="pos",
                goal_idx=j % 2,
                goal_name="upper" if j % 2 == 0 else "lower",
                template_idx=0,
                instruction=format_b2_goal_instruction(small_b2, "upper" if j % 2 == 0 else "lower"),
                action_offsets_mm=tuple(OFFSETS_49),
                action_success=tuple(succ),
                is_solvable=is_ok,
            )
            mb_list.append(s)
            all_samples.append(s)
        mbs.append(tuple(mb_list))

    # Full-batch reference gradient on policy_full
    policy_full.train_mode()
    vis_all = torch.from_numpy(np.stack([feats[s.history_id] for s in all_samples], axis=0))
    succ_all = torch.tensor([[1.0 if b else 0.0 for b in s.action_success] for s in all_samples], dtype=torch.float32)
    out_full = policy_full.forward_motor(vis_all, [s.instruction for s in all_samples])
    losses_full = compute_b2_decision_losses(out_full.logits, out_full.offset_norm_pred, succ_all, OFFSETS_49)
    assert losses_full["n_valid"] == 8
    (losses_full["loss_total_per_item"][losses_full["valid_mask"]].sum() / 8.0).backward()

    # Accumulated [4, 1, 0, 3] gradient on policy_acc (using exact same normalization)
    policy_acc.train_mode()
    for mb in mbs:
        if sum(1 for s in mb if s.is_solvable) == 0:
            continue
        vis_mb = torch.from_numpy(np.stack([feats[s.history_id] for s in mb], axis=0))
        succ_mb = torch.tensor([[1.0 if b else 0.0 for b in s.action_success] for s in mb], dtype=torch.float32)
        out_mb = policy_acc.forward_motor(vis_mb, [s.instruction for s in mb])
        losses_mb = compute_b2_decision_losses(out_mb.logits, out_mb.offset_norm_pred, succ_mb, OFFSETS_49)
        (losses_mb["loss_total_per_item"][losses_mb["valid_mask"]].sum() / 8.0).backward()

    max_grad_diff = 0.0
    for (n1, p1), (n2, p2) in zip(
        [(n, p) for m in (policy_full.projector, policy_full.motor_tokens, policy_full.motor_encoder, policy_full.action_decoder) for n, p in m.named_parameters()],
        [(n, p) for m in (policy_acc.projector, policy_acc.motor_tokens, policy_acc.motor_encoder, policy_acc.action_decoder) for n, p in m.named_parameters()],
        strict=True,
    ):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        max_grad_diff = max(max_grad_diff, float((p1.grad - p2.grad).abs().max().item()))
    assert max_grad_diff < 1e-5, f"Accumulated masked grad differed from full batch by {max_grad_diff}!"

    # All-empty update (n_valid == 0) must skip optimizer.step() and scheduler.step() cleanly with zero NaN
    empty_mb = mbs[2]
    empty_plan = B2UpdatePlan(
        update_idx=1,
        microbatches=(empty_mb,),
        n_valid_decisions=0,
        start_consumed_histories=0,
        end_consumed_histories=2,
        effective_epoch_end=0.1,
    )
    opt = torch.optim.AdamW(policy_acc.parameter_groups(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 1.0 / (s + 1))
    before_dig = policy_acc.compute_trainable_weight_digest()
    lr_before = opt.param_groups[0]["lr"]
    st = _step_one_update_plan(
        policy_acc,
        empty_plan,
        feats,
        offset_scale_mm=144.0,
        offset_weight=0.5,
        smooth_l1_beta=0.1,
        optimizer=opt,
        scheduler=sched,
        grad_clip=1.0,
    )
    assert st["skipped"] is True
    assert policy_acc.compute_trainable_weight_digest() == before_dig
    assert opt.param_groups[0]["lr"] == lr_before


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_resume_across_epoch_boundary_and_control1_smoke(tmp_path: Path) -> None:
    """Astra Test 5: crash-resume across exact mid-update epoch boundary produces identical final weights."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from embodied_rl.b2.train import train_b2_policy

    b2_cfg, ds_cfg = load_b2_config("configs/gate_b2.yaml")
    # 6 pairs = 12 histories = 24 decisions/epoch. With micro_batch=4, grad_accum=4 -> 8 histories/update!
    # Update 1 consumes histories 0..8; Update 2 consumes histories 8..16 (CROSSES epoch 0 -> epoch 1 at history 12!).
    # Crashing at update 1 and resuming across update 2 -> 3 directly tests mid-update epoch-boundary resume!
    tr_labels = _make_synthetic_labels(n_roots=6, split="train")
    va_labels = _make_synthetic_labels(n_roots=4, split="val")
    rng = np.random.default_rng(2026)
    tr_feats = {r["history_id"]: rng.standard_normal((2, 2, 2, 16)).astype(np.float32) for r in tr_labels}
    va_feats = {r["history_id"]: rng.standard_normal((2, 2, 2, 16)).astype(np.float32) for r in va_labels}
    meta_tr = {"clip_mode": "full", "dataset_hash": "932a8ea02942", "split": "train", "n_time": 2, "pool_grid": 2, "d_vis": 16, "shards": {}}
    meta_va = {"clip_mode": "full", "dataset_hash": "932a8ea02942", "split": "val", "n_time": 2, "pool_grid": 2, "d_vis": 16, "shards": {}}

    small_b2 = json.loads(json.dumps(b2_cfg))
    small_b2["pinned_references"] = {"require_pinned_references": False}
    small_b2["model"].update({"hidden_size": 32, "projector_mid_dim": 16, "motor_latent_dim": 16})
    small_b2["training"].update(
        {
            "n_pairs": 6,
            "total_updates": 3,
            "micro_batch": 4,
            "grad_accum": 4,
            "checkpoint_every_updates": 1,
            "eval_updates": [],
            "intermediate_val_pairs": 4,
            "train_eval_pairs": 4,
            "min_warmup_updates": 2,
        }
    )
    small_ds = json.loads(json.dumps(ds_cfg))
    small_ds["vision"]["spatial_pool_grid"] = 2
    small_ds["video"]["history_frames"] = 4

    def _fresh_tiny_llm():
        torch.manual_seed(77)
        return Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=256,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=512,
            )
        )

    tok = _WhitespaceTokenizer()
    dir_uninterrupted = tmp_path / "run_full"
    dir_resumed = tmp_path / "run_resumed"

    doc_full = train_b2_policy(
        small_b2,
        small_ds,
        run_dir=dir_uninterrupted,
        run_smoke_first=False,
        resume=False,
        device="cpu",
        llm_override=_fresh_tiny_llm(),
        tokenizer_override=tok,
        train_labels_override=tr_labels,
        val_labels_override=va_labels,
        train_feats_override=(tr_feats, meta_tr),
        val_feats_override=(va_feats, meta_va),
    )

    # Phase 1: crash right after update 1 (consumed_histories=8, right BEFORE epoch-crossing update 2!)
    train_b2_policy(
        small_b2,
        small_ds,
        run_dir=dir_resumed,
        run_smoke_first=False,
        max_updates_override=1,
        resume=False,
        device="cpu",
        llm_override=_fresh_tiny_llm(),
        tokenizer_override=tok,
        train_labels_override=tr_labels,
        val_labels_override=va_labels,
        train_feats_override=(tr_feats, meta_tr),
        val_feats_override=(va_feats, meta_va),
    )
    # Phase 2: resume from ckpt_latest across epoch boundary (update 2 crosses 12 histories) to update 3
    doc_res = train_b2_policy(
        small_b2,
        small_ds,
        run_dir=dir_resumed,
        run_smoke_first=False,
        resume=True,
        device="cpu",
        llm_override=_fresh_tiny_llm(),
        tokenizer_override=tok,
        train_labels_override=tr_labels,
        val_labels_override=va_labels,
        train_feats_override=(tr_feats, meta_tr),
        val_feats_override=(va_feats, meta_va),
    )

    assert doc_full["updates_completed"] == doc_res["updates_completed"] == 3
    assert doc_full["consumed_histories"] == doc_res["consumed_histories"] == 24
    # Exact bit-identical final predictions after crossing the epoch boundary via resume!
    p_full = [json.loads(l) for l in (dir_uninterrupted / "predictions_val_final.jsonl").read_text().splitlines() if l.strip()]
    p_res = [json.loads(l) for l in (dir_resumed / "predictions_val_final.jsonl").read_text().splitlines() if l.strip()]
    cmp = compare_prediction_batches(p_full, p_res, min_argmax_match=1.0, max_success_diff_pp=0.0)
    assert cmp["argmax_match_rate"] == 1.0
    assert cmp["max_logit_diff"] < 1e-5

    # Resuming with another frozen LLM must be refused, even though all trainable weights load fine.
    other_llm = _fresh_tiny_llm()
    with torch.no_grad():
        other_llm.model.layers[0].mlp.up_proj.weight[0, 0] += 1.0
    with pytest.raises(RuntimeError, match="frozen LLM weights differ"):
        train_b2_policy(
            small_b2,
            small_ds,
            run_dir=dir_resumed,
            run_smoke_first=False,
            resume=True,
            device="cpu",
            llm_override=other_llm,
            tokenizer_override=tok,
            train_labels_override=tr_labels,
            val_labels_override=va_labels,
            train_feats_override=(tr_feats, meta_tr),
            val_feats_override=(va_feats, meta_va),
        )


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_control1_smoke_end_to_end_and_modular_reload(tmp_path: Path) -> None:
    """Verify full Control 1 smoke gate (overfit, 0.0 text drift, modular reload, bs=1 vs bs=4 parity)."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from embodied_rl.b2.train import run_b2_coupling_smoke

    b2_cfg, ds_cfg = load_b2_config("configs/gate_b2.yaml")
    # 4 both-goals-solvable histories (8 decisions) with strongly separable features so tiny CPU Qwen overfits fast!
    tr_labels = _make_synthetic_labels(n_roots=2, split="train")
    va_labels = _make_synthetic_labels(n_roots=2, split="val")
    tr_feats = {}
    for idx, r in enumerate(tr_labels):
        arr = np.zeros((2, 2, 2, 16), dtype=np.float32)
        arr[..., idx % 16] = 3.0 if r["variant"] == "pos" else -3.0
        arr[..., (idx + 4) % 16] = float(idx + 1)
        tr_feats[r["history_id"]] = arr
    va_feats = {
        r["history_id"]: np.full((2, 2, 2, 16), 0.5 if r["variant"] == "pos" else -0.5, dtype=np.float32)
        for r in va_labels
    }

    small_b2 = json.loads(json.dumps(b2_cfg))
    small_b2["model"].update({"hidden_size": 32, "projector_mid_dim": 32, "motor_latent_dim": 32})
    small_b2["training"].update({"lr_projector": 1e-2, "lr_motor_head": 2e-2, "micro_batch": 4})
    small_b2["controls"].update(
        {
            "smoke_n_solvable_decisions": 8,
            "smoke_max_updates": 120,
            "smoke_min_overfit_success": 0.90,
            "smoke_batch_parity_pairs": 2,
            "smoke_batch_parity_min_match": 1.0,
        }
    )
    small_ds = json.loads(json.dumps(ds_cfg))
    small_ds["vision"]["spatial_pool_grid"] = 2
    small_ds["video"]["history_frames"] = 4

    torch.manual_seed(11)
    tiny_llm = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=512,
        )
    )
    rep = run_b2_coupling_smoke(
        small_b2,
        small_ds,
        tr_labels,
        tr_feats,
        va_labels,
        va_feats,
        out_dir=tmp_path / "smoke",
        device="cpu",
        llm_override=tiny_llm,
        tokenizer_override=_WhitespaceTokenizer(),
    )
    assert rep["smoke_passed"] is True, f"Smoke failed: {rep['failed_checks']}"
    assert rep["final_overfit_success"] >= 0.90
    assert rep["text_logit_max_abs_diff"] == 0.0
    assert rep["reload_max_logit_diff"] <= 1e-5
    assert rep["smoke_batch_parity"]["argmax_match_rate"] == 1.0
    for comp in ("projector.pt", "motor_tokens.pt", "motor_encoder.pt", "action_decoder.pt", "audit.json"):
        assert (tmp_path / "smoke" / "smoke_ckpt" / comp).exists()


@pytest.mark.parametrize("nb_path", ["notebooks/gate_b2_pilot.ipynb", "notebooks/gate_b2_2_scale.ipynb"])
def test_b2_pilot_notebook_structure_and_guards(nb_path: str) -> None:
    """Verify each Colab launcher notebook contains all required L4, Drive-owner, attempt_id, pinned tar SHA, and bounded-unassign guards."""
    import re

    if not Path(nb_path).exists():
        pytest.skip("Launcher notebook is not packed inside the archive it SHA-256 pins")
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert 'REQUIRED_GPU = "L4"' in src
    assert "DRIVE_GUARD_SHA256" in src
    assert ".drive_owner_guard.json" in src
    m = re.search(r'EXPECTED_SRC_TAR_SHA256\s*=\s*"([0-9a-f]{64})"', src)
    assert m is not None, f"{nb_path} must pin a valid 64-hex EXPECTED_SRC_TAR_SHA256!"
    assert "ATTEMPT_ID" in src
    assert "STALE job_verification.json" in src
    assert "SMOKE_FAILED" in src
    assert "ERROR_UNASSIGN_GRACE_S" in src
    assert "colab_b2_train_job.py" in src
    assert "job_verification.json" in src
    assert "runtime.unassign()" in src


def test_generation_checkpoint_restore_and_tamper_detection(tmp_path: Path) -> None:
    """P0.10: verified checkpoint generations publish atomically and reject 1-byte tampering on restore."""
    spec_g = importlib.util.spec_from_file_location("gate_b2_cli", Path("scripts/gate_b2.py"))
    spec_r = importlib.util.spec_from_file_location("colab_b2_train_job", Path("scripts/colab_b2_train_job.py"))
    assert spec_g and spec_g.loader and spec_r and spec_r.loader
    cli_mod = importlib.util.module_from_spec(spec_g)
    run_mod = importlib.util.module_from_spec(spec_r)
    spec_g.loader.exec_module(cli_mod)
    spec_r.loader.exec_module(run_mod)

    src_ckpt = tmp_path / "local_ckpt"
    src_ckpt.mkdir()
    req_files = ("projector.pt", "motor_tokens.pt", "motor_encoder.pt", "action_decoder.pt", "audit.json", "trainer_state.pt")
    for fname in req_files:
        (src_ckpt / fname).write_bytes(f"payload_{fname}_v1".encode("utf-8"))

    drive_run = tmp_path / "drive_run"
    man = cli_mod._sync_ckpt_generation_verified(src_ckpt, drive_run, 150, attempt_id="att_001")
    assert man["generation"] == "gen_0001"
    assert (drive_run / "checkpoints" / "latest_verified.json").exists()

    restored_dir = tmp_path / "restored_ckpt"
    restored_man = run_mod.restore_verified_generation_checkpoint(drive_run, restored_dir)
    assert restored_man is not None and restored_man["global_update"] == 150
    for fname in req_files:
        assert (restored_dir / fname).read_bytes() == (src_ckpt / fname).read_bytes()

    # Tamper 1 byte in gen_0001/motor_encoder.pt -> restore MUST raise RuntimeError!
    (drive_run / "checkpoints" / "gen_0001" / "motor_encoder.pt").write_bytes(b"CORRUPTED")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        run_mod.restore_verified_generation_checkpoint(drive_run, tmp_path / "restored_bad")


def test_runner_negative_sync_fail_and_smoke_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P0-A, P0-B1, P0.9 & P1: protects existing Drive runs, kills SIGTERM-ignoring children, returns rc=2 on SYNC_FAILED, and runs real SMOKE_FAILED."""
    import os
    import shutil
    import time

    spec_r = importlib.util.spec_from_file_location("colab_b2_train_job", Path("scripts/colab_b2_train_job.py"))
    assert spec_r and spec_r.loader
    run_mod = importlib.util.module_from_spec(spec_r)
    spec_r.loader.exec_module(run_mod)

    # 1. P0-B1: SIGTERM-ignoring child process MUST be SIGKILLed even when parent exits immediately on SIGTERM!
    child_pid_file = tmp_path / "stubborn_child.pid"
    parent_script = (
        "import os, signal, subprocess, sys, time\n"
        f"pid_file = {str(child_pid_file)!r}\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'])\n"
        "open(pid_file, 'w').write(str(child.pid))\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        "time.sleep(30)\n"
    )
    with pytest.raises(TimeoutError):
        run_mod.run_cmd_with_watchdog(
            [sys.executable, "-c", parent_script],
            env=dict(os.environ),
            work_deadline=time.monotonic() + 0.6,
        )
    assert child_pid_file.exists()
    child_pid = int(child_pid_file.read_text().strip())
    # Give OS a tiny moment to reap, then verify child_pid is truly dead (ProcessLookupError)
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)

    # 2. P0-A: Rejected restart (and startup failure) MUST leave every existing Drive run file 100% byte-identical!
    repo_root = Path.cwd().resolve()
    fake_drive = tmp_path / "drive_p0a"
    run_name = "protected_existing_run"
    existing_drive_run = fake_drive / "runs_b2" / "train" / run_name
    (existing_drive_run / "checkpoints" / "gen_0001").mkdir(parents=True)
    orig_blobs = {
        "job_verification.json": b'{"attempt_id": "orig_ok", "run_status": "COMPLETED"}',
        "status.json": b'{"ok": true, "run_status": "COMPLETED"}',
        "b2_train_reports.tar.gz": b"ORIGINAL_REPORT_ARCHIVE_BYTES",
        "gate_b2_summary.json": b'{"gate_b2_verdict": {"decision": "GO_B2_SEMANTIC"}}',
        "checkpoints/gen_0001/audit.json": b'{"gen": 1}',
    }
    for rel, blob in orig_blobs.items():
        (existing_drive_run / rel).write_bytes(blob)

    monkeypatch.setenv("B2_REPO_DIR", str(repo_root))
    monkeypatch.setenv("B2_DRIVE_CACHE", str(fake_drive))
    monkeypatch.setenv("B2_CONFIG", "configs/gate_b2.yaml")
    monkeypatch.setenv("B2_RUN_NAME", run_name)
    monkeypatch.setenv("B2_ATTEMPT_ID", "att_rejected_restart")
    monkeypatch.setenv("B2_SKIP_INSTALL", "1")
    monkeypatch.setenv("B2_RUN_TESTS", "0")
    monkeypatch.setenv("B2_ALLOW_DRIVE_RESUME", "0")
    monkeypatch.setenv("B2_GPU_NAME_OVERRIDE", "NVIDIA L4, 23034 MiB")
    monkeypatch.setenv("B2_MAX_RUNTIME_S", "600")
    monkeypatch.setenv("B2_SHUTDOWN_MARGIN_S", "60")
    try:
        rc_rej = run_mod.main()
        assert rc_rej == 1
        # Every single original file in existing_drive_run MUST remain byte-identical!
        for rel, blob in orig_blobs.items():
            assert (existing_drive_run / rel).read_bytes() == blob, f"Existing file {rel} was overwritten!"
        # Diagnostics were safely isolated in failed_attempts/
        iso_ver = fake_drive / "runs_b2" / "failed_attempts" / f"{run_name}_att_rejected_restart" / "job_verification.json"
        assert iso_ver.exists()
        iv = json.loads(iso_ver.read_text())
        assert iv["drive_run_claimed"] is False
        assert iv["run_status"] == "STARTUP_FAILED"
    finally:
        created_p0a = repo_root / "runs" / "b2" / "train" / run_name
        if created_p0a.exists():
            shutil.rmtree(created_p0a)

    # 3. P0.9: SYNC_FAILED must return exit code 2 (never 0!)
    sync_run = "neg_sync_test"
    monkeypatch.setenv("B2_RUN_NAME", sync_run)
    monkeypatch.setenv("B2_ATTEMPT_ID", "att_sync_fail")
    monkeypatch.setenv("B2_GPU_NAME_OVERRIDE", "Tesla T4, 15360 MiB")
    monkeypatch.setattr(run_mod, "_sync_b2_run_to_drive", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("Simulated Drive I/O failure")))
    monkeypatch.setattr(run_mod.time, "sleep", lambda _s: None)
    try:
        rc_sync = run_mod.main()
        assert rc_sync == 2, f"SYNC_FAILED must return exit code 2 (never 0!), got {rc_sync}"
    finally:
        created_sync = repo_root / "runs" / "b2" / "train" / sync_run
        if created_sync.exists():
            shutil.rmtree(created_sync)

    # 4. P1: Real end-to-end SMOKE_FAILED execution through colab_b2_train_job.main()
    monkeypatch.undo()
    spec_r2 = importlib.util.spec_from_file_location("colab_b2_train_job_smoke", Path("scripts/colab_b2_train_job.py"))
    assert spec_r2 and spec_r2.loader
    rm_smoke = importlib.util.module_from_spec(spec_r2)
    spec_r2.loader.exec_module(rm_smoke)

    smoke_drive = tmp_path / "drive_smoke"
    ds_root = smoke_drive / "data_b1" / "932a8ea02942"
    (ds_root / "features").mkdir(parents=True)
    # Create minimal dummy split tars (monkeypatching canonical verify to pass so we hit the mocked train command)
    import tarfile
    for sp in ("train", "val"):
        tp = ds_root / f"splits_{sp}.tar"
        with tarfile.open(tp, "w") as tf:
            pass
    smoke_run = "neg_smoke_e2e_test"
    monkeypatch.setenv("B2_REPO_DIR", str(repo_root))
    monkeypatch.setenv("B2_DRIVE_CACHE", str(smoke_drive))
    monkeypatch.setenv("B2_CONFIG", "configs/gate_b2.yaml")
    monkeypatch.setenv("B2_RUN_NAME", smoke_run)
    monkeypatch.setenv("B2_ATTEMPT_ID", "att_smoke_e2e")
    monkeypatch.setenv("B2_SKIP_INSTALL", "1")
    monkeypatch.setenv("B2_RUN_TESTS", "0")
    monkeypatch.setenv("B2_REQUIRE_B1_REFS", "0")
    monkeypatch.setenv("B2_GPU_NAME_OVERRIDE", "NVIDIA L4, 23034 MiB")
    monkeypatch.setenv("B2_MAX_RUNTIME_S", "600")
    monkeypatch.setenv("B2_SHUTDOWN_MARGIN_S", "60")

    import embodied_rl.b1.dataset as b1_ds
    monkeypatch.setattr(b1_ds, "verify_splits_against_canonical_reference", lambda *_a, **_kw: {"verified": True, "errors": []})

    def _fake_run_cmd(cmd, **_kw):
        if "scripts/gate_b2.py" in cmd:
            out_idx = cmd.index("--out-dir") + 1
            out_d = Path(cmd[out_idx]) / "smoke_control1"
            out_d.mkdir(parents=True, exist_ok=True)
            (out_d / "smoke_control1_report.json").write_text(
                json.dumps({"smoke_passed": False, "failed_checks": ["overfit_ge_threshold"]}), encoding="utf-8"
            )
            raise RuntimeError("Command failed (rc=1): scripts/gate_b2.py train")

    monkeypatch.setattr(rm_smoke, "run_cmd_with_watchdog", _fake_run_cmd)
    try:
        rc_sm = rm_smoke.main()
        assert rc_sm == 1
        ver_sm = smoke_drive / "runs_b2" / "train" / smoke_run / "job_verification.json"
        assert ver_sm.exists()
        vs_doc = json.loads(ver_sm.read_text())
        assert vs_doc["attempt_id"] == "att_smoke_e2e"
        assert vs_doc["run_status"] == "SMOKE_FAILED"
        assert vs_doc["drive_sync_verified"] is True
        assert vs_doc["drive_run_claimed"] is True
    finally:
        created_sm = repo_root / "runs" / "b2" / "train" / smoke_run
        if created_sm.exists():
            shutil.rmtree(created_sm)


def test_reproducible_gzip_archive_packaging(tmp_path: Path) -> None:
    """P1: packing the source archive twice produces 100% byte-identical SHA-256 (normalized gzip header)."""
    spec_p = importlib.util.spec_from_file_location("pack_b2_src_tar", Path("scripts/pack_b2_src_tar.py"))
    assert spec_p and spec_p.loader
    pmod = importlib.util.module_from_spec(spec_p)
    spec_p.loader.exec_module(pmod)

    m1 = pmod.pack_b2_archive(Path.cwd(), tmp_path / "a1.tar.gz")
    m2 = pmod.pack_b2_archive(Path.cwd(), tmp_path / "a2.tar.gz")
    assert m1["sha256"] == m2["sha256"]
    assert m1["size_bytes"] == m2["size_bytes"]


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_b2_real_disk_cache_loading_integration(tmp_path: Path) -> None:
    """P0.6: real on-disk split + sharded FP16 vision cache integration test WITHOUT feature overrides."""
    import hashlib
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from embodied_rl.b1.dataset import compute_dataset_hash
    from embodied_rl.b1.vision import compute_manifest_fingerprint, compute_vision_cache_key
    from embodied_rl.b2.train import train_b2_policy

    b2_cfg, ds_cfg = load_b2_config("configs/gate_b2.yaml")
    small_ds = json.loads(json.dumps(ds_cfg))
    small_ds["data_root"] = str(tmp_path / "data_b1")
    small_ds["vision"]["spatial_pool_grid"] = 2
    small_ds["video"]["history_frames"] = 4  # n_time = 2
    ds_hash = compute_dataset_hash(small_ds)
    ds_dir = Path(small_ds["data_root"]) / ds_hash

    rng = np.random.default_rng(1234)
    pinned: dict[str, Any] = {"require_pinned_references": True}
    for sp, n_roots in (("train", 4), ("val", 2)):
        sp_dir = ds_dir / "splits" / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        lbls = _make_synthetic_labels(n_roots=n_roots, split=sp)
        (sp_dir / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in lbls) + "\n", encoding="utf-8")
        man_rows = [
            {
                "history_id": r["history_id"],
                "root_id": r["root_id"],
                "split": sp,
                "variant": r["variant"],
                "pair_kind": "lateral",
                "clip_hash": hashlib.sha256(r["history_id"].encode("utf-8")).hexdigest()[:16],
            }
            for r in lbls
        ]
        (sp_dir / "manifest.jsonl").write_text("\n".join(json.dumps(m) for m in man_rows) + "\n", encoding="utf-8")
        fp = compute_manifest_fingerprint(man_rows, split_dir=sp_dir)
        ckey = compute_vision_cache_key(small_ds, sp, clip_mode="full", pool_grid=2, manifest_fingerprint=fp)
        cdir = ds_dir / "features" / ckey
        cdir.mkdir(parents=True, exist_ok=True)
        hids = [r["history_id"] for r in lbls]
        feats_arr = rng.standard_normal((len(hids), 2, 2, 2, 16)).astype(np.float16)
        sh_path = cdir / "shard_0000.npz"
        np.savez(sh_path, features=feats_arr, history_ids=np.array(hids))
        sh_sha = hashlib.sha256(sh_path.read_bytes()).hexdigest()
        shards_sha = hashlib.sha256(json.dumps([["shard_0000.npz", sh_sha]], separators=(",", ":")).encode("utf-8")).hexdigest()
        idx_doc = {
            "cache_key": ckey,
            "dataset_hash": ds_hash,
            "manifest_fingerprint": fp,
            "split": sp,
            "clip_mode": "full",
            "backbone": small_ds["vision"]["backbone"],
            "hub_revision": small_ds["vision"]["hub_revision"],
            "n_time": 2,
            "pool_grid": 2,
            "d_vis": 16,
            "dtype": "float16",
            "total_clips": len(hids),
            "shards": {"shard_0000.npz": {"sha256": sh_sha, "count": len(hids)}},
        }
        (cdir / "index.json").write_text(json.dumps(idx_doc, indent=2), encoding="utf-8")

        if sp == "train":
            dsub = compute_selected_subset_digest(lbls, n_pairs=4)
            pinned["train_selected_root_ids_sha256"] = dsub["selected_root_ids_sha256"]
            pinned["train_selected_history_ids_sha256"] = dsub["selected_history_ids_sha256"]
            pinned["train_selected_action_success_matrix_sha256"] = dsub["selected_action_success_matrix_sha256"]
            pinned["train_full_manifest_fingerprint"] = fp
            pinned["train_full_shards_sha256"] = shards_sha
        else:
            pinned["val_action_success_matrix_sha256"] = compute_action_success_matrix_sha256(lbls)
            pinned["val_full_manifest_fingerprint"] = fp
            pinned["val_full_shards_sha256"] = shards_sha

    small_b2 = json.loads(json.dumps(b2_cfg))
    small_b2["expected_dataset_hash"] = ds_hash
    small_b2["pinned_references"] = pinned
    small_b2["model"].update({"hidden_size": 32, "projector_mid_dim": 16, "motor_latent_dim": 16})
    small_b2["training"].update(
        {
            "n_pairs": 4,
            "total_updates": 2,
            "micro_batch": 4,
            "grad_accum": 2,
            "checkpoint_every_updates": 2,
            "eval_updates": [],
            "intermediate_val_pairs": 2,
            "train_eval_pairs": 2,
            "min_warmup_updates": 1,
        }
    )

    torch.manual_seed(3)
    tiny_llm = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=512,
        )
    )
    # Calls train_b2_policy with ZERO overrides -> exercises real resolve_vision_cache_dir(out_dir=ds_dir) & disk loading!
    doc = train_b2_policy(
        small_b2,
        small_ds,
        run_dir=tmp_path / "disk_run",
        run_smoke_first=False,
        resume=False,
        device="cpu",
        llm_override=tiny_llm,
        tokenizer_override=_WhitespaceTokenizer(),
    )
    assert doc["updates_executed"] == 2
    assert (tmp_path / "disk_run" / "data_binding_verify.json").exists()
    db_doc = json.loads((tmp_path / "disk_run" / "data_binding_verify.json").read_text(encoding="utf-8"))
    assert db_doc["verified"] is True
    assert db_doc["require_pinned_references"] is True


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_cuda_or_cpu_device_forward_and_gradients() -> None:
    """P1: exercises CUDA BF16 + FP32 motor head + activation checkpointing on GPU (and CPU locally)."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from embodied_rl.b2.model import GateB2QwenPolicy
    from embodied_rl.b2.train import compute_b2_decision_losses

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    b2_cfg, ds_cfg = load_b2_config("configs/gate_b2.yaml")
    small_b2 = json.loads(json.dumps(b2_cfg))
    small_b2["pinned_references"] = {"require_pinned_references": False}
    small_b2["model"].update({"hidden_size": 32, "projector_mid_dim": 16, "motor_latent_dim": 16})
    small_ds = json.loads(json.dumps(ds_cfg))
    small_ds["vision"]["spatial_pool_grid"] = 2
    small_ds["video"]["history_frames"] = 4

    torch.manual_seed(19)
    llm = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=512,
        )
    ).to(device=dev, dtype=dtype)
    policy = GateB2QwenPolicy.from_config(
        small_b2,
        small_ds,
        d_vis=16,
        device=dev,
        llm_override=llm,
        tokenizer_override=_WhitespaceTokenizer(),
        init_seed=19,
    )
    policy.train_mode()
    vis = torch.randn(2, 2, 2, 2, 16)
    instrs = [format_b2_goal_instruction(small_b2, "upper"), format_b2_goal_instruction(small_b2, "lower")]
    out = policy.forward_motor(vis, instrs)
    assert out.logits.dtype == torch.float32
    assert out.offset_norm_pred.dtype == torch.float32
    succ = torch.zeros(2, 49)
    succ[0, 12] = 1.0
    succ[1, 36] = 1.0
    losses = compute_b2_decision_losses(out.logits, out.offset_norm_pred, succ, OFFSETS_49)
    (losses["loss_total_per_item"].sum() / 2.0).backward()
    for mod in (policy.projector, policy.motor_tokens, policy.motor_encoder, policy.action_decoder):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0 for p in mod.parameters())


def test_compare_prediction_batches_logs_detailed_disagreements() -> None:
    """Astra Option A diagnostic contract: every disagreeing decision logs both offsets, distance, and top-2 margins."""
    def _rec(hid: str, g: int, idx: int, top1: float, top2: float, ok: bool) -> dict[str, Any]:
        scores = [-5.0] * 49
        scores[idx] = top1
        scores[(idx + 1) % 49] = top2
        return {
            "root_id": "r0",
            "history_id": hid,
            "goal_idx": g,
            "goal_name": "upper" if g == 0 else "lower",
            "chosen_idx": idx,
            "chosen_offset_mm": OFFSETS_49[idx],
            "chosen_success": ok,
            "scores_49": scores,
        }

    preds_primary = [
        _rec("h0", 0, 10, 2.0, 1.5, True),
        _rec("h0", 1, 20, 1.2, 1.1, False),
    ]
    preds_ref = [
        _rec("h0", 0, 10, 2.0, 1.5, True),
        _rec("h0", 1, 22, 1.3, 1.0, True),
    ]
    rep = compare_prediction_batches(preds_primary, preds_ref, min_argmax_match=1.0, max_success_diff_pp=0.0)
    assert rep["passed"] is False
    assert rep["n_matched"] == 1
    assert rep["n_disagreements"] == 1
    assert len(rep["disagreements"]) == 1
    d = rep["disagreements"][0]
    assert d["history_id"] == "h0"
    assert d["goal_idx"] == 1
    assert d["chosen_offset_primary_mm"] == OFFSETS_49[20]
    assert d["chosen_offset_ref_mm"] == OFFSETS_49[22]
    assert d["abs_offset_diff_mm"] == abs(OFFSETS_49[20] - OFFSETS_49[22]) == 12
    assert math.isclose(d["top1_top2_margin_primary"], 0.1, abs_tol=1e-9)
    assert math.isclose(d["top1_top2_margin_ref"], 0.3, abs_tol=1e-9)
    assert d["success_primary"] is False
    assert d["success_ref"] is True
    assert d["max_decision_logit_diff"] > 6.0


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_eval_precision_context_restores_cuda_flags_and_checks_sdpa() -> None:
    """Astra Option A: strict BF16 flags apply inside eval context and restore cleanly (even on error); Qwen uses SDPA."""
    import torch

    from embodied_rl.b2.evaluate import (
        b2_eval_precision_context,
        capture_cuda_precision_state,
        inspect_llm_attention_implementation,
    )

    b2_cfg, ds_cfg = load_b2_config("configs/gate_b2.yaml")
    policy, _, _ = _build_tiny_qwen3_policy(b2_cfg, ds_cfg)
    attn_info = inspect_llm_attention_implementation(policy)
    assert attn_info["attn_implementation"] == "sdpa"
    assert attn_info["uses_sdpa"] is True

    # Set both CUDA reduction flags to True before entering to prove toggling -> False -> restoration to True
    orig_state = capture_cuda_precision_state()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)
    try:
        # 1) default_bf16 leaves flags untouched
        with b2_eval_precision_context("cuda", mode="default_bf16", apply_cuda_flags=True) as meta_def:
            assert meta_def["cuda_flags_toggled"] is False
            assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is True
            assert torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed() is True

        # 2) official_strict_math_sdpa disables both reduced-precision flags inside block & restores after exit
        with b2_eval_precision_context("cuda", mode="official_strict_math_sdpa", apply_cuda_flags=True) as meta_off:
            assert meta_off["cuda_flags_toggled"] is True
            assert meta_off["use_math_sdpa"] is True
            assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False
            assert torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed() is False
        assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is True
        assert torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed() is True

        # 3) Restoration still happens if an exception occurs inside the block
        with pytest.raises(RuntimeError, match="boom"):
            with b2_eval_precision_context("cuda", mode="strict_bf16_reduction", apply_cuda_flags=True):
                assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False
                raise RuntimeError("boom")
        assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is True
        assert torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed() is True

        # 4) Invalid mode rejected loudly
        with pytest.raises(ValueError, match="Invalid eval_precision_mode"):
            with b2_eval_precision_context("cpu", mode="bogus_mode"):
                pass
    finally:
        if orig_state["matmul_allow_bf16_reduced_precision_reduction"] is not None:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = orig_state[
                "matmul_allow_bf16_reduced_precision_reduction"
            ]
        if orig_state["fp16_bf16_reduction_math_sdp_allowed"] is not None:
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(orig_state["fp16_bf16_reduction_math_sdp_allowed"])


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_control1_smoke_runs_four_mode_micro_diagnostics(tmp_path: Path) -> None:
    """Astra Option A: Control 1 executes all 4 precision/repeatability modes on the exact same smoke checkpoint."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from embodied_rl.b2.train import run_b2_coupling_smoke

    b2_cfg, ds_cfg = load_b2_config("configs/gate_b2.yaml")
    small_b2 = json.loads(json.dumps(b2_cfg))
    small_b2["model"].update({"hidden_size": 32, "projector_mid_dim": 16, "motor_latent_dim": 16})
    small_b2["controls"].update(
        {
            "smoke_n_solvable_decisions": 8,
            "smoke_max_updates": 2,
            "smoke_min_overfit_success": 0.0,
            "smoke_batch_parity_pairs": 2,
            "smoke_batch_parity_min_match": 1.0,
        }
    )
    small_ds = json.loads(json.dumps(ds_cfg))
    small_ds["vision"]["spatial_pool_grid"] = 2
    small_ds["video"]["history_frames"] = 4

    tr_labels = _make_synthetic_labels(n_roots=2, split="train")
    va_labels = _make_synthetic_labels(n_roots=2, split="val")
    rng = np.random.default_rng(314)
    tr_feats = {r["history_id"]: rng.standard_normal((2, 2, 2, 16)).astype(np.float32) for r in tr_labels}
    va_feats = {r["history_id"]: rng.standard_normal((2, 2, 2, 16)).astype(np.float32) for r in va_labels}

    torch.manual_seed(314)
    tiny_llm = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=512,
        )
    )
    rep = run_b2_coupling_smoke(
        small_b2,
        small_ds,
        tr_labels,
        tr_feats,
        va_labels,
        va_feats,
        out_dir=tmp_path / "smoke",
        device="cpu",
        llm_override=tiny_llm,
        tokenizer_override=_WhitespaceTokenizer(),
    )
    assert rep["smoke_passed"] is True
    assert rep["eval_precision_mode"] == "official_strict_math_sdpa"
    assert rep["llm_attention_implementation"]["uses_sdpa"] is True
    diag = rep["batch_invariance_micro_diagnostics"]
    assert diag["cuda_backend_restored"] is True
    for key in (
        "default_bf16",
        "strict_bf16_reduction",
        "official_strict_math_sdpa",
        "official_bs1_reversed_order",
    ):
        assert key in diag
        assert diag[key]["n_decisions"] == 8
        assert "disagreements" in diag[key]
        assert diag[key]["passed"] is True


def test_b2_2_semantic_transfer_criteria() -> None:
    """Verify Astra's secondary pre-registered semantic transfer criteria across A1a, A1b, A1c vs A0_t0."""
    from embodied_rl.b2.evaluate import evaluate_semantic_transfer_criteria

    b2_2_cfg, _ = load_b2_config("configs/gate_b2_2.yaml")
    good_extra = {
        "A0_train_t1": {"overall_success": 0.65, "goal_swap_advantage_pp": 25.0},
        "A1a_synonyms": {"overall_success": 0.62, "goal_swap_advantage_pp": 22.0, "goal_swap_ci95_low_pp": 16.0},
        "A1b_spatial_relation": {"overall_success": 0.58, "goal_swap_advantage_pp": 18.0, "goal_swap_ci95_low_pp": 10.0},
        "A1c_image_reference": {"overall_success": 0.56, "goal_swap_advantage_pp": 12.0, "goal_swap_ci95_low_pp": 4.0},
    }
    res_ok = evaluate_semantic_transfer_criteria(0.64, good_extra, b2_2_cfg)
    assert res_ok["passed"] is True
    assert res_ok["n_a1_goal_swap_passed"] == 2

    # Failing when one A1 drops > 15 pp below A0
    bad_drop = json.loads(json.dumps(good_extra))
    bad_drop["A1c_image_reference"]["overall_success"] = 0.45
    res_drop = evaluate_semantic_transfer_criteria(0.64, bad_drop, b2_2_cfg)
    assert res_drop["passed"] is False
    assert res_drop["checks"]["no_single_a1_drop_gt_15pp"] is False


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_b2_2_switchable_motor_lora_invariants_and_zero_text_drift(tmp_path: Path) -> None:
    """Astra B2.2 invariants: switchable top-layer Q/K/V/O LoRA, 0 base trainable, 0.0 text drift, 1-bit base tamper detection."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from embodied_rl.b2.model import GateB2QwenPolicy, _compute_llm_frozen_base_digest
    from embodied_rl.b2.train import compute_b2_decision_losses

    b2_1_cfg, _ = load_b2_config("configs/gate_b2.yaml")
    b2_2_cfg, ds_cfg = load_b2_config("configs/gate_b2_2.yaml")
    assert b2_2_cfg["pinned_references"] == b2_1_cfg["pinned_references"]
    # B2.2 may add held-out evaluation prompts, but every prompt it shares with B2.1 must stay identical.
    b2_2_shared_prompts = {k: v for k, v in b2_2_cfg["prompts"].items() if k != "compositional_conditions"}
    assert b2_2_shared_prompts == b2_1_cfg["prompts"]
    assert b2_2_cfg["model"]["variant"] == "b2.2"
    assert b2_2_cfg["model"]["motor_lora"]["layers"] == list(range(20, 36))
    assert b2_2_cfg["model"]["motor_lora"]["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert b2_2_cfg["model"]["motor_lora"]["r"] == 8
    assert b2_2_cfg["model"]["motor_lora"]["alpha"] == 16
    assert b2_2_cfg["training"]["lr_motor_lora"] == 5e-5
    assert b2_2_cfg["training"]["primary_eval_batch_size"] == 1
    assert b2_2_cfg["controls"]["smoke_max_updates"] == 240
    assert b2_2_cfg["controls"]["final_batch_parity_min_match"] == 1.0

    small_b2 = json.loads(json.dumps(b2_2_cfg))
    small_b2["model"].update({"hidden_size": 32, "projector_mid_dim": 16, "motor_latent_dim": 16})
    small_b2["model"]["motor_lora"].update({"layers": [2, 3], "r": 4, "alpha": 8})
    small_ds = json.loads(json.dumps(ds_cfg))
    small_ds["vision"]["spatial_pool_grid"] = 2
    small_ds["video"]["history_frames"] = 4

    torch.manual_seed(42)
    base_llm = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=512,
        )
    )
    pre_inject_digest = _compute_llm_frozen_base_digest(base_llm)
    tok = _WhitespaceTokenizer()
    policy = GateB2QwenPolicy.from_config(
        small_b2,
        small_ds,
        d_vis=16,
        device="cpu",
        llm_override=base_llm,
        tokenizer_override=tok,
        init_seed=101,
    )
    assert policy.has_motor_lora is True
    assert policy.compute_frozen_llm_weight_digest() == pre_inject_digest

    audit = policy.trainable_parameter_audit()
    assert audit["llm_base_trainable_params"] == 0
    assert audit["motor_lora_module_count"] == 8  # 2 layers x 4 attention projections
    assert all(m.startswith(("model.layers.2.self_attn.", "model.layers.3.self_attn.")) for m in audit["motor_lora_modules"])

    reg_qs = small_b2["prompts"]["language_regression_questions"]
    text_before = policy.forward_text_logits(reg_qs)

    # At init (lora_B == 0), adapter ON vs OFF produces identical motor outputs
    vis = torch.randn(2, 2, 2, 2, 16)
    instrs = [format_b2_goal_instruction(small_b2, "upper"), format_b2_goal_instruction(small_b2, "lower")]
    policy.eval_mode()
    with torch.inference_mode():
        out_on_0 = policy.forward_motor(vis, instrs, adapter_enabled=True)
        out_off_0 = policy.forward_motor(vis, instrs, adapter_enabled=False)
        assert float((out_on_0.logits - out_off_0.logits).abs().max().item()) == 0.0

    # Train 2 optimizer updates so both lora_B (step 1) and lora_A (step 2) receive non-zero finite gradients
    opt = torch.optim.AdamW(policy.parameter_groups(lr_projector=1e-2, lr_motor_head=1e-2, lr_motor_lora=1e-2))
    succ = torch.zeros(2, 49)
    succ[0, 10] = 1.0
    succ[1, 35] = 1.0
    policy.train_mode()
    for step in (1, 2):
        opt.zero_grad()
        out = policy.forward_motor(vis, instrs, adapter_enabled=True)
        losses = compute_b2_decision_losses(out.logits, out.offset_norm_pred, succ, OFFSETS_49)
        (losses["loss_total_per_item"].sum() / 2.0).backward()
        b_gn = sum(float(m.lora_B.grad.abs().sum().item()) for m in policy.motor_lora_modules.values())
        a_gn = sum(float(m.lora_A.grad.abs().sum().item()) for m in policy.motor_lora_modules.values())
        assert b_gn > 0.0
        if step == 2:
            assert a_gn > 0.0
        opt.step()

    # Frozen base weights & disabled-adapter text logits remain 100% bit-identical!
    assert policy.compute_frozen_llm_weight_digest() == pre_inject_digest
    text_after = policy.forward_text_logits(reg_qs)
    assert float((text_after - text_before).abs().max().item()) == 0.0

    # Motor adapter ON vs OFF now measurably differ
    policy.eval_mode()
    with torch.inference_mode():
        out_on_2 = policy.forward_motor(vis, instrs, adapter_enabled=True)
        out_off_2 = policy.forward_motor(vis, instrs, adapter_enabled=False)
        assert float((out_on_2.logits - out_off_2.logits).abs().max().item()) > 1e-4

    # Checkpoint save -> reload exactness including motor_lora.pt
    ckpt_dir = tmp_path / "b2_2_ckpt"
    policy.save_checkpoint(ckpt_dir)
    assert (ckpt_dir / "motor_lora.pt").exists()
    with torch.no_grad():
        for m in policy.motor_lora_modules.values():
            m.lora_B.zero_()
    policy.load_checkpoint(ckpt_dir)
    with torch.inference_mode():
        out_reloaded = policy.forward_motor(vis, instrs, adapter_enabled=True)
        assert float((out_reloaded.logits - out_on_2.logits).abs().max().item()) == 0.0

    # 1-bit flip inside a wrapped frozen base_layer.weight MUST change the frozen base digest!
    with torch.no_grad():
        q_base = policy.motor_lora_modules["model.layers.2.self_attn.q_proj"].base_layer.weight
        raw_u8 = q_base.data.view(torch.uint8).reshape(-1)
        raw_u8[0] = raw_u8[0] ^ 1
    assert policy.compute_frozen_llm_weight_digest() != pre_inject_digest


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_b2_2_control1_smoke_and_adapter_ablation(tmp_path: Path) -> None:
    """Astra B2.2: Control 1 verifies motor-LoRA grads/change/ON-vs-OFF/bs=1 repeatability; full suite runs ON vs OFF ablation."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from embodied_rl.b2.evaluate import evaluate_b2_full_suite
    from embodied_rl.b2.model import GateB2QwenPolicy
    from embodied_rl.b2.train import run_b2_coupling_smoke

    b2_2_cfg, ds_cfg = load_b2_config("configs/gate_b2_2.yaml")
    small_b2 = json.loads(json.dumps(b2_2_cfg))
    small_b2["model"].update({"hidden_size": 32, "projector_mid_dim": 16, "motor_latent_dim": 16})
    small_b2["model"]["motor_lora"].update({"layers": [1], "r": 4, "alpha": 8})
    small_b2["training"]["lr_motor_lora"] = 1e-2
    small_b2["controls"].update(
        {
            "smoke_n_solvable_decisions": 8,
            "smoke_max_updates": 3,
            "smoke_min_overfit_success": 0.0,
            "smoke_batch_parity_pairs": 2,
            "smoke_batch_parity_min_match": 1.0,
            "n_bootstrap_resamples": 100,
            "n_permutations": 100,
        }
    )
    small_ds = json.loads(json.dumps(ds_cfg))
    small_ds["vision"]["spatial_pool_grid"] = 2
    small_ds["video"]["history_frames"] = 4

    tr_labels = _make_synthetic_labels(n_roots=2, split="train")
    va_labels = _make_synthetic_labels(n_roots=2, split="val")
    rng = np.random.default_rng(777)
    tr_feats = {r["history_id"]: rng.standard_normal((2, 2, 2, 16)).astype(np.float32) for r in tr_labels}
    va_feats = {r["history_id"]: rng.standard_normal((2, 2, 2, 16)).astype(np.float32) for r in va_labels}

    def _tiny_llm():
        torch.manual_seed(777)
        return Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=256,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=512,
            )
        )

    rep = run_b2_coupling_smoke(
        small_b2,
        small_ds,
        tr_labels,
        tr_feats,
        va_labels,
        va_feats,
        out_dir=tmp_path / "smoke_b2_2",
        device="cpu",
        llm_override=_tiny_llm(),
        tokenizer_override=_WhitespaceTokenizer(),
    )
    assert rep["smoke_passed"] is True, f"B2.2 smoke failed: {rep['failed_checks']}"
    assert rep["checks"]["zero_llm_base_trainable_params"] is True
    assert rep["checks"]["motor_lora_grads_active_finite"] is True
    assert rep["checks"]["motor_lora_weights_changed"] is True
    assert rep["checks"]["motor_lora_on_vs_off_differs"] is True
    assert rep["checks"]["official_bs1_repeatable"] is True
    assert rep["final_step_stats"]["visual_emb_rms"] > 0.0
    assert rep["final_step_stats"]["relative_param_update_norm"]["motor_lora"] > 0.0
    assert len(rep["smoke_curve_every_10"]) >= 1
    c_last = rep["smoke_curve_every_10"][-1]
    for k in (
        "step",
        "lr_projector",
        "lr_motor_head",
        "lr_motor_lora",
        "loss_action",
        "loss_offset",
        "overfit_success",
        "regression_mae_mm",
        "gradient_clip_coefficient",
        "relative_update_projector",
        "relative_update_motor_head",
        "relative_update_motor_lora",
    ):
        assert k in c_last and c_last[k] is not None
    assert len(rep["smoke_ablation_every_30"]) >= 1
    a_last = rep["smoke_ablation_every_30"][-1]
    for k in (
        "step",
        "adapter_on_success",
        "adapter_off_success",
        "adapter_on_cross_entropy",
        "adapter_off_cross_entropy",
        "goal_swap_advantage_pp",
        "both_goals_success",
        "median_goal_offset_shift_mm",
        "median_action_h_goal_cos_sim",
    ):
        assert k in a_last and a_last[k] is not None

    # Verify full eval suite produces motor_lora_ablation & semantic_transfer_verdict
    pol = GateB2QwenPolicy.from_config(
        small_b2,
        small_ds,
        d_vis=16,
        device="cpu",
        llm_override=_tiny_llm(),
        tokenizer_override=_WhitespaceTokenizer(),
        init_seed=101,
    )
    pol.load_checkpoint(tmp_path / "smoke_b2_2" / "smoke_ckpt")
    suite = evaluate_b2_full_suite(
        pol,
        small_b2,
        va_labels,
        va_feats,
        run_dir=tmp_path / "eval_b2_2",
        train_sub_task_success=0.5,
        data_integrity_ok=True,
        updates_executed=3,
        planned_total_updates=3,
        require_text_preservation=False,
    )
    assert suite["motor_lora_ablation"] is not None
    assert suite["motor_lora_ablation"]["max_logit_diff_on_vs_off"] > 1e-4
    assert "semantic_transfer_verdict" in suite
    assert suite["final_batch_parity"]["parity_protocol"] == "bs1_order_repeatability_with_bs4_diagnostic"
    assert "cross_batch_diagnostic" in suite["final_batch_parity"]
    assert rep["smoke_ablation_every_30"][-1]["visual_rms_before_cap"] > 0.0
    assert rep["smoke_ablation_every_30"][-1]["visual_rms_after_cap"] > 0.0


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_b2_2_visual_rms_cap_one_sided_and_gradients() -> None:
    """Astra B2.2 v4: one-sided FP32 per-token visual RMS cap at 1.5x text_emb_rms with gradient flow."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from embodied_rl.b2.model import GateB2QwenPolicy

    b2_1_cfg, _ = load_b2_config("configs/gate_b2.yaml")
    b2_2_cfg, ds_cfg = load_b2_config("configs/gate_b2_2.yaml")
    assert b2_1_cfg["model"].get("visual_rms_cap_ratio") is None
    assert b2_2_cfg["model"]["visual_rms_cap_ratio"] == 1.5

    small_b2 = json.loads(json.dumps(b2_2_cfg))
    small_b2["model"].update({"hidden_size": 32, "projector_mid_dim": 16, "motor_latent_dim": 16})
    small_b2["model"]["motor_lora"].update({"layers": [1], "r": 4, "alpha": 8})
    small_ds = json.loads(json.dumps(ds_cfg))
    small_ds["vision"]["spatial_pool_grid"] = 2
    small_ds["video"]["history_frames"] = 4

    torch.manual_seed(11)
    llm = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=512,
        )
    )
    pol = GateB2QwenPolicy.from_config(
        small_b2, small_ds, d_vis=16, device="cpu", llm_override=llm, tokenizer_override=_WhitespaceTokenizer(), init_seed=11
    )
    max_rms = pol.text_embedding_rms * 1.5

    # 1) Tokens below cap are 100% untouched
    x_small = torch.full((2, 8, 32), max_rms * 0.5, dtype=torch.float32, requires_grad=True)
    y_small = pol._apply_visual_rms_cap_fp32(x_small)
    assert float((y_small - x_small).abs().max().item()) == 0.0

    # 2) Tokens above cap are strictly capped to max_rms AND preserve gradient flow
    x_big = torch.randn(2, 8, 32, dtype=torch.float32) * (max_rms * 5.0)
    x_big.requires_grad_(True)
    y_big = pol._apply_visual_rms_cap_fp32(x_big)
    tok_rms = y_big.square().mean(dim=-1).sqrt()
    assert float(tok_rms.max().item()) <= max_rms + 1e-6
    (y_big * torch.randn_like(y_big)).sum().backward()
    assert x_big.grad is not None and torch.isfinite(x_big.grad).all() and float(x_big.grad.abs().sum().item()) > 0.0


def test_b2_2_motor_lora_drive_sync_and_generation_restore(tmp_path: Path) -> None:
    """Astra v4 P0 regression: `_sync_b2_run_to_drive` & generation sync/restore include `motor_lora.pt` with exact SHA-256."""
    import hashlib

    sys.path.insert(0, str(Path("scripts").resolve()))
    from colab_b2_train_job import _sync_b2_run_to_drive, restore_verified_generation_checkpoint
    from gate_b2 import _sync_ckpt_generation_verified

    local_run = tmp_path / "local_run"
    ck_best = local_run / "ckpt_best"
    ck_latest = local_run / "ckpt_latest"
    ck_best.mkdir(parents=True)
    ck_latest.mkdir(parents=True)

    payloads = {
        "projector.pt": b"proj-bytes",
        "motor_tokens.pt": b"tok-bytes",
        "motor_encoder.pt": b"enc-bytes",
        "action_decoder.pt": b"dec-bytes",
        "motor_lora.pt": b"motor-lora-adapter-bytes-v4",
        "audit.json": b'{"variant": "b2.2"}',
    }
    for fn, data in payloads.items():
        (ck_best / fn).write_bytes(data)
        (ck_latest / fn).write_bytes(data)
    (ck_latest / "trainer_state.pt").write_bytes(b"trainer-state")
    (local_run / "status.json").write_text('{"ok": true}', encoding="utf-8")

    drive_run = tmp_path / "drive_run"
    verified = _sync_b2_run_to_drive(local_run, drive_run)
    expected_lora_sha = hashlib.sha256(payloads["motor_lora.pt"]).hexdigest()
    assert "ckpt_best/motor_lora.pt" in verified
    assert verified["ckpt_best/motor_lora.pt"] == expected_lora_sha
    assert (drive_run / "ckpt_best" / "motor_lora.pt").read_bytes() == payloads["motor_lora.pt"]

    man = _sync_ckpt_generation_verified(ck_latest, drive_run, 150, attempt_id="att_v4")
    assert man["files"]["motor_lora.pt"] == expected_lora_sha
    restored_dir = tmp_path / "restored_latest"
    restore_verified_generation_checkpoint(drive_run, restored_dir)
    assert (restored_dir / "motor_lora.pt").read_bytes() == payloads["motor_lora.pt"]


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_b2_2_policy_collapse_probe_criteria() -> None:
    """Astra v4: collapse probe triggers ONLY when all 4 criteria hold simultaneously."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from embodied_rl.b2.model import GateB2QwenPolicy
    from embodied_rl.b2.train import evaluate_policy_collapse_probe

    b2_2_cfg, ds_cfg = load_b2_config("configs/gate_b2_2.yaml")
    small_b2 = json.loads(json.dumps(b2_2_cfg))
    small_b2["model"].update({"hidden_size": 32, "projector_mid_dim": 16, "motor_latent_dim": 16})
    small_b2["model"]["motor_lora"].update({"layers": [1], "r": 4, "alpha": 8})
    small_ds = json.loads(json.dumps(ds_cfg))
    small_ds["vision"]["spatial_pool_grid"] = 2
    small_ds["video"]["history_frames"] = 4

    torch.manual_seed(9)
    llm = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=512,
        )
    )
    pol = GateB2QwenPolicy.from_config(
        small_b2, small_ds, d_vis=16, device="cpu", llm_override=llm, tokenizer_override=_WhitespaceTokenizer(), init_seed=9
    )
    # Force constant-action collapse in decoder bias (action 0 always wins, never succeeds on synthetic labels)
    with torch.no_grad():
        pol.action_decoder.policy_head.weight.zero_()
        pol.action_decoder.policy_head.bias.fill_(-10.0)
        pol.action_decoder.policy_head.bias[0] = 10.0
        # Make action_h nearly identical for upper/lower by zeroing embed_tokens
        pol.llm.get_input_embeddings().weight.zero_()

    lbls = _make_synthetic_labels(n_roots=2, split="train")
    feats = {r["history_id"]: np.zeros((2, 2, 2, 16), dtype=np.float32) for r in lbls}
    probe_collapsed = evaluate_policy_collapse_probe(
        pol, small_b2, lbls, feats, primary_bs=1, recent_head_sq_grad_fracs=[0.995] * 25
    )
    assert probe_collapsed["dominant_action_fraction"] == 1.0
    assert probe_collapsed["train_sub_task_success"] == 0.0
    assert probe_collapsed["collapse_triggered"] is True

    probe_healthy_grad = evaluate_policy_collapse_probe(
        pol, small_b2, lbls, feats, primary_bs=1, recent_head_sq_grad_fracs=[0.50] * 25
    )
    assert probe_healthy_grad["collapse_triggered"] is False







# ── B2.2-Scale: pre-registered regression decoder, 1000-pair pins and baseline refit ─────────────────────────


def _records_with_wrong_logits_and_right_regression(labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Raw model records whose classification argmax always fails and whose regression output always succeeds."""
    records = []
    for rec in labels:
        for g_idx, g_name in ((0, "upper"), (1, "lower")):
            succ = rec["action_success"][g_idx]
            wrong = succ.index(False)
            scores = [0.0] * 49
            scores[wrong] = 5.0
            records.append(
                {
                    "root_id": rec["root_id"],
                    "history_id": rec["history_id"],
                    "goal_idx": g_idx,
                    "goal_name": g_name,
                    "chosen_idx": wrong,
                    "chosen_offset_mm": OFFSETS_49[wrong],
                    "chosen_success": False,
                    "pred_offset_mm_reg": float(OFFSETS_49[succ.index(True)]),
                    "scores_49": scores,
                }
            )
    return records


def test_scale_config_changes_only_registered_settings_and_pins_canonical_hashes() -> None:
    from embodied_rl.b2.evaluate import resolve_primary_decoder

    v4, _ = load_b2_config(Path("configs/gate_b2_2.yaml"))
    scale, _ = load_b2_config(Path("configs/gate_b2_2_scale.yaml"))
    canon = json.loads(Path("configs/gate_b1_canonical_splits.json").read_text(encoding="utf-8"))["splits"]["train"]

    pins = scale["pinned_references"]
    assert canon["n_roots"] == scale["training"]["n_pairs"] == 1000
    assert pins["train_selected_root_ids_sha256"] == canon["root_id_set_sha256"]
    assert pins["train_selected_action_success_matrix_sha256"] == canon["action_success_matrix_sha256"]
    assert resolve_primary_decoder(v4) == "argmax"
    assert resolve_primary_decoder(scale) == "regression"

    v4_model = {k: v for k, v in scale["model"].items() if k not in ("llm_revision", "tokenizer_revision")}
    assert v4_model == v4["model"]
    for section in ("prompts", "controls", "go_criteria", "semantic_transfer_criteria"):
        assert scale[section] == v4[section], section
    changed = {k for k in v4["training"] if scale["training"][k] != v4["training"][k]}
    assert changed == {"n_pairs", "total_updates", "eval_updates", "checkpoint_every_updates"}
    assert scale["budget"]["max_runtime_s"] / 3600 * scale["budget"]["estimated_cu_per_hour"]["L4"] < scale["budget"]["hard_max_cu"]


def test_primary_decoder_rejects_unknown_mode() -> None:
    from embodied_rl.b2.evaluate import resolve_primary_decoder

    with pytest.raises(ValueError, match="primary_decoder"):
        resolve_primary_decoder({"evaluation": {"primary_decoder": "regresion"}})


@pytest.mark.parametrize(("decoder", "expected_success"), [("argmax", 0.0), ("regression", 1.0)])
def test_full_suite_official_metrics_follow_primary_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decoder: str, expected_success: float
) -> None:
    from types import SimpleNamespace

    from embodied_rl.b2 import evaluate as ev

    labels = _make_synthetic_labels(6, split="val")
    raw = _records_with_wrong_logits_and_right_regression(labels)
    monkeypatch.setattr(ev, "predict_b2_decisions", lambda *_a, **_kw: ([dict(r) for r in raw], {"eval_seconds": 0.0}))
    monkeypatch.setattr(ev, "inspect_llm_attention_implementation", lambda _m: {})
    cfg, _ = load_b2_config(Path("configs/gate_b2_2_scale.yaml"))
    cfg["evaluation"]["primary_decoder"] = decoder
    cfg["controls"].update(n_bootstrap_resamples=50, n_permutations=50)
    model = SimpleNamespace(tokenizer=_WhitespaceTokenizer(), variant="b2.2", has_motor_lora=True)

    rep = ev.evaluate_b2_full_suite(
        model, cfg, labels, {}, run_dir=tmp_path, train_sub_task_success=1.0, data_integrity_ok=True
    )

    assert rep["primary_decoder"] == decoder
    assert rep["task_metrics"]["overall_success"] == expected_success
    assert rep["gate_b2_verdict"]["observed_unrounded"]["val_task_success"] == expected_success
    assert rep["final_batch_parity"]["primary_task_success"] == expected_success
    assert rep["extra_prompt_evals"]["A1a_synonyms"]["overall_success"] == expected_success
    assert rep["semantic_transfer_verdict"]["a0_task_success"] == expected_success
    assert rep["motor_lora_ablation"]["adapter_off_task_success"] == expected_success
    assert rep["decoder_variants"]["argmax"]["overall_success"] == 0.0
    assert rep["decoder_variants"]["regression"]["overall_success"] == 1.0
    official = [json.loads(ln) for ln in (tmp_path / "predictions_val_primary.jsonl").read_text().splitlines()]
    assert np.mean([r["chosen_success"] for r in official]) == expected_success
    saved = [json.loads(ln) for ln in (tmp_path / "predictions_val_final.jsonl").read_text().splitlines()]
    assert saved == raw, "Saved predictions must stay raw so every decoder can be recomputed"


def test_regression_parity_still_detects_raw_logit_drift() -> None:
    from embodied_rl.b2.evaluate import evaluate_batch_size_invariance

    labels = _make_synthetic_labels(4, split="val")
    a = _records_with_wrong_logits_and_right_regression(labels)
    b = [{**r, "scores_49": [x + 0.25 for x in r["scores_49"]]} for r in a]
    rep = evaluate_batch_size_invariance(
        None, {}, labels, {}, primary_batch_size=1, preds_primary_override=a, preds_bs1_override=b, primary_decoder="regression"
    )
    assert rep["n_matched"] == rep["n_success_primary"] == len(a)
    assert rep["max_decoded_score_diff_mm"] == 0.0
    assert rep["max_logit_diff"] == rep["max_raw_logit_diff"] == 0.25


def test_motor_and_semantic_verdicts_are_reported_separately() -> None:
    from embodied_rl.b2.evaluate import split_motor_and_semantic_verdicts as split

    motor_go = {"decision": "GO_B2_SEMANTIC", "gate_b2_passed": True}
    motor_no_go = {"decision": "CONDITIONAL_GO_B2_2", "gate_b2_passed": False}
    invalid = {"decision": "INVALID_RUN", "gate_b2_passed": False}
    assert split(motor_go, {"passed": False}) == {"motor_control": "GO", "semantic_transfer": "NO_GO"}
    assert split(motor_no_go, {"passed": True}) == {"motor_control": "NO_GO", "semantic_transfer": "GO"}
    assert split(invalid, {"passed": True}) == {"motor_control": "INVALID_RUN", "semantic_transfer": "INVALID_RUN"}


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
@pytest.mark.parametrize(
    ("collapsed_output", "decoder", "expected_alarm"),
    [
        ("argmax", "regression", False),
        ("regression", "regression", True),
        ("argmax", "argmax", True),
        ("regression", "argmax", False),
    ],
)
def test_collapse_probe_follows_primary_decoder(
    monkeypatch: pytest.MonkeyPatch, collapsed_output: str, decoder: str, expected_alarm: bool
) -> None:
    """Only a collapse of the official output may stop training (Astra Scale preflight P0.1)."""
    from types import SimpleNamespace

    import torch

    from embodied_rl.b2 import train as b2_train

    labels = _make_synthetic_labels(10)
    preds = _records_with_wrong_logits_and_right_regression(labels)
    if collapsed_output == "regression":
        by_hid = {r["history_id"]: r for r in labels}
        for p in preds:
            right = by_hid[p["history_id"]]["action_success"][p["goal_idx"]].index(True)
            p.update(chosen_idx=right, chosen_offset_mm=OFFSETS_49[right], chosen_success=True, pred_offset_mm_reg=-144.0)
    monkeypatch.setattr(b2_train, "predict_b2_decisions", lambda *_a, **_kw: ([dict(p) for p in preds], {}))

    def _same_hidden_state_for_both_goals(*_a: Any, **_kw: Any) -> Any:
        return SimpleNamespace(action_hidden_state=torch.ones(1, 8))

    model = SimpleNamespace(
        has_motor_lora=True, device="cpu", eval_mode=lambda: None, forward_motor=_same_hidden_state_for_both_goals
    )
    cfg, _ = load_b2_config(Path("configs/gate_b2_2_scale.yaml"))
    cfg["evaluation"]["primary_decoder"] = decoder
    feats = {r["history_id"]: np.zeros((1, 1, 1, 4), dtype=np.float32) for r in labels}

    probe = b2_train.evaluate_policy_collapse_probe(
        model, cfg, labels, feats, primary_bs=1, recent_head_sq_grad_fracs=[0.995] * 25
    )

    assert probe["collapse_triggered"] is expected_alarm
    assert probe["train_sub_task_success"] == probe["adapter_off_success"] == (0.0 if expected_alarm else 1.0)
    assert (probe["dominant_action_fraction"] == 1.0) is expected_alarm


def _load_runner_module() -> Any:
    spec = importlib.util.spec_from_file_location("colab_b2_train_job_scale", Path("scripts/colab_b2_train_job.py"))
    assert spec and spec.loader
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


BASELINE_NAMES = (
    "no_image_fixed",
    "enhanced_rgb_ridge",
    "rgb_mlp_scorer",
    "vjepa_ridge",
    "vjepa_mlp_probe",
    "vjepa_spatial_3x3_mlp",
)


def _make_baseline_report(root_ids: list[str]) -> dict[str, Any]:
    report: dict[str, Any] = {"n_train_pairs": 1000, "train_split": "train", "eval_split": "val", "seed": 101}
    for name in BASELINE_NAMES:
        report[name] = {"per_root_success": {rid: 0.5 for rid in root_ids}}
    return report


def _baseline_errors(report: dict[str, Any], root_ids: list[str]) -> list[str]:
    return _load_runner_module().find_baseline_report_errors(
        report, val_root_ids=set(root_ids), n_val_roots=200, n_pairs=1000, seed=101
    )


def test_baseline_report_accepts_complete_and_rejects_every_defect() -> None:
    roots = [f"val_lat_{i:05d}" for i in range(200)]
    assert _baseline_errors(_make_baseline_report(roots), roots) == []

    for name in BASELINE_NAMES:
        for broken in (None, {"overall_success": 0.5}, {"per_root_success": {r: 0.5 for r in roots[:-1]}}):
            report = _make_baseline_report(roots)
            report[name] = broken
            assert len(_baseline_errors(report, roots)) == 1, (name, broken)
        other_root = _make_baseline_report(roots)
        other_root[name]["per_root_success"] = {r: 0.5 for r in [*roots[:-1], "val_lat_99999"]}
        assert len(_baseline_errors(other_root, roots)) == 1
        for bad_value in (float("nan"), float("inf"), -0.1, 1.5):
            report = _make_baseline_report(roots)
            report[name]["per_root_success"][roots[0]] = bad_value
            assert len(_baseline_errors(report, roots)) == 1, (name, bad_value)

    for key, wrong in {"n_train_pairs": 250, "train_split": "val", "eval_split": "train", "seed": 202}.items():
        assert len(_baseline_errors({**_make_baseline_report(roots), key: wrong}, roots)) == 1, key
    assert _baseline_errors(_make_baseline_report(roots[:150]), roots[:150]), "Incomplete val labels must be rejected"


def test_compare_b2_runs_pairs_roots_and_checks_weights(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("compare_b2_runs", Path("scripts/compare_b2_runs.py"))
    assert spec and spec.loader
    cmp_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cmp_mod)

    labels = _make_synthetic_labels(6, split="val")
    good = _records_with_wrong_logits_and_right_regression(labels)
    bad = [{**r, "pred_offset_mm_reg": -144.0} for r in good]
    for name, preds, digest in (("ref", bad, "aa"), ("cand", good, "bb")):
        run_dir = tmp_path / name
        run_dir.mkdir()
        (run_dir / "authoritative_val_labels.jsonl").write_text("\n".join(map(json.dumps, labels)), encoding="utf-8")
        (run_dir / "predictions_val_final.jsonl").write_text("\n".join(map(json.dumps, preds)), encoding="utf-8")
        (run_dir / "gate_b2_summary.json").write_text(
            json.dumps({"text_preservation": {"frozen_llm_weight_digest": digest}}), encoding="utf-8"
        )
    rep = cmp_mod.compare_runs(tmp_path / "ref", tmp_path / "cand")
    assert (rep["reference_success"], rep["candidate_success"]) == (0.0, 1.0)
    assert rep["candidate_minus_reference"]["diff_pp"] == 100.0
    assert rep["same_frozen_llm_weights"] is False

    other_labels = _make_synthetic_labels(6, split="val", unsolvable_every=2)
    (tmp_path / "ref" / "authoritative_val_labels.jsonl").write_text("\n".join(map(json.dumps, other_labels)), encoding="utf-8")
    with pytest.raises(ValueError, match="different val labels"):
        cmp_mod.compare_runs(tmp_path / "ref", tmp_path / "cand")


@pytest.mark.parametrize("missing_baseline", [None, "rgb_mlp_scorer"])
def test_runner_refits_baselines_on_1000_pairs_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_baseline: str | None
) -> None:
    import shutil
    import tarfile

    import embodied_rl.b1.dataset as b1_ds

    runner = _load_runner_module()
    repo_root = Path.cwd().resolve()
    drive = tmp_path / "drive"
    ds_root = drive / "data_b1" / "932a8ea02942"
    (ds_root / "features").mkdir(parents=True)
    for sp in ("train", "val"):
        with tarfile.open(ds_root / f"splits_{sp}.tar", "w"):
            pass
    b12 = drive / "runs_b1" / "train" / "b1.2_rank_full_p250_s101" / "cost.json"
    b12.parent.mkdir(parents=True)
    b12.write_text("{}", encoding="utf-8")

    # On Colab these tests run before the real data is restored, so never write fake labels into the repo's data dir.
    local_ds_dir = tmp_path / "932a8ea02942"
    (local_ds_dir / "splits" / "val").mkdir(parents=True)
    root_ids = [f"val_lat_{i:05d}" for i in range(200)]
    (local_ds_dir / "splits" / "val" / "labels.jsonl").write_text(
        "\n".join(json.dumps({"root_id": r}) for r in root_ids), encoding="utf-8"
    )
    monkeypatch.setattr(b1_ds, "get_dataset_dir", lambda *_a, **_kw: local_ds_dir)

    run_name = f"scale_runner_test_{missing_baseline}"
    for key, val in {
        "B2_REPO_DIR": str(repo_root),
        "B2_DRIVE_CACHE": str(drive),
        "B2_CONFIG": "configs/gate_b2_2_scale.yaml",
        "B2_RUN_NAME": run_name,
        "B2_SKIP_INSTALL": "1",
        "B2_RUN_TESTS": "0",
        "B2_GPU_NAME_OVERRIDE": "NVIDIA L4, 23034 MiB",
        "B2_MAX_RUNTIME_S": "5600",
    }.items():
        monkeypatch.setenv(key, val)
    monkeypatch.setattr(
        b1_ds, "verify_splits_against_canonical_reference", lambda *_a, **_kw: {"verified": True, "errors": []}
    )

    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: Any) -> None:
        calls.append(cmd)
        if "scripts/gate_b1.py" in cmd:
            fitted = _make_baseline_report(root_ids)
            if missing_baseline:
                fitted[missing_baseline] = None
            Path(cmd[cmd.index("--out-json") + 1]).write_text(json.dumps({"baselines": fitted}), encoding="utf-8")

    monkeypatch.setattr(runner, "run_cmd_with_watchdog", _fake_run)
    try:
        assert runner.main() != 0  # The fake train step writes no final artifacts
        scripts = [c[1] for c in calls]
        if missing_baseline:
            assert scripts == ["scripts/gate_b1.py"], "Training must not start without all six baselines"
            return
        assert scripts == ["scripts/gate_b1.py", "scripts/gate_b2.py"]
        assert calls[0][calls[0].index("--n-pairs") + 1] == "1000"
        baseline_path = calls[0][calls[0].index("--out-json") + 1]
        assert calls[1][calls[1].index("--b1-baselines") + 1] == baseline_path
        assert baseline_path.endswith("baselines_val_p1000_s101.json")
    finally:
        shutil.rmtree(repo_root / "runs" / "b2" / "train" / run_name, ignore_errors=True)


def _tiny_lora_setup(*, n_roots: int = 12, device: str = "cpu") -> tuple[Any, dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray]]:
    """Tiny B2.2-Scale policy with motor-LoRA and data that includes unsolvable decisions."""
    b2_cfg, ds_cfg = load_b2_config("configs/gate_b2_2_scale.yaml")
    b2_cfg = json.loads(json.dumps(b2_cfg))
    b2_cfg["model"]["motor_lora"].update({"layers": [0, 1], "r": 4, "alpha": 8})
    policy, small_b2, _ = _build_tiny_qwen3_policy(b2_cfg, ds_cfg, init_seed=9, device=device)
    labels = _make_synthetic_labels(n_roots, split="train", unsolvable_every=3)
    rng = np.random.default_rng(1)
    feats = {r["history_id"]: rng.standard_normal((2, 2, 2, 16)).astype(np.float32) for r in labels}
    return policy, small_b2, labels, feats


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_bundled_readback_matches_direct_computation() -> None:
    """The single GPU read-back must report the same numbers as reading every value separately."""
    import torch

    from embodied_rl.b2.train import _build_warmup_cosine_scheduler, _step_one_update_plan, build_b2_update_stream

    policy, cfg, labels, feats = _tiny_lora_setup()
    plan = build_b2_update_stream(labels, cfg, sampler_seed=101, total_updates=1)[0][0]
    assert 0 < plan.n_valid_decisions < 16, "The test needs partly masked microbatches"

    policy.train_mode()
    n_correct, abs_errors = 0, []
    with torch.no_grad():
        for mb in plan.microbatches:
            out = policy.forward_motor(
                torch.from_numpy(np.stack([feats[s.history_id] for s in mb])), [s.instruction for s in mb]
            )
            for i, s in enumerate(mb):
                if s.is_solvable:
                    n_correct += int(s.action_success[int(out.logits[i].argmax())])
                    target = np.mean([o for o, ok in zip(s.action_offsets_mm, s.action_success, strict=True) if ok])
                    abs_errors.append(abs(float(out.offset_norm_pred[i]) * 144.0 - target))

    optimizer = torch.optim.AdamW(policy.parameter_groups())
    stats = _step_one_update_plan(
        policy,
        plan,
        feats,
        offset_scale_mm=144.0,
        offset_weight=0.5,
        smooth_l1_beta=0.1,
        optimizer=optimizer,
        scheduler=_build_warmup_cosine_scheduler(optimizer, total_updates=10, warmup_updates=2),
        grad_clip=1e9,  # No clipping, so `p.grad` still holds the gradients that were measured.
    )

    def norm(params: Any) -> float:
        return math.sqrt(sum(float((p.grad.float() ** 2).sum()) for p in params))

    lora = list(policy.motor_lora_modules.values())
    assert stats["train_acc"] == n_correct / plan.n_valid_decisions
    assert stats["regression_mae_mm"] == pytest.approx(np.mean(abs_errors), rel=1e-4)
    assert stats["proj_grad_norm"] == norm(policy.projector.parameters())
    assert stats["action_token_grad_norm"] == norm(policy.motor_tokens.parameters())
    assert stats["motor_encoder_grad_norm"] == norm(policy.motor_encoder.parameters())
    assert stats["action_decoder_grad_norm"] == norm(policy.action_decoder.parameters())
    assert stats["motor_lora_a_grad_norm"] == norm(m.lora_A for m in lora)
    assert stats["motor_lora_b_grad_norm"] == norm(m.lora_B for m in lora) > 0.0
    assert stats["total_grad_norm"] == pytest.approx(
        norm(p for g in optimizer.param_groups for p in g["params"]), rel=1e-5
    )


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_non_finite_gradient_stops_before_the_weights_change() -> None:
    import torch

    from embodied_rl.b2.train import _build_warmup_cosine_scheduler, _step_one_update_plan, build_b2_update_stream

    policy, cfg, labels, feats = _tiny_lora_setup()
    plan = build_b2_update_stream(labels, cfg, sampler_seed=101, total_updates=1)[0][0]
    solvable = next(s for mb in plan.microbatches for s in mb if s.is_solvable)
    feats[solvable.history_id] = np.full_like(feats[solvable.history_id], np.nan)
    before = (policy.compute_trainable_weight_digest(), policy.compute_motor_lora_weight_digest())
    optimizer = torch.optim.AdamW(policy.parameter_groups())
    with pytest.raises(RuntimeError, match="Non-finite training statistics"):
        _step_one_update_plan(
            policy,
            plan,
            feats,
            offset_scale_mm=144.0,
            offset_weight=0.5,
            smooth_l1_beta=0.1,
            optimizer=optimizer,
            scheduler=_build_warmup_cosine_scheduler(optimizer, total_updates=10, warmup_updates=2),
            grad_clip=1.0,
        )
    assert (policy.compute_trainable_weight_digest(), policy.compute_motor_lora_weight_digest()) == before


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_infinite_loss_with_finite_gradients_stops_before_the_weights_change(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from embodied_rl.b2 import train as b2_train

    policy, cfg, labels, feats = _tiny_lora_setup()
    plan = b2_train.build_b2_update_stream(labels, cfg, sampler_seed=101, total_updates=1)[0][0]
    original_losses = b2_train.compute_b2_decision_losses

    def _infinite_loss(*args: Any, **kwargs: Any) -> dict[str, Any]:
        losses = original_losses(*args, **kwargs)
        losses["loss_total_per_item"] = losses["loss_total_per_item"] + math.inf  # a constant, so gradients stay finite
        return losses

    monkeypatch.setattr(b2_train, "compute_b2_decision_losses", _infinite_loss)
    before = (policy.compute_trainable_weight_digest(), policy.compute_motor_lora_weight_digest())
    optimizer = torch.optim.AdamW(policy.parameter_groups())
    with pytest.raises(RuntimeError, match="loss=inf, grad_norm=[0-9]"):
        b2_train._step_one_update_plan(
            policy,
            plan,
            feats,
            offset_scale_mm=144.0,
            offset_weight=0.5,
            smooth_l1_beta=0.1,
            optimizer=optimizer,
            scheduler=b2_train._build_warmup_cosine_scheduler(optimizer, total_updates=10, warmup_updates=2),
            grad_clip=1.0,
        )
    assert (policy.compute_trainable_weight_digest(), policy.compute_motor_lora_weight_digest()) == before


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_checkpoint_refers_to_last_full_digest_and_refuses_changed_llm_weights(tmp_path: Path) -> None:
    import torch

    policy, *_ = _tiny_lora_setup()
    first = policy.save_checkpoint(tmp_path / "first")
    assert first["frozen_llm_weight_digest_source"] == "full_sha256"
    second = policy.save_checkpoint(tmp_path / "second")
    assert second["frozen_llm_weight_digest_source"] == "reference_to_last_full_sha256"
    assert second["frozen_llm_weight_digest"] == first["frozen_llm_weight_digest"]

    frozen = next(p for nm, p in policy.llm.named_parameters() if not nm.endswith((".lora_A", ".lora_B")))
    with torch.no_grad():
        frozen.view(-1)[0] += 1e-3
    with pytest.raises(RuntimeError, match="Frozen LLM weights changed"):
        policy.save_checkpoint(tmp_path / "changed")
    assert not (tmp_path / "changed").exists()


def _has_cuda() -> bool:
    if not HAS_TORCH:
        return False
    import torch

    return torch.cuda.is_available()


def _load_benchmark_module() -> Any:
    spec = importlib.util.spec_from_file_location("benchmark_b2_throughput", Path("scripts/benchmark_b2_throughput.py"))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run_tiny_benchmark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    out_of_memory: tuple[str, ...] = (),
    seconds: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Run the benchmark on a tiny model. Chosen variants run out of memory or get a fixed time per update."""
    import torch

    from embodied_rl.b2 import train as b2_train

    bench = _load_benchmark_module()
    policy, cfg, labels, feats = _tiny_lora_setup()
    with torch.no_grad():
        for module in policy.motor_lora_modules.values():
            module.lora_B.fill_(0.02)
    policy.save_checkpoint(tmp_path / "trained")
    original_run = bench.run_variant

    def _run_variant(model: Any, variant: Any, *args: Any, **kwargs: Any) -> Any:
        if variant.name in out_of_memory:
            raise torch.cuda.OutOfMemoryError("test")
        result, weights = original_run(model, variant, *args, **kwargs)
        if seconds is not None:
            result["mean_update_seconds"] = seconds[variant.name].pop(0)
        return result, weights

    monkeypatch.setattr(bench, "run_variant", _run_variant)
    return bench.run_benchmark(
        policy,
        bench.load_reference_train_module(Path(b2_train.__file__)),
        labels,
        feats,
        cfg,
        out_json=tmp_path / "benchmark.json",
        trained_checkpoint=tmp_path / "trained",
        warmup_updates=1,
        measured_updates=2,
        numeric_plans=2,
    )


_STEADY_SECONDS = {
    "P0_scale_code": [2.0],
    "P1_bundled_readback": [1.9],
    "P2_micro_batch_8": [1.6],
    "P3_micro_batch_16": [1.58],
    "P4_shared_video_micro_batch_4": [1.5],
    "P4_shared_video_micro_batch_8": [1.2],
    "P4_shared_video_micro_batch_16": [1.19],
    "P0_repeat": [2.02],
}


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_benchmark_starts_every_variant_equally_and_survives_failed_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed = ("P3_micro_batch_16", "P4_shared_video_micro_batch_16")
    _run_tiny_benchmark(
        tmp_path, monkeypatch, out_of_memory=failed, seconds={k: [*v] for k, v in _STEADY_SECONDS.items()}
    )
    report = json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))
    results = report["variants"]
    assert report["complete"] is report["valid_for_selection"] is True
    assert report["goal_isolation"]["passed"] is True
    assert all(d["passed"] and d["max_relative_grad_diff"] < 1e-4 for d in report["numeric_deviation"].values())
    for name in failed:
        assert results[name]["status"] == "out_of_memory"
        assert report["rejected_because"][name] == ["out_of_memory"]
    for name in ("P1_bundled_readback", "P0_repeat"):  # P0_repeat runs after the failed variants
        assert results[name]["relative_weight_diff"] == results[name]["max_abs_loss_diff"] == 0.0
    for name in ("P2_micro_batch_8", "P4_shared_video_micro_batch_4", "P4_shared_video_micro_batch_8"):
        assert results[name]["max_abs_loss_diff"] < 1e-4
    assert len(results["P2_micro_batch_8"]["update_seconds"]) == 3
    assert report["selected"] == "P4_shared_video_micro_batch_8"


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
@pytest.mark.parametrize(
    ("failed", "n_variants_run"),
    [(("P0_scale_code",), 1), (("P0_repeat",), 8), (tuple(_STEADY_SECONDS), 1)],
)
def test_benchmark_without_both_p0_runs_is_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed: tuple[str, ...], n_variants_run: int
) -> None:
    with pytest.raises(RuntimeError, match="not valid"):
        _run_tiny_benchmark(tmp_path, monkeypatch, out_of_memory=failed)
    report = json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))
    assert report["complete"] is report["valid_for_selection"] is False
    assert len(report["variants"]) == n_variants_run
    assert "selected" not in report


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_benchmark_measures_again_when_the_p0_runs_differ_too_much(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Astra's example: a slow first P0 run makes P2 look 11% faster, while it is only 3% faster than the second."""
    seconds = {k: [2.0, 2.0] for k in _STEADY_SECONDS}
    seconds["P1_bundled_readback"] = [1.9]
    seconds["P2_micro_batch_8"] = [1.78, 1.78]
    seconds["P0_scale_code"] = [2.0, 1.85]
    seconds["P0_repeat"] = [1.84]
    report = _run_tiny_benchmark(tmp_path, monkeypatch, seconds=seconds)
    runs = report["mean_update_seconds_per_run"]
    assert runs["P0_scale_code"] == [2.0, 1.84, 1.85]
    assert runs["P2_micro_batch_8"] == [1.78, 1.78]
    assert sorted(len(r) for r in runs.values()) == [1, 1, 1, 1, 2, 2, 3]  # fastest of each kind, and P0
    gain = report["time_gains"]["P2_micro_batch_8"]
    assert gain["vs_each_p0"][0] == pytest.approx(0.11)
    assert gain["conservative"] == pytest.approx(1 - 1.78 / 1.84)
    assert report["selected"] == "P1_bundled_readback"


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
@pytest.mark.parametrize(
    ("p1", "p2", "p3", "p4", "expected"),
    [  # The examples of the reviewer. `None`: out of memory or failed a check.
        (0.05, 0.17, 0.19, 0.21, "P2_micro_batch_8"),
        (0.04, 0.18, None, 0.36, "P4_shared_video_micro_batch_8"),
        (0.08, 0.19, 0.31, 0.32, "P3_micro_batch_16"),
        (0.03, 0.08, None, 0.17, "P1_bundled_readback"),
        (0.06, 0.21, 0.26, None, "P3_micro_batch_16"),
        (None, 0.08, None, None, "P0_scale_code"),
    ],
)
def test_selection_rule_follows_the_registered_examples(
    p1: float | None, p2: float | None, p3: float | None, p4: float | None, expected: str
) -> None:
    from embodied_rl.b2.throughput import select_variant

    names = ("P1_bundled_readback", "P2_micro_batch_8", "P3_micro_batch_16", "P4_shared_video_micro_batch_8")
    gains = {name: gain for name, gain in zip(names, (p1, p2, p3, p4), strict=True) if gain is not None}
    assert select_variant(gains, set(gains)) == expected


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
def test_rejection_reasons_cover_memory_numbers_and_isolation() -> None:
    from embodied_rl.b2.throughput import VARIANTS, rejection_reasons

    def reasons(*, free: float = 0.4, p1_diff: float = 0.0, numeric_ok: bool = True, isolated: bool = True) -> dict[str, Any]:
        variants = {
            v.name: {"status": "ok", "free_memory_fraction": free, "relative_weight_diff": 0.0} for v in VARIANTS
        }
        variants["P1_bundled_readback"]["relative_weight_diff"] = p1_diff
        numeric = {v.name: {"passed": numeric_ok} for v in VARIANTS}
        gains = {v.name: {"vs_mean_p0": 0.1} for v in VARIANTS}
        return rejection_reasons(variants, numeric, {"passed": isolated}, gains)

    assert not any(reasons().values())
    assert all(r == ["too_little_free_memory"] for r in reasons(free=0.1).values())
    assert reasons(p1_diff=1e-6)["P1_bundled_readback"] == ["deviates_more_than_p0_repeat"]
    rejected = {name for name, found in reasons(numeric_ok=False).items() if found}
    assert rejected == {v.name for v in VARIANTS if v.name[:2] in ("P2", "P3", "P4")}
    rejected = {name for name, found in reasons(isolated=False).items() if found}
    assert rejected == {v.name for v in VARIANTS if v.shared_visual_prefix}


# The Colab benchmark runs the "cuda" versions on its own GPU and library versions before it measures anything.
on_cpu_and_cuda = pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not _has_cuda(), reason="Needs a CUDA GPU"))],
)


def _set_llm_precision(policy: Any, precision: str) -> None:
    """The policy always uses BF16 on CUDA and FP32 on the CPU, so a test must choose the precision itself."""
    import torch

    policy._llm_autocast_ctx = lambda: torch.autocast(policy.device, dtype=torch.bfloat16, enabled=precision == "bf16")


def _shared_prefix_inputs(
    cfg: dict[str, Any], feats: dict[str, np.ndarray]
) -> tuple[Any, list[str], list[int]]:
    """Three videos with 4, 2 and 1 instructions of different lengths, in mixed order."""
    import torch

    videos = torch.from_numpy(np.stack(list(feats.values())[:3]))
    texts = [
        format_b2_goal_instruction(cfg, goal, prompt_mode="train", template_idx=t)
        for t in (0, 1)
        for goal in ("upper", "lower")
    ]
    instructions = [texts[0], texts[1], texts[2] + " Do it now please.", texts[3], "Push up.", texts[1], texts[0]]
    return videos, instructions, [0, 1, 0, 0, 2, 1, 0]


@on_cpu_and_cuda
@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_shared_visual_prefix_matches_separate_sequences(precision: str, device: str) -> None:
    """Outputs and gradients must equal those of one separate sequence per decision.

    FP32 proves that the mask and the positions are right. In BF16 the two goals add up their gradients for the shared
    video in low precision, so there the registered 2% limit for the whole gradient applies.
    """
    import torch

    from embodied_rl.b2.throughput import NUMERIC_LIMITS

    policy, cfg, _, feats = _tiny_lora_setup(device=device)
    _set_llm_precision(policy, precision)
    with torch.no_grad():  # LoRA starts at zero; give it an effect so its gradients are tested as well
        for module in policy.motor_lora_modules.values():
            module.lora_B.copy_(0.05 * torch.randn(module.lora_B.shape, generator=torch.Generator().manual_seed(3)))
    videos, instructions, history_index = _shared_prefix_inputs(cfg, feats)
    params = [p for g in policy.parameter_groups() for p in g["params"]]
    policy.train_mode()

    def run(shared: bool) -> tuple[Any, Any, list[Any]]:
        policy_kwargs = {"history_index": history_index} if shared else {}
        out = policy.forward_motor(videos if shared else videos[history_index], instructions, **policy_kwargs)
        weights = torch.arange(1, out.logits.numel() + 1, device=device).reshape_as(out.logits) / out.logits.numel()
        loss = (out.logits * weights).sum() + out.offset_norm_pred.square().sum()
        return out.logits, out.offset_norm_pred, list(torch.autograd.grad(loss, params))

    logits, offsets, grads = run(shared=False)
    shared_logits, shared_offsets, shared_grads = run(shared=True)
    assert all(float(grad.norm()) > 0.0 for grad in grads)
    if precision == "bf16":
        flat, shared_flat = (torch.cat([g.flatten() for g in gs]) for gs in (grads, shared_grads))
        assert float((shared_flat - flat).norm() / flat.norm()) < NUMERIC_LIMITS["max_relative_grad_diff"]
        return
    torch.testing.assert_close(shared_logits, logits, rtol=0, atol=1e-5)
    torch.testing.assert_close(shared_offsets, offsets, rtol=0, atol=1e-5)
    for shared_grad, grad in zip(shared_grads, grads, strict=True):
        assert float((shared_grad - grad).norm() / grad.norm()) < 1e-4


@on_cpu_and_cuda
@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_shared_visual_prefix_never_leaks_between_goals_or_videos(device: str) -> None:
    import torch

    policy, cfg, _, feats = _tiny_lora_setup(device=device)
    videos, instructions, history_index = _shared_prefix_inputs(cfg, feats)
    policy.eval_mode()
    with torch.no_grad():
        before = policy.forward_motor(videos, instructions, history_index=history_index).logits
        changed_text = [*instructions]
        words = changed_text[0].split()
        changed_text[0] = " ".join(["Pull", *words[1:]])  # first instruction of video 0, same length
        after_text = policy.forward_motor(videos, changed_text, history_index=history_index).logits
        changed_videos = videos.clone()
        changed_videos[1] = videos[2]
        after_video = policy.forward_motor(changed_videos, instructions, history_index=history_index).logits

    changed_by_text = ((after_text - before).abs().amax(dim=1) > 1e-5).tolist()
    changed_by_video = ((after_video - before).abs().amax(dim=1) > 1e-5).tolist()
    assert changed_by_text == [i == 0 for i in range(len(instructions))]
    assert changed_by_video == [h == 1 for h in history_index]


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_shared_visual_prefix_rejects_wrong_index_and_attention() -> None:
    policy, cfg, _, feats = _tiny_lora_setup()
    videos, instructions, history_index = _shared_prefix_inputs(cfg, feats)
    for wrong in (history_index[:-1], [0] * len(instructions), [0, 1, 0, 0, 3, 1, 0]):
        with pytest.raises(ValueError, match="history_index"):
            policy.forward_motor(videos, instructions, history_index=wrong)
    policy.llm.config._attn_implementation = "eager"
    with pytest.raises(ValueError, match="only SDPA"):
        policy.forward_motor(videos, instructions, history_index=history_index)


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS), reason="PyTorch + Transformers required")
def test_training_with_shared_visual_prefix_follows_the_normal_training() -> None:
    import torch

    from embodied_rl.b2.train import _build_warmup_cosine_scheduler, _step_one_update_plan, build_b2_update_stream

    losses: dict[bool, list[float]] = {}
    llm_tokens: dict[bool, int] = {}
    for shared in (False, True):
        policy, cfg, labels, feats = _tiny_lora_setup()
        plans, _ = build_b2_update_stream(labels, cfg, sampler_seed=101, total_updates=5)
        token_counts: list[int] = []
        policy.llm.get_decoder().register_forward_pre_hook(
            lambda _m, _a, kw, counts=token_counts: counts.append(kw["inputs_embeds"].shape[:2].numel()), with_kwargs=True
        )
        optimizer = torch.optim.AdamW(policy.parameter_groups())
        scheduler = _build_warmup_cosine_scheduler(optimizer, total_updates=5, warmup_updates=1)
        policy.train_mode()
        losses[shared] = [
            _step_one_update_plan(
                policy,
                plan,
                feats,
                offset_scale_mm=144.0,
                offset_weight=0.5,
                smooth_l1_beta=0.1,
                optimizer=optimizer,
                scheduler=scheduler,
                grad_clip=1.0,
                shared_visual_prefix=shared,
            )["loss_total"]
            for plan in plans
        ]
        llm_tokens[shared] = sum(token_counts)
    assert losses[True] == pytest.approx(losses[False], abs=1e-4)
    assert losses[True][-1] != losses[True][0]
    assert llm_tokens[True] < llm_tokens[False]
