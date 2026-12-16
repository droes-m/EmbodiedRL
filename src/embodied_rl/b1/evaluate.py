"""Gate B1 Week 3/4 evaluator, paired bootstrap, immutable freeze lock, baselines, and scorecard generator.

Implements Section 4 & 5 of `docs/GATE_B1_IMPLEMENTATIEPLAN.md` and `docs/GATE_B1_WEEK3_PLAN.md`:
  - Unified 101-question KV-cache prefix scoring per history (`49 upper + 49 lower + 3 obs`).
  - Direct KV-cache action & task-success parity verification on a fixed subset (catches argmax flips!).
  - Adjacent action-pair precision metric (`adjacent_action_pair_acc`, 6 mm neighbors with opposite outcomes).
  - Experiment A zero-shot semantic transfer (`mm -> cm` + unseen wording) & language-regression drift check.
  - Pure-NumPy 10,000x paired bootstrap on `root_id`, simulator replay verification, immutable `selection.json`
    freeze lock with checkpoint SHA-256 verification, and reproducible `scorecard.md` with 3 end-review cases.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np

from embodied_rl.b1.baselines import (
    compute_auprc,
    compute_balanced_accuracy,
    summarize_vjepa_clip_feature,
    summarize_vjepa_spatial_3x3,
)
from embodied_rl.b1.dataset import (
    _enhanced_rgb_features_from_series,
    compute_dataset_hash,
    extract_rgb_frame_series,
    get_dataset_dir,
)
from embodied_rl.b1.model import (
    GateB1QwenModel,
    cuda_sync,
    format_action_question,
)
from embodied_rl.b1.train import build_b1_training_examples, select_nested_lateral_records
from embodied_rl.b1.vision import _sha256_file, load_split_manifest, load_vision_cache, resolve_vision_cache_dir
from embodied_rl.sim.intercept import DecisionState, InterceptSim, ShapeSpec


def choose_action_index_deterministic(scores_49: np.ndarray, offsets_mm: list[int] | np.ndarray) -> int:
    """Choose argmax index with outcome-independent tie-break (closest to 0 mm, then smallest offset)."""
    sc = np.asarray(scores_49, dtype=np.float64).ravel()
    offs = np.asarray(offsets_mm, dtype=np.int64).ravel()
    if sc.size == 0 or sc.size != offs.size:
        raise ValueError(f"Mismatched scores ({sc.size}) and offsets ({offs.size})")
    best_val = float(np.max(sc))
    tied = np.nonzero(sc == best_val)[0]
    if tied.size == 1:
        return int(tied[0])
    # Deterministic tie-break: smallest |offset_mm|, then smallest offset_mm
    tied_sorted = sorted(tied.tolist(), key=lambda idx: (abs(int(offs[idx])), int(offs[idx])))
    return int(tied_sorted[0])


def compute_adjacent_action_pair_wlt(
    scores_49: np.ndarray,
    succ_vec: np.ndarray,
    *,
    tie_eps: float = 1e-12,
) -> tuple[int, int, int]:
    """Count `(wins, losses, ties)` over all adjacent 6 mm action pairs `(i, i+1)` where exactly one succeeds."""
    sc = np.asarray(scores_49, dtype=np.float64).ravel()
    su = np.asarray(succ_vec, dtype=bool).ravel()
    wins = 0
    losses = 0
    ties = 0
    for i in range(len(su) - 1):
        if su[i] != su[i + 1]:
            win_i = i if su[i] else (i + 1)
            lose_i = (i + 1) if su[i] else i
            diff = float(sc[win_i] - sc[lose_i])
            if diff > tie_eps:
                wins += 1
            elif diff < -tie_eps:
                losses += 1
            else:
                ties += 1
    return wins, losses, ties


def compute_adjacent_action_pair_accuracy(
    scores_49: np.ndarray,
    succ_vec: np.ndarray,
) -> tuple[int, int]:
    """Count `(correct, total)` over all adjacent 6 mm action pairs `(i, i+1)` where exactly one succeeds."""
    w, l, t = compute_adjacent_action_pair_wlt(scores_49, succ_vec)
    return w, w + l + t


def _compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Exact tie-aware Mann-Whitney / trapezoidal ROC-AUC (threshold-free discrimination metric)."""
    yt = np.asarray(y_true, dtype=bool).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int(yt.sum())
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(ys, kind="mergesort")
    ys_s = ys[order]
    yt_s = yt[order]
    # Average ranks for tied scores (1-based)
    ranks = np.empty(ys_s.size, dtype=np.float64)
    i = 0
    while i < ys_s.size:
        j = i + 1
        while j < ys_s.size and ys_s[j] == ys_s[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(ranks[yt_s].sum())
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return round(float(auc), 4)


def evaluate_gate_p_criteria(
    model_eval: dict[str, Any],
    *,
    min_complete_roots: int = 200,
    min_decisions: int = 800,
    min_kv_decisions: int = 128,
    min_per_quadrant: int = 32,
    min_argmax_match: float = 0.98,
    max_win_to_fail_flips: int = 0,
    max_top1_tie_rate: float = 0.10,
) -> dict[str, Any]:
    """Enforceable scientific Gate P criteria (numerical reliability + KV-cache parity + full coverage)."""
    tm = dict(model_eval.get("task_metrics") or {})
    kvp = dict(model_eval.get("kv_cache_action_parity") or {})
    qcounts = dict(kvp.get("quadrant_counts") or {})

    n_roots = int(tm.get("n_complete_roots") or 0)
    n_dec = int(tm.get("n_decisions") or 0)
    top1_tie_rate = tm.get("top1_tie_rate")
    kv_dec = int(kvp.get("n_decisions_checked") or 0)
    kv_argmax = kvp.get("argmax_match_rate")
    kv_flips = kvp.get("success_to_fail_flips")
    req_quads = ("neg_lower", "neg_upper", "pos_lower", "pos_upper")

    checks = {
        "complete_roots_ok": n_roots >= min_complete_roots,
        "decisions_ok": n_dec >= min_decisions,
        "kv_decisions_ok": kv_dec >= min_kv_decisions,
        "kv_quadrants_ok": all(int(qcounts.get(q, 0)) >= min_per_quadrant for q in req_quads),
        "kv_argmax_match_ok": kv_argmax is not None and float(kv_argmax) >= min_argmax_match,
        "kv_win_to_fail_flips_ok": kv_flips is not None and int(kv_flips) <= max_win_to_fail_flips,
        "top1_tie_rate_ok": top1_tie_rate is not None and float(top1_tie_rate) < max_top1_tie_rate,
    }
    failures: list[str] = []
    if not checks["complete_roots_ok"]:
        failures.append(f"n_complete_roots={n_roots} < {min_complete_roots}")
    if not checks["decisions_ok"]:
        failures.append(f"n_decisions={n_dec} < {min_decisions}")
    if not checks["kv_decisions_ok"]:
        failures.append(f"kv_decisions={kv_dec} < {min_kv_decisions}")
    if not checks["kv_quadrants_ok"]:
        failures.append(f"kv_quadrant_counts={qcounts} (need >={min_per_quadrant} each)")
    if not checks["kv_argmax_match_ok"]:
        failures.append(f"kv_argmax_match_rate={kv_argmax} < {min_argmax_match}")
    if not checks["kv_win_to_fail_flips_ok"]:
        failures.append(f"kv_success_to_fail_flips={kv_flips} > {max_win_to_fail_flips}")
    if not checks["top1_tie_rate_ok"]:
        failures.append(f"top1_tie_rate={top1_tie_rate} >= {max_top1_tie_rate}")

    return {
        "gate_p_passed": all(checks.values()),
        "checks": checks,
        "failures": failures,
        "measured": {
            "n_complete_roots": n_roots,
            "n_decisions": n_dec,
            "overall_success": tm.get("overall_success"),
            "top1_tie_rate": top1_tie_rate,
            "median_top1_top2_margin": tm.get("median_top1_top2_margin"),
            "kv_n_decisions": kv_dec,
            "kv_quadrant_counts": qcounts,
            "kv_argmax_match_rate": kv_argmax,
            "kv_success_to_fail_flips": kv_flips,
            "kv_max_logit_diff": kvp.get("max_logit_diff"),
        },
        "thresholds": {
            "min_complete_roots": min_complete_roots,
            "min_decisions": min_decisions,
            "min_kv_decisions": min_kv_decisions,
            "min_per_quadrant": min_per_quadrant,
            "min_argmax_match": min_argmax_match,
            "max_win_to_fail_flips": max_win_to_fail_flips,
            "max_top1_tie_rate": max_top1_tie_rate,
        },
    }


def _compute_best_threshold_bacc(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float | None, float | None]:
    """Compute best achievable balanced accuracy across thresholds (separates calibration drift from missing signal)."""
    yt = np.asarray(y_true, dtype=bool).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    if yt.size == 0 or yt.all() or (~yt).all():
        return None, None
    uniq = np.unique(ys)
    if uniq.size == 1:
        return 0.5, float(uniq[0])
    mids = 0.5 * (uniq[:-1] + uniq[1:])
    best_bacc = -1.0
    best_th = 0.0
    for th in mids:
        b = compute_balanced_accuracy(yt, ys > th)
        if not math.isnan(b) and b > best_bacc:
            best_bacc = float(b)
            best_th = float(th)
    return round(best_bacc, 4), round(best_th, 5)


def summarize_predictions_records(
    pred_records: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    *,
    require_complete_roots: bool = True,
) -> dict[str, Any]:
    """Recompute all task, paired, adjacent-precision, shape, and AUPRC metrics purely from saved predictions."""
    lbl_by_hid = {str(r["history_id"]): r for r in labels}
    by_root: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}
    all_y_true: list[np.ndarray] = []
    all_y_score: list[np.ndarray] = []
    goal_y_true: dict[int, list[np.ndarray]] = {}
    goal_y_score: dict[int, list[np.ndarray]] = {}

    adj_wins = 0
    adj_losses = 0
    adj_ties = 0
    top1_ties = 0
    top1_top2_margins: list[float] = []
    score_spans: list[float] = []
    by_shape: dict[str, list[float]] = {}
    by_speed: dict[str, list[float]] = {"fast": [], "slow": []}

    for pr in pred_records:
        hid = str(pr["history_id"])
        rec = lbl_by_hid.get(hid)
        if rec is None:
            continue
        rid = str(rec["root_id"])
        var = str(rec["variant"])
        g_idx = int(pr["goal_idx"])
        succ_vec = np.asarray(rec["action_success"][g_idx], dtype=bool)
        scores = np.asarray(pr["scores_49"], dtype=np.float64)
        chosen_idx = choose_action_index_deterministic(scores, rec["action_offsets_mm"])
        chosen_ok = bool(succ_vec[chosen_idx])
        oracle_ok = bool(succ_vec.any())

        if scores.size >= 2:
            s_sorted = np.sort(scores)[::-1]
            m12 = float(s_sorted[0] - s_sorted[1])
            top1_top2_margins.append(m12)
            if m12 <= 1e-6:
                top1_ties += 1
            score_spans.append(float(s_sorted[0] - s_sorted[-1]))

        entry = {
            "history_id": hid,
            "root_id": rid,
            "variant": var,
            "goal_idx": g_idx,
            "chosen_idx": chosen_idx,
            "chosen_offset_mm": int(rec["action_offsets_mm"][chosen_idx]),
            "chosen_success": chosen_ok,
            "oracle_success": oracle_ok,
            "succ_vec": succ_vec,
            "scores": scores,
        }
        by_root.setdefault(rid, {}).setdefault(var, {})[g_idx] = entry

        all_y_true.append(succ_vec.astype(np.int64))
        all_y_score.append(scores)
        goal_y_true.setdefault(g_idx, []).append(succ_vec.astype(np.int64))
        goal_y_score.setdefault(g_idx, []).append(scores)

        aw, al, atie = compute_adjacent_action_pair_wlt(scores, succ_vec)
        adj_wins += aw
        adj_losses += al
        adj_ties += atie

        sh = str(rec.get("shape_name") or "id_block")
        by_shape.setdefault(sh, []).append(1.0 if chosen_ok else 0.0)
        spd_k = "fast" if rec["obs_labels"].get("fast_speed") else "slow"
        by_speed[spd_k].append(1.0 if chosen_ok else 0.0)

    # Primary root-level aggregation (each root counts EXACTLY once!)
    per_root_success: dict[str, float] = {}
    per_root_oracle: dict[str, float] = {}
    both_dir_num = 0
    both_dir_den = 0
    both_dir_disjoint_num = 0
    both_dir_disjoint_den = 0
    both_goal_num = 0
    both_goal_den = 0
    both_goal_disjoint_num = 0
    both_goal_disjoint_den = 0
    goal_swap_same = 0
    goal_swap_disjoint_same = 0
    goal_swap_abs_diffs: list[int] = []
    goal_swap_corrs: list[float] = []

    incomplete_roots: list[str] = []
    for rid, vmap in sorted(by_root.items()):
        root_vals: list[float] = []
        root_oracles: list[float] = []
        for var, gmap in vmap.items():
            for g_idx, ent in gmap.items():
                root_vals.append(1.0 if ent["chosen_success"] else 0.0)
                root_oracles.append(1.0 if ent["oracle_success"] else 0.0)
            # Both goals for this single history
            if 0 in gmap and 1 in gmap:
                both_goal_den += 1
                ok0, ok1 = gmap[0]["chosen_success"], gmap[1]["chosen_success"]
                if ok0 and ok1:
                    both_goal_num += 1
                same_act = gmap[0]["chosen_idx"] == gmap[1]["chosen_idx"]
                if same_act:
                    goal_swap_same += 1
                goal_swap_abs_diffs.append(abs(gmap[0]["chosen_offset_mm"] - gmap[1]["chosen_offset_mm"]))
                sc0, sc1 = gmap[0]["scores"], gmap[1]["scores"]
                if sc0.size >= 2 and float(np.std(sc0)) > 1e-12 and float(np.std(sc1)) > 1e-12:
                    corr_v = float(np.corrcoef(sc0, sc1)[0, 1])
                    if not math.isnan(corr_v):
                        goal_swap_corrs.append(corr_v)
                s0, s1 = gmap[0]["succ_vec"], gmap[1]["succ_vec"]
                if bool(s0.any()) and bool(s1.any()) and not bool(np.any(s0 & s1)):
                    both_goal_disjoint_den += 1
                    if ok0 and ok1:
                        both_goal_disjoint_num += 1
                    if same_act:
                        goal_swap_disjoint_same += 1
        if len(root_vals) != 4 or not ("pos" in vmap and "neg" in vmap and 0 in vmap["pos"] and 1 in vmap["pos"] and 0 in vmap["neg"] and 1 in vmap["neg"]):
            incomplete_roots.append(f"{rid}(n={len(root_vals)})")
        if root_vals:
            per_root_success[rid] = float(np.mean(root_vals))
            per_root_oracle[rid] = float(np.mean(root_oracles))

        # Both directions per goal for this root pair
        if "pos" in vmap and "neg" in vmap:
            for g_idx in sorted(set(vmap["pos"].keys()) & set(vmap["neg"].keys())):
                ep, en = vmap["pos"][g_idx], vmap["neg"][g_idx]
                both_dir_den += 1
                if ep["chosen_success"] and en["chosen_success"]:
                    both_dir_num += 1
                sp, sn = ep["succ_vec"], en["succ_vec"]
                if bool(sp.any()) and bool(sn.any()) and not bool(np.any(sp & sn)):
                    both_dir_disjoint_den += 1
                    if ep["chosen_success"] and en["chosen_success"]:
                        both_dir_disjoint_num += 1

    if require_complete_roots and incomplete_roots:
        raise ValueError(
            f"Incomplete root_ids detected ({len(incomplete_roots)}/{len(by_root)} do not have all 4 pos/neg x upper/lower decisions): "
            f"{incomplete_roots[:5]}"
        )

    overall = float(np.mean(list(per_root_success.values()))) if per_root_success else 0.0
    oracle = float(np.mean(list(per_root_oracle.values()))) if per_root_oracle else 0.0

    y_t_all = np.concatenate(all_y_true) if all_y_true else np.zeros(0, dtype=np.int64)
    y_s_all = np.concatenate(all_y_score) if all_y_score else np.zeros(0, dtype=np.float64)
    auprc_all = compute_auprc(y_t_all, y_s_all) if y_t_all.size else float("nan")
    prev_all = float(np.mean(y_t_all)) if y_t_all.size else float("nan")

    auprc_by_goal: dict[str, dict[str, float | None]] = {}
    for g_idx in sorted(goal_y_true.keys()):
        yt = np.concatenate(goal_y_true[g_idx])
        ys = np.concatenate(goal_y_score[g_idx])
        ap = compute_auprc(yt, ys)
        auprc_by_goal[str(g_idx)] = {
            "auprc": round(float(ap), 4) if not math.isnan(ap) else None,
            "prevalence": round(float(np.mean(yt)), 4),
        }

    adj_total = adj_wins + adj_losses + adj_ties
    n_dec_total = len(pred_records)
    return {
        "n_roots": len(per_root_success),
        "n_complete_roots": len(per_root_success) - len(incomplete_roots),
        "n_decisions": n_dec_total,
        "overall_success": round(overall, 4),
        "oracle_success": round(oracle, 4),
        "oracle_gap_pp": round(100.0 * (oracle - overall), 2),
        "both_directions_success": round(both_dir_num / max(both_dir_den, 1), 4) if both_dir_den else None,
        "both_directions_counts": [both_dir_num, both_dir_den],
        "both_directions_disjoint_success": round(both_dir_disjoint_num / max(both_dir_disjoint_den, 1), 4)
        if both_dir_disjoint_den
        else None,
        "both_directions_disjoint_counts": [both_dir_disjoint_num, both_dir_disjoint_den],
        "both_goals_success": round(both_goal_num / max(both_goal_den, 1), 4) if both_goal_den else None,
        "both_goals_counts": [both_goal_num, both_goal_den],
        "both_goals_disjoint_success": round(both_goal_disjoint_num / max(both_goal_disjoint_den, 1), 4)
        if both_goal_disjoint_den
        else None,
        "both_goals_disjoint_counts": [both_goal_disjoint_num, both_goal_disjoint_den],
        "adjacent_action_pair_acc": round(adj_wins / max(adj_total, 1), 4) if adj_total else None,
        "adjacent_action_pair_counts": [adj_wins, adj_total],
        "adjacent_action_pair_wlt": [adj_wins, adj_losses, adj_ties],
        "goal_swap_same_action_rate": round(goal_swap_same / max(both_goal_den, 1), 4) if both_goal_den else None,
        "goal_swap_same_action_counts": [goal_swap_same, both_goal_den],
        "goal_swap_disjoint_same_action_rate": round(goal_swap_disjoint_same / max(both_goal_disjoint_den, 1), 4)
        if both_goal_disjoint_den
        else None,
        "goal_swap_median_abs_offset_diff_mm": round(float(np.median(goal_swap_abs_diffs)), 2)
        if goal_swap_abs_diffs
        else None,
        "goal_swap_median_score_corr": round(float(np.median(goal_swap_corrs)), 4) if goal_swap_corrs else None,
        "top1_tie_rate": round(top1_ties / max(n_dec_total, 1), 4) if n_dec_total else None,
        "top1_tie_count": top1_ties,
        "median_top1_top2_margin": round(float(np.median(top1_top2_margins)), 6) if top1_top2_margins else None,
        "median_score_span": round(float(np.median(score_spans)), 6) if score_spans else None,
        "auprc": round(float(auprc_all), 4) if not math.isnan(auprc_all) else None,
        "prevalence": round(float(prev_all), 4) if not math.isnan(prev_all) else None,
        "auprc_by_goal": auprc_by_goal,
        "success_by_shape": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_shape.items()) if v},
        "success_by_speed": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_speed.items()) if v},
        "per_root_success": {k: round(v, 6) for k, v in per_root_success.items()},
    }


def compute_paired_bootstrap(
    per_root_a: dict[str, float],
    per_root_b: dict[str, float],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
    require_exact_roots: bool = True,
) -> dict[str, Any]:
    """10,000x paired bootstrap over `root_id`s computing `(A - B)` in percentage points and 95% CI."""
    keys_a = set(per_root_a.keys())
    keys_b = set(per_root_b.keys())
    if require_exact_roots and keys_a != keys_b:
        raise ValueError(
            f"Paired bootstrap root_id mismatch: only_in_a={len(keys_a - keys_b)}, only_in_b={len(keys_b - keys_a)}"
        )
    roots = sorted(keys_a & keys_b)
    if not roots:
        raise ValueError("No overlapping root_ids between model A and baseline B for paired bootstrap!")
    a_arr = np.asarray([float(per_root_a[r]) for r in roots], dtype=np.float64)
    b_arr = np.asarray([float(per_root_b[r]) for r in roots], dtype=np.float64)
    diffs = a_arr - b_arr
    mean_diff = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    n = len(roots)
    # Chunked vectorized bootstrap so 10,000 x 400 stays fast & tiny memory
    boot_means = np.empty(n_resamples, dtype=np.float64)
    chunk = 2000
    for s in range(0, n_resamples, chunk):
        e = min(n_resamples, s + chunk)
        idx = rng.integers(0, n, size=(e - s, n))
        boot_means[s:e] = diffs[idx].mean(axis=1)

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_roots": n,
        "n_resamples": int(n_resamples),
        "mean_a": round(float(np.mean(a_arr)), 4),
        "mean_b": round(float(np.mean(b_arr)), 4),
        "diff_pp": round(100.0 * mean_diff, 2),
        "ci95_low_pp": round(100.0 * float(lo), 2),
        "ci95_high_pp": round(100.0 * float(hi), 2),
        "p_diff_gt_zero": round(float(np.mean(boot_means > 0.0)), 4),
    }


def evaluate_language_regression(
    wrapper: GateB1QwenModel,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Measure text-only Yes/No scores without visual prefix to monitor LLM drift (especially B1.2 LoRA)."""
    import torch

    qs = list(cfg.get("prompts", {}).get("language_regression_questions", []))
    if not qs:
        return {"n_questions": 0, "scores": {}}
    wrapper.eval_mode()
    with torch.inference_mode():
        sc = wrapper.score_binary(None, qs, include_vision=False).cpu().tolist()
    return {
        "n_questions": len(qs),
        "scores": {q: round(float(v), 4) for q, v in zip(qs, sc, strict=True)},
    }


def verify_predictions_with_mujoco(
    cfg: dict[str, Any],
    pred_records: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    *,
    max_verify: int = 32,
) -> dict[str, Any]:
    """Directly replay chosen actions in MuJoCo `InterceptSim` to verify label/evaluation integrity."""
    lbl_by_hid = {str(r["history_id"]): r for r in labels}
    goals_cfg = cfg["goals"]
    goals_tuple = tuple((str(g["name"]), float(g["center_y_m"]), float(g["half_width_m"])) for g in goals_cfg)
    shapes_cfg = cfg["shapes"]
    sims_by_shape: dict[str, InterceptSim] = {}

    checked = 0
    matches = 0
    try:
        for pr in pred_records[:max_verify]:
            rec = lbl_by_hid.get(str(pr["history_id"]))
            if rec is None:
                continue
            hs = rec["hidden_state"]
            sh_name = str(hs.get("shape_name", rec.get("shape_name", "id_block")))
            if sh_name not in sims_by_shape:
                sc = shapes_cfg[sh_name]
                shape_spec = ShapeSpec(
                    name=sh_name,
                    kind=str(sc["kind"]),
                    length_m=float(sc.get("length_m", 0.076)),
                    width_m=float(sc.get("width_m", 0.042)),
                    radius_m=float(sc.get("radius_m", 0.030)),
                )
                sims_by_shape[sh_name] = InterceptSim(shape_spec, goals=goals_tuple, enable_renderer=False)
            state = DecisionState(
                x=float(hs["x"]),
                y=float(hs["y"]),
                theta=float(hs["theta"]),
                vx=float(hs["vx"]),
                vy=float(hs["vy"]),
                omega=float(hs["omega"]),
                damp_rate=float(hs["damp_rate"]),
                shape_name=sh_name,
            )
            off_mm = int(pr["chosen_offset_mm"])
            g_idx = int(pr["goal_idx"])
            outcome, _ = sims_by_shape[sh_name].simulate_action(state, off_mm)
            replayed_ok = bool(outcome.success_by_goal[g_idx])
            checked += 1
            if replayed_ok == bool(pr["chosen_success"]):
                matches += 1
    finally:
        for s in sims_by_shape.values():
            s.close()
    return {
        "n_replayed": checked,
        "n_matched": matches,
        "all_matched": checked > 0 and matches == checked,
    }


def evaluate_b1_model_split(
    wrapper: GateB1QwenModel,
    cfg: dict[str, Any],
    feats_4d: dict[str, np.ndarray],
    labels: list[dict[str, Any]],
    *,
    split_name: str = "val",
    prompt_mode: str = "train",
    template_idx: int = 0,
    max_pairs: int | None = None,
    candidate_batch_size: int = 16,
    predictions_path: Path | None = None,
    obs_predictions_path: Path | None = None,
    run_kv_parity_check: bool = False,
    n_kv_parity_histories: int | None = None,
    n_kv_parity_pairs: int | None = None,
    kv_parity_out_path: Path | None = None,
    strict_kv_parity: bool = False,
    kv_parity_min_argmax_match: float | None = None,
    kv_parity_max_win_to_fail_flips: int | None = None,
) -> dict[str, Any]:
    """Evaluate a `GateB1QwenModel` on a split using unified 101-question KV-cache prefix scoring."""
    import torch

    selected_lat, _ = select_nested_lateral_records(labels, n_pairs=max_pairs)
    selected_lat = [r for r in selected_lat if str(r["history_id"]) in feats_4d]
    # Also include rotation diagnostic histories for rotation balanced accuracy if present and max_pairs is None
    rot_extra = (
        [r for r in labels if r.get("pair_kind") != "lateral" and str(r["history_id"]) in feats_4d]
        if max_pairs is None
        else []
    )
    goals = cfg["goals"]
    goal_names = [str(g["name"]) for g in goals]

    # Select fixed complete root_id pairs for unbiased 4-quadrant (pos/neg x upper/lower) KV-cache parity check
    tcfg = cfg.get("training", {})
    if n_kv_parity_pairs is not None:
        target_parity_pairs = int(n_kv_parity_pairs)
    elif n_kv_parity_histories is not None:
        target_parity_pairs = max(1, int(n_kv_parity_histories) // 2)
    else:
        target_parity_pairs = int(tcfg.get("kv_parity_eval_pairs", 32))
    root_variants: dict[str, set[str]] = {}
    for r in selected_lat:
        root_variants.setdefault(str(r["root_id"]), set()).add(str(r["variant"]))
    complete_roots = sorted(rid for rid, vs in root_variants.items() if {"pos", "neg"}.issubset(vs))
    parity_root_set = set(complete_roots[:target_parity_pairs]) if run_kv_parity_check else set()

    wrapper.eval_mode()
    pred_records: list[dict[str, Any]] = []
    obs_records: list[dict[str, Any]] = []
    obs_y_true: dict[str, list[bool]] = {"direction": [], "speed": [], "rotation": []}
    obs_y_pred: dict[str, list[bool]] = {"direction": [], "speed": [], "rotation": []}
    obs_y_score: dict[str, list[float]] = {"direction": [], "speed": [], "rotation": []}

    cuda_sync(wrapper.device)
    t0 = time.perf_counter()

    # Unbiased KV-cache action & task-success parity audit covering BOTH goals for BOTH directions!
    kv_parity_decisions = 0
    kv_argmax_matches = 0
    kv_cached_wins = 0
    kv_uncached_wins = 0
    kv_win_to_fail_flips = 0
    kv_fail_to_win_flips = 0
    kv_max_logit_diff = 0.0
    kv_max_prob_diff = 0.0
    kv_quadrant_counts: dict[str, int] = {}
    kv_top1_top2_margins: list[float] = []
    kv_exact_ties_cached = 0
    kv_exact_ties_uncached = 0

    with torch.inference_mode():
        for h_idx, rec in enumerate(selected_lat):
            hid = str(rec["history_id"])
            rid = str(rec["root_id"])
            offsets = [int(x) for x in rec["action_offsets_mm"]]
            vis_t = torch.from_numpy(feats_4d[hid])

            suite = wrapper.score_history_suite_with_prefix_cache(
                vis_t,
                cfg,
                offsets,
                goal_names=goal_names,
                obs_kinds=["direction", "speed", "rotation"],
                prompt_mode=prompt_mode,
                template_idx=template_idx,
                candidate_batch_size=candidate_batch_size,
            )

            # Observation predictions (save raw logits to separate calibration from missing signal!)
            obs_lbl = rec["obs_labels"]
            sc_dir = float(suite["obs_scores"]["direction"])
            sc_spd = float(suite["obs_scores"]["speed"])
            sc_rot = float(suite["obs_scores"]["rotation"])
            obs_y_true["direction"].append(bool(obs_lbl["moving_up"]))
            obs_y_pred["direction"].append(sc_dir > 0.0)
            obs_y_score["direction"].append(sc_dir)
            obs_y_true["speed"].append(bool(obs_lbl["fast_speed"]))
            obs_y_pred["speed"].append(sc_spd > 0.0)
            obs_y_score["speed"].append(sc_spd)
            if obs_lbl.get("rotating_cw") is not None:
                obs_y_true["rotation"].append(bool(obs_lbl["rotating_cw"]))
                obs_y_pred["rotation"].append(sc_rot > 0.0)
                obs_y_score["rotation"].append(sc_rot)
            obs_records.append(
                {
                    "root_id": rid,
                    "history_id": hid,
                    "variant": str(rec["variant"]),
                    "pair_kind": str(rec.get("pair_kind") or "lateral"),
                    "obs_labels": {
                        "moving_up": obs_lbl.get("moving_up"),
                        "fast_speed": obs_lbl.get("fast_speed"),
                        "rotating_cw": obs_lbl.get("rotating_cw"),
                    },
                    "obs_scores": {
                        "direction": round(sc_dir, 6),
                        "speed": round(sc_spd, 6),
                        "rotation": round(sc_rot, 6),
                    },
                }
            )

            # Action choices per goal (round to 6 decimals BEFORE tie-break so predictions.jsonl & recomputed metrics agree 100%!)
            for g_idx, g_name in enumerate(goal_names):
                sc_49 = np.round(suite["action_scores"][g_name].astype(np.float64), 6)
                succ_vec = np.asarray(rec["action_success"][g_idx], dtype=bool)
                chosen_i = choose_action_index_deterministic(sc_49, offsets)
                pred_records.append(
                    {
                        "root_id": rid,
                        "history_id": hid,
                        "variant_dir": str(rec["variant"]),
                        "split": split_name,
                        "shape_name": str(rec.get("shape_name") or "id_block"),
                        "goal_idx": g_idx,
                        "goal_name": g_name,
                        "prompt_mode": prompt_mode,
                        "model_variant": wrapper.variant,
                        "chosen_idx": chosen_i,
                        "chosen_offset_mm": int(offsets[chosen_i]),
                        "chosen_success": bool(succ_vec[chosen_i]),
                        "oracle_success": bool(succ_vec.any()),
                        "scores_49": sc_49.tolist(),
                    }
                )

            # Unbiased KV-cache action & task-success parity check on ALL goals for BOTH directions of selected pairs
            if run_kv_parity_check and rid in parity_root_set:
                vdir = str(rec["variant"])
                for g_idx, g_name in enumerate(goal_names):
                    succ_vec = np.asarray(rec["action_success"][g_idx], dtype=bool)
                    qs_49 = [
                        format_action_question(cfg, off, g_name, prompt_mode=prompt_mode, template_idx=template_idx)
                        for off in offsets
                    ]
                    uncached_chunks: list[np.ndarray] = []
                    for s in range(0, len(qs_49), candidate_batch_size):
                        sub_q = qs_49[s : s + candidate_batch_size]
                        vf_rep = vis_t.unsqueeze(0).expand(len(sub_q), -1, -1, -1, -1)
                        sc_u = wrapper.score_binary(vf_rep, sub_q, include_vision=True).cpu().numpy()
                        uncached_chunks.append(sc_u)
                    sc_unc = np.concatenate(uncached_chunks, axis=0)
                    sc_cac = suite["action_scores"][g_name]

                    kv_max_logit_diff = max(kv_max_logit_diff, float(np.max(np.abs(sc_cac - sc_unc))))
                    p_cac = 1.0 / (1.0 + np.exp(-np.clip(sc_cac, -30, 30)))
                    p_unc = 1.0 / (1.0 + np.exp(-np.clip(sc_unc, -30, 30)))
                    kv_max_prob_diff = max(kv_max_prob_diff, float(np.max(np.abs(p_cac - p_unc))))

                    s_unc_sorted = np.sort(sc_unc)[::-1]
                    s_cac_sorted = np.sort(sc_cac)[::-1]
                    if s_unc_sorted.size >= 2:
                        margin_u = float(s_unc_sorted[0] - s_unc_sorted[1])
                        kv_top1_top2_margins.append(margin_u)
                        if margin_u <= 1e-6:
                            kv_exact_ties_uncached += 1
                    if s_cac_sorted.size >= 2 and float(s_cac_sorted[0] - s_cac_sorted[1]) <= 1e-6:
                        kv_exact_ties_cached += 1

                    ic = choose_action_index_deterministic(sc_cac, offsets)
                    iu = choose_action_index_deterministic(sc_unc, offsets)
                    wc = bool(succ_vec[ic])
                    wu = bool(succ_vec[iu])
                    kv_parity_decisions += 1
                    qkey = f"{vdir}_{g_name}"
                    kv_quadrant_counts[qkey] = kv_quadrant_counts.get(qkey, 0) + 1
                    if ic == iu:
                        kv_argmax_matches += 1
                    if wc:
                        kv_cached_wins += 1
                    if wu:
                        kv_uncached_wins += 1
                    if wu and not wc:
                        kv_win_to_fail_flips += 1
                    if wc and not wu:
                        kv_fail_to_win_flips += 1

            # Periodic flushed progress heartbeat (~45s) to prevent silent Colab websocket drops during long evals
            if (h_idx + 1) % 40 == 0 or (h_idx + 1) == len(selected_lat):
                print(
                    f"[GateB1/eval:{split_name}:{prompt_mode}] {h_idx + 1}/{len(selected_lat)} histories "
                    f"(elapsed={time.perf_counter() - t0:.1f}s, kv_parity_dec={kv_parity_decisions})",
                    flush=True,
                )

        # Evaluate extra rotation diagnostic histories (observation only)
        for rec in rot_extra:
            if rec["obs_labels"].get("rotating_cw") is None:
                continue
            hid = str(rec["history_id"])
            vis_t = torch.from_numpy(feats_4d[hid])
            suite = wrapper.score_history_suite_with_prefix_cache(
                vis_t,
                cfg,
                [],
                goal_names=[],
                obs_kinds=["rotation"],
                prompt_mode=prompt_mode,
            )
            sc_rot_e = float(suite["obs_scores"]["rotation"])
            obs_y_true["rotation"].append(bool(rec["obs_labels"]["rotating_cw"]))
            obs_y_pred["rotation"].append(sc_rot_e > 0.0)
            obs_y_score["rotation"].append(sc_rot_e)
            obs_records.append(
                {
                    "root_id": str(rec["root_id"]),
                    "history_id": hid,
                    "variant": str(rec["variant"]),
                    "pair_kind": str(rec.get("pair_kind") or "rotation"),
                    "obs_labels": {"rotating_cw": rec["obs_labels"].get("rotating_cw")},
                    "obs_scores": {"rotation": round(sc_rot_e, 6)},
                }
            )

    cuda_sync(wrapper.device)
    eval_s = time.perf_counter() - t0

    if predictions_path is not None:
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        with predictions_path.open("w", encoding="utf-8") as pf:
            for pr in pred_records:
                pf.write(json.dumps(pr) + "\n")

    if obs_predictions_path is not None:
        obs_predictions_path.parent.mkdir(parents=True, exist_ok=True)
        with obs_predictions_path.open("w", encoding="utf-8") as of:
            for orow in obs_records:
                of.write(json.dumps(orow) + "\n")

    obs_metrics: dict[str, Any] = {}
    for okind in ("direction", "speed", "rotation"):
        if obs_y_true[okind]:
            yt_arr = np.asarray(obs_y_true[okind], dtype=bool)
            yp_arr = np.asarray(obs_y_pred[okind], dtype=bool)
            ys_arr = np.asarray(obs_y_score[okind], dtype=np.float64)
            bacc = compute_balanced_accuracy(yt_arr, yp_arr)
            roc_auc = _compute_roc_auc(yt_arr, ys_arr)
            best_bacc, best_th = _compute_best_threshold_bacc(yt_arr, ys_arr)
            obs_metrics[okind] = {
                "balanced_accuracy": round(float(bacc), 4) if not math.isnan(bacc) else None,
                "roc_auc": roc_auc,
                "best_threshold_bacc_optimistic": best_bacc,
                "best_threshold_bacc": best_bacc,
                "best_threshold": best_th,
                "score_mean": round(float(np.mean(ys_arr)), 4),
                "score_std": round(float(np.std(ys_arr)), 4),
                "n": len(obs_y_true[okind]),
            }
        else:
            obs_metrics[okind] = {"balanced_accuracy": None, "roc_auc": None, "best_threshold_bacc": None, "n": 0}

    task_metrics = summarize_predictions_records(pred_records, labels)
    kv_parity = None
    if run_kv_parity_check and kv_parity_decisions > 0:
        argmax_rate = kv_argmax_matches / kv_parity_decisions
        min_argmax = (
            float(kv_parity_min_argmax_match)
            if kv_parity_min_argmax_match is not None
            else float(tcfg.get("kv_parity_min_argmax_match", 0.98))
        )
        max_flips = (
            int(kv_parity_max_win_to_fail_flips)
            if kv_parity_max_win_to_fail_flips is not None
            else int(tcfg.get("kv_parity_max_win_to_fail_flips", 0))
        )
        parity_passed = (kv_win_to_fail_flips <= max_flips) and (argmax_rate >= min_argmax)
        kv_parity = {
            "n_pairs_checked": len(parity_root_set),
            "n_decisions_checked": kv_parity_decisions,
            "quadrant_counts": dict(sorted(kv_quadrant_counts.items())),
            "argmax_match_rate": round(argmax_rate, 4),
            "cached_task_success": round(kv_cached_wins / kv_parity_decisions, 4),
            "uncached_task_success": round(kv_uncached_wins / kv_parity_decisions, 4),
            "task_success_diff_pp": round(100.0 * (kv_cached_wins - kv_uncached_wins) / kv_parity_decisions, 2),
            "success_to_fail_flips": kv_win_to_fail_flips,
            "fail_to_success_flips": kv_fail_to_win_flips,
            "max_logit_diff": round(kv_max_logit_diff, 6),
            "max_prob_diff": round(kv_max_prob_diff, 6),
            "min_top1_top2_margin": round(float(min(kv_top1_top2_margins)), 6) if kv_top1_top2_margins else None,
            "median_top1_top2_margin": round(float(np.median(kv_top1_top2_margins)), 6) if kv_top1_top2_margins else None,
            "n_exact_ties_cached": kv_exact_ties_cached,
            "n_exact_ties_uncached": kv_exact_ties_uncached,
            "thresholds": {"min_argmax_match_rate": min_argmax, "max_success_to_fail_flips": max_flips},
            "parity_passed": bool(parity_passed),
        }
        if kv_parity_out_path is not None:
            kv_parity_out_path.parent.mkdir(parents=True, exist_ok=True)
            kv_parity_out_path.write_text(json.dumps(kv_parity, indent=2) + "\n", encoding="utf-8")
        if strict_kv_parity and not parity_passed:
            raise RuntimeError(
                f"KV-cache parity gate FAILED: argmax_match={argmax_rate:.4f} (min={min_argmax}), "
                f"success_to_fail_flips={kv_win_to_fail_flips} (max={max_flips}), "
                f"max_logit_diff={kv_max_logit_diff:.5f}"
            )

    return {
        "split": split_name,
        "variant": wrapper.variant,
        "prompt_mode": prompt_mode,
        "n_histories_evaluated": len(selected_lat),
        "eval_seconds": round(eval_s, 3),
        "histories_per_sec": round(len(selected_lat) / max(eval_s, 1e-6), 3),
        "obs_metrics": obs_metrics,
        "task_metrics": task_metrics,
        "kv_cache_action_parity": kv_parity,
        "predictions_path": str(predictions_path) if predictions_path is not None else None,
    }


def evaluate_unit_conflict_control(
    wrapper: GateB1QwenModel,
    cfg: dict[str, Any],
    feats_4d: dict[str, np.ndarray],
    labels: list[dict[str, Any]],
    *,
    template_idx: int = 0,
    max_pairs: int | None = None,
) -> dict[str, Any]:
    """Experiment A4 negative/diagnostic control: same numeral with `mm` vs `cm` (10x physical difference).

    Pairs valid grid offsets `X mm` vs `X cm` (= `10*X mm`) for `X in {-12, -6, +6, +12}` (so `±6 mm` vs
    `±60 mm` and `±12 mm` vs `±120 mm`), filtering to cases where EXACTLY ONE of the two physically succeeds.
    Tests whether pretrained Qwen genuinely understands unit conversion rather than matching numerals/order!
    """
    import torch

    selected_lat, _ = select_nested_lateral_records(labels, n_pairs=max_pairs)
    selected_lat = [r for r in selected_lat if str(r["history_id"]) in feats_4d]
    goal_names = [str(g["name"]) for g in cfg["goals"]]
    wrapper.eval_mode()

    n_pairs_tested = 0
    n_correct = 0
    n_mm_wins_correct = 0
    n_mm_wins_total = 0
    n_cm_wins_correct = 0
    n_cm_wins_total = 0
    n_numeral_baseline_correct = 0
    # Per-numeral (6 vs 12) balanced accuracy tracking (prevents numeral-only prior shortcut `6->cm, 12->mm`!)
    per_num_stats: dict[int, dict[str, int]] = {
        6: {"mm_ok": 0, "mm_n": 0, "cm_ok": 0, "cm_n": 0},
        12: {"mm_ok": 0, "mm_n": 0, "cm_ok": 0, "cm_n": 0},
    }
    abs_score_diffs: list[float] = []

    with torch.inference_mode():
        for rec in selected_lat:
            hid = str(rec["history_id"])
            offsets = [int(x) for x in rec["action_offsets_mm"]]
            off_to_idx = {off: idx for idx, off in enumerate(offsets)}
            vis_t = torch.from_numpy(feats_4d[hid])

            qs: list[str] = []
            meta_pairs: list[tuple[int, bool, bool]] = []
            for g_idx, g_name in enumerate(goal_names):
                succ = rec["action_success"][g_idx]
                for base_mm in (-12, -6, 6, 12):
                    cm_equiv_mm = base_mm * 10
                    if base_mm not in off_to_idx or cm_equiv_mm not in off_to_idx:
                        continue
                    ok_mm = bool(succ[off_to_idx[base_mm]])
                    ok_cm = bool(succ[off_to_idx[cm_equiv_mm]])
                    if ok_mm == ok_cm:
                        continue
                    q_mm = format_action_question(cfg, base_mm, g_name, prompt_mode="train", template_idx=template_idx)
                    q_cm = format_action_question(cfg, cm_equiv_mm, g_name, prompt_mode="unit_only", template_idx=template_idx)
                    qs.extend([q_mm, q_cm])
                    meta_pairs.append((abs(base_mm), ok_mm, ok_cm))

            if not qs:
                continue
            scores = wrapper.score_candidates_with_prefix_cache(vis_t, qs, candidate_batch_size=16).cpu().numpy()
            for pi, (num_mag, ok_mm, ok_cm) in enumerate(meta_pairs):
                s_mm = float(scores[2 * pi])
                s_cm = float(scores[2 * pi + 1])
                abs_score_diffs.append(abs(s_mm - s_cm))
                n_pairs_tested += 1
                # Numeral-only prior baseline derived from train distribution: 6 -> cm, 12 -> mm
                prior_prefers_cm = (num_mag == 6)
                if (ok_cm and prior_prefers_cm) or (ok_mm and not prior_prefers_cm):
                    n_numeral_baseline_correct += 1
                st_n = per_num_stats.setdefault(num_mag, {"mm_ok": 0, "mm_n": 0, "cm_ok": 0, "cm_n": 0})
                if ok_mm and not ok_cm:
                    n_mm_wins_total += 1
                    st_n["mm_n"] += 1
                    if s_mm > s_cm:
                        n_correct += 1
                        n_mm_wins_correct += 1
                        st_n["mm_ok"] += 1
                elif ok_cm and not ok_mm:
                    n_cm_wins_total += 1
                    st_n["cm_n"] += 1
                    if s_cm > s_mm:
                        n_correct += 1
                        n_cm_wins_correct += 1
                        st_n["cm_ok"] += 1

    per_num_bacc: dict[str, float | None] = {}
    bacc_vals: list[float] = []
    for num_mag, st_n in sorted(per_num_stats.items()):
        if st_n["mm_n"] > 0 and st_n["cm_n"] > 0:
            ba = 0.5 * (st_n["mm_ok"] / st_n["mm_n"] + st_n["cm_ok"] / st_n["cm_n"])
            per_num_bacc[str(num_mag)] = round(ba, 4)
            bacc_vals.append(ba)
        else:
            per_num_bacc[str(num_mag)] = None

    return {
        "n_contrastive_pairs": n_pairs_tested,
        "unit_conflict_accuracy": round(n_correct / max(n_pairs_tested, 1), 4) if n_pairs_tested else None,
        "numeral_only_baseline_accuracy": round(n_numeral_baseline_correct / max(n_pairs_tested, 1), 4) if n_pairs_tested else None,
        "balanced_accuracy_by_numeral": per_num_bacc,
        "macro_balanced_accuracy": round(float(np.mean(bacc_vals)), 4) if bacc_vals else None,
        "mm_wins_accuracy": round(n_mm_wins_correct / max(n_mm_wins_total, 1), 4) if n_mm_wins_total else None,
        "mm_wins_count": n_mm_wins_total,
        "cm_wins_accuracy": round(n_cm_wins_correct / max(n_cm_wins_total, 1), 4) if n_cm_wins_total else None,
        "cm_wins_count": n_cm_wins_total,
        "mean_abs_logit_gap": round(float(np.mean(abs_score_diffs)), 4) if abs_score_diffs else None,
    }


def evaluate_train_to_eval_baselines(
    cfg: dict[str, Any],
    *,
    train_split: str = "train",
    eval_split: str = "val",
    n_pairs: int | None = None,
    seed: int = 101,
    out_dir: Path | None = None,
    include_vjepa_mlp: bool = True,
) -> dict[str, Any]:
    """Train cheap baselines strictly on `train_split` and evaluate on `eval_split` (returns `per_root_success`!)."""
    ds_dir = get_dataset_dir(cfg, out_dir=out_dir)
    tr_labels_all = [
        json.loads(ln)
        for ln in (ds_dir / "splits" / train_split / "labels.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    ev_labels_all = [
        json.loads(ln)
        for ln in (ds_dir / "splits" / eval_split / "labels.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    tr_lat, _ = select_nested_lateral_records(tr_labels_all, n_pairs=n_pairs)
    ev_lat, _ = select_nested_lateral_records(ev_labels_all, n_pairs=None)
    n_goals = len(cfg["goals"])
    goal_names = [str(g["name"]) for g in cfg["goals"]]
    offsets_arr = np.asarray(tr_lat[0]["action_offsets_mm"], dtype=np.float64)

    # 1) Control #1: No-Image Fixed Offset per goal
    fixed_preds: list[dict[str, Any]] = []
    for g_idx in range(n_goals):
        tr_mat = np.stack([np.asarray(r["action_success"][g_idx], dtype=np.float64) for r in tr_lat], axis=0)
        mean_succ = tr_mat.mean(axis=0)  # (49,)
        for r in ev_lat:
            fixed_preds.append(
                {
                    "root_id": r["root_id"],
                    "history_id": r["history_id"],
                    "goal_idx": g_idx,
                    "goal_name": goal_names[g_idx],
                    "scores_49": mean_succ.tolist(),
                }
            )
    fixed_summary = summarize_predictions_records(fixed_preds, ev_lat)

    # 2) Control #2: Enhanced RGB Ridge (train -> eval, using exact mirror symmetry across upper/lower goals)
    def _load_rgb_series(split_n: str, recs: list[dict[str, Any]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        sp_dir = ds_dir / "splits" / split_n
        man = load_split_manifest(ds_dir, split_n)
        cfile_by_hid = {str(m["history_id"]): str(m["clip_file"]) for m in man if m.get("clip_file")}
        out_s: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for r in recs:
            hid = str(r["history_id"])
            cf = cfile_by_hid.get(hid)
            if not cf or not (sp_dir / cf).exists():
                continue
            with np.load(sp_dir / cf) as arr:
                frames = arr["frames"]
                tms = arr["times_ms"] if "times_ms" in arr else np.arange(frames.shape[0], dtype=np.int32)
            out_s[hid] = (extract_rgb_frame_series(frames), tms)
        return out_s

    tr_series = _load_rgb_series(train_split, tr_lat)
    ev_series = _load_rgb_series(eval_split, ev_lat)
    rgb_preds: list[dict[str, Any]] = []
    use_sym = n_goals == 2
    X_tr_l, y_tr_l = [], []
    for r in tr_lat:
        st_pair = tr_series.get(str(r["history_id"]))
        if st_pair is None:
            continue
        series, tms = st_pair
        for g_idx in range(n_goals):
            wins = offsets_arr[np.asarray(r["action_success"][g_idx], dtype=bool)]
            if wins.size == 0:
                continue
            mirror = use_sym and (g_idx == 1)
            sign = -1.0 if mirror else 1.0
            X_tr_l.append(_enhanced_rgb_features_from_series(series, tms, mirror_y=mirror))
            y_tr_l.append(float(sign * wins.mean()))

    if len(X_tr_l) >= 8:
        Xtr = np.stack(X_tr_l, axis=0)
        ytr = np.asarray(y_tr_l, dtype=np.float64)
        mu = Xtr.mean(axis=0)
        sd = np.maximum(Xtr.std(axis=0), 1e-6)
        Xtr_n = np.hstack([(Xtr - mu) / sd, np.ones((Xtr.shape[0], 1))])
        # Inner-split Ridge alpha selection strictly inside train_split (matches audit baseline!)
        n_tr_rows = Xtr_n.shape[0]
        in_val = max(4, n_tr_rows // 5)
        X_in_tr, y_in_tr = Xtr_n[:-in_val], ytr[:-in_val]
        X_in_va, y_in_va = Xtr_n[-in_val:], ytr[-in_val:]
        eye = np.eye(Xtr_n.shape[1])
        eye[-1, -1] = 0.0
        best_alpha = 1.0
        best_mse = float("inf")
        for alpha in (0.1, 1.0, 5.0, 20.0):
            w_in = np.linalg.solve(X_in_tr.T @ X_in_tr + alpha * eye, X_in_tr.T @ y_in_tr)
            mse = float(np.mean((X_in_va @ w_in - y_in_va) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_alpha = alpha
        w = np.linalg.solve(Xtr_n.T @ Xtr_n + best_alpha * eye, Xtr_n.T @ ytr)

        for r in ev_lat:
            st_pair = ev_series.get(str(r["history_id"]))
            if st_pair is None:
                continue
            series, tms = st_pair
            for g_idx in range(n_goals):
                mirror = use_sym and (g_idx == 1)
                sign = -1.0 if mirror else 1.0
                feat = _enhanced_rgb_features_from_series(series, tms, mirror_y=mirror)
                x_e = np.append((feat - mu) / sd, 1.0)
                pred_off = float(sign * (x_e @ w))
                scores_49 = -np.abs(offsets_arr - pred_off)
                rgb_preds.append(
                    {
                        "root_id": r["root_id"],
                        "history_id": r["history_id"],
                        "goal_idx": g_idx,
                        "goal_name": goal_names[g_idx],
                        "scores_49": scores_49.tolist(),
                    }
                )
    enh_rgb_summary = summarize_predictions_records(rgb_preds, ev_lat) if rgb_preds else None

    # Helper: balanced two-tower candidate-scoring MLP (visual bottleneck + dedicated action/goal embedding)
    def _fit_and_eval_candidate_mlp(
        tr_vec_map: dict[str, np.ndarray],
        ev_vec_map: dict[str, np.ndarray],
        *,
        vis_hidden: int = 128,
        epochs_mlp: int = 30,
    ) -> dict[str, Any] | None:
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
        except ImportError:
            return None

        # Collect exact same multi-epoch hard-negative action examples that Qwen sees!
        n_ex_epochs = int(cfg.get("training", {}).get("max_epochs", 3))
        act_ex = []
        for ep_i in range(n_ex_epochs):
            ex_ep, _ = build_b1_training_examples(
                tr_labels_all, cfg, seed=seed, epoch=ep_i, n_pairs=n_pairs, valid_history_ids=set(tr_vec_map.keys())
            )
            act_ex.extend(ex for ex in ex_ep if ex.kind == "action")
        if not act_ex:
            return None

        torch.manual_seed(seed)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        X_h = np.stack([tr_vec_map[ex.history_id] for ex in act_ex], axis=0).astype(np.float32)
        mu_v = X_h.mean(axis=0, keepdims=True)
        sd_v = np.maximum(X_h.std(axis=0, keepdims=True), 1e-6)
        X_h_n = (X_h - mu_v) / sd_v
        off_n = np.asarray([float(ex.offset_mm or 0) / 144.0 for ex in act_ex], dtype=np.float32)[:, None]
        g_oh = np.zeros((len(act_ex), n_goals), dtype=np.float32)
        for i, ex in enumerate(act_ex):
            g_oh[i, int(ex.goal_idx or 0)] = 1.0
        X_act = np.concatenate([off_n, g_oh], axis=1)

        d_vis_in = int(X_h_n.shape[1])
        d_act_in = int(X_act.shape[1])

        class _TwoTowerScorer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.vis_net = nn.Sequential(nn.LayerNorm(d_vis_in), nn.Linear(d_vis_in, vis_hidden), nn.GELU())
                self.act_net = nn.Sequential(nn.Linear(d_act_in, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU())
                self.head = nn.Sequential(
                    nn.Linear(vis_hidden + 32, 128),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(128, 1),
                )

            def forward(self, xv: torch.Tensor, xa: torch.Tensor) -> torch.Tensor:
                return self.head(torch.cat([self.vis_net(xv), self.act_net(xa)], dim=-1)).squeeze(-1)

        model = _TwoTowerScorer().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        Xh_t = torch.from_numpy(X_h_n).to(dev)
        Xa_t = torch.from_numpy(X_act).to(dev)
        y_t = torch.tensor([ex.label for ex in act_ex], dtype=torch.float32, device=dev)

        bs = min(256, len(act_ex))
        rng_m = np.random.default_rng(seed)
        model.train()
        for _ in range(epochs_mlp):
            perm = torch.from_numpy(rng_m.permutation(len(act_ex))).to(dev)
            for s in range(0, len(act_ex), bs):
                idx = perm[s : s + bs]
                logits = model(Xh_t[idx], Xa_t[idx])
                loss = F.binary_cross_entropy_with_logits(logits, y_t[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        model.eval()
        mlp_preds: list[dict[str, Any]] = []
        off_grid = (offsets_arr / 144.0).astype(np.float32)[:, None]
        with torch.inference_mode():
            for r in ev_lat:
                hid = str(r["history_id"])
                if hid not in ev_vec_map:
                    continue
                hv = ((ev_vec_map[hid][None, :] - mu_v) / sd_v).astype(np.float32)
                hv_t = torch.from_numpy(np.repeat(hv, len(offsets_arr), axis=0)).to(dev)
                for g_idx in range(n_goals):
                    g_mat = np.zeros((len(offsets_arr), n_goals), dtype=np.float32)
                    g_mat[:, g_idx] = 1.0
                    xa_t = torch.from_numpy(np.concatenate([off_grid, g_mat], axis=1)).to(dev)
                    sc = model(hv_t, xa_t).cpu().numpy()
                    mlp_preds.append(
                        {
                            "root_id": r["root_id"],
                            "history_id": hid,
                            "goal_idx": g_idx,
                            "goal_name": goal_names[g_idx],
                            "scores_49": sc.tolist(),
                        }
                    )
        return summarize_predictions_records(mlp_preds, ev_lat)

    # 3) Control #2b: RGB Candidate-Scorer MLP trained on exact same hard-negative examples as Qwen
    rgb_mlp_summary = None
    if tr_series and ev_series:
        tr_rgb_vec = {h: _enhanced_rgb_features_from_series(s, t, mirror_y=False).astype(np.float32) for h, (s, t) in tr_series.items()}
        ev_rgb_vec = {h: _enhanced_rgb_features_from_series(s, t, mirror_y=False).astype(np.float32) for h, (s, t) in ev_series.items()}
        rgb_mlp_summary = _fit_and_eval_candidate_mlp(tr_rgb_vec, ev_rgb_vec, vis_hidden=64, epochs_mlp=30)

    # 4) Control #3: V-JEPA 2.1 Baselines (Ridge + compact 4D MLP + spatially preserved 3x3 pooled MLP!)
    vjepa_ridge_summary = None
    vjepa_mlp_summary = None
    vjepa_spatial_mlp_summary = None
    if include_vjepa_mlp:
        tr_cdir = resolve_vision_cache_dir(cfg, train_split, out_dir=out_dir, clip_mode="full")
        ev_cdir = resolve_vision_cache_dir(cfg, eval_split, out_dir=out_dir, clip_mode="full")
        if (tr_cdir / "index.json").exists() and (ev_cdir / "index.json").exists():
            tr_man = load_split_manifest(ds_dir, train_split)
            ev_man = load_split_manifest(ds_dir, eval_split)
            tr_f4, _ = load_vision_cache(
                tr_cdir, verify_checksums=True, expected_history_ids={str(m["history_id"]) for m in tr_man}
            )
            ev_f4, _ = load_vision_cache(
                ev_cdir, verify_checksums=True, expected_history_ids={str(m["history_id"]) for m in ev_man}
            )
            tr_vec = {h: summarize_vjepa_clip_feature(a) for h, a in tr_f4.items()}
            ev_vec = {h: summarize_vjepa_clip_feature(a) for h, a in ev_f4.items()}
            vjepa_mlp_summary = _fit_and_eval_candidate_mlp(tr_vec, ev_vec, vis_hidden=128, epochs_mlp=30)

            # 4a) V-JEPA Dual-Ridge offset regressor (train -> eval, inner-CV alpha, zero leakage)
            X_vr_l, y_vr_l = [], []
            for r in tr_lat:
                hid = str(r["history_id"])
                if hid not in tr_vec:
                    continue
                for g_idx in range(n_goals):
                    wins = offsets_arr[np.asarray(r["action_success"][g_idx], dtype=bool)]
                    if wins.size == 0:
                        continue
                    g_oh = np.zeros(n_goals, dtype=np.float64)
                    g_oh[g_idx] = 1.0
                    X_vr_l.append(np.concatenate([tr_vec[hid].astype(np.float64), g_oh], axis=0))
                    y_vr_l.append(float(wins.mean()))
            if len(X_vr_l) >= 8:
                Xvr = np.stack(X_vr_l, axis=0)
                yvr = np.asarray(y_vr_l, dtype=np.float64)
                mu_vr = Xvr.mean(axis=0, keepdims=True)
                sd_vr = np.maximum(Xvr.std(axis=0, keepdims=True), 1e-6)
                Xvr_n = (Xvr - mu_vr) / sd_vr
                inv_d = 1.0 / max(float(Xvr_n.shape[1]), 1.0)
                n_vr = Xvr_n.shape[0]
                in_va = max(4, n_vr // 5)
                K_in = (Xvr_n[:-in_va] @ Xvr_n[:-in_va].T) * inv_d
                K_va = (Xvr_n[-in_va:] @ Xvr_n[:-in_va].T) * inv_d
                y_in_m = float(yvr[:-in_va].mean())
                best_a, best_m = 1.0, float("inf")
                for a in (1e-2, 1e-1, 1.0, 10.0, 100.0):
                    dual_w = np.linalg.solve(K_in + a * np.eye(K_in.shape[0]), yvr[:-in_va] - y_in_m)
                    mse_a = float(np.mean((K_va @ dual_w + y_in_m - yvr[-in_va:]) ** 2))
                    if mse_a < best_m:
                        best_m, best_a = mse_a, a
                K_full = (Xvr_n @ Xvr_n.T) * inv_d
                y_full_m = float(yvr.mean())
                dual_full = np.linalg.solve(K_full + best_a * np.eye(n_vr), yvr - y_full_m)
                w_vr = (Xvr_n.T @ dual_full) * inv_d
                vr_preds: list[dict[str, Any]] = []
                for r in ev_lat:
                    hid = str(r["history_id"])
                    if hid not in ev_vec:
                        continue
                    for g_idx in range(n_goals):
                        g_oh = np.zeros(n_goals, dtype=np.float64)
                        g_oh[g_idx] = 1.0
                        x_e = (np.concatenate([ev_vec[hid].astype(np.float64), g_oh], axis=0) - mu_vr[0]) / sd_vr[0]
                        pred_off = float(x_e @ w_vr + y_full_m)
                        vr_preds.append(
                            {
                                "root_id": r["root_id"],
                                "history_id": hid,
                                "goal_idx": g_idx,
                                "goal_name": goal_names[g_idx],
                                "scores_49": (-np.abs(offsets_arr - pred_off)).tolist(),
                            }
                        )
                vjepa_ridge_summary = summarize_predictions_records(vr_preds, ev_lat)

            # 4b) Spatially preserved 3x3 pooled V-JEPA MLP (shared linear projection per spatial cell -> fair vs Qwen!)
            try:
                import torch
                import torch.nn as nn
                import torch.nn.functional as F

                tr_s3 = {h: summarize_vjepa_spatial_3x3(a) for h, a in tr_f4.items()}  # (18, D_v)
                ev_s3 = {h: summarize_vjepa_spatial_3x3(a) for h, a in ev_f4.items()}
                n_ex_epochs = int(cfg.get("training", {}).get("max_epochs", 3))
                act_ex = []
                for ep_i in range(n_ex_epochs):
                    ex_ep, _ = build_b1_training_examples(
                        tr_labels_all, cfg, seed=seed, epoch=ep_i, n_pairs=n_pairs, valid_history_ids=set(tr_s3.keys())
                    )
                    act_ex.extend(ex for ex in ex_ep if ex.kind == "action")
                if act_ex:
                    torch.manual_seed(seed)
                    dev = "cuda" if torch.cuda.is_available() else "cpu"
                    X_s = np.stack([tr_s3[ex.history_id] for ex in act_ex], axis=0).astype(np.float32)  # (N, 18, D)
                    mu_s = X_s.mean(axis=(0, 1), keepdims=True)
                    sd_s = np.maximum(X_s.std(axis=(0, 1), keepdims=True), 1e-6)
                    X_s_n = (X_s - mu_s) / sd_s
                    off_n = np.asarray([float(ex.offset_mm or 0) / 144.0 for ex in act_ex], dtype=np.float32)[:, None]
                    g_oh = np.zeros((len(act_ex), n_goals), dtype=np.float32)
                    for i, ex in enumerate(act_ex):
                        g_oh[i, int(ex.goal_idx or 0)] = 1.0
                    X_act = np.concatenate([off_n, g_oh], axis=1)
                    n_cells, d_v = int(X_s_n.shape[1]), int(X_s_n.shape[2])

                    class _Spatial3x3Scorer(nn.Module):
                        def __init__(self) -> None:
                            super().__init__()
                            self.cell_proj = nn.Sequential(nn.LayerNorm(d_v), nn.Linear(d_v, 16), nn.GELU())
                            self.vis_mlp = nn.Sequential(nn.Linear(n_cells * 16, 128), nn.GELU())
                            self.act_net = nn.Sequential(nn.Linear(int(X_act.shape[1]), 32), nn.GELU(), nn.Linear(32, 32), nn.GELU())
                            self.head = nn.Sequential(nn.Linear(160, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))

                        def forward(self, xs: torch.Tensor, xa: torch.Tensor) -> torch.Tensor:
                            v = self.vis_mlp(self.cell_proj(xs).flatten(1))
                            return self.head(torch.cat([v, self.act_net(xa)], dim=-1)).squeeze(-1)

                    s_model = _Spatial3x3Scorer().to(dev)
                    s_opt = torch.optim.AdamW(s_model.parameters(), lr=1e-3, weight_decay=1e-2)
                    Xs_t = torch.from_numpy(X_s_n).to(dev)
                    Xa_t = torch.from_numpy(X_act).to(dev)
                    ys_t = torch.tensor([ex.label for ex in act_ex], dtype=torch.float32, device=dev)
                    bs = min(256, len(act_ex))
                    rng_s = np.random.default_rng(seed)
                    s_model.train()
                    for _ in range(30):
                        perm = torch.from_numpy(rng_s.permutation(len(act_ex))).to(dev)
                        for s_i in range(0, len(act_ex), bs):
                            idx = perm[s_i : s_i + bs]
                            loss = F.binary_cross_entropy_with_logits(s_model(Xs_t[idx], Xa_t[idx]), ys_t[idx])
                            s_opt.zero_grad(set_to_none=True)
                            loss.backward()
                            s_opt.step()
                    s_model.eval()
                    s_preds: list[dict[str, Any]] = []
                    off_grid = (offsets_arr / 144.0).astype(np.float32)[:, None]
                    with torch.inference_mode():
                        for r in ev_lat:
                            hid = str(r["history_id"])
                            if hid not in ev_s3:
                                continue
                            hv = ((ev_s3[hid][None, :, :] - mu_s) / sd_s).astype(np.float32)
                            hv_t = torch.from_numpy(np.repeat(hv, len(offsets_arr), axis=0)).to(dev)
                            for g_idx in range(n_goals):
                                g_mat = np.zeros((len(offsets_arr), n_goals), dtype=np.float32)
                                g_mat[:, g_idx] = 1.0
                                xa_t = torch.from_numpy(np.concatenate([off_grid, g_mat], axis=1)).to(dev)
                                sc = s_model(hv_t, xa_t).cpu().numpy()
                                s_preds.append(
                                    {
                                        "root_id": r["root_id"],
                                        "history_id": hid,
                                        "goal_idx": g_idx,
                                        "goal_name": goal_names[g_idx],
                                        "scores_49": sc.tolist(),
                                    }
                                )
                    vjepa_spatial_mlp_summary = summarize_predictions_records(s_preds, ev_lat)
            except ImportError:
                vjepa_spatial_mlp_summary = None

    return {
        "train_split": train_split,
        "eval_split": eval_split,
        "seed": int(seed),
        "n_train_pairs": len({r["root_id"] for r in tr_lat}),
        "no_image_fixed": fixed_summary,
        "enhanced_rgb_ridge": enh_rgb_summary,
        "rgb_mlp_scorer": rgb_mlp_summary,
        "vjepa_ridge": vjepa_ridge_summary,
        "vjepa_mlp_probe": vjepa_mlp_summary,
        "vjepa_spatial_3x3_mlp": vjepa_spatial_mlp_summary,
    }


def _hash_checkpoint_dir(ckpt_dir: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for rel in ("projector.pt", "lora/adapter_model.safetensors", "lora/adapter_model.bin", "audit.json"):
        p = ckpt_dir / rel
        if p.exists():
            hashes[rel] = _sha256_file(p)
    if "projector.pt" not in hashes:
        raise FileNotFoundError(f"Checkpoint missing projector.pt: {ckpt_dir}")
    return hashes


def freeze_b1_selection(
    run_root: Path | str,
    cfg: dict[str, Any],
    *,
    qwen_run_dirs: list[Path | str],
    strongest_cheap_baseline: str,
    baseline_val_success: float,
    baseline_val_per_root: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Lock winning Qwen variant (`b1.1` or `b1.2`) + strongest cheap baseline on `val` BEFORE blind testing."""
    rroot = Path(run_root).resolve()
    rroot.mkdir(parents=True, exist_ok=True)
    candidates: list[dict[str, Any]] = []
    for rd in qwen_run_dirs:
        p = Path(rd).resolve()
        cost_p = p / "cost.json"
        ckpt_p = p / "ckpt_best"
        if not cost_p.exists() or not ckpt_p.exists():
            raise FileNotFoundError(f"Run directory missing cost.json or ckpt_best: {p}")
        cost = json.loads(cost_p.read_text(encoding="utf-8"))
        c_var = str(cost["variant"])
        c_mode = str(cost.get("clip_mode", "full"))
        if c_var not in ("b1.1", "b1.2") or c_mode != "full":
            raise ValueError(
                f"freeze_b1_selection only accepts primary full-video Qwen variants ('b1.1'/'b1.2', clip_mode='full'); "
                f"rejected control run {p} (variant='{c_var}', clip_mode='{c_mode}')"
            )
        val_succ = float(cost.get("best_val_task_success") or 0.0)
        candidates.append(
            {
                "run_dir": str(p),
                "run_relpath": os.path.relpath(p, rroot),
                "variant": c_var,
                "clip_mode": c_mode,
                "seed": int(cost["seed"]),
                "best_epoch": int(cost.get("best_epoch", -1)),
                "val_task_success": val_succ,
                "checkpoint_relpath": os.path.relpath(ckpt_p, rroot),
                "checkpoint_dir": str(ckpt_p),
                "checkpoint_hashes": _hash_checkpoint_dir(ckpt_p),
            }
        )
    if not candidates:
        raise ValueError("Cannot freeze selection with zero candidate Qwen runs!")

    # Group by variant and select winning primary variant by mean val_task_success
    by_var: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        by_var.setdefault(c["variant"], []).append(c)
    ranked_vars = sorted(
        by_var.items(),
        key=lambda kv: (float(np.mean([x["val_task_success"] for x in kv[1]])), kv[0] == "b1.1"),
        reverse=True,
    )
    winning_variant, winning_runs = ranked_vars[0]

    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        git_sha = "unknown"

    selection = {
        "schema_version": "b1_selection_v1",
        "dataset_hash": compute_dataset_hash(cfg),
        "git_sha": git_sha,
        "test_splits": {
            "test_id": cfg["splits"]["test_id"],
            "test_ood": cfg["splits"]["test_ood"],
        },
        "selected_qwen_variant": winning_variant,
        "selected_qwen_runs": winning_runs,
        "selected_qwen_mean_val_success": round(float(np.mean([x["val_task_success"] for x in winning_runs])), 4),
        "strongest_cheap_baseline": strongest_cheap_baseline,
        "baseline_val_success": round(float(baseline_val_success), 4),
        "all_candidates_val": candidates,
        "locked_at_unix": int(time.time()),
    }
    if baseline_val_per_root is not None:
        selection["baseline_val_per_root_count"] = len(baseline_val_per_root)

    sel_path = rroot / "selection.json"
    sel_path.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    return selection


def resolve_locked_checkpoint_dir(run_info: dict[str, Any], selection_path: Path | str) -> Path:
    """Resolve locked checkpoint path portably (prefers `checkpoint_relpath` relative to `selection.json`)."""
    sp_dir = Path(selection_path).resolve().parent
    rel = run_info.get("checkpoint_relpath")
    if rel:
        cand = (sp_dir / rel).resolve()
        if cand.exists():
            return cand
    abs_p = Path(run_info["checkpoint_dir"])
    if abs_p.exists():
        return abs_p
    raise FileNotFoundError(
        f"Locked checkpoint not found at relative '{sp_dir / rel if rel else None}' or absolute '{abs_p}'"
    )


def verify_freeze_lock(selection_path: Path | str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify immutable `selection.json`: dataset hash and every checkpoint SHA-256 MUST match before blind test."""
    sp = Path(selection_path)
    if not sp.exists():
        raise FileNotFoundError(f"Freeze lock not found: {sp}")
    sel = json.loads(sp.read_text(encoding="utf-8"))
    expected_ds = compute_dataset_hash(cfg)
    if sel.get("dataset_hash") != expected_ds:
        raise ValueError(f"Freeze lock dataset_hash mismatch: lock={sel.get('dataset_hash')} vs cfg={expected_ds}")
    for run in sel.get("selected_qwen_runs", []):
        ckpt_dir = resolve_locked_checkpoint_dir(run, sp)
        actual_hashes = _hash_checkpoint_dir(ckpt_dir)
        expected_hashes = run.get("checkpoint_hashes", {})
        if actual_hashes != expected_hashes:
            raise ValueError(
                f"Checkpoint SHA-256 tampered or changed after freeze for {ckpt_dir}: "
                f"expected={expected_hashes}, actual={actual_hashes}"
            )
        run["resolved_checkpoint_dir"] = str(ckpt_dir)
    return sel


def select_end_review_examples(
    pred_records: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    *,
    seed: int = 101,
) -> dict[str, Any]:
    """Deterministically select the 3 Section 5 end-review examples from saved predictions."""
    lbl_by_hid = {str(r["history_id"]): r for r in labels}
    by_root: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}
    for pr in pred_records:
        rec = lbl_by_hid.get(str(pr["history_id"]))
        if rec is None:
            continue
        by_root.setdefault(str(rec["root_id"]), {}).setdefault(str(rec["variant"]), {})[int(pr["goal_idx"])] = pr

    succeeded_pairs: list[str] = []
    missed_solvable: list[dict[str, Any]] = []
    goal_swap_failures: list[dict[str, Any]] = []

    for rid, vmap in sorted(by_root.items()):
        if "pos" in vmap and "neg" in vmap:
            # Succeeded pair: both directions succeed on BOTH goals (or goal 0 if single-goal)
            p_map, n_map = vmap["pos"], vmap["neg"]
            goals_ok = [
                bool(p_map.get(g, {}).get("chosen_success")) and bool(n_map.get(g, {}).get("chosen_success"))
                for g in sorted(set(p_map.keys()) & set(n_map.keys()))
            ]
            if goals_ok and all(goals_ok):
                succeeded_pairs.append(rid)
        for var, gmap in sorted(vmap.items()):
            for g_idx, pr in sorted(gmap.items()):
                if pr.get("oracle_success") and not pr.get("chosen_success"):
                    missed_solvable.append(
                        {"root_id": rid, "history_id": pr["history_id"], "goal_name": pr["goal_name"], "chosen_offset_mm": pr["chosen_offset_mm"]}
                    )
            g0, g1 = gmap.get(0), gmap.get(1)
            if g0 and g1 and g0.get("oracle_success") and g1.get("oracle_success"):
                asymmetric_fail = bool(g0.get("chosen_success")) != bool(g1.get("chosen_success"))
                repeated_same_action_fail = (
                    int(g0.get("chosen_offset_mm", 999)) == int(g1.get("chosen_offset_mm", -999))
                    and not (bool(g0.get("chosen_success")) and bool(g1.get("chosen_success")))
                )
                if asymmetric_fail or repeated_same_action_fail:
                    goal_swap_failures.append(
                        {
                            "root_id": rid,
                            "history_id": g0["history_id"],
                            "upper_offset_mm": g0["chosen_offset_mm"],
                            "upper_ok": g0["chosen_success"],
                            "lower_offset_mm": g1["chosen_offset_mm"],
                            "lower_ok": g1["chosen_success"],
                        }
                    )

    rng = np.random.default_rng(seed)
    return {
        "succeeded_pair": succeeded_pairs[int(rng.integers(0, len(succeeded_pairs)))] if succeeded_pairs else None,
        "missed_solvable": missed_solvable[int(rng.integers(0, len(missed_solvable)))] if missed_solvable else None,
        "goal_swap_failure": goal_swap_failures[int(rng.integers(0, len(goal_swap_failures)))]
        if goal_swap_failures
        else None,
    }


def aggregate_multiseed_evals(seed_evals: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Aggregate per-seed evaluation summaries into exact multi-seed means so scorecard matches paired bootstrap."""
    if not seed_evals:
        raise ValueError("Cannot aggregate empty seed_evals")
    tms = [se["eval"]["task_metrics"] for se in seed_evals]
    obs_list = [se["eval"]["obs_metrics"] for se in seed_evals]
    per_root_accum: dict[str, list[float]] = {}
    for tm in tms:
        for rid, v in tm["per_root_success"].items():
            per_root_accum.setdefault(rid, []).append(float(v))
    mean_per_root = {rid: float(np.mean(vs)) for rid, vs in sorted(per_root_accum.items())}
    mean_overall = float(np.mean(list(mean_per_root.values()))) if mean_per_root else 0.0
    per_seed_overall = [round(float(tm["overall_success"]), 4) for tm in tms]

    def _mean_opt(key: str) -> float | None:
        vals = [float(tm[key]) for tm in tms if tm.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    def _sum_counts(key: str) -> list[int]:
        num = sum(int(tm[key][0]) for tm in tms if tm.get(key))
        den = sum(int(tm[key][1]) for tm in tms if tm.get(key))
        return [num, den]

    agg_task = {
        "n_seeds": len(seed_evals),
        "per_seed_overall_success": per_seed_overall,
        "overall_success": round(mean_overall, 4),
        "overall_std": round(float(np.std(per_seed_overall)), 4),
        "oracle_success": _mean_opt("oracle_success") or 0.0,
        "both_directions_success": _mean_opt("both_directions_success"),
        "both_directions_counts": _sum_counts("both_directions_counts"),
        "both_directions_disjoint_success": _mean_opt("both_directions_disjoint_success"),
        "both_directions_disjoint_counts": _sum_counts("both_directions_disjoint_counts"),
        "both_goals_success": _mean_opt("both_goals_success"),
        "both_goals_counts": _sum_counts("both_goals_counts"),
        "adjacent_action_pair_acc": _mean_opt("adjacent_action_pair_acc"),
        "adjacent_action_pair_counts": _sum_counts("adjacent_action_pair_counts"),
        "auprc": _mean_opt("auprc"),
        "prevalence": _mean_opt("prevalence"),
        "per_root_success": mean_per_root,
    }
    agg_obs: dict[str, Any] = {}
    for ok in ("direction", "speed", "rotation"):
        vals = [float(om[ok]["balanced_accuracy"]) for om in obs_list if om.get(ok, {}).get("balanced_accuracy") is not None]
        n_tot = sum(int(om.get(ok, {}).get("n", 0)) for om in obs_list)
        agg_obs[ok] = {"balanced_accuracy": round(float(np.mean(vals)), 4) if vals else None, "n": n_tot}
    return agg_task, agg_obs


def generate_b1_scorecard_md(
    *,
    title: str,
    split_name: str,
    qwen_summary: dict[str, Any],
    baseline_summary: dict[str, Any],
    bootstrap: dict[str, Any],
    obs_metrics: dict[str, Any] | None = None,
    semantic_transfer_summary: dict[str, Any] | None = None,
    end_review_examples: dict[str, Any] | None = None,
    out_path: Path | None = None,
) -> str:
    """Generate a reproducible Markdown scorecard directly from evaluated metrics & paired bootstrap."""
    lines = [
        f"# {title} — Scorecard ({split_name})",
        "",
        "## Primary Task Success & Paired Bootstrap (10,000x on `root_id`)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Qwen Task Success | **{100 * qwen_summary['overall_success']:.2f}%** |",
        f"| Strongest Cheap Baseline | {100 * baseline_summary['overall_success']:.2f}% |",
        f"| Oracle Success | {100 * qwen_summary['oracle_success']:.2f}% |",
        f"| Paired Diff (Qwen − Baseline) | **{bootstrap['diff_pp']:+.2f} pp** |",
        f"| 95% Paired Bootstrap CI | `[{bootstrap['ci95_low_pp']:+.2f}, {bootstrap['ci95_high_pp']:+.2f}] pp` |",
        f"| Both Directions Success | {qwen_summary['both_directions_counts'][0]}/{qwen_summary['both_directions_counts'][1]} |",
        f"| Both Directions (Disjoint Only) | {qwen_summary['both_directions_disjoint_counts'][0]}/{qwen_summary['both_directions_disjoint_counts'][1]} |",
        f"| Both Goals Success | {qwen_summary['both_goals_counts'][0]}/{qwen_summary['both_goals_counts'][1]} |",
        f"| Adjacent 6 mm Action-Pair Acc | {qwen_summary['adjacent_action_pair_counts'][0]}/{qwen_summary['adjacent_action_pair_counts'][1]} ({100*(qwen_summary['adjacent_action_pair_acc'] or 0):.1f}%) |",
        f"| Action AUPRC (Prevalence) | {qwen_summary['auprc']} ({qwen_summary['prevalence']}) |",
        "",
    ]
    if obs_metrics:
        lines += [
            "## Observation Balanced Accuracy",
            "",
            "| Family | Balanced Acc | N |",
            "|---|---:|---:|",
        ]
        for k in ("direction", "speed", "rotation"):
            m = obs_metrics.get(k, {})
            val = f"{100*m['balanced_accuracy']:.1f}%" if m.get("balanced_accuracy") is not None else "N/A"
            lines.append(f"| {k} | {val} | {m.get('n', 0)} |")
        lines.append("")
    if semantic_transfer_summary:
        lines += [
            "## Experiment A — Zero-Shot Semantic Transfer (`mm -> cm` & Unseen Wording)",
            "",
            f"- Semantic Transfer Task Success: **{100 * semantic_transfer_summary['overall_success']:.2f}%** "
            f"(Oracle: {100 * semantic_transfer_summary['oracle_success']:.2f}%, "
            f"Adjacent 6 mm Acc: {100 * (semantic_transfer_summary['adjacent_action_pair_acc'] or 0):.1f}%)",
            "",
        ]
    if end_review_examples:
        lines += [
            "## Reproducible End-Review Cases (Section 5)",
            "",
            f"- **Succeeded Pair:** `{end_review_examples.get('succeeded_pair')}`",
            f"- **Missed Solvable Action:** `{end_review_examples.get('missed_solvable')}`",
            f"- **Goal-Swap Failure:** `{end_review_examples.get('goal_swap_failure')}`",
            "",
        ]
    md = "\n".join(lines) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
    return md
