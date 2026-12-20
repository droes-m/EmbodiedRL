"""Gate B2 Evaluator: single-pass batched inference, Controls 2 & 3 counterfactuals, and exhaustive GO/NO-GO gate.

Implements all Astra P0 statistical & numerical contracts:
  - P0.1: Full NxN root-permutation matrix `M[i, j]` INCLUDING diagonal (`S_perm = M.mean()`), joint-root
          bootstrap resampling the same root indices for rows AND columns (`M[np.ix_(idx, idx)]`), and
          exact Monte Carlo empirical p-value `(1 + count) / (n_perm + 1)`.
  - P0.2: Final full-800 batch-size invariance check (`bs=1` vs `bs=primary_eval_batch_size`), requiring
          `argmax_match_rate >= 0.99` and `abs(task_success_diff_pp) <= 0.5`.
  - P0.5: Exhaustive 9-level priority decision classifier (`INVALID_RUN`, `INVALID_NUMERICS`,
          `GO_B2_SEMANTIC`, `OVERFIT_DIAGNOSIS`, `KILL_FROZEN_COUPLING`, `NO_GO_GOAL_INTEGRATION`,
          `NO_GO_VIDEO_INTEGRATION`, `CONDITIONAL_GO_B2_2`, `NO_GO_REVIEW_REQUIRED`) evaluated strictly
          on unrounded floats.
  - P1.1: Symmetric A1a / A1b / A1c unseen natural-language paraphrase evaluation + A0 template 1 robustness.
  - P1.5: Per-decision Average Precision over solvable decisions, nearest-success distance in mm (with
          explicit solvable denominator), adjacent-action pair accuracy, and separate regression diagnostics.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from embodied_rl.b1.baselines import compute_auprc
from embodied_rl.b1.dataset import compute_action_success_matrix_sha256
from embodied_rl.b1.evaluate import (
    choose_action_index_deterministic,
    compute_adjacent_action_pair_wlt,
    compute_paired_bootstrap,
)
from embodied_rl.b1.model import cuda_sync
from embodied_rl.b2.prompts import (
    format_b2_goal_instruction,
    inspect_paraphrase_token_lengths,
    list_compositional_conditions,
    list_paraphrase_conditions,
)


VALID_EVAL_PRECISION_MODES = ("default_bf16", "strict_bf16_reduction", "official_strict_math_sdpa")
OFFICIAL_EVAL_PRECISION_MODE = "official_strict_math_sdpa"


def capture_cuda_precision_state() -> dict[str, Any]:
    """Snapshot PyTorch CUDA BF16 reduction backend flags (safe on CPU as well)."""
    import torch

    cuda_b = getattr(torch.backends, "cuda", None)
    matmul_b = getattr(cuda_b, "matmul", None) if cuda_b is not None else None
    bf16_matmul = (
        bool(getattr(matmul_b, "allow_bf16_reduced_precision_reduction"))
        if matmul_b is not None and hasattr(matmul_b, "allow_bf16_reduced_precision_reduction")
        else None
    )
    sdp_red = (
        bool(cuda_b.fp16_bf16_reduction_math_sdp_allowed())
        if cuda_b is not None and hasattr(cuda_b, "fp16_bf16_reduction_math_sdp_allowed")
        else None
    )
    return {
        "cuda_available": bool(torch.cuda.is_available()),
        "matmul_allow_bf16_reduced_precision_reduction": bf16_matmul,
        "fp16_bf16_reduction_math_sdp_allowed": sdp_red,
    }


def inspect_llm_attention_implementation(model: Any) -> dict[str, Any]:
    """Inspect and verify which attention path Qwen is configured to execute (e.g. 'sdpa')."""
    llm = getattr(model, "llm", None)
    cfg = getattr(llm, "config", None) if llm is not None else None
    private_impl = getattr(cfg, "_attn_implementation", None) if cfg is not None else None
    public_impl = getattr(cfg, "attn_implementation", None) if cfg is not None else None
    resolved = private_impl if private_impl is not None else public_impl
    resolved_str = str(resolved) if resolved is not None else None
    return {
        "attn_implementation": resolved_str,
        "uses_sdpa": bool(resolved_str is not None and resolved_str.lower() == "sdpa"),
        "config_attn_implementation": str(public_impl) if public_impl is not None else None,
        "config_private_attn_implementation": str(private_impl) if private_impl is not None else None,
    }


@contextmanager
def b2_eval_precision_context(
    device: str,
    *,
    mode: str = OFFICIAL_EVAL_PRECISION_MODE,
    apply_cuda_flags: bool | None = None,
):
    """Evaluation-only precision hardening (Option A): never mutates training backend state.

    Modes:
      - `default_bf16`: unmodified PyTorch default BF16 matmul/SDPA behavior (reference).
      - `strict_bf16_reduction`: disables reduced-precision BF16 GEMM & math-SDP reductions.
      - `official_strict_math_sdpa`: strict BF16 reductions + `sdpa_kernel(SDPBackend.MATH)`.

    Always restores the exact prior CUDA backend flags in `finally` before returning.
    """
    import torch

    if mode not in VALID_EVAL_PRECISION_MODES:
        raise ValueError(f"Invalid eval_precision_mode={mode!r}; expected one of {VALID_EVAL_PRECISION_MODES}")

    strict_reductions = mode in ("strict_bf16_reduction", "official_strict_math_sdpa")
    use_math_sdpa = mode == "official_strict_math_sdpa"
    should_toggle_cuda = (str(device) == "cuda") if apply_cuda_flags is None else bool(apply_cuda_flags)

    cuda_b = getattr(torch.backends, "cuda", None)
    matmul_b = getattr(cuda_b, "matmul", None) if cuda_b is not None else None
    prev_bf16_red: bool | None = None
    prev_sdp_red: bool | None = None
    toggled_bf16_red = False
    toggled_sdp_red = False

    if strict_reductions and should_toggle_cuda and cuda_b is not None:
        if matmul_b is not None and hasattr(matmul_b, "allow_bf16_reduced_precision_reduction"):
            prev_bf16_red = bool(matmul_b.allow_bf16_reduced_precision_reduction)
            matmul_b.allow_bf16_reduced_precision_reduction = False
            toggled_bf16_red = True
        if hasattr(cuda_b, "allow_fp16_bf16_reduction_math_sdp") and hasattr(
            cuda_b, "fp16_bf16_reduction_math_sdp_allowed"
        ):
            prev_sdp_red = bool(cuda_b.fp16_bf16_reduction_math_sdp_allowed())
            cuda_b.allow_fp16_bf16_reduction_math_sdp(False)
            toggled_sdp_red = True

    sdpa_ctx = nullcontext()
    if use_math_sdpa:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        sdpa_ctx = sdpa_kernel(SDPBackend.MATH)

    try:
        with sdpa_ctx:
            yield {
                "mode": mode,
                "strict_bf16_reductions": strict_reductions,
                "use_math_sdpa": use_math_sdpa,
                "cuda_flags_toggled": bool(toggled_bf16_red or toggled_sdp_red),
                "active_cuda_state": capture_cuda_precision_state(),
            }
    finally:
        if toggled_bf16_red and matmul_b is not None and prev_bf16_red is not None:
            matmul_b.allow_bf16_reduced_precision_reduction = prev_bf16_red
        if toggled_sdp_red and cuda_b is not None and prev_sdp_red is not None:
            cuda_b.allow_fp16_bf16_reduction_math_sdp(prev_sdp_red)


def snap_offset_mm_to_grid(pred_mm: float, offsets_mm: list[int] | np.ndarray) -> tuple[int, int]:
    """Snap a continuous millimeter offset to the nearest discrete grid index (deterministic tie-break)."""
    offs = np.asarray(offsets_mm, dtype=np.float64)
    dists = np.abs(offs - float(pred_mm))
    min_d = float(dists.min())
    tied = np.flatnonzero(dists <= min_d + 1e-12)
    best_i = int(min(tied.tolist(), key=lambda i: (abs(int(offs[i])), int(offs[i]))))
    return best_i, int(offs[best_i])


def compute_goal_swap_counterfactual(
    pred_records: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate predicted `upper` action against `lower` ground truth and vice versa, plus directional shift audit."""
    lbl_by_hid = {str(r["history_id"]): r for r in labels}
    by_hist: dict[str, dict[int, dict[str, Any]]] = {}
    for pr in pred_records:
        hid = str(pr["history_id"])
        if hid in lbl_by_hid:
            by_hist.setdefault(hid, {})[int(pr["goal_idx"])] = pr

    correct_by_root: dict[str, list[float]] = {}
    swapped_by_root: dict[str, list[float]] = {}
    n_both_present = 0
    n_disjoint_solvable = 0
    n_overlapping_solvable = 0
    shift_right = 0
    shift_wrong = 0
    shift_none = 0

    for hid, gmap in sorted(by_hist.items()):
        if 0 not in gmap or 1 not in gmap:
            continue
        rec = lbl_by_hid[hid]
        rid = str(rec["root_id"])
        offs = np.asarray(rec["action_offsets_mm"], dtype=np.float64)
        s0 = np.asarray(rec["action_success"][0], dtype=bool)
        s1 = np.asarray(rec["action_success"][1], dtype=bool)

        p0, p1 = gmap[0], gmap[1]
        i0 = choose_action_index_deterministic(np.asarray(p0["scores_49"], dtype=np.float64), rec["action_offsets_mm"])
        i1 = choose_action_index_deterministic(np.asarray(p1["scores_49"], dtype=np.float64), rec["action_offsets_mm"])

        c0 = 1.0 if bool(s0[i0]) else 0.0
        c1 = 1.0 if bool(s1[i1]) else 0.0
        w0 = 1.0 if bool(s1[i0]) else 0.0  # upper prediction scored on lower label
        w1 = 1.0 if bool(s0[i1]) else 0.0  # lower prediction scored on upper label

        correct_by_root.setdefault(rid, []).extend([c0, c1])
        swapped_by_root.setdefault(rid, []).extend([w0, w1])
        n_both_present += 1

        if bool(s0.any()) and bool(s1.any()):
            if bool((s0 & s1).any()):
                n_overlapping_solvable += 1
            else:
                n_disjoint_solvable += 1
                mu0 = float(offs[s0].mean())
                mu1 = float(offs[s1].mean())
                expected_sign = 1 if (mu0 - mu1) > 0 else (-1 if (mu0 - mu1) < 0 else 0)
                pred_diff = float(offs[i0] - offs[i1])
                if pred_diff == 0.0:
                    shift_none += 1
                elif expected_sign != 0 and ((pred_diff > 0 and expected_sign > 0) or (pred_diff < 0 and expected_sign < 0)):
                    shift_right += 1
                else:
                    shift_wrong += 1

    per_root_correct = {rid: float(np.mean(v)) for rid, v in sorted(correct_by_root.items())}
    per_root_swapped = {rid: float(np.mean(v)) for rid, v in sorted(swapped_by_root.items())}
    if not per_root_correct:
        return {
            "n_roots": 0,
            "n_histories": 0,
            "correct_goal_success": math.nan,
            "swapped_goal_success": math.nan,
            "goal_swap_advantage_pp": math.nan,
            "ci95_low_pp": math.nan,
            "ci95_high_pp": math.nan,
            "p_diff_gt_zero": math.nan,
        }

    # Unrounded paired bootstrap over root means
    roots = sorted(per_root_correct.keys())
    a = np.asarray([per_root_correct[r] for r in roots], dtype=np.float64)
    b = np.asarray([per_root_swapped[r] for r in roots], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(roots), size=(int(n_resamples), len(roots)))
    diffs_pp = (a[idx].mean(axis=1) - b[idx].mean(axis=1)) * 100.0
    adv_pp = float((a.mean() - b.mean()) * 100.0)
    ci_lo = float(np.percentile(diffs_pp, 2.5))
    ci_hi = float(np.percentile(diffs_pp, 97.5))
    shifted_total = shift_right + shift_wrong

    return {
        "n_roots": len(roots),
        "n_histories": n_both_present,
        "correct_goal_success": float(a.mean()),
        "swapped_goal_success": float(b.mean()),
        "goal_swap_advantage_pp": adv_pp,
        "ci95_low_pp": ci_lo,
        "ci95_high_pp": ci_hi,
        "p_diff_gt_zero": float(np.mean(diffs_pp > 0.0)),
        "n_disjoint_goal_histories": n_disjoint_solvable,
        "n_overlapping_goal_histories": n_overlapping_solvable,
        "disjoint_shift_right": shift_right,
        "disjoint_shift_wrong": shift_wrong,
        "disjoint_shift_none": shift_none,
        "disjoint_shift_right_rate_given_changed": (
            float(shift_right / shifted_total) if shifted_total > 0 else None
        ),
    }


def compute_direction_swap_counterfactual(
    pred_records: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Within each root, evaluate `pos` predicted actions on `neg` labels and vice versa."""
    lbl_by_hid = {str(r["history_id"]): r for r in labels}
    by_root: dict[str, dict[str, dict[int, tuple[dict[str, Any], int]]]] = {}
    for pr in pred_records:
        hid = str(pr["history_id"])
        rec = lbl_by_hid.get(hid)
        if rec is None:
            continue
        g_idx = int(pr["goal_idx"])
        chosen_i = choose_action_index_deterministic(
            np.asarray(pr["scores_49"], dtype=np.float64), rec["action_offsets_mm"]
        )
        by_root.setdefault(str(rec["root_id"]), {}).setdefault(str(rec["variant"]), {})[g_idx] = (rec, chosen_i)

    orig_root: list[float] = []
    swap_root: list[float] = []
    for rid in sorted(by_root.keys()):
        vmap = by_root[rid]
        if "pos" not in vmap or "neg" not in vmap:
            continue
        if not ({0, 1}.issubset(vmap["pos"].keys()) and {0, 1}.issubset(vmap["neg"].keys())):
            continue
        o_vals = []
        s_vals = []
        for g in (0, 1):
            rec_pos, a_pos = vmap["pos"][g]
            rec_neg, a_neg = vmap["neg"][g]
            o_vals.append(1.0 if bool(rec_pos["action_success"][g][a_pos]) else 0.0)
            o_vals.append(1.0 if bool(rec_neg["action_success"][g][a_neg]) else 0.0)
            s_vals.append(1.0 if bool(rec_pos["action_success"][g][a_neg]) else 0.0)
            s_vals.append(1.0 if bool(rec_neg["action_success"][g][a_pos]) else 0.0)
        orig_root.append(float(np.mean(o_vals)))
        swap_root.append(float(np.mean(s_vals)))

    if not orig_root:
        return {
            "n_roots": 0,
            "original_success": math.nan,
            "dir_swapped_success": math.nan,
            "dir_swap_advantage_pp": math.nan,
            "ci95_low_pp": math.nan,
            "ci95_high_pp": math.nan,
        }

    a = np.asarray(orig_root, dtype=np.float64)
    b = np.asarray(swap_root, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(a), size=(int(n_resamples), len(a)))
    diffs_pp = (a[idx].mean(axis=1) - b[idx].mean(axis=1)) * 100.0
    return {
        "n_roots": len(a),
        "original_success": float(a.mean()),
        "dir_swapped_success": float(b.mean()),
        "dir_swap_advantage_pp": float((a.mean() - b.mean()) * 100.0),
        "ci95_low_pp": float(np.percentile(diffs_pp, 2.5)),
        "ci95_high_pp": float(np.percentile(diffs_pp, 97.5)),
        "p_diff_gt_zero": float(np.mean(diffs_pp > 0.0)),
    }


def compute_video_permutation_specificity(
    pred_records: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    *,
    n_permutations: int = 10000,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """P0.1-compliant NxN root-permutation specificity & joint-root bootstrap.

    Constructs the exact `N x N` matrix `M` where:
        M[i, j] = (1/4) * sum_{d in {neg, pos}, g in {0, 1}} Y_{i, d, g}(a_{j, d, g})
    Includes the diagonal (`i == j`) so `S_perm = M.mean()` matches the exact expectation of
    uniform random permutations over all `N` roots. For bootstrap uncertainty, draws `idx` of
    size `N` with replacement and recomputes BOTH `M[idx, idx].mean()` and `M[np.ix_(idx, idx)].mean()`
    inside every bootstrap resample (joint recipient + donor resampling).
    """
    lbl_by_hid = {str(r["history_id"]): r for r in labels}
    by_root: dict[str, dict[str, dict[int, tuple[np.ndarray, int]]]] = {}
    for pr in pred_records:
        hid = str(pr["history_id"])
        rec = lbl_by_hid.get(hid)
        if rec is None:
            continue
        g_idx = int(pr["goal_idx"])
        succ_vec = np.asarray(rec["action_success"][g_idx], dtype=np.float64)
        chosen_i = choose_action_index_deterministic(
            np.asarray(pr["scores_49"], dtype=np.float64), rec["action_offsets_mm"]
        )
        by_root.setdefault(str(rec["root_id"]), {}).setdefault(str(rec["variant"]), {})[g_idx] = (succ_vec, chosen_i)

    complete_roots: list[str] = []
    for rid in sorted(by_root.keys()):
        vmap = by_root[rid]
        if "neg" in vmap and "pos" in vmap and {0, 1}.issubset(vmap["neg"]) and {0, 1}.issubset(vmap["pos"]):
            complete_roots.append(rid)

    n = len(complete_roots)
    if n == 0:
        return {
            "n_roots": 0,
            "actual_success": math.nan,
            "expected_permuted_success": math.nan,
            "video_specificity_advantage_pp": math.nan,
            "ci95_low_pp": math.nan,
            "ci95_high_pp": math.nan,
            "mc_perm_mean_success": math.nan,
            "mc_perm_ci95_low_success": math.nan,
            "mc_perm_ci95_high_success": math.nan,
            "empirical_p_value": math.nan,
        }

    # Build exact NxN matrix M[i, j]
    # Stack Y_dg: shape (N, 49) and A_dg: shape (N,) for each of the 4 (dir, goal) slots
    m_mat = np.zeros((n, n), dtype=np.float64)
    for var in ("neg", "pos"):
        for g_idx in (0, 1):
            y_mat = np.stack([by_root[r][var][g_idx][0] for r in complete_roots], axis=0)  # (N, 49)
            a_vec = np.asarray([by_root[r][var][g_idx][1] for r in complete_roots], dtype=np.int64)  # (N,)
            m_mat += y_mat[:, a_vec]  # (N, N)
    m_mat *= 0.25

    s_actual = float(np.diag(m_mat).mean())
    s_perm_exact = float(m_mat.mean())
    adv_pp = (s_actual - s_perm_exact) * 100.0

    # Joint-root bootstrap (same resampled indices for rows AND columns!)
    rng_boot = np.random.default_rng(int(seed))
    boot_deltas = np.empty(int(n_bootstrap), dtype=np.float64)
    for b in range(int(n_bootstrap)):
        idx = rng_boot.integers(0, n, size=n)
        actual_b = float(m_mat[idx, idx].mean())
        perm_b = float(m_mat[np.ix_(idx, idx)].mean())
        boot_deltas[b] = (actual_b - perm_b) * 100.0

    # Monte Carlo ordinary permutations over all N roots (null distribution + p-value)
    rng_perm = np.random.default_rng(int(seed) + 1)
    row_arange = np.arange(n)
    mc_scores = np.empty(int(n_permutations), dtype=np.float64)
    for k in range(int(n_permutations)):
        perm = rng_perm.permutation(n)
        mc_scores[k] = float(m_mat[row_arange, perm].mean())

    n_ge = int(np.sum(mc_scores >= s_actual - 1e-12))
    emp_p = float((1 + n_ge) / (int(n_permutations) + 1))

    return {
        "n_roots": n,
        "actual_success": s_actual,
        "expected_permuted_success": s_perm_exact,
        "video_specificity_advantage_pp": float(adv_pp),
        "ci95_low_pp": float(np.percentile(boot_deltas, 2.5)),
        "ci95_high_pp": float(np.percentile(boot_deltas, 97.5)),
        "p_boot_gt_zero": float(np.mean(boot_deltas > 0.0)),
        "mc_perm_mean_success": float(mc_scores.mean()),
        "mc_perm_ci95_low_success": float(np.percentile(mc_scores, 2.5)),
        "mc_perm_ci95_high_success": float(np.percentile(mc_scores, 97.5)),
        "empirical_p_value": emp_p,
        "n_permutations": int(n_permutations),
        "n_bootstrap": int(n_bootstrap),
    }


def summarize_b2_predictions(
    pred_records: list[dict[str, Any]],
    labels: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact unrounded physical, per-decision AP, distance, and regression diagnostics from saved predictions."""
    lbl_by_hid = {str(r["history_id"]): r for r in labels}
    by_root: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}

    adj_wins = 0
    adj_losses = 0
    adj_ties = 0
    top1_ties = 0
    top1_top2_margins: list[float] = []
    score_spans: list[float] = []
    per_decision_aps: list[float] = []
    nearest_err_mm: list[float] = []
    reg_successes: list[float] = []
    reg_mae_mean_mm: list[float] = []
    reg_mae_nearest_mm: list[float] = []
    all_y_true: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_logits: list[np.ndarray] = []

    n_non_finite = 0
    for pr in pred_records:
        hid = str(pr["history_id"])
        rec = lbl_by_hid.get(hid)
        if rec is None:
            continue
        rid = str(rec["root_id"])
        var = str(rec["variant"])
        g_idx = int(pr["goal_idx"])
        offs = np.asarray(rec["action_offsets_mm"], dtype=np.float64)
        succ_vec = np.asarray(rec["action_success"][g_idx], dtype=bool)
        scores = np.asarray(pr["scores_49"], dtype=np.float64)
        if not np.all(np.isfinite(scores)):
            n_non_finite += 1
            continue

        chosen_idx = choose_action_index_deterministic(scores, rec["action_offsets_mm"])
        chosen_ok = bool(succ_vec[chosen_idx])
        oracle_ok = bool(succ_vec.any())

        s_sorted = np.sort(scores)[::-1]
        m12 = float(s_sorted[0] - s_sorted[1])
        top1_top2_margins.append(m12)
        if m12 <= 1e-6:
            top1_ties += 1
        score_spans.append(float(s_sorted[0] - s_sorted[-1]))

        w, l, t = compute_adjacent_action_pair_wlt(scores, succ_vec)
        adj_wins += w
        adj_losses += l
        adj_ties += t

        # Softmax probs for shift-invariant cross-video AUPRC
        z_shift = scores - float(scores.max())
        probs = np.exp(z_shift)
        probs = probs / float(probs.sum())
        all_y_true.append(succ_vec.astype(np.int64))
        all_probs.append(probs)
        all_logits.append(scores)

        if oracle_ok:
            ap_i = compute_auprc(succ_vec.astype(np.int64), scores)
            if not math.isnan(ap_i):
                per_decision_aps.append(float(ap_i))
            win_offs = offs[succ_vec]
            chosen_off = float(offs[chosen_idx])
            nearest_err_mm.append(float(np.min(np.abs(win_offs - chosen_off))))

        # Separate diagnostic regression-head metrics (never blended with primary argmax!)
        if pr.get("pred_offset_mm_reg") is not None:
            pred_reg_mm = float(pr["pred_offset_mm_reg"])
            if math.isfinite(pred_reg_mm):
                reg_idx, _ = snap_offset_mm_to_grid(pred_reg_mm, rec["action_offsets_mm"])
                reg_successes.append(1.0 if bool(succ_vec[reg_idx]) else 0.0)
                if oracle_ok:
                    win_offs = offs[succ_vec]
                    reg_mae_mean_mm.append(float(abs(pred_reg_mm - float(win_offs.mean()))))
                    reg_mae_nearest_mm.append(float(np.min(np.abs(win_offs - pred_reg_mm))))
            else:
                n_non_finite += 1

        by_root.setdefault(rid, {}).setdefault(var, {})[g_idx] = {
            "chosen_idx": chosen_idx,
            "chosen_offset_mm": int(offs[chosen_idx]),
            "chosen_success": chosen_ok,
            "oracle_success": oracle_ok,
            "succ_vec": succ_vec,
        }

    complete_roots = sorted(
        rid
        for rid, vmap in by_root.items()
        if "neg" in vmap and "pos" in vmap and {0, 1}.issubset(vmap["neg"]) and {0, 1}.issubset(vmap["pos"])
    )
    all_entries: list[dict[str, Any]] = []
    per_root_success: dict[str, float] = {}
    for rid in complete_roots:
        r_entries = [by_root[rid][v][g] for v in ("neg", "pos") for g in (0, 1)]
        all_entries.extend(r_entries)
        per_root_success[rid] = float(np.mean([1.0 if e["chosen_success"] else 0.0 for e in r_entries]))

    # Paired metrics (both directions & both goals, disjoint)
    both_dir_ok, both_dir_n = 0, 0
    both_dir_disj_ok, both_dir_disj_n = 0, 0
    both_goals_ok, both_goals_n = 0, 0
    both_goals_disj_ok, both_goals_disj_n = 0, 0
    for rid in complete_roots:
        vmap = by_root[rid]
        for g in (0, 1):
            e_neg, e_pos = vmap["neg"][g], vmap["pos"][g]
            both_dir_n += 1
            if e_neg["chosen_success"] and e_pos["chosen_success"]:
                both_dir_ok += 1
            if e_neg["oracle_success"] and e_pos["oracle_success"] and not bool((e_neg["succ_vec"] & e_pos["succ_vec"]).any()):
                both_dir_disj_n += 1
                if e_neg["chosen_success"] and e_pos["chosen_success"]:
                    both_dir_disj_ok += 1
        for v in ("neg", "pos"):
            e0, e1 = vmap[v][0], vmap[v][1]
            both_goals_n += 1
            if e0["chosen_success"] and e1["chosen_success"]:
                both_goals_ok += 1
            if e0["oracle_success"] and e1["oracle_success"] and not bool((e0["succ_vec"] & e1["succ_vec"]).any()):
                both_goals_disj_n += 1
                if e0["chosen_success"] and e1["chosen_success"]:
                    both_goals_disj_ok += 1

    n_dec = len(all_entries)
    overall_success = float(np.mean([1.0 if e["chosen_success"] else 0.0 for e in all_entries])) if n_dec else math.nan
    oracle_success = float(np.mean([1.0 if e["oracle_success"] else 0.0 for e in all_entries])) if n_dec else math.nan
    adj_total = adj_wins + adj_losses + adj_ties
    adj_acc = float(adj_wins / adj_total) if adj_total > 0 else math.nan

    y_cat = np.concatenate(all_y_true) if all_y_true else np.zeros(0, dtype=np.int64)
    p_cat = np.concatenate(all_probs) if all_probs else np.zeros(0, dtype=np.float64)
    l_cat = np.concatenate(all_logits) if all_logits else np.zeros(0, dtype=np.float64)

    return {
        "n_roots_seen": len(by_root),
        "n_complete_roots": len(complete_roots),
        "n_decisions": n_dec,
        "n_non_finite_records": n_non_finite,
        "n_solvable_decisions": len(nearest_err_mm),
        "overall_success": overall_success,
        "oracle_success": oracle_success,
        "oracle_gap_pp": (oracle_success - overall_success) * 100.0 if n_dec else math.nan,
        "both_directions_success": float(both_dir_ok / both_dir_n) if both_dir_n else math.nan,
        "both_directions_counts": [both_dir_ok, both_dir_n],
        "both_directions_disjoint_success": float(both_dir_disj_ok / both_dir_disj_n) if both_dir_disj_n else math.nan,
        "both_directions_disjoint_counts": [both_dir_disj_ok, both_dir_disj_n],
        "both_goals_success": float(both_goals_ok / both_goals_n) if both_goals_n else math.nan,
        "both_goals_counts": [both_goals_ok, both_goals_n],
        "both_goals_disjoint_success": float(both_goals_disj_ok / both_goals_disj_n) if both_goals_disj_n else math.nan,
        "both_goals_disjoint_counts": [both_goals_disj_ok, both_goals_disj_n],
        "adjacent_action_pair_acc": adj_acc,
        "adjacent_action_pair_wlt": [adj_wins, adj_losses, adj_ties],
        "mean_per_decision_ap": float(np.mean(per_decision_aps)) if per_decision_aps else math.nan,
        "auprc_softmax": float(compute_auprc(y_cat, p_cat)) if y_cat.size else math.nan,
        "auprc_raw_logits": float(compute_auprc(y_cat, l_cat)) if y_cat.size else math.nan,
        "prevalence": float(y_cat.mean()) if y_cat.size else math.nan,
        "mean_abs_error_to_nearest_success_mm": float(np.mean(nearest_err_mm)) if nearest_err_mm else math.nan,
        "median_abs_error_to_nearest_success_mm": float(np.median(nearest_err_mm)) if nearest_err_mm else math.nan,
        "regression_head_success": float(np.mean(reg_successes)) if reg_successes else math.nan,
        "regression_mae_to_mean_success_mm": float(np.mean(reg_mae_mean_mm)) if reg_mae_mean_mm else math.nan,
        "regression_mae_to_nearest_success_mm": float(np.mean(reg_mae_nearest_mm)) if reg_mae_nearest_mm else math.nan,
        "regression_solvable_denominator": len(reg_mae_mean_mm),
        "top1_tie_rate": float(top1_ties / len(top1_top2_margins)) if top1_top2_margins else math.nan,
        "top1_tie_count": top1_ties,
        "median_top1_top2_margin": float(np.median(top1_top2_margins)) if top1_top2_margins else math.nan,
        "median_score_span": float(np.median(score_spans)) if score_spans else math.nan,
        "per_root_success": per_root_success,
    }


def predict_b2_decisions(
    model: Any,
    b2_cfg: dict[str, Any],
    labels: list[dict[str, Any]],
    feats: dict[str, np.ndarray],
    *,
    prompt_mode: str = "train",
    template_idx: int = 0,
    batch_size: int = 4,
    reverse_order: bool = False,
    eval_precision_mode: str = OFFICIAL_EVAL_PRECISION_MODE,
    adapter_enabled: bool = True,
    progress_label: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run single-pass (`use_cache=False`) batched motor inference over all `(history, goal)` decisions."""
    import torch

    model.eval_mode()
    offset_scale = float(b2_cfg["model"].get("offset_scale_mm", 144.0))
    ordered_labels = sorted(labels, key=lambda r: (str(r["root_id"]), str(r["variant"]), str(r["history_id"])))

    items: list[tuple[dict[str, Any], int, str, str]] = []
    for rec in ordered_labels:
        for g_idx, g_name in ((0, "upper"), (1, "lower")):
            instr = format_b2_goal_instruction(
                b2_cfg,
                g_name,
                prompt_mode=prompt_mode,
                template_idx=template_idx,
            )
            items.append((rec, g_idx, g_name, instr))

    if reverse_order:
        items = list(reversed(items))

    records: list[dict[str, Any]] = []
    cuda_sync(model.device)
    t0 = time.perf_counter()
    prec_meta: dict[str, Any] = {}

    with torch.inference_mode(), b2_eval_precision_context(model.device, mode=eval_precision_mode) as active_prec:
        prec_meta = dict(active_prec)
        for start in range(0, len(items), int(batch_size)):
            chunk = items[start : start + int(batch_size)]
            vis_np = np.stack([feats[str(c[0]["history_id"])] for c in chunk], axis=0)
            vis_t = torch.from_numpy(vis_np)
            instrs = [c[3] for c in chunk]
            if getattr(model, "has_motor_lora", False):
                out = model.forward_motor(vis_t, instrs, adapter_enabled=adapter_enabled)
            else:
                out = model.forward_motor(vis_t, instrs)
            logits_np = out.logits.detach().float().cpu().numpy()
            reg_mm_np = (out.offset_norm_pred.detach().float().cpu().numpy()) * offset_scale

            for (rec, g_idx, g_name, _instr), sc, reg_mm in zip(chunk, logits_np, reg_mm_np, strict=True):
                chosen_i = choose_action_index_deterministic(sc, rec["action_offsets_mm"])
                chosen_off = int(rec["action_offsets_mm"][chosen_i])
                succ_vec = rec["action_success"][g_idx]
                records.append(
                    {
                        "root_id": str(rec["root_id"]),
                        "history_id": str(rec["history_id"]),
                        "variant_dir": str(rec["variant"]),
                        "split": str(rec.get("split", "")),
                        "shape_name": str(rec.get("shape_name", "")),
                        "goal_idx": g_idx,
                        "goal_name": g_name,
                        "prompt_mode": prompt_mode,
                        "template_idx": int(template_idx),
                        "model_variant": str(model.variant),
                        "chosen_idx": chosen_i,
                        "chosen_offset_mm": chosen_off,
                        "chosen_success": bool(succ_vec[chosen_i]),
                        "oracle_success": bool(any(succ_vec)),
                        "pred_offset_mm_reg": float(reg_mm),
                        "scores_49": [float(x) for x in sc.tolist()],
                    }
                )
            if progress_label and ((start + len(chunk)) % max(160, int(batch_size) * 40) == 0 or start + len(chunk) == len(items)):
                print(
                    f"[b2-eval] {progress_label}: {start + len(chunk)}/{len(items)} decisions ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    cuda_sync(model.device)
    elapsed = time.perf_counter() - t0
    if reverse_order:
        records = list(reversed(records))

    timing = {
        "n_decisions": len(records),
        "eval_seconds": float(elapsed),
        "latency_ms_per_decision": float((elapsed / max(1, len(records))) * 1000.0),
        "batch_size": int(batch_size),
        "reverse_order": bool(reverse_order),
        "eval_precision_mode": eval_precision_mode,
        "eval_precision_active": prec_meta,
    }
    return records, timing


def compare_prediction_batches(
    preds_primary: list[dict[str, Any]],
    preds_ref: list[dict[str, Any]],
    *,
    min_argmax_match: float = 0.99,
    max_success_diff_pp: float = 0.5,
) -> dict[str, Any]:
    """Compare two sets of predictions over identical unique `(history_id, goal_idx)` keys using exact integer thresholds (P0.2)."""
    map_a: dict[tuple[str, int], dict[str, Any]] = {}
    dup_a = 0
    for r in preds_primary:
        k = (str(r["history_id"]), int(r["goal_idx"]))
        if k in map_a:
            dup_a += 1
        map_a[k] = r

    map_b: dict[tuple[str, int], dict[str, Any]] = {}
    dup_b = 0
    for r in preds_ref:
        k = (str(r["history_id"]), int(r["goal_idx"]))
        if k in map_b:
            dup_b += 1
        map_b[k] = r

    keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    if dup_a > 0 or dup_b > 0 or len(keys) != len(map_a) or len(keys) != len(map_b) or not keys:
        return {
            "n_decisions": len(keys),
            "n_records_primary": len(preds_primary),
            "n_records_bs1": len(preds_ref),
            "duplicate_keys_primary": dup_a,
            "duplicate_keys_bs1": dup_b,
            "duplicate_keys": (dup_a > 0 or dup_b > 0),
            "key_mismatch": (len(keys) != len(map_a) or len(keys) != len(map_b)),
            "n_matched": 0,
            "n_success_primary": 0,
            "n_success_bs1": 0,
            "abs_success_diff_count": len(keys),
            "argmax_match_rate": 0.0,
            "task_success_diff_pp": 100.0,
            "n_disagreements": 0,
            "disagreements": [],
            "passed": False,
        }

    n_dec = len(keys)
    n_match = 0
    n_succ_a = 0
    n_succ_b = 0
    s2f = 0
    f2s = 0
    max_diff = 0.0
    margins: list[float] = []
    disagreements: list[dict[str, Any]] = []

    for k in keys:
        ra, rb = map_a[k], map_b[k]
        sa = np.asarray(ra["scores_49"], dtype=np.float64)
        sb = np.asarray(rb["scores_49"], dtype=np.float64)
        dec_max_diff = float(np.max(np.abs(sa - sb)))
        max_diff = max(max_diff, dec_max_diff)
        s_sorted = np.sort(sb)[::-1]
        margin_b = float(s_sorted[0] - s_sorted[1])
        margins.append(margin_b)
        oka, okb = bool(ra["chosen_success"]), bool(rb["chosen_success"])
        if int(ra["chosen_idx"]) == int(rb["chosen_idx"]):
            n_match += 1
        else:
            sa_sorted = np.sort(sa)[::-1]
            margin_a = float(sa_sorted[0] - sa_sorted[1])
            off_a = int(ra["chosen_offset_mm"]) if "chosen_offset_mm" in ra else None
            off_b = int(rb["chosen_offset_mm"]) if "chosen_offset_mm" in rb else None
            abs_off_diff = abs(off_a - off_b) if (off_a is not None and off_b is not None) else None
            disagreements.append(
                {
                    "root_id": str(rb.get("root_id", ra.get("root_id", ""))),
                    "history_id": str(k[0]),
                    "goal_idx": int(k[1]),
                    "goal_name": str(rb.get("goal_name", ra.get("goal_name", ""))),
                    "chosen_idx_primary": int(ra["chosen_idx"]),
                    "chosen_idx_ref": int(rb["chosen_idx"]),
                    "chosen_offset_primary_mm": off_a,
                    "chosen_offset_ref_mm": off_b,
                    "abs_offset_diff_mm": abs_off_diff,
                    "top1_top2_margin_primary": margin_a,
                    "top1_top2_margin_ref": margin_b,
                    "max_decision_logit_diff": dec_max_diff,
                    "success_primary": oka,
                    "success_ref": okb,
                }
            )
        if oka:
            n_succ_a += 1
        if okb:
            n_succ_b += 1
        if okb and not oka:
            s2f += 1
        elif (not okb) and oka:
            f2s += 1

    # Exact integer thresholds eliminate float-rounding contradictions (e.g. 484/800 - 480/800 == 0.5000000000000004 pp)
    min_matched_count = int(math.ceil(float(min_argmax_match) * n_dec - 1e-12))
    max_success_diff_count = int(math.floor((float(max_success_diff_pp) / 100.0) * n_dec + 1e-12))
    abs_succ_diff = abs(n_succ_a - n_succ_b)
    argmax_ok = n_match >= min_matched_count
    success_diff_ok = abs_succ_diff <= max_success_diff_count

    match_rate = float(n_match / n_dec)
    mean_a = float(n_succ_a / n_dec)
    mean_b = float(n_succ_b / n_dec)
    diff_pp = float((abs_succ_diff / n_dec) * 100.0)
    passed = bool(argmax_ok and success_diff_ok)

    return {
        "n_decisions": n_dec,
        "n_records_primary": len(preds_primary),
        "n_records_bs1": len(preds_ref),
        "duplicate_keys_primary": 0,
        "duplicate_keys_bs1": 0,
        "duplicate_keys": False,
        "key_mismatch": False,
        "n_matched": n_match,
        "min_matched_count": min_matched_count,
        "n_success_primary": n_succ_a,
        "n_success_bs1": n_succ_b,
        "abs_success_diff_count": abs_succ_diff,
        "max_success_diff_count": max_success_diff_count,
        "argmax_match_rate": match_rate,
        "primary_task_success": mean_a,
        "bs1_task_success": mean_b,
        "task_success_diff_pp": diff_pp,
        "success_to_fail_flips": s2f,
        "fail_to_success_flips": f2s,
        "max_logit_diff": float(max_diff),
        "median_top1_top2_margin": float(np.median(margins)),
        "n_disagreements": len(disagreements),
        "disagreements": disagreements,
        "thresholds": {
            "min_argmax_match": float(min_argmax_match),
            "min_matched_count": min_matched_count,
            "max_success_diff_pp": float(max_success_diff_pp),
            "max_success_diff_count": max_success_diff_count,
        },
        "passed": passed,
    }


def evaluate_batch_size_invariance(
    model: Any,
    b2_cfg: dict[str, Any],
    labels: list[dict[str, Any]],
    feats: dict[str, np.ndarray],
    *,
    primary_batch_size: int = 4,
    min_argmax_match: float = 0.99,
    max_success_diff_pp: float = 0.5,
    eval_precision_mode: str = OFFICIAL_EVAL_PRECISION_MODE,
    diagnostic_cross_batch_size: int | None = None,
    preds_primary_override: list[dict[str, Any]] | None = None,
    preds_bs1_override: list[dict[str, Any]] | None = None,
    progress_label: str | None = None,
    primary_decoder: str = "argmax",
) -> dict[str, Any]:
    """Run P0.2 numerical invariance check (`use_cache=False`).

    Actions are compared after decoding with `primary_decoder`. `preds_*_override` must be raw model records.

    - When `primary_batch_size > 1`: compares `bs=primary_batch_size` vs `bs=1`.
    - When `primary_batch_size == 1` (Option B single-decision protocol): compares `bs=1` forward order vs
      `bs=1` reversed order (non-trivial repeatability check), and optionally logs `bs=diagnostic_cross_batch_size`
      vs `bs=1` under `cross_batch_diagnostic` for full transparency.
    """
    timing_primary: dict[str, Any] | None = None
    if preds_primary_override is not None:
        preds_primary = preds_primary_override
    else:
        preds_primary, timing_primary = predict_b2_decisions(
            model,
            b2_cfg,
            labels,
            feats,
            prompt_mode="train",
            template_idx=0,
            batch_size=primary_batch_size,
            eval_precision_mode=eval_precision_mode,
            progress_label=f"{progress_label}_bs{primary_batch_size}" if progress_label else None,
        )

    use_bs1_repeatability = int(primary_batch_size) == 1
    timing_ref: dict[str, Any] | None = None
    if preds_bs1_override is not None:
        preds_ref = preds_bs1_override
    else:
        preds_ref, timing_ref = predict_b2_decisions(
            model,
            b2_cfg,
            labels,
            feats,
            prompt_mode="train",
            template_idx=0,
            batch_size=1,
            reverse_order=use_bs1_repeatability,
            eval_precision_mode=eval_precision_mode,
            progress_label=(
                f"{progress_label}_bs1_rev"
                if (progress_label and use_bs1_repeatability)
                else (f"{progress_label}_bs1" if progress_label else None)
            ),
        )

    def _compare(preds_a: list[dict[str, Any]], preds_b: list[dict[str, Any]]) -> dict[str, Any]:
        cmp = compare_prediction_batches(
            decode_prediction_records(preds_a, labels, primary_decoder),
            decode_prediction_records(preds_b, labels, primary_decoder),
            min_argmax_match=min_argmax_match,
            max_success_diff_pp=max_success_diff_pp,
        )
        cmp["primary_decoder"] = primary_decoder
        if primary_decoder != "argmax" and "max_logit_diff" in cmp:
            # Decoded scores are distances in mm. Keep the raw logits in the repeatability limit too (strictest of both).
            raw = compare_prediction_batches(preds_a, preds_b)
            cmp["max_decoded_score_diff_mm"] = cmp["max_logit_diff"]
            cmp["max_raw_logit_diff"] = raw["max_logit_diff"]
            cmp["max_logit_diff"] = max(cmp["max_decoded_score_diff_mm"], cmp["max_raw_logit_diff"])
        return cmp

    rep = _compare(preds_primary, preds_ref)
    rep["primary_batch_size"] = int(primary_batch_size)
    rep["eval_precision_mode"] = eval_precision_mode
    rep["parity_protocol"] = (
        f"bs1_order_repeatability_with_bs{int(diagnostic_cross_batch_size)}_diagnostic"
        if (use_bs1_repeatability and diagnostic_cross_batch_size and int(diagnostic_cross_batch_size) > 1)
        else ("bs1_order_repeatability" if use_bs1_repeatability else f"cross_batch_bs{int(primary_batch_size)}_vs_bs1")
    )
    if timing_primary is not None:
        rep["primary_eval_seconds"] = timing_primary["eval_seconds"]
    if timing_ref is not None:
        rep["bs1_eval_seconds"] = timing_ref["eval_seconds"]

    if use_bs1_repeatability and diagnostic_cross_batch_size and int(diagnostic_cross_batch_size) > 1:
        preds_diag, timing_diag = predict_b2_decisions(
            model,
            b2_cfg,
            labels,
            feats,
            prompt_mode="train",
            template_idx=0,
            batch_size=int(diagnostic_cross_batch_size),
            eval_precision_mode=eval_precision_mode,
            progress_label=f"{progress_label}_diag_bs{int(diagnostic_cross_batch_size)}" if progress_label else None,
        )
        diag_rep = _compare(preds_diag, preds_primary)
        diag_rep["diagnostic_batch_size"] = int(diagnostic_cross_batch_size)
        diag_rep["eval_precision_mode"] = eval_precision_mode
        diag_rep["eval_seconds"] = timing_diag["eval_seconds"]
        rep["cross_batch_diagnostic"] = diag_rep
    return rep


def evaluate_gate_b2_criteria(
    *,
    task_metrics: dict[str, Any],
    final_batch_parity: dict[str, Any],
    goal_swap: dict[str, Any],
    video_specificity: dict[str, Any],
    train_sub_task_success: float | None,
    data_integrity_ok: bool,
    b2_cfg: dict[str, Any] | None = None,
    text_preservation: dict[str, Any] | None = None,
    updates_executed: int | None = None,
    planned_total_updates: int | None = None,
    require_text_preservation: bool = True,
) -> dict[str, Any]:
    """P0.5 exhaustive unrounded 9-level priority Gate B2 decision classifier.

    Strictly separates technical validity (`INVALID_RUN`, `INVALID_NUMERICS`), scientific GO
    (`GO_B2_SEMANTIC`), diagnostic failure modes (`OVERFIT_DIAGNOSIS`, `KILL_FROZEN_COUPLING`,
    `NO_GO_GOAL_INTEGRATION`, `NO_GO_VIDEO_INTEGRATION`), conditional LoRA next step
    (`CONDITIONAL_GO_B2_2`), and catch-all manual review (`NO_GO_REVIEW_REQUIRED`).
    Uses exact integer counts for final batch invariance (P0.2) and fails closed to `INVALID_RUN`
    on any missing/non-finite required metric, text drift, frozen-weight mutation, or incomplete updates.
    """
    gcfg = (b2_cfg or {}).get("go_criteria", {})
    req_roots = int(gcfg.get("required_complete_roots", 200))
    req_dec = int(gcfg.get("required_decisions", 800))
    min_batch_match = float(gcfg.get("min_batch_invariance_argmax_match", 0.99))
    max_batch_diff = float(gcfg.get("max_batch_invariance_success_diff_pp", 0.5))
    min_succ = float(gcfg.get("min_task_success", 0.60))
    min_bg = float(gcfg.get("min_both_goals_disjoint_success", 0.35))
    min_adj = float(gcfg.get("min_adjacent_action_pair_acc", 0.65))
    min_gswap = float(gcfg.get("min_goal_swap_advantage_pp", 20.0))
    min_vspec = float(gcfg.get("min_video_specificity_advantage_pp", 15.0))
    overfit_tr = float(gcfg.get("overfit_min_train_success", 0.85))
    overfit_val = float(gcfg.get("overfit_max_val_success", 0.45))
    kill_val = float(gcfg.get("kill_max_val_success", 0.30))
    kill_tr = float(gcfg.get("kill_max_train_success", 0.40))
    cond_val = float(gcfg.get("conditional_b22_min_val_success", 0.50))
    cond_bg = float(gcfg.get("conditional_b22_min_both_goals_disjoint", 0.25))
    cond_adj = float(gcfg.get("conditional_b22_min_adjacent_pair_acc", 0.55))

    def _finite(val: Any) -> float | None:
        if val is None or isinstance(val, bool):
            return None
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None

    def _exact_int(val: Any) -> int | None:
        if val is None or isinstance(val, bool):
            return None
        if isinstance(val, (int, np.integer)):
            return int(val)
        return None

    val_succ = _finite(task_metrics.get("overall_success"))
    both_goals_disj = _finite(task_metrics.get("both_goals_disjoint_success"))
    adj_acc = _finite(task_metrics.get("adjacent_action_pair_acc"))
    n_roots = _exact_int(task_metrics.get("n_complete_roots"))
    n_dec = _exact_int(task_metrics.get("n_decisions"))
    n_non_finite = _exact_int(task_metrics.get("n_non_finite_records"))

    b_n_dec = _exact_int(final_batch_parity.get("n_decisions"))
    b_n_matched = _exact_int(final_batch_parity.get("n_matched"))
    b_abs_succ_diff = _exact_int(final_batch_parity.get("abs_success_diff_count"))
    b_dup_keys = bool(final_batch_parity.get("duplicate_keys", False))
    b_key_mismatch = bool(final_batch_parity.get("key_mismatch", False))
    b_match = _finite(final_batch_parity.get("argmax_match_rate"))
    b_diff = _finite(final_batch_parity.get("task_success_diff_pp"))
    b_max_logit_diff = _finite(final_batch_parity.get("max_logit_diff"))
    max_rep_logit_diff = gcfg.get("max_repeatability_logit_diff")
    is_bs1_rep = str(final_batch_parity.get("parity_protocol", "")).startswith("bs1_order_repeatability")

    gs_adv = _finite(goal_swap.get("goal_swap_advantage_pp"))
    gs_ci_lo = _finite(goal_swap.get("ci95_low_pp"))
    vs_adv = _finite(video_specificity.get("video_specificity_advantage_pp"))
    vs_ci_lo = _finite(video_specificity.get("ci95_low_pp"))
    tr_succ = _finite(train_sub_task_success)

    min_matched_count = int(math.ceil(min_batch_match * req_dec - 1e-12))
    max_success_diff_count = int(math.floor((max_batch_diff / 100.0) * req_dec + 1e-12))

    # Required scalar & count presence (fail closed to INVALID_RUN if ANY is missing or NaN!)
    required_fields: dict[str, Any] = {
        "val_task_success": val_succ,
        "train_sub_task_success": tr_succ,
        "both_goals_disjoint_success": both_goals_disj,
        "adjacent_action_pair_acc": adj_acc,
        "n_complete_roots": n_roots,
        "n_decisions": n_dec,
        "n_non_finite_records": n_non_finite,
        "batch_n_decisions": b_n_dec,
        "batch_n_matched": b_n_matched,
        "batch_abs_success_diff_count": b_abs_succ_diff,
        "batch_argmax_match_rate": b_match,
        "batch_task_success_diff_pp": b_diff,
        "goal_swap_advantage_pp": gs_adv,
        "goal_swap_ci95_low_pp": gs_ci_lo,
        "video_specificity_advantage_pp": vs_adv,
        "video_specificity_ci95_low_pp": vs_ci_lo,
    }
    missing_fields = [k for k, v in required_fields.items() if v is None]

    # Dual-stream text preservation & frozen weight integrity
    if require_text_preservation:
        tp = text_preservation or {}
        text_zero_drift_ok = tp.get("zero_drift") is True
        frozen_weights_ok = tp.get("frozen_llm_digest_unchanged") is True
    else:
        text_zero_drift_ok = True
        frozen_weights_ok = True

    planned_upd = _exact_int(planned_total_updates)
    exec_upd = _exact_int(updates_executed)
    # P0-C: planned_total_updates AND updates_executed are strictly mandatory for the official GO classifier!
    updates_ok = (planned_upd is not None) and (planned_upd > 0) and (exec_upd is not None) and (exec_upd == planned_upd)
    if planned_upd is None:
        missing_fields.append("planned_total_updates")
    if exec_upd is None:
        missing_fields.append("updates_executed")

    checks: dict[str, bool] = {
        "data_integrity_ok": bool(data_integrity_ok),
        "no_non_finite_or_missing_records": (n_non_finite == 0) and (len(missing_fields) == 0),
        "complete_roots": n_roots == req_roots,
        "complete_decisions": n_dec == req_dec,
        "full_optimizer_updates_executed": updates_ok,
        "text_lm_head_zero_drift": text_zero_drift_ok,
        "frozen_llm_weights_unchanged": frozen_weights_ok,
        "final_batch_invariance_coverage": (b_n_dec == req_dec) and (not b_dup_keys) and (not b_key_mismatch),
        "final_batch_invariance_argmax": (b_n_matched is not None) and (b_n_matched >= min_matched_count),
        "final_batch_invariance_success_diff": (b_abs_succ_diff is not None) and (b_abs_succ_diff <= max_success_diff_count),
        "final_repeatability_logit_diff_ok": (
            True
            if (max_rep_logit_diff is None or not is_bs1_rep)
            else ((b_max_logit_diff is not None) and (b_max_logit_diff <= float(max_rep_logit_diff)))
        ),
        "task_success_ge_60": (val_succ is not None) and (val_succ >= min_succ),
        "both_goals_disjoint_ge_35": (both_goals_disj is not None) and (both_goals_disj >= min_bg),
        "adjacent_pair_acc_ge_65": (adj_acc is not None) and (adj_acc >= min_adj),
        "goal_swap_advantage_ge_20pp": (gs_adv is not None) and (gs_adv >= min_gswap),
        "goal_swap_ci95_low_gt_0": (gs_ci_lo is not None) and (gs_ci_lo > 0.0),
        "video_specificity_ge_15pp": (vs_adv is not None) and (vs_adv >= min_vspec),
        "video_specificity_ci95_low_gt_0": (vs_ci_lo is not None) and (vs_ci_lo > 0.0),
    }
    failed_criteria = [k for k, ok in checks.items() if not ok]

    # Priority 1: Technical data, freeze, update-count & artifact validity
    if not (
        checks["data_integrity_ok"]
        and checks["no_non_finite_or_missing_records"]
        and checks["complete_roots"]
        and checks["complete_decisions"]
        and checks["full_optimizer_updates_executed"]
        and checks["text_lm_head_zero_drift"]
        and checks["frozen_llm_weights_unchanged"]
        and checks["final_batch_invariance_coverage"]
    ):
        decision = "INVALID_RUN"
    # Priority 2: Final numerical batch invariance / repeatability (exact integer counts + repeatability tolerance!)
    elif not (
        checks["final_batch_invariance_argmax"]
        and checks["final_batch_invariance_success_diff"]
        and checks["final_repeatability_logit_diff_ok"]
    ):
        decision = "INVALID_NUMERICS"
    # Priority 3: All hard criteria pass
    elif len(failed_criteria) == 0:
        decision = "GO_B2_SEMANTIC"
    # Priority 4: Overfitting diagnosis
    elif tr_succ is not None and tr_succ >= overfit_tr and val_succ is not None and val_succ < overfit_val:
        decision = "OVERFIT_DIAGNOSIS"
    # Priority 5: Frozen coupling kill
    elif val_succ is not None and val_succ < kill_val and tr_succ is not None and tr_succ < kill_tr:
        decision = "KILL_FROZEN_COUPLING"
    # Priority 6: Insufficient goal integration
    elif not (
        checks["goal_swap_advantage_ge_20pp"]
        and checks["goal_swap_ci95_low_gt_0"]
        and (both_goals_disj is not None and both_goals_disj >= cond_bg)
    ):
        decision = "NO_GO_GOAL_INTEGRATION"
    # Priority 7: Insufficient video specificity
    elif not (checks["video_specificity_ge_15pp"] and checks["video_specificity_ci95_low_gt_0"]):
        decision = "NO_GO_VIDEO_INTEGRATION"
    # Priority 8: Conditional GO for B2.2 top-8 LoRA (50–60% with verified goal & video integration + healthy adj)
    elif (
        val_succ is not None
        and cond_val <= val_succ < min_succ
        and adj_acc is not None
        and adj_acc >= cond_adj
    ):
        decision = "CONDITIONAL_GO_B2_2"
    # Priority 9: Catch-all manual review
    else:
        decision = "NO_GO_REVIEW_REQUIRED"

    return {
        "decision": decision,
        "gate_b2_passed": decision == "GO_B2_SEMANTIC",
        "checks": checks,
        "failed_criteria": failed_criteria,
        "missing_or_non_finite_fields": missing_fields,
        "integer_parity_thresholds": {
            "min_matched_count": min_matched_count,
            "max_success_diff_count": max_success_diff_count,
        },
        "observed_unrounded": {
            "val_task_success": val_succ,
            "train_sub_task_success": tr_succ,
            "both_goals_disjoint_success": both_goals_disj,
            "adjacent_action_pair_acc": adj_acc,
            "batch_n_matched": b_n_matched,
            "batch_abs_success_diff_count": b_abs_succ_diff,
            "batch_argmax_match_rate": b_match,
            "batch_task_success_diff_pp": b_diff,
            "goal_swap_advantage_pp": gs_adv,
            "goal_swap_ci95_low_pp": gs_ci_lo,
            "video_specificity_advantage_pp": vs_adv,
            "video_specificity_ci95_low_pp": vs_ci_lo,
            "updates_executed": updates_executed,
            "planned_total_updates": planned_total_updates,
        },
    }


def evaluate_semantic_transfer_criteria(
    a0_task_success: float,
    extra_prompt_evals: dict[str, Any],
    b2_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate Astra's pre-registered secondary semantic transfer criteria across A1a, A1b, A1c vs A0_t0."""
    scfg = (b2_cfg or {}).get("semantic_transfer_criteria", {})
    min_ratio = float(scfg.get("min_mean_a1_ratio_of_a0", 0.90))
    min_conds_gs = int(scfg.get("min_a1_conditions_goal_swap_ge_15pp", 2))
    gs_thresh = float(scfg.get("a1_goal_swap_threshold_pp", 15.0))
    max_drop_pp = float(scfg.get("max_single_a1_drop_vs_a0_pp", 15.0))

    a1_keys = [k for k in sorted(extra_prompt_evals.keys()) if k.startswith("A1")]
    if not a1_keys or not math.isfinite(float(a0_task_success)):
        return {
            "passed": False,
            "n_a1_conditions": len(a1_keys),
            "checks": {},
        }

    a1_succs = [float(extra_prompt_evals[k]["overall_success"]) for k in a1_keys]
    mean_a1 = float(np.mean(a1_succs))
    ratio = float(mean_a1 / a0_task_success) if a0_task_success > 0.0 else 0.0
    max_drop = max((float(a0_task_success) - s) * 100.0 for s in a1_succs)
    n_gs_pass = sum(
        1
        for k in a1_keys
        if float(extra_prompt_evals[k].get("goal_swap_advantage_pp", -1e9)) >= gs_thresh
        and float(extra_prompt_evals[k].get("goal_swap_ci95_low_pp", -1e9)) > 0.0
    )
    checks = {
        "mean_a1_ge_90pct_of_a0": ratio >= min_ratio,
        "at_least_2_a1_goal_swap_ge_15pp_ci_gt_0": n_gs_pass >= min_conds_gs,
        "no_single_a1_drop_gt_15pp": max_drop <= max_drop_pp,
    }
    return {
        "passed": all(checks.values()),
        "n_a1_conditions": len(a1_keys),
        "a0_task_success": float(a0_task_success),
        "mean_a1_task_success": mean_a1,
        "mean_a1_ratio_of_a0": ratio,
        "n_a1_goal_swap_passed": n_gs_pass,
        "max_single_a1_drop_pp": max_drop,
        "checks": checks,
    }


def split_motor_and_semantic_verdicts(
    gate_verdict: dict[str, Any], semantic_transfer_verdict: dict[str, Any]
) -> dict[str, str]:
    """Report motor control and semantic transfer as two separate outcomes.

    The gate decision `GO_B2_SEMANTIC` is a historical name: it does not require semantic transfer to pass.
    """
    decision = str(gate_verdict["decision"])
    if decision.startswith("INVALID"):
        return {"motor_control": decision, "semantic_transfer": decision}
    return {
        "motor_control": "GO" if gate_verdict["gate_b2_passed"] else "NO_GO",
        "semantic_transfer": "GO" if semantic_transfer_verdict["passed"] else "NO_GO",
    }


DECODER_MODES = ("argmax", "softmax_expectation", "regression")


def resolve_primary_decoder(b2_cfg: dict[str, Any]) -> str:
    """Return the pre-registered official action decoder (`evaluation.primary_decoder`, default `argmax`)."""
    mode = str((b2_cfg.get("evaluation") or {}).get("primary_decoder", "argmax"))
    if mode not in DECODER_MODES:
        raise ValueError(f"Unknown evaluation.primary_decoder {mode!r}; expected one of {DECODER_MODES}")
    return mode


def decode_prediction_records(
    preds: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    mode: str,
) -> list[dict[str, Any]]:
    """Re-decode saved predictions with an alternative action decoder (exploratory, post-hoc).

    - `argmax`: the official 49-way classification argmax (unchanged records).
    - `softmax_expectation`: snap(sum_i softmax(logits)_i * offset_i) to the 6 mm grid.
    - `regression`: snap the continuous regression-head offset to the 6 mm grid.

    Decoded records get `scores_49 = -|offset_i - decoded_mm|`, so that the deterministic argmax of the
    synthetic scores equals the snapped grid action (identical tie-break), which lets every existing
    counterfactual / summary function be reused unchanged.
    """
    if mode not in DECODER_MODES:
        raise ValueError(f"Unknown decoder mode {mode!r}; expected one of {DECODER_MODES}")
    if mode == "argmax":
        return [dict(p) for p in preds]
    lbl_by_hid = {str(r["history_id"]): r for r in labels}
    out: list[dict[str, Any]] = []
    for p in preds:
        rec = lbl_by_hid[str(p["history_id"])]
        offs = np.asarray(rec["action_offsets_mm"], dtype=np.float64)
        if mode == "softmax_expectation":
            sc = np.asarray(p["scores_49"], dtype=np.float64)
            z = sc - float(np.max(sc))
            pr = np.exp(z)
            pr = pr / float(np.sum(pr))
            pred_mm = float(np.sum(pr * offs))
        else:
            pred_mm = float(p["pred_offset_mm_reg"])
        idx, off = snap_offset_mm_to_grid(pred_mm, offs)
        q = dict(p)
        q["chosen_idx"] = int(idx)
        q["chosen_offset_mm"] = int(off)
        q["chosen_success"] = bool(rec["action_success"][int(p["goal_idx"])][int(idx)])
        q["scores_49"] = [-abs(float(o) - pred_mm) for o in offs.tolist()]
        q["decoded_pred_mm"] = pred_mm
        out.append(q)
    return out


def summarize_decoder_variants(
    preds: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    *,
    n_boot: int,
    n_perm: int,
    seed: int,
    include_video_spec: bool = True,
    reference_per_root_success: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Report official argmax vs softmax-expectation vs regression decoders side by side (post-hoc, exploratory)."""
    res: dict[str, Any] = {}
    per_root_by_mode: dict[str, dict[str, float]] = {}
    for mode in DECODER_MODES:
        dp = decode_prediction_records(preds, labels, mode)
        tm = summarize_b2_predictions(dp, labels)
        gs = compute_goal_swap_counterfactual(dp, labels, n_resamples=n_boot, seed=seed)
        per_root_by_mode[mode] = tm["per_root_success"]
        entry: dict[str, Any] = {
            "overall_success": tm["overall_success"],
            "n_correct": int(round(tm["overall_success"] * tm["n_decisions"])),
            "both_goals_disjoint_success": tm["both_goals_disjoint_success"],
            "both_goals_disjoint_counts": tm["both_goals_disjoint_counts"],
            "both_directions_disjoint_success": tm["both_directions_disjoint_success"],
            "adjacent_action_pair_acc": tm["adjacent_action_pair_acc"],
            "mean_abs_error_to_nearest_success_mm": tm["mean_abs_error_to_nearest_success_mm"],
            "median_abs_error_to_nearest_success_mm": tm["median_abs_error_to_nearest_success_mm"],
            "goal_swap_advantage_pp": gs["goal_swap_advantage_pp"],
            "goal_swap_ci95_low_pp": gs["ci95_low_pp"],
            "goal_swap_ci95_high_pp": gs["ci95_high_pp"],
            "disjoint_shift_right": gs["disjoint_shift_right"],
            "disjoint_shift_wrong": gs["disjoint_shift_wrong"],
            "disjoint_shift_none": gs["disjoint_shift_none"],
            "unique_chosen_actions": len({int(r["chosen_idx"]) for r in dp}),
        }
        if include_video_spec:
            ds = compute_direction_swap_counterfactual(dp, labels, n_resamples=n_boot, seed=seed)
            vs = compute_video_permutation_specificity(
                dp, labels, n_permutations=n_perm, n_bootstrap=n_boot, seed=seed
            )
            entry["direction_swap_advantage_pp"] = ds["dir_swap_advantage_pp"]
            entry["video_specificity_advantage_pp"] = vs["video_specificity_advantage_pp"]
            entry["video_specificity_ci95_low_pp"] = vs["ci95_low_pp"]
            entry["video_specificity_ci95_high_pp"] = vs["ci95_high_pp"]
        res[mode] = entry
    res["regression_minus_argmax_paired_bootstrap"] = compute_paired_bootstrap(
        per_root_by_mode["regression"], per_root_by_mode["argmax"], n_resamples=n_boot, seed=seed
    )
    res["softmax_expectation_minus_argmax_paired_bootstrap"] = compute_paired_bootstrap(
        per_root_by_mode["softmax_expectation"], per_root_by_mode["argmax"], n_resamples=n_boot, seed=seed
    )
    return res


def compute_fixed_shift_control(
    preds: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Astra shortcut-falsification control: per-video midpoint + leave-one-root-out FIXED goal shift.

    For each history: m = mean(reg_upper, reg_lower). The learned per-video goal shift is replaced by the mean
    shift (reg_lower - reg_upper) over all OTHER roots, i.e. a_upper = m - s/2, a_lower = m + s/2.
    Also reports the visual-only midpoint (both goals get m). Diagnostic only (uses 2 forward passes per video).
    """
    lbl_by_hid = {str(r["history_id"]): r for r in labels}
    by_hist: dict[str, dict[int, dict[str, Any]]] = {}
    for p in preds:
        by_hist.setdefault(str(p["history_id"]), {})[int(p["goal_idx"])] = p
    hids = sorted(h for h, g in by_hist.items() if 0 in g and 1 in g)
    if not hids:
        return {"available": False}
    shifts = {h: float(by_hist[h][1]["pred_offset_mm_reg"]) - float(by_hist[h][0]["pred_offset_mm_reg"]) for h in hids}
    root_of = {h: str(lbl_by_hid[h]["root_id"]) for h in hids}
    total_sum = float(sum(shifts.values()))
    root_sum: dict[str, float] = {}
    root_cnt: dict[str, int] = {}
    for h in hids:
        root_sum[root_of[h]] = root_sum.get(root_of[h], 0.0) + shifts[h]
        root_cnt[root_of[h]] = root_cnt.get(root_of[h], 0) + 1
    n_tot = len(hids)

    def _build(mode: str) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        for h in hids:
            rt = root_of[h]
            n_oth = n_tot - root_cnt[rt]
            s_other = (total_sum - root_sum[rt]) / n_oth if n_oth > 0 else float(np.mean(list(shifts.values())))
            m = 0.5 * (float(by_hist[h][0]["pred_offset_mm_reg"]) + float(by_hist[h][1]["pred_offset_mm_reg"]))
            if mode == "midpoint_only":
                a = {0: m, 1: m}
            else:
                a = {0: m - 0.5 * s_other, 1: m + 0.5 * s_other}
            for g in (0, 1):
                q = dict(by_hist[h][g])
                q["pred_offset_mm_reg"] = float(a[g])
                recs.append(q)
        return recs

    out: dict[str, Any] = {"available": True, "n_histories": n_tot, "mean_other_root_shift_mm": total_sum / n_tot}
    sub_labels = [lbl_by_hid[h] for h in hids]
    for mode in ("midpoint_only", "midpoint_plus_fixed_shift"):
        dp = decode_prediction_records(_build(mode), sub_labels, "regression")
        tm = summarize_b2_predictions(dp, sub_labels)
        out[mode] = {
            "overall_success": tm["overall_success"],
            "both_goals_disjoint_success": tm["both_goals_disjoint_success"],
        }
    actual_shifts = np.asarray([shifts[h] for h in hids], dtype=np.float64)
    out["learned_shift_median_abs_mm"] = float(np.median(np.abs(actual_shifts)))
    out["learned_shift_std_mm"] = float(np.std(actual_shifts))
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _light_decoder_metrics(
    preds: list[dict[str, Any]], labels: list[dict[str, Any]], *, n_boot: int, seed: int
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode in DECODER_MODES:
        dp = decode_prediction_records(preds, labels, mode)
        tm = summarize_b2_predictions(dp, labels)
        gs = compute_goal_swap_counterfactual(dp, labels, n_resamples=n_boot, seed=seed)
        out[mode] = {
            "overall_success": tm["overall_success"],
            "both_goals_disjoint_success": tm["both_goals_disjoint_success"],
            "goal_swap_advantage_pp": gs["goal_swap_advantage_pp"],
            "goal_swap_ci95_low_pp": gs["ci95_low_pp"],
        }
    return out


def evaluate_b2_full_suite(
    model: Any,
    b2_cfg: dict[str, Any],
    val_labels: list[dict[str, Any]],
    val_feats: dict[str, np.ndarray],
    *,
    run_dir: Path,
    train_sub_task_success: float | None,
    data_integrity_ok: bool,
    baseline_text_logits: Any | None = None,
    baseline_frozen_digest: str | None = None,
    reference_per_root_maps: dict[str, dict[str, float]] | None = None,
    updates_executed: int | None = None,
    planned_total_updates: int | None = None,
    require_text_preservation: bool = True,
) -> dict[str, Any]:
    """Run full Control 2 + P0.2 final batch parity + Control 3 counterfactuals + A1a/b/c + GO/NO-GO gate."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ccfg = b2_cfg.get("controls", {})
    tcfg = b2_cfg.get("training", {})
    primary_bs = int(tcfg.get("primary_eval_batch_size", 4))
    n_boot = int(ccfg.get("n_bootstrap_resamples", 10000))
    n_perm = int(ccfg.get("n_permutations", 10000))
    stats_seed = int(ccfg.get("stats_seed", 42))
    primary_decoder = resolve_primary_decoder(b2_cfg)

    # 1. Primary A0 (template 0) full 800-decision evaluation
    # `preds_*` are raw model records (saved as-is); `dec_*` use the official decoder and drive every official metric.
    preds_a0, timing_a0 = predict_b2_decisions(
        model,
        b2_cfg,
        val_labels,
        val_feats,
        prompt_mode="train",
        template_idx=0,
        batch_size=primary_bs,
        progress_label="val_A0_t0",
    )
    pred_path = run_dir / "predictions_val_final.jsonl"
    pred_path.write_text("\n".join(json.dumps(r) for r in preds_a0) + "\n", encoding="utf-8")
    (run_dir / "predictions.jsonl").write_text(pred_path.read_text(encoding="utf-8"), encoding="utf-8")

    dec_a0 = decode_prediction_records(preds_a0, val_labels, primary_decoder)
    _write_jsonl(run_dir / "predictions_val_primary.jsonl", dec_a0)
    task_metrics = summarize_b2_predictions(dec_a0, val_labels)
    val_matrix_sha = compute_action_success_matrix_sha256(val_labels)

    # 2. P0.2 Final full-800 numerical invariance check (`bs=1` order repeatability + `bs=4` diagnostic when primary_bs=1)
    diag_cross_bs = tcfg.get("diagnostic_cross_batch_size")
    final_batch_parity = evaluate_batch_size_invariance(
        model,
        b2_cfg,
        val_labels,
        val_feats,
        primary_batch_size=primary_bs,
        min_argmax_match=float(ccfg.get("final_batch_parity_min_match", 0.99)),
        max_success_diff_pp=float(ccfg.get("final_batch_parity_max_success_diff_pp", 0.5)),
        diagnostic_cross_batch_size=int(diag_cross_bs) if diag_cross_bs is not None else None,
        preds_primary_override=preds_a0,
        progress_label="val_final_parity",
        primary_decoder=primary_decoder,
    )
    (run_dir / "batch_parity_val_final.json").write_text(
        json.dumps(final_batch_parity, indent=2), encoding="utf-8"
    )

    # 3. Control 3 counterfactuals (purely from saved predictions + labels)
    goal_swap = compute_goal_swap_counterfactual(dec_a0, val_labels, n_resamples=n_boot, seed=stats_seed)
    dir_swap = compute_direction_swap_counterfactual(dec_a0, val_labels, n_resamples=n_boot, seed=stats_seed)
    video_spec = compute_video_permutation_specificity(
        dec_a0, val_labels, n_permutations=n_perm, n_bootstrap=n_boot, seed=stats_seed
    )

    # 4. A0 template 1 robustness control + symmetric A1a / A1b / A1c unseen paraphrase conditions
    token_lengths = inspect_paraphrase_token_lengths(b2_cfg, model.tokenizer)
    extra_prompt_evals: dict[str, Any] = {}

    preds_t1, _ = predict_b2_decisions(
        model,
        b2_cfg,
        val_labels,
        val_feats,
        prompt_mode="train",
        template_idx=1,
        batch_size=primary_bs,
        progress_label="val_A0_t1",
    )
    dec_t1 = decode_prediction_records(preds_t1, val_labels, primary_decoder)
    tm_t1 = summarize_b2_predictions(dec_t1, val_labels)
    gs_t1 = compute_goal_swap_counterfactual(dec_t1, val_labels, n_resamples=n_boot, seed=stats_seed)
    boot_t1 = compute_paired_bootstrap(
        tm_t1["per_root_success"], task_metrics["per_root_success"], n_resamples=n_boot, seed=stats_seed
    )
    extra_prompt_evals["A0_train_t1"] = {
        "overall_success": tm_t1["overall_success"],
        "both_goals_disjoint_success": tm_t1["both_goals_disjoint_success"],
        "adjacent_action_pair_acc": tm_t1["adjacent_action_pair_acc"],
        "goal_swap_advantage_pp": gs_t1["goal_swap_advantage_pp"],
        "delta_vs_A0_t0_bootstrap": boot_t1,
        "decoders": _light_decoder_metrics(preds_t1, val_labels, n_boot=n_boot, seed=stats_seed),
    }
    _write_jsonl(run_dir / "predictions_A0_train_t1.jsonl", preds_t1)

    for cname in [*list_paraphrase_conditions(b2_cfg), *list_compositional_conditions(b2_cfg)]:
        preds_c, _ = predict_b2_decisions(
            model,
            b2_cfg,
            val_labels,
            val_feats,
            prompt_mode=cname,
            template_idx=0,
            batch_size=primary_bs,
            progress_label=f"val_{cname}",
        )
        dec_c = decode_prediction_records(preds_c, val_labels, primary_decoder)
        tm_c = summarize_b2_predictions(dec_c, val_labels)
        gs_c = compute_goal_swap_counterfactual(dec_c, val_labels, n_resamples=n_boot, seed=stats_seed)
        boot_c = compute_paired_bootstrap(
            tm_c["per_root_success"], task_metrics["per_root_success"], n_resamples=n_boot, seed=stats_seed
        )
        extra_prompt_evals[cname] = {
            "overall_success": tm_c["overall_success"],
            "both_goals_disjoint_success": tm_c["both_goals_disjoint_success"],
            "adjacent_action_pair_acc": tm_c["adjacent_action_pair_acc"],
            "mean_abs_error_to_nearest_success_mm": tm_c["mean_abs_error_to_nearest_success_mm"],
            "goal_swap_advantage_pp": gs_c["goal_swap_advantage_pp"],
            "goal_swap_ci95_low_pp": gs_c["ci95_low_pp"],
            "delta_vs_A0_t0_bootstrap": boot_c,
            "decoders": _light_decoder_metrics(preds_c, val_labels, n_boot=n_boot, seed=stats_seed),
        }
        _write_jsonl(run_dir / f"predictions_{cname}.jsonl", preds_c)

    # 4b. Post-hoc decoder comparison (argmax vs softmax-expectation vs continuous regression) + shortcut control
    decoder_variants = summarize_decoder_variants(
        preds_a0, val_labels, n_boot=n_boot, n_perm=n_perm, seed=stats_seed, include_video_spec=True
    )
    fixed_shift_control = compute_fixed_shift_control(preds_a0, val_labels, seed=stats_seed)

    # 5. Dual-stream text preservation check (untouched frozen Qwen lm_head)
    text_preservation: dict[str, Any] = {}
    reg_qs = list(b2_cfg.get("prompts", {}).get("language_regression_questions", []))
    if reg_qs and baseline_text_logits is not None:
        cur_logits = model.forward_text_logits(reg_qs).detach().float().cpu()
        base_logits = baseline_text_logits.detach().float().cpu()
        max_text_diff = float((cur_logits - base_logits).abs().max().item())
        text_preservation["max_abs_logit_diff"] = max_text_diff
        text_preservation["zero_drift"] = max_text_diff == 0.0
    if baseline_frozen_digest is not None:
        cur_digest = model.compute_frozen_llm_weight_digest()
        text_preservation["frozen_llm_digest_unchanged"] = cur_digest == baseline_frozen_digest
        text_preservation["frozen_llm_weight_digest"] = cur_digest

    # 5b. Free ~1-min Motor-LoRA ON vs OFF ablation on all 800 val decisions (Astra B2.2 §5)
    motor_lora_ablation: dict[str, Any] | None = None
    if getattr(model, "has_motor_lora", False):
        preds_off, timing_off = predict_b2_decisions(
            model,
            b2_cfg,
            val_labels,
            val_feats,
            prompt_mode="train",
            template_idx=0,
            batch_size=primary_bs,
            adapter_enabled=False,
            progress_label="val_A0_t0_adapter_off",
        )
        dec_off = decode_prediction_records(preds_off, val_labels, primary_decoder)
        tm_off = summarize_b2_predictions(dec_off, val_labels)
        gs_off = compute_goal_swap_counterfactual(dec_off, val_labels, n_resamples=n_boot, seed=stats_seed)
        ds_off = compute_direction_swap_counterfactual(dec_off, val_labels, n_resamples=n_boot, seed=stats_seed)
        vs_off = compute_video_permutation_specificity(
            dec_off, val_labels, n_permutations=n_perm, n_bootstrap=n_boot, seed=stats_seed
        )
        boot_on_vs_off = compute_paired_bootstrap(
            task_metrics["per_root_success"], tm_off["per_root_success"], n_resamples=n_boot, seed=stats_seed
        )
        cmp_on_off = compare_prediction_batches(dec_a0, dec_off, min_argmax_match=0.0, max_success_diff_pp=100.0)
        _write_jsonl(run_dir / "predictions_val_adapter_off.jsonl", preds_off)
        decoder_variants_adapter_off = summarize_decoder_variants(
            preds_off, val_labels, n_boot=n_boot, n_perm=n_perm, seed=stats_seed, include_video_spec=True
        )
        motor_lora_ablation = {
            "timing_adapter_off": timing_off,
            "adapter_on_task_success": task_metrics["overall_success"],
            "adapter_off_task_success": tm_off["overall_success"],
            "adapter_on_both_goals_disjoint": task_metrics["both_goals_disjoint_success"],
            "adapter_off_both_goals_disjoint": tm_off["both_goals_disjoint_success"],
            "adapter_on_goal_swap_pp": goal_swap["goal_swap_advantage_pp"],
            "adapter_off_goal_swap_pp": gs_off["goal_swap_advantage_pp"],
            "adapter_off_direction_swap_pp": ds_off["dir_swap_advantage_pp"],
            "adapter_off_video_specificity_pp": vs_off["video_specificity_advantage_pp"],
            "paired_bootstrap_on_minus_off": boot_on_vs_off,
            "argmax_match_on_vs_off": cmp_on_off["argmax_match_rate"],
            "max_logit_diff_on_vs_off": cmp_on_off["max_logit_diff"],
            "decoder_variants_adapter_off": decoder_variants_adapter_off,
        }

    semantic_transfer_verdict = evaluate_semantic_transfer_criteria(
        task_metrics["overall_success"], extra_prompt_evals, b2_cfg
    )

    # 6. Paired bootstraps vs B1 & baseline references when supplied (P1: fail loudly on root-set mismatch!)
    ref_bootstraps: dict[str, Any] = {}
    if reference_per_root_maps:
        actual_roots = set(task_metrics["per_root_success"].keys())
        for ref_name, ref_map in sorted(reference_per_root_maps.items()):
            ref_roots = set(ref_map.keys())
            if ref_roots != actual_roots:
                raise ValueError(
                    f"Reference '{ref_name}' root set mismatch: ref has {len(ref_roots)} roots, "
                    f"actual val has {len(actual_roots)} roots "
                    f"(missing={sorted(actual_roots - ref_roots)[:3]}, extra={sorted(ref_roots - actual_roots)[:3]})."
                )
            ref_bootstraps[ref_name] = compute_paired_bootstrap(
                task_metrics["per_root_success"],
                ref_map,
                n_resamples=n_boot,
                seed=stats_seed,
            )

    # 7. Exhaustive GO/NO-GO decision (wires text_preservation & executed optimizer updates!)
    gate_verdict = evaluate_gate_b2_criteria(
        task_metrics=task_metrics,
        final_batch_parity=final_batch_parity,
        goal_swap=goal_swap,
        video_specificity=video_spec,
        train_sub_task_success=train_sub_task_success,
        data_integrity_ok=data_integrity_ok,
        b2_cfg=b2_cfg,
        text_preservation=text_preservation,
        updates_executed=updates_executed,
        planned_total_updates=planned_total_updates,
        require_text_preservation=require_text_preservation,
    )

    report = {
        "split": "val",
        "variant": str(model.variant),
        "primary_decoder": primary_decoder,
        "eval_precision_mode": OFFICIAL_EVAL_PRECISION_MODE,
        "llm_attention_implementation": inspect_llm_attention_implementation(model),
        "val_action_success_matrix_sha256": val_matrix_sha,
        "timing_primary_A0_t0": timing_a0,
        "task_metrics": task_metrics,
        "final_batch_parity": final_batch_parity,
        "counterfactuals": {
            "goal_swap": goal_swap,
            "direction_swap": dir_swap,
            "video_permutation_specificity": video_spec,
        },
        "prompt_token_lengths": token_lengths,
        "extra_prompt_evals": extra_prompt_evals,
        "decoder_variants": decoder_variants,
        "fixed_shift_control": fixed_shift_control,
        "semantic_transfer_verdict": semantic_transfer_verdict,
        "motor_lora_ablation": motor_lora_ablation,
        "text_preservation": text_preservation,
        "reference_bootstraps": ref_bootstraps,
        "gate_b2_verdict": gate_verdict,
        "verdicts": split_motor_and_semantic_verdicts(gate_verdict, semantic_transfer_verdict),
        "predictions_path": str(pred_path),
    }
    (run_dir / "gate_b2_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
