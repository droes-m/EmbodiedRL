"""Gate B1 frozen V-JEPA 2.1 information probes and non-Qwen baselines (Section 4 Control #3).

Answers the critical Week 2 scientific question BEFORE training Qwen3-4B:
  - Does frozen V-JEPA 2.1 ViT-L/16 preserve direction, speed, and rotation over the 70 ms window?
  - How much does full 8-frame history outperform the repeated-last-frame single-image control?
  - What MuJoCo task success does a lightweight probe / MLP on the exact same frozen V-JEPA cache
    achieve WITHOUT Qwen3-4B?
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from embodied_rl.b1.dataset import get_dataset_dir
from embodied_rl.b1.vision import VALID_CLIP_MODES, load_split_manifest, load_vision_cache, resolve_vision_cache_dir


def compute_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_t = np.asarray(y_true, dtype=bool).ravel()
    y_p = np.asarray(y_pred, dtype=bool).ravel()
    pos = y_t
    neg = ~y_t
    if not np.any(pos) or not np.any(neg):
        return float("nan")
    tpr = float(np.mean(y_p[pos]))
    tnr = float(np.mean(~y_p[neg]))
    return 0.5 * (tpr + tnr)


def compute_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Dependency-free exact Average Precision (AUPRC) in [0, 1] with order-invariant tie grouping.

    Groups tied scores together (matching `sklearn.metrics.average_precision_score`) so BF16 ties
    never depend on input array ordering: e.g. `compute_auprc([1, 0], [0.0, 0.0]) == 0.5` and
    `compute_auprc([0, 1], [0.0, 0.0]) == 0.5`.
    """
    y_t = np.asarray(y_true, dtype=np.int64).ravel()
    y_s = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int((y_t == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_s, kind="mergesort")
    y_sorted = y_t[order]
    s_sorted = y_s[order]

    # Group distinct descending score thresholds (exact sklearn definition: sum_k (R_k - R_{k-1}) * P_k)
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted == 1)[threshold_idxs].astype(np.float64)
    totals = (threshold_idxs + 1).astype(np.float64)
    precisions = tps / totals
    recalls = tps / float(n_pos)
    prev_recalls = np.r_[0.0, recalls[:-1]]
    return float(np.sum((recalls - prev_recalls) * precisions))


def summarize_vjepa_spatial_3x3(feat_4d: np.ndarray) -> np.ndarray:
    """Spatially preserved 3x3 pooled V-JEPA representation (`T x 3 x 3 x D` -> pooled & projected stats).

    Unlike `summarize_vjepa_clip_feature` (4D global/top-bottom vectors), pools the 6x6 spatial grid to
    a 3x3 grid per temporal step (2x2 average pooling) and keeps both the final 3x3 grid and temporal
    delta (last - first) across all 9 spatial cells -> `(18, D_v)` compressed via cell-wise stats +
    per-cell projection for stronger non-Qwen V-JEPA MLP baselines.
    """
    f = feat_4d.astype(np.float32)  # (T, 6, 6, D)
    t_len, gh, gw, d_v = f.shape
    bh, bw = max(1, gh // 3), max(1, gw // 3)
    h_use, w_use = bh * 3, bw * 3
    f_crop = f[:, :h_use, :w_use, :]
    grid = f_crop.reshape(t_len, 3, bh, 3, bw, d_v).mean(axis=(2, 4))  # (T, 3, 3, D)
    g_last = grid[-1]  # (3, 3, D)
    g_delta = grid[-1] - grid[0]  # (3, 3, D)
    return np.concatenate([g_last.reshape(9, d_v), g_delta.reshape(9, d_v)], axis=0)  # (18, D)


def summarize_vjepa_clip_feature(feat_4d: np.ndarray) -> np.ndarray:
    """Compact motion-aware summary of a `(T=4, g, g, D_v)` V-JEPA feature tensor for linear/MLP probes.

    Concatenates `[global_last, global_delta, top_bottom_diff_last, top_bottom_diff_delta]` -> `(4 * D_v,)` float32:
      - `global_last`: mean over spatial grid at last temporal tubelet (`t = -1`).
      - `global_delta`: mean(last) - mean(first) temporal motion vector.
      - `top_bottom_diff_last`: mean(upper half) - mean(lower half) at `t = -1` (vertical position!).
      - `top_bottom_diff_delta`: vertical spatial gradient shift from `t = 0` to `t = -1` (vertical velocity!).
    """
    f = feat_4d.astype(np.float32)  # (T, H, W, D)
    t_len, gh, _gw, _d = f.shape
    mid = max(1, gh // 2)
    g_first = f[0].mean(axis=(0, 1))
    g_last = f[-1].mean(axis=(0, 1))
    g_delta = g_last - g_first

    tb_first = f[0, :mid].mean(axis=(0, 1)) - f[0, mid:].mean(axis=(0, 1))
    tb_last = f[-1, :mid].mean(axis=(0, 1)) - f[-1, mid:].mean(axis=(0, 1))
    tb_delta = tb_last - tb_first
    return np.concatenate([g_last, g_delta, tb_last, tb_delta], axis=0)


def _normalize_features(
    Xtr: np.ndarray,
    *X_others: np.ndarray,
    standardize_per_feature: bool = True,
) -> tuple[np.ndarray, ...]:
    """Normalize feature matrices without leakage; uses global RMS for high-D spatial token grids."""
    mu = Xtr.mean(axis=0, keepdims=True)
    Xtr_c = Xtr - mu
    if standardize_per_feature:
        scale = np.maximum(Xtr.std(axis=0, keepdims=True), 1e-6)
    else:
        scale = max(float(np.sqrt(np.mean(Xtr_c * Xtr_c))), 1e-6)
    out = [Xtr_c / scale]
    for Xo in X_others:
        out.append((Xo - mu) / scale)
    return tuple(out)


def _dual_ridge_binary_cv(
    X: np.ndarray,
    y: np.ndarray,
    root_ids: list[str],
    *,
    n_folds: int = 5,
    alphas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    standardize_per_feature: bool = True,
) -> dict[str, Any]:
    """Fast dimension-normalized dual Ridge binary classifier (`N << D` safe!) with root-grouped CV."""
    uniq_roots = sorted(set(root_ids))
    root_to_fold = {rid: idx % n_folds for idx, rid in enumerate(uniq_roots)}
    folds = np.asarray([root_to_fold[rid] for rid in root_ids], dtype=np.int64)
    y_bin = np.asarray(y, dtype=bool)
    y_pm = np.where(y_bin, 1.0, -1.0)
    preds = np.zeros(len(y_bin), dtype=np.float64)
    evaluated = np.zeros(len(y_bin), dtype=bool)
    inv_d = 1.0 / max(float(X.shape[1]), 1.0)

    for fold in range(n_folds):
        tr = folds != fold
        va = folds == fold
        if int(tr.sum()) < 6 or int(va.sum()) == 0:
            continue
        if len(np.unique(y_bin[tr])) < 2:
            continue

        Xtr_n, Xva_n = _normalize_features(
            X[tr].astype(np.float64),
            X[va].astype(np.float64),
            standardize_per_feature=standardize_per_feature,
        )

        # Dimension-normalized dual kernel K = (Xtr Xtr^T) / D -> diag(K) ~ 1.0 for ANY D (32..147456)!
        K = (Xtr_n @ Xtr_n.T) * inv_d
        Kva = (Xva_n @ Xtr_n.T) * inv_d
        n_tr = K.shape[0]
        eye = np.eye(n_tr, dtype=np.float64)
        ytr = y_pm[tr]

        # Select alpha via exact closed-form Leave-One-Out (LOO) score on training Gram matrix
        best_alpha = alphas[0]
        best_loo = -1.0
        for alpha in alphas:
            inv_mat = np.linalg.inv(K + alpha * eye)
            dual_w = inv_mat @ ytr
            loo_pred = ytr - dual_w / np.maximum(np.diag(inv_mat), 1e-12)
            bacc = compute_balanced_accuracy(y_bin[tr], loo_pred > 0.0)
            if not math.isnan(bacc) and bacc > best_loo:
                best_loo = bacc
                best_alpha = alpha

        dual_w = np.linalg.solve(K + best_alpha * eye, ytr)
        preds[va] = Kva @ dual_w
        evaluated[va] = True

    if not np.any(evaluated):
        return {"balanced_accuracy": None, "n": 0}
    bacc = compute_balanced_accuracy(y_bin[evaluated], preds[evaluated] > 0.0)
    return {
        "balanced_accuracy": round(float(bacc), 4) if not math.isnan(bacc) else None,
        "n": int(evaluated.sum()),
        "positive_rate": round(float(np.mean(y_bin[evaluated])), 4),
    }


def _dual_ridge_action_probe_cv(
    feats_vec: dict[str, np.ndarray],
    labels_lat: list[dict[str, Any]],
    *,
    n_goals: int = 2,
    n_folds: int = 5,
    alphas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    standardize_per_feature: bool = True,
) -> dict[str, Any]:
    """Fast non-Qwen dimension-normalized Ridge action-offset regressor on frozen V-JEPA features via root-grouped CV."""
    root_ids = sorted({r["root_id"] for r in labels_lat})
    root_to_fold = {rid: idx % n_folds for idx, rid in enumerate(root_ids)}
    offsets_arr = np.asarray(labels_lat[0]["action_offsets_mm"], dtype=np.float64) if labels_lat else np.zeros(0)

    all_ok: list[float] = []
    goal_ok: list[list[float]] = [[] for _ in range(n_goals)]
    pair_both: dict[tuple[str, int], list[bool]] = {}

    for g_idx in range(n_goals):
        X_list, y_list, f_list, recs_g = [], [], [], []
        for rec in labels_lat:
            hid = rec["history_id"]
            if hid not in feats_vec:
                continue
            succ_vec = np.asarray(rec["action_success"][g_idx], dtype=bool)
            wins = offsets_arr[succ_vec]
            X_list.append(feats_vec[hid])
            y_list.append(float(wins.mean()) if wins.size > 0 else float("nan"))
            f_list.append(root_to_fold[rec["root_id"]])
            recs_g.append((rec, succ_vec))
        if not X_list:
            continue
        X = np.stack(X_list, axis=0).astype(np.float64)
        y = np.asarray(y_list, dtype=np.float64)
        folds = np.asarray(f_list, dtype=np.int64)
        inv_d = 1.0 / max(float(X.shape[1]), 1.0)

        for fold in range(n_folds):
            tr = (folds != fold) & np.isfinite(y)
            va = np.nonzero(folds == fold)[0]
            if int(tr.sum()) < 6 or va.size == 0:
                continue
            Xtr, Xva = _normalize_features(
                X[tr],
                X[va],
                standardize_per_feature=standardize_per_feature,
            )
            ytr = y[tr]
            y_mean = float(ytr.mean())
            ytr_c = ytr - y_mean

            K = (Xtr @ Xtr.T) * inv_d
            Kva = (Xva @ Xtr.T) * inv_d
            eye = np.eye(K.shape[0], dtype=np.float64)
            best_alpha = alphas[0]
            best_mse = float("inf")
            for alpha in alphas:
                inv_m = np.linalg.inv(K + alpha * eye)
                dw = inv_m @ ytr_c
                loo_err = dw / np.maximum(np.diag(inv_m), 1e-12)
                mse = float(np.mean(loo_err * loo_err))
                if mse < best_mse:
                    best_mse = mse
                    best_alpha = alpha
            dw = np.linalg.solve(K + best_alpha * eye, ytr_c)
            preds = y_mean + Kva @ dw

            for li, gi in enumerate(va):
                chosen_a = int(np.argmin(np.abs(offsets_arr - float(preds[li]))))
                rec, succ_vec = recs_g[int(gi)]
                ok = bool(succ_vec[chosen_a])
                all_ok.append(1.0 if ok else 0.0)
                goal_ok[g_idx].append(1.0 if ok else 0.0)
                pair_both.setdefault((rec["root_id"], g_idx), []).append(ok)

    n_both = sum(1 for v in pair_both.values() if len(v) == 2 and all(v))
    n_pairs = sum(1 for v in pair_both.values() if len(v) == 2)
    return {
        "overall_success": round(float(np.mean(all_ok)), 4) if all_ok else None,
        "success_by_goal": [round(float(np.mean(gs)), 4) if gs else None for gs in goal_ok],
        "both_directions_success": round(n_both / max(n_pairs, 1), 4) if n_pairs else None,
        "n_evaluated": len(all_ok),
    }


def evaluate_vjepa_mlp_action_probe_torch(
    feats_vec: dict[str, np.ndarray],
    labels_lat: list[dict[str, Any]],
    *,
    n_goals: int = 2,
    n_folds: int = 5,
    epochs: int = 40,
    seed: int = 101,
) -> dict[str, Any]:
    """Control #3 (Without Qwen): Small PyTorch MLP scoring `(vjepa_summary, offset_norm, goal_onehot)` -> P(success).

    Evaluates all 49 candidate actions per (history, goal) and reports actual MuJoCo task success & AUPRC.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    root_ids = sorted({r["root_id"] for r in labels_lat})
    root_to_fold = {rid: idx % n_folds for idx, rid in enumerate(root_ids)}
    offsets_arr = np.asarray(labels_lat[0]["action_offsets_mm"], dtype=np.float32)
    offsets_norm = offsets_arr / 144.0  # [-1, 1]
    n_act = len(offsets_arr)

    valid_recs = [r for r in labels_lat if r["history_id"] in feats_vec]
    if not valid_recs:
        return {"overall_success": None, "auprc": None, "n_evaluated": 0}

    X_hist = np.stack([feats_vec[r["history_id"]] for r in valid_recs], axis=0).astype(np.float32)
    folds = np.asarray([root_to_fold[r["root_id"]] for r in valid_recs], dtype=np.int64)
    d_in = X_hist.shape[1]

    all_ok: list[float] = []
    goal_ok: list[list[float]] = [[] for _ in range(n_goals)]
    all_y_true: list[np.ndarray] = []
    all_y_score: list[np.ndarray] = []

    for fold in range(n_folds):
        tr_idx = np.nonzero(folds != fold)[0]
        va_idx = np.nonzero(folds == fold)[0]
        if tr_idx.size < 8 or va_idx.size == 0:
            continue

        mu = X_hist[tr_idx].mean(axis=0, keepdims=True)
        sd = np.maximum(X_hist[tr_idx].std(axis=0, keepdims=True), 1e-6)
        Xtr_h = torch.from_numpy((X_hist[tr_idx] - mu) / sd).to(device)
        Xva_h = torch.from_numpy((X_hist[va_idx] - mu) / sd).to(device)

        # Build full (N_hist * n_goals * n_act) binary supervision tensor on device
        y_tr = np.zeros((tr_idx.size, n_goals, n_act), dtype=np.float32)
        for li, gi in enumerate(tr_idx):
            for g in range(n_goals):
                y_tr[li, g] = np.asarray(valid_recs[int(gi)]["action_success"][g], dtype=np.float32)
        y_tr_t = torch.from_numpy(y_tr).to(device)

        # Compact MLP head: Linear(d_in -> 256) + GELU + Linear(256 -> n_goals * n_act)
        # Mathematically equivalent to scoring every (offset, goal) pair from the same frozen visual feature!
        model = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, n_goals * n_act),
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        pos_w = torch.tensor([float((y_tr == 0).sum()) / max(float((y_tr == 1).sum()), 1.0)], device=device)

        model.train()
        for _ in range(epochs):
            logits = model(Xtr_h).view(-1, n_goals, n_act)
            loss = F.binary_cross_entropy_with_logits(logits, y_tr_t, pos_weight=pos_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        model.eval()
        with torch.inference_mode():
            va_logits = model(Xva_h).view(-1, n_goals, n_act).cpu().numpy()

        for li, gi in enumerate(va_idx):
            rec = valid_recs[int(gi)]
            for g in range(n_goals):
                succ_vec = np.asarray(rec["action_success"][g], dtype=bool)
                scores = va_logits[li, g]
                chosen_a = int(np.argmax(scores))
                ok = 1.0 if succ_vec[chosen_a] else 0.0
                all_ok.append(ok)
                goal_ok[g].append(ok)
                all_y_true.append(succ_vec.astype(np.int64))
                all_y_score.append(scores.astype(np.float64))

    y_t_all = np.concatenate(all_y_true) if all_y_true else np.zeros(0, dtype=np.int64)
    y_s_all = np.concatenate(all_y_score) if all_y_score else np.zeros(0, dtype=np.float64)
    auprc = compute_auprc(y_t_all, y_s_all)
    return {
        "overall_success": round(float(np.mean(all_ok)), 4) if all_ok else None,
        "success_by_goal": [round(float(np.mean(gs)), 4) if gs else None for gs in goal_ok],
        "auprc": round(float(auprc), 4) if not math.isnan(auprc) else None,
        "n_evaluated": len(all_ok),
    }


def flatten_vjepa_tokens(feat_4d: np.ndarray) -> np.ndarray:
    """Preserve the FULL `(T=4, g=6, g=6, D_v)` spatial-temporal token grid as a unit-normalized 1D vector."""
    flat = feat_4d.astype(np.float32).ravel()
    norm = float(np.linalg.norm(flat))
    return flat / max(norm, 1e-6)


def _dual_ridge_cross_eval_flip(
    X_full: np.ndarray,
    X_rev: np.ndarray,
    y_up: np.ndarray,
    root_ids: list[str],
    *,
    n_folds: int = 5,
    alpha: float = 0.1,
    standardize_per_feature: bool = True,
) -> dict[str, Any]:
    """Train direction probe on `full` clips, evaluate on `reverse_frames` clips to check if predicted sign flips."""
    uniq_roots = sorted(set(root_ids))
    root_to_fold = {rid: idx % n_folds for idx, rid in enumerate(uniq_roots)}
    folds = np.asarray([root_to_fold[rid] for rid in root_ids], dtype=np.int64)
    y_bin = np.asarray(y_up, dtype=bool)
    y_pm = np.where(y_bin, 1.0, -1.0)
    pred_full = np.zeros(len(y_bin), dtype=np.float64)
    pred_rev = np.zeros(len(y_bin), dtype=np.float64)
    eval_mask = np.zeros(len(y_bin), dtype=bool)
    inv_d = 1.0 / max(float(X_full.shape[1]), 1.0)

    for fold in range(n_folds):
        tr = folds != fold
        va = folds == fold
        if int(tr.sum()) < 6 or int(va.sum()) == 0 or len(np.unique(y_bin[tr])) < 2:
            continue
        Xtr_n, Xva_f, Xva_r = _normalize_features(
            X_full[tr].astype(np.float64),
            X_full[va].astype(np.float64),
            X_rev[va].astype(np.float64),
            standardize_per_feature=standardize_per_feature,
        )
        K = (Xtr_n @ Xtr_n.T) * inv_d
        dw = np.linalg.solve(K + alpha * np.eye(K.shape[0]), y_pm[tr])
        pred_full[va] = ((Xva_f @ Xtr_n.T) * inv_d) @ dw
        pred_rev[va] = ((Xva_r @ Xtr_n.T) * inv_d) @ dw
        eval_mask[va] = True

    if not np.any(eval_mask):
        return {"flip_rate": None, "reversed_matches_inverted_label_acc": None, "n": 0}
    pf = pred_full[eval_mask] > 0.0
    pr = pred_rev[eval_mask] > 0.0
    yb = y_bin[eval_mask]
    return {
        "flip_rate": round(float(np.mean(pf != pr)), 4),
        "reversed_matches_inverted_label_acc": round(float(compute_balanced_accuracy(~yb, pr)), 4),
        "n": int(eval_mask.sum()),
    }


def evaluate_vjepa_feature_probes(
    feats_4d: dict[str, np.ndarray],
    labels: list[dict[str, Any]],
    *,
    n_goals: int = 2,
    run_torch_mlp: bool = True,
) -> dict[str, Any]:
    """Run observation + action probes on BOTH compact summary AND full 144-token spatial representations."""
    feats_vec = {hid: summarize_vjepa_clip_feature(arr) for hid, arr in feats_4d.items()}
    feats_full = {hid: flatten_vjepa_tokens(arr) for hid, arr in feats_4d.items()}

    labels_lat = [r for r in labels if r["pair_kind"] == "lateral" and r["history_id"] in feats_vec]
    labels_all = [r for r in labels if r["history_id"] in feats_vec]

    # 1) Direction (`moving_up`) on lateral pairs (compact summary + full 144 tokens)
    X_dir = np.stack([feats_vec[r["history_id"]] for r in labels_lat], axis=0)
    X_dir_full = np.stack([feats_full[r["history_id"]] for r in labels_lat], axis=0)
    y_dir = np.asarray([bool(r["obs_labels"]["moving_up"]) for r in labels_lat], dtype=bool)
    r_dir = [r["root_id"] for r in labels_lat]
    res_dir = _dual_ridge_binary_cv(X_dir, y_dir, r_dir)
    res_dir_full = _dual_ridge_binary_cv(X_dir_full, y_dir, r_dir, standardize_per_feature=False)

    # 2) Speed (`fast_speed`: |vy| > 0.22 m/s)
    y_spd = np.asarray([bool(r["obs_labels"]["fast_speed"]) for r in labels_lat], dtype=bool)
    res_spd = _dual_ridge_binary_cv(X_dir, y_spd, r_dir)
    res_spd_full = _dual_ridge_binary_cv(X_dir_full, y_spd, r_dir, standardize_per_feature=False)

    # 3) Rotation (`rotating_cw`) ONLY on histories with non-None rotation label
    rot_recs = [r for r in labels_all if r["obs_labels"].get("rotating_cw") is not None]
    if len(rot_recs) >= 10:
        X_rot = np.stack([feats_vec[r["history_id"]] for r in rot_recs], axis=0)
        X_rot_full = np.stack([feats_full[r["history_id"]] for r in rot_recs], axis=0)
        y_rot = np.asarray([bool(r["obs_labels"]["rotating_cw"]) for r in rot_recs], dtype=bool)
        r_rot = [r["root_id"] for r in rot_recs]
        res_rot = _dual_ridge_binary_cv(X_rot, y_rot, r_rot)
        res_rot_full = _dual_ridge_binary_cv(X_rot_full, y_rot, r_rot, standardize_per_feature=False)
    else:
        res_rot = {"balanced_accuracy": None, "n": len(rot_recs)}
        res_rot_full = {"balanced_accuracy": None, "n": len(rot_recs)}

    # 4) Action-outcome probes (Without Qwen!)
    res_act_ridge = _dual_ridge_action_probe_cv(feats_vec, labels_lat, n_goals=n_goals)
    res_act_ridge_full = _dual_ridge_action_probe_cv(
        feats_full, labels_lat, n_goals=n_goals, standardize_per_feature=False
    )
    res_act_mlp = None
    if run_torch_mlp:
        try:
            import torch  # noqa: F401

            res_act_mlp = evaluate_vjepa_mlp_action_probe_torch(feats_vec, labels_lat, n_goals=n_goals)
        except ImportError:
            res_act_mlp = None

    return {
        "n_lateral_histories": len(labels_lat),
        "obs_direction": res_dir,
        "obs_direction_full_tokens": res_dir_full,
        "obs_speed": res_spd,
        "obs_speed_full_tokens": res_spd_full,
        "obs_rotation": res_rot,
        "obs_rotation_full_tokens": res_rot_full,
        "action_ridge_probe": res_act_ridge,
        "action_ridge_probe_full_tokens": res_act_ridge_full,
        "action_mlp_probe": res_act_mlp,
    }


def run_vjepa_dev_probes(
    cfg: dict[str, Any],
    split_name: str,
    *,
    out_dir: Path | None = None,
    pool_grid: int | None = None,
    hub_revision: str | None = None,
    modes: tuple[str, ...] = VALID_CLIP_MODES,
) -> dict[str, Any]:
    """Compare frozen V-JEPA 2.1 across all available temporal interventions (`full`, `repeat_last`, `repeat_first`, `shuffle_frames`, `reverse_frames`)."""
    ds_dir = get_dataset_dir(cfg, out_dir=out_dir)
    manifest = load_split_manifest(ds_dir, split_name)
    expected_hids = {str(r["history_id"]) for r in manifest}
    labels_path = ds_dir / "splits" / split_name / "labels.jsonl"
    labels = [json.loads(ln) for ln in labels_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_goals = len(cfg["goals"])

    by_mode: dict[str, Any] = {}
    feats_by_mode: dict[str, dict[str, np.ndarray]] = {}
    meta_full: dict[str, Any] | None = None

    for mode in modes:
        cdir = resolve_vision_cache_dir(
            cfg,
            split_name,
            out_dir=out_dir,
            clip_mode=mode,
            pool_grid=pool_grid,
            hub_revision=hub_revision,
        )
        if not (cdir / "index.json").exists():
            if mode == "full":
                raise FileNotFoundError(f"Required 'full' vision cache not found at {cdir}")
            continue
        feats_m, meta_m = load_vision_cache(cdir, verify_checksums=True, expected_history_ids=expected_hids)
        if mode == "full":
            meta_full = meta_m
        feats_by_mode[mode] = feats_m
        # Run full PyTorch MLP action probe on `full` (and fast dual-Ridge probes on all modes)
        by_mode[mode] = evaluate_vjepa_feature_probes(
            feats_m, labels, n_goals=n_goals, run_torch_mlp=(mode == "full")
        )

    assert meta_full is not None
    # Cross-mode temporal reversal check: train on `full`, test on `reverse_frames`
    time_reversal_flip = None
    if "full" in feats_by_mode and "reverse_frames" in feats_by_mode:
        lat_recs = [r for r in labels if r["pair_kind"] == "lateral" and r["history_id"] in feats_by_mode["full"]]
        Xf_sum = np.stack([summarize_vjepa_clip_feature(feats_by_mode["full"][r["history_id"]]) for r in lat_recs])
        Xr_sum = np.stack(
            [summarize_vjepa_clip_feature(feats_by_mode["reverse_frames"][r["history_id"]]) for r in lat_recs]
        )
        Xf_tok = np.stack([flatten_vjepa_tokens(feats_by_mode["full"][r["history_id"]]) for r in lat_recs])
        Xr_tok = np.stack([flatten_vjepa_tokens(feats_by_mode["reverse_frames"][r["history_id"]]) for r in lat_recs])
        y_up = np.asarray([bool(r["obs_labels"]["moving_up"]) for r in lat_recs], dtype=bool)
        rids = [r["root_id"] for r in lat_recs]
        time_reversal_flip = {
            "summary_4d": _dual_ridge_cross_eval_flip(Xf_sum, Xr_sum, y_up, rids),
            "full_144_tokens": _dual_ridge_cross_eval_flip(
                Xf_tok, Xr_tok, y_up, rids, standardize_per_feature=False
            ),
        }

    def _gain(base_mode: str, key: str = "obs_direction") -> float | None:
        if "full" not in by_mode or base_mode not in by_mode:
            return None
        v_full = by_mode["full"][key]["balanced_accuracy"]
        v_base = by_mode[base_mode][key]["balanced_accuracy"]
        if v_full is None or v_base is None:
            return None
        return round(100.0 * (v_full - v_base), 2)

    out = {
        "dataset_dir": str(ds_dir),
        "split": split_name,
        "cache_key_full": meta_full["cache_key"],
        "checkpoint_sha256": meta_full.get("checkpoint_sha256", ""),
        "d_vis": meta_full["d_vis"],
        "n_visual_tokens": meta_full["n_visual_tokens"],
        "modes": by_mode,
        "full_clip": by_mode.get("full"),
        "repeat_last_frame": by_mode.get("repeat_last"),
        "direction_gain_over_repeat_last_pp": _gain("repeat_last"),
        "direction_gain_over_repeat_first_pp": _gain("repeat_first"),
        "direction_gain_over_repeat_first_full_tokens_pp": _gain("repeat_first", "obs_direction_full_tokens"),
        "time_reversal_flip_check": time_reversal_flip,
    }
    (ds_dir / f"vjepa_probe_{split_name}.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out
