"""Deterministic Gate B1 dataset generator, leakage auditor, and RGB-tracker baseline.

Implements Sections 2.2–2.4 and 4 of `docs/GATE_B1_IMPLEMENTATIEPLAN.md`:
  - Strict separation of historical RGB clips (`clips/*.npz`, zero labels) vs. ground-truth labels (`labels.jsonl`).
  - Byte-for-byte identical final frame (`t = 0 ms`) verified for every lateral and rotation pair.
  - Analytical no-history upper bound, oracle success, disjoint pair fraction, and goal-swap necessity.
  - Pure-RGB classical tracker baseline (orange-block segmentation -> centroid/velocity/orientation -> Ridge regression).
  - Cross-split zero-leakage assertions (`root_id`, `clip_hash`, `physics_hash`) + reverse-order determinism check.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import yaml

from embodied_rl.sim.intercept import (
    ACTION_OFFSETS_MM,
    DecisionState,
    InterceptSim,
    RENDERER_VERSION,
    ShapeSpec,
)


def load_b1_config(config_path: Path | str) -> dict[str, Any]:
    path = Path(config_path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid Gate B1 YAML config at {path}")
    return cfg


def compute_dataset_hash(cfg: dict[str, Any]) -> str:
    """Deterministic short hash covering physics, shapes, goals, actions, video, and sampling specs."""
    key_obj = {
        "version": cfg.get("version", "b1_v0.1"),
        "renderer_version": RENDERER_VERSION,
        "physics": cfg["physics"],
        "shapes": cfg["shapes"],
        "sampling": cfg["sampling"],
        "goals": cfg["goals"],
        "actions": cfg["actions"],
        "video": cfg["video"],
    }
    blob = json.dumps(key_obj, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def get_dataset_dir(cfg: dict[str, Any], *, out_dir: Path | None = None) -> Path:
    if out_dir is not None:
        return Path(out_dir)
    return Path(cfg.get("data_root", "data/b1")) / compute_dataset_hash(cfg)


def _shapes_from_cfg(cfg: dict[str, Any]) -> dict[str, ShapeSpec]:
    out: dict[str, ShapeSpec] = {}
    for name, sc in cfg["shapes"].items():
        out[name] = ShapeSpec(
            name=name,
            kind=str(sc["kind"]),
            length_m=float(sc.get("length_m", 0.076)),
            width_m=float(sc.get("width_m", 0.042)),
            radius_m=float(sc.get("radius_m", 0.030)),
        )
    return out


def _goals_from_cfg(cfg: dict[str, Any]) -> tuple[tuple[str, float, float], ...]:
    return tuple((str(g["name"]), float(g["center_y_m"]), float(g["half_width_m"])) for g in cfg["goals"])


def _offsets_from_cfg(cfg: dict[str, Any]) -> tuple[int, ...]:
    ac = cfg["actions"]
    return tuple(range(int(ac["min_offset_mm"]), int(ac["max_offset_mm"]) + 1, int(ac["step_mm"])))


def _sample_split_roots(cfg: dict[str, Any], split_name: str, *, max_pairs: int | None = None) -> list[dict[str, Any]]:
    """Deterministically generate root pair specifications for one split (follows Section 2.3 draw order)."""
    if split_name not in cfg["splits"]:
        raise ValueError(f"Unknown split '{split_name}'. Expected one of {list(cfg['splits'].keys())}.")
    sc = cfg["splits"][split_name]
    samp = cfg["sampling"]
    n_pairs = int(sc["n_pairs"]) if max_pairs is None else min(int(sc["n_pairs"]), int(max_pairs))
    shapes: list[str] = list(sc["shapes"])
    base_seed = int(sc["seed"])
    omega_cycle = list(samp.get("omega_signs_cycle", [-1, 1, 0, 0]))

    roots: list[dict[str, Any]] = []
    pairs_per_shape = [n_pairs // len(shapes) + (1 if idx < n_pairs % len(shapes) else 0) for idx in range(len(shapes))]
    global_idx = 0

    for s_idx, (shape_name, count) in enumerate(zip(shapes, pairs_per_shape, strict=True)):
        # Match Section 2.3: independent deterministic RNG stream per shape
        rng = np.random.default_rng(base_seed + s_idx * 1000)
        for i in range(count):
            vy_abs = float(rng.uniform(*samp["vy_abs_range_mps"]))
            damp_rate = float(rng.uniform(*samp["damp_rate_range_s"]))
            y = float(rng.uniform(*samp["y_range_m"]))
            theta = float(rng.uniform(*samp["theta_range_rad"]))
            omega_abs = float(rng.uniform(*samp["omega_abs_range_rps"]))
            omega_sign = int(omega_cycle[i % len(omega_cycle)])
            omega = float(omega_abs * omega_sign)

            root_id = f"{split_name}_lat_{global_idx:05d}"
            global_idx += 1
            roots.append(
                {
                    "root_id": root_id,
                    "split": split_name,
                    "pair_kind": "lateral",
                    "shape_name": shape_name,
                    "variants": [
                        (
                            "pos",
                            {
                                "x": 0.0,
                                "y": y,
                                "theta": theta,
                                "vx": 0.0,
                                "vy": +vy_abs,
                                "omega": omega,
                                "damp_rate": damp_rate,
                                "shape_name": shape_name,
                            },
                        ),
                        (
                            "neg",
                            {
                                "x": 0.0,
                                "y": y,
                                "theta": theta,
                                "vx": 0.0,
                                "vy": -vy_abs,
                                "omega": omega,
                                "damp_rate": damp_rate,
                                "shape_name": shape_name,
                            },
                        ),
                    ],
                }
            )

    # Optional rotation diagnostic pairs (opposite omega, shared lateral velocity)
    n_rot = int(sc.get("include_rotation_diag_pairs", 0))
    if max_pairs is not None:
        n_rot = min(n_rot, max(0, max_pairs // 4))
    if n_rot > 0:
        rot_rng = np.random.default_rng(base_seed + 90000)
        shape_name = shapes[0]
        for r_idx in range(n_rot):
            vy_abs = float(rot_rng.uniform(*samp["vy_abs_range_mps"]))
            vy_sign = 1.0 if (r_idx % 2 == 0) else -1.0
            damp_rate = float(rot_rng.uniform(*samp["damp_rate_range_s"]))
            y = float(rot_rng.uniform(*samp["y_range_m"]))
            theta = float(rot_rng.uniform(*samp["theta_range_rad"]))
            omega_abs = float(rot_rng.uniform(*samp["omega_abs_range_rps"]))
            root_id = f"{split_name}_rot_{r_idx:05d}"
            roots.append(
                {
                    "root_id": root_id,
                    "split": split_name,
                    "pair_kind": "rotation_diag",
                    "shape_name": shape_name,
                    "variants": [
                        (
                            "rot_pos",
                            {
                                "x": 0.0,
                                "y": y,
                                "theta": theta,
                                "vx": 0.0,
                                "vy": vy_sign * vy_abs,
                                "omega": +omega_abs,
                                "damp_rate": damp_rate,
                                "shape_name": shape_name,
                            },
                        ),
                        (
                            "rot_neg",
                            {
                                "x": 0.0,
                                "y": y,
                                "theta": theta,
                                "vx": 0.0,
                                "vy": vy_sign * vy_abs,
                                "omega": -omega_abs,
                                "damp_rate": damp_rate,
                                "shape_name": shape_name,
                            },
                        ),
                    ],
                }
            )

    return roots


def _clip_sha256(frames: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(frames).tobytes()).hexdigest()[:16]


def _worker_collect_chunk(payload: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """ProcessPool worker: collects a batch of roots of one shape, reusing one MuJoCo model & renderer."""
    cfg = payload["cfg"]
    roots: list[dict[str, Any]] = payload["roots"]
    shape_name: str = payload["shape_name"]
    clips_dir = Path(payload["clips_dir"])
    render: bool = bool(payload["render"])
    compress: bool = bool(payload["compress"])
    img_size: int = int(payload["img_size"])

    shapes = _shapes_from_cfg(cfg)
    shape = shapes[shape_name]
    goals = _goals_from_cfg(cfg)
    offsets = _offsets_from_cfg(cfg)
    history_times_ms = tuple(int(t) for t in cfg["video"]["history_times_ms"])
    cam_pos = tuple(float(v) for v in cfg["video"]["camera_pos"])
    cam_fovy = float(cfg["video"]["camera_fovy"])

    saver = np.savez_compressed if compress else np.savez
    results: list[tuple[dict[str, Any], dict[str, Any]]] = []

    with InterceptSim(
        shape,
        goals=goals,
        img_size=img_size,
        camera_pos=cam_pos,
        camera_fovy=cam_fovy,
        enable_renderer=render,
    ) as sim:
        for root in roots:
            pair_clips: dict[str, np.ndarray] = {}
            for variant, st_dict in root["variants"]:
                state = DecisionState(**st_dict)
                history_id = f"{root['root_id']}_{variant}"

                clip, hist_diag = sim.generate_history_clip(
                    state,
                    history_times_ms=history_times_ms,
                    render=render,
                )
                if render:
                    assert clip is not None
                    pair_clips[variant] = clip
                    clip_rel = f"clips/{history_id}.npz"
                    saver(
                        clips_dir / f"{history_id}.npz",
                        frames=clip,
                        times_ms=np.asarray(history_times_ms, dtype=np.int32),
                    )
                    clip_hash = _clip_sha256(clip)
                else:
                    clip_rel = ""
                    clip_hash = f"norender_{state.physics_hash()}"

                outcomes = sim.simulate_all_actions(state, offsets_mm=offsets)
                n_goals = len(goals)
                success_mat = [
                    [bool(o.success_by_goal[g_idx]) for o in outcomes]
                    for g_idx in range(n_goals)
                ]

                # Observation QA ground-truth labels in image coordinates:
                # +Y world = upward in image; +omega around +Z = CCW in image -> clockwise iff omega < 0!
                is_disk = shape.kind == "disk"
                obs_labels = {
                    "moving_up": bool(state.vy > 0.0),
                    "fast_speed": bool(abs(state.vy) > 0.22),
                    "rotating_cw": None if (is_disk or abs(state.omega) < 1e-6) else bool(state.omega < 0.0),
                }

                manifest_row = {
                    "root_id": root["root_id"],
                    "split": root["split"],
                    "pair_kind": root["pair_kind"],
                    "variant": variant,
                    "history_id": history_id,
                    "shape_name": shape_name,
                    "clip_file": clip_rel,
                    "clip_hash": clip_hash,
                    "physics_hash": state.physics_hash(),
                    "renderer_version": RENDERER_VERSION,
                    "img_size": img_size if render else 0,
                    "pose_err": round(float(hist_diag["pose_err"]), 8),
                    "vel_err": round(float(hist_diag["vel_err"]), 8),
                }
                label_row = {
                    "history_id": history_id,
                    "root_id": root["root_id"],
                    "split": root["split"],
                    "pair_kind": root["pair_kind"],
                    "variant": variant,
                    "shape_name": shape_name,
                    "hidden_state": st_dict,
                    "obs_labels": obs_labels,
                    "action_offsets_mm": list(offsets),
                    "action_success": success_mat,
                    "action_crossed": [bool(o.crossed) for o in outcomes],
                    "action_cross_time_ms": [o.cross_time_ms for o in outcomes],
                    "action_cross_y_m": [o.cross_y_m for o in outcomes],
                }
                results.append((manifest_row, label_row))

            # Mandatory pair invariant: byte-for-byte identical t = 0 RGB frame & non-identical history clip!
            if render and len(pair_clips) == 2:
                c_vals = list(pair_clips.values())
                if not np.array_equal(c_vals[0][-1], c_vals[1][-1]):
                    max_diff = int(np.max(np.abs(c_vals[0][-1].astype(np.int16) - c_vals[1][-1].astype(np.int16))))
                    raise AssertionError(
                        f"Final t=0 RGB mismatch in pair {root['root_id']} (max pixel diff={max_diff})!"
                    )
                if np.array_equal(c_vals[0], c_vals[1]):
                    raise AssertionError(f"History clips are identical in pair {root['root_id']}!")

    return results


def collect_split(
    cfg: dict[str, Any],
    split_name: str,
    *,
    out_dir: Path | None = None,
    img_size: int | None = None,
    render: bool = True,
    compress: bool = True,
    workers: int = 0,
    max_pairs: int | None = None,
) -> dict[str, Any]:
    """Generate and save one Gate B1 split (`manifest.jsonl`, separate `labels.jsonl`, and `clips/*.npz`)."""
    ds_dir = get_dataset_dir(cfg, out_dir=out_dir)
    split_dir = ds_dir / "splits" / split_name
    clips_dir = split_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    # Persist immutable config snapshot alongside dataset
    snap_path = ds_dir / "config_snapshot.yaml"
    if not snap_path.exists():
        snap_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    eff_img_size = int(img_size if img_size is not None else cfg["video"]["img_size"])
    roots = _sample_split_roots(cfg, split_name, max_pairs=max_pairs)

    # Group roots by shape so each worker compiles only 1 MuJoCo model
    by_shape: dict[str, list[dict[str, Any]]] = {}
    for r in roots:
        by_shape.setdefault(r["shape_name"], []).append(r)

    n_workers = workers if workers > 0 else (1 if len(roots) <= 16 else min(6, os.cpu_count() or 4))
    chunk_payloads: list[dict[str, Any]] = []
    for shape_name, shape_roots in by_shape.items():
        chunk_sz = max(1, math.ceil(len(shape_roots) / max(n_workers, 1)))
        for s in range(0, len(shape_roots), chunk_sz):
            chunk_payloads.append(
                {
                    "cfg": cfg,
                    "roots": shape_roots[s : s + chunk_sz],
                    "shape_name": shape_name,
                    "clips_dir": str(clips_dir),
                    "render": render,
                    "compress": compress,
                    "img_size": eff_img_size,
                }
            )

    t0 = time.perf_counter()
    all_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    if n_workers <= 1 or len(chunk_payloads) <= 1:
        for pl in chunk_payloads:
            all_pairs.extend(_worker_collect_chunk(pl))
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(n_workers, len(chunk_payloads)), mp_context=mp_ctx) as pool:
            for res in pool.map(_worker_collect_chunk, chunk_payloads):
                all_pairs.extend(res)

    all_pairs.sort(key=lambda pair: pair[0]["history_id"])
    manifest_path = split_dir / "manifest.jsonl"
    labels_path = split_dir / "labels.jsonl"
    with manifest_path.open("w", encoding="utf-8") as mf, labels_path.open("w", encoding="utf-8") as lf:
        for m_row, l_row in all_pairs:
            mf.write(json.dumps(m_row) + "\n")
            lf.write(json.dumps(l_row) + "\n")

    elapsed = time.perf_counter() - t0
    summary = {
        "dataset_dir": str(ds_dir),
        "dataset_hash": compute_dataset_hash(cfg),
        "split": split_name,
        "n_roots": len(roots),
        "n_histories": len(all_pairs),
        "n_trajectories": len(all_pairs) * len(_offsets_from_cfg(cfg)),
        "img_size": eff_img_size if render else 0,
        "render": render,
        "compress": compress,
        "workers": n_workers,
        "elapsed_seconds": round(elapsed, 2),
    }
    (split_dir / "collect_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ── Pure-RGB Classical Tracker Baseline (Control 2 in Section 4) ─────────────

def _segment_orange_block(frame: np.ndarray) -> tuple[float, float, float, float, float]:
    """Segment orange block from pure RGB uint8 frame -> (cx, cy, cos2th, sin2th, area_frac)."""
    r = frame[:, :, 0].astype(np.int16)
    g = frame[:, :, 1].astype(np.int16)
    b = frame[:, :, 2].astype(np.int16)
    mask = (r > 150) & ((r - b) > 80) & ((r - g) > 25)
    ys, xs = np.nonzero(mask)
    h, w = frame.shape[:2]
    if xs.size < 8:
        return 0.5, 0.5, 1.0, 0.0, 0.0
    x_norm = xs.astype(np.float64) / float(w)
    y_norm = ys.astype(np.float64) / float(h)
    cx = float(x_norm.mean())
    cy = float(y_norm.mean())
    dx = x_norm - cx
    dy = y_norm - cy
    cxx = float(np.mean(dx * dx))
    cyy = float(np.mean(dy * dy))
    cxy = float(np.mean(dx * dy))
    # Principal axis angle in [0, pi) -> continuous double-angle representation (cos 2th, sin 2th)
    theta2 = math.atan2(2.0 * cxy, cxx - cyy)
    return cx, cy, math.cos(theta2), math.sin(theta2), float(xs.size) / float(h * w)


def extract_rgb_tracker_features(frames: np.ndarray) -> np.ndarray:
    """Extract pure-RGB kinematic features from an 8-frame history clip (zero simulator ground truth!).

    Returns 14D float64 vector:
      [cx_last, cy_last, vx_short, vy_short, vx_long, vy_long,
       ax_est, ay_est, cos2th_last, sin2th_last, d_cos2th, d_sin2th, omega_est, area_frac]
    """
    t_len = frames.shape[0]
    cx_l, cy_l, c2_l, s2_l, area_l = _segment_orange_block(frames[-1])
    if t_len == 1:
        return np.array(
            [cx_l, cy_l, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, c2_l, s2_l, 0.0, 0.0, 0.0, area_l],
            dtype=np.float64,
        )

    idx_prev = max(0, t_len - 2)  # -40 ms
    idx_mid = max(0, t_len - 4)  # -120 ms
    idx_old = 0  # -280 ms

    cx_p, cy_p, c2_p, s2_p, _ = _segment_orange_block(frames[idx_prev])
    cx_m, cy_m, c2_m, s2_m, _ = _segment_orange_block(frames[idx_mid])
    cx_o, cy_o, _c2_o, _s2_o, _ = _segment_orange_block(frames[idx_old])

    dt_short = max(1, (t_len - 1) - idx_prev)
    dt_long = max(1, (t_len - 1) - idx_old)
    dt_mid = max(1, (t_len - 1) - idx_mid)

    vx_short = (cx_l - cx_p) / dt_short
    vy_short = (cy_l - cy_p) / dt_short
    vx_long = (cx_l - cx_o) / dt_long
    vy_long = (cy_l - cy_o) / dt_long
    vx_mid = (cx_p - cx_m) / max(1, idx_prev - idx_mid)
    vy_mid = (cy_p - cy_m) / max(1, idx_prev - idx_mid)
    ax_est = vx_short - vx_mid
    ay_est = vy_short - vy_mid

    # Signed angle difference of principal axis (mod pi)
    ang_l = 0.5 * math.atan2(s2_l, c2_l)
    ang_m = 0.5 * math.atan2(s2_m, c2_m)
    d_ang = ((ang_l - ang_m + 0.5 * math.pi) % math.pi) - 0.5 * math.pi
    omega_est = d_ang / dt_mid

    return np.array(
        [
            cx_l,
            cy_l,
            vx_short,
            vy_short,
            vx_long,
            vy_long,
            ax_est,
            ay_est,
            c2_l,
            s2_l,
            c2_l - c2_p,
            s2_l - s2_p,
            omega_est,
            area_l,
        ],
        dtype=np.float64,
    )


def _evaluate_rgb_ridge_baseline(
    *,
    feats_by_hid: dict[str, np.ndarray],
    labels_lat: list[dict[str, Any]],
    offsets_mm: list[int],
    n_goals: int,
    n_folds: int = 5,
) -> dict[str, Any]:
    """Evaluate classical pure-RGB Ridge regression on mean winning offset via root-grouped CV."""
    root_ids = sorted({r["root_id"] for r in labels_lat})
    root_to_fold = {rid: idx % n_folds for idx, rid in enumerate(root_ids)}
    offsets_arr = np.asarray(offsets_mm, dtype=np.float64)

    # Build per-goal sample arrays
    all_success: list[float] = []
    goal_success: list[list[float]] = [[] for _ in range(n_goals)]
    pair_both_ok: dict[tuple[str, int], list[bool]] = {}

    for g_idx in range(n_goals):
        X_list, y_list, fold_list, rec_list = [], [], [], []
        for rec in labels_lat:
            hid = rec["history_id"]
            if hid not in feats_by_hid:
                continue
            X_list.append(feats_by_hid[hid])
            succ_vec = np.asarray(rec["action_success"][g_idx], dtype=bool)
            win_offsets = offsets_arr[succ_vec]
            y_target = float(win_offsets.mean()) if win_offsets.size > 0 else float("nan")
            y_list.append(y_target)
            fold_list.append(root_to_fold[rec["root_id"]])
            rec_list.append((rec, succ_vec))

        if not X_list:
            continue
        X = np.stack(X_list, axis=0)
        y = np.asarray(y_list, dtype=np.float64)
        folds = np.asarray(fold_list, dtype=np.int64)

        for fold in range(n_folds):
            tr_mask = (folds != fold) & np.isfinite(y)
            va_idx = np.nonzero(folds == fold)[0]
            if int(tr_mask.sum()) < 4 or va_idx.size == 0:
                continue
            mu = X[tr_mask].mean(axis=0)
            sd = np.maximum(X[tr_mask].std(axis=0), 1e-6)
            Xtr = np.hstack([(X[tr_mask] - mu) / sd, np.ones((int(tr_mask.sum()), 1))])
            Xva = np.hstack([(X[va_idx] - mu) / sd, np.ones((va_idx.size, 1))])
            reg = 1.0 * np.eye(Xtr.shape[1])
            reg[-1, -1] = 0.0
            w = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ y[tr_mask])
            preds = Xva @ w
            for local_i, global_i in enumerate(va_idx):
                pred_off = float(preds[local_i])
                chosen_a = int(np.argmin(np.abs(offsets_arr - pred_off)))
                rec, succ_vec = rec_list[global_i]
                ok = bool(succ_vec[chosen_a])
                all_success.append(1.0 if ok else 0.0)
                goal_success[g_idx].append(1.0 if ok else 0.0)
                pair_both_ok.setdefault((rec["root_id"], g_idx), []).append(ok)

    n_both = sum(1 for vals in pair_both_ok.values() if len(vals) == 2 and all(vals))
    n_pairs_total = sum(1 for vals in pair_both_ok.values() if len(vals) == 2)
    return {
        "overall_success": round(float(np.mean(all_success)), 4) if all_success else None,
        "success_by_goal": [round(float(np.mean(gs)), 4) if gs else None for gs in goal_success],
        "both_directions_success": round(n_both / max(n_pairs_total, 1), 4) if n_pairs_total else None,
        "n_evaluated": len(all_success),
    }


def _evaluate_no_image_fixed_baseline(
    labels_lat: list[dict[str, Any]],
    n_goals: int,
    n_folds: int = 5,
) -> dict[str, Any]:
    """Control 1: Best fixed action offset per goal learned strictly on training folds (zero vision)."""
    root_ids = sorted({r["root_id"] for r in labels_lat})
    root_to_fold = {rid: idx % n_folds for idx, rid in enumerate(root_ids)}
    all_ok: list[float] = []
    goal_ok: list[list[float]] = [[] for _ in range(n_goals)]

    for g_idx in range(n_goals):
        for fold in range(n_folds):
            tr_mats = [
                np.asarray(r["action_success"][g_idx], dtype=np.float64)
                for r in labels_lat
                if root_to_fold[r["root_id"]] != fold
            ]
            va_recs = [r for r in labels_lat if root_to_fold[r["root_id"]] == fold]
            if not tr_mats or not va_recs:
                continue
            best_a = int(np.argmax(np.mean(np.stack(tr_mats, axis=0), axis=0)))
            for r in va_recs:
                ok = 1.0 if r["action_success"][g_idx][best_a] else 0.0
                all_ok.append(ok)
                goal_ok[g_idx].append(ok)
    return {
        "overall_success": round(float(np.mean(all_ok)), 4) if all_ok else None,
        "success_by_goal": [round(float(np.mean(gs)), 4) if gs else None for gs in goal_ok],
    }


def compute_analytical_no_history_bound(
    labels_lat: list[dict[str, Any]],
    n_goals: int,
) -> dict[str, Any]:
    """Exact Section 2.2 analytical upper bound for any single-frame / no-history policy.

    Per lateral pair and goal: `max_a (succ_pos[a] + succ_neg[a]) / 2`, averaged across all pairs.
    """
    by_root: dict[str, dict[str, dict[str, Any]]] = {}
    for rec in labels_lat:
        by_root.setdefault(rec["root_id"], {})[rec["variant"]] = rec

    bounds_by_goal: list[list[float]] = [[] for _ in range(n_goals)]
    disjoint_solvable_by_goal: list[int] = [0] * n_goals
    total_pairs = 0

    for _rid, vmap in sorted(by_root.items()):
        if "pos" not in vmap or "neg" not in vmap:
            continue
        total_pairs += 1
        for g_idx in range(n_goals):
            sp = np.asarray(vmap["pos"]["action_success"][g_idx], dtype=bool)
            sn = np.asarray(vmap["neg"]["action_success"][g_idx], dtype=bool)
            bound = float(np.max(0.5 * (sp.astype(np.float64) + sn.astype(np.float64))))
            bounds_by_goal[g_idx].append(bound)
            if bool(sp.any()) and bool(sn.any()) and not bool(np.any(sp & sn)):
                disjoint_solvable_by_goal[g_idx] += 1

    per_goal_bound = [round(float(np.mean(b)), 4) if b else 0.0 for b in bounds_by_goal]
    per_goal_disjoint = [round(c / max(total_pairs, 1), 4) for c in disjoint_solvable_by_goal]
    return {
        "n_lateral_pairs": total_pairs,
        "overall_no_history_upper_bound": round(float(np.mean(per_goal_bound)), 4) if per_goal_bound else 0.0,
        "no_history_upper_bound_by_goal": per_goal_bound,
        "disjoint_solvable_pairs_by_goal": per_goal_disjoint,
        "disjoint_solvable_counts_by_goal": disjoint_solvable_by_goal,
    }


def audit_splits(
    cfg: dict[str, Any],
    split_names: list[str],
    *,
    out_dir: Path | None = None,
    verify_reverse_determinism: bool = True,
    verify_rgb_pairs: bool = True,
) -> dict[str, Any]:
    """Run full Gate B1 mechanical, leakage, RGB-equality, and baseline audit across splits."""
    ds_dir = get_dataset_dir(cfg, out_dir=out_dir)
    goals = _goals_from_cfg(cfg)
    n_goals = len(goals)
    offsets_mm = list(_offsets_from_cfg(cfg))
    shapes = _shapes_from_cfg(cfg)

    seen_roots: dict[str, str] = {}
    seen_clip_hashes: dict[str, str] = {}
    seen_phys_hashes: dict[str, str] = {}
    leakage_errors: list[str] = []
    split_reports: dict[str, Any] = {}

    for split_name in split_names:
        split_dir = ds_dir / "splits" / split_name
        manifest_path = split_dir / "manifest.jsonl"
        labels_path = split_dir / "labels.jsonl"
        if not manifest_path.exists() or not labels_path.exists():
            raise FileNotFoundError(f"Missing manifest/labels for split '{split_name}' in {split_dir}")

        manifest = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        labels = [json.loads(ln) for ln in labels_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(manifest) != len(labels):
            leakage_errors.append(f"{split_name}: manifest/labels length mismatch ({len(manifest)} vs {len(labels)})")

        label_by_hid = {r["history_id"]: r for r in labels}
        manifest_by_root: dict[str, list[dict[str, Any]]] = {}

        # 1) Cross-split zero-leakage & schema integrity checks
        for row in manifest:
            rid = row["root_id"]
            if rid in seen_roots and seen_roots[rid] != split_name:
                leakage_errors.append(f"root_id '{rid}' leaked across '{seen_roots[rid]}' and '{split_name}'")
            seen_roots[rid] = split_name

            ch = row["clip_hash"]
            if ch in seen_clip_hashes and seen_clip_hashes[ch] != split_name:
                leakage_errors.append(f"clip_hash '{ch}' leaked across '{seen_clip_hashes[ch]}' and '{split_name}'")
            seen_clip_hashes[ch] = split_name

            ph = row["physics_hash"]
            if ph in seen_phys_hashes and seen_phys_hashes[ph] != split_name:
                leakage_errors.append(f"physics_hash '{ph}' leaked across '{seen_phys_hashes[ph]}' and '{split_name}'")
            seen_phys_hashes[ph] = split_name

            manifest_by_root.setdefault(rid, []).append(row)

        # 2) Separate clip files audit: zero labels inside .npz, byte-identical t=0 across pairs, + RGB tracker features
        rgb_pairs_checked = 0
        rgb_t0_mismatches = 0
        rgb_full_identical = 0
        clip_forbidden_keys: list[str] = []
        feats_by_hid: dict[str, np.ndarray] = {}

        for rid, rows in manifest_by_root.items():
            pair_frames: list[np.ndarray] = []
            for row in rows:
                cf = row.get("clip_file")
                if not cf:
                    continue
                clip_path = split_dir / cf
                with np.load(clip_path) as arr:
                    keys = set(arr.files)
                    extra = keys - {"frames", "times_ms"}
                    if extra:
                        clip_forbidden_keys.append(f"{row['history_id']}:{sorted(extra)}")
                    frames = arr["frames"]
                if row["pair_kind"] == "lateral":
                    feats_by_hid[row["history_id"]] = extract_rgb_tracker_features(frames)
                if verify_rgb_pairs:
                    pair_frames.append(frames)
            if verify_rgb_pairs and len(pair_frames) == 2:
                rgb_pairs_checked += 1
                if not np.array_equal(pair_frames[0][-1], pair_frames[1][-1]):
                    rgb_t0_mismatches += 1
                if np.array_equal(pair_frames[0], pair_frames[1]):
                    rgb_full_identical += 1

        if clip_forbidden_keys:
            leakage_errors.append(f"{split_name}: forbidden label keys in .npz clips: {clip_forbidden_keys[:3]}")
        if rgb_t0_mismatches > 0:
            leakage_errors.append(f"{split_name}: {rgb_t0_mismatches} pairs failed byte-identical t=0 RGB check")
        if rgb_full_identical > 0:
            leakage_errors.append(f"{split_name}: {rgb_full_identical} pairs had identical full history clips")

        # 3) Mechanical feasibility & goal-swap informativeness on lateral pairs
        labels_lat = [r for r in labels if r["pair_kind"] == "lateral"]
        oracle_hits = 0
        oracle_total = 0
        both_goals_solvable = 0
        both_goals_disjoint_action = 0
        oracle_by_shape: dict[str, list[float]] = {}

        for rec in labels_lat:
            g_solv = [any(rec["action_success"][g]) for g in range(n_goals)]
            for g in range(n_goals):
                oracle_hits += int(g_solv[g])
                oracle_total += 1
                oracle_by_shape.setdefault(rec["shape_name"], []).append(1.0 if g_solv[g] else 0.0)
            if all(g_solv):
                both_goals_solvable += 1
                if n_goals == 2:
                    s0 = np.asarray(rec["action_success"][0], dtype=bool)
                    s1 = np.asarray(rec["action_success"][1], dtype=bool)
                    if not bool(np.any(s0 & s1)):
                        both_goals_disjoint_action += 1

        oracle_rate = oracle_hits / max(oracle_total, 1)
        both_goals_rate = both_goals_solvable / max(len(labels_lat), 1)
        both_goals_disjoint_rate = both_goals_disjoint_action / max(len(labels_lat), 1)
        bounds = compute_analytical_no_history_bound(labels_lat, n_goals=n_goals)

        # 4) Cheap baselines (Control 1: fixed offset no-image; Control 2: classical pure-RGB Ridge tracker)
        fixed_res = _evaluate_no_image_fixed_baseline(labels_lat, n_goals=n_goals)
        rgb_res = (
            _evaluate_rgb_ridge_baseline(
                feats_by_hid=feats_by_hid,
                labels_lat=labels_lat,
                offsets_mm=offsets_mm,
                n_goals=n_goals,
            )
            if feats_by_hid
            else None
        )

        # 5) Reverse action-order determinism check on first 2 lateral histories
        reverse_det_ok = True
        if verify_reverse_determinism and labels_lat:
            for sample_rec in labels_lat[:2]:
                st = DecisionState(**sample_rec["hidden_state"])
                with InterceptSim(shapes[st.shape_name], goals=goals, enable_renderer=False) as sim:
                    rev_outcomes = sim.simulate_all_actions(st, offsets_mm=tuple(reversed(offsets_mm)))
                    rev_outcomes.reverse()
                    for g_idx in range(n_goals):
                        got = [bool(o.success_by_goal[g_idx]) for o in rev_outcomes]
                        if got != list(sample_rec["action_success"][g_idx]):
                            reverse_det_ok = False
                            leakage_errors.append(
                                f"{split_name}: reverse action-order non-determinism on {sample_rec['history_id']}"
                            )
                            break

        # 6) Check Section 4 Gate 0 ("Taak gereed") thresholds
        gates = cfg.get("audit_gates", {})
        min_oracle = float(gates.get("min_oracle_success", 0.90))
        min_disjoint = float(gates.get("min_disjoint_direction_pairs", 0.80))
        min_both_goals = float(gates.get("min_both_goals_solvable_histories", 0.80))
        min_headroom = float(gates.get("min_headroom_over_cheap_baseline", 0.10))

        cheap_scores = [s for s in [fixed_res["overall_success"], bounds["overall_no_history_upper_bound"]] if s is not None]
        if rgb_res and rgb_res["overall_success"] is not None:
            cheap_scores.append(rgb_res["overall_success"])
        best_cheap_no_img = max(
            [s for s in [fixed_res["overall_success"], bounds["overall_no_history_upper_bound"]] if s is not None],
            default=0.0,
        )
        best_cheap_all = max(cheap_scores, default=0.0)
        headroom_over_no_img = oracle_rate - best_cheap_no_img
        headroom_over_rgb = (
            (oracle_rate - rgb_res["overall_success"])
            if (rgb_res and rgb_res["overall_success"] is not None)
            else None
        )

        gate_checks = {
            "oracle_ge_90pct": oracle_rate >= min_oracle,
            "disjoint_direction_pairs_ge_80pct": all(d >= min_disjoint for d in bounds["disjoint_solvable_pairs_by_goal"]),
            "both_goals_solvable_ge_80pct": both_goals_rate >= min_both_goals,
            "headroom_over_no_history_ge_10pp": headroom_over_no_img >= min_headroom,
            "headroom_over_rgb_tracker_ge_10pp": (
                (headroom_over_rgb >= min_headroom) if headroom_over_rgb is not None else None
            ),
            "reverse_order_deterministic": reverse_det_ok,
            "zero_rgb_t0_mismatches": rgb_t0_mismatches == 0,
        }

        split_reports[split_name] = {
            "n_histories_total": len(labels),
            "n_lateral_histories": len(labels_lat),
            "n_rotation_diag_histories": len(labels) - len(labels_lat),
            "oracle_success": round(oracle_rate, 4),
            "oracle_by_shape": {k: round(float(np.mean(v)), 4) for k, v in oracle_by_shape.items()},
            "both_goals_solvable_rate": round(both_goals_rate, 4),
            "both_goals_disjoint_action_rate": round(both_goals_disjoint_rate, 4),
            "no_history_bounds": bounds,
            "baseline_no_image_fixed": fixed_res,
            "baseline_rgb_ridge_tracker": rgb_res,
            "headroom_over_no_history_pp": round(100.0 * headroom_over_no_img, 2),
            "headroom_over_rgb_tracker_pp": round(100.0 * headroom_over_rgb, 2) if headroom_over_rgb is not None else None,
            "best_cheap_baseline_overall": round(best_cheap_all, 4),
            "rgb_pairs_checked": rgb_pairs_checked,
            "rgb_t0_mismatches": rgb_t0_mismatches,
            "reverse_order_deterministic": reverse_det_ok,
            "gate_checks": gate_checks,
            "task_ready": bool(
                gate_checks["oracle_ge_90pct"]
                and gate_checks["disjoint_direction_pairs_ge_80pct"]
                and gate_checks["both_goals_solvable_ge_80pct"]
                and gate_checks["headroom_over_no_history_ge_10pp"]
                and gate_checks["reverse_order_deterministic"]
                and gate_checks["zero_rgb_t0_mismatches"]
            ),
        }

    report = {
        "dataset_dir": str(ds_dir),
        "dataset_hash": compute_dataset_hash(cfg),
        "splits_audited": split_names,
        "leakage_errors": leakage_errors,
        "zero_leakage_passed": len(leakage_errors) == 0,
        "splits": split_reports,
    }
    tag = "_".join(split_names)
    (ds_dir / f"audit_{tag}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
