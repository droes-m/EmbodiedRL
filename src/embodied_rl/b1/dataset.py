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
    """Deterministic short hash covering physics, shapes, goals, actions, video, and sampling specs.

    A dataset with other sections (Gate B3) computes its own hash and passes it as `dataset_hash`.
    """
    if "dataset_hash" in cfg:
        return cfg["dataset_hash"]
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


def extract_rgb_frame_series(frames: np.ndarray) -> np.ndarray:
    """Segment orange block on every frame -> `(T, 5)` array of `[cx, cy, cos2th, sin2th, area]`."""
    return np.asarray([_segment_orange_block(frames[t]) for t in range(frames.shape[0])], dtype=np.float64)


def extract_rgb_tracker_features(frames: np.ndarray) -> np.ndarray:
    """Extract pure-RGB kinematic features from an 8-frame history clip (zero simulator ground truth!).

    Returns 14D float64 vector:
      [cx_last, cy_last, vx_short, vy_short, vx_long, vy_long,
       ax_est, ay_est, cos2th_last, sin2th_last, d_cos2th, d_sin2th, omega_est, area_frac]
    """
    return _rgb_tracker_features_from_series(extract_rgb_frame_series(frames))


def _rgb_tracker_features_from_series(series: np.ndarray) -> np.ndarray:
    t_len = series.shape[0]
    cx_l, cy_l, c2_l, s2_l, area_l = series[-1]
    if t_len == 1:
        return np.array(
            [cx_l, cy_l, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, c2_l, s2_l, 0.0, 0.0, 0.0, area_l],
            dtype=np.float64,
        )

    idx_prev = max(0, t_len - 2)
    idx_mid = max(0, t_len - 4)
    idx_old = 0

    cx_p, cy_p, c2_p, s2_p, _ = series[idx_prev]
    cx_m, cy_m, c2_m, s2_m, _ = series[idx_mid]
    cx_o, cy_o, _c2_o, _s2_o, _ = series[idx_old]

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


def _enhanced_rgb_features_from_series(
    series: np.ndarray,
    times_ms: np.ndarray,
    *,
    mirror_y: bool = False,
) -> np.ndarray:
    """Stronger pure-RGB kinematic feature vector with quadratic fit, angular extrapolation & interactions.

    When `mirror_y=True`, mirrors vertical image coordinates & orientation across the table centerline
    so upper and lower goals share exact physical symmetry (doubling effective training samples).
    """
    t_len = series.shape[0]
    t_sec = (times_ms.astype(np.float64) - float(times_ms[-1])) / 1000.0  # ends at 0.0
    xs = series[:, 0] - 0.5
    ys = series[:, 1] - 0.5
    c2 = series[:, 2].copy()
    s2 = series[:, 3].copy()
    area = float(series[-1, 4])

    if mirror_y:
        ys = -ys
        s2 = -s2

    if t_len >= 3 and np.ptp(t_sec) > 1e-9:
        # Quadratic least-squares fit around t = 0: y(t) = y0 + vy*t + 0.5*ay*t^2
        A = np.stack([np.ones(t_len), t_sec, 0.5 * t_sec * t_sec], axis=1)
        px, *_ = np.linalg.lstsq(A, xs, rcond=None)
        py, *_ = np.linalg.lstsq(A, ys, rcond=None)
        x0, vx, ax = float(px[0]), float(px[1]), float(px[2])
        y0, vy, ay = float(py[0]), float(py[1]), float(py[2])
    elif t_len >= 2 and np.ptp(t_sec) > 1e-9:
        dt_span = float(t_sec[-1] - t_sec[0])
        x0, y0 = float(xs[-1]), float(ys[-1])
        vx = float(xs[-1] - xs[0]) / dt_span
        vy = float(ys[-1] - ys[0]) / dt_span
        ax, ay = 0.0, 0.0
    else:
        x0, y0 = float(xs[-1]), float(ys[-1])
        vx, vy, ax, ay = 0.0, 0.0, 0.0, 0.0

    # Unwrap double-angle 2*theta across all frames to estimate angular velocity & extrapolated orientation
    ang2 = np.unwrap(np.arctan2(s2, c2))
    if t_len >= 2 and np.ptp(t_sec) > 1e-9:
        A_lin = np.stack([np.ones(t_len), t_sec], axis=1)
        pth, *_ = np.linalg.lstsq(A_lin, ang2, rcond=None)
        ang2_0 = float(pth[0])
        omega2 = float(pth[1])  # 2 * omega
    else:
        ang2_0 = float(ang2[-1])
        omega2 = 0.0

    omega = 0.5 * omega2
    c2_0, s2_0 = math.cos(ang2_0), math.sin(ang2_0)
    # Extrapolate orientation to typical contact window (+150 ms and +220 ms)
    ang2_e1 = ang2_0 + omega2 * 0.15
    ang2_e2 = ang2_0 + omega2 * 0.22
    c2_e1, s2_e1 = math.cos(ang2_e1), math.sin(ang2_e1)
    c2_e2, s2_e2 = math.cos(ang2_e2), math.sin(ang2_e2)

    # Extrapolated y position at contact (+150 ms) using fitted kinematics
    y_ext = y0 + vy * 0.15 + 0.5 * ay * (0.15**2)

    return np.array(
        [
            x0,
            y0,
            vx,
            vy,
            ax,
            ay,
            y_ext,
            c2_0,
            s2_0,
            omega,
            c2_e1,
            s2_e1,
            c2_e2,
            s2_e2,
            area,
            # Quadratic & physics interaction terms
            y0 * y0,
            vy * vy,
            y0 * vy,
            y0 * c2_0,
            y0 * s2_0,
            vy * c2_0,
            vy * s2_0,
            vy * c2_e1,
            vy * s2_e1,
            y_ext * c2_e1,
            y_ext * s2_e1,
            vy * ay,
            y0 * omega,
            vy * omega,
            omega * omega,
        ],
        dtype=np.float64,
    )


def _evaluate_enhanced_rgb_ridge_baseline(
    *,
    series_by_hid: dict[str, tuple[np.ndarray, np.ndarray]],
    labels_lat: list[dict[str, Any]],
    offsets_mm: list[int],
    n_goals: int,
    n_folds: int = 5,
) -> dict[str, Any]:
    """Stronger pure-RGB Ridge baseline using quadratic fit, orientation extrapolation, interactions & goal symmetry."""
    root_ids = sorted({r["root_id"] for r in labels_lat})
    root_to_fold = {rid: idx % n_folds for idx, rid in enumerate(root_ids)}
    offsets_arr = np.asarray(offsets_mm, dtype=np.float64)

    all_success: list[float] = []
    goal_success: list[list[float]] = [[] for _ in range(n_goals)]
    pair_both_ok: dict[tuple[str, int], list[bool]] = {}

    # Mirror-symmetry pooling across goals 0 (upper, +40mm) and 1 (lower, -40mm) when n_goals == 2
    use_symmetry = n_goals == 2
    rows_data: list[tuple[dict[str, Any], int, int, np.ndarray, float, np.ndarray, float]] = []
    for rec in labels_lat:
        hid = rec["history_id"]
        if hid not in series_by_hid:
            continue
        series, times_ms = series_by_hid[hid]
        fold = root_to_fold[rec["root_id"]]
        for g_idx in range(n_goals):
            mirror = use_symmetry and (g_idx == 1)
            sign = -1.0 if mirror else 1.0
            feat = _enhanced_rgb_features_from_series(series, times_ms, mirror_y=mirror)
            succ_vec = np.asarray(rec["action_success"][g_idx], dtype=bool)
            win_offsets = offsets_arr[succ_vec]
            y_sym = float(sign * win_offsets.mean()) if win_offsets.size > 0 else float("nan")
            rows_data.append((rec, g_idx, fold, feat, y_sym, succ_vec, sign))

    if not rows_data:
        return {"overall_success": None, "success_by_goal": [None] * n_goals, "both_directions_success": None, "n_evaluated": 0}

    X_all = np.stack([r[3] for r in rows_data], axis=0)
    y_all = np.asarray([r[4] for r in rows_data], dtype=np.float64)
    folds_all = np.asarray([r[2] for r in rows_data], dtype=np.int64)
    goals_all = np.asarray([r[1] for r in rows_data], dtype=np.int64)

    for fold in range(n_folds):
        if use_symmetry:
            tr_mask = (folds_all != fold) & np.isfinite(y_all)
            va_indices = np.nonzero(folds_all == fold)[0]
            sub_groups = [(tr_mask, va_indices)]
        else:
            sub_groups = [
                ((folds_all != fold) & (goals_all == g) & np.isfinite(y_all), np.nonzero((folds_all == fold) & (goals_all == g))[0])
                for g in range(n_goals)
            ]

        for tr_mask, va_idx in sub_groups:
            if int(tr_mask.sum()) < 8 or va_idx.size == 0:
                continue
            Xtr_raw = X_all[tr_mask]
            ytr = y_all[tr_mask]
            mu = Xtr_raw.mean(axis=0)
            sd = np.maximum(Xtr_raw.std(axis=0), 1e-6)
            Xtr = np.hstack([(Xtr_raw - mu) / sd, np.ones((Xtr_raw.shape[0], 1))])
            Xva = np.hstack([(X_all[va_idx] - mu) / sd, np.ones((va_idx.size, 1))])

            # Select Ridge alpha strictly inside training fold via leave-one-out GCV-like inner split
            best_w = None
            best_mse = float("inf")
            n_tr = Xtr.shape[0]
            inner_val = max(4, n_tr // 5)
            X_in_tr, y_in_tr = Xtr[:-inner_val], ytr[:-inner_val]
            X_in_va, y_in_va = Xtr[-inner_val:], ytr[-inner_val:]
            eye = np.eye(Xtr.shape[1])
            eye[-1, -1] = 0.0
            for alpha in (0.1, 1.0, 5.0, 20.0):
                w_cand = np.linalg.solve(X_in_tr.T @ X_in_tr + alpha * eye, X_in_tr.T @ y_in_tr)
                mse = float(np.mean((X_in_va @ w_cand - y_in_va) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_alpha = alpha
            best_w = np.linalg.solve(Xtr.T @ Xtr + best_alpha * eye, Xtr.T @ ytr)
            preds = Xva @ best_w

            for local_i, global_i in enumerate(va_idx):
                rec, g_idx, _f, _feat, _y, succ_vec, sign = rows_data[int(global_i)]
                pred_off = float(sign * preds[local_i])
                chosen_a = int(np.argmin(np.abs(offsets_arr - pred_off)))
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


def _evaluate_direction_shortcuts(
    *,
    series_by_hid: dict[str, tuple[np.ndarray, np.ndarray]],
    labels_lat: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate single-frame vertical-position shortcut for EVERY frame t, plus temporal RGB direction accuracy."""
    cys_list: list[np.ndarray] = []
    y_up_list: list[bool] = []
    times_ref: list[int] | None = None

    for rec in labels_lat:
        hid = rec["history_id"]
        if hid not in series_by_hid:
            continue
        series, times_ms = series_by_hid[hid]
        if times_ref is None:
            times_ref = [int(t) for t in times_ms.tolist()]
        cys_list.append(series[:, 1])  # image row in [0, 1]
        y_up_list.append(bool(rec["obs_labels"]["moving_up"]))

    if not cys_list or times_ref is None:
        return {
            "single_frame_direction_acc_by_ms": {},
            "best_single_frame_direction_acc": None,
            "temporal_rgb_direction_acc": None,
        }

    cys = np.stack(cys_list, axis=0)  # (N, T)
    y_up = np.asarray(y_up_list, dtype=bool)
    by_ms: dict[str, float] = {}
    best_acc = 0.0
    for t_idx, t_ms in enumerate(times_ref):
        # Pure single-frame rule without training: block below image center (cy > 0.5) -> moving upward
        acc_pos = float(np.mean((cys[:, t_idx] > 0.5) == y_up))
        acc = max(acc_pos, 1.0 - acc_pos)
        by_ms[str(t_ms)] = round(acc, 4)
        if acc > best_acc:
            best_acc = acc

    # Temporal RGB direction accuracy: block moved upward iff image row decreased from frame 0 to frame -1
    pred_up_temp = cys[:, -1] < cys[:, 0]
    temp_acc = float(np.mean(pred_up_temp == y_up))
    return {
        "single_frame_direction_acc_by_ms": by_ms,
        "best_single_frame_direction_acc": round(best_acc, 4),
        "temporal_rgb_direction_acc": round(temp_acc, 4),
    }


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

        # 2) Separate clip files audit: zero labels inside .npz, exact times_ms, recomputed SHA-256 hash, byte-identical t=0
        rgb_pairs_checked = 0
        rgb_t0_mismatches = 0
        rgb_full_identical = 0
        clip_hash_mismatches = 0
        clip_times_mismatches = 0
        missing_rgb_clips = 0
        incomplete_roots = 0
        clip_forbidden_keys: list[str] = []
        feats_by_hid: dict[str, np.ndarray] = {}
        series_by_hid: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        expected_times_ms = np.asarray([int(t) for t in cfg["video"]["history_times_ms"]], dtype=np.int32)
        expected_pairs = len(manifest_by_root)

        for rid, rows in manifest_by_root.items():
            if len(rows) != 2:
                incomplete_roots += 1
            pair_frames: list[np.ndarray] = []
            for row in rows:
                cf = row.get("clip_file")
                if not cf:
                    if verify_rgb_pairs:
                        missing_rgb_clips += 1
                    continue
                clip_path = split_dir / cf
                if not clip_path.exists():
                    if verify_rgb_pairs:
                        missing_rgb_clips += 1
                    continue
                with np.load(clip_path) as arr:
                    keys = set(arr.files)
                    extra = keys - {"frames", "times_ms"}
                    if extra:
                        clip_forbidden_keys.append(f"{row['history_id']}:{sorted(extra)}")
                    frames = arr["frames"]
                    times_ms = arr["times_ms"]
                # Verify clip timestamps match config exactly (catches shifted/misaligned clips!)
                if times_ms.shape != expected_times_ms.shape or not np.array_equal(times_ms.astype(np.int32), expected_times_ms):
                    clip_times_mismatches += 1
                # Recompute actual clip hash on loaded RGB bytes (catches 1-pixel tampering!)
                actual_hash = _clip_sha256(frames)
                if actual_hash != row.get("clip_hash"):
                    clip_hash_mismatches += 1
                if row["pair_kind"] == "lateral":
                    ser = extract_rgb_frame_series(frames)
                    series_by_hid[row["history_id"]] = (ser, times_ms)
                    feats_by_hid[row["history_id"]] = _rgb_tracker_features_from_series(ser)
                if verify_rgb_pairs:
                    pair_frames.append(frames)
            if verify_rgb_pairs and len(pair_frames) == 2:
                rgb_pairs_checked += 1
                if not np.array_equal(pair_frames[0][-1], pair_frames[1][-1]):
                    rgb_t0_mismatches += 1
                if np.array_equal(pair_frames[0], pair_frames[1]):
                    rgb_full_identical += 1

        if incomplete_roots > 0:
            leakage_errors.append(f"{split_name}: {incomplete_roots} root(s) do not have exactly 2 paired histories")
        if clip_forbidden_keys:
            leakage_errors.append(f"{split_name}: forbidden label keys in .npz clips: {clip_forbidden_keys[:3]}")
        if clip_times_mismatches > 0:
            leakage_errors.append(f"{split_name}: {clip_times_mismatches} clips have mismatched times_ms vs config")
        if clip_hash_mismatches > 0:
            leakage_errors.append(f"{split_name}: {clip_hash_mismatches} clips failed recomputed SHA-256 hash verification")
        if verify_rgb_pairs and missing_rgb_clips > 0:
            leakage_errors.append(f"{split_name}: {missing_rgb_clips} manifest rows missing RGB clip files")
        if verify_rgb_pairs and (rgb_pairs_checked != expected_pairs or rgb_pairs_checked == 0):
            leakage_errors.append(
                f"{split_name}: verified only {rgb_pairs_checked}/{expected_pairs} RGB pairs (expected all pairs present)"
            )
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

        # 4) Cheap baselines & single-frame shortcut controls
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
        enh_rgb_res = (
            _evaluate_enhanced_rgb_ridge_baseline(
                series_by_hid=series_by_hid,
                labels_lat=labels_lat,
                offsets_mm=offsets_mm,
                n_goals=n_goals,
            )
            if series_by_hid
            else None
        )
        dir_shortcuts = _evaluate_direction_shortcuts(series_by_hid=series_by_hid, labels_lat=labels_lat)

        # 5) Reverse action-order determinism check on first 2 lateral histories (never silently True if skipped!)
        reverse_det_ok: bool | None = None
        if verify_reverse_determinism and labels_lat:
            reverse_det_ok = True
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

        # 6) Check ALL Gate 0 ("Taak gereed") thresholds — no check may be skipped for task_ready=True!
        gates = cfg.get("audit_gates", {})
        min_oracle = float(gates.get("min_oracle_success", 0.90))
        min_disjoint = float(gates.get("min_disjoint_direction_pairs", 0.80))
        min_both_goals = float(gates.get("min_both_goals_solvable_histories", 0.80))
        max_single_frame_dir = float(gates.get("max_single_frame_direction_acc", 0.80))
        min_temporal_rgb_dir = float(gates.get("min_temporal_rgb_direction_acc", 0.95))
        min_headroom = float(gates.get("min_headroom_over_cheap_baseline", 0.10))

        cheap_scores = [s for s in [fixed_res["overall_success"], bounds["overall_no_history_upper_bound"]] if s is not None]
        if rgb_res and rgb_res["overall_success"] is not None:
            cheap_scores.append(rgb_res["overall_success"])
        if enh_rgb_res and enh_rgb_res["overall_success"] is not None:
            cheap_scores.append(enh_rgb_res["overall_success"])
        best_cheap_no_img = max(
            [s for s in [fixed_res["overall_success"], bounds["overall_no_history_upper_bound"]] if s is not None],
            default=0.0,
        )
        best_cheap_all = max(cheap_scores, default=0.0)
        headroom_over_no_img = oracle_rate - best_cheap_no_img
        headroom_over_strongest_cheap = oracle_rate - best_cheap_all

        best_sf_dir = dir_shortcuts["best_single_frame_direction_acc"]
        temp_rgb_dir = dir_shortcuts["temporal_rgb_direction_acc"]
        rgb_complete = bool(
            verify_rgb_pairs
            and expected_pairs > 0
            and incomplete_roots == 0
            and rgb_pairs_checked == expected_pairs
            and missing_rgb_clips == 0
            and clip_hash_mismatches == 0
            and clip_times_mismatches == 0
            and rgb_t0_mismatches == 0
            and rgb_full_identical == 0
            and not clip_forbidden_keys
        )

        gate_checks = {
            "oracle_ge_90pct": oracle_rate >= min_oracle,
            "disjoint_direction_pairs_ge_80pct": all(d >= min_disjoint for d in bounds["disjoint_solvable_pairs_by_goal"]),
            "both_goals_solvable_ge_80pct": both_goals_rate >= min_both_goals,
            "best_single_frame_dir_le_80pct": (best_sf_dir is not None and best_sf_dir <= max_single_frame_dir),
            "temporal_rgb_dir_ge_95pct": (temp_rgb_dir is not None and temp_rgb_dir >= min_temporal_rgb_dir),
            "headroom_over_no_history_ge_10pp": headroom_over_no_img >= min_headroom,
            "headroom_over_strongest_cheap_ge_10pp": (
                rgb_complete and enh_rgb_res is not None and enh_rgb_res["overall_success"] is not None
                and headroom_over_strongest_cheap >= min_headroom
            ),
            "reverse_order_deterministic": reverse_det_ok is True,
            "rgb_integrity_complete": rgb_complete,
        }

        physics_ready = bool(
            gate_checks["oracle_ge_90pct"]
            and gate_checks["disjoint_direction_pairs_ge_80pct"]
            and gate_checks["both_goals_solvable_ge_80pct"]
            and gate_checks["headroom_over_no_history_ge_10pp"]
            and gate_checks["reverse_order_deterministic"]
        )
        task_ready = bool(all(gate_checks.values()) and len(leakage_errors) == 0)

        split_reports[split_name] = {
            "n_histories_total": len(labels),
            "n_lateral_histories": len(labels_lat),
            "n_rotation_diag_histories": len(labels) - len(labels_lat),
            "oracle_success": round(oracle_rate, 4),
            "oracle_by_shape": {k: round(float(np.mean(v)), 4) for k, v in oracle_by_shape.items()},
            "both_goals_solvable_rate": round(both_goals_rate, 4),
            "both_goals_disjoint_action_rate": round(both_goals_disjoint_rate, 4),
            "no_history_bounds": bounds,
            "direction_shortcuts": dir_shortcuts,
            "baseline_no_image_fixed": fixed_res,
            "baseline_rgb_ridge_tracker": rgb_res,
            "baseline_enhanced_rgb_ridge": enh_rgb_res,
            "headroom_over_no_history_pp": round(100.0 * headroom_over_no_img, 2),
            "headroom_over_strongest_cheap_pp": round(100.0 * headroom_over_strongest_cheap, 2),
            "best_cheap_baseline_overall": round(best_cheap_all, 4),
            "rgb_pairs_checked": rgb_pairs_checked,
            "rgb_pairs_expected": expected_pairs,
            "missing_rgb_clips": missing_rgb_clips,
            "incomplete_roots": incomplete_roots,
            "clip_hash_mismatches": clip_hash_mismatches,
            "clip_times_mismatches": clip_times_mismatches,
            "rgb_t0_mismatches": rgb_t0_mismatches,
            "reverse_order_deterministic": reverse_det_ok,
            "gate_checks": gate_checks,
            "physics_ready": physics_ready,
            "task_ready": task_ready,
        }

    report = {
        "dataset_dir": str(ds_dir),
        "dataset_hash": compute_dataset_hash(cfg),
        "splits_audited": split_names,
        "cross_split_checked": len(split_names) >= 2,
        "leakage_errors": leakage_errors,
        "zero_leakage_passed": len(leakage_errors) == 0,
        "all_splits_task_ready": bool(split_reports) and all(sr["task_ready"] for sr in split_reports.values()),
        "splits": split_reports,
    }
    tag = "_".join(split_names)
    (ds_dir / f"audit_{tag}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def compute_canonical_split_digest(
    ds_dir: Path,
    split_name: str,
    *,
    include_decoded_rgb: bool = True,
) -> dict[str, Any]:
    """Compute canonical SHA-256 digests of IDs, physics, labels, pair completeness, and decoded RGB arrays.

    Decouples physical/label identity (must match 100% bit-for-bit across Mac CPU and Colab GPU!) from
    OpenGL backend rendering differences (Apple CGL vs NVIDIA EGL), while explicitly measuring both.
    """
    split_dir = ds_dir / "splits" / split_name
    manifest_path = split_dir / "manifest.jsonl"
    labels_path = split_dir / "labels.jsonl"
    if not manifest_path.exists() or not labels_path.exists():
        raise FileNotFoundError(f"Missing manifest/labels for split '{split_name}' in {split_dir}")

    manifest = sorted(
        (json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()),
        key=lambda r: (str(r["root_id"]), str(r["history_id"])),
    )
    labels = sorted(
        (json.loads(ln) for ln in labels_path.read_text(encoding="utf-8").splitlines() if ln.strip()),
        key=lambda r: (str(r["root_id"]), str(r["history_id"])),
    )

    h_ids = hashlib.sha256()
    h_phys = hashlib.sha256()
    h_labels = hashlib.sha256()
    h_action_matrix = hashlib.sha256()
    h_rgb = hashlib.sha256()

    by_root: dict[str, list[str]] = {}
    root_ids: list[str] = []
    history_ids: list[str] = []
    lateral_bad_pairs: list[str] = []
    for row in labels:
        rid = str(row["root_id"])
        hid = str(row["history_id"])
        var = str(row["variant"])
        pkind = str(row.get("pair_kind", "lateral"))
        by_root.setdefault(rid, []).append(var)
        root_ids.append(rid)
        history_ids.append(hid)
        if "hidden_state" not in row or row["hidden_state"] is None:
            raise ValueError(f"Canonical digest missing required 'hidden_state' on {split_name}/{hid}")
        h_ids.update(json.dumps([rid, hid, var, pkind, str(row.get("shape_name", ""))], sort_keys=True).encode("utf-8"))
        phys_rec = {
            "root_id": rid,
            "history_id": hid,
            "variant": var,
            "action_offsets_mm": row.get("action_offsets_mm"),
            "hidden_state": row["hidden_state"],
        }
        h_phys.update(json.dumps(phys_rec, sort_keys=True).encode("utf-8"))
        lbl_rec = {
            "root_id": rid,
            "history_id": hid,
            "action_success": row.get("action_success"),
            "obs_labels": row.get("obs_labels"),
        }
        h_labels.update(json.dumps(lbl_rec, sort_keys=True).encode("utf-8"))
        mat_rec = [
            rid,
            hid,
            var,
            [int(x) for x in (row.get("action_offsets_mm") or [])],
            [[int(bool(b)) for b in g_vec] for g_vec in (row.get("action_success") or [])],
        ]
        h_action_matrix.update(json.dumps(mat_rec, separators=(",", ":")).encode("utf-8"))

    # Require exact 1-to-1 history_id equality between manifest.jsonl and labels.jsonl
    manifest_hids = {str(m["history_id"]) for m in manifest}
    label_hids = set(history_ids)
    manifest_label_mismatch = len(manifest_hids ^ label_hids)

    by_root_lat: dict[str, list[str]] = {}
    for row in labels:
        if str(row.get("pair_kind", "lateral")) == "lateral":
            by_root_lat.setdefault(str(row["root_id"]), []).append(str(row["variant"]))
    for rid, vs in sorted(by_root_lat.items()):
        if sorted(vs) != ["neg", "pos"]:
            lateral_bad_pairs.append(rid)

    incomplete_roots = [rid for rid, vs in sorted(by_root.items()) if len(vs) != 2]
    rgb_clips_hashed = 0
    rgb_t0_mismatches = 0
    if include_decoded_rgb:
        man_by_root: dict[str, list[dict[str, Any]]] = {}
        for m in manifest:
            man_by_root.setdefault(str(m["root_id"]), []).append(m)
            cfile = m.get("clip_file")
            if not cfile:
                continue
            cpath = split_dir / str(cfile)
            if not cpath.exists():
                raise FileNotFoundError(f"Missing clip file during canonical digest: {cpath}")
            with np.load(cpath) as arr:
                frames = np.ascontiguousarray(arr["frames"])
                tms = np.ascontiguousarray(arr["times_ms"]) if "times_ms" in arr else np.zeros(0, dtype=np.int32)
            h_rgb.update(str(m["history_id"]).encode("utf-8"))
            h_rgb.update(frames.tobytes())
            h_rgb.update(tms.tobytes())
            rgb_clips_hashed += 1
        for rid, rows in sorted(man_by_root.items()):
            if len(rows) == 2 and rows[0].get("clip_file") and rows[1].get("clip_file"):
                with np.load(split_dir / str(rows[0]["clip_file"])) as a0, np.load(split_dir / str(rows[1]["clip_file"])) as a1:
                    if not np.array_equal(a0["frames"][-1], a1["frames"][-1]):
                        rgb_t0_mismatches += 1

    return {
        "split": split_name,
        "n_histories": len(labels),
        "n_manifest_rows": len(manifest),
        "manifest_label_id_mismatch_count": manifest_label_mismatch,
        "n_roots": len(by_root),
        "incomplete_roots_count": len(incomplete_roots),
        "bad_lateral_pairs_count": len(lateral_bad_pairs),
        "ids_sha256": h_ids.hexdigest(),
        "physics_sha256": h_phys.hexdigest(),
        "labels_sha256": h_labels.hexdigest(),
        "action_success_matrix_sha256": h_action_matrix.hexdigest(),
        "decoded_rgb_sha256": h_rgb.hexdigest() if include_decoded_rgb else None,
        "rgb_clips_hashed": rgb_clips_hashed,
        "rgb_t0_mismatches": rgb_t0_mismatches,
        "root_id_set_sha256": hashlib.sha256("\n".join(sorted(set(root_ids))).encode("utf-8")).hexdigest(),
    }


def verify_splits_against_canonical_reference(
    ds_dir: Path,
    split_names: list[str],
    reference: dict[str, Any],
    *,
    require_exact_rgb: bool = False,
) -> dict[str, Any]:
    """Verify restored Drive splits match the locally audited canonical reference on IDs, physics, labels, RGB coverage, and zero leakage."""
    actual_splits: dict[str, Any] = {}
    errors: list[str] = []
    rgb_differences: dict[str, bool] = {}

    seen_roots: dict[str, str] = {}
    seen_phys_hashes: dict[str, str] = {}
    seen_clip_hashes: dict[str, str] = {}
    for sp in split_names:
        dig = compute_canonical_split_digest(ds_dir, sp, include_decoded_rgb=True)
        actual_splits[sp] = dig
        if dig["manifest_label_id_mismatch_count"] > 0:
            errors.append(f"{sp}: manifest/labels history_id mismatch count={dig['manifest_label_id_mismatch_count']}")
        if dig["incomplete_roots_count"] > 0:
            errors.append(f"{sp}: {dig['incomplete_roots_count']} incomplete root pairs")
        if dig["bad_lateral_pairs_count"] > 0:
            errors.append(f"{sp}: {dig['bad_lateral_pairs_count']} lateral pairs missing exact pos/neg pair")
        if dig["rgb_clips_hashed"] != dig["n_histories"]:
            errors.append(f"{sp}: RGB clip coverage mismatch ({dig['rgb_clips_hashed']}/{dig['n_histories']} clips hashed)")
        if dig["rgb_t0_mismatches"] > 0:
            errors.append(f"{sp}: {dig['rgb_t0_mismatches']} RGB t=0 mismatches inside pairs")
        # Cross-split zero-leakage checks over root_id, physics_hash, AND clip_hash
        man_p = ds_dir / "splits" / sp / "manifest.jsonl"
        for ln in man_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            m = json.loads(ln)
            rid = str(m["root_id"])
            if rid in seen_roots and seen_roots[rid] != sp:
                errors.append(f"Cross-split root_id leakage: {rid} in both '{seen_roots[rid]}' and '{sp}'")
                break
            seen_roots[rid] = sp
            ph = str(m.get("physics_hash") or "")
            if ph:
                if ph in seen_phys_hashes and seen_phys_hashes[ph] != sp:
                    errors.append(f"Cross-split physics_hash leakage: {ph} in both '{seen_phys_hashes[ph]}' and '{sp}'")
                    break
                seen_phys_hashes[ph] = sp
            ch = str(m.get("clip_hash") or "")
            if ch:
                if ch in seen_clip_hashes and seen_clip_hashes[ch] != sp:
                    errors.append(f"Cross-split clip_hash leakage: {ch} in both '{seen_clip_hashes[ch]}' and '{sp}'")
                    break
                seen_clip_hashes[ch] = sp

        ref_sp = reference.get("splits", {}).get(sp)
        if ref_sp is None:
            errors.append(f"{sp}: missing from canonical reference")
            continue
        for key in ("n_histories", "n_roots", "ids_sha256", "physics_sha256", "labels_sha256"):
            if dig.get(key) != ref_sp.get(key):
                errors.append(f"{sp}: canonical {key} mismatch (actual={dig.get(key)}, ref={ref_sp.get(key)})")
        if ref_sp.get("action_success_matrix_sha256") is not None:
            if dig.get("action_success_matrix_sha256") != ref_sp.get("action_success_matrix_sha256"):
                errors.append(
                    f"{sp}: canonical action_success_matrix_sha256 mismatch "
                    f"(actual={dig.get('action_success_matrix_sha256')}, ref={ref_sp.get('action_success_matrix_sha256')})"
                )
        rgb_diff = dig.get("decoded_rgb_sha256") != ref_sp.get("decoded_rgb_sha256")
        rgb_differences[sp] = rgb_diff
        if require_exact_rgb and rgb_diff:
            errors.append(
                f"{sp}: decoded_rgb_sha256 differs (actual={dig.get('decoded_rgb_sha256')}, ref={ref_sp.get('decoded_rgb_sha256')})"
            )

    return {
        "verified": len(errors) == 0,
        "errors": errors,
        "rgb_backend_differs": rgb_differences,
        "splits": actual_splits,
    }


def compute_action_success_matrix_sha256(labels: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 over the ordered binary `action_success` matrix, offsets, and IDs."""
    ordered = sorted(labels, key=lambda r: (str(r["root_id"]), str(r["history_id"]), str(r["variant"])))
    h = hashlib.sha256()
    for row in ordered:
        mat_rec = [
            str(row["root_id"]),
            str(row["history_id"]),
            str(row["variant"]),
            [int(x) for x in (row.get("action_offsets_mm") or [])],
            [[int(bool(b)) for b in g_vec] for g_vec in (row.get("action_success") or [])],
        ]
        h.update(json.dumps(mat_rec, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


def compute_selected_subset_digest(
    labels: list[dict[str, Any]],
    *,
    n_pairs: int | None = None,
) -> dict[str, Any]:
    """Compute canonical digest for the exact nested lateral root subset used by training/eval (P0.3A)."""
    lat = [r for r in labels if str(r.get("pair_kind", "lateral")) == "lateral"]
    uniq_roots = sorted({str(r["root_id"]) for r in lat})
    if n_pairs is not None:
        if int(n_pairs) > len(uniq_roots):
            raise ValueError(f"Requested n_pairs={n_pairs}, but split only has {len(uniq_roots)} lateral roots.")
        chosen_roots = uniq_roots[: int(n_pairs)]
    else:
        chosen_roots = uniq_roots
    root_set = set(chosen_roots)
    selected = sorted(
        (r for r in lat if str(r["root_id"]) in root_set),
        key=lambda r: (str(r["root_id"]), str(r["variant"])),
    )
    hids = [str(r["history_id"]) for r in selected]
    if len(set(hids)) != len(hids):
        raise ValueError("Duplicate history_id detected inside selected lateral subset!")
    return {
        "n_pairs": len(chosen_roots),
        "n_histories": len(selected),
        "selected_root_ids_sha256": hashlib.sha256("\n".join(chosen_roots).encode("utf-8")).hexdigest(),
        "selected_history_ids_sha256": hashlib.sha256("\n".join(hids).encode("utf-8")).hexdigest(),
        "selected_action_success_matrix_sha256": compute_action_success_matrix_sha256(selected),
    }


def verify_feature_label_alignment(
    feats: dict[str, np.ndarray],
    meta: dict[str, Any],
    labels: list[dict[str, Any]],
    *,
    expected_clip_mode: str = "full",
    expected_dataset_hash: str | None = None,
    expected_split: str | None = None,
    manifest_rows: list[dict[str, Any]] | None = None,
    full_split_history_ids: set[str] | None = None,
    expected_shards_sha256: str | None = None,
    expected_manifest_fingerprint: str | None = None,
    expected_binding_sha256: str | None = None,
    require_pinned_references: bool = False,
) -> dict[str, Any]:
    """Verify exact 1-to-1 binding between vision cache features, full manifest IDs, clip_mode, and labels (P0.3B).

    Detects missing/extra IDs (including stray extra features beyond the full split manifest), wrong
    clip_mode/dataset_hash/split, shard/fingerprint tampering, non-finite values, shape mismatches,
    and (via `feature_id_binding_sha256` & `shards_sha256`) any row permutation swapping `history A` with `B`.
    """
    errors: list[str] = []
    if str(meta.get("clip_mode")) != str(expected_clip_mode):
        errors.append(f"clip_mode mismatch: actual={meta.get('clip_mode')}, expected={expected_clip_mode}")
    if expected_dataset_hash is not None and str(meta.get("dataset_hash")) != str(expected_dataset_hash):
        errors.append(f"dataset_hash mismatch: actual={meta.get('dataset_hash')}, expected={expected_dataset_hash}")
    if expected_split is not None and str(meta.get("split")) != str(expected_split):
        errors.append(f"split mismatch: actual={meta.get('split')}, expected={expected_split}")

    ordered_labels = sorted(labels, key=lambda r: (str(r["root_id"]), str(r["history_id"])))
    label_hids = [str(r["history_id"]) for r in ordered_labels]
    if len(set(label_hids)) != len(label_hids):
        errors.append("Duplicate history_id in labels")
    label_hid_set = set(label_hids)
    feat_hid_set = set(feats.keys())
    missing_in_feats = sorted(label_hid_set - feat_hid_set)
    if missing_in_feats:
        errors.append(f"Missing {len(missing_in_feats)} label history_ids in vision cache: {missing_in_feats[:5]}")

    man_by_hid: dict[str, dict[str, Any]] = {}
    if manifest_rows is not None:
        for m in manifest_rows:
            hid = str(m["history_id"])
            if hid in man_by_hid:
                errors.append(f"Duplicate history_id '{hid}' in manifest_rows")
                break
            man_by_hid[hid] = m
        missing_in_man = sorted(label_hid_set - set(man_by_hid.keys()))
        if missing_in_man:
            errors.append(f"Missing {len(missing_in_man)} label history_ids in manifest: {missing_in_man[:5]}")

    # Strict full-cache ID equality check (rejects stray extra features such as a 401st val feature!)
    expected_full_ids = (
        set(full_split_history_ids)
        if full_split_history_ids is not None
        else (set(man_by_hid.keys()) if man_by_hid else label_hid_set)
    )
    extra_in_feats = sorted(feat_hid_set - expected_full_ids)
    missing_full_in_feats = sorted(expected_full_ids - feat_hid_set)
    if extra_in_feats:
        errors.append(f"Unexpected {len(extra_in_feats)} extra history_ids in vision cache: {extra_in_feats[:5]}")
    if missing_full_in_feats:
        errors.append(
            f"Missing {len(missing_full_in_feats)} full-split history_ids in vision cache: {missing_full_in_feats[:5]}"
        )

    expected_shape = (
        int(meta["n_time"]),
        int(meta["pool_grid"]),
        int(meta["pool_grid"]),
        int(meta["d_vis"]),
    )
    h_bind = hashlib.sha256()
    n_checked = 0
    for row in ordered_labels:
        hid = str(row["history_id"])
        arr = feats.get(hid)
        if arr is None:
            continue
        arr_c = np.ascontiguousarray(arr)
        if tuple(arr_c.shape) != expected_shape:
            errors.append(f"Feature shape mismatch for {hid}: got {tuple(arr_c.shape)}, expected {expected_shape}")
            break
        if not np.all(np.isfinite(arr_c)):
            errors.append(f"Non-finite feature values for {hid}")
            break
        f_sha = hashlib.sha256(arr_c.tobytes()).hexdigest()
        clip_hash = str(man_by_hid[hid].get("clip_hash", "")) if hid in man_by_hid else ""
        h_bind.update(
            json.dumps(
                [hid, str(row["root_id"]), str(row["variant"]), f_sha, clip_hash],
                separators=(",", ":"),
            ).encode("utf-8")
        )
        n_checked += 1

    shards_meta = meta.get("shards", {})
    h_shards = hashlib.sha256(
        json.dumps(
            sorted((str(k), str(v.get("sha256", ""))) for k, v in shards_meta.items()),
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    binding_sha = h_bind.hexdigest()
    actual_fp = str(meta.get("manifest_fingerprint") or "")

    if require_pinned_references:
        if not expected_shards_sha256:
            errors.append("Missing required pinned expected_shards_sha256 reference")
        if not expected_manifest_fingerprint:
            errors.append("Missing required pinned expected_manifest_fingerprint reference")

    if expected_shards_sha256 is not None and h_shards != str(expected_shards_sha256):
        errors.append(f"shards_sha256 mismatch: actual={h_shards}, expected={expected_shards_sha256}")
    if expected_manifest_fingerprint is not None and actual_fp != str(expected_manifest_fingerprint):
        errors.append(
            f"manifest_fingerprint mismatch: actual={actual_fp}, expected={expected_manifest_fingerprint}"
        )
    if expected_binding_sha256 is not None and binding_sha != str(expected_binding_sha256):
        errors.append(
            f"feature_id_binding_sha256 mismatch (possible feature-row permutation!): "
            f"actual={binding_sha}, expected={expected_binding_sha256}"
        )

    return {
        "verified": len(errors) == 0,
        "errors": errors,
        "n_histories_verified": n_checked,
        "n_cache_total_histories": len(feats),
        "clip_mode": meta.get("clip_mode"),
        "dataset_hash": meta.get("dataset_hash"),
        "split": meta.get("split"),
        "backbone": meta.get("backbone"),
        "hub_revision": meta.get("hub_revision"),
        "manifest_fingerprint": actual_fp,
        "shards_sha256": h_shards,
        "feature_id_binding_sha256": binding_sha,
    }
