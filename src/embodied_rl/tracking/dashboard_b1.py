"""Gate B1 scientific data, pair/clip visualizer, and live Colab monitor backend for the dashboard.

Pure stdlib + numpy/Pillow/PyYAML (zero heavy dependencies). Uses stat-keyed caching `(mtime_ns, size)`
and bounded LRU image caching so 3-second live polling stays near-zero CPU.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import yaml

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]

VALID_CLIP_MODES = ("full", "repeat_last", "repeat_first", "shuffle_frames", "reverse_frames")


def _transform_clip_for_mode(frames: np.ndarray, clip_mode: str, *, seed: int = 0) -> np.ndarray:
    """Lazy wrapper around `embodied_rl.b1.vision.transform_clip_for_mode` (avoids tracking<->b1 circular import)."""
    from embodied_rl.b1.vision import transform_clip_for_mode

    return transform_clip_for_mode(frames, clip_mode, seed=seed)


# Plan budget allocation from docs/GATE_B1_IMPLEMENTATIEPLAN.md (100 CU cap)
B1_CU_BUDGET_PLAN = {
    "total_cap_cu": 100.0,
    "phases": [
        {"id": "week2", "label": "Week 2 — V-JEPA Probe & Smoke", "cap_cu": 15.0},
        {"id": "week3", "label": "Week 3 — B1.1 & B1.2 Training", "cap_cu": 40.0},
        {"id": "week4", "label": "Week 4 — B1.3 Future Head & OOD", "cap_cu": 35.0},
        {"id": "reserve", "label": "Reserve / Reruns", "cap_cu": 10.0},
    ],
}

# Stage order for live Colab B1 smoke/probe progress bar
B1_COLAB_STAGES = [
    "unpack",
    "install",
    "pytest",
    "collect_dev",
    "audit_dev",
    "encode_dev",
    "probe_dev",
    "smoke_b1.1",
    "smoke_b1.2",
    "pack_reports",
]


class StatCache:
    """Thread-safe-enough stat-keyed cache `(path, mtime_ns, size) -> parsed value`."""

    def __init__(self, max_entries: int = 256) -> None:
        self._max = max_entries
        self._store: dict[tuple[str, str], tuple[tuple[int, int], Any]] = {}

    def _get(self, kind: str, path: Path, loader) -> Any:
        try:
            st = path.stat()
        except OSError:
            return None
        sig = (st.st_mtime_ns, st.st_size)
        key = (kind, str(path.resolve()))
        hit = self._store.get(key)
        if hit is not None and hit[0] == sig:
            return hit[1]
        val = loader(path)
        if len(self._store) >= self._max:
            # Drop oldest inserted entry
            self._store.pop(next(iter(self._store)), None)
        self._store[key] = (sig, val)
        return val

    def read_json(self, path: Path) -> Any:
        def _load(p: Path) -> Any:
            try:
                return json.loads(p.read_text(encoding="utf-8", errors="replace"))
            except (json.JSONDecodeError, OSError):
                return None

        return self._get("json", path, _load)

    def read_jsonl(self, path: Path) -> list[dict[str, Any]]:
        def _load(p: Path) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            try:
                for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            rows.append(obj)
                    except json.JSONDecodeError:
                        continue
            except OSError:
                return []
            return rows

        res = self._get("jsonl", path, _load)
        return res if res is not None else []

    def read_yaml(self, path: Path) -> Any:
        def _load(p: Path) -> Any:
            try:
                return yaml.safe_load(p.read_text(encoding="utf-8", errors="replace"))
            except (yaml.YAMLError, OSError):
                return None

        return self._get("yaml", path, _load)

    def read_text(self, path: Path) -> str | None:
        def _load(p: Path) -> str | None:
            try:
                return p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return None

        return self._get("text", path, _load)


_CACHE = StatCache()


def _safe_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _rel_or_name(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.name


def _discover_b1_rescued_reports(runs_root: Path) -> dict[str, Any]:
    """Scan `runs/b1/**` for rescued Colab smoke/probe reports, status.json, and Week 3-4 B1 runs."""
    b1_runs_dir = runs_root / "b1"
    out: dict[str, Any] = {
        "audits": [],
        "probes": [],
        "smokes": [],
        "statuses": [],
        "training_runs": [],
    }
    if not b1_runs_dir.exists():
        return out

    # Audit JSONs
    for p in sorted(b1_runs_dir.rglob("audit_*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        data = _CACHE.read_json(p)
        if isinstance(data, dict) and "splits" in data:
            out["audits"].append({"path": _rel_or_name(p, runs_root), "mtime": p.stat().st_mtime, "data": data})

    # V-JEPA probe JSONs
    for p in sorted(b1_runs_dir.rglob("vjepa_probe_*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        data = _CACHE.read_json(p)
        if isinstance(data, dict) and ("modes" in data or "full_clip" in data):
            out["probes"].append({"path": _rel_or_name(p, runs_root), "mtime": p.stat().st_mtime, "data": data})

    # Smoke reports (B1.1 / B1.2)
    for p in sorted(b1_runs_dir.rglob("smoke_report.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        data = _CACHE.read_json(p)
        if isinstance(data, dict) and "variant" in data:
            out["smokes"].append({"path": _rel_or_name(p, runs_root), "mtime": p.stat().st_mtime, "data": data})

    # Colab job status.json
    for p in sorted(b1_runs_dir.rglob("status.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        data = _CACHE.read_json(p)
        if isinstance(data, dict):
            out["statuses"].append({"path": _rel_or_name(p, runs_root), "mtime": p.stat().st_mtime, "data": data})

    # Week 3-4 B1 training/eval runs (directories with metrics.jsonl or selection.json or scorecard.md)
    seen_dirs: set[Path] = set()
    for marker in ("metrics.jsonl", "selection.json", "scorecard.md", "predictions.jsonl"):
        for p in b1_runs_dir.rglob(marker):
            rdir = p.parent.resolve()
            if rdir in seen_dirs:
                continue
            seen_dirs.add(rdir)
            metrics = _CACHE.read_jsonl(rdir / "metrics.jsonl") if (rdir / "metrics.jsonl").exists() else []
            selection = _CACHE.read_json(rdir / "selection.json") if (rdir / "selection.json").exists() else None
            cost = _CACHE.read_json(rdir / "cost.json") if (rdir / "cost.json").exists() else None
            scorecard = _CACHE.read_text(rdir / "scorecard.md") if (rdir / "scorecard.md").exists() else None
            last = metrics[-1] if metrics else {}
            out["training_runs"].append(
                {
                    "id": _rel_or_name(rdir, runs_root),
                    "name": rdir.name,
                    "mtime": max(x.stat().st_mtime for x in rdir.iterdir() if x.is_file()),
                    "n_steps": len(metrics),
                    "variant": last.get("variant") or (selection or {}).get("variant") or rdir.name,
                    "seed": last.get("seed"),
                    "has_predictions": (rdir / "predictions.jsonl").exists(),
                    "has_selection": selection is not None,
                    "has_scorecard": scorecard is not None,
                    "last_metrics": last,
                    "selection": selection,
                    "cost": cost,
                }
            )
    out["training_runs"].sort(key=lambda r: r["mtime"], reverse=True)
    return out


def _extract_hash_from_dataset_dir(ds_dir_str: str | None) -> str | None:
    if not ds_dir_str:
        return None
    parts = [p for p in Path(ds_dir_str).parts if p]
    return parts[-1] if parts else None


def evaluate_b1_gates(
    audit_report: dict[str, Any] | None,
    probe_report: dict[str, Any] | None,
    smoke_reports: list[dict[str, Any]],
    training_runs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute GO / DOUBT / KILL / PENDING traffic lights aligned with GATE_B1_IMPLEMENTATIEPLAN & Astra criteria."""
    gates: list[dict[str, Any]] = []

    # --- Gate 0: Task Ready (Dev Audit) ---
    if audit_report and isinstance(audit_report.get("splits"), dict) and audit_report["splits"]:
        split_name = "dev" if "dev" in audit_report["splits"] else next(iter(audit_report["splits"]))
        sr = audit_report["splits"][split_name]
        oracle = _safe_float(sr.get("oracle_success"))
        enh = _safe_float((sr.get("baseline_enhanced_rgb_ridge") or {}).get("overall_success"))
        rgb = _safe_float((sr.get("baseline_rgb_ridge_tracker") or {}).get("overall_success"))
        headroom = _safe_float(sr.get("headroom_over_strongest_cheap_pp"))
        if headroom is None:
            headroom = _safe_float(sr.get("headroom_over_rgb_tracker_pp"))
        shortcuts = sr.get("direction_shortcuts") or {}
        sf_dir = _safe_float(shortcuts.get("best_single_frame_direction_acc"))
        temp_dir = _safe_float(shortcuts.get("temporal_rgb_direction_acc"))
        zero_leak = bool(audit_report.get("zero_leakage_passed", False))
        t0_mis = int(sr.get("rgb_t0_mismatches", 0))
        task_ready = sr.get("task_ready")

        if task_ready is True and zero_leak and t0_mis == 0:
            status = "GO"
        elif oracle is not None and oracle >= 0.90 and zero_leak and t0_mis == 0 and (sf_dir is None or sf_dir <= 0.80):
            status = "DOUBT"
        else:
            status = "KILL"

        checks = [
            f"Oracle: {100*oracle:.1f}% (≥90%)" if oracle is not None else "Oracle: N/A",
            f"Headroom: {headroom:+.1f} pp (≥10 pp)" if headroom is not None else "Headroom: N/A",
            f"Best 1-frame dir: {100*sf_dir:.1f}% (≤80%)" if sf_dir is not None else "1-frame dir: legacy audit",
            f"Temp RGB dir: {100*temp_dir:.1f}% (≥95%)" if temp_dir is not None else f"RGB Ridge: {100*rgb:.1f}%" if rgb is not None else "RGB: N/A",
            f"t=0 mismatches: {t0_mis} | Zero-leak: {'OK' if zero_leak else 'FAIL'}",
        ]
        if enh is not None:
            checks.append(f"Enhanced RGB Ridge: {100*enh:.1f}%")
        gates.append(
            {
                "id": "gate0_task_ready",
                "title": f"Gate 0 — Task Ready ({split_name})",
                "status": status,
                "summary": "All Week 1.5 physics, shortcut & integrity checks passed."
                if status == "GO"
                else "Physics solid; check headroom / per-seed shortcut thresholds."
                if status == "DOUBT"
                else "Audit failed shortcut, headroom, or integrity gate.",
                "checks": checks,
            }
        )
    else:
        gates.append(
            {
                "id": "gate0_task_ready",
                "title": "Gate 0 — Task Ready (Dev)",
                "status": "PENDING",
                "summary": "Run `gate_b1.py audit --splits dev` to populate.",
                "checks": ["No audit_dev.json found for active dataset."],
            }
        )

    # --- Gate 1: V-JEPA 2.1 Temporal Probe (Week 2) ---
    if probe_report:
        modes = probe_report.get("modes") or {}
        full_m = modes.get("full") or probe_report.get("full_clip") or {}
        rl_m = modes.get("repeat_last") or probe_report.get("repeat_last_frame") or {}
        rf_m = modes.get("repeat_first") or {}

        def _best_bacc(m: dict[str, Any], base_key: str) -> float | None:
            vals = [
                _safe_float((m.get(base_key) or {}).get("balanced_accuracy")),
                _safe_float((m.get(f"{base_key}_full_tokens") or {}).get("balanced_accuracy")),
            ]
            valid = [v for v in vals if v is not None]
            return max(valid) if valid else None

        dir_full = _best_bacc(full_m, "obs_direction")
        spd_full = _best_bacc(full_m, "obs_speed")
        rot_full = _best_bacc(full_m, "obs_rotation")
        sf_controls = [v for v in (_best_bacc(rl_m, "obs_direction"), _best_bacc(rf_m, "obs_direction")) if v is not None]
        best_sf_ctrl = max(sf_controls) if sf_controls else None
        gain_sf_pp = (100.0 * (dir_full - best_sf_ctrl)) if (dir_full is not None and best_sf_ctrl is not None) else None

        rev = probe_report.get("time_reversal_flip_check") or {}
        rev_accs = [
            _safe_float((rev.get(k) or {}).get("reversed_matches_inverted_label_acc"))
            for k in ("summary_4d", "full_144_tokens")
        ]
        rev_best = max((v for v in rev_accs if v is not None), default=None)

        # Tier each diagnostic metric (Astra Week 2 criteria)
        tiers: list[str] = []

        def _tier(val: float | None, go_min: float, doubt_min: float) -> str:
            if val is None:
                return "PENDING"
            if val >= go_min:
                return "GO"
            if val >= doubt_min:
                return "DOUBT"
            return "KILL"

        tiers.append(_tier(dir_full, 0.90, 0.80))
        tiers.append(_tier(spd_full, 0.75, 0.60))
        tiers.append(_tier(rot_full, 0.75, 0.60))
        tiers.append(_tier(gain_sf_pp, 10.0, 5.0))
        if rev_best is not None:
            tiers.append(_tier(rev_best, 0.80, 0.65))

        if "KILL" in tiers:
            g1_status = "KILL"
        elif all(t == "GO" for t in tiers):
            g1_status = "GO"
        elif any(t in ("GO", "DOUBT") for t in tiers):
            g1_status = "DOUBT"
        else:
            g1_status = "PENDING"

        g1_checks = [
            f"Direction (best 4D/144-tok): {100*dir_full:.1f}% (GO ≥90%)" if dir_full is not None else "Direction: N/A",
            f"Speed: {100*spd_full:.1f}% (GO ≥75%)" if spd_full is not None else "Speed: N/A",
            f"Rotation: {100*rot_full:.1f}% (GO ≥75%)" if rot_full is not None else "Rotation: N/A",
            f"Gain vs strongest 1-frame ctrl: {gain_sf_pp:+.1f} pp (GO ≥+10 pp)" if gain_sf_pp is not None else "Gain vs 1-frame: N/A",
            f"Time-reversal flip acc: {100*rev_best:.1f}% (GO ≥80%)" if rev_best is not None else "Time-reversal: not encoded",
        ]
        gates.append(
            {
                "id": "gate1_vjepa_probe",
                "title": "Gate 1 — V-JEPA 2.1 Probe (70 ms)",
                "status": g1_status,
                "summary": "Frozen V-JEPA 2.1 clearly preserves motion, speed, rotation & temporal causality — GO for Qwen B1.1!"
                if g1_status == "GO"
                else "Mixed temporal signal — inspect 4D vs 144-token and repeat_first control before scaling."
                if g1_status == "DOUBT"
                else "Frozen V-JEPA 2.1 lost critical temporal signal at 70 ms — investigate window/backbone.",
                "checks": g1_checks,
            }
        )
    else:
        gates.append(
            {
                "id": "gate1_vjepa_probe",
                "title": "Gate 1 — V-JEPA 2.1 Probe (70 ms)",
                "status": "PENDING",
                "summary": "Waiting for Colab L4 `--probe-only` (`vjepa_probe_dev.json`).",
                "checks": ["Run `run_b1_colab_smoke.sh --probe-only --max-runtime 900`."],
            }
        )

    # --- Gate 2: Technical Coupling (Smoke B1.1 / B1.2) ---
    if smoke_reports:
        all_ok = all(bool(r.get("technical_coupling_passed")) for r in smoke_reports)
        any_ok = any(bool(r.get("technical_coupling_passed")) for r in smoke_reports)
        g2_status = "GO" if all_ok else ("DOUBT" if any_ok else "KILL")
        g2_checks = []
        for r in smoke_reports:
            v = r.get("variant", "?")
            u95 = r.get("reached_95pct_at_update")
            kv = _safe_float(r.get("kv_cache_vs_full_max_diff"))
            rl = _safe_float(r.get("reload_max_diff"))
            vram = _safe_float(r.get("peak_vram_reserved_gb"))
            g2_checks.append(
                f"{v}: {'PASS' if r.get('technical_coupling_passed') else 'FAIL'} | "
                f"95%@upd={u95 if u95 is not None else 'no'} | kvΔ={kv if kv is not None else '-'} | "
                f"reloadΔ={rl if rl is not None else '-'} | VRAM={vram if vram is not None else '-'} GB"
            )
        gates.append(
            {
                "id": "gate2_smoke",
                "title": "Gate 2 — Qwen Technical Coupling",
                "status": g2_status,
                "summary": "Projector gradients, 32-sample overfit, KV-cache parity, and reload verified."
                if g2_status == "GO"
                else "One or more smoke variants failed technical coupling checks.",
                "checks": g2_checks,
            }
        )
    else:
        gates.append(
            {
                "id": "gate2_smoke",
                "title": "Gate 2 — Qwen Technical Coupling",
                "status": "PENDING",
                "summary": "Waiting for B1.1 / B1.2 smoke test after Gate 1 passes.",
                "checks": ["32-sample overfit ≥95%, KV-cache diff <0.05, reload diff <1e-3, VRAM headroom ≥2 GiB."],
            }
        )

    # --- Gate 3 & 4: Week 3-4 Training & OOD Generalization ---
    if training_runs:
        best_val = max((_safe_float(r["last_metrics"].get("val_task_success")) or -1.0) for r in training_runs)
        best_dir = max((_safe_float(r["last_metrics"].get("val_dir_bacc")) or -1.0) for r in training_runs)
        g3_status = "GO" if best_dir >= 0.90 else ("DOUBT" if best_dir >= 0.80 else "PENDING")
        gates.append(
            {
                "id": "gate3_visual_coupling",
                "title": "Gate 3 — Visual Coupling (Val)",
                "status": g3_status,
                "summary": f"{len(training_runs)} B1 run(s) detected; best val dir={100*best_dir:.1f}%."
                if best_dir >= 0
                else f"{len(training_runs)} B1 run(s) detected; awaiting validation metrics.",
                "checks": [
                    f"Best val task success: {100*best_val:.1f}%" if best_val >= 0 else "Val task success: pending",
                    "Target: dir ≥90%, speed/rot ≥75%, ≥+10 pp over repeat_last.",
                ],
            }
        )
        sel_runs = [r for r in training_runs if r.get("selection")]
        if sel_runs:
            sel = sel_runs[0]["selection"] or {}
            ood_gain = _safe_float(sel.get("ood_gain_over_cheap_pp"))
            ci_lo = _safe_float(sel.get("bootstrap_ci95_low_pp"))
            g4_status = "GO" if (ood_gain is not None and ood_gain >= 5.0 and (ci_lo is None or ci_lo > 0)) else "DOUBT"
            gates.append(
                {
                    "id": "gate4_ood",
                    "title": "Gate 4 — OOD Advantage & B1.3",
                    "status": g4_status,
                    "summary": f"Frozen selection found (`{sel_runs[0]['name']}`).",
                    "checks": [
                        f"OOD gain vs cheap baseline: {ood_gain:+.2f} pp (target ≥+5 pp)" if ood_gain is not None else "OOD gain: see scorecard.md",
                        f"Bootstrap 95% CI low: {ci_lo:+.2f} pp" if ci_lo is not None else "CI: see scorecard.md",
                    ],
                }
            )
        else:
            gates.append(
                {
                    "id": "gate4_ood",
                    "title": "Gate 4 — OOD Advantage & B1.3",
                    "status": "PENDING",
                    "summary": "Awaiting frozen `selection.json` + blind `test_ood` evaluation.",
                    "checks": ["Primary target: ≥+5 pp OOD over locked cheap baseline, CI95 > 0, ≥2/3 seeds."],
                }
            )
    else:
        gates.append(
            {
                "id": "gate3_visual_coupling",
                "title": "Gate 3 — Visual Coupling (Val)",
                "status": "PENDING",
                "summary": "Week 3: B1.1 (frozen Qwen) & B1.2 (Qwen + LoRA) training.",
                "checks": ["Target: dir ≥90%, speed/rot ≥75%, ≥+10 pp over repeat_last control."],
            }
        )
        gates.append(
            {
                "id": "gate4_ood",
                "title": "Gate 4 — OOD Advantage & B1.3",
                "status": "PENDING",
                "summary": "Week 3-4: 3-seed OOD aspect-ratio + paraphrase evaluation & B1.3 future head.",
                "checks": ["Target: ≥+5 pp OOD over cheap baseline, 95% bootstrap CI > 0, B1.3 ≥+3 pp over B1.2."],
            }
        )

    return gates


def build_b1_overview(runs_root: Path, data_root: Path) -> dict[str, Any]:
    """Build complete Gate B1 overview combining local `data/b1/*` and rescued `runs/b1/**` reports."""
    rescued = _discover_b1_rescued_reports(runs_root)
    b1_data_dir = data_root / "b1"
    datasets: dict[str, dict[str, Any]] = {}

    if b1_data_dir.exists():
        for d in sorted(b1_data_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if not d.is_dir():
                continue
            ds_hash = d.name
            cfg_snap = _CACHE.read_yaml(d / "config_snapshot.yaml") if (d / "config_snapshot.yaml").exists() else None
            splits_dir = d / "splits"
            splits: list[str] = []
            if splits_dir.exists():
                splits = sorted(p.name for p in splits_dir.iterdir() if p.is_dir() and (p / "labels.jsonl").exists())

            audits: dict[str, dict[str, Any]] = {}
            for ap in sorted(d.glob("audit_*.json")):
                ad = _CACHE.read_json(ap)
                if isinstance(ad, dict):
                    audits[ap.stem[len("audit_") :]] = ad

            probes: dict[str, dict[str, Any]] = {}
            for pp in sorted(d.glob("vjepa_probe_*.json")):
                pd = _CACHE.read_json(pp)
                if isinstance(pd, dict):
                    probes[pp.stem[len("vjepa_probe_") :]] = pd

            sweeps: list[dict[str, Any]] = []
            for sp in sorted(d.glob("*sweep*.json")):
                sd = _CACHE.read_json(sp)
                if sd is not None:
                    sweeps.append({"file": sp.name, "data": sd})

            vid = (cfg_snap or {}).get("video") or {}
            hist_ms = vid.get("history_times_ms") or []
            window_ms = abs(int(hist_ms[0])) if hist_ms else None
            datasets[ds_hash] = {
                "hash": ds_hash,
                "path": str(d),
                "has_local_clips": bool(splits),
                "splits": splits,
                "window_ms": window_ms,
                "history_hz": vid.get("history_hz"),
                "img_size": vid.get("img_size"),
                "mtime": d.stat().st_mtime,
                "audits": audits,
                "probes": probes,
                "sweeps": sweeps,
                "config_snapshot": cfg_snap,
            }

    # Merge rescued Colab audits & probes into matching dataset hash (or create virtual entry)
    for item in rescued["audits"]:
        ad = item["data"]
        h = ad.get("dataset_hash") or _extract_hash_from_dataset_dir(ad.get("dataset_dir")) or "colab_rescued"
        ds = datasets.setdefault(
            h,
            {
                "hash": h,
                "path": ad.get("dataset_dir", ""),
                "has_local_clips": False,
                "splits": list((ad.get("splits") or {}).keys()),
                "window_ms": None,
                "history_hz": None,
                "img_size": None,
                "mtime": item["mtime"],
                "audits": {},
                "probes": {},
                "sweeps": [],
                "config_snapshot": None,
            },
        )
        tag = "_".join(ad.get("splits_audited") or ["dev"])
        if tag not in ds["audits"]:
            ds["audits"][tag] = ad
            ds["rescued_audit_source"] = item["path"]

    for item in rescued["probes"]:
        pd = item["data"]
        h = _extract_hash_from_dataset_dir(pd.get("dataset_dir")) or "colab_rescued"
        # If local dataset has matching hash, attach directly; otherwise attach to most recent dataset with same split or virtual
        ds = datasets.setdefault(
            h,
            {
                "hash": h,
                "path": pd.get("dataset_dir", ""),
                "has_local_clips": False,
                "splits": [pd.get("split", "dev")],
                "window_ms": None,
                "history_hz": None,
                "img_size": None,
                "mtime": item["mtime"],
                "audits": {},
                "probes": {},
                "sweeps": [],
                "config_snapshot": None,
            },
        )
        split_k = str(pd.get("split") or "dev")
        if split_k not in ds["probes"]:
            ds["probes"][split_k] = pd
            ds["rescued_probe_source"] = item["path"]

    # Order datasets: prefer those with 70ms / probes / newest mtime
    ds_list = sorted(
        datasets.values(),
        key=lambda d: (bool(d["probes"]), d.get("window_ms") == 70, d["mtime"]),
        reverse=True,
    )

    # Compute gates for the primary active dataset
    primary_ds = ds_list[0] if ds_list else None
    primary_audit = None
    primary_probe = None
    if primary_ds:
        primary_audit = primary_ds["audits"].get("dev") or next(iter(primary_ds["audits"].values()), None)
        primary_probe = primary_ds["probes"].get("dev") or next(iter(primary_ds["probes"].values()), None)

    smoke_datas = [s["data"] for s in rescued["smokes"]]
    gates = evaluate_b1_gates(primary_audit, primary_probe, smoke_datas, rescued["training_runs"])

    # Slim dataset list for overview payload (keep full audits/probes accessible via /api/b1/dataset)
    ds_summaries = []
    for d in ds_list:
        dev_audit = d["audits"].get("dev") or next(iter(d["audits"].values()), None)
        dev_sr = ((dev_audit or {}).get("splits") or {}).get("dev") if dev_audit else None
        ds_summaries.append(
            {
                "hash": d["hash"],
                "window_ms": d["window_ms"],
                "history_hz": d["history_hz"],
                "img_size": d["img_size"],
                "splits": d["splits"],
                "has_local_clips": d["has_local_clips"],
                "audit_tags": sorted(d["audits"].keys()),
                "probe_splits": sorted(d["probes"].keys()),
                "task_ready": dev_sr.get("task_ready") if dev_sr else None,
                "oracle_success": dev_sr.get("oracle_success") if dev_sr else None,
                "mtime": d["mtime"],
            }
        )

    return {
        "datasets": ds_summaries,
        "primary_hash": primary_ds["hash"] if primary_ds else None,
        "gates": gates,
        "smokes": rescued["smokes"],
        "statuses": rescued["statuses"][:5],
        "training_runs": rescued["training_runs"],
        "cu_plan": B1_CU_BUDGET_PLAN,
    }


def get_b1_dataset_detail(runs_root: Path, data_root: Path, ds_hash: str) -> dict[str, Any] | None:
    """Return full audits, probes, sweeps, and config snapshot for a given `dataset_hash`."""
    ov = build_b1_overview(runs_root, data_root)
    b1_data_dir = (data_root / "b1" / ds_hash).resolve()
    allowed_base = (data_root / "b1").resolve()
    rescued = _discover_b1_rescued_reports(runs_root)

    audits: dict[str, Any] = {}
    probes: dict[str, Any] = {}
    sweeps: list[dict[str, Any]] = []
    splits: list[str] = []
    cfg_snap = None
    has_local = False

    if b1_data_dir.is_relative_to(allowed_base) and b1_data_dir.is_dir():
        has_local = True
        cfg_snap = _CACHE.read_yaml(b1_data_dir / "config_snapshot.yaml")
        sp_dir = b1_data_dir / "splits"
        if sp_dir.exists():
            splits = sorted(p.name for p in sp_dir.iterdir() if p.is_dir() and (p / "labels.jsonl").exists())
        for ap in sorted(b1_data_dir.glob("audit_*.json")):
            ad = _CACHE.read_json(ap)
            if isinstance(ad, dict):
                audits[ap.stem[len("audit_") :]] = ad
        for pp in sorted(b1_data_dir.glob("vjepa_probe_*.json")):
            pd = _CACHE.read_json(pp)
            if isinstance(pd, dict):
                probes[pp.stem[len("vjepa_probe_") :]] = pd
        for sp in sorted(b1_data_dir.glob("*sweep*.json")):
            sd = _CACHE.read_json(sp)
            if sd is not None:
                sweeps.append({"file": sp.name, "data": sd})

    for item in rescued["audits"]:
        ad = item["data"]
        h = ad.get("dataset_hash") or _extract_hash_from_dataset_dir(ad.get("dataset_dir")) or "colab_rescued"
        if h == ds_hash:
            tag = "_".join(ad.get("splits_audited") or ["dev"])
            audits.setdefault(tag, ad)

    for item in rescued["probes"]:
        pd = item["data"]
        h = _extract_hash_from_dataset_dir(pd.get("dataset_dir")) or "colab_rescued"
        if h == ds_hash:
            split_k = str(pd.get("split") or "dev")
            probes.setdefault(split_k, pd)

    if not has_local and not audits and not probes:
        return None

    dev_audit = audits.get("dev") or next(iter(audits.values()), None)
    dev_probe = probes.get("dev") or next(iter(probes.values()), None)
    smoke_datas = [s["data"] for s in rescued["smokes"]]
    gates = evaluate_b1_gates(dev_audit, dev_probe, smoke_datas, ov["training_runs"])

    return {
        "hash": ds_hash,
        "has_local_clips": has_local,
        "splits": splits,
        "audits": audits,
        "probes": probes,
        "sweeps": sweeps,
        "config_snapshot": cfg_snap,
        "gates": gates,
    }


def _load_predictions_index(runs_root: Path, run_rel: str | None) -> dict[tuple[str, int], dict[str, Any]]:
    """Optional index `(history_id, goal_idx) -> prediction record` from a B1 run's `predictions.jsonl`."""
    if not run_rel:
        return {}
    p = (runs_root / run_rel / "predictions.jsonl").resolve()
    if not p.is_relative_to(runs_root.resolve()) or not p.exists():
        return {}
    rows = _CACHE.read_jsonl(p)
    idx: dict[tuple[str, int], dict[str, Any]] = {}
    for r in rows:
        hid = str(r.get("history_id") or "")
        gname = str(r.get("goal_name") or "")
        gidx = int(r["goal_idx"]) if "goal_idx" in r else (0 if gname == "upper" else 1)
        if hid:
            idx[(hid, gidx)] = r
    return idx


def list_b1_pairs(
    runs_root: Path,
    data_root: Path,
    ds_hash: str,
    split_name: str,
    *,
    page: int = 0,
    limit: int = 40,
    pair_kind: str = "all",
    shape: str = "all",
    disjoint_only: bool = False,
    search: str = "",
    run_rel: str | None = None,
) -> dict[str, Any] | None:
    """Return paginated lightweight pair rows for the interactive B1 Pair & 49-Action Inspector."""
    split_dir = (data_root / "b1" / ds_hash / "splits" / split_name).resolve()
    if not split_dir.is_relative_to((data_root / "b1").resolve()) or not (split_dir / "labels.jsonl").exists():
        return None

    labels = _CACHE.read_jsonl(split_dir / "labels.jsonl")
    preds_idx = _load_predictions_index(runs_root, run_rel)

    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    shapes_seen: set[str] = set()
    for r in labels:
        rid = str(r.get("root_id") or "")
        var = str(r.get("variant") or "")
        if not rid or not var:
            continue
        grouped.setdefault(rid, {})[var] = r
        if r.get("shape_name"):
            shapes_seen.add(str(r["shape_name"]))

    items: list[dict[str, Any]] = []
    q = search.strip().lower()
    for rid, vmap in sorted(grouped.items()):
        pos = vmap.get("pos") or next(iter(vmap.values()))
        neg = vmap.get("neg")
        pk = str(pos.get("pair_kind") or "lateral")
        sh = str(pos.get("shape_name") or "id_block")
        if pair_kind != "all" and pk != pair_kind:
            continue
        if shape != "all" and sh != shape:
            continue
        if q and q not in rid.lower() and q not in sh.lower():
            continue

        disjoint_goals: list[bool] = []
        solvable_pos = [bool(any(g)) for g in pos.get("action_success", [])]
        solvable_neg = [bool(any(g)) for g in neg.get("action_success", [])] if neg else []
        if neg:
            for sp, sn in zip(pos.get("action_success", []), neg.get("action_success", [])):
                sp_a = np.asarray(sp, dtype=bool)
                sn_a = np.asarray(sn, dtype=bool)
                disjoint_goals.append(bool(sp_a.any() and sn_a.any() and not np.any(sp_a & sn_a)))
        is_disjoint = bool(disjoint_goals and all(disjoint_goals))
        if disjoint_only and not is_disjoint:
            continue

        hs = pos.get("hidden_state") or {}
        pred_ok: list[bool] = []
        if preds_idx:
            for var_rec in (pos, neg):
                if not var_rec:
                    continue
                for g_idx in range(len(var_rec.get("action_success", []))):
                    pr = preds_idx.get((str(var_rec["history_id"]), g_idx))
                    if pr is not None and "chosen_success" in pr:
                        pred_ok.append(bool(pr["chosen_success"]))

        items.append(
            {
                "root_id": rid,
                "pair_kind": pk,
                "shape_name": sh,
                "has_pair": bool(pos and neg),
                "vy_abs": round(abs(float(hs.get("vy", 0.0))), 3),
                "omega": round(float(hs.get("omega", 0.0)), 2),
                "y_mm": round(1000.0 * float(hs.get("y", 0.0)), 1),
                "solvable_pos": solvable_pos,
                "solvable_neg": solvable_neg,
                "disjoint_by_goal": disjoint_goals,
                "all_disjoint": is_disjoint,
                "pred_success_rate": round(sum(pred_ok) / len(pred_ok), 2) if pred_ok else None,
            }
        )

    total = len(items)
    lim = max(1, min(limit, 200))
    pg = max(0, page)
    start = pg * lim
    return {
        "dataset_hash": ds_hash,
        "split": split_name,
        "total": total,
        "page": pg,
        "limit": lim,
        "shapes": sorted(shapes_seen),
        "items": items[start : start + lim],
    }


def get_b1_pair_detail(
    runs_root: Path,
    data_root: Path,
    ds_hash: str,
    split_name: str,
    root_id: str,
    *,
    run_rel: str | None = None,
) -> dict[str, Any] | None:
    """Return full pair details, 49-action success/cross tables, and verified t=0 pixel diff."""
    split_dir = (data_root / "b1" / ds_hash / "splits" / split_name).resolve()
    if not split_dir.is_relative_to((data_root / "b1").resolve()) or not (split_dir / "labels.jsonl").exists():
        return None

    labels = _CACHE.read_jsonl(split_dir / "labels.jsonl")
    manifest = _CACHE.read_jsonl(split_dir / "manifest.jsonl")
    man_by_hid = {str(r["history_id"]): r for r in manifest}
    preds_idx = _load_predictions_index(runs_root, run_rel)

    variants: dict[str, dict[str, Any]] = {}
    for r in labels:
        if str(r.get("root_id")) == root_id:
            var = str(r.get("variant") or "pos")
            hid = str(r["history_id"])
            man = man_by_hid.get(hid, {})
            pred_goals: list[dict[str, Any] | None] = []
            for g_idx in range(len(r.get("action_success", []))):
                pr = preds_idx.get((hid, g_idx))
                pred_goals.append(
                    {
                        "chosen_offset_mm": pr.get("chosen_offset_mm"),
                        "chosen_success": pr.get("chosen_success"),
                        "scores_49": pr.get("scores_49"),
                    }
                    if pr
                    else None
                )
            variants[var] = {
                "history_id": hid,
                "variant": var,
                "pair_kind": r.get("pair_kind"),
                "shape_name": r.get("shape_name"),
                "clip_file": man.get("clip_file"),
                "clip_hash": man.get("clip_hash"),
                "hidden_state": r.get("hidden_state"),
                "obs_labels": r.get("obs_labels"),
                "action_offsets_mm": r.get("action_offsets_mm", []),
                "action_success": r.get("action_success", []),
                "action_crossed": r.get("action_crossed", []),
                "action_cross_y_m": r.get("action_cross_y_m", []),
                "action_cross_time_ms": r.get("action_cross_time_ms", []),
                "predictions": pred_goals,
            }

    if not variants:
        return None

    # Compute exact live t=0 pixel diff and read frame timestamps from clips
    t0_max_pixel_diff: int | None = None
    t0_mean_pixel_diff: float | None = None
    full_clip_max_diff: int | None = None
    times_ms: list[int] = []
    n_frames = 8
    pos_v = variants.get("pos")
    neg_v = variants.get("neg")

    def _load_clip(v: dict[str, Any] | None) -> tuple[np.ndarray | None, list[int]]:
        if not v or not v.get("clip_file"):
            return None, []
        cp = (split_dir / str(v["clip_file"])).resolve()
        if not cp.is_relative_to(split_dir) or not cp.exists():
            return None, []
        with np.load(cp) as arr:
            frames = arr["frames"]
            tms = [int(x) for x in arr["times_ms"].tolist()] if "times_ms" in arr else []
            return frames, tms

    f_pos, t_pos = _load_clip(pos_v)
    f_neg, t_neg = _load_clip(neg_v)
    if t_pos:
        times_ms = t_pos
    elif t_neg:
        times_ms = t_neg
    if f_pos is not None:
        n_frames = int(f_pos.shape[0])
    elif f_neg is not None:
        n_frames = int(f_neg.shape[0])

    if f_pos is not None and f_neg is not None and f_pos.shape == f_neg.shape:
        diff_t0 = np.abs(f_pos[-1].astype(np.int16) - f_neg[-1].astype(np.int16))
        t0_max_pixel_diff = int(diff_t0.max())
        t0_mean_pixel_diff = round(float(diff_t0.mean()), 6)
        full_clip_max_diff = int(np.abs(f_pos.astype(np.int16) - f_neg.astype(np.int16)).max())

    return {
        "dataset_hash": ds_hash,
        "split": split_name,
        "root_id": root_id,
        "n_frames": n_frames,
        "times_ms": times_ms,
        "t0_max_pixel_diff": t0_max_pixel_diff,
        "t0_mean_pixel_diff": t0_mean_pixel_diff,
        "full_clip_max_diff": full_clip_max_diff,
        "variants": variants,
    }


@lru_cache(maxsize=160)
def _render_clip_png_cached(clip_path_str: str, mtime_ns: int, frame_spec: str, clip_mode: str, seed: int) -> bytes:
    """LRU-cached PNG renderer for individual frames, motion ghost overlays, and temporal diff maps."""
    if Image is None:
        raise RuntimeError("Pillow is not installed")
    with np.load(clip_path_str) as arr:
        frames = arr["frames"]  # (T, H, W, 3) uint8
    if clip_mode in VALID_CLIP_MODES and clip_mode != "full":
        frames = _transform_clip_for_mode(frames, clip_mode, seed=seed)

    if frame_spec == "ghost":
        # Blend earlier frames (-70..-10 ms) with subtle cool->warm motion trail onto t=0 final frame
        base = frames[-1].astype(np.float32)
        t_len = frames.shape[0]
        acc = base.copy()
        for t in range(t_len - 1):
            frac = (t + 1) / max(t_len, 1)
            f_t = frames[t].astype(np.float32)
            diff_mask = (np.abs(f_t - base).max(axis=-1, keepdims=True) > 14.0).astype(np.float32)
            alpha = (0.14 + 0.34 * frac) * diff_mask
            # Tint early frames cyan-blue and later frames warm amber for instant direction reading
            tint = np.array([1.0 + 0.25 * frac, 1.0, 1.0 + 0.45 * (1.0 - frac)], dtype=np.float32)
            acc = acc * (1.0 - alpha) + np.clip(f_t * tint, 0, 255) * alpha
        img = Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8))
    elif frame_spec == "diff":
        diff = np.abs(frames[-1].astype(np.int16) - frames[0].astype(np.int16))
        amp = np.clip(diff * 5, 0, 255).astype(np.uint8)
        img = Image.fromarray(amp)
    else:
        idx = max(0, min(int(frame_spec), frames.shape[0] - 1))
        img = Image.fromarray(frames[idx])

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def render_b1_clip_png(
    data_root: Path,
    ds_hash: str,
    split_name: str,
    history_id: str,
    frame_spec: str,
    *,
    clip_mode: str = "full",
) -> bytes | None:
    """Resolve and render a PNG frame (`0..7`, `ghost`, or `diff`) for a Gate B1 clip."""
    if Image is None:
        return None
    if clip_mode not in VALID_CLIP_MODES:
        clip_mode = "full"
    split_dir = (data_root / "b1" / ds_hash / "splits" / split_name).resolve()
    if not split_dir.is_relative_to((data_root / "b1").resolve()):
        return None
    clip_path = (split_dir / "clips" / f"{history_id}.npz").resolve()
    if not clip_path.is_relative_to(split_dir) or not clip_path.exists():
        return None
    if frame_spec not in ("ghost", "diff"):
        try:
            int(frame_spec)
        except ValueError:
            return None
    seed = int(hashlib.sha256(history_id.encode("utf-8")).hexdigest()[:8], 16)
    return _render_clip_png_cached(str(clip_path), clip_path.stat().st_mtime_ns, frame_spec, clip_mode, seed)


def get_b1_training_run_detail(runs_root: Path, rel_path: str) -> dict[str, Any] | None:
    """Load full metrics, selection, cost, and scorecard for a Week 3-4 Gate B1 training run."""
    target = (runs_root / rel_path).resolve()
    if not target.is_relative_to(runs_root.resolve()) or not target.is_dir():
        return None
    return {
        "id": rel_path,
        "name": target.name,
        "metrics": _CACHE.read_jsonl(target / "metrics.jsonl") if (target / "metrics.jsonl").exists() else [],
        "selection": _CACHE.read_json(target / "selection.json") if (target / "selection.json").exists() else None,
        "cost": _CACHE.read_json(target / "cost.json") if (target / "cost.json").exists() else None,
        "scorecard_md": _CACHE.read_text(target / "scorecard.md") if (target / "scorecard.md").exists() else None,
    }


def _parse_live_colab_log(log_text: str) -> dict[str, Any]:
    """Extract live stage progression, progress counters, and errors from Colab smoke/RLVR logs."""
    completed: list[str] = []
    active_stage: str | None = None
    progress_note: str = ""
    errors: list[str] = []
    gpu_line: str = ""
    ckpt_sha: str = ""

    patterns = [
        ("unpack", r"tar -xzf|Unpack|Extracting"),
        ("install", r"pip install|Installing Python dependencies"),
        ("pytest", r"pytest|passed in [\d.]+s"),
        ("collect_dev", r"collect --split dev|\[GateB1/collect"),
        ("audit_dev", r"audit --splits dev|\[GateB1/audit"),
        ("encode_dev", r"encode --split dev|\[GateB1/encode"),
        ("probe_dev", r"probe --split dev|\[GateB1/probe|V-JEPA 2\.1 Dev Probe"),
        ("smoke_b1.1", r"smoke --variant b1\.1|\[GateB1/smoke:b1\.1\]"),
        ("smoke_b1.2", r"smoke --variant b1\.2|\[GateB1/smoke:b1\.2\]"),
        ("pack_reports", r"b1_smoke_reports\.tar\.gz|\[GateB1/colab\] Done"),
    ]
    seen_stages: list[str] = []
    for line in log_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if "NVIDIA " in s and not gpu_line:
            gpu_line = s
        m_sha = re.search(r"sha256=([0-9a-fA-F]{64})", s)
        if m_sha:
            ckpt_sha = m_sha.group(1)
        if any(k in s for k in ("[ERROR]", "Traceback", "RuntimeError", "ValueError", "FAILED", "CU GUARD ERROR")):
            errors.append(s[:180])
        for st_name, pat in patterns:
            if re.search(pat, s):
                if st_name not in seen_stages:
                    seen_stages.append(st_name)
                active_stage = st_name
                if "[GateB1/" in s or "passed in" in s or "Loaded & verified" in s:
                    progress_note = s[:140]

    if len(seen_stages) > 1:
        completed = seen_stages[:-1]
    if "pack_reports" in seen_stages and not errors:
        completed = seen_stages

    return {
        "stages_seen": seen_stages,
        "stages_completed": completed,
        "active_stage": active_stage,
        "progress_note": progress_note,
        "gpu": gpu_line,
        "checkpoint_sha256": ckpt_sha,
        "errors": errors[-5:],
    }


def build_colab_status(runs_root: Path) -> dict[str, Any]:
    """Aggregate Colab `status.json`, CU ledger entries, and live log files."""
    statuses: list[dict[str, Any]] = []
    if runs_root.exists():
        for p in sorted(runs_root.rglob("status.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:10]:
            data = _CACHE.read_json(p)
            if isinstance(data, dict):
                statuses.append(
                    {
                        "path": _rel_or_name(p, runs_root),
                        "mtime": p.stat().st_mtime,
                        "data": data,
                    }
                )

    # Discover .log files (prioritize runs/b1/*.log and runs/*_colab.log)
    logs: list[dict[str, Any]] = []
    if runs_root.exists():
        for p in sorted(runs_root.rglob("*.log"), key=lambda x: x.stat().st_mtime, reverse=True)[:25]:
            try:
                st = p.stat()
            except OSError:
                continue
            rel = _rel_or_name(p, runs_root)
            # Parse live stage hint from tail of log (up to 64 KB)
            parsed = None
            if "b1" in rel.lower() or "smoke" in rel.lower():
                tail_res = tail_log_file(runs_root, rel, offset=None, max_bytes=65536)
                if tail_res:
                    parsed = _parse_live_colab_log("\n".join(tail_res["lines"]))
            logs.append(
                {
                    "path": rel,
                    "size": st.st_size,
                    "mtime": st.st_mtime,
                    "live_stages": parsed,
                }
            )

    # CU Ledger (runs/b1/cu_ledger.jsonl)
    ledger_path = runs_root / "b1" / "cu_ledger.jsonl"
    ledger_rows = _CACHE.read_jsonl(ledger_path) if ledger_path.exists() else []
    spent_total = sum(float(_safe_float(r.get("cu_spent")) or 0.0) for r in ledger_rows)
    spent_by_phase: dict[str, float] = {}
    for r in ledger_rows:
        ph = str(r.get("phase") or "week2")
        spent_by_phase[ph] = round(spent_by_phase.get(ph, 0.0) + float(_safe_float(r.get("cu_spent")) or 0.0), 3)

    return {
        "statuses": statuses,
        "logs": logs,
        "stage_order": B1_COLAB_STAGES,
        "cu_budget": {
            "plan": B1_CU_BUDGET_PLAN,
            "spent_total_cu": round(spent_total, 3),
            "spent_by_phase": spent_by_phase,
            "entries": ledger_rows[-20:],
        },
    }


def tail_log_file(
    runs_root: Path,
    rel_path: str,
    *,
    offset: int | None = None,
    max_bytes: int = 65536,
) -> dict[str, Any] | None:
    """Incrementally read a log file inside `runs_root` using byte offsets."""
    target = (runs_root / rel_path).resolve()
    if not target.is_relative_to(runs_root.resolve()) or not target.is_file():
        return None
    try:
        st = target.stat()
    except OSError:
        return None

    size = st.st_size
    cap = max(1024, min(max_bytes, 262144))
    reset = False
    if offset is None or offset < 0:
        start = max(0, size - cap)
        truncated = start > 0
    elif offset > size:
        # Log file was truncated / recreated for a new run
        start = max(0, size - cap)
        truncated = start > 0
        reset = True
    else:
        start = offset
        truncated = False

    read_len = min(size - start, cap)
    chunk = b""
    if read_len > 0:
        with target.open("rb") as f:
            f.seek(start)
            chunk = f.read(read_len)
    new_offset = start + len(chunk)
    text = chunk.decode("utf-8", errors="replace")
    lines = text.splitlines()
    return {
        "path": rel_path,
        "offset": new_offset,
        "size": size,
        "mtime": st.st_mtime,
        "truncated": truncated,
        "reset": reset,
        "lines": lines,
    }
