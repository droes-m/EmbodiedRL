#!/usr/bin/env python3
"""Gate B2 CLI (`smoke`, `train`, `eval`) for Frozen Qwen3-4B Direct Action Policy."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

from embodied_rl.b1.dataset import get_dataset_dir, verify_feature_label_alignment
from embodied_rl.b1.train import select_nested_lateral_records
from embodied_rl.b1.vision import load_split_manifest, load_vision_cache, resolve_vision_cache_dir
from embodied_rl.b2.evaluate import evaluate_b2_full_suite
from embodied_rl.b2.model import GateB2QwenPolicy
from embodied_rl.b2.prompts import load_b2_config
from embodied_rl.b2.train import run_b2_coupling_smoke, train_b2_policy


def _load_reference_per_root_maps(
    b1_baselines_path: Path | None,
    b12_cost_path: Path | None,
    *,
    strict: bool = True,
) -> dict[str, dict[str, float]]:
    refs: dict[str, dict[str, float]] = {}
    if b1_baselines_path is not None:
        if not b1_baselines_path.exists():
            if strict:
                raise FileNotFoundError(f"Requested --b1-baselines reference missing: {b1_baselines_path}")
        else:
            doc = json.loads(b1_baselines_path.read_text(encoding="utf-8"))
            found_base = 0
            for k, v in doc.get("baselines", {}).items():
                if isinstance(v, dict):
                    prs = v.get("per_root_success") or (
                        v.get("task_metrics", {}).get("per_root_success")
                        if isinstance(v.get("task_metrics"), dict)
                        else None
                    )
                    if isinstance(prs, dict) and len(prs) > 0:
                        refs[str(k)] = {str(rk): float(rv) for rk, rv in prs.items()}
                        found_base += 1
            if strict and found_base == 0:
                raise ValueError(f"Requested --b1-baselines contained 0 per_root_success maps: {b1_baselines_path}")
    if b12_cost_path is not None:
        if not b12_cost_path.exists():
            if strict:
                raise FileNotFoundError(f"Requested --b12-cost reference missing: {b12_cost_path}")
        else:
            doc = json.loads(b12_cost_path.read_text(encoding="utf-8"))
            prs = doc.get("last_val_report", {}).get("task_metrics", {}).get("per_root_success")
            if isinstance(prs, dict):
                refs["b1.2_rank"] = {str(rk): float(rv) for rk, rv in prs.items()}
            elif strict:
                raise ValueError(f"Requested --b12-cost missing last_val_report.task_metrics.per_root_success: {b12_cost_path}")
    return refs


def cmd_smoke(args: argparse.Namespace) -> int:
    b2_cfg, ds_cfg = load_b2_config(args.config)
    ds_dir = get_dataset_dir(ds_cfg)
    clip_mode = str(b2_cfg["training"].get("clip_mode", "full"))
    n_pairs = int(b2_cfg["training"].get("n_pairs", 250))

    tr_lbl = [json.loads(ln) for ln in (ds_dir / "splits/train/labels.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    va_lbl = [json.loads(ln) for ln in (ds_dir / "splits/val/labels.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    sel_tr, _ = select_nested_lateral_records(tr_lbl, n_pairs=n_pairs)
    tr_feats, tr_meta = load_vision_cache(resolve_vision_cache_dir(ds_cfg, "train", clip_mode=clip_mode, out_dir=ds_dir), verify_checksums=True)
    va_feats, va_meta = load_vision_cache(resolve_vision_cache_dir(ds_cfg, "val", clip_mode=clip_mode, out_dir=ds_dir), verify_checksums=True)

    tr_al = verify_feature_label_alignment(tr_feats, tr_meta, sel_tr, expected_clip_mode=clip_mode, expected_split="train", manifest_rows=load_split_manifest(ds_dir, "train"))
    va_al = verify_feature_label_alignment(va_feats, va_meta, va_lbl, expected_clip_mode=clip_mode, expected_split="val", manifest_rows=load_split_manifest(ds_dir, "val"))
    if not tr_al["verified"] or not va_al["verified"]:
        raise RuntimeError(f"Feature alignment failed: train={tr_al['errors']}, val={va_al['errors']}")

    out_dir = Path(args.out_dir or (Path(b2_cfg.get("runs_root", "runs/b2")) / "smoke_b2.1"))
    rep = run_b2_coupling_smoke(b2_cfg, ds_cfg, sel_tr, tr_feats, va_lbl, va_feats, out_dir=out_dir)
    print(json.dumps(rep, indent=2))
    return 0 if rep["smoke_passed"] else 4


def _sync_ckpt_generation_verified(
    src_ckpt: Path,
    drive_run_dir: Path,
    update_idx: int,
    *,
    attempt_id: str,
) -> dict[str, Any]:
    """Publish a self-contained immutable checkpoint generation + atomic latest_verified.json on Drive (P0.10)."""
    ck_root = drive_run_dir / "checkpoints"
    ck_root.mkdir(parents=True, exist_ok=True)
    existing_gens = sorted(p.name for p in ck_root.glob("gen_*") if p.is_dir())
    next_num = int(existing_gens[-1].split("_")[1]) + 1 if existing_gens else 1
    gen_name = f"gen_{next_num:04d}"
    gen_dir = ck_root / gen_name
    gen_dir.mkdir(parents=True, exist_ok=True)

    req_files = ["projector.pt", "motor_tokens.pt", "motor_encoder.pt", "action_decoder.pt", "audit.json", "trainer_state.pt"]
    if (src_ckpt / "motor_lora.pt").exists():
        req_files.append("motor_lora.pt")
    file_hashes: dict[str, str] = {}
    for fname in req_files:
        fp = src_ckpt / fname
        if not fp.exists():
            raise FileNotFoundError(f"Missing required checkpoint file for generation sync: {fp}")
        dst_p = gen_dir / fname
        tmp = dst_p.with_name(f".{fname}.sync_tmp")
        shutil.copy2(fp, tmp)
        tmp.replace(dst_p)
        s_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        d_sha = hashlib.sha256(dst_p.read_bytes()).hexdigest()
        if s_sha != d_sha:
            raise RuntimeError(f"Generation checkpoint SHA-256 mismatch on {dst_p}")
        file_hashes[fname] = d_sha

    manifest = {
        "generation": gen_name,
        "global_update": int(update_idx),
        "attempt_id": str(attempt_id),
        "files": file_hashes,
    }
    man_tmp = gen_dir / ".manifest.json.sync_tmp"
    man_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    man_tmp.replace(gen_dir / "manifest.json")

    lat_tmp = ck_root / ".latest_verified.json.sync_tmp"
    lat_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    lat_tmp.replace(ck_root / "latest_verified.json")
    print(f"[b2-train] Published SHA-256 verified generation {gen_name} (update={update_idx}) -> {ck_root}", flush=True)
    return manifest


def cmd_train(args: argparse.Namespace) -> int:
    b2_cfg, ds_cfg = load_b2_config(args.config)
    run_name = args.run_name or f"{b2_cfg['model']['variant']}_{b2_cfg['training']['clip_mode']}_p{b2_cfg['training']['n_pairs']}_s{b2_cfg['training']['seed']}"
    run_dir = Path(args.out_dir) if args.out_dir else (Path(b2_cfg.get("runs_root", "runs/b2")) / "train" / run_name)
    refs = _load_reference_per_root_maps(
        Path(args.b1_baselines) if args.b1_baselines else None,
        Path(args.b12_cost) if args.b12_cost else None,
        strict=True,
    )
    on_ckpt = None
    if args.drive_ckpt_sync_dir:
        drive_run_dir = Path(args.drive_ckpt_sync_dir)
        attempt_id = str(args.attempt_id or "local")
        on_ckpt = lambda ck_dir, upd: _sync_ckpt_generation_verified(ck_dir, drive_run_dir, upd, attempt_id=attempt_id)
    doc = train_b2_policy(
        b2_cfg,
        ds_cfg,
        run_dir=run_dir,
        run_smoke_first=not args.skip_smoke,
        max_updates_override=args.max_updates,
        resume=not args.no_resume,
        reference_per_root_maps=refs or None,
        on_checkpoint_saved=on_ckpt,
    )
    verdict = (doc.get("final_val_report") or {}).get("gate_b2_verdict", {})
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "updates_completed": doc["updates_completed"],
                "train_sub_final_success": doc["train_sub_final_success"],
                "decision": verdict.get("decision"),
                "failed_criteria": verdict.get("failed_criteria"),
            },
            indent=2,
        )
    )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    b2_cfg, ds_cfg = load_b2_config(args.config)
    ds_dir = get_dataset_dir(ds_cfg)
    clip_mode = str(b2_cfg["training"].get("clip_mode", "full"))
    va_lbl = [json.loads(ln) for ln in (ds_dir / "splits/val/labels.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    va_feats, va_meta = load_vision_cache(resolve_vision_cache_dir(ds_cfg, "val", clip_mode=clip_mode, out_dir=ds_dir), verify_checksums=True)
    va_al = verify_feature_label_alignment(va_feats, va_meta, va_lbl, expected_clip_mode=clip_mode, expected_split="val", manifest_rows=load_split_manifest(ds_dir, "val"))
    if not va_al["verified"]:
        raise RuntimeError(f"Val feature alignment failed: {va_al['errors']}")

    d_vis = int(next(iter(va_feats.values())).shape[-1])
    model = GateB2QwenPolicy.from_config(b2_cfg, ds_cfg, d_vis=d_vis)
    model.load_checkpoint(Path(args.checkpoint))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = _load_reference_per_root_maps(
        Path(args.b1_baselines) if args.b1_baselines else None,
        Path(args.b12_cost) if args.b12_cost else None,
    )
    rep = evaluate_b2_full_suite(
        model,
        b2_cfg,
        va_lbl,
        va_feats,
        run_dir=out_dir,
        train_sub_task_success=args.train_sub_success,
        data_integrity_ok=True,
        reference_per_root_maps=refs or None,
    )
    print(json.dumps(rep["gate_b2_verdict"], indent=2))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Gate B2 Direct Action Policy CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("smoke", help="Run Control 1 technical coupling & batch-invariance smoke gate")
    ps.add_argument("--config", default="configs/gate_b2.yaml")
    ps.add_argument("--out-dir", default=None)
    ps.set_defaults(func=cmd_smoke)

    pt = sub.add_parser("train", help="Run Gate B2.1 pilot (Control 1 smoke -> reset -> 750 updates -> Controls 2 & 3)")
    pt.add_argument("--config", default="configs/gate_b2.yaml")
    pt.add_argument("--run-name", default=None)
    pt.add_argument("--out-dir", default=None)
    pt.add_argument("--skip-smoke", action="store_true")
    pt.add_argument("--no-resume", action="store_true")
    pt.add_argument("--max-updates", type=int, default=None)
    pt.add_argument("--b1-baselines", default=None)
    pt.add_argument("--b12-cost", default=None)
    pt.add_argument("--drive-ckpt-sync-dir", default=None)
    pt.add_argument("--attempt-id", default=None)
    pt.set_defaults(func=cmd_train)

    pe = sub.add_parser("eval", help="Evaluate a saved Gate B2 checkpoint on val (Controls 2 & 3 + GO gate)")
    pe.add_argument("--config", default="configs/gate_b2.yaml")
    pe.add_argument("--checkpoint", required=True)
    pe.add_argument("--out-dir", required=True)
    pe.add_argument("--train-sub-success", type=float, default=None)
    pe.add_argument("--b1-baselines", default=None)
    pe.add_argument("--b12-cost", default=None)
    pe.set_defaults(func=cmd_eval)

    args = p.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
