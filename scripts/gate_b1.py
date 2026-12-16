"""Gate B1 CLI entrypoint (`collect`, `audit`, and Week 2-4 subcommand stubs).

Usage (Week 1 — local CPU / Mac):
  .venv/bin/python scripts/gate_b1.py collect --config configs/gate_b1.yaml --split dev
  .venv/bin/python scripts/gate_b1.py audit --config configs/gate_b1.yaml --split dev
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from embodied_rl.b1.dataset import audit_splits, collect_split, load_b1_config


def _cmd_collect(args: argparse.Namespace) -> None:
    cfg = load_b1_config(args.config)
    for split_name in args.split:
        print(f"[GateB1/collect] Collecting split '{split_name}' (img_size={args.img_size or cfg['video']['img_size']}, render={not args.no_render})...", flush=True)
        summary = collect_split(
            cfg,
            split_name,
            out_dir=args.out_dir,
            img_size=args.img_size,
            render=not args.no_render,
            compress=not args.no_compress,
            workers=args.workers,
            max_pairs=args.max_pairs,
        )
        print(json.dumps(summary, indent=2), flush=True)


def _cmd_audit(args: argparse.Namespace) -> None:
    cfg = load_b1_config(args.config)
    report = audit_splits(
        cfg,
        args.split,
        out_dir=args.out_dir,
        verify_reverse_determinism=not args.skip_reverse_check,
    )
    print(json.dumps(report, indent=2), flush=True)

    print("\n=== Gate B1 Audit Summary ===", flush=True)
    print(f"Dataset dir:         {report['dataset_dir']}")
    print(f"Cross-split checked: {report['cross_split_checked']}")
    print(f"Integrity / leakage: {'PASS' if report['zero_leakage_passed'] else 'FAIL'}")
    if report["leakage_errors"]:
        for err in report["leakage_errors"]:
            print(f"  [ERROR] {err}")
    for split_name, sr in report["splits"].items():
        b = sr["no_history_bounds"]
        ds = sr["direction_shortcuts"]
        sf_s = f"{100 * ds['best_single_frame_direction_acc']:.1f}%" if ds["best_single_frame_direction_acc"] is not None else "n/a"
        tmp_s = f"{100 * ds['temporal_rgb_direction_acc']:.1f}%" if ds["temporal_rgb_direction_acc"] is not None else "n/a"
        rgb_s = (
            f"{100 * sr['baseline_rgb_ridge_tracker']['overall_success']:.1f}%"
            if sr["baseline_rgb_ridge_tracker"] and sr["baseline_rgb_ridge_tracker"]["overall_success"] is not None
            else "n/a"
        )
        enh_s = (
            f"{100 * sr['baseline_enhanced_rgb_ridge']['overall_success']:.1f}%"
            if sr["baseline_enhanced_rgb_ridge"] and sr["baseline_enhanced_rgb_ridge"]["overall_success"] is not None
            else "n/a"
        )
        print(
            f"Split '{split_name}': oracle={100*sr['oracle_success']:.1f}% | "
            f"no_hist={100*b['overall_no_history_upper_bound']:.1f}% | "
            f"best_1f_dir={sf_s} | temp_dir={tmp_s} | "
            f"rgb_ridge={rgb_s} | enh_rgb={enh_s} | "
            f"headroom={sr['headroom_over_strongest_cheap_pp']:.1f}pp | "
            f"pairs={sr['rgb_pairs_checked']}/{sr['rgb_pairs_expected']} | "
            f"hash_bad={sr['clip_hash_mismatches']} | t0_bad={sr['rgb_t0_mismatches']} | "
            f"task_ready={'GO' if sr['task_ready'] else 'NO-GO'}"
        )

    if not report["zero_leakage_passed"]:
        sys.exit(2)
    if not report["all_splits_task_ready"] and not args.allow_failed_gate:
        sys.exit(3)


def _cmd_sweep_window(args: argparse.Namespace) -> None:
    import copy
    import tempfile

    base_cfg = load_b1_config(args.config)
    rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="b1_win_sweep_") as tmp:
        tmp_root = Path(tmp)
        for win_ms in args.windows:
            if win_ms % 7 != 0:
                raise ValueError(f"Window {win_ms} ms must be divisible by 7 for 8 evenly spaced 2ms-aligned frames")
            step_ms = win_ms // 7
            times_ms = [int(-win_ms + i * step_ms) for i in range(8)]
            hz = round(1000.0 / step_ms, 2)
            for seed in args.seeds:
                cfg = copy.deepcopy(base_cfg)
                cfg["video"]["history_times_ms"] = times_ms
                cfg["video"]["history_hz"] = hz
                cfg["splits"]["dev"]["seed"] = int(seed)
                cfg["splits"]["dev"]["include_rotation_diag_pairs"] = 0
                out_dir = tmp_root / f"w{win_ms}_s{seed}"
                collect_split(
                    cfg,
                    "dev",
                    out_dir=out_dir,
                    img_size=args.img_size,
                    render=True,
                    compress=False,
                    workers=args.workers,
                )
                rep = audit_splits(cfg, ["dev"], out_dir=out_dir, verify_reverse_determinism=True)
                sr = rep["splits"]["dev"]
                ds = sr["direction_shortcuts"]
                row = {
                    "window_ms": win_ms,
                    "hz": hz,
                    "seed": seed,
                    "oracle": sr["oracle_success"],
                    "best_1f_dir": ds["best_single_frame_direction_acc"],
                    "temp_rgb_dir": ds["temporal_rgb_direction_acc"],
                    "rgb_ridge": sr["baseline_rgb_ridge_tracker"]["overall_success"],
                    "enh_rgb_ridge": sr["baseline_enhanced_rgb_ridge"]["overall_success"],
                    "headroom_pp": sr["headroom_over_strongest_cheap_pp"],
                    "task_ready": sr["task_ready"],
                    "failed_checks": [k for k, v in sr["gate_checks"].items() if not v],
                }
                rows.append(row)
                print(
                    f"[win={win_ms:3d}ms ({hz:5.1f}Hz) seed={seed}] "
                    f"oracle={100*row['oracle']:.1f}% | 1f_dir={100*row['best_1f_dir']:.1f}% | "
                    f"temp_dir={100*row['temp_rgb_dir']:.1f}% | rgb={100*row['rgb_ridge']:.1f}% | "
                    f"enh_rgb={100*row['enh_rgb_ridge']:.1f}% | headroom={row['headroom_pp']:+.1f}pp | "
                    f"GO={row['task_ready']} failed={row['failed_checks']}",
                    flush=True,
                )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def _cmd_encode(args: argparse.Namespace) -> None:
    from embodied_rl.b1.vision import encode_split_vision_cache

    cfg = load_b1_config(args.config)
    for split_name in args.split:
        for mode in args.modes:
            print(f"[GateB1/encode] split='{split_name}' mode='{mode}' batch={args.batch_size}...", flush=True)
            idx = encode_split_vision_cache(
                cfg,
                split_name,
                out_dir=args.out_dir,
                clip_mode=mode,
                pool_grid=args.pool_grid,
                batch_size=args.batch_size,
                shard_size=args.shard_size,
                hub_revision=args.hub_revision,
            )
            print(
                json.dumps(
                    {
                        "cache_key": idx["cache_key"],
                        "split": split_name,
                        "clip_mode": mode,
                        "total_clips": idx["total_clips"],
                        "n_visual_tokens": idx["n_visual_tokens"],
                        "d_vis": idx["d_vis"],
                    },
                    indent=2,
                ),
                flush=True,
            )


def _cmd_probe(args: argparse.Namespace) -> None:
    from embodied_rl.b1.baselines import run_vjepa_dev_probes

    cfg = load_b1_config(args.config)
    for split_name in args.split:
        rep = run_vjepa_dev_probes(
            cfg,
            split_name,
            out_dir=args.out_dir,
            pool_grid=args.pool_grid,
            hub_revision=args.hub_revision,
        )
        print(json.dumps(rep, indent=2), flush=True)
        print(f"\n=== V-JEPA 2.1 Probe Summary ({split_name}) ===", flush=True)
        for m_name, m_rep in rep["modes"].items():
            print(
                f"  [{m_name:14s}] dir={m_rep['obs_direction']['balanced_accuracy']} "
                f"(144tok={m_rep['obs_direction_full_tokens']['balanced_accuracy']}) | "
                f"speed={m_rep['obs_speed']['balanced_accuracy']} | "
                f"rot={m_rep['obs_rotation']['balanced_accuracy']} | "
                f"act_ridge={m_rep['action_ridge_probe']['overall_success']} | "
                f"act_mlp={m_rep['action_mlp_probe']['overall_success'] if m_rep['action_mlp_probe'] else 'n/a'}",
                flush=True,
            )
        print(
            f"  Gains: dir_vs_repeat_last={rep['direction_gain_over_repeat_last_pp']}pp | "
            f"dir_vs_repeat_first={rep['direction_gain_over_repeat_first_pp']}pp | "
            f"time_reversal_flip={rep['time_reversal_flip_check']}",
            flush=True,
        )


def _cmd_smoke(args: argparse.Namespace) -> None:
    from embodied_rl.b1.model import run_smoke_test

    cfg = load_b1_config(args.config)
    rep = run_smoke_test(
        cfg,
        split_name=args.split,
        variant=args.variant,
        out_dir=args.out_dir,
        run_dir=args.run_dir,
        max_updates=args.max_updates,
        batch_n=args.batch_n,
        seed=args.seed,
    )
    print(json.dumps(rep, indent=2), flush=True)
    if not rep["technical_coupling_passed"]:
        sys.exit(4)


def _cmd_verify_canonical(args: argparse.Namespace) -> None:
    from embodied_rl.b1.dataset import (
        compute_canonical_split_digest,
        compute_dataset_hash,
        get_dataset_dir,
        verify_splits_against_canonical_reference,
    )

    cfg = load_b1_config(args.config)
    ds_dir = get_dataset_dir(cfg, out_dir=args.out_dir)
    if args.write is not None:
        splits_out = {sp: compute_canonical_split_digest(ds_dir, sp, include_decoded_rgb=True) for sp in args.split}
        payload = {
            "dataset_hash": compute_dataset_hash(cfg),
            "splits": splits_out,
        }
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2), flush=True)
        return

    ref = json.loads(args.reference.read_text(encoding="utf-8"))
    res = verify_splits_against_canonical_reference(
        ds_dir, args.split, ref, require_exact_rgb=args.require_exact_rgb
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    if not res["verified"]:
        sys.exit(3)


def _cmd_train(args: argparse.Namespace) -> None:
    from embodied_rl.b1.train import train_b1_variant

    cfg = load_b1_config(args.config)
    res = train_b1_variant(
        cfg,
        variant=args.variant,
        clip_mode=args.clip_mode,
        train_split=args.train_split,
        val_split=args.val_split,
        n_pairs=args.n_pairs,
        seed=args.seed,
        max_epochs=args.max_epochs,
        run_dir=args.run_dir,
        out_dir=args.out_dir,
        resume=not args.no_resume,
        max_updates=args.max_updates,
        val_max_pairs=args.val_max_pairs,
        intermediate_val_pairs=args.intermediate_val_pairs,
        train_eval_pairs=args.train_eval_pairs,
        action_loss_type=args.action_loss,
        drive_sync_dir=args.drive_sync_dir,
        strict_kv_parity=args.strict_kv_parity,
    )
    print(json.dumps(res, indent=2), flush=True)


def _cmd_benchmark(args: argparse.Namespace) -> None:
    from embodied_rl.b1.train import benchmark_b1_throughput

    cfg = load_b1_config(args.config)
    rep = benchmark_b1_throughput(
        cfg,
        variant=args.variant,
        train_split=args.train_split,
        val_split=args.val_split,
        n_warmup_updates=args.warmup_updates,
        n_timed_updates=args.timed_updates,
        n_eval_histories=args.eval_histories,
        out_dir=args.out_dir,
        report_path=args.out_json,
    )
    print(json.dumps(rep, indent=2), flush=True)
    if args.strict_kv_parity:
        kvp = rep.get("kv_cache_action_parity") or {}
        expected_pairs = int(cfg.get("training", {}).get("kv_parity_eval_pairs", 32))
        qcounts = kvp.get("quadrant_counts") or {}
        req_quads = ("neg_lower", "neg_upper", "pos_lower", "pos_upper")
        quads_ok = all(int(qcounts.get(q, 0)) >= expected_pairs for q in req_quads)
        decisions_ok = int(kvp.get("n_decisions_checked", 0)) >= 4 * expected_pairs
        if not (kvp.get("parity_passed") and decisions_ok and quads_ok):
            print(
                f"[GateB1/benchmark ERROR] Strict KV-parity gate FAILED: "
                f"parity_passed={kvp.get('parity_passed')}, decisions={kvp.get('n_decisions_checked')} "
                f"(need >={4 * expected_pairs}), quadrants={qcounts}",
                file=sys.stderr,
                flush=True,
            )
            sys.exit(4)


def _cmd_eval_val(args: argparse.Namespace) -> None:
    from embodied_rl.b1.dataset import get_dataset_dir
    from embodied_rl.b1.evaluate import (
        evaluate_b1_model_split,
        evaluate_language_regression,
        evaluate_train_to_eval_baselines,
        evaluate_unit_conflict_control,
        verify_predictions_with_mujoco,
    )
    from embodied_rl.b1.model import GateB1QwenModel
    from embodied_rl.b1.vision import load_split_manifest, load_vision_cache, resolve_vision_cache_dir

    cfg = load_b1_config(args.config)
    ds_dir = get_dataset_dir(cfg, out_dir=args.out_dir)
    out: dict = {"split": args.split, "prompt_mode": args.prompt_mode, "clip_mode": args.clip_mode}

    if args.baselines:
        out["baselines"] = evaluate_train_to_eval_baselines(
            cfg,
            train_split=args.train_split,
            eval_split=args.split,
            n_pairs=args.n_pairs,
            seed=args.seed,
            out_dir=args.out_dir,
            include_vjepa_mlp=not args.no_vjepa_mlp,
        )

    if args.checkpoint is not None:
        manifest = load_split_manifest(ds_dir, args.split)
        cdir = resolve_vision_cache_dir(cfg, args.split, out_dir=args.out_dir, clip_mode=args.clip_mode)
        feats, vis_meta = load_vision_cache(
            cdir, verify_checksums=True, expected_history_ids={str(r["history_id"]) for r in manifest}
        )
        labels = [
            json.loads(ln)
            for ln in (ds_dir / "splits" / args.split / "labels.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        wrapper = GateB1QwenModel.from_config(cfg, d_vis=int(vis_meta["d_vis"]), variant=args.variant)
        wrapper.load_checkpoint(args.checkpoint)
        pred_path = args.predictions_out or (Path(args.checkpoint).parent / f"predictions_{args.split}_{args.prompt_mode}_{args.clip_mode}.jsonl")
        obs_pred_path = args.obs_predictions_out or (
            Path(args.checkpoint).parent / f"obs_predictions_{args.split}_{args.prompt_mode}_{args.clip_mode}.jsonl"
        )
        rep = evaluate_b1_model_split(
            wrapper,
            cfg,
            feats,
            labels,
            split_name=args.split,
            prompt_mode=args.prompt_mode,
            template_idx=args.template_idx,
            max_pairs=args.max_pairs,
            predictions_path=pred_path,
            obs_predictions_path=obs_pred_path,
            run_kv_parity_check=args.kv_parity,
            n_kv_parity_pairs=args.kv_parity_pairs,
            kv_parity_out_path=args.kv_parity_out,
            strict_kv_parity=args.strict_kv_parity,
        )
        out["model_eval"] = rep
        if args.unit_conflict:
            out["unit_conflict_control"] = evaluate_unit_conflict_control(
                wrapper, cfg, feats, labels, template_idx=args.template_idx, max_pairs=args.max_pairs
            )
        if args.language_regression:
            out["language_regression"] = evaluate_language_regression(wrapper, cfg)
        if args.mujoco_replay and pred_path.exists():
            preds = [json.loads(ln) for ln in pred_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            out["mujoco_replay"] = verify_predictions_with_mujoco(cfg, preds, labels, max_verify=32)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


def _cmd_freeze(args: argparse.Namespace) -> None:
    from embodied_rl.b1.evaluate import evaluate_train_to_eval_baselines, freeze_b1_selection

    cfg = load_b1_config(args.config)
    base_res = evaluate_train_to_eval_baselines(
        cfg, train_split=args.train_split, eval_split="val", out_dir=args.out_dir, include_vjepa_mlp=True
    )
    # Pick strongest cheap baseline on val (includes new V-JEPA Ridge & 3x3 spatial MLP baselines!)
    cheap_cands = []
    for key in (
        "no_image_fixed",
        "enhanced_rgb_ridge",
        "rgb_mlp_scorer",
        "vjepa_ridge",
        "vjepa_mlp_probe",
        "vjepa_spatial_3x3_mlp",
    ):
        if base_res.get(key) and base_res[key].get("overall_success") is not None:
            cheap_cands.append((float(base_res[key]["overall_success"]), key, base_res[key]["per_root_success"]))
    cheap_cands.sort(reverse=True)
    best_b_succ, best_b_name, best_b_roots = cheap_cands[0]

    sel = freeze_b1_selection(
        args.run,
        cfg,
        qwen_run_dirs=args.qwen_runs,
        strongest_cheap_baseline=best_b_name,
        baseline_val_success=best_b_succ,
        baseline_val_per_root=best_b_roots,
    )
    print(json.dumps(sel, indent=2), flush=True)


def _cmd_evaluate(args: argparse.Namespace) -> None:
    import numpy as np
    from embodied_rl.b1.dataset import get_dataset_dir
    from embodied_rl.b1.evaluate import (
        aggregate_multiseed_evals,
        compute_paired_bootstrap,
        evaluate_b1_model_split,
        evaluate_train_to_eval_baselines,
        generate_b1_scorecard_md,
        select_end_review_examples,
        verify_freeze_lock,
    )
    from embodied_rl.b1.model import GateB1QwenModel
    from embodied_rl.b1.vision import load_split_manifest, load_vision_cache, resolve_vision_cache_dir

    cfg = load_b1_config(args.config)
    sel = verify_freeze_lock(args.lock, cfg)
    ds_dir = get_dataset_dir(cfg, out_dir=args.out_dir)
    out_root = Path(args.lock).parent

    for split_name in args.split:
        base_res = evaluate_train_to_eval_baselines(
            cfg, train_split="train", eval_split=split_name, out_dir=args.out_dir, include_vjepa_mlp=True
        )
        base_key = sel["strongest_cheap_baseline"]
        base_summary = base_res[base_key]

        manifest = load_split_manifest(ds_dir, split_name)
        cdir = resolve_vision_cache_dir(cfg, split_name, out_dir=args.out_dir, clip_mode="full")
        feats, vis_meta = load_vision_cache(
            cdir, verify_checksums=True, expected_history_ids={str(r["history_id"]) for r in manifest}
        )
        labels = [
            json.loads(ln)
            for ln in (ds_dir / "splits" / split_name / "labels.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

        seed_evals = []
        sem_evals = []
        first_preds: list[dict] = []
        for run_info in sel["selected_qwen_runs"]:
            wrapper = GateB1QwenModel.from_config(
                cfg, d_vis=int(vis_meta["d_vis"]), variant=run_info["variant"]
            )
            wrapper.load_checkpoint(run_info["resolved_checkpoint_dir"])
            p_path = out_root / f"predictions_{split_name}_{run_info['variant']}_s{run_info['seed']}.jsonl"
            ev = evaluate_b1_model_split(
                wrapper, cfg, feats, labels, split_name=split_name, prompt_mode="train", predictions_path=p_path
            )
            seed_evals.append({"seed": run_info["seed"], "eval": ev})
            if not first_preds and p_path.exists():
                first_preds = [json.loads(ln) for ln in p_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if args.semantic_transfer:
                sev = evaluate_b1_model_split(
                    wrapper, cfg, feats, labels, split_name=split_name, prompt_mode="semantic_transfer"
                )
                sem_evals.append({"seed": run_info["seed"], "eval": sev})

        q_agg, obs_agg = aggregate_multiseed_evals(seed_evals)
        sem_agg = aggregate_multiseed_evals(sem_evals)[0] if sem_evals else None
        boot = compute_paired_bootstrap(q_agg["per_root_success"], base_summary["per_root_success"], n_resamples=10000, seed=42)
        end_rev = select_end_review_examples(first_preds, labels, seed=101) if first_preds else None
        eval_json = {
            "split": split_name,
            "selected_qwen_variant": sel["selected_qwen_variant"],
            "strongest_cheap_baseline": base_key,
            "qwen_multiseed": q_agg,
            "obs_multiseed": obs_agg,
            "semantic_transfer_multiseed": sem_agg,
            "baseline": base_summary,
            "paired_bootstrap": boot,
            "per_seed": seed_evals,
            "end_review_examples": end_rev,
        }
        (out_root / f"eval_{split_name}.json").write_text(json.dumps(eval_json, indent=2) + "\n", encoding="utf-8")
        md = generate_b1_scorecard_md(
            title=f"Gate B1 Blind Evaluation ({sel['selected_qwen_variant']} vs {base_key})",
            split_name=split_name,
            qwen_summary=q_agg,
            baseline_summary=base_summary,
            bootstrap=boot,
            obs_metrics=obs_agg,
            semantic_transfer_summary=sem_agg,
            end_review_examples=end_rev,
            out_path=out_root / f"scorecard_{split_name}.md",
        )
        print(md, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gate B1: Visual Motion + Instruction -> Action Selection CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_col = sub.add_parser("collect", help="Collect deterministic MuJoCo Gate B1 dataset split(s).")
    p_col.add_argument("--config", type=Path, default=Path("configs/gate_b1.yaml"))
    p_col.add_argument("--split", nargs="+", required=True, help="One or more splits (dev, train, val, test_id, test_ood).")
    p_col.add_argument("--out-dir", type=Path, default=None, help="Optional override for dataset output directory.")
    p_col.add_argument("--img-size", type=int, default=None, help="Optional image resolution override (e.g. 192 for pilot).")
    p_col.add_argument("--workers", type=int, default=0, help="Worker processes (0 = auto).")
    p_col.add_argument("--max-pairs", type=int, default=None, help="Optional cap on lateral pairs (smoke testing).")
    p_col.add_argument("--no-render", action="store_true", help="Physics-only collection without RGB rendering.")
    p_col.add_argument("--no-compress", action="store_true", help="Write uncompressed .npz clips.")
    p_col.set_defaults(func=_cmd_collect)

    p_aud = sub.add_parser("audit", help="Audit split integrity, zero-leakage, bounds, and RGB tracker baselines.")
    p_aud.add_argument("--config", type=Path, default=Path("configs/gate_b1.yaml"))
    p_aud.add_argument("--split", nargs="+", required=True)
    p_aud.add_argument("--out-dir", type=Path, default=None)
    p_aud.add_argument("--skip-reverse-check", action="store_true")
    p_aud.add_argument("--allow-failed-gate", action="store_true", help="Exit 0 even if task_ready is False.")
    p_aud.set_defaults(func=_cmd_audit)

    p_sw = sub.add_parser("sweep-window", help="Compare history windows (ms) across dev seeds on CPU.")
    p_sw.add_argument("--config", type=Path, default=Path("configs/gate_b1.yaml"))
    p_sw.add_argument("--windows", nargs="+", type=int, default=[70, 98, 140, 280])
    p_sw.add_argument("--seeds", nargs="+", type=int, default=[1401, 1402])
    p_sw.add_argument("--img-size", type=int, default=384)
    p_sw.add_argument("--workers", type=int, default=1)
    p_sw.add_argument("--out-json", type=Path, default=None)
    p_sw.set_defaults(func=_cmd_sweep_window)

    p_enc = sub.add_parser("encode", help="Extract frozen V-JEPA 2.1 sharded features (run in dedicated process).")
    p_enc.add_argument("--config", type=Path, default=Path("configs/gate_b1.yaml"))
    p_enc.add_argument("--split", nargs="+", required=True)
    p_enc.add_argument(
        "--modes",
        nargs="+",
        default=["full", "repeat_last", "repeat_first", "shuffle_frames", "reverse_frames"],
        choices=["full", "repeat_last", "repeat_first", "shuffle_frames", "reverse_frames"],
    )
    p_enc.add_argument("--out-dir", type=Path, default=None)
    p_enc.add_argument("--pool-grid", type=int, default=None)
    p_enc.add_argument("--batch-size", type=int, default=8)
    p_enc.add_argument("--shard-size", type=int, default=256)
    p_enc.add_argument("--hub-revision", type=str, default=None)
    p_enc.set_defaults(func=_cmd_encode)

    p_prb = sub.add_parser("probe", help="Run frozen V-JEPA 2.1 motion/rotation/action probes (Without Qwen).")
    p_prb.add_argument("--config", type=Path, default=Path("configs/gate_b1.yaml"))
    p_prb.add_argument("--split", nargs="+", default=["dev"])
    p_prb.add_argument("--out-dir", type=Path, default=None)
    p_prb.add_argument("--pool-grid", type=int, default=None)
    p_prb.add_argument("--hub-revision", type=str, default=None)
    p_prb.set_defaults(func=_cmd_probe)

    p_smk = sub.add_parser("smoke", help="Run Section 4 Technical Coupling Gate on Qwen3-4B (b1.1 or b1.2).")
    p_smk.add_argument("--config", type=Path, default=Path("configs/gate_b1.yaml"))
    p_smk.add_argument("--split", type=str, default="dev")
    p_smk.add_argument("--variant", choices=["b1.1", "b1.2"], default="b1.1")
    p_smk.add_argument("--out-dir", type=Path, default=None)
    p_smk.add_argument("--run-dir", type=Path, default=None)
    p_smk.add_argument("--max-updates", type=int, default=200)
    p_smk.add_argument("--batch-n", type=int, default=32)
    p_smk.add_argument("--seed", type=int, default=101)
    p_smk.set_defaults(func=_cmd_smoke)

    p_vc = sub.add_parser("verify-canonical", help="Write or verify canonical split physics/label/RGB digests (P0.3).")
    p_vc.add_argument("--config", type=Path, default=Path("configs/gate_b1.yaml"))
    p_vc.add_argument("--split", nargs="+", default=["train", "val"])
    p_vc.add_argument("--reference", type=Path, default=Path("configs/gate_b1_canonical_splits.json"))
    p_vc.add_argument("--write", type=Path, default=None, help="Write canonical reference JSON from local audited splits.")
    p_vc.add_argument("--require-exact-rgb", action="store_true")
    p_vc.add_argument("--out-dir", type=Path, default=None)
    p_vc.add_argument("--out-json", type=Path, default=None)
    p_vc.set_defaults(func=_cmd_verify_canonical)

    p_tr = sub.add_parser("train", help="Week 3: Train B1.1 / B1.1_ordered / B1.1_code / B1.2 with hard negatives, warmup, and resume.")
    p_tr.add_argument("--config", type=Path, default=Path("configs/gate_b1.yaml"))
    p_tr.add_argument("--variant", choices=["b1.1", "b1.1_ordered", "b1.1_code", "b1.2"], default="b1.1")
    p_tr.add_argument("--clip-mode", choices=["full", "repeat_last", "repeat_first"], default="full")
    p_tr.add_argument("--train-split", type=str, default="train")
    p_tr.add_argument("--val-split", type=str, default="val")
    p_tr.add_argument("--n-pairs", type=int, default=None, help="Nested pair subset (e.g. 50, 250, 1000).")
    p_tr.add_argument("--seed", type=int, default=101)
    p_tr.add_argument("--max-epochs", type=int, default=None)
    p_tr.add_argument("--max-updates", type=int, default=None)
    p_tr.add_argument("--val-max-pairs", type=int, default=None)
    p_tr.add_argument("--intermediate-val-pairs", type=int, default=None, help="Fast fixed val pair subset for intermediate epochs (full val on final epoch).")
    p_tr.add_argument("--train-eval-pairs", type=int, default=None, help="Fixed training pair subset evaluated on 49 actions per epoch (opt vs gen check).")
    p_tr.add_argument("--action-loss", choices=["bce", "rank"], default="bce", help="Action objective: 'bce' (independent) or 'rank' (pairwise softplus).")
    p_tr.add_argument("--run-dir", type=Path, default=None)
    p_tr.add_argument("--out-dir", type=Path, default=None)
    p_tr.add_argument("--drive-sync-dir", type=str, default=None)
    p_tr.add_argument("--no-resume", action="store_true")
    p_tr.add_argument("--strict-kv-parity", action="store_true")
    p_tr.set_defaults(func=_cmd_train)

    p_bm = sub.add_parser("benchmark", help="Phase 3B: CUDA-synced 20-update & 50-history throughput + KV action parity.")
    p_bm.add_argument("--config", type=Path, default=Path("configs/gate_b1.yaml"))
    p_bm.add_argument("--variant", choices=["b1.1", "b1.1_ordered", "b1.1_code", "b1.2"], default="b1.1")
    p_bm.add_argument("--train-split", type=str, default="train")
    p_bm.add_argument("--val-split", type=str, default="val")
    p_bm.add_argument("--warmup-updates", type=int, default=3)
    p_bm.add_argument("--timed-updates", type=int, default=20)
    p_bm.add_argument("--eval-histories", type=int, default=50)
    p_bm.add_argument("--out-dir", type=Path, default=None)
    p_bm.add_argument("--out-json", type=Path, default=None)
    p_bm.add_argument("--strict-kv-parity", action="store_true")
    p_bm.set_defaults(func=_cmd_benchmark)

    p_ev = sub.add_parser("eval-val", help="Evaluate checkpoint and/or baselines on val (supports A0-A4 semantic transfer & KV parity).")
    p_ev.add_argument("--config", type=Path, default=Path("configs/gate_b1.yaml"))
    p_ev.add_argument("--split", type=str, default="val")
    p_ev.add_argument("--train-split", type=str, default="train")
    p_ev.add_argument("--variant", choices=["b1.1", "b1.1_ordered", "b1.1_code", "b1.2"], default="b1.1")
    p_ev.add_argument("--checkpoint", type=Path, default=None)
    p_ev.add_argument("--clip-mode", choices=["full", "repeat_last", "repeat_first", "shuffle_frames", "reverse_frames"], default="full")
    p_ev.add_argument("--prompt-mode", choices=["train", "paraphrase", "unit_only", "semantic_transfer", "ordered_code", "arbitrary_code"], default="train")
    p_ev.add_argument("--template-idx", type=int, default=0)
    p_ev.add_argument("--n-pairs", type=int, default=None)
    p_ev.add_argument("--max-pairs", type=int, default=None)
    p_ev.add_argument("--seed", type=int, default=101)
    p_ev.add_argument("--baselines", action="store_true")
    p_ev.add_argument("--no-vjepa-mlp", action="store_true")
    p_ev.add_argument("--kv-parity", action="store_true")
    p_ev.add_argument("--kv-parity-pairs", type=int, default=32)
    p_ev.add_argument("--kv-parity-out", type=Path, default=None)
    p_ev.add_argument("--strict-kv-parity", action="store_true")
    p_ev.add_argument("--unit-conflict", action="store_true")
    p_ev.add_argument("--language-regression", action="store_true")
    p_ev.add_argument("--mujoco-replay", action="store_true")
    p_ev.add_argument("--predictions-out", type=Path, default=None)
    p_ev.add_argument("--obs-predictions-out", type=Path, default=None)
    p_ev.add_argument("--out-dir", type=Path, default=None)
    p_ev.add_argument("--out-json", type=Path, default=None)
    p_ev.set_defaults(func=_cmd_eval_val)

    p_fr = sub.add_parser("freeze", help="Freeze winning Qwen variant & strongest cheap baseline on val into selection.json.")
    p_fr.add_argument("--config", type=Path, default=Path("configs/gate_b1.yaml"))
    p_fr.add_argument("--run", type=Path, required=True, help="Output directory for selection.json.")
    p_fr.add_argument("--qwen-runs", type=Path, nargs="+", required=True, help="Trained Qwen run dirs containing cost.json & ckpt_best/.")
    p_fr.add_argument("--train-split", type=str, default="train")
    p_fr.add_argument("--out-dir", type=Path, default=None)
    p_fr.set_defaults(func=_cmd_freeze)

    p_te = sub.add_parser("evaluate", help="Blind evaluation on test_id / test_ood using immutable selection.json lock.")
    p_te.add_argument("--config", type=Path, default=Path("configs/gate_b1.yaml"))
    p_te.add_argument("--lock", type=Path, required=True, help="Path to frozen selection.json.")
    p_te.add_argument("--split", nargs="+", default=["test_id", "test_ood"])
    p_te.add_argument("--semantic-transfer", action="store_true", help="Also evaluate Experiment A zero-shot semantic transfer.")
    p_te.add_argument("--out-dir", type=Path, default=None)
    p_te.set_defaults(func=_cmd_evaluate)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
