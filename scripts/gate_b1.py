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


def _cmd_not_yet(args: argparse.Namespace) -> None:
    print(
        f"[GateB1] Subcommand '{args.command}' is scheduled for Week 3-4 in docs/GATE_B1_IMPLEMENTATIEPLAN.md.",
        file=sys.stderr,
    )
    sys.exit(1)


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

    for stub_name in ("sweep", "freeze", "evaluate"):
        p_stub = sub.add_parser(stub_name, help=f"(Week 3-4) Gate B1 {stub_name} pipeline stage.")
        p_stub.add_argument("--config", type=Path, default=Path("configs/gate_b1.yaml"))
        p_stub.set_defaults(func=_cmd_not_yet)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
