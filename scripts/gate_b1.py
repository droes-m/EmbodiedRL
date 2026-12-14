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
    print(f"Dataset dir:   {report['dataset_dir']}")
    print(f"Zero leakage:  {'PASS' if report['zero_leakage_passed'] else 'FAIL'}")
    if report["leakage_errors"]:
        for err in report["leakage_errors"]:
            print(f"  [ERROR] {err}")
    for split_name, sr in report["splits"].items():
        b = sr["no_history_bounds"]
        rgb_s = (
            f"{100 * sr['baseline_rgb_ridge_tracker']['overall_success']:.1f}%"
            if sr["baseline_rgb_ridge_tracker"] and sr["baseline_rgb_ridge_tracker"]["overall_success"] is not None
            else "n/a"
        )
        print(
            f"Split '{split_name}': oracle={100*sr['oracle_success']:.1f}% | "
            f"no_hist_bound={100*b['overall_no_history_upper_bound']:.1f}% | "
            f"fixed_no_img={100*(sr['baseline_no_image_fixed']['overall_success'] or 0.0):.1f}% | "
            f"rgb_ridge={rgb_s} | "
            f"disjoint_dir={[round(100*x,1) for x in b['disjoint_solvable_pairs_by_goal']]}% | "
            f"both_goals={100*sr['both_goals_solvable_rate']:.1f}% | "
            f"t0_rgb_mismatch={sr['rgb_t0_mismatches']} | "
            f"task_ready={'GO' if sr['task_ready'] else 'CHECK'}"
        )

    if not report["zero_leakage_passed"]:
        sys.exit(2)


def _cmd_not_yet(args: argparse.Namespace) -> None:
    print(
        f"[GateB1] Subcommand '{args.command}' is scheduled for Week 2-4 in docs/GATE_B1_IMPLEMENTATIEPLAN.md.",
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

    p_aud = sub.add_parser("audit", help="Audit split integrity, zero-leakage, bounds, and RGB tracker baseline.")
    p_aud.add_argument("--config", type=Path, default=Path("configs/gate_b1.yaml"))
    p_aud.add_argument("--split", nargs="+", required=True)
    p_aud.add_argument("--out-dir", type=Path, default=None)
    p_aud.add_argument("--skip-reverse-check", action="store_true")
    p_aud.set_defaults(func=_cmd_audit)

    for stub_name in ("encode", "smoke", "sweep", "freeze", "evaluate"):
        p_stub = sub.add_parser(stub_name, help=f"(Week 2-4) Gate B1 {stub_name} pipeline stage.")
        p_stub.add_argument("--config", type=Path, default=Path("configs/gate_b1.yaml"))
        p_stub.set_defaults(func=_cmd_not_yet)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
