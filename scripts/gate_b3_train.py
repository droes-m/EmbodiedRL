#!/usr/bin/env python3
"""Gate B3: V-JEPA features, Control 1, training, and the checks around them. Every failed check gives exit code 1."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # Deterministic training needs this before CUDA starts.

from embodied_rl.b3.checkpoints import mirror_run  # noqa: E402
from embodied_rl.b3.control import run_control  # noqa: E402
from embodied_rl.b3.determinism import measure_determinism  # noqa: E402
from embodied_rl.b3.features import encode_split  # noqa: E402
from embodied_rl.b3.questions import LANGUAGES  # noqa: E402
from embodied_rl.b3.train import (  # noqa: E402
    build_policy,
    load_labels,
    load_run_config,
    load_run_data,
    train_b3_policy,
)
from embodied_rl.b3.verify import verify_run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    help_texts = {
        "encode": "compute the V-JEPA features",
        "smoke": "Control 1: learn 32 questions by heart",
        "train": "start a run, or continue it when the run folder has a checkpoint",
        "verify": "check a finished run from its files",
        "determinism": "measure whether the same seed gives the same weights",
    }
    parsers = {name: sub.add_parser(name, help=text) for name, text in help_texts.items()}
    for name, parser in parsers.items():
        parser.add_argument("--config", type=Path, default=Path("configs/gate_b3_pilot.yaml"))
        if name != "encode":
            parser.add_argument("--run-dir", type=Path, required=True)
            parser.add_argument("--language", choices=LANGUAGES)
            parser.add_argument("--seed", type=int)
    parsers["encode"].add_argument("--split", nargs="+", choices=("train", "val"), default=["train", "val"])
    parsers["encode"].add_argument("--device", default="cuda")
    parsers["encode"].add_argument("--batch-size", type=int, default=4)
    parsers["train"].add_argument("--stop-at-update", type=int)
    parsers["train"].add_argument("--mirror-dir", type=Path, help="copy reports and checkpoints here, to continue later")
    args = ap.parse_args()

    if args.command == "encode":
        run_cfg, cfg = load_run_config(args.config)
        for split in args.split:
            load_labels(run_cfg, cfg, split)  # Only the registered dataset may be encoded.
            index = encode_split(cfg, split, device=args.device, batch_size=args.batch_size)
            print(json.dumps({k: v for k, v in index.items() if k != "clip_ids"}, indent=2))
        return 0

    run_cfg, cfg = load_run_config(args.config, language=args.language, seed=args.seed)
    if args.command == "verify":
        scenes = {split: load_labels(run_cfg, cfg, split) for split in ("train", "val")}
        result = verify_run(run_cfg, cfg, run_dir=args.run_dir, scenes=scenes)
        print(json.dumps(result, indent=2))
        return 0 if result["valid"] else 1

    splits = ("train", "val") if args.command == "train" else ("train",)
    scenes, features, feature_hashes = load_run_data(run_cfg, cfg, splits)
    policy = build_policy(run_cfg, cfg, d_vis=next(iter(features["train"].values())).shape[-1])
    if args.command == "smoke":
        report = run_control(
            run_cfg, cfg, run_dir=args.run_dir, policy=policy, train_scenes=scenes["train"], features=features["train"]
        )
        print(json.dumps({"passed": report["passed"], "failed_checks": report["failed_checks"]}, indent=2))
        return 0 if report["passed"] else 1
    if args.command == "determinism":
        report = measure_determinism(
            run_cfg, cfg, run_dir=args.run_dir, policy=policy, train_scenes=scenes["train"], features=features["train"]
        )
        print(json.dumps(report, indent=2))
        return 0

    def mirror() -> None:
        try:
            mirror_run(args.run_dir, args.mirror_dir)
        except (OSError, ValueError) as error:  # A problem with Drive must not stop a paid training run.
            print(f"[b3-train] WARNING: this checkpoint was not copied: {error}", flush=True)

    report = train_b3_policy(
        run_cfg,
        cfg,
        run_dir=args.run_dir,
        policy=policy,
        scenes=scenes,
        features=features,
        feature_hashes=feature_hashes,
        stop_at_update=args.stop_at_update,
        on_checkpoint_saved=None if args.mirror_dir is None else mirror,
    )
    if report is None:
        return 0
    print(json.dumps({"valid": report["valid"], "invalid_reasons": report["invalid_reasons"], "pilot": report["pilot"]}, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
