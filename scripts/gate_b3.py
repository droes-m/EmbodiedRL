#!/usr/bin/env python3
"""Gate B3 dataset: generate splits, audit them, and draw examples with their instructions. CPU only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from embodied_rl.b3.dataset import audit_dataset, collect_split, dataset_dir, read_jsonl
from embodied_rl.b3.questions import format_instruction
from embodied_rl.b3.scenes import MOTIONS, load_b3_config


def draw_examples(cfg: dict, split: str, out_png: Path, *, out_dir: Path | None, n_scenes: int = 3) -> None:
    """Per relation scene and arrangement: the first frame of both motions, the shared last frame, and the questions."""
    split_dir = dataset_dir(cfg, out_dir) / "splits" / split
    scenes = [s for s in read_jsonl(split_dir / "labels.jsonl") if s["kind"] == "relation"][:n_scenes]
    rows = []
    for scene in scenes:
        for arrangement in scene["arrangements"]:
            clips = [np.load(split_dir / "clips" / f"{arrangement['history_ids'][m]}.npz")["frames"] for m in MOTIONS]
            text = Image.new("RGB", (620, clips[0].shape[1]), "white")
            lines = [f"{scene['scene_id']}  (left: first frame {MOTIONS[0]}, {MOTIONS[1]}; then the last frame)"]
            for question in arrangement["questions"]:
                note = "  [not in train]" if question.get("held_out") else ""
                lines.append(f"{format_instruction(cfg, question)}{note}")
            ImageDraw.Draw(text).multiline_text((12, 40), "\n\n".join(lines), fill="black")
            rows.append(np.concatenate([clips[0][0], clips[1][0], clips[0][-1], np.asarray(text)], axis=1))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(out_png)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("configs/gate_b3.yaml"))
    ap.add_argument("--out-dir", type=Path, help="Default: data/b3/<dataset hash>")
    sub = ap.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("--split", nargs="+", required=True)
    collect.add_argument("--relation-scenes", type=int)
    collect.add_argument("--distractor-scenes", type=int)
    collect.add_argument("--workers", type=int, default=8)
    collect.add_argument("--open-blind-split", action="store_true")
    audit = sub.add_parser("audit")
    audit.add_argument("--split", nargs="+", required=True)
    examples = sub.add_parser("examples")
    examples.add_argument("--split", default="val")
    examples.add_argument("--out-png", type=Path, default=Path("runs/b3/examples.png"))
    args = ap.parse_args()
    cfg = load_b3_config(args.config)

    if args.command == "collect":
        for split in args.split:
            summary = collect_split(
                cfg,
                split,
                out_dir=args.out_dir,
                relation_scenes=args.relation_scenes,
                distractor_scenes=args.distractor_scenes,
                workers=args.workers,
                open_blind=args.open_blind_split,
            )
            print(json.dumps(summary, indent=2))
    elif args.command == "audit":
        report = audit_dataset(cfg, args.split, out_dir=args.out_dir)
        (dataset_dir(cfg, args.out_dir) / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit("The audit found errors.")
    else:
        draw_examples(cfg, args.split, args.out_png, out_dir=args.out_dir)
        print(args.out_png)


if __name__ == "__main__":
    main()
