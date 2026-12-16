#!/usr/bin/env python3
"""Gate B3 visual gate: encode a sample with V-JEPA, then measure per token set what a small probe can read from it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from embodied_rl.b3.dataset import dataset_dir
from embodied_rl.b3.features import encode_clips, load_encoder
from embodied_rl.b3.scenes import load_b3_config, zone_pixel
from embodied_rl.b3.visual_gate import (
    LIMITS,
    PIXEL_CHECK,
    TOKEN_SETS,
    failed_limits,
    patch_colors,
    score,
    select_clips,
    shares_a_cell,
    token_positions,
    train_probe,
)

SAMPLE = {"train": {"relation": 700, "distractor": 300}, "val": {"relation": 400, "distractor": 200}}
SAVED_PARTS = ("pooled", "last_12", "strip_24")


def encode(cfg: dict, split: str, out_dir: Path, *, batch_size: int, device: str) -> None:
    """Save the needed parts of the encoder output as FP16 arrays, one row per clip."""
    split_dir = dataset_dir(cfg) / "splits" / split
    clips = select_clips(split_dir, list(cfg["colors"]), **SAMPLE[split])["clip"]
    encoder = load_encoder(cfg, device)
    parts: dict[str, list[np.ndarray]] = {name: [] for name in SAVED_PARTS}
    pixels = []
    for frames, reduced in encode_clips(encoder, split_dir, clips.tolist(), batch_size=batch_size, device=device):
        pixels.extend(patch_colors(clip[-1]) for clip in frames)
        for name in SAVED_PARTS:
            parts[name].append(reduced[name].half().cpu().numpy())
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, chunks in parts.items():
        values = np.concatenate(chunks)
        if not np.isfinite(values).all():
            raise ValueError(f"V-JEPA gave non-finite values in {name}.")
        np.save(out_dir / f"{split}_{name}.npy", values)
    np.save(out_dir / f"{split}_{PIXEL_CHECK}.npy", np.array(pixels, dtype=np.float32))
    np.save(out_dir / f"{split}_clips.npy", clips)


def load_tokens(out_dir: Path, split: str, token_set: str) -> np.ndarray:
    if token_set == PIXEL_CHECK:
        return np.load(out_dir / f"{split}_{PIXEL_CHECK}.npy")
    parts = []
    for name in TOKEN_SETS[token_set]:
        part = np.load(out_dir / f"{split}_{'strip_24' if name == 'strip_12' else name}.npy")
        if name == "strip_12":
            part = part.reshape(len(part), 12, 2, 3, -1).astype(np.float32).mean(axis=2).reshape(len(part), 36, -1)
        parts.append(part.astype(np.float16))
    return np.concatenate(parts, axis=1)


def probe(cfg: dict, out_dir: Path, *, seeds: int, epochs: int, device: str, out_json: Path) -> None:
    labels = {}
    for split in SAMPLE:
        labels[split] = select_clips(dataset_dir(cfg) / "splits" / split, list(cfg["colors"]), **SAMPLE[split])
        if not np.array_equal(labels[split]["clip"], np.load(out_dir / f"{split}_clips.npy")):
            raise ValueError(f"The saved features of '{split}' belong to other clips. Run `encode` again.")
    shared_cell = shares_a_cell(labels["val"]["centers_mm"], lambda center: zone_pixel(cfg, center)[0])
    positions = token_positions()
    report = {
        "sample": SAMPLE,
        "epochs": epochs,
        "limits": LIMITS,
        "val_clips": len(shared_cell),
        "val_clips_with_shared_cell": int(shared_cell.sum()),
        "token_sets": {},
    }
    for token_set in (PIXEL_CHECK, *TOKEN_SETS):
        train_tokens, val_tokens = (load_tokens(out_dir, split, token_set) for split in ("train", "val"))
        names = ("strip_24",) if token_set == PIXEL_CHECK else TOKEN_SETS[token_set]
        started = time.perf_counter()
        runs = []
        for seed in range(seeds):
            predict = train_probe(
                train_tokens,
                np.concatenate([positions[name] for name in names]),
                labels["train"],
                n_colors=len(cfg["colors"]),
                center_scale_mm=cfg["zones"]["center_range_mm"],
                seed=seed,
                epochs=epochs,
                device=device,
            )
            runs.append(score(predict(val_tokens), labels["val"], shared_cell))
        mean = {name: float(np.mean([run[name] for run in runs])) for name in LIMITS}
        failed = [name for name in failed_limits(mean) if token_set != PIXEL_CHECK or name != "motion"]
        report["token_sets"][token_set] = {
            "n_tokens": train_tokens.shape[1],
            "mean": mean,
            "failed_limits": failed,
            "per_seed": runs,
        }
        print(f"{token_set} ({train_tokens.shape[1]} tokens, {time.perf_counter() - started:.0f} s):", flush=True)
        print("  ", {k: round(v, 3) for k, v in mean.items()}, "failed:", failed, flush=True)
    passed = [name for name in TOKEN_SETS if not report["token_sets"][name]["failed_limits"]]
    report["selected"] = passed[0] if passed else None
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("selected:", report["selected"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["encode", "probe"])
    ap.add_argument("--config", type=Path, default=Path("configs/gate_b3.yaml"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/b3/visual_gate"))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()
    cfg = load_b3_config(args.config)
    if args.command == "encode":
        for split in SAMPLE:
            encode(cfg, split, args.out_dir, batch_size=args.batch_size, device=args.device)
    else:
        out_json = args.out_dir / "report.json"
        probe(cfg, args.out_dir, seeds=args.seeds, epochs=args.epochs, device=args.device, out_json=out_json)


if __name__ == "__main__":
    main()
