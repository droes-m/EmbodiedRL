"""Frozen V-JEPA features for Gate B3: 180 tokens per clip (4 x 6 x 6 grid, then the 12 x 3 zone strip)."""

from __future__ import annotations

from collections.abc import Iterator
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from embodied_rl.b1.vision import IMAGENET_MEAN, IMAGENET_STD, load_frozen_vjepa21_encoder
from embodied_rl.b3.dataset import dataset_dir, read_jsonl
from embodied_rl.b3.scenes import dataset_hash
from embodied_rl.b3.visual_gate import TOKEN_SETS, reduce_tokens

TOKEN_SET = "plus_strip_12x3"  # Chosen in docs/GATE_B3_ONTWERP.md, section 11.
TOKENS_PER_CLIP, FEATURE_DIM = 180, 1024


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_encoder(cfg: dict[str, Any], device: str) -> Any:
    vision = cfg["vision"]
    encoder, _, _ = load_frozen_vjepa21_encoder(
        vision["backbone"],
        device=device,
        hub_repo=vision["hub_repo"],
        hub_revision=vision["hub_revision"],
        checkpoint_url=vision["checkpoint_url"],
        checkpoint_sha256=vision["checkpoint_sha256"],
    )
    return encoder


def encode_clips(
    encoder: Any, split_dir: Path, clip_ids: list[str], *, batch_size: int, device: str
) -> Iterator[tuple[np.ndarray, dict[str, Any]]]:
    """Yield the frames and the reduced tokens per batch. BF16 autocast on every device, as in Gate B1 on Colab.

    Every clip is first compared with its hash in the manifest.
    """
    import torch

    clip_hashes = {row["history_id"]: row["clip_hash"] for row in read_jsonl(split_dir / "manifest.jsonl")}
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1, 1) for v in (IMAGENET_MEAN, IMAGENET_STD))
    started = time.perf_counter()
    for start in range(0, len(clip_ids), batch_size):
        ids = clip_ids[start : start + batch_size]
        frames = np.stack([np.load(split_dir / "clips" / f"{clip_id}.npz")["frames"] for clip_id in ids])
        for clip_id, clip in zip(ids, frames, strict=True):
            if hashlib.sha256(clip.tobytes()).hexdigest()[:16] != clip_hashes[clip_id]:
                raise ValueError(f"The frames of {clip_id} do not match the manifest.")
        video = torch.from_numpy(frames).to(device).permute(0, 4, 1, 2, 3).float() / 255.0
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
            tokens = encoder((video - mean) / std)
        yield frames, reduce_tokens(tokens.float())
        done = start + len(ids)
        if done % 200 < batch_size or done == len(clip_ids):
            speed = done / (time.perf_counter() - started)
            print(f"[b3-encode] {split_dir.name}: {done}/{len(clip_ids)} clips, {speed:.1f} per second", flush=True)


def features_dir(cfg: dict[str, Any], split: str, out_dir: Path | None = None) -> Path:
    return dataset_dir(cfg, out_dir) / "features" / f"{split}_{TOKEN_SET}"


def _identity(cfg: dict[str, Any], split: str, out_dir: Path | None) -> dict[str, Any]:
    """What the features of a split depend on. Features with another identity are never used."""
    return {
        "dataset_hash": dataset_hash(cfg),
        "manifest_sha256": sha256_file(dataset_dir(cfg, out_dir) / "splits" / split / "manifest.jsonl"),
        "token_set": TOKEN_SET,
        "encoder": cfg["vision"]["checkpoint_sha256"],
    }


def _clip_ids(cfg: dict[str, Any], split: str, out_dir: Path | None) -> list[str]:
    return [row["history_id"] for row in read_jsonl(dataset_dir(cfg, out_dir) / "splits" / split / "manifest.jsonl")]


def encode_split(
    cfg: dict[str, Any], split: str, *, device: str, out_dir: Path | None = None, batch_size: int = 4
) -> dict[str, Any]:
    """Encode every clip of a split into one FP16 array. Valid features of the same clips are kept."""
    target = features_dir(cfg, split, out_dir)
    if (target / "index.json").exists():
        return load_features(cfg, split, out_dir=out_dir)[1]
    split_dir = dataset_dir(cfg, out_dir) / "splits" / split
    clip_ids = _clip_ids(cfg, split, out_dir)
    encoder = load_encoder(cfg, device)
    chunks = []
    for _, parts in encode_clips(encoder, split_dir, clip_ids, batch_size=batch_size, device=device):
        chunks.append(np.concatenate([parts[name].half().cpu().numpy() for name in TOKEN_SETS[TOKEN_SET]], axis=1))
    features = np.concatenate(chunks)
    target.mkdir(parents=True, exist_ok=True)
    np.save(target / "features.npy", features)
    index = {
        **_identity(cfg, split, out_dir),
        "shape": list(features.shape),
        "features_sha256": sha256_file(target / "features.npy"),
        "encoded_on": device,
        "clip_ids": clip_ids,
    }
    (target / "index.json").write_text(json.dumps(index) + "\n", encoding="utf-8")
    return load_features(cfg, split, out_dir=out_dir)[1]


def load_features(
    cfg: dict[str, Any], split: str, *, out_dir: Path | None = None
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Return the `(180, 1024)` tokens per clip and the index, after checking that every row belongs to its clip.

    The hash of the array protects the values. The clip ids must equal the manifest, because swapped ids would give a
    policy that trains normally on the wrong videos.
    """
    target = features_dir(cfg, split, out_dir)
    index = json.loads((target / "index.json").read_text(encoding="utf-8"))
    for key, expected in _identity(cfg, split, out_dir).items():
        if index[key] != expected:
            raise ValueError(f"The features of split '{split}' have another {key}: {index[key]}, expected {expected}.")
    clip_ids = _clip_ids(cfg, split, out_dir)
    if index["clip_ids"] != clip_ids or len(set(clip_ids)) != len(clip_ids):
        raise ValueError(f"The features of split '{split}' do not have the clips of the manifest, in the same order.")
    if index["features_sha256"] != sha256_file(target / "features.npy"):
        raise ValueError(f"The feature file of split '{split}' is damaged.")
    features = np.load(target / "features.npy")
    if features.shape != (len(clip_ids), TOKENS_PER_CLIP, FEATURE_DIM) or features.dtype != np.float16:
        raise ValueError(f"The features of split '{split}' have shape {features.shape} and type {features.dtype}.")
    if not np.isfinite(features).all():
        raise ValueError(f"The features of split '{split}' contain non-finite values.")
    return dict(zip(clip_ids, features, strict=True)), index
