"""Frozen V-JEPA 2.1 ViT-L/16 spatiotemporal feature extractor and checksum-verified sharded cache.

Implements Section 3.1 of `docs/GATE_B1_IMPLEMENTATIEPLAN.md`:
  - Loads `vjepa2_1_vit_large_384` via torch.hub, keeping ONLY the encoder in `eval()` with `requires_grad_(False)`.
  - Preprocesses 8-frame 384x384 RGB clips WITHOUT center-crop into `[B, 3, 8, 384, 384]`.
  - Enforces exact spatiotemporal token grid contract (`4 * 24 * 24 = 2304` tokens -> fail-fast on deviation).
  - Pools each of the 4 temporal tubelets independently to `6 x 6` (`[B, 4, 6, 6, D_v]`, 144 tokens, FP16).
  - Supports single-frame control modes (`repeat_last`, `repeat_first`, `shuffle_frames`) by re-encoding cleanly.
  - Uses bounded sliding-window prefetch (`deque` of 8 in-flight `.npz` reads -> ~150 MB host RAM, zero OOM)
    and writes checksum-verified shards with safe resume.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from embodied_rl.b1.dataset import compute_dataset_hash, get_dataset_dir


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VALID_CLIP_MODES = ("full", "repeat_last", "repeat_first", "shuffle_frames")


def compute_vision_cache_key(
    cfg: dict[str, Any],
    split_name: str,
    *,
    clip_mode: str = "full",
    pool_grid: int | None = None,
    backbone: str | None = None,
    hub_revision: str = "main",
) -> str:
    """Deterministic cache key covering dataset, timestamps, preprocessing, pooling, model revision, and dtype."""
    if clip_mode not in VALID_CLIP_MODES:
        raise ValueError(f"Invalid clip_mode '{clip_mode}'; expected one of {VALID_CLIP_MODES}")
    vis_cfg = cfg["vision"]
    vid_cfg = cfg["video"]
    key_obj = {
        "dataset_hash": compute_dataset_hash(cfg),
        "split": split_name,
        "clip_mode": clip_mode,
        "history_times_ms": list(vid_cfg["history_times_ms"]),
        "img_size": int(vid_cfg["img_size"]),
        "color_order": "RGB",
        "preprocessing": "uint8_div255_imagenet_nocrop",
        "pool_grid": int(pool_grid if pool_grid is not None else vis_cfg["spatial_pool_grid"]),
        "backbone": str(backbone if backbone is not None else vis_cfg["backbone"]),
        "hub_revision": hub_revision,
        "dtype": str(vis_cfg.get("dtype", "float16")),
    }
    raw = json.dumps(key_obj, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:12]
    return f"{split_name}_{clip_mode}_g{key_obj['pool_grid']}_{digest}"


def transform_clip_for_mode(
    frames: np.ndarray,
    clip_mode: str,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Apply deterministic control intervention to an `(T, H, W, 3)` uint8 clip before encoding."""
    if clip_mode == "full":
        return frames
    t_len = frames.shape[0]
    if clip_mode == "repeat_last":
        return np.repeat(frames[-1:], t_len, axis=0)
    if clip_mode == "repeat_first":
        return np.repeat(frames[:1], t_len, axis=0)
    if clip_mode == "shuffle_frames":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(t_len)
        if np.array_equal(perm, np.arange(t_len)) and t_len >= 2:
            perm[0], perm[-1] = perm[-1], perm[0]
        return frames[perm]
    raise ValueError(f"Unsupported clip_mode: {clip_mode}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def pool_spatiotemporal_grid_np(
    tokens: np.ndarray,
    *,
    n_time: int = 4,
    src_grid: int = 24,
    dst_grid: int = 6,
) -> np.ndarray:
    """Pure-NumPy reference pooling `(B, n_time * src_grid^2, D)` -> `(B, n_time, dst_grid, dst_grid, D)`.

    Raises ValueError on any token count or divisibility mismatch.
    """
    if tokens.ndim != 3:
        raise ValueError(f"Expected 3D tensor (B, N, D), got shape {tokens.shape}")
    b, n_tok, d = tokens.shape
    expected = n_time * src_grid * src_grid
    if n_tok != expected:
        raise ValueError(
            f"V-JEPA token contract violation: expected {n_time}x{src_grid}x{src_grid}={expected} tokens, got {n_tok}"
        )
    if src_grid % dst_grid != 0:
        raise ValueError(f"src_grid={src_grid} must be divisible by dst_grid={dst_grid}")
    stride = src_grid // dst_grid
    x = tokens.reshape(b, n_time, dst_grid, stride, dst_grid, stride, d)
    return x.mean(axis=(3, 5)).astype(np.float16)


def pool_spatiotemporal_grid_torch(
    tokens,
    *,
    n_time: int = 4,
    src_grid: int = 24,
    dst_grid: int = 6,
):
    """GPU-native pooling `(B, n_time * src_grid^2, D)` -> `(B, n_time, dst_grid, dst_grid, D)` (FP16)."""
    import torch

    if tokens.ndim != 3:
        raise ValueError(f"Expected 3D tensor (B, N, D), got shape {tuple(tokens.shape)}")
    b, n_tok, d = tokens.shape
    expected = n_time * src_grid * src_grid
    if n_tok != expected:
        raise ValueError(
            f"V-JEPA token contract violation: expected {n_time}x{src_grid}x{src_grid}={expected} tokens, got {n_tok}"
        )
    if src_grid % dst_grid != 0:
        raise ValueError(f"src_grid={src_grid} must be divisible by dst_grid={dst_grid}")
    stride = src_grid // dst_grid
    x = tokens.float().reshape(b, n_time, dst_grid, stride, dst_grid, stride, d)
    return x.mean(dim=(3, 5)).to(torch.float16)


def _select_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_frozen_vjepa21_encoder(
    backbone: str = "vjepa2_1_vit_large_384",
    *,
    device: str | None = None,
    hub_repo: str = "facebookresearch/vjepa2",
    hub_revision: str = "main",
):
    """Load Meta V-JEPA 2.1 encoder ONLY in eval() with requires_grad_(False).

    Keeps weights in fp32 so CUDA `autocast(bfloat16)` runs cleanly without RoPE dtype mismatches.
    """
    import torch

    dev = device or _select_device()
    repo_spec = f"{hub_repo}:{hub_revision}" if hub_revision else hub_repo
    loaded = torch.hub.load(repo_spec, backbone)
    encoder = loaded[0] if isinstance(loaded, (tuple, list)) else loaded
    encoder = encoder.to(device=dev).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder, dev


def encode_split_vision_cache(
    cfg: dict[str, Any],
    split_name: str,
    *,
    out_dir: Path | None = None,
    clip_mode: str = "full",
    pool_grid: int | None = None,
    batch_size: int = 8,
    shard_size: int = 256,
    device: str | None = None,
    hub_revision: str = "main",
    encoder_override: Any = None,
) -> dict[str, Any]:
    """Extract frozen V-JEPA 2.1 `[4, pool_grid, pool_grid, D_v]` FP16 features into checksummed shards.

    Resumes cleanly across already-completed valid shards. Designed to run in its own process
    before Qwen3-4B is ever loaded.
    """
    import torch

    ds_dir = get_dataset_dir(cfg, out_dir=out_dir)
    split_dir = ds_dir / "splits" / split_name
    manifest_path = split_dir / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest at {manifest_path}; run `collect --split {split_name}` first.")
    manifest = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    vis_cfg = cfg["vision"]
    vid_cfg = cfg["video"]
    backbone = str(vis_cfg["backbone"])
    eff_pool_grid = int(pool_grid if pool_grid is not None else vis_cfg["spatial_pool_grid"])
    img_target = int(vid_cfg["img_size"])
    n_frames = int(vid_cfg["history_frames"])
    n_time = n_frames // 2  # V-JEPA 2.1 tubelet_size = 2 -> 8 frames -> 4 temporal windows
    src_grid = img_target // 16  # ViT-L/16 -> 384 / 16 = 24

    cache_key = compute_vision_cache_key(
        cfg,
        split_name,
        clip_mode=clip_mode,
        pool_grid=eff_pool_grid,
        backbone=backbone,
        hub_revision=hub_revision,
    )
    cache_dir = ds_dir / "features" / cache_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "index.json"

    # Load existing verified shards for safe resume
    existing_index: dict[str, Any] = {}
    if index_path.exists():
        existing_index = json.loads(index_path.read_text(encoding="utf-8"))
        # Verify existing shard checksums before trusting resume state
        valid_shards: dict[str, dict[str, Any]] = {}
        for sh_name, sh_meta in existing_index.get("shards", {}).items():
            sh_path = cache_dir / sh_name
            if sh_path.exists() and _sha256_file(sh_path) == sh_meta.get("sha256"):
                valid_shards[sh_name] = sh_meta
        existing_index["shards"] = valid_shards

    done_hids: set[str] = set()
    for sh_meta in existing_index.get("shards", {}).values():
        done_hids.update(sh_meta.get("history_ids", []))

    todo_rows = [r for r in manifest if r["history_id"] not in done_hids]
    if not todo_rows and existing_index.get("shards"):
        print(f"[GateB1/encode] Cache complete ({len(done_hids)} clips) -> {cache_dir}", flush=True)
        return existing_index

    t0 = time.perf_counter()
    if encoder_override is not None:
        encoder = encoder_override
        dev = device or _select_device()
    else:
        print(f"[GateB1/encode] Loading frozen {backbone} (rev={hub_revision})...", flush=True)
        encoder, dev = load_frozen_vjepa21_encoder(backbone, device=device, hub_revision=hub_revision)

    mean_t = torch.tensor(IMAGENET_MEAN, device=dev, dtype=torch.float32).view(1, 3, 1, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=dev, dtype=torch.float32).view(1, 3, 1, 1, 1)
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else nullcontext()
    )

    def _load_clip(row: dict[str, Any]) -> tuple[str, np.ndarray]:
        clip_path = split_dir / row["clip_file"]
        with np.load(clip_path) as arr:
            frames = arr["frames"]
        seed_int = int(hashlib.sha256(row["history_id"].encode("utf-8")).hexdigest()[:8], 16)
        frames = transform_clip_for_mode(frames, clip_mode, seed=seed_int)
        return row["history_id"], frames

    shards_meta: dict[str, dict[str, Any]] = dict(existing_index.get("shards", {}))
    next_shard_idx = len(shards_meta)
    d_vis = int(existing_index.get("d_vis", 0))

    cur_hids: list[str] = []
    cur_feats: list[np.ndarray] = []

    def _flush_shard() -> None:
        nonlocal next_shard_idx
        if not cur_hids:
            return
        sh_name = f"shard_{next_shard_idx:04d}.npz"
        sh_path = cache_dir / sh_name
        sh_tmp = cache_dir / f"{sh_name}.tmp.npz"
        stacked = np.stack(cur_feats, axis=0).astype(np.float16)  # (N, 4, g, g, D_v)
        if not np.all(np.isfinite(stacked)):
            raise ValueError(f"Non-finite V-JEPA features detected before saving {sh_name}!")
        np.savez(sh_tmp, features=stacked, history_ids=np.asarray(cur_hids))
        sh_tmp.replace(sh_path)
        shards_meta[sh_name] = {
            "sha256": _sha256_file(sh_path),
            "count": len(cur_hids),
            "shape": list(stacked.shape),
            "history_ids": list(cur_hids),
        }
        next_shard_idx += 1
        cur_hids.clear()
        cur_feats.clear()

    # Bounded sliding-window prefetch (8 in-flight `.npz` reads -> constant low host RAM!)
    prefetch = max(8, batch_size * 2)
    batch_hids: list[str] = []
    batch_frames: list[np.ndarray] = []
    encoded_count = 0

    def _run_batch() -> None:
        nonlocal d_vis, encoded_count
        if not batch_frames:
            return
        # (B, T, H, W, 3) uint8 -> (B, 3, T, H, W) fp32 in [0, 1] -> ImageNet normalized
        x_np = np.stack(batch_frames, axis=0)
        x = torch.from_numpy(x_np).to(device=dev, non_blocking=(dev == "cuda"))
        x = x.permute(0, 4, 1, 2, 3).to(torch.float32) * (1.0 / 255.0)
        if x.shape[-2] != img_target or x.shape[-1] != img_target:
            b_, c_, t_, h_, w_ = x.shape
            x = torch.nn.functional.interpolate(
                x.permute(0, 2, 1, 3, 4).reshape(b_ * t_, c_, h_, w_),
                size=(img_target, img_target),
                mode="bilinear",
                align_corners=False,
            ).reshape(b_, t_, c_, img_target, img_target).permute(0, 2, 1, 3, 4)
        x = (x - mean_t) / std_t

        with autocast_ctx:
            out = encoder(x)
        if hasattr(out, "last_hidden_state"):
            out = out.last_hidden_state
        pooled = pool_spatiotemporal_grid_torch(
            out,
            n_time=n_time,
            src_grid=src_grid,
            dst_grid=eff_pool_grid,
        )
        pooled_np = pooled.cpu().numpy()  # (B, 4, g, g, D_v) fp16
        d_vis = int(pooled_np.shape[-1])
        for i, hid in enumerate(batch_hids):
            cur_hids.append(hid)
            cur_feats.append(pooled_np[i])
        encoded_count += len(batch_hids)
        batch_hids.clear()
        batch_frames.clear()
        if len(cur_hids) >= shard_size:
            _flush_shard()

    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as io_pool:
        rec_iter = iter(todo_rows)
        in_flight: deque = deque()
        for _ in range(min(prefetch, len(todo_rows))):
            in_flight.append(io_pool.submit(_load_clip, next(rec_iter)))

        while in_flight:
            fut = in_flight.popleft()
            nxt = next(rec_iter, None)
            if nxt is not None:
                in_flight.append(io_pool.submit(_load_clip, nxt))
            hid, frames = fut.result()
            batch_hids.append(hid)
            batch_frames.append(frames)
            if len(batch_frames) >= batch_size:
                _run_batch()
                if encoded_count % 64 == 0 or encoded_count == len(todo_rows):
                    el = time.perf_counter() - t0
                    print(
                        f"[GateB1/encode:{split_name}/{clip_mode}] {encoded_count}/{len(todo_rows)} "
                        f"clips ({encoded_count/max(el,1e-3):.1f} clip/s, D_v={d_vis})",
                        flush=True,
                    )
        _run_batch()
        _flush_shard()

    if encoder_override is None:
        del encoder
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()

    index_obj = {
        "cache_key": cache_key,
        "dataset_hash": compute_dataset_hash(cfg),
        "split": split_name,
        "clip_mode": clip_mode,
        "backbone": backbone,
        "hub_revision": hub_revision,
        "img_size": img_target,
        "n_time": n_time,
        "pool_grid": eff_pool_grid,
        "n_visual_tokens": n_time * eff_pool_grid * eff_pool_grid,
        "d_vis": d_vis,
        "dtype": "float16",
        "total_clips": sum(m["count"] for m in shards_meta.values()),
        "shards": shards_meta,
    }
    index_path.write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")
    return index_obj


def load_vision_cache(
    cache_dir: Path | str,
    *,
    verify_checksums: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load and validate all FP16 `[4, g, g, D_v]` features from a sharded vision cache."""
    cdir = Path(cache_dir)
    index_path = cdir / "index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Vision cache index missing: {index_path}")
    meta = json.loads(index_path.read_text(encoding="utf-8"))
    expected_tail = (int(meta["n_time"]), int(meta["pool_grid"]), int(meta["pool_grid"]), int(meta["d_vis"]))

    feats: dict[str, np.ndarray] = {}
    for sh_name, sh_meta in meta["shards"].items():
        sh_path = cdir / sh_name
        if not sh_path.exists():
            raise FileNotFoundError(f"Missing cache shard: {sh_path}")
        if verify_checksums and _sha256_file(sh_path) != sh_meta["sha256"]:
            raise ValueError(f"Checksum mismatch on cache shard {sh_path}!")
        with np.load(sh_path) as arr:
            f_arr = arr["features"]
            hids = [str(x) for x in arr["history_ids"].tolist()]
        if f_arr.shape[1:] != expected_tail:
            raise ValueError(f"Shape mismatch in {sh_name}: got {f_arr.shape[1:]}, expected {expected_tail}")
        if not np.all(np.isfinite(f_arr)):
            raise ValueError(f"Non-finite values in cache shard {sh_name}!")
        for i, hid in enumerate(hids):
            feats[hid] = f_arr[i]

    return feats, meta
