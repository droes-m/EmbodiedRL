"""Frozen V-JEPA 2.1 ViT-L/16 spatiotemporal feature extractor and checksum-verified sharded cache.

Implements Section 3.1 of `docs/GATE_B1_IMPLEMENTATIEPLAN.md` (with Week 2 audit fixes):
  - Instantiates `vjepa2_1_vit_large_384` with `pretrained=False` (bypassing Meta's broken `localhost:8300`
    URL on `main`) and explicitly downloads/loads Meta's official public ViT-L/384 checkpoint
    (`vjepa2_1_vitl_dist_vitG_384.pt`), extracting `ema_encoder` with `strict=True` and SHA-256 verification.
  - Runs a 1-clip dummy shape check (`(1, 3, 8, 384, 384) -> (1, 2304, D_v)`) before encoding.
  - Bakes the split's exact manifest `(history_id, clip_hash, physics_hash)` fingerprint, split config,
    and checkpoint SHA-256 directly into the cache key -> zero stale feature reuse when RGB clips change!
  - Uses monotonic shard indexing (`max(valid_shard_idx) + 1`) so resuming after corrupting any shard
    (including `shard_0000.npz` out of 3) NEVER overwrites valid shards and restores 100% of clips.
  - Supports all 5 causal/temporal interventions: `full`, `repeat_last`, `repeat_first`, `shuffle_frames`,
    and `reverse_frames`.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gc
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any
import urllib.request

import numpy as np

from embodied_rl.b1.dataset import compute_dataset_hash, get_dataset_dir


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VALID_CLIP_MODES = ("full", "repeat_last", "repeat_first", "shuffle_frames", "reverse_frames")
DEFAULT_VJEPA2_HUB_REV = "204698b45b3712590f06245fbfba32d3be539812"
DEFAULT_VJEPA21_CKPT_URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt"
_SHARD_RE = re.compile(r"^shard_(\d+)\.npz$")


def compute_manifest_fingerprint(manifest: list[dict[str, Any]], split_dir: Path | None = None) -> str:
    """Deterministic SHA-256 over `(history_id, clip_hash, physics_hash, actual_clip_file_sha256)`.

    When `split_dir` is provided, hashes the actual `.npz` bytes on disk so even in-place clip
    modifications that did not update `manifest.jsonl` still invalidate the cache key!
    """
    entries = []
    for r in sorted(manifest, key=lambda item: str(item["history_id"])):
        file_sha = ""
        if split_dir is not None and r.get("clip_file"):
            cpath = split_dir / str(r["clip_file"])
            if not cpath.exists():
                raise FileNotFoundError(f"Missing clip file referenced by manifest: {cpath}")
            file_sha = _sha256_file(cpath)
        entries.append((str(r["history_id"]), str(r.get("clip_hash", "")), str(r.get("physics_hash", "")), file_sha))
    return hashlib.sha256(json.dumps(entries).encode("utf-8")).hexdigest()[:16]


def load_split_manifest(ds_dir: Path, split_name: str) -> list[dict[str, Any]]:
    manifest_path = ds_dir / "splits" / split_name / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest at {manifest_path}; run `collect --split {split_name}` first.")
    return [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def compute_vision_cache_key(
    cfg: dict[str, Any],
    split_name: str,
    *,
    clip_mode: str = "full",
    pool_grid: int | None = None,
    backbone: str | None = None,
    hub_revision: str | None = None,
    checkpoint_sha256: str = "",
    manifest_fingerprint: str = "",
) -> str:
    """Deterministic cache key covering dataset, split config, actual RGB clip hashes, preprocessing, and checkpoint."""
    if clip_mode not in VALID_CLIP_MODES:
        raise ValueError(f"Invalid clip_mode '{clip_mode}'; expected one of {VALID_CLIP_MODES}")
    vis_cfg = cfg["vision"]
    vid_cfg = cfg["video"]
    split_cfg = cfg.get("splits", {}).get(split_name, {})
    eff_rev = str(hub_revision if hub_revision is not None else vis_cfg.get("hub_revision", DEFAULT_VJEPA2_HUB_REV))
    eff_ckpt_url = str(vis_cfg.get("checkpoint_url", DEFAULT_VJEPA21_CKPT_URL))
    eff_ckpt_sha = str(checkpoint_sha256 or vis_cfg.get("checkpoint_sha256", ""))
    key_obj = {
        "dataset_hash": compute_dataset_hash(cfg),
        "split": split_name,
        "split_cfg": split_cfg,
        "manifest_fingerprint": manifest_fingerprint,
        "clip_mode": clip_mode,
        "history_times_ms": list(vid_cfg["history_times_ms"]),
        "img_size": int(vid_cfg["img_size"]),
        "color_order": "RGB",
        "preprocessing": "uint8_div255_imagenet_nocrop",
        "pool_grid": int(pool_grid if pool_grid is not None else vis_cfg["spatial_pool_grid"]),
        "backbone": str(backbone if backbone is not None else vis_cfg["backbone"]),
        "hub_revision": eff_rev,
        "checkpoint_url": eff_ckpt_url,
        "checkpoint_sha256": eff_ckpt_sha,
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
    if clip_mode == "reverse_frames":
        return np.ascontiguousarray(frames[::-1])
    if clip_mode == "shuffle_frames":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(t_len)
        if np.array_equal(perm, np.arange(t_len)) and t_len >= 2:
            perm[0], perm[-1] = perm[-1], perm[0]
        return np.ascontiguousarray(frames[perm])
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
    """Pure-NumPy reference pooling `(B, n_time * src_grid^2, D)` -> `(B, n_time, dst_grid, dst_grid, D)`."""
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


def clean_vjepa_ema_state_dict(raw_sd: dict[str, Any]) -> dict[str, Any]:
    """Strip DDP/wrapper prefixes (`module.`, `backbone.`) from Meta's `ema_encoder` state dict."""
    cleaned: dict[str, Any] = {}
    for k, v in raw_sd.items():
        nk = str(k)
        for prefix in ("module.", "backbone."):
            if nk.startswith(prefix):
                nk = nk[len(prefix) :]
        # Handle nested `module.backbone.` -> both stripped above in order
        if nk.startswith("module."):
            nk = nk[len("module.") :]
        cleaned[nk] = v
    return cleaned


def download_verified_checkpoint(
    url: str,
    *,
    cache_dir: Path | None = None,
    expected_sha256: str = "",
) -> tuple[Path, str]:
    """Download public V-JEPA 2.1 checkpoint atomically and verify SHA-256."""
    cdir = cache_dir or (Path.home() / ".cache" / "embodied_rl" / "vjepa2")
    cdir.mkdir(parents=True, exist_ok=True)
    fname = url.rstrip("/").split("/")[-1]
    ckpt_path = cdir / fname

    if not ckpt_path.exists():
        tmp_path = cdir / f"{fname}.tmp"
        print(f"[GateB1/vision] Downloading official checkpoint {url} -> {ckpt_path}...", flush=True)
        urllib.request.urlretrieve(url, tmp_path)
        tmp_path.replace(ckpt_path)

    actual_sha = _sha256_file(ckpt_path)
    if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
        raise ValueError(
            f"V-JEPA checkpoint SHA-256 mismatch for {ckpt_path}: expected {expected_sha256}, got {actual_sha}"
        )
    return ckpt_path, actual_sha


def load_frozen_vjepa21_encoder(
    backbone: str = "vjepa2_1_vit_large_384",
    *,
    device: str | None = None,
    hub_repo: str = "facebookresearch/vjepa2",
    hub_revision: str = DEFAULT_VJEPA2_HUB_REV,
    checkpoint_url: str = DEFAULT_VJEPA21_CKPT_URL,
    checkpoint_sha256: str = "",
    img_size: int = 384,
    n_frames: int = 8,
):
    """Instantiate V-JEPA 2.1 encoder (`pretrained=False`), load official `ema_encoder` with `strict=True`, and verify shape.

    Avoids Meta's broken `VJEPA_BASE_URL = "http://localhost:8300"` on `facebookresearch/vjepa2:main`.
    Keeps encoder weights in fp32 so CUDA `autocast(bfloat16)` runs cleanly without RoPE dtype mismatches.
    """
    import torch

    dev = device or _select_device()
    repo_spec = f"{hub_repo}:{hub_revision}" if hub_revision else hub_repo
    # Always pass pretrained=False so torch.hub NEVER tries to hit Meta's broken localhost:8300 URL!
    loaded = torch.hub.load(repo_spec, backbone, pretrained=False)
    encoder = loaded[0] if isinstance(loaded, (tuple, list)) else loaded

    ckpt_path, actual_sha = download_verified_checkpoint(checkpoint_url, expected_sha256=checkpoint_sha256)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "ema_encoder" not in ckpt:
        keys = list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt).__name__
        raise KeyError(f"Expected 'ema_encoder' in V-JEPA checkpoint {ckpt_path}, found: {keys}")

    clean_sd = clean_vjepa_ema_state_dict(ckpt["ema_encoder"])
    encoder.load_state_dict(clean_sd, strict=True)
    del ckpt, clean_sd

    encoder = encoder.to(device=dev).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    # Mandatory 1-clip dummy shape verification before encoding
    expected_tokens = (n_frames // 2) * (img_size // 16) * (img_size // 16)
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else nullcontext()
    )
    with torch.inference_mode(), autocast_ctx:
        dummy = torch.zeros((1, 3, n_frames, img_size, img_size), device=dev, dtype=torch.float32)
        out = encoder(dummy)
        if hasattr(out, "last_hidden_state"):
            out = out.last_hidden_state
    if out.ndim != 3 or int(out.shape[1]) != expected_tokens or not bool(torch.isfinite(out).all().item()):
        raise RuntimeError(
            f"V-JEPA 2.1 dummy forward failed contract: got shape {tuple(out.shape)}, expected (1, {expected_tokens}, D_v)"
        )
    print(
        f"[GateB1/vision] Loaded & verified {backbone} ema_encoder (strict=True, "
        f"sha256={actual_sha}, out={tuple(out.shape)}) on {dev}",
        flush=True,
    )
    return encoder, dev, actual_sha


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
    hub_revision: str | None = None,
    encoder_override: Any = None,
    checkpoint_sha_override: str = "",
) -> dict[str, Any]:
    """Extract frozen V-JEPA 2.1 `[4, pool_grid, pool_grid, D_v]` FP16 features into checksummed shards.

    Cache identity includes the split's exact manifest `(history_id, clip_hash, physics_hash)` fingerprint
    and checkpoint SHA-256. Partial shard corruption safely preserves valid shards and writes missing clips
    to new monotonic shard indices without ever overwriting valid shards.
    """
    import torch

    ds_dir = get_dataset_dir(cfg, out_dir=out_dir)
    split_dir = ds_dir / "splits" / split_name
    manifest = load_split_manifest(ds_dir, split_name)
    manifest_fp = compute_manifest_fingerprint(manifest, split_dir=split_dir)

    vis_cfg = cfg["vision"]
    vid_cfg = cfg["video"]
    backbone = str(vis_cfg["backbone"])
    hub_repo = str(vis_cfg.get("hub_repo", "facebookresearch/vjepa2"))
    eff_rev = str(hub_revision if hub_revision is not None else vis_cfg.get("hub_revision", DEFAULT_VJEPA2_HUB_REV))
    ckpt_url = str(vis_cfg.get("checkpoint_url", DEFAULT_VJEPA21_CKPT_URL))
    cfg_ckpt_sha = str(checkpoint_sha_override or vis_cfg.get("checkpoint_sha256", ""))
    eff_pool_grid = int(pool_grid if pool_grid is not None else vis_cfg["spatial_pool_grid"])
    img_target = int(vid_cfg["img_size"])
    n_frames = int(vid_cfg["history_frames"])
    n_time = n_frames // 2
    src_grid = img_target // 16

    t0 = time.perf_counter()
    encoder = None
    dev = device or _select_device()
    actual_ckpt_sha = cfg_ckpt_sha

    # Fast-path cache check BEFORE downloading/loading V-JEPA 2.1 when checkpoint SHA-256 is pinned!
    expected_hids_all = {str(r["history_id"]) for r in manifest}
    if encoder_override is None and cfg_ckpt_sha:
        pre_key = compute_vision_cache_key(
            cfg,
            split_name,
            clip_mode=clip_mode,
            pool_grid=eff_pool_grid,
            backbone=backbone,
            hub_revision=eff_rev,
            checkpoint_sha256=cfg_ckpt_sha,
            manifest_fingerprint=manifest_fp,
        )
        pre_dir = ds_dir / "features" / pre_key
        pre_idx_p = pre_dir / "index.json"
        if pre_idx_p.exists():
            pre_idx = json.loads(pre_idx_p.read_text(encoding="utf-8"))
            pre_done: set[str] = set()
            all_shards_ok = bool(pre_idx.get("shards"))
            for sh_name, sh_meta in pre_idx.get("shards", {}).items():
                sh_path = pre_dir / sh_name
                if sh_path.exists() and _sha256_file(sh_path) == sh_meta.get("sha256"):
                    pre_done.update(str(h) for h in sh_meta.get("history_ids", []))
                else:
                    all_shards_ok = False
                    break
            if all_shards_ok and pre_done == expected_hids_all:
                print(
                    f"[GateB1/encode] Verified complete cache hit ({len(pre_done)} clips, skipped encoder load) -> {pre_dir}",
                    flush=True,
                )
                return pre_idx

    # Resolve cache key first using config sha (or download/verify checkpoint sha before locking key when real)
    if encoder_override is None:
        encoder, dev, actual_ckpt_sha = load_frozen_vjepa21_encoder(
            backbone,
            device=device,
            hub_repo=hub_repo,
            hub_revision=eff_rev,
            checkpoint_url=ckpt_url,
            checkpoint_sha256=cfg_ckpt_sha,
            img_size=img_target,
            n_frames=n_frames,
        )
    else:
        encoder = encoder_override
        actual_ckpt_sha = cfg_ckpt_sha or "mock_encoder"

    cache_key = compute_vision_cache_key(
        cfg,
        split_name,
        clip_mode=clip_mode,
        pool_grid=eff_pool_grid,
        backbone=backbone,
        hub_revision=eff_rev,
        checkpoint_sha256=actual_ckpt_sha,
        manifest_fingerprint=manifest_fp,
    )
    cache_dir = ds_dir / "features" / cache_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "index.json"

    # Load existing verified shards for safe resume; drop corrupted shards WITHOUT overwriting valid ones!
    existing_index: dict[str, Any] = {}
    valid_shards: dict[str, dict[str, Any]] = {}
    valid_shard_indices: list[int] = []
    if index_path.exists():
        existing_index = json.loads(index_path.read_text(encoding="utf-8"))
        for sh_name, sh_meta in existing_index.get("shards", {}).items():
            sh_path = cache_dir / sh_name
            if sh_path.exists() and _sha256_file(sh_path) == sh_meta.get("sha256"):
                valid_shards[sh_name] = sh_meta
                m = _SHARD_RE.match(sh_name)
                if m:
                    valid_shard_indices.append(int(m.group(1)))
            elif sh_path.exists():
                # Remove corrupted shard so it cannot confuse future inspections
                sh_path.unlink(missing_ok=True)

    # Also inspect any remaining shard files on disk so next_shard_idx strictly avoids all collisions
    for p in cache_dir.glob("shard_*.npz"):
        m = _SHARD_RE.match(p.name)
        if m:
            valid_shard_indices.append(int(m.group(1)))

    done_hids: set[str] = set()
    for sh_meta in valid_shards.values():
        done_hids.update(sh_meta.get("history_ids", []))

    todo_rows = [r for r in manifest if r["history_id"] not in done_hids]
    if not todo_rows and valid_shards:
        if encoder_override is None and encoder is not None:
            del encoder
            gc.collect()
            if dev == "cuda":
                torch.cuda.empty_cache()
        print(f"[GateB1/encode] Cache complete ({len(done_hids)} clips) -> {cache_dir}", flush=True)
        return existing_index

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

    shards_meta: dict[str, dict[str, Any]] = dict(valid_shards)
    next_shard_idx = max(valid_shard_indices, default=-1) + 1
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
        stacked = np.stack(cur_feats, axis=0).astype(np.float16)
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

    prefetch = max(8, batch_size * 2)
    batch_hids: list[str] = []
    batch_frames: list[np.ndarray] = []
    encoded_count = 0

    def _run_batch() -> None:
        nonlocal d_vis, encoded_count
        if not batch_frames:
            return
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
        pooled_np = pooled.cpu().numpy()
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
        "manifest_fingerprint": manifest_fp,
        "split": split_name,
        "clip_mode": clip_mode,
        "backbone": backbone,
        "hub_repo": hub_repo,
        "hub_revision": eff_rev,
        "checkpoint_url": ckpt_url,
        "checkpoint_sha256": actual_ckpt_sha,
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


def resolve_vision_cache_dir(
    cfg: dict[str, Any],
    split_name: str,
    *,
    out_dir: Path | None = None,
    clip_mode: str = "full",
    pool_grid: int | None = None,
    hub_revision: str | None = None,
    checkpoint_sha256: str = "",
) -> Path:
    """Resolve the matching feature cache directory for `(split, clip_mode)` verifying exact manifest fingerprint."""
    ds_dir = get_dataset_dir(cfg, out_dir=out_dir)
    split_dir = ds_dir / "splits" / split_name
    manifest = load_split_manifest(ds_dir, split_name)
    manifest_fp = compute_manifest_fingerprint(manifest, split_dir=split_dir)
    eff_grid = int(pool_grid if pool_grid is not None else cfg["vision"]["spatial_pool_grid"])
    eff_rev = str(hub_revision if hub_revision is not None else cfg["vision"].get("hub_revision", DEFAULT_VJEPA2_HUB_REV))
    eff_backbone = str(cfg["vision"]["backbone"])
    eff_ds_hash = compute_dataset_hash(cfg)

    if checkpoint_sha256 or cfg["vision"].get("checkpoint_sha256"):
        key = compute_vision_cache_key(
            cfg,
            split_name,
            clip_mode=clip_mode,
            pool_grid=eff_grid,
            hub_revision=hub_revision,
            checkpoint_sha256=checkpoint_sha256,
            manifest_fingerprint=manifest_fp,
        )
        return ds_dir / "features" / key

    # Match exact manifest_fingerprint + clip_mode + pool_grid + split among encoded caches
    feat_root = ds_dir / "features"
    matches: list[Path] = []
    if feat_root.exists():
        for cand in sorted(feat_root.glob(f"{split_name}_{clip_mode}_g{eff_grid}_*")):
            idx_p = cand / "index.json"
            if not idx_p.exists():
                continue
            meta = json.loads(idx_p.read_text(encoding="utf-8"))
            if (
                meta.get("manifest_fingerprint") == manifest_fp
                and meta.get("dataset_hash") == eff_ds_hash
                and meta.get("backbone") == eff_backbone
                and meta.get("hub_revision") == eff_rev
                and meta.get("clip_mode") == clip_mode
                and int(meta.get("pool_grid", -1)) == eff_grid
                and meta.get("split") == split_name
            ):
                matches.append(cand)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple vision caches match ({split_name}, {clip_mode}, manifest_fp={manifest_fp}): "
            f"{[m.name for m in matches]}; pin checkpoint_sha256 in config."
        )
    # Return canonical path (caller will raise clean FileNotFoundError)
    key = compute_vision_cache_key(
        cfg,
        split_name,
        clip_mode=clip_mode,
        pool_grid=eff_grid,
        hub_revision=hub_revision,
        manifest_fingerprint=manifest_fp,
    )
    return feat_root / key


def load_vision_cache(
    cache_dir: Path | str,
    *,
    verify_checksums: bool = True,
    expected_history_ids: set[str] | None = None,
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
            if hid in feats:
                raise ValueError(f"Duplicate history_id '{hid}' across cache shards in {cdir}!")
            feats[hid] = f_arr[i]

    if expected_history_ids is not None:
        got_ids = set(feats.keys())
        if got_ids != expected_history_ids:
            missing = sorted(expected_history_ids - got_ids)[:5]
            extra = sorted(got_ids - expected_history_ids)[:5]
            raise ValueError(
                f"Vision cache history_id mismatch in {cdir}: "
                f"missing={len(expected_history_ids - got_ids)} ({missing}), "
                f"extra={len(got_ids - expected_history_ids)} ({extra})"
            )

    return feats, meta
