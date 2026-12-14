"""Gate 1 Benchmark: Camera-Agnostic Code->V-JEPA Imagination (Model 2A) vs. Action->V-JEPA (Model 2B Full & Free).

Implements all post-audit scientific & engineering guarantees (`docs/VJEPA2_IMAGINATION_PLAN.md`):
  - **Camera-count & angle agnostic Set-Attention:** Both Model 2A and Model 2B accept ANY set of
    `C >= 1` cameras (`(B, ..., C, 5, D)`) using shared per-view weights + spatial quadrant embeddings
    (zero fixed camera-slot indices), and we explicitly test `C_eval = 1` generalization on a `C_train = 2` model!
  - **Causal motion encoding (P0-5):** Feeds causal 2-frame motion pairs `[f_{max(0, t-1)}, f_t]`
    into V-JEPA 2 / 2.1 with `do_center_crop=False` (real motion, zero future leakage, zero border crop).
  - **Zero code leakage (P0-1):** Strictly asserts zero `code_sha256` overlap between `train` and
    `val_unseen_code`, runs an automatic **random-code-embedding sanity check** (must score ~0.50),
    and runs a **`z_hat.detach()` visual-imagination-only probe** (proving `z_hat` carries outcome signal).
  - **Zero appearance-control leakage (P0-2):** Strictly asserts zero train overlap in `val_appearance_ctrl`
    and computes 1-to-1 paired AUROC drops under lighting/headlight/flicker/camera-pose jitter.
  - **Solves Trained-on-Snags Paradox (P0-3):** Trains BOTH **Model 2B-Full** (3-step rollout accuracy +
    linear snag probe) AND **Model 2B-Free** (trained ONLY on free-space `in_contact == 0` transitions,
    giving clean, persistent surprise spikes on real contact rim snags), compared symmetrically against
    Pixel-Diff (both ungated and `down_cmd`-gated).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

_SCRIPTS_DIR = str(Path(__file__).resolve().parent) if "__file__" in globals() else "scripts"
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gc
import inspect
import json
import math
import time

import numpy as np


def _safe_round(v: float | None, ndigits: int = 4) -> float | None:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return None
    return round(float(v), ndigits)


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Dependency-free exact Mann-Whitney / trapezoidal AUROC in [0, 1] (returns NaN if single-class)."""
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = y_score[order]
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(ranks[pos].sum())
    return (sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg)


def calibrated_surprise_score(
    z_real: np.ndarray,
    z_hat: np.ndarray,
    z_prev: np.ndarray,
    *,
    eps: float = 1e-3,
) -> tuple[float, float]:
    """Return `(raw_l1, calibrated_ratio)` averaged across arbitrary `(C, 5, D)` views."""
    raw = float(np.mean(np.abs(z_real - z_hat)))
    motion = float(np.mean(np.abs(z_real - z_prev)))
    expected_motion = float(np.mean(np.abs(z_hat - z_prev)))
    ratio = (raw / (motion + eps)) * min(2.0, expected_motion / (eps + 0.05))
    return raw, float(ratio)


def calibrated_surprise_batch(
    z_real: np.ndarray,
    z_hat: np.ndarray,
    z_prev: np.ndarray,
    *,
    eps: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized `(raw_l1, calibrated_ratio)` over `(N, C, 5, D)` arrays."""
    axes = tuple(range(1, z_real.ndim))
    raw = np.mean(np.abs(z_real - z_hat), axis=axes)
    motion = np.mean(np.abs(z_real - z_prev), axis=axes)
    expected_motion = np.mean(np.abs(z_hat - z_prev), axis=axes)
    ratio = (raw / (motion + eps)) * np.minimum(2.0, expected_motion / (eps + 0.05))
    return raw.astype(np.float64), ratio.astype(np.float64)


def evaluate_counterfactual_pair_ranking(
    records: list[dict],
    pred_scores: dict[int, float],
) -> tuple[float, int]:
    """Compute fraction of matched `(base, bug)` counterfactual pairs ranked in true reward order."""
    by_pair: dict[str, list[dict]] = {}
    for rec in records:
        pid = rec.get("pair_id")
        if pid and str(pid).startswith("pair_"):
            by_pair.setdefault(str(pid), []).append(rec)

    correct = 0
    total = 0
    for _pid, items in by_pair.items():
        if len(items) != 2:
            continue
        a, b = items[0], items[1]
        if abs(float(a["reward"]) - float(b["reward"])) < 0.25:
            continue
        sa = pred_scores.get(int(a["episode_id"]))
        sb = pred_scores.get(int(b["episode_id"]))
        if sa is None or sb is None:
            continue
        if (float(a["reward"]) > float(b["reward"])) == (sa > sb):
            correct += 1
        total += 1
    acc = (correct / total) if total > 0 else float("nan")
    return acc, total


def uniform_keyframe_indices(num_frames: int, k: int = 8) -> np.ndarray:
    if num_frames <= 1:
        return np.zeros(k, dtype=np.int64)
    return np.linspace(1, num_frames - 1, num=k).round().astype(np.int64)


def pool_spatial_quadrants(
    patch_tokens: np.ndarray,
    *,
    expected_grid: int | None = None,
) -> np.ndarray:
    """Pool `(N_patches, D)` into `(5, D)`: `[global, TL, TR, BL, BR]`.

    Raises ValueError if `expected_grid` is provided and `N_patches != expected_grid**2`,
    preventing silent spatio-temporal flattening bugs on multi-tubelet video tensors.
    """
    n_p, d = patch_tokens.shape
    if expected_grid is not None:
        if n_p != expected_grid * expected_grid:
            raise ValueError(
                f"Expected single-tubelet spatial grid {expected_grid}x{expected_grid}={expected_grid**2} "
                f"patches, got {n_p} (multi-tubelet tensor must be sliced to its last temporal tubelet first!)"
            )
        g = expected_grid
    else:
        g = int(round(math.sqrt(n_p)))
        if g * g != n_p or g < 2:
            raise ValueError(f"Non-square patch count {n_p}; pass explicit expected_grid.")

    grid = patch_tokens.reshape(g, g, d)
    mid = g // 2
    out = np.stack(
        [
            patch_tokens.mean(axis=0),
            grid[:mid, :mid].reshape(-1, d).mean(axis=0),
            grid[:mid, mid:].reshape(-1, d).mean(axis=0),
            grid[mid:, :mid].reshape(-1, d).mean(axis=0),
            grid[mid:, mid:].reshape(-1, d).mean(axis=0),
        ],
        axis=0,
    )
    return out.astype(np.float32)


def verify_zero_leakage_splits(
    manifest: list[dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    """Partition manifest into `(train_recs, val_unseen_code, val_appearance_ctrl)` with strict assertions."""
    train_recs = [r for r in manifest if r.get("split") == "train"]
    val_recs = [r for r in manifest if r.get("split") == "val_unseen_code"]
    app_recs = [r for r in manifest if r.get("split") == "val_appearance_ctrl"]

    if not train_recs or not val_recs:
        raise ValueError(
            f"Manifest missing explicit 'train'/'val_unseen_code' splits (got train={len(train_recs)}, val={len(val_recs)}). "
            "Re-collect dataset with updated `scripts/collect_vjepa_dataset.py`."
        )

    train_hashes = {str(r["code_sha256"]) for r in train_recs}
    val_hashes = {str(r["code_sha256"]) for r in val_recs}
    overlap_code = train_hashes & val_hashes
    if overlap_code:
        raise AssertionError(f"CODE LEAKAGE DETECTED: {len(overlap_code)} code_sha256 shared between train and val!")

    train_trajs = {(int(r["task_seed"]), int(r["eval_seed"]), str(r["code_sha256"])) for r in train_recs}
    app_trajs = {(int(r["task_seed"]), int(r["eval_seed"]), str(r["code_sha256"])) for r in app_recs}
    overlap_app = train_trajs & app_trajs
    if overlap_app:
        raise AssertionError(f"APPEARANCE_CTRL LEAKAGE DETECTED: {len(overlap_app)} trajectories overlap train!")

    return train_recs, val_recs, app_recs


def _from_pretrained_dtype_kwargs(cls, dtype) -> dict:
    """Version-safe transformers v4 (`torch_dtype`) vs v5 (`dtype`) kwarg selector."""
    try:
        params = inspect.signature(cls.from_pretrained).parameters
        if "dtype" in params:
            return {"dtype": dtype}
    except (TypeError, ValueError):
        pass
    return {"torch_dtype": dtype}


def _select_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _autocast_ctx(device: str):
    import torch

    if device == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _pool_quadrants_gpu(patch_tokens, *, expected_grid: int):
    """Pool `(B, N_patches, D)` directly on GPU into `(B, 5, D)`: `[global, TL, TR, BL, BR]`.

    Eliminates 51-115x GPU->CPU transfer overhead while preserving the strict single-tubelet grid guard.
    """
    import torch

    b, n_p, d = patch_tokens.shape
    if n_p != expected_grid * expected_grid:
        raise ValueError(
            f"Expected single-tubelet spatial grid {expected_grid}x{expected_grid}={expected_grid**2} "
            f"patches, got {n_p} (multi-tubelet tensor must be sliced to its last temporal tubelet first!)"
        )
    mid = expected_grid // 2
    pt_f = patch_tokens.float()
    grid = pt_f.reshape(b, expected_grid, expected_grid, d)
    return torch.stack(
        [
            pt_f.mean(dim=1),
            grid[:, :mid, :mid].reshape(b, -1, d).mean(dim=1),
            grid[:, :mid, mid:].reshape(b, -1, d).mean(dim=1),
            grid[:, mid:, :mid].reshape(b, -1, d).mean(dim=1),
            grid[:, mid:, mid:].reshape(b, -1, d).mean(dim=1),
        ],
        dim=1,
    )


def extract_multiview_vision_latents(
    *,
    dataset_dir: Path,
    manifest: list[dict],
    backbone: str,
    cameras: list[str],
    device: str,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, dict[str, np.ndarray]], int]:
    """Extract causal multi-camera `(T, C, 5, D)` latents, `(T-1, C)` pixel-diffs, and episode scalars in one pass."""
    import torch

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    pixel_diffs: dict[int, np.ndarray] = {}
    vision_latents: dict[int, np.ndarray] = {}
    ep_scalars: dict[int, dict[str, np.ndarray]] = {}

    print(f"[Gate1/Vision] Loading '{backbone}' for cameras={cameras} on {device} ({dtype})...", flush=True)
    model = None
    expected_grid = 16
    img_target = 256

    if backbone == "vjepa2_hf":
        from transformers import AutoModel

        repo = "facebook/vjepa2-vitl-fpc64-256"
        model = AutoModel.from_pretrained(repo, **_from_pretrained_dtype_kwargs(AutoModel, dtype)).to(device).eval()
        img_target = 256
        expected_grid = 16
    elif backbone == "vjepa2_1_hub":
        # Keep Meta hub VisionTransformer in fp32 and run under torch.amp.autocast("cuda", bf16) to avoid RoPE mismatch
        loaded = torch.hub.load("facebookresearch/vjepa2", "vjepa2_1_vit_large_384")
        model = (loaded[0] if isinstance(loaded, tuple) else loaded).to(device=device).eval()
        img_target = 384
        expected_grid = 24
    elif backbone == "dinov2_hf":
        from transformers import AutoModel

        repo = "facebook/dinov2-large"
        model = AutoModel.from_pretrained(repo, **_from_pretrained_dtype_kwargs(AutoModel, dtype)).to(device).eval()
        img_target = 224
        expected_grid = 16
    else:
        raise ValueError(f"Unsupported vision backbone: {backbone}")

    # Direct ImageNet normalization with ZERO center-crop (avoids VJEPA2VideoProcessor's 23% border crop!)
    # For vjepa2_1_hub, normalize directly in fp32 (autocast handles bf16 matmuls) to avoid uint8->bf16->fp32 casts.
    norm_dtype = torch.float32 if backbone == "vjepa2_1_hub" else dtype
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=norm_dtype).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=norm_dtype).view(1, 3, 1, 1)

    if device == "cuda":
        chunk = 24 if backbone == "vjepa2_1_hub" else (48 if backbone == "vjepa2_hf" else 64)
    else:
        chunk = 8 if backbone == "vjepa2_1_hub" else 16

    def _encode_camera_frames_and_pdiff(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Upload `(T, H, W, 3)` uint8 ONCE to GPU: compute pixel-diff, resize/norm once, encode causally."""
        t_len = frames.shape[0]
        # Single upload per camera!
        f_u8 = torch.from_numpy(np.ascontiguousarray(frames)).to(device=device, non_blocking=(device == "cuda"))
        f_f32 = f_u8.to(torch.float32) * (1.0 / 255.0)
        if t_len >= 2:
            pdiff = (f_f32[1:] - f_f32[:-1]).abs().mean(dim=(1, 2, 3)).cpu().numpy().astype(np.float32)
        else:
            pdiff = np.zeros((0,), dtype=np.float32)

        # Convert to (T, 3, img_target, img_target) and ImageNet-normalize ONCE per frame (saves 2x resize/norm!)
        x_all = f_f32.permute(0, 3, 1, 2)
        if x_all.shape[-2] != img_target or x_all.shape[-1] != img_target:
            x_all = torch.nn.functional.interpolate(
                x_all, size=(img_target, img_target), mode="bilinear", align_corners=False
            )
        if x_all.dtype != norm_dtype:
            x_all = x_all.to(norm_dtype)
        x_all = (x_all - mean) / std

        prev_idx = torch.clamp(torch.arange(t_len, device=device) - 1, min=0)
        cur_idx = torch.arange(t_len, device=device)
        pooled_chunks: list[torch.Tensor] = []

        for s in range(0, t_len, chunk):
            e = min(t_len, s + chunk)
            if backbone in ("vjepa2_hf", "vjepa2_1_hub"):
                # Causal 2-frame motion pair [f_{max(0, t-1)}, f_t]: (B, 2, 3, H, W)
                x_pair = torch.stack([x_all[prev_idx[s:e]], x_all[cur_idx[s:e]]], dim=1)
                if backbone == "vjepa2_hf":
                    out = (
                        model.get_vision_features(pixel_values_videos=x_pair)
                        if hasattr(model, "get_vision_features")
                        else model(pixel_values_videos=x_pair).last_hidden_state
                    )
                else:
                    # Meta vjepa2 hub expects (B, C, T, H, W) under autocast
                    x_hub = x_pair.permute(0, 2, 1, 3, 4)
                    with _autocast_ctx(device):
                        out = model(x_hub)
                    if hasattr(out, "last_hidden_state"):
                        out = out.last_hidden_state
                pooled_chunks.append(_pool_quadrants_gpu(out, expected_grid=expected_grid).to(torch.float16))
            else:
                out = model(pixel_values=x_all[s:e]).last_hidden_state[:, 1:, :]
                pooled_chunks.append(_pool_quadrants_gpu(out, expected_grid=expected_grid).to(torch.float16))

        lat_fp16 = torch.cat(pooled_chunks, dim=0).cpu().numpy()  # (T, 5, D) fp16
        return lat_fp16, pdiff

    def _load_npz_item(rec: dict) -> tuple[int, list[np.ndarray], dict[str, np.ndarray]]:
        ep_id = int(rec["episode_id"])
        with np.load(dataset_dir / rec["npz_file"]) as arr:
            cam_frames = [arr[f"frames_{cam}"] for cam in cameras]
            scalars = {
                "macro_actions": arr["macro_actions"].astype(np.float32),
                "in_contact": arr["in_contact"].astype(np.int8),
                "rim_snag": arr["rim_snag"].astype(np.int8),
            }
        return ep_id, cam_frames, scalars

    d_vis = 0
    t0 = time.perf_counter()
    prefetch = 8
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as io_pool:
        # Bounded sliding-window prefetch (caps host RAM to ~8 episodes instead of loading entire dataset!)
        rec_iter = iter(manifest)
        in_flight: deque = deque()
        for _ in range(min(prefetch, len(manifest))):
            in_flight.append(io_pool.submit(_load_npz_item, next(rec_iter)))

        idx = 0
        while in_flight:
            fut = in_flight.popleft()
            next_rec = next(rec_iter, None)
            if next_rec is not None:
                in_flight.append(io_pool.submit(_load_npz_item, next_rec))

            ep_id, cam_frames, scalars = fut.result()
            ep_scalars[ep_id] = scalars
            cam_lats: list[np.ndarray] = []
            cam_pdiffs: list[np.ndarray] = []
            for frames in cam_frames:
                lat_c, pdiff_c = _encode_camera_frames_and_pdiff(frames)
                cam_lats.append(lat_c)
                cam_pdiffs.append(pdiff_c)
            del cam_frames

            ep_lat = np.stack(cam_lats, axis=1)  # (T, C, 5, D) fp16
            d_vis = int(ep_lat.shape[-1])
            vision_latents[ep_id] = ep_lat
            pixel_diffs[ep_id] = np.stack(cam_pdiffs, axis=1)  # (T-1, C)

            idx += 1
            if idx % 50 == 0 or idx == len(manifest):
                el = time.perf_counter() - t0
                print(
                    f"[Gate1/Vision] encoded {idx}/{len(manifest)} episodes (C={len(cameras)}, D={d_vis}, {el:.1f}s)",
                    flush=True,
                )

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return vision_latents, pixel_diffs, ep_scalars, d_vis


def extract_code_embeddings(
    *,
    manifest: list[dict],
    llm_model_id: str,
    device: str,
    n_segments: int = 8,
    max_code_tokens: int = 1280,
) -> tuple[dict[str, np.ndarray], int]:
    """Extract frozen `(n_segments + 1, D_llm)` hidden states in length-sorted batches."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    unique_codes: dict[str, str] = {}
    for rec in manifest:
        h = str(rec["code_sha256"])
        if h not in unique_codes:
            unique_codes[h] = str(rec["code"])

    print(
        f"[Gate1/Code] Extracting frozen {llm_model_id} embeddings for {len(unique_codes)} unique controllers...",
        flush=True,
    )
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(llm_model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    llm = (
        AutoModelForCausalLM.from_pretrained(
            llm_model_id,
            trust_remote_code=True,
            **_from_pretrained_dtype_kwargs(AutoModelForCausalLM, dtype),
        )
        .to(device)
        .eval()
    )
    backbone = llm.model if hasattr(llm, "model") else llm

    # Physical-analysis suffix lets causal final tokens attend across the entire controller (fixes P1-3!)
    items = [
        (
            h,
            (
                "Robot controller code:\n```python\n"
                f"{code}\n"
                "```\nAnalyze the exact physical motion, signs, gains, search behavior, and failure modes:"
            ),
        )
        for h, code in unique_codes.items()
    ]
    # Sort by length to minimize right-padding waste across each batch
    items.sort(key=lambda kv: len(kv[1]))
    batch_size = 16 if device == "cuda" else 8

    code_embs: dict[str, np.ndarray] = {}
    d_llm = 0
    with torch.inference_mode():
        for s in range(0, len(items), batch_size):
            batch = items[s : s + batch_size]
            prompts = [p for _h, p in batch]
            enc = tok(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_code_tokens,
            ).to(device)
            hidden_all = backbone(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                use_cache=False,
            ).last_hidden_state  # (B, L_max, D)
            lengths = enc["attention_mask"].sum(dim=1).tolist()
            d_llm = int(hidden_all.shape[-1])
            for b, (h, _p) in enumerate(batch):
                L = max(1, int(lengths[b]))
                hidden = hidden_all[b, :L].float()
                edges = np.linspace(0, L, num=n_segments + 1).round().astype(int)
                segs = []
                for i in range(n_segments):
                    lo, hi = int(edges[i]), max(int(edges[i]) + 1, int(edges[i + 1]))
                    segs.append(hidden[lo:hi].mean(dim=0))
                # Append final summary token (attends causally over all preceding tokens)
                segs.append(hidden[-1])
                code_embs[h] = torch.stack(segs, dim=0).cpu().numpy().astype(np.float16)

    del llm, backbone, tok
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return code_embs, int(d_llm)


# ── Model 2A: Camera-Count-Agnostic Code -> Multi-View V-JEPA Imagination ────

def build_model_2a(d_vis: int, d_llm: int, n_code_tokens: int, k_keyframes: int = 8, hidden_dim: int = 384):
    """Build Set-Attention Model 2A supporting ANY camera count `C >= 1` with zero fixed camera slots."""
    import torch
    import torch.nn as nn

    class CameraAgnosticCodeToJEPA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.k_keyframes = k_keyframes
            self.vis_in = nn.Linear(d_vis, hidden_dim)
            self.code_in = nn.Linear(d_llm, hidden_dim)
            self.fam_emb = nn.Embedding(2, hidden_dim)
            # Only spatial-quadrant embedding (0..4) — NO camera index! Permutation-invariant over camera set!
            self.quad_emb = nn.Embedding(5, hidden_dim)
            self.pos_code = nn.Parameter(torch.randn(1, n_code_tokens, hidden_dim) * 0.02)
            self.time_queries = nn.Parameter(torch.randn(1, k_keyframes, hidden_dim) * 0.02)

            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=8, dim_feedforward=hidden_dim * 4, dropout=0.1, batch_first=True, norm_first=True
            )
            self.context_encoder = nn.TransformerEncoder(enc_layer, num_layers=3)

            dec_layer = nn.TransformerDecoderLayer(
                d_model=hidden_dim, nhead=8, dim_feedforward=hidden_dim * 4, dropout=0.1, batch_first=True, norm_first=True
            )
            self.future_decoder = nn.TransformerDecoder(dec_layer, num_layers=3)
            self.out_vis = nn.Linear(hidden_dim, 5 * d_vis)
            self.out_outcome = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 3),  # [logit_success, logit_rim_snag, pred_reward]
            )

        def forward(
            self,
            z0: torch.Tensor,
            code_h: torch.Tensor,
            fam_id: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # z0: (B, C, 5, d_vis) for ANY C >= 1; code_h: (B, n_code_tokens, d_llm)
            B, C, Q, _ = z0.shape
            q_ids = torch.arange(Q, device=z0.device)
            zv = self.vis_in(z0) + self.quad_emb(q_ids).view(1, 1, Q, -1)  # (B, C, 5, H)
            cam_init_summary = zv.mean(dim=2)  # (B, C, H) — identifies each view by its own visual content!

            zv_flat = zv.reshape(B, C * Q, -1)
            zc = self.code_in(code_h) + self.pos_code[:, : code_h.shape[1], :]
            zf = self.fam_emb(fam_id).unsqueeze(1)
            mem = self.context_encoder(torch.cat([zf, zv_flat, zc], dim=1))

            # Per-camera future queries: combine each view's visual identity with each future time query (K, H)
            q_fut = cam_init_summary.unsqueeze(2) + self.time_queries.unsqueeze(1)  # (B, C, K, H)
            h_fut = self.future_decoder(q_fut.reshape(B, C * self.k_keyframes, -1), mem)  # (B, C*K, H)
            h_fut = h_fut.view(B, C, self.k_keyframes, -1)
            # Predict delta over each camera's initial frame z0
            dz_hat = self.out_vis(h_fut).view(B, C, self.k_keyframes, Q, -1)
            z_hat = (z0.unsqueeze(2) + dz_hat).permute(0, 2, 1, 3, 4).contiguous()  # (B, K, C, 5, d_vis)
            # Pool permutation-invariantly across both cameras and time for outcome prediction
            outcome = self.out_outcome(h_fut.mean(dim=(1, 2)))
            return z_hat, outcome

    return CameraAgnosticCodeToJEPA()


def _pack_model_2a_base(
    recs: list[dict],
    vision_latents: dict[int, np.ndarray],
    k_keyframes: int,
    device: str,
):
    import torch

    vis_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    z0s, targets, fams, succs, snags, rews, ep_ids = [], [], [], [], [], [], []
    for r in recs:
        eid = int(r["episode_id"])
        lat = vision_latents[eid]  # (T, C, 5, D) fp16
        idx = uniform_keyframe_indices(lat.shape[0], k_keyframes)
        z0s.append(lat[0])
        targets.append(lat[idx])
        fams.append(1 if r["family"] == "arm3d_peg_in_hole" else 0)
        succs.append(1.0 if r["success"] else 0.0)
        snags.append(1.0 if int(r.get("rim_snag_frames", 0)) > 0 else 0.0)
        rews.append(float(r["reward"]))
        ep_ids.append(eid)
    return (
        torch.from_numpy(np.stack(z0s)).to(device=device, dtype=vis_dtype),
        torch.from_numpy(np.stack(targets)).to(device=device, dtype=vis_dtype),
        torch.tensor(fams, dtype=torch.long, device=device),
        torch.tensor(succs, dtype=torch.float32, device=device),
        torch.tensor(snags, dtype=torch.float32, device=device),
        torch.tensor(rews, dtype=torch.float32, device=device),
        ep_ids,
    )


def _train_model_2a_once(
    *,
    train_recs: list[dict],
    val_recs: list[dict],
    vision_latents: dict[int, np.ndarray],
    code_embs: dict[str, np.ndarray],
    d_vis: int,
    d_llm: int,
    device: str,
    epochs: int,
    k_keyframes: int = 8,
    lr: float = 3e-4,
    tr_base=None,
    va_base=None,
) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    n_code_tokens = next(iter(code_embs.values())).shape[0]
    vis_dtype = torch.bfloat16 if device == "cuda" else torch.float32

    if tr_base is None:
        tr_base = _pack_model_2a_base(train_recs, vision_latents, k_keyframes, device)
    if va_base is None:
        va_base = _pack_model_2a_base(val_recs, vision_latents, k_keyframes, device)

    tr_codes = torch.from_numpy(
        np.stack([code_embs[str(r["code_sha256"])] for r in train_recs])
    ).to(device=device, dtype=vis_dtype)
    va_codes = torch.from_numpy(
        np.stack([code_embs[str(r["code_sha256"])] for r in val_recs])
    ).to(device=device, dtype=vis_dtype)

    tr_z0, tr_zt, tr_fm, tr_sy, tr_sn, tr_rw, _tr_ep_ids = tr_base
    va_z0, va_zt, va_fm, va_sy, va_sn, _va_rw, va_ep_ids = va_base
    va_sy_np = va_sy.cpu().numpy()

    persist_l1 = float((va_zt.float() - va_z0.float().unsqueeze(1)).abs().mean().item())

    model = build_model_2a(d_vis, d_llm, n_code_tokens, k_keyframes=k_keyframes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, fused=(device == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    bs = 32
    n_tr = tr_z0.shape[0]
    n_cams = tr_z0.shape[1]

    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            z0 = tr_z0[idx]
            zt = tr_zt[idx]
            ch = tr_codes[idx]
            fm = tr_fm[idx]
            sy = tr_sy[idx]
            sn = tr_sn[idx]
            rw = tr_rw[idx]

            # Camera-count dropout during training (when C >= 2, occasionally train on random single-view subset!)
            if n_cams >= 2 and float(torch.rand(1).item()) < 0.25:
                c_idx = int(torch.randint(0, n_cams, (1,)).item())
                z0_in = z0[:, c_idx : c_idx + 1]
                zt_tgt = zt[:, :, c_idx : c_idx + 1]
            else:
                z0_in = z0
                zt_tgt = zt

            with _autocast_ctx(device):
                z_hat, out = model(z0_in, ch, fm)
            # Compute losses in fp32 outside autocast to preserve fine latent-delta gradients
            loss_lat = F.smooth_l1_loss(z_hat.float(), zt_tgt.float())
            loss_succ = F.binary_cross_entropy_with_logits(out[:, 0].float(), sy)
            loss_snag = F.binary_cross_entropy_with_logits(out[:, 1].float(), sn)
            loss_rew = F.smooth_l1_loss(out[:, 2].float(), rw)
            loss = loss_lat + 0.25 * loss_succ + 0.15 * loss_snag + 0.20 * loss_rew

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    def _eval_packed(z0_all, zt_all, codes_all, fm_all, *, single_cam_idx: int | None = None):
        model.eval()
        z_hats, p_succs, pred_rews = [], [], []
        l1_sum = torch.zeros((), dtype=torch.float64, device=device)
        n_total = z0_all.shape[0]
        with torch.inference_mode(), _autocast_ctx(device):
            for s in range(0, n_total, 64):
                z0_b = z0_all[s : s + 64]
                zt_b = zt_all[s : s + 64]
                if single_cam_idx is not None:
                    z0_b = z0_b[:, single_cam_idx : single_cam_idx + 1]
                    zt_b = zt_b[:, :, single_cam_idx : single_cam_idx + 1]
                zh, ob = model(z0_b, codes_all[s : s + 64], fm_all[s : s + 64])
                l1_sum += (zh.float() - zt_b.float()).abs().mean().to(torch.float64) * z0_b.shape[0]
                z_hats.append(zh.float().mean(dim=2))  # (b, K, 5, D) kept on device for probe!
                p_succs.append(torch.sigmoid(ob[:, 0].float()).cpu().numpy())
                pred_rews.append(ob[:, 2].float().cpu().numpy())
        val_l1 = float(l1_sum.item()) / max(n_total, 1)
        return val_l1, torch.cat(z_hats, dim=0), np.concatenate(p_succs), np.concatenate(pred_rews)

    val_l1, z_hat_va, p_succ, pred_rew = _eval_packed(va_z0, va_zt, va_codes, va_fm)
    succ_auroc = compute_auroc(va_sy_np, p_succ)
    cf_acc, cf_pairs = evaluate_counterfactual_pair_ranking(
        val_recs, {eid: float(pred_rew[i]) for i, eid in enumerate(va_ep_ids)}
    )
    l1_reduction = (persist_l1 - val_l1) / max(persist_l1, 1e-6)

    # Visual-imagination-only linear probe on detached `z_hat` (P1-3: proves z_hat itself carries outcome signal!)
    _, z_hat_tr, _, _ = _eval_packed(tr_z0, tr_zt, tr_codes, tr_fm)
    probe = nn.Linear(k_keyframes * d_vis, 2).to(device)  # [logit_succ, pred_rew]
    p_opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-2, fused=(device == "cuda"))
    x_tr_p = z_hat_tr.mean(dim=2).reshape(n_tr, -1).detach()
    x_va_p = z_hat_va.mean(dim=2).reshape(va_z0.shape[0], -1).detach()
    for _ in range(80):
        po = probe(x_tr_p)
        pl = F.binary_cross_entropy_with_logits(po[:, 0], tr_sy) + 0.5 * F.smooth_l1_loss(po[:, 1], tr_rw)
        p_opt.zero_grad(set_to_none=True)
        pl.backward()
        p_opt.step()
    with torch.inference_mode():
        po_va = probe(x_va_p)
        zhat_only_auroc = compute_auroc(va_sy_np, torch.sigmoid(po_va[:, 0]).cpu().numpy())
        po_va_rew = po_va[:, 1].cpu().numpy()
        zhat_cf_acc, _ = evaluate_counterfactual_pair_ranking(
            val_recs, {eid: float(po_va_rew[i]) for i, eid in enumerate(va_ep_ids)}
        )

    # Camera-count agnostic check: evaluate same model on C=1 view when trained on C>=2
    single_view_auroc = None
    if n_cams >= 2:
        _l1_s, _zh_s, p_succ_s, _pr_s = _eval_packed(va_z0, va_zt, va_codes, va_fm, single_cam_idx=0)
        single_view_auroc = _safe_round(compute_auroc(va_sy_np, p_succ_s))

    go_cf = (cf_pairs > 0) and (not math.isnan(cf_acc)) and (cf_acc >= 0.75)
    go_auroc = (not math.isnan(succ_auroc)) and (succ_auroc >= 0.80)
    return {
        "params": n_params,
        "val_persistence_l1": _safe_round(persist_l1, 5),
        "val_pred_l1": _safe_round(val_l1, 5),
        "val_l1_reduction_pct": _safe_round(100.0 * l1_reduction, 2),
        "pre_exec_success_auroc": _safe_round(succ_auroc),
        "zhat_only_success_auroc": _safe_round(zhat_only_auroc),
        "zhat_only_cf_pair_acc": _safe_round(zhat_cf_acc),
        "single_view_transfer_auroc": single_view_auroc,
        "counterfactual_pair_acc": _safe_round(cf_acc),
        "counterfactual_pairs_evaluated": cf_pairs,
        "gate1_2a_verdict": "GO" if (go_cf and go_auroc and l1_reduction >= 0.25) else "NO-GO",
    }


def train_and_eval_model_2a(
    *,
    train_recs: list[dict],
    val_recs: list[dict],
    vision_latents: dict[int, np.ndarray],
    code_embs: dict[str, np.ndarray],
    d_vis: int,
    d_llm: int,
    device: str,
    epochs: int = 40,
) -> dict:
    """Train Model 2A on `unseen_code` PLUS mandatory random-code-embedding leakage sanity check."""
    k_keyframes = 8
    # Pack vision/label tensors onto GPU ONCE and reuse for random-code sanity run!
    tr_base = _pack_model_2a_base(train_recs, vision_latents, k_keyframes, device)
    va_base = _pack_model_2a_base(val_recs, vision_latents, k_keyframes, device)

    real_res = _train_model_2a_once(
        train_recs=train_recs,
        val_recs=val_recs,
        vision_latents=vision_latents,
        code_embs=code_embs,
        d_vis=d_vis,
        d_llm=d_llm,
        device=device,
        epochs=epochs,
        k_keyframes=k_keyframes,
        tr_base=tr_base,
        va_base=va_base,
    )
    # Random-code-embedding sanity control (must score ~0.50 on val_unseen_code!)
    rng = np.random.default_rng(9999)
    rand_embs = {
        h: rng.standard_normal(emb.shape).astype(np.float16)
        for h, emb in code_embs.items()
    }
    rand_res = _train_model_2a_once(
        train_recs=train_recs,
        val_recs=val_recs,
        vision_latents=vision_latents,
        code_embs=rand_embs,
        d_vis=d_vis,
        d_llm=d_llm,
        device=device,
        epochs=max(5, epochs // 2),
        k_keyframes=k_keyframes,
        tr_base=tr_base,
        va_base=va_base,
    )
    real_res["random_code_sanity_auroc"] = rand_res["pre_exec_success_auroc"]
    real_res["random_code_sanity_cf_acc"] = rand_res["counterfactual_pair_acc"]
    return real_res


# ── Model 2B: Camera-Agnostic Action-Conditioned Predictor (Full & Free-Space) ─

def build_model_2b(d_vis: int, act_dim: int = 4, hidden_dim: int = 384, max_len: int = 16):
    """Build Set-Attention Causal Action Predictor working for ANY camera count `C >= 1`."""
    import torch
    import torch.nn as nn

    class CameraAgnosticActionPredictor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.view_in = nn.Linear(5 * d_vis + act_dim, hidden_dim)
            self.time_emb = nn.Embedding(max_len, hidden_dim)
            # Precompute boolean causal mask & time indices once (bool avoids fp32/bf16 mismatch under autocast!)
            self.register_buffer(
                "causal_mask",
                torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1),
                persistent=False,
            )
            self.register_buffer("time_ids", torch.arange(max_len, dtype=torch.long), persistent=False)
            # Cross-view attention layer (permutation-invariant over arbitrary camera set C!)
            cv_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=8, dim_feedforward=hidden_dim * 2, dropout=0.1, batch_first=True, norm_first=True
            )
            self.cross_view = nn.TransformerEncoder(cv_layer, num_layers=1)
            # Causal temporal Transformer per view
            t_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=8, dim_feedforward=hidden_dim * 4, dropout=0.1, batch_first=True, norm_first=True
            )
            self.temporal = nn.TransformerEncoder(t_layer, num_layers=5)
            self.out_proj = nn.Linear(hidden_dim, 5 * d_vis)

        def forward(self, z_seq: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
            # z_seq: (B, L, C, 5, D), a_seq: (B, L, act_dim) -> predicts z_{t+1} per view
            B, L, C, Q, D = z_seq.shape
            a_exp = a_seq.to(z_seq.dtype).unsqueeze(2).expand(B, L, C, -1)
            x = torch.cat([z_seq.reshape(B, L, C, Q * D), a_exp], dim=-1)
            h = self.view_in(x)  # (B, L, C, H)
            # Always run cross_view even when C == 1 so FFN + LayerNorm distribution matches C >= 2!
            h = self.cross_view(h.reshape(B * L, C, -1)).reshape(B, L, C, -1)
            if L <= self.time_ids.shape[0]:
                t_ids = self.time_ids[:L]
                mask = self.causal_mask[:L, :L]
            else:
                t_ids = torch.arange(L, device=z_seq.device) % self.time_emb.num_embeddings
                mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=z_seq.device), diagonal=1)
            h = h + self.time_emb(t_ids).view(1, L, 1, -1)
            # Causal temporal pass per camera stream (B*C, L, H)
            hc = h.permute(0, 2, 1, 3).reshape(B * C, L, -1)
            hc = self.temporal(hc, mask=mask, is_causal=True)
            dz = self.out_proj(hc).view(B, C, L, Q, D).permute(0, 2, 1, 3, 4)
            return z_seq + dz

    return CameraAgnosticActionPredictor()


def _get_ep_scalars(
    dataset_dir: Path,
    rec: dict,
    ep_scalars: dict[int, dict[str, np.ndarray]] | None,
) -> dict[str, np.ndarray]:
    ep_id = int(rec["episode_id"])
    if ep_scalars is not None and ep_id in ep_scalars:
        return ep_scalars[ep_id]
    with np.load(dataset_dir / rec["npz_file"]) as arr:
        return {
            "macro_actions": arr["macro_actions"].astype(np.float32),
            "in_contact": arr["in_contact"].astype(np.int8),
            "rim_snag": arr["rim_snag"].astype(np.int8),
        }


def _train_model_2b_variant(
    *,
    dataset_dir: Path,
    train_recs: list[dict],
    vision_latents: dict[int, np.ndarray],
    d_vis: int,
    device: str,
    free_space_only: bool,
    epochs: int = 30,
    win: int = 6,
    lr: float = 3e-4,
    ep_scalars: dict[int, dict[str, np.ndarray]] | None = None,
):
    """Train Model 2B (Full or Free-Space-Only) using contiguous GPU-resident episode tensors + vectorized gather."""
    import torch
    import torch.nn.functional as F

    z_chunks: list[np.ndarray] = []
    a_chunks: list[np.ndarray] = []
    starts_list: list[int] = []
    offset = 0
    act_dim = 4
    n_cams = 1

    for r in train_recs:
        sc = _get_ep_scalars(dataset_dir, r, ep_scalars)
        lat = vision_latents[int(r["episode_id"])]  # (T, C, 5, D) fp16
        act = sc["macro_actions"].astype(np.float32)  # (T-1, 4)
        in_c = sc["in_contact"]
        snag = sc["rim_snag"]
        T = lat.shape[0]
        if T < win or act.shape[0] < T - 1:
            continue
        act_dim = int(act.shape[-1])
        n_cams = int(lat.shape[1])
        # Pad 1 dummy action row per episode so `z_all` and `a_all` share exact global index `offset + s`
        act_pad = np.zeros((T, act_dim), dtype=np.float32)
        act_pad[: T - 1] = act[: T - 1]
        z_chunks.append(lat)
        a_chunks.append(act_pad)
        for s in range(0, T - win + 1, 2):
            if free_space_only and (int(in_c[s : s + win].sum()) > 0 or int(snag[s : s + win].sum()) > 0):
                continue
            starts_list.append(offset + s)
        offset += T

    model = build_model_2b(d_vis, act_dim=act_dim, max_len=win + 2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if not starts_list:
        return model, n_params, 0

    vis_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    z_all = torch.from_numpy(np.concatenate(z_chunks, axis=0)).to(device=device, dtype=vis_dtype)
    a_all = torch.from_numpy(np.concatenate(a_chunks, axis=0)).to(device=device, dtype=torch.float32)
    win_starts = torch.tensor(starts_list, dtype=torch.long, device=device)
    offsets_z = torch.arange(win, dtype=torch.long, device=device)
    offsets_a = torch.arange(win - 1, dtype=torch.long, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, fused=(device == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    bs = 32
    rng = np.random.default_rng(2026 + int(free_space_only))
    n_win = len(starts_list)

    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(n_win, device=device)
        for start in range(0, n_win, bs):
            st = win_starts[perm[start : start + bs]]
            zw = z_all[st.unsqueeze(1) + offsets_z]  # (B, win, C, 5, D)
            aw = a_all[st.unsqueeze(1) + offsets_a]  # (B, win-1, act_dim)

            # Camera-count dropout for camera-count agnosticism
            if n_cams >= 2 and float(rng.random()) < 0.25:
                ci = int(rng.integers(0, n_cams))
                zw = zw[:, :, ci : ci + 1]

            with _autocast_ctx(device):
                z_pred1 = model(zw[:, :-1], aw)
                cur = zw[:, :1]
                roll_preds = []
                for k in range(min(3, aw.shape[1])):
                    nxt = model(cur, aw[:, : k + 1])[:, -1:]
                    roll_preds.append(nxt)
                    cur = torch.cat([cur, nxt], dim=1)
            # Compute L1 losses in fp32 outside autocast to prevent 7-bit bf16 gradient quantization
            zw_f = zw.float()
            loss_1 = F.l1_loss(z_pred1.float(), zw_f[:, 1:])
            roll_losses = [
                F.l1_loss(pred.float(), zw_f[:, k + 1 : k + 2]) for k, pred in enumerate(roll_preds)
            ]
            loss = loss_1 + sum(roll_losses) / max(len(roll_losses), 1)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model, n_params, n_win


def train_and_eval_model_2b(
    *,
    dataset_dir: Path,
    train_recs: list[dict],
    val_recs: list[dict],
    app_recs: list[dict],
    vision_latents: dict[int, np.ndarray],
    pixel_diffs: dict[int, np.ndarray],
    d_vis: int,
    device: str,
    epochs: int = 30,
    ep_scalars: dict[int, dict[str, np.ndarray]] | None = None,
) -> dict:
    """Train & evaluate Model 2B-Full (world-model accuracy + linear snag probe) AND Model 2B-Free (surprise)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    win = 6
    m_full, n_params, n_win_full = _train_model_2b_variant(
        dataset_dir=dataset_dir,
        train_recs=train_recs,
        vision_latents=vision_latents,
        d_vis=d_vis,
        device=device,
        free_space_only=False,
        epochs=epochs,
        win=win,
        ep_scalars=ep_scalars,
    )
    m_free, _, n_win_free = _train_model_2b_variant(
        dataset_dir=dataset_dir,
        train_recs=train_recs,
        vision_latents=vision_latents,
        d_vis=d_vis,
        device=device,
        free_space_only=True,
        epochs=epochs,
        win=win,
        ep_scalars=ep_scalars,
    )

    # Train lightweight linear snag probe on frozen `(z_t, z_{t+1} - z_t, a_t)` (representation quality check!)
    def _extract_probe_Xy(recs: list[dict]):
        Xs, ys = [], []
        for r in recs:
            if r["family"] != "arm3d_peg_in_hole":
                continue
            sc = _get_ep_scalars(dataset_dir, r, ep_scalars)
            lat = vision_latents[int(r["episode_id"])].astype(np.float32)  # (T, C, 5, D)
            act = sc["macro_actions"].astype(np.float32)
            snag = sc["rim_snag"].astype(np.int64)
            n = min(lat.shape[0] - 1, act.shape[0])
            if n <= 0:
                continue
            lat_g = lat.mean(axis=(1, 2))  # (T, D) permutation-invariant camera+quadrant mean
            Xs.append(np.concatenate([lat_g[:n], lat_g[1 : n + 1] - lat_g[:n], act[:n]], axis=1))
            ys.append(snag[1 : n + 1])
        if not Xs:
            return None, None
        return np.concatenate(Xs, axis=0).astype(np.float32), np.concatenate(ys, axis=0).astype(np.int64)

    X_tr_pr, y_tr_pr = _extract_probe_Xy(train_recs)
    lin_probe = None
    if X_tr_pr is not None and y_tr_pr is not None and len(np.unique(y_tr_pr)) == 2:
        lin_probe = nn.Linear(X_tr_pr.shape[1], 1).to(device)
        opt_p = torch.optim.AdamW(lin_probe.parameters(), lr=1e-3, weight_decay=1e-2, fused=(device == "cuda"))
        xt = torch.from_numpy(X_tr_pr).to(device)
        yt = torch.from_numpy(y_tr_pr.astype(np.float32)).to(device)
        pos_ratio = float((yt == 0).sum().item()) / max(float((yt == 1).sum().item()), 1.0)
        pos_w = torch.tensor([pos_ratio], dtype=torch.float32, device=device)
        for _ in range(120):
            loss_p = F.binary_cross_entropy_with_logits(lin_probe(xt).squeeze(-1), yt, pos_weight=pos_w)
            opt_p.zero_grad(set_to_none=True)
            loss_p.backward()
            opt_p.step()

    eval_bs = 256
    vis_dtype = torch.bfloat16 if device == "cuda" else torch.float32

    def _eval_split(recs: list[dict], *, return_cam_strat: bool = False):
        """Batched GPU evaluation for 3-step rollout (2B-Full), sliding 1-step surprise (2B-Free), & linear probe."""
        m_full.eval()
        m_free.eval()
        if lin_probe is not None:
            lin_probe.eval()

        # 1) Gather all 3-step rollout windows & peg episodes in one pass (zero .npz reads when ep_scalars cached)
        roll_z0, roll_act, roll_zt3 = [], [], []
        peg_eps: list[dict] = []

        for r in recs:
            ep_id = int(r["episode_id"])
            sc = _get_ep_scalars(dataset_dir, r, ep_scalars)
            lat = vision_latents[ep_id].astype(np.float32)
            act = sc["macro_actions"].astype(np.float32)
            snag = sc["rim_snag"].astype(np.int64)
            pdiff = pixel_diffs[ep_id]  # (T-1, C)
            T = lat.shape[0]
            if T < 4 or act.shape[0] < T - 1:
                continue

            for s in range(0, T - 3, 4):
                roll_z0.append(lat[s])
                roll_act.append(act[s : s + 3])
                roll_zt3.append(lat[s + 3])

            if r["family"] == "arm3d_peg_in_hole":
                peg_eps.append(
                    {
                        "lat": lat,
                        "act": act[: T - 1],
                        "snag": snag,
                        "pdiff": pdiff[: T - 1],
                        "is_jittered": r.get("camera_jitter_seed") is not None,
                    }
                )

        # 2) Batched 3-step rollout on Model 2B-Full (replaces ~30k B=1 calls with ~15 batched calls!)
        persist_3_vals: list[np.ndarray] = []
        pred_3_vals: list[np.ndarray] = []
        with torch.inference_mode(), _autocast_ctx(device):
            n_roll = len(roll_z0)
            for s in range(0, n_roll, eval_bs):
                e = min(n_roll, s + eval_bs)
                z0_b = torch.from_numpy(np.stack(roll_z0[s:e])).to(device=device, dtype=vis_dtype)
                a_b = torch.from_numpy(np.stack(roll_act[s:e])).to(device=device, dtype=torch.float32)
                zt3_b = torch.from_numpy(np.stack(roll_zt3[s:e])).to(device=device, dtype=torch.float32)
                cur = z0_b.unsqueeze(1)  # (B, 1, C, 5, D)
                for k in range(3):
                    nxt = m_full(cur, a_b[:, : k + 1])[:, -1:]
                    cur = torch.cat([cur, nxt], dim=1)
                pred_last = cur[:, -1].float()
                axes = (1, 2, 3)
                pred_3_vals.append((pred_last - zt3_b).abs().mean(dim=axes).cpu().numpy())
                persist_3_vals.append((z0_b.float() - zt3_b).abs().mean(dim=axes).cpu().numpy())

        # 3) Batched sliding 1-step predictions on Model 2B-Free across ALL peg episodes!
        #    - Prefix t in 0..min(win-2, n-1): 1 causal forward pass per episode (exact causal equivalence!)
        #    - Sliding t >= win-1: fixed-length L = win-1 windows batched across ALL episodes (B=256)!
        full_win_z: list[np.ndarray] = []
        full_win_a: list[np.ndarray] = []
        full_win_map: list[tuple[int, int]] = []
        preds_per_ep: list[np.ndarray] = []
        L_full = win - 1

        with torch.inference_mode(), _autocast_ctx(device):
            # Prefix passes (batched by exact prefix length L_pref)
            pref_buckets: dict[int, list[int]] = {}
            for ep_i, ep in enumerate(peg_eps):
                n_steps = ep["lat"].shape[0] - 1
                preds_per_ep.append(np.empty((n_steps, *ep["lat"].shape[1:]), dtype=np.float32))
                l_pref = min(L_full, n_steps)
                if l_pref > 0:
                    pref_buckets.setdefault(l_pref, []).append(ep_i)
                for t in range(L_full, n_steps):
                    s = t - (win - 2)
                    full_win_z.append(ep["lat"][s : t + 1])
                    full_win_a.append(ep["act"][s : t + 1])
                    full_win_map.append((ep_i, t))

            for l_pref, ep_indices in pref_buckets.items():
                for s in range(0, len(ep_indices), eval_bs):
                    sub = ep_indices[s : s + eval_bs]
                    zb = torch.from_numpy(np.stack([peg_eps[i]["lat"][:l_pref] for i in sub])).to(
                        device=device, dtype=vis_dtype
                    )
                    ab = torch.from_numpy(np.stack([peg_eps[i]["act"][:l_pref] for i in sub])).to(
                        device=device, dtype=torch.float32
                    )
                    out_np = m_free(zb, ab).float().cpu().numpy()  # (B, l_pref, C, 5, D)
                    for b_idx, ep_i in enumerate(sub):
                        preds_per_ep[ep_i][:l_pref] = out_np[b_idx]

            # Sliding full-window passes in large GPU batches
            n_fw = len(full_win_z)
            for s in range(0, n_fw, eval_bs):
                e = min(n_fw, s + eval_bs)
                zb = torch.from_numpy(np.stack(full_win_z[s:e])).to(device=device, dtype=vis_dtype)
                ab = torch.from_numpy(np.stack(full_win_a[s:e])).to(device=device, dtype=torch.float32)
                out_np = m_free(zb, ab)[:, -1].float().cpu().numpy()
                for b_idx, (ep_i, t) in enumerate(full_win_map[s:e]):
                    preds_per_ep[ep_i][t] = out_np[b_idx]

        # 4) Vectorized surprise, pixel-diff, and single-matmul linear probe scoring!
        y_snag_list: list[np.ndarray] = []
        sc_free_ung_list: list[np.ndarray] = []
        sc_free_gat_list: list[np.ndarray] = []
        sc_pix_ung_list: list[np.ndarray] = []
        sc_pix_gat_list: list[np.ndarray] = []
        probe_feats: list[np.ndarray] = []
        is_jit_list: list[np.ndarray] = []

        for ep_i, ep in enumerate(peg_eps):
            lat = ep["lat"]
            act = ep["act"]
            snag = ep["snag"]
            pdiff = ep["pdiff"]
            z_hat_free = preds_per_ep[ep_i]
            n_steps = z_hat_free.shape[0]
            if n_steps <= 0:
                continue

            _raw_arr, cal_arr = calibrated_surprise_batch(lat[1 : n_steps + 1], z_hat_free, lat[:n_steps])
            down_cmd = np.maximum(0.0, -act[:n_steps, 2].astype(np.float64))
            mean_pdiff = np.mean(pdiff[:n_steps], axis=1).astype(np.float64)
            pix_stall = 1.0 / (mean_pdiff + 1e-3)

            y_snag_list.append(snag[1 : n_steps + 1])
            sc_free_ung_list.append(cal_arr)
            sc_free_gat_list.append(cal_arr * down_cmd)
            sc_pix_ung_list.append(pix_stall)
            sc_pix_gat_list.append(pix_stall * down_cmd)
            is_jit_list.append(np.full(n_steps, bool(ep["is_jittered"]), dtype=bool))
            if lin_probe is not None:
                lat_g = lat.mean(axis=(1, 2))
                probe_feats.append(
                    np.concatenate([lat_g[:n_steps], lat_g[1 : n_steps + 1] - lat_g[:n_steps], act[:n_steps]], axis=1)
                )

        y_snag = np.concatenate(y_snag_list, axis=0) if y_snag_list else np.zeros((0,), dtype=np.int64)
        sc_free_ungated = np.concatenate(sc_free_ung_list, axis=0) if sc_free_ung_list else np.zeros((0,), dtype=np.float64)
        sc_free_gated = np.concatenate(sc_free_gat_list, axis=0) if sc_free_gat_list else np.zeros((0,), dtype=np.float64)
        sc_pix_ungated = np.concatenate(sc_pix_ung_list, axis=0) if sc_pix_ung_list else np.zeros((0,), dtype=np.float64)
        sc_pix_gated = np.concatenate(sc_pix_gat_list, axis=0) if sc_pix_gat_list else np.zeros((0,), dtype=np.float64)
        is_jit_arr = np.concatenate(is_jit_list, axis=0) if is_jit_list else np.zeros((0,), dtype=bool)

        sc_probe = None
        if lin_probe is not None and probe_feats:
            with torch.inference_mode():
                x_all = torch.from_numpy(np.concatenate(probe_feats, axis=0).astype(np.float32)).to(device)
                sc_probe = lin_probe(x_all).squeeze(-1).cpu().numpy()

        p3 = float(np.mean(np.concatenate(persist_3_vals))) if persist_3_vals else float("nan")
        m3 = float(np.mean(np.concatenate(pred_3_vals))) if pred_3_vals else float("nan")
        red3 = (p3 - m3) / max(p3, 1e-6) if not math.isnan(p3) else float("nan")
        has_snag = len(y_snag) > 0
        metrics = {
            "persist_3step_l1": _safe_round(p3, 5),
            "pred_3step_l1": _safe_round(m3, 5),
            "rollout_3step_reduction_pct": _safe_round(100.0 * red3, 2),
            "snag_auroc_free_ungated": _safe_round(compute_auroc(y_snag, sc_free_ungated))
            if (has_snag and n_win_free > 0)
            else None,
            "snag_auroc_free_gated": _safe_round(compute_auroc(y_snag, sc_free_gated))
            if (has_snag and n_win_free > 0)
            else None,
            "snag_auroc_pixel_ungated": _safe_round(compute_auroc(y_snag, sc_pix_ungated)) if has_snag else None,
            "snag_auroc_pixel_gated": _safe_round(compute_auroc(y_snag, sc_pix_gated)) if has_snag else None,
            "snag_auroc_linear_probe": _safe_round(compute_auroc(y_snag, sc_probe)) if sc_probe is not None else None,
            "snag_frames_evaluated": int(len(y_snag)),
            "snag_positive_frames": int(y_snag.sum()) if has_snag else 0,
        }
        if not return_cam_strat:
            return metrics
        # Single-pass camera-pose stratification (zero extra forward passes!)
        canon_mask = ~is_jit_arr
        jit_mask = is_jit_arr
        cam_canon_auroc = (
            _safe_round(compute_auroc(y_snag[canon_mask], sc_free_gated[canon_mask]))
            if (bool(np.any(canon_mask)) and n_win_free > 0)
            else None
        )
        cam_jit_auroc = (
            _safe_round(compute_auroc(y_snag[jit_mask], sc_free_gated[jit_mask]))
            if (bool(np.any(jit_mask)) and n_win_free > 0)
            else None
        )
        return metrics, cam_canon_auroc, cam_jit_auroc

    val_m, cam_canon_auroc, cam_jit_auroc = _eval_split(val_recs, return_cam_strat=True)
    app_m = _eval_split(app_recs) if app_recs else {}

    red_ok = (val_m["rollout_3step_reduction_pct"] or 0.0) >= 40.0
    best_val_auroc = val_m.get("snag_auroc_free_gated")
    best_app_auroc = app_m.get("snag_auroc_free_gated")
    auroc_ok = (best_val_auroc is not None) and (best_val_auroc >= 0.85)
    app_drop = None
    app_ok = False
    if best_val_auroc is not None and best_app_auroc is not None:
        app_drop = round(float(best_val_auroc) - float(best_app_auroc), 4)
        app_ok = app_drop <= 0.10

    return {
        "params_per_model": n_params,
        "train_windows_full": n_win_full,
        "train_windows_free": n_win_free,
        "val_clean": val_m,
        "val_appearance_ctrl": app_m,
        "val_cam_canonical_auroc": cam_canon_auroc,
        "val_cam_jittered_auroc": cam_jit_auroc,
        "appearance_auroc_drop": app_drop,
        "gate1_2b_verdict": "GO" if (red_ok and auroc_ok and app_ok) else "NO-GO",
    }


def write_scorecard_md(report: dict, out_path: Path) -> None:
    m2a = report["model_2a_code_to_jepa"]
    m2b = report["model_2b_action_to_jepa"]
    vc = m2b["val_clean"]
    va = m2b["val_appearance_ctrl"]
    md = f"""# V-JEPA 2 / 2.1 Gate 1 Scorecard (Leakage-Free, Camera-Agnostic)

- **Vision Backbone:** `{report['vision_backbone']}` | **Cameras:** `{report['cameras']}` (`D={report['d_vis']}`)
- **Code Backbone:** `{report['llm_model']}` (`D={report['d_llm']}`)
- **Strict Disjoint Splits:** train={report['n_train']} | val_unseen_code={report['n_val']} | val_appearance_ctrl={report['n_appearance_ctrl']} (0 code overlap, 0 train-trajectory overlap verified!)

## Model 2A — Direct Code → Multi-View V-JEPA Imagination (`{m2a['gate1_2a_verdict']}`)
| Metric (`val_unseen_code`) | Value | Target / Sanity |
|---|---:|---:|
| Latent L1 Reduction vs. Persistence | `{m2a['val_l1_reduction_pct']}%` | `>= 25%` |
| Pre-Execution Success AUROC | `{m2a['pre_exec_success_auroc']}` | `>= 0.80` |
| `z_hat.detach()` Visual-Imagination-Only AUROC | `{m2a['zhat_only_success_auroc']}` | Proves `z_hat` carries signal |
| Counterfactual 1-Line-Bug Pair Ranking | `{m2a['counterfactual_pair_acc']}` (`n={m2a['counterfactual_pairs_evaluated']}`) | `>= 0.75` |
| Single-View (`C=1`) Transfer AUROC (from `C>=2` model) | `{m2a['single_view_transfer_auroc']}` | Camera-count agnosticism |
| **Random-Code Sanity Control** (AUROC / CF Acc) | `{m2a['random_code_sanity_auroc']}` / `{m2a['random_code_sanity_cf_acc']}` | Must be `~0.50` (0 leakage!) |

## Model 2B — Action-Conditioned JEPA Predictor: Full & Free-Space (`{m2b['gate1_2b_verdict']}`)
| Metric | Clean Val | Paired Appearance/Flicker/Cam-Jitter Ctrl | Target |
|---|---:|---:|---:|
| 3-Step Rollout L1 Reduction (2B-Full) | `{vc['rollout_3step_reduction_pct']}%` | `{va.get('rollout_3step_reduction_pct')}%` | `>= 40%` |
| Rim-Snag AUROC — V-JEPA 2B-Free (`down_cmd`-gated) | `{vc['snag_auroc_free_gated']}` | `{va.get('snag_auroc_free_gated')}` | `>= 0.85` (drop `<= 0.10`) |
| Rim-Snag AUROC — Pixel-Diff (`down_cmd`-gated) | `{vc['snag_auroc_pixel_gated']}` | `{va.get('snag_auroc_pixel_gated')}` | Beat this! |
| Rim-Snag AUROC — V-JEPA 2B-Free (ungated) | `{vc['snag_auroc_free_ungated']}` | `{va.get('snag_auroc_free_ungated')}` | Symmetric check |
| Rim-Snag AUROC — Pixel-Diff (ungated) | `{vc['snag_auroc_pixel_ungated']}` | `{va.get('snag_auroc_pixel_ungated')}` | Symmetric check |
| Rim-Snag AUROC — Linear Probe on Frozen V-JEPA | `{vc['snag_auroc_linear_probe']}` | `{va.get('snag_auroc_linear_probe')}` | Representation quality |
| Paired Appearance AUROC Drop (same camera pose!) | `{m2b['appearance_auroc_drop']}` | — | `<= 0.10` |
| Camera-Pose Robustness (canonical vs. ±2.5cm/±3.5° jitter) | `{m2b.get('val_cam_canonical_auroc')}` | `{m2b.get('val_cam_jittered_auroc')}` | Angle agnosticism |
| Train Windows (Full / Free-Space) | `{m2b['train_windows_full']}` / `{m2b['train_windows_free']}` | — | Sanity check |
"""
    out_path.write_text(md, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 1 benchmark: Camera-agnostic Model 2A vs Model 2B.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/vjepa_gate1"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/vjepa_gate1"))
    parser.add_argument("--episodes", type=int, default=1200, help="Auto-collected if dataset-dir has no manifest.")
    parser.add_argument("--cameras", nargs="+", default=["wrist_cam", "side_cam"])
    parser.add_argument("--img-size", type=int, default=None, help="Defaults to 384 for vjepa2_1_hub, else 256.")
    parser.add_argument("--vision-backbone", choices=["vjepa2_hf", "vjepa2_1_hub", "dinov2_hf"], default="vjepa2_hf")
    parser.add_argument("--llm-model", default="Qwen/Qwen3-4B")
    parser.add_argument("--llm-bank", type=Path, default=None)
    parser.add_argument("--epochs-2a", type=int, default=35)
    parser.add_argument("--epochs-2b", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true", help="Fast 16-episode / 3-epoch smoke test.")
    args = parser.parse_args()

    if args.img_size is None:
        args.img_size = 384 if args.vision_backbone == "vjepa2_1_hub" else 256
    if args.dry_run:
        args.episodes = 16
        args.epochs_2a = 3
        args.epochs_2b = 3

    manifest_path = args.dataset_dir / "manifest.jsonl"
    if not manifest_path.exists():
        print(f"[Gate1] Collecting {args.episodes} multi-camera episodes ({args.cameras}) into {args.dataset_dir}...", flush=True)
        from collect_vjepa_dataset import collect_dataset

        collect_dataset(
            out_dir=args.dataset_dir,
            episodes=args.episodes,
            cameras=args.cameras,
            img_size=args.img_size,
            frame_stride=10,
            runs_root=Path("runs"),
            llm_bank_jsonl=args.llm_bank,
        )

    manifest = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_recs, val_recs, app_recs = verify_zero_leakage_splits(manifest)
    print(
        f"[Gate1] Leakage checks PASSED: train={len(train_recs)} | val_unseen_code={len(val_recs)} | "
        f"val_appearance_ctrl={len(app_recs)}",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = _select_device()
    cam_tag = "+".join(args.cameras)
    llm_tag = args.llm_model.replace("/", "_").replace(":", "_")
    cache_path = args.out_dir / f"latents_{args.vision_backbone}_{cam_tag}_{llm_tag}_n{len(manifest)}.pt"

    import torch

    expected_ep_ids = {int(r["episode_id"]) for r in manifest}
    cache_valid = False
    ep_scalars: dict[int, dict[str, np.ndarray]] | None = None
    if cache_path.exists():
        print(f"[Gate1] Loading cached latents from {cache_path}...", flush=True)
        cache = torch.load(cache_path, weights_only=False)
        if set(cache.get("vision_latents", {}).keys()) == expected_ep_ids:
            vision_latents = cache["vision_latents"]
            pixel_diffs = cache["pixel_diffs"]
            ep_scalars = cache.get("ep_scalars")
            code_embs = cache["code_embs"]
            d_vis = int(cache["d_vis"])
            d_llm = int(cache["d_llm"])
            cache_valid = True
        else:
            print("[Gate1] Cache episode IDs mismatch manifest — recomputing latents cleanly.", flush=True)

    if not cache_valid:
        vision_latents, pixel_diffs, ep_scalars, d_vis = extract_multiview_vision_latents(
            dataset_dir=args.dataset_dir,
            manifest=manifest,
            backbone=args.vision_backbone,
            cameras=args.cameras,
            device=device,
        )
        code_embs, d_llm = extract_code_embeddings(
            manifest=manifest,
            llm_model_id=args.llm_model,
            device=device,
        )
        torch.save(
            {
                "vision_latents": vision_latents,
                "pixel_diffs": pixel_diffs,
                "ep_scalars": ep_scalars,
                "code_embs": code_embs,
                "d_vis": d_vis,
                "d_llm": d_llm,
            },
            cache_path,
        )
        print(f"[Gate1] Cached latents -> {cache_path}", flush=True)

    res_2a = train_and_eval_model_2a(
        train_recs=train_recs,
        val_recs=val_recs,
        vision_latents=vision_latents,
        code_embs=code_embs,
        d_vis=d_vis,
        d_llm=d_llm,
        device=device,
        epochs=args.epochs_2a,
    )
    res_2b = train_and_eval_model_2b(
        dataset_dir=args.dataset_dir,
        train_recs=train_recs,
        val_recs=val_recs,
        app_recs=app_recs,
        vision_latents=vision_latents,
        pixel_diffs=pixel_diffs,
        d_vis=d_vis,
        device=device,
        epochs=args.epochs_2b,
        ep_scalars=ep_scalars,
    )

    report = {
        "vision_backbone": args.vision_backbone,
        "cameras": args.cameras,
        "llm_model": args.llm_model,
        "d_vis": d_vis,
        "d_llm": d_llm,
        "n_train": len(train_recs),
        "n_val": len(val_recs),
        "n_appearance_ctrl": len(app_recs),
        "model_2a_code_to_jepa": res_2a,
        "model_2b_action_to_jepa": res_2b,
    }
    stem = f"gate1_{args.vision_backbone}_{cam_tag}"
    (args.out_dir / f"{stem}_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_scorecard_md(report, args.out_dir / f"{stem}_scorecard.md")
    print("\n" + (args.out_dir / f"{stem}_scorecard.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
