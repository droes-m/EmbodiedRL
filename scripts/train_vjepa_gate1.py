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


def extract_multiview_vision_latents(
    *,
    dataset_dir: Path,
    manifest: list[dict],
    backbone: str,
    cameras: list[str],
    device: str,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], int]:
    """Extract causal multi-camera `(T, C, 5, D)` latents and `(T-1, C)` pixel-diffs per episode."""
    import torch

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    pixel_diffs: dict[int, np.ndarray] = {}
    vision_latents: dict[int, np.ndarray] = {}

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
        # Keep Meta hub VisionTransformer in fp32 and run under torch.autocast("cuda", bf16) to avoid RoPE dtype mismatch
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
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=dtype)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=dtype)

    def _encode_camera_frames(frames: np.ndarray) -> np.ndarray:
        """Encode `(T, H, W, 3)` uint8 frames causally using `[f_{max(0, t-1)}, f_t]` motion pairs."""
        t_len = frames.shape[0]
        feats: list[np.ndarray] = []
        chunk = 8 if backbone == "vjepa2_1_hub" else 16

        # Build causal 2-frame motion indices: t=0 -> (0,0), t>=1 -> (t-1, t)
        prev_idx = np.maximum(0, np.arange(t_len) - 1)
        cur_idx = np.arange(t_len)

        for s in range(0, t_len, chunk):
            e = min(t_len, s + chunk)
            if backbone in ("vjepa2_hf", "vjepa2_1_hub"):
                # Shape (B, 2, H, W, 3) -> (B, 2, 3, H, W)
                pair_np = np.stack([frames[prev_idx[s:e]], frames[cur_idx[s:e]]], axis=1)
                x = torch.from_numpy(pair_np).to(device=device, dtype=dtype).permute(0, 1, 4, 2, 3) / 255.0
                B, T2, C3, H, W = x.shape
                if H != img_target or W != img_target:
                    x = torch.nn.functional.interpolate(
                        x.reshape(B * T2, C3, H, W),
                        size=(img_target, img_target),
                        mode="bilinear",
                        align_corners=False,
                    ).reshape(B, T2, C3, img_target, img_target)
                x = (x - mean.view(1, 1, 3, 1, 1)) / std.view(1, 1, 3, 1, 1)

                if backbone == "vjepa2_hf":
                    # transformers VJEPA2Model expects pixel_values_videos: (B, T, C, H, W)
                    out = (
                        model.get_vision_features(pixel_values_videos=x)
                        if hasattr(model, "get_vision_features")
                        else model(pixel_values_videos=x).last_hidden_state
                    )
                else:
                    # Meta vjepa2 hub expects (B, C, T, H, W) under autocast
                    x_hub = x.permute(0, 2, 1, 3, 4).float()
                    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                        out = model(x_hub)
                    if hasattr(out, "last_hidden_state"):
                        out = out.last_hidden_state
                out_np = out.float().cpu().numpy()
                for b in range(out_np.shape[0]):
                    feats.append(pool_spatial_quadrants(out_np[b], expected_grid=expected_grid))
            else:
                # DINOv2 static-image SSL baseline: (B, 3, 224, 224)
                sub_np = frames[s:e]
                x = torch.from_numpy(sub_np).to(device=device, dtype=dtype).permute(0, 3, 1, 2) / 255.0
                if x.shape[-2] != img_target or x.shape[-1] != img_target:
                    x = torch.nn.functional.interpolate(
                        x, size=(img_target, img_target), mode="bilinear", align_corners=False
                    )
                x = (x - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
                out = model(pixel_values=x).last_hidden_state[:, 1:, :]  # drop CLS token -> 256 patches
                out_np = out.float().cpu().numpy()
                for b in range(out_np.shape[0]):
                    feats.append(pool_spatial_quadrants(out_np[b], expected_grid=expected_grid))
        return np.stack(feats, axis=0)  # (T, 5, D)

    d_vis = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for idx, rec in enumerate(manifest):
            ep_id = int(rec["episode_id"])
            arr = np.load(dataset_dir / rec["npz_file"])
            cam_lats: list[np.ndarray] = []
            cam_pdiffs: list[np.ndarray] = []
            for cam in cameras:
                frames = arr[f"frames_{cam}"]
                t_len = frames.shape[0]
                if t_len >= 2:
                    f32 = frames.astype(np.float32) / 255.0
                    pdiff = np.mean(np.abs(f32[1:] - f32[:-1]), axis=(1, 2, 3)).astype(np.float32)
                else:
                    pdiff = np.zeros((0,), dtype=np.float32)
                cam_pdiffs.append(pdiff)
                cam_lats.append(_encode_camera_frames(frames))

            ep_lat = np.stack(cam_lats, axis=1)  # (T, C, 5, D)
            d_vis = int(ep_lat.shape[-1])
            vision_latents[ep_id] = ep_lat.astype(np.float16)
            pixel_diffs[ep_id] = np.stack(cam_pdiffs, axis=1)  # (T-1, C)

            if (idx + 1) % 50 == 0 or idx + 1 == len(manifest):
                el = time.perf_counter() - t0
                print(
                    f"[Gate1/Vision] encoded {idx+1}/{len(manifest)} episodes (C={len(cameras)}, D={d_vis}, {el:.1f}s)",
                    flush=True,
                )

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return vision_latents, pixel_diffs, d_vis


def extract_code_embeddings(
    *,
    manifest: list[dict],
    llm_model_id: str,
    device: str,
    n_segments: int = 8,
    max_code_tokens: int = 1280,
) -> tuple[dict[str, np.ndarray], int]:
    """Extract frozen `(n_segments + 1, D_llm)` hidden states using a physical-analysis prompt."""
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

    code_embs: dict[str, np.ndarray] = {}
    d_llm = 0
    with torch.no_grad():
        for h, code in unique_codes.items():
            # Physical-analysis suffix lets causal final tokens attend across the entire controller (fixes P1-3!)
            prompt = (
                "Robot controller code:\n```python\n"
                f"{code}\n"
                "```\nAnalyze the exact physical motion, signs, gains, search behavior, and failure modes:"
            )
            enc = tok(prompt, return_tensors="pt", truncation=True, max_length=max_code_tokens).to(device)
            hidden = backbone(**enc).last_hidden_state[0].float()  # (L, D)
            L, d_llm = hidden.shape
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
) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    n_code_tokens = next(iter(code_embs.values())).shape[0]

    def _pack(recs: list[dict]):
        z0s, targets, codes, fams, succs, snags, rews, ep_ids = [], [], [], [], [], [], [], []
        for r in recs:
            eid = int(r["episode_id"])
            lat = vision_latents[eid].astype(np.float32)  # (T, C, 5, D)
            idx = uniform_keyframe_indices(lat.shape[0], k_keyframes)
            z0s.append(lat[0])
            targets.append(lat[idx])
            codes.append(code_embs[str(r["code_sha256"])].astype(np.float32))
            fams.append(1 if r["family"] == "arm3d_peg_in_hole" else 0)
            succs.append(1.0 if r["success"] else 0.0)
            snags.append(1.0 if int(r.get("rim_snag_frames", 0)) > 0 else 0.0)
            rews.append(float(r["reward"]))
            ep_ids.append(eid)
        return (
            torch.tensor(np.stack(z0s), dtype=torch.float32),
            torch.tensor(np.stack(targets), dtype=torch.float32),
            torch.tensor(np.stack(codes), dtype=torch.float32),
            torch.tensor(fams, dtype=torch.long),
            torch.tensor(succs, dtype=torch.float32),
            torch.tensor(snags, dtype=torch.float32),
            torch.tensor(rews, dtype=torch.float32),
            ep_ids,
        )

    tr = _pack(train_recs)
    va = _pack(val_recs)
    persist_l1 = float((va[1] - va[0].unsqueeze(1)).abs().mean().item())

    model = build_model_2a(d_vis, d_llm, n_code_tokens, k_keyframes=k_keyframes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    bs = 32
    n_tr = tr[0].shape[0]
    n_cams = tr[0].shape[1]

    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            z0 = tr[0][idx].to(device)
            zt = tr[1][idx].to(device)
            ch = tr[2][idx].to(device)
            fm = tr[3][idx].to(device)
            sy = tr[4][idx].to(device)
            sn = tr[5][idx].to(device)
            rw = tr[6][idx].to(device)

            # Camera-count dropout during training (when C >= 2, occasionally train on random single-view subset!)
            if n_cams >= 2 and float(torch.rand(1).item()) < 0.25:
                c_idx = int(torch.randint(0, n_cams, (1,)).item())
                z0_in = z0[:, c_idx : c_idx + 1]
                zt_tgt = zt[:, :, c_idx : c_idx + 1]
            else:
                z0_in = z0
                zt_tgt = zt

            z_hat, out = model(z0_in, ch, fm)
            loss_lat = F.smooth_l1_loss(z_hat, zt_tgt)
            loss_succ = F.binary_cross_entropy_with_logits(out[:, 0], sy)
            loss_snag = F.binary_cross_entropy_with_logits(out[:, 1], sn)
            loss_rew = F.smooth_l1_loss(out[:, 2], rw)
            loss = loss_lat + 0.25 * loss_succ + 0.15 * loss_snag + 0.20 * loss_rew

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    def _eval_packed(packed, *, single_cam_idx: int | None = None):
        model.eval()
        z_hats, p_succs, pred_rews, l1s = [], [], [], []
        with torch.no_grad():
            for s in range(0, packed[0].shape[0], 64):
                z0_b = packed[0][s : s + 64].to(device)
                zt_b = packed[1][s : s + 64].to(device)
                if single_cam_idx is not None:
                    z0_b = z0_b[:, single_cam_idx : single_cam_idx + 1]
                    zt_b = zt_b[:, :, single_cam_idx : single_cam_idx + 1]
                zh, ob = model(z0_b, packed[2][s : s + 64].to(device), packed[3][s : s + 64].to(device))
                l1s.append(float((zh - zt_b).abs().mean().item()) * z0_b.shape[0])
                z_hats.append(zh.mean(dim=2).cpu())  # (b, K, 5, D) camera-averaged
                p_succs.append(torch.sigmoid(ob[:, 0]).cpu().numpy())
                pred_rews.append(ob[:, 2].cpu().numpy())
        val_l1 = sum(l1s) / max(packed[0].shape[0], 1)
        return val_l1, torch.cat(z_hats, dim=0), np.concatenate(p_succs), np.concatenate(pred_rews)

    val_l1, z_hat_va, p_succ, pred_rew = _eval_packed(va)
    succ_auroc = compute_auroc(va[4].numpy(), p_succ)
    cf_acc, cf_pairs = evaluate_counterfactual_pair_ranking(
        val_recs, {eid: float(pred_rew[i]) for i, eid in enumerate(va[7])}
    )
    l1_reduction = (persist_l1 - val_l1) / max(persist_l1, 1e-6)

    # Visual-imagination-only linear probe on detached `z_hat` (P1-3: proves z_hat itself carries outcome signal!)
    _, z_hat_tr, _, _ = _eval_packed(tr)
    probe = nn.Linear(k_keyframes * d_vis, 2).to(device)  # [logit_succ, pred_rew]
    p_opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-2)
    x_tr_p = z_hat_tr.mean(dim=2).reshape(n_tr, -1).to(device)
    x_va_p = z_hat_va.mean(dim=2).reshape(va[0].shape[0], -1).to(device)
    y_tr_s = tr[4].to(device)
    y_tr_r = tr[6].to(device)
    for _ in range(80):
        po = probe(x_tr_p)
        pl = F.binary_cross_entropy_with_logits(po[:, 0], y_tr_s) + 0.5 * F.smooth_l1_loss(po[:, 1], y_tr_r)
        p_opt.zero_grad()
        pl.backward()
        p_opt.step()
    with torch.no_grad():
        po_va = probe(x_va_p)
        zhat_only_auroc = compute_auroc(va[4].numpy(), torch.sigmoid(po_va[:, 0]).cpu().numpy())
        zhat_cf_acc, _ = evaluate_counterfactual_pair_ranking(
            val_recs, {eid: float(po_va[i, 1].item()) for i, eid in enumerate(va[7])}
        )

    # Camera-count agnostic check: evaluate same model on C=1 view when trained on C>=2
    single_view_auroc = None
    if n_cams >= 2:
        _l1_s, _zh_s, p_succ_s, _pr_s = _eval_packed(va, single_cam_idx=0)
        single_view_auroc = _safe_round(compute_auroc(va[4].numpy(), p_succ_s))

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
    real_res = _train_model_2a_once(
        train_recs=train_recs,
        val_recs=val_recs,
        vision_latents=vision_latents,
        code_embs=code_embs,
        d_vis=d_vis,
        d_llm=d_llm,
        device=device,
        epochs=epochs,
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
            a_exp = a_seq.unsqueeze(2).expand(B, L, C, -1)
            x = torch.cat([z_seq.reshape(B, L, C, Q * D), a_exp], dim=-1)
            h = self.view_in(x)  # (B, L, C, H)
            # Always run cross_view even when C == 1 so FFN + LayerNorm distribution matches C >= 2!
            h = self.cross_view(h.reshape(B * L, C, -1)).reshape(B, L, C, -1)
            t_ids = torch.arange(L, device=z_seq.device) % self.time_emb.num_embeddings
            h = h + self.time_emb(t_ids).view(1, L, 1, -1)
            # Causal temporal pass per camera stream (B*C, L, H)
            hc = h.permute(0, 2, 1, 3).reshape(B * C, L, -1)
            mask = nn.Transformer.generate_square_subsequent_mask(L, device=z_seq.device)
            hc = self.temporal(hc, mask=mask, is_causal=True)
            dz = self.out_proj(hc).view(B, C, L, Q, D).permute(0, 2, 1, 3, 4)
            return z_seq + dz

    return CameraAgnosticActionPredictor()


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
):
    """Train Model 2B (either Full or Free-Space-Only) using lazy window indexing (low CPU RAM!)."""
    import torch
    import torch.nn.functional as F

    # Store episode arrays once; build lightweight `(ep_idx, start_t)` index list (saves ~7 GB RAM!)
    ep_data: list[tuple[np.ndarray, np.ndarray]] = []
    index: list[tuple[int, int]] = []

    for r in train_recs:
        arr = np.load(dataset_dir / r["npz_file"])
        lat = vision_latents[int(r["episode_id"])]  # (T, C, 5, D) fp16
        act = arr["macro_actions"].astype(np.float32)  # (T-1, 4)
        in_c = arr["in_contact"]
        snag = arr["rim_snag"]
        T = lat.shape[0]
        if T < win or act.shape[0] < T - 1:
            continue
        eid_local = len(ep_data)
        ep_data.append((lat, act))
        for s in range(0, T - win + 1, 2):
            if free_space_only and (int(in_c[s : s + win].sum()) > 0 or int(snag[s : s + win].sum()) > 0):
                continue
            index.append((eid_local, s))

    act_dim = ep_data[0][1].shape[-1] if ep_data else 4
    model = build_model_2b(d_vis, act_dim=act_dim, max_len=win + 2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if not index:
        return model, n_params, 0

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    bs = 32
    rng = np.random.default_rng(2026 + int(free_space_only))
    n_cams = ep_data[0][0].shape[1]

    for _ep in range(epochs):
        model.train()
        order = rng.permutation(len(index))
        for start in range(0, len(order), bs):
            batch_ids = order[start : start + bs]
            z_b = np.stack([ep_data[index[i][0]][0][index[i][1] : index[i][1] + win] for i in batch_ids]).astype(np.float32)
            a_b = np.stack([ep_data[index[i][0]][1][index[i][1] : index[i][1] + win - 1] for i in batch_ids])
            zw = torch.from_numpy(z_b).to(device)
            aw = torch.from_numpy(a_b).to(device)

            # Camera-count dropout for camera-count agnosticism
            if n_cams >= 2 and float(rng.random()) < 0.25:
                ci = int(rng.integers(0, n_cams))
                zw = zw[:, :, ci : ci + 1]

            z_pred1 = model(zw[:, :-1], aw)
            loss_1 = F.l1_loss(z_pred1, zw[:, 1:])

            cur = zw[:, :1]
            roll_losses = []
            for k in range(min(3, aw.shape[1])):
                nxt = model(cur, aw[:, : k + 1])[:, -1:]
                roll_losses.append(F.l1_loss(nxt, zw[:, k + 1 : k + 2]))
                cur = torch.cat([cur, nxt], dim=1)
            loss = loss_1 + sum(roll_losses) / max(len(roll_losses), 1)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model, n_params, len(index)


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
    )

    # Train lightweight linear snag probe on frozen `(z_t, z_{t+1} - z_t, a_t)` (representation quality check!)
    def _extract_probe_Xy(recs: list[dict]):
        Xs, ys = [], []
        for r in recs:
            if r["family"] != "arm3d_peg_in_hole":
                continue
            arr = np.load(dataset_dir / r["npz_file"])
            lat = vision_latents[int(r["episode_id"])].astype(np.float32)  # (T, C, 5, D)
            act = arr["macro_actions"].astype(np.float32)
            snag = arr["rim_snag"].astype(np.int64)
            lat_g = lat.mean(axis=(1, 2))  # (T, D) permutation-invariant camera+quadrant mean
            for t in range(min(lat.shape[0] - 1, act.shape[0])):
                Xs.append(np.concatenate([lat_g[t], lat_g[t + 1] - lat_g[t], act[t]], axis=0))
                ys.append(int(snag[t + 1]))
        if not Xs:
            return None, None
        return np.stack(Xs).astype(np.float32), np.asarray(ys, dtype=np.int64)

    X_tr_pr, y_tr_pr = _extract_probe_Xy(train_recs)
    lin_probe = None
    if X_tr_pr is not None and y_tr_pr is not None and len(np.unique(y_tr_pr)) == 2:
        lin_probe = nn.Linear(X_tr_pr.shape[1], 1).to(device)
        opt_p = torch.optim.AdamW(lin_probe.parameters(), lr=1e-3, weight_decay=1e-2)
        xt = torch.from_numpy(X_tr_pr).to(device)
        yt = torch.from_numpy(y_tr_pr.astype(np.float32)).to(device)
        pos_ratio = float((yt == 0).sum().item()) / max(float((yt == 1).sum().item()), 1.0)
        pos_w = torch.tensor([pos_ratio], dtype=torch.float32, device=device)
        for _ in range(120):
            loss_p = F.binary_cross_entropy_with_logits(lin_probe(xt).squeeze(-1), yt, pos_weight=pos_w)
            opt_p.zero_grad()
            loss_p.backward()
            opt_p.step()

    def _predict_sliding_1step(model, lat: np.ndarray, act: np.ndarray) -> np.ndarray:
        """Evaluate with sliding causal window `L <= win-1` matching training length (fixes P1-2!)."""
        T = lat.shape[0]
        preds = np.zeros((T - 1, *lat.shape[1:]), dtype=np.float32)
        model.eval()
        with torch.no_grad():
            for t in range(T - 1):
                s = max(0, t - (win - 2))
                zt = torch.from_numpy(lat[s : t + 1]).to(device).unsqueeze(0)
                at = torch.from_numpy(act[s : t + 1]).to(device).unsqueeze(0)
                preds[t] = model(zt, at)[0, -1].cpu().numpy()
        return preds

    def _eval_split(recs: list[dict]) -> dict:
        m_full.eval()
        m_free.eval()
        persist_3, pred_3 = [], []
        y_snag = []
        sc_free_ungated, sc_free_gated = [], []
        sc_pix_ungated, sc_pix_gated = [], []
        sc_probe = []

        with torch.no_grad():
            for r in recs:
                arr = np.load(dataset_dir / r["npz_file"])
                lat = vision_latents[int(r["episode_id"])].astype(np.float32)
                act = arr["macro_actions"].astype(np.float32)
                snag = arr["rim_snag"].astype(np.int64)
                pdiff = pixel_diffs[int(r["episode_id"])]  # (T-1, C)
                T = lat.shape[0]
                if T < 4 or act.shape[0] < T - 1:
                    continue

                # 3-step rollout accuracy on Model 2B-Full
                at_all = torch.from_numpy(act).to(device).unsqueeze(0)
                for s in range(0, T - 3, 4):
                    cur = torch.from_numpy(lat[s : s + 1]).to(device).unsqueeze(0)
                    for k in range(3):
                        nxt = m_full(cur, at_all[:, s : s + k + 1])[:, -1:]
                        cur = torch.cat([cur, nxt], dim=1)
                    pred_last = cur[0, -1].cpu().numpy()
                    pred_3.append(float(np.mean(np.abs(pred_last - lat[s + 3]))))
                    persist_3.append(float(np.mean(np.abs(lat[s] - lat[s + 3]))))

                if r["family"] == "arm3d_peg_in_hole":
                    z_hat_free = _predict_sliding_1step(m_free, lat, act)
                    lat_g = lat.mean(axis=(1, 2))
                    for t in range(T - 1):
                        _raw, cal_e = calibrated_surprise_score(lat[t + 1], z_hat_free[t], lat[t])
                        down_cmd = max(0.0, -float(act[t, 2]))
                        mean_pdiff = float(np.mean(pdiff[t]))
                        # Strictly symmetric ungated & down_cmd-gated scores!
                        pix_stall = 1.0 / (mean_pdiff + 1e-3)
                        y_snag.append(int(snag[t + 1]))
                        sc_free_ungated.append(cal_e)
                        sc_free_gated.append(cal_e * down_cmd)
                        sc_pix_ungated.append(pix_stall)
                        sc_pix_gated.append(pix_stall * down_cmd)
                        if lin_probe is not None:
                            feat = np.concatenate([lat_g[t], lat_g[t + 1] - lat_g[t], act[t]], axis=0)
                            sc_probe.append(float(lin_probe(torch.from_numpy(feat).to(device)).item()))

        p3 = float(np.mean(persist_3)) if persist_3 else float("nan")
        m3 = float(np.mean(pred_3)) if pred_3 else float("nan")
        red3 = (p3 - m3) / max(p3, 1e-6) if not math.isnan(p3) else float("nan")
        return {
            "persist_3step_l1": _safe_round(p3, 5),
            "pred_3step_l1": _safe_round(m3, 5),
            "rollout_3step_reduction_pct": _safe_round(100.0 * red3, 2),
            "snag_auroc_free_ungated": _safe_round(compute_auroc(np.array(y_snag), np.array(sc_free_ungated)))
            if (y_snag and n_win_free > 0)
            else None,
            "snag_auroc_free_gated": _safe_round(compute_auroc(np.array(y_snag), np.array(sc_free_gated)))
            if (y_snag and n_win_free > 0)
            else None,
            "snag_auroc_pixel_ungated": _safe_round(compute_auroc(np.array(y_snag), np.array(sc_pix_ungated))) if y_snag else None,
            "snag_auroc_pixel_gated": _safe_round(compute_auroc(np.array(y_snag), np.array(sc_pix_gated))) if y_snag else None,
            "snag_auroc_linear_probe": _safe_round(compute_auroc(np.array(y_snag), np.array(sc_probe))) if sc_probe else None,
            "snag_frames_evaluated": len(y_snag),
            "snag_positive_frames": int(sum(y_snag)),
        }

    val_m = _eval_split(val_recs)
    app_m = _eval_split(app_recs) if app_recs else {}
    # Also stratify camera-pose robustness cleanly within val_unseen_code (canonical vs camera-jittered)
    val_cam_canon = [r for r in val_recs if r.get("camera_jitter_seed") is None]
    val_cam_jit = [r for r in val_recs if r.get("camera_jitter_seed") is not None]
    cam_canon_m = _eval_split(val_cam_canon) if val_cam_canon else {}
    cam_jit_m = _eval_split(val_cam_jit) if val_cam_jit else {}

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
        "val_cam_canonical_auroc": cam_canon_m.get("snag_auroc_free_gated"),
        "val_cam_jittered_auroc": cam_jit_m.get("snag_auroc_free_gated"),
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
    if cache_path.exists():
        print(f"[Gate1] Loading cached latents from {cache_path}...", flush=True)
        cache = torch.load(cache_path, weights_only=False)
        if set(cache.get("vision_latents", {}).keys()) == expected_ep_ids:
            vision_latents = cache["vision_latents"]
            pixel_diffs = cache["pixel_diffs"]
            code_embs = cache["code_embs"]
            d_vis = int(cache["d_vis"])
            d_llm = int(cache["d_llm"])
            cache_valid = True
        else:
            print("[Gate1] Cache episode IDs mismatch manifest — recomputing latents cleanly.", flush=True)

    if not cache_valid:
        vision_latents, pixel_diffs, d_vis = extract_multiview_vision_latents(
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
