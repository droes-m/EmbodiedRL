"""Unit tests for Gate B1 V-JEPA 2.1 spatiotemporal pooling, cache integrity, causal isolation, and probes."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from embodied_rl.b1.baselines import (
    compute_auprc,
    compute_balanced_accuracy,
    evaluate_vjepa_feature_probes,
)
from embodied_rl.b1.dataset import collect_split, load_b1_config
from embodied_rl.b1.vision import (
    _sha256_file,
    compute_vision_cache_key,
    encode_split_vision_cache,
    load_vision_cache,
    pool_spatiotemporal_grid_np,
    pool_spatiotemporal_grid_torch,
    transform_clip_for_mode,
)


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "gate_b1.yaml"


def test_b1_spatiotemporal_pooling_contract_and_guards() -> None:
    """Pooling `(B, 4*24*24, D)` -> `(B, 4, 6, 6, D)` must keep temporal windows isolated and reject wrong shapes."""
    # Construct signal where temporal tubelet t has constant value (t + 1) * 10 + row_block
    b, n_t, src_g, dst_g, d = 2, 4, 24, 6, 8
    raw = np.zeros((b, n_t, src_g, src_g, d), dtype=np.float32)
    for t in range(n_t):
        for r in range(src_g):
            raw[:, t, r, :, :] = (t + 1) * 10.0 + (r // 4)
    flat = raw.reshape(b, n_t * src_g * src_g, d)
    pooled = pool_spatiotemporal_grid_np(flat, n_time=n_t, src_grid=src_g, dst_grid=dst_g)
    assert pooled.shape == (b, 4, 6, 6, d)
    assert pooled.dtype == np.float16
    for t in range(n_t):
        for gr in range(dst_g):
            expected = (t + 1) * 10.0 + gr
            assert np.allclose(pooled[:, t, gr, :, :].astype(np.float32), expected, atol=1e-2)

    # Wrong token counts MUST fail loudly (never silently reshape!)
    with pytest.raises(ValueError, match="token contract violation"):
        pool_spatiotemporal_grid_np(np.zeros((1, 1024, 8), dtype=np.float32), n_time=4, src_grid=24, dst_grid=6)
    with pytest.raises(ValueError, match="divisible"):
        pool_spatiotemporal_grid_np(np.zeros((1, 4 * 24 * 24, 8), dtype=np.float32), n_time=4, src_grid=24, dst_grid=5)


def test_b1_clip_modes_and_causal_future_isolation() -> None:
    """Verify repeat_last, repeat_first, shuffle_frames modes and strict causal isolation from future frames."""
    rng = np.random.default_rng(11)
    frames = rng.integers(0, 255, size=(8, 32, 32, 3), dtype=np.uint8)
    for t in range(8):
        frames[t, 0, 0, 0] = t * 20

    rl = transform_clip_for_mode(frames, "repeat_last")
    assert rl.shape == frames.shape
    for t in range(8):
        assert np.array_equal(rl[t], frames[-1])

    rf = transform_clip_for_mode(frames, "repeat_first")
    for t in range(8):
        assert np.array_equal(rf[t], frames[0])

    sh = transform_clip_for_mode(frames, "shuffle_frames", seed=42)
    assert sh.shape == frames.shape
    assert not np.array_equal(sh, frames)
    assert np.array_equal(sh, transform_clip_for_mode(frames, "shuffle_frames", seed=42))


def test_b1_cache_key_sensitivity_and_shard_checksum_guard(tmp_path) -> None:
    """Cache key must change on any preprocessing/mode/grid/revision change; corrupted shards must raise."""
    cfg = load_b1_config(CONFIG_PATH)
    k_base = compute_vision_cache_key(cfg, "dev", clip_mode="full")
    assert compute_vision_cache_key(cfg, "dev", clip_mode="repeat_last") != k_base
    assert compute_vision_cache_key(cfg, "dev", clip_mode="full", pool_grid=4) != k_base
    assert compute_vision_cache_key(cfg, "dev", clip_mode="full", hub_revision="deadbeef") != k_base

    cfg_shift = copy.deepcopy(cfg)
    cfg_shift["video"]["history_times_ms"] = [-140, -120, -100, -80, -60, -40, -20, 0]
    assert compute_vision_cache_key(cfg_shift, "dev", clip_mode="full") != k_base

    # Build a synthetic valid shard and verify load + checksum tamper detection + NaN guard
    cdir = tmp_path / "cache"
    cdir.mkdir()
    sh_path = cdir / "shard_0000.npz"
    feats = np.ones((2, 4, 6, 6, 8), dtype=np.float16)
    hids = np.asarray(["h0", "h1"])
    np.savez(sh_path, features=feats, history_ids=hids)
    idx = {
        "n_time": 4,
        "pool_grid": 6,
        "d_vis": 8,
        "shards": {"shard_0000.npz": {"sha256": _sha256_file(sh_path), "count": 2, "history_ids": ["h0", "h1"]}},
    }
    (cdir / "index.json").write_text(json.dumps(idx), encoding="utf-8")

    loaded, meta = load_vision_cache(cdir, verify_checksums=True)
    assert set(loaded.keys()) == {"h0", "h1"} and meta["d_vis"] == 8

    # Corrupt shard without updating checksum -> MUST fail
    feats_bad = feats.copy()
    feats_bad[0, 0, 0, 0, 0] = 2.0
    np.savez(sh_path, features=feats_bad, history_ids=hids)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_vision_cache(cdir, verify_checksums=True)

    # Non-finite values MUST fail even with matching checksum
    feats_nan = feats.copy()
    feats_nan[0, 0, 0, 0, 0] = np.nan
    np.savez(sh_path, features=feats_nan, history_ids=hids)
    idx["shards"]["shard_0000.npz"]["sha256"] = _sha256_file(sh_path)
    (cdir / "index.json").write_text(json.dumps(idx), encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite"):
        load_vision_cache(cdir, verify_checksums=True)


def test_b1_vjepa_feature_probes_pure_numpy() -> None:
    """Verify observation & action Ridge probes cleanly separate synthetic spatiotemporal V-JEPA features."""
    assert compute_balanced_accuracy(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1])) == 1.0
    assert compute_auprc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0

    rng = np.random.default_rng(7)
    feats: dict[str, np.ndarray] = {}
    labels: list[dict] = []
    offsets = [-60, -30, 0, 30, 60]
    for i in range(25):
        rid = f"r_{i:03d}"
        fast = i % 2 == 0
        rot_cw = (i % 3 == 0)
        for sign, var in ((+1, "pos"), (-1, "neg")):
            hid = f"{rid}_{var}"
            arr = rng.normal(0.0, 0.05, size=(4, 6, 6, 8)).astype(np.float32)
            # Encode direction in temporal delta of channel 0, speed in channel 1, rotation in channel 2
            arr[-1, :, :, 0] += sign * 1.0
            arr[-1, :, :, 1] += (1.0 if fast else -1.0)
            arr[-1, :, :, 2] += (1.0 if rot_cw else -1.0)
            feats[hid] = arr.astype(np.float16)

            win_upper = 4 if sign > 0 else 0
            win_lower = 3 if sign > 0 else 1
            s0 = [j == win_upper for j in range(len(offsets))]
            s1 = [j == win_lower for j in range(len(offsets))]
            labels.append(
                {
                    "history_id": hid,
                    "root_id": rid,
                    "pair_kind": "lateral",
                    "obs_labels": {"moving_up": sign > 0, "fast_speed": fast, "rotating_cw": rot_cw},
                    "action_offsets_mm": offsets,
                    "action_success": [s0, s1],
                }
            )

    rep = evaluate_vjepa_feature_probes(feats, labels, n_goals=2, run_torch_mlp=False)
    assert rep["obs_direction"]["balanced_accuracy"] >= 0.95
    assert rep["obs_speed"]["balanced_accuracy"] >= 0.95
    assert rep["obs_rotation"]["balanced_accuracy"] >= 0.95
    assert rep["action_ridge_probe"]["overall_success"] >= 0.95


def test_b1_torch_encode_and_resume_with_mock_encoder(tmp_path) -> None:
    """PyTorch test (runs on Colab): verifies encode_split_vision_cache, pooling equivalence, and shard resume."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    # Verify torch pooling matches NumPy pooling exactly
    rng = np.random.default_rng(3)
    toks = rng.standard_normal((2, 4 * 24 * 24, 16)).astype(np.float32)
    p_np = pool_spatiotemporal_grid_np(toks, n_time=4, src_grid=24, dst_grid=6)
    p_th = pool_spatiotemporal_grid_torch(torch.from_numpy(toks), n_time=4, src_grid=24, dst_grid=6).numpy()
    assert np.allclose(p_np.astype(np.float32), p_th.astype(np.float32), atol=1e-2)

    class _TinyMockEncoder(nn.Module):
        def forward(self, x):
            b = x.shape[0]
            # Produce deterministic (B, 4*24*24, 16) tokens driven by mean frame intensity
            val = x.mean(dim=(1, 3, 4))  # (B, 8)
            t4 = val.view(b, 4, 2).mean(dim=2).view(b, 4, 1, 1, 1)
            out = t4.expand(b, 4, 24, 24, 16).reshape(b, 4 * 24 * 24, 16)
            return out

    cfg = load_b1_config(CONFIG_PATH)
    ds_dir = tmp_path / "ds_enc"
    collect_split(cfg, "dev", out_dir=ds_dir, img_size=64, max_pairs=4, workers=1)
    idx1 = encode_split_vision_cache(
        cfg,
        "dev",
        out_dir=ds_dir,
        clip_mode="full",
        batch_size=2,
        shard_size=4,
        device="cpu",
        encoder_override=_TinyMockEncoder(),
    )
    assert idx1["total_clips"] >= 8 and idx1["d_vis"] == 16 and idx1["n_visual_tokens"] == 144

    # Resume on already-complete cache must reuse existing shards cleanly
    idx2 = encode_split_vision_cache(
        cfg,
        "dev",
        out_dir=ds_dir,
        clip_mode="full",
        batch_size=2,
        shard_size=4,
        device="cpu",
        encoder_override=_TinyMockEncoder(),
    )
    assert idx2["total_clips"] == idx1["total_clips"]
    feats_loaded, _ = load_vision_cache(ds_dir / "features" / idx1["cache_key"])
    assert len(feats_loaded) == idx1["total_clips"]
