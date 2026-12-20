"""Tests for V-JEPA 2 / 2.1 Level-2 pipeline: multi-camera (incl. side_cam & 384px), zero-leakage splits, and Gate 1."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from embodied_rl.eval.evaluator import evaluate_controller
from embodied_rl.sim.envs import make_env
from embodied_rl.tasks.generator import generate_task
from embodied_rl.tracking.render import OffscreenMuJoCoRenderer


def _load_script(name: str):
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    if name in sys.modules:
        return sys.modules[name]
    path = Path(scripts_dir) / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_arm3d_multicamera_setup_and_384_rendering() -> None:
    """Verify iso, side_cam, wrist_cam, and socket_closeup exist and render cleanly up to 384x384."""
    for family in ("arm3d_reach", "arm3d_peg_in_hole"):
        spec = generate_task(family, seed=101, split="val", k_eval_seeds=1)
        env = make_env(spec)
        env.reset(202)
        for cam in ("iso", "side_cam", "wrist_cam", "socket_closeup"):
            cam_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
            assert cam_id >= 0, f"Missing camera '{cam}' in {family}"

        # 384x384 verifies the 512x512 framebuffer bump required for V-JEPA 2.1 (384px)
        renderer = OffscreenMuJoCoRenderer(env.model, width=384, height=384, camera="wrist_cam")
        try:
            img_wrist = renderer.render(env.data, camera="wrist_cam")
            img_side = renderer.render(env.data, camera="side_cam")
            img_iso = renderer.render(env.data, camera="iso")
        finally:
            renderer.close()

        for arr in (img_wrist, img_side, img_iso):
            assert arr.shape == (384, 384, 3) and arr.dtype == np.uint8
        assert float(np.mean(np.abs(img_wrist.astype(float) - img_side.astype(float)))) > 8.0
        assert float(np.mean(np.abs(img_side.astype(float) - img_iso.astype(float)))) > 8.0


def test_procedural_counterfactual_bank_diversity_and_physical_divergence() -> None:
    """Procedural generator produces unique programs whose 1-line surgical bugs diverge physically."""
    mod = _load_script("collect_vjepa_dataset")
    bank = mod.build_procedural_controller_bank(n_pairs_per_family=20, seed=42)

    # All 40 programs per family must be distinct strings
    for fam in ("arm3d_reach", "arm3d_peg_in_hole"):
        codes = [p["base_code"] for p in bank[fam]] + [p["bug_code"] for p in bank[fam]]
        assert len(set(codes)) == 40

    # Verify surgical bug actually flips outcome on arm3d_reach (inverted_sign) and arm3d_peg_in_hole (inverted_z)
    reach_pair = bank["arm3d_reach"][0]
    assert reach_pair["bug_kind"] == "inverted_sign"
    r_spec = generate_task("arm3d_reach", seed=55, split="val", k_eval_seeds=2)
    r_base = evaluate_controller(reach_pair["base_code"], r_spec)
    r_bug = evaluate_controller(reach_pair["bug_code"], r_spec)
    assert r_base.valid and r_bug.valid
    assert r_base.mean_reward - r_bug.mean_reward >= 1.0

    peg_pair = bank["arm3d_peg_in_hole"][0]
    assert peg_pair["bug_kind"] == "inverted_z"
    p_spec = generate_task("arm3d_peg_in_hole", seed=55, split="val", difficulty="easy", k_eval_seeds=2)
    p_base = evaluate_controller(peg_pair["base_code"], p_spec)
    p_bug = evaluate_controller(peg_pair["bug_code"], p_spec)
    assert p_base.valid and p_bug.valid
    assert p_base.mean_reward - p_bug.mean_reward >= 1.0


def test_collect_vjepa_dataset_zero_leakage_and_paired_appearance_ctrl(tmp_path) -> None:
    """End-to-end Gate 0 check: zero code leakage, paired val_appearance_ctrl, contact-gated rim_snag, 4D actions."""
    col = _load_script("collect_vjepa_dataset")
    g1 = _load_script("train_vjepa_gate1")

    summary = col.collect_dataset(
        out_dir=tmp_path / "ds",
        episodes=10,
        cameras=["wrist_cam", "side_cam"],
        img_size=128,
        frame_stride=25,
        runs_root=tmp_path / "empty_runs",
        seed=42,
    )
    assert summary["dropped_episodes"] == 0
    manifest = [json.loads(line) for line in (tmp_path / "ds" / "manifest.jsonl").read_text().splitlines()]

    # Must pass strict zero-leakage split verification AND contain BOTH families in val_unseen_code!
    train_recs, val_recs, app_recs = g1.verify_zero_leakage_splits(manifest)
    assert len(train_recs) >= 4 and len(val_recs) >= 4
    assert len(app_recs) == len(val_recs)
    assert {r["family"] for r in val_recs} == {"arm3d_peg_in_hole", "arm3d_reach"}
    # Held-out bug kinds must NEVER appear in train
    train_bug_kinds = {r.get("bug_kind") for r in train_recs}
    assert "wrong_z_axis" not in train_bug_kinds and "hover_stall" not in train_bug_kinds

    # Every appearance_ctrl episode must be 1-to-1 paired with a held-out val episode with identical physics AND camera pose
    val_by_id = {int(r["episode_id"]): r for r in val_recs}
    for app in app_recs:
        src = val_by_id[int(app["source_episode_id"])]
        assert app["state_hash"] == src["state_hash"]
        assert app["code_sha256"] == src["code_sha256"]
        assert app["camera_jitter_seed"] == src["camera_jitter_seed"]
        d_src = np.load(tmp_path / "ds" / src["npz_file"])
        d_app = np.load(tmp_path / "ds" / app["npz_file"])
        assert float(np.mean(np.abs(d_src["frames_side_cam"].astype(float) - d_app["frames_side_cam"].astype(float)))) > 2.0

    # Verify normalized 4D macro_actions and contact-verified rim_snag
    for rec in manifest:
        d = np.load(tmp_path / "ds" / rec["npz_file"])
        T = d["frames_wrist_cam"].shape[0]
        assert d["frames_side_cam"].shape == (T, 128, 128, 3)
        assert d["macro_actions"].shape == (T - 1, 4)
        if T > 1:
            assert float(np.max(np.abs(d["macro_actions"][:, :3]))) <= 1.0001
            assert float(np.min(d["macro_actions"][:, 3])) > 0.0 and float(np.max(d["macro_actions"][:, 3])) <= 1.0001
        # rim_snag must never fire without real contact!
        snag_mask = d["rim_snag"] == 1
        if np.any(snag_mask):
            has_contact = (d["in_contact"][snag_mask] == 1) | (d["ee_force"][snag_mask, 2] > 0.5)
            assert bool(np.all(has_contact))


def test_vjepa_gate1_guards_metrics_and_leakage_detection() -> None:
    """Verify AUROC, calibrated surprise, quadrant-grid guard, and zero-leakage assertion enforcement."""
    g1 = _load_script("train_vjepa_gate1")

    assert g1.compute_auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert g1.compute_auroc(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert abs(g1.compute_auroc(np.array([0, 1]), np.array([0.5, 0.5])) - 0.5) < 1e-6

    z_prev = np.zeros((2, 5, 8), dtype=np.float32)
    z_hat = np.ones((2, 5, 8), dtype=np.float32) * 0.5
    _r_ok, cal_ok = g1.calibrated_surprise_score(z_hat + 0.02, z_hat, z_prev)
    _r_snag, cal_snag = g1.calibrated_surprise_score(z_prev + 0.02, z_hat, z_prev)
    assert cal_snag > 10.0 * cal_ok

    # Explicit grid guard MUST reject multi-tubelet flattened tensors (e.g. 4*256=1024 patches!)
    with pytest.raises(ValueError, match="Expected single-tubelet"):
        g1.pool_spatial_quadrants(np.zeros((1024, 8), dtype=np.float32), expected_grid=16)

    # Zero-leakage checker MUST raise on synthetic code leakage
    leaky = [
        {"episode_id": 0, "split": "train", "code_sha256": "abc", "task_seed": 1, "eval_seed": 1},
        {"episode_id": 1, "split": "val_unseen_code", "code_sha256": "abc", "task_seed": 2, "eval_seed": 2},
    ]
    with pytest.raises(AssertionError, match="CODE LEAKAGE"):
        g1.verify_zero_leakage_splits(leaky)

    # Zero-leakage checker MUST raise on appearance_ctrl leaking a train trajectory
    leaky_app = [
        {"episode_id": 0, "split": "train", "code_sha256": "aaa", "task_seed": 1, "eval_seed": 1},
        {"episode_id": 1, "split": "val_unseen_code", "code_sha256": "bbb", "task_seed": 2, "eval_seed": 2},
        {"episode_id": 2, "split": "val_appearance_ctrl", "code_sha256": "aaa", "task_seed": 1, "eval_seed": 1},
    ]
    with pytest.raises(AssertionError, match="APPEARANCE_CTRL LEAKAGE"):
        g1.verify_zero_leakage_splits(leaky_app)


def test_vjepa_batch_surprise_and_parallel_collection(tmp_path) -> None:
    """Verify vectorized calibrated_surprise_batch and multi-process collect_dataset(workers=2) (no torch required)."""
    col = _load_script("collect_vjepa_dataset")
    g1 = _load_script("train_vjepa_gate1")

    rng = np.random.default_rng(7)
    zr = rng.standard_normal((5, 2, 5, 8)).astype(np.float32)
    zh = rng.standard_normal((5, 2, 5, 8)).astype(np.float32)
    zp = rng.standard_normal((5, 2, 5, 8)).astype(np.float32)
    raw_b, cal_b = g1.calibrated_surprise_batch(zr, zh, zp)
    for i in range(5):
        raw_i, cal_i = g1.calibrated_surprise_score(zr[i], zh[i], zp[i])
        assert abs(float(raw_b[i]) - raw_i) < 1e-6
        assert abs(float(cal_b[i]) - cal_i) < 1e-6

    summary = col.collect_dataset(
        out_dir=tmp_path / "ds_par",
        episodes=10,
        cameras=["wrist_cam", "side_cam"],
        img_size=64,
        frame_stride=25,
        runs_root=tmp_path / "empty_runs",
        seed=123,
        workers=2,
    )
    assert summary["dropped_episodes"] == 0
    manifest = [json.loads(line) for line in (tmp_path / "ds_par" / "manifest.jsonl").read_text().splitlines()]
    train_recs, val_recs, app_recs = g1.verify_zero_leakage_splits(manifest)
    assert len(train_recs) >= 4 and len(val_recs) >= 4
    assert len(app_recs) == len(val_recs)


def test_vjepa_gate1_torch_vectorized_models(tmp_path) -> None:
    """Verify GPU quadrant pooling and vectorized Model 2A/2B end-to-end when PyTorch is installed (e.g. Colab)."""
    torch = pytest.importorskip("torch")

    col = _load_script("collect_vjepa_dataset")
    g1 = _load_script("train_vjepa_gate1")

    rng = np.random.default_rng(7)
    patches = rng.standard_normal((3, 16 * 16, 12)).astype(np.float32)
    gpu_pooled = g1._pool_quadrants_gpu(torch.from_numpy(patches), expected_grid=16).numpy()
    for b in range(3):
        ref = g1.pool_spatial_quadrants(patches[b], expected_grid=16)
        assert np.allclose(gpu_pooled[b], ref, atol=1e-5)
    with pytest.raises(ValueError, match="Expected single-tubelet"):
        g1._pool_quadrants_gpu(torch.zeros((2, 1024, 8)), expected_grid=16)

    col.collect_dataset(
        out_dir=tmp_path / "ds_torch",
        episodes=10,
        cameras=["wrist_cam", "side_cam"],
        img_size=64,
        frame_stride=25,
        runs_root=tmp_path / "empty_runs",
        seed=123,
        workers=2,
    )
    manifest = [json.loads(line) for line in (tmp_path / "ds_torch" / "manifest.jsonl").read_text().splitlines()]
    train_recs, val_recs, app_recs = g1.verify_zero_leakage_splits(manifest)

    d_vis, d_llm = 16, 12
    vision_latents = {}
    pixel_diffs = {}
    ep_scalars = {}
    code_embs = {}
    for rec in manifest:
        ep_id = int(rec["episode_id"])
        with np.load(tmp_path / "ds_torch" / rec["npz_file"]) as arr:
            T = arr["frames_wrist_cam"].shape[0]
            ep_scalars[ep_id] = {
                "macro_actions": arr["macro_actions"].astype(np.float32),
                "in_contact": arr["in_contact"].astype(np.int8),
                "rim_snag": arr["rim_snag"].astype(np.int8),
            }
        vision_latents[ep_id] = rng.standard_normal((T, 2, 5, d_vis)).astype(np.float16)
        pixel_diffs[ep_id] = np.abs(rng.standard_normal((max(0, T - 1), 2))).astype(np.float32)
        h = str(rec["code_sha256"])
        if h not in code_embs:
            code_embs[h] = rng.standard_normal((9, d_llm)).astype(np.float16)

    res_2a = g1.train_and_eval_model_2a(
        train_recs=train_recs,
        val_recs=val_recs,
        vision_latents=vision_latents,
        code_embs=code_embs,
        d_vis=d_vis,
        d_llm=d_llm,
        device="cpu",
        epochs=2,
    )
    assert res_2a["gate1_2a_verdict"] in ("GO", "NO-GO")
    assert "random_code_sanity_auroc" in res_2a

    res_2b = g1.train_and_eval_model_2b(
        dataset_dir=tmp_path / "ds_torch",
        train_recs=train_recs,
        val_recs=val_recs,
        app_recs=app_recs,
        vision_latents=vision_latents,
        pixel_diffs=pixel_diffs,
        d_vis=d_vis,
        device="cpu",
        epochs=2,
        ep_scalars=ep_scalars,
    )
    assert res_2b["gate1_2b_verdict"] in ("GO", "NO-GO")
    assert "val_cam_canonical_auroc" in res_2b
    assert "val_cam_jittered_auroc" in res_2b
