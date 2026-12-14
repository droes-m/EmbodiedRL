"""Tests for V-JEPA 2.1 Level-2 prerequisites: close-up cameras, counterfactual pairs, and dataset schema."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import mujoco
import numpy as np

from embodied_rl.eval.evaluator import evaluate_controller
from embodied_rl.eval.reference_controllers import REFERENCE_ARM3D_PEG_CODE, REFERENCE_ARM3D_REACH_CODE
from embodied_rl.sim.envs import make_env
from embodied_rl.tasks.generator import generate_task
from embodied_rl.tracking.render import OffscreenMuJoCoRenderer


def _load_collector_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "collect_vjepa_dataset.py"
    spec = importlib.util.spec_from_file_location("collect_vjepa_dataset", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_arm3d_multicamera_setup_and_256_rendering() -> None:
    """Verify socket_closeup and wrist_cam exist on both 3D envs and render distinct 256x256 RGB frames."""
    for family in ("arm3d_reach", "arm3d_peg_in_hole"):
        spec = generate_task(family, seed=101, split="val", k_eval_seeds=1)
        env = make_env(spec)
        env.reset(202)
        for cam in ("iso", "socket_closeup", "wrist_cam"):
            cam_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
            assert cam_id >= 0, f"Missing camera '{cam}' in {family}"

        renderer = OffscreenMuJoCoRenderer(env.model, width=256, height=256, camera="iso")
        try:
            img_iso = renderer.render(env.data, camera="iso")
            img_close = renderer.render(env.data, camera="socket_closeup")
            img_wrist = renderer.render(env.data, camera="wrist_cam")
        finally:
            renderer.close()

        assert img_iso.shape == (256, 256, 3) and img_iso.dtype == np.uint8
        assert img_close.shape == (256, 256, 3) and img_close.dtype == np.uint8
        assert img_wrist.shape == (256, 256, 3) and img_wrist.dtype == np.uint8
        # Distinct viewpoints must produce genuinely different images (not blank or duplicate)
        assert float(np.mean(np.abs(img_iso.astype(float) - img_close.astype(float)))) > 8.0
        assert float(np.mean(np.abs(img_close.astype(float) - img_wrist.astype(float)))) > 8.0


def test_counterfactual_variants_produce_distinct_physical_outcomes() -> None:
    """Surgical 1-line counterfactual bugs must remain valid Python while diverging physically from base."""
    mod = _load_collector_module()
    variants = mod.build_counterfactual_variants()

    # arm3d_reach: reference solves, inverted-sign counterfactual fails completely
    reach_spec = generate_task("arm3d_reach", seed=55, split="val", k_eval_seeds=2)
    ref_r = evaluate_controller(REFERENCE_ARM3D_REACH_CODE, reach_spec)
    inv_code = dict((name, code) for name, _k, code in variants["arm3d_reach"])["reach_cf_inverted_sign"]
    inv_r = evaluate_controller(inv_code, reach_spec)
    assert ref_r.valid and inv_r.valid
    assert ref_r.mean_reward - inv_r.mean_reward >= 1.0

    # arm3d_peg_in_hole: reference solves, inverted-z counterfactual flies upward and fails
    peg_spec = generate_task("arm3d_peg_in_hole", seed=55, split="val", difficulty="easy", k_eval_seeds=2)
    ref_p = evaluate_controller(REFERENCE_ARM3D_PEG_CODE, peg_spec)
    inv_p_code = dict((name, code) for name, _k, code in variants["arm3d_peg_in_hole"])["peg_cf_inverted_z"]
    inv_p = evaluate_controller(inv_p_code, peg_spec)
    assert ref_p.valid and inv_p.valid
    assert ref_p.mean_reward - inv_p.mean_reward >= 1.0


def test_collect_vjepa_dataset_dry_run_end_to_end(tmp_path) -> None:
    """End-to-end Gate 0 check: collects counterfactual + appearance-control multi-camera `.npz` episodes."""
    mod = _load_collector_module()
    summary = mod.collect_dataset(
        out_dir=tmp_path / "ds",
        episodes=4,
        cameras=["socket_closeup", "iso"],
        img_size=128,
        frame_stride=25,
        runs_root=tmp_path / "empty_runs",
        appearance_ctrl_frac=0.25,
        seed=42,
    )
    assert summary["saved_episodes"] == 5  # 4 main (2 counterfactual pairs) + 1 appearance_ctrl
    manifest = [json.loads(line) for line in (tmp_path / "ds" / "manifest.jsonl").read_text().splitlines()]
    assert len(manifest) == 5
    regimes = {m["regime"] for m in manifest}
    assert {"counterfactual_base", "counterfactual_bug", "appearance_ctrl"} <= regimes

    # Verify .npz tensor alignment: len(macro_actions) == T - 1
    first = manifest[0]
    data = np.load(tmp_path / "ds" / first["npz_file"])
    T = data["frames_socket_closeup"].shape[0]
    assert T >= 2
    assert data["frames_socket_closeup"].shape == (T, 128, 128, 3)
    assert data["frames_iso"].shape == (T, 128, 128, 3)
    assert data["macro_actions"].shape == (T - 1, 3)
    assert data["ee_pos"].shape == (T, 3)
    assert data["in_contact"].shape == (T,)
    assert data["rim_snag"].shape == (T,)

    # Verify appearance_ctrl preserved exact physics state_hash despite randomized lighting
    base_ep = manifest[0]
    app_ep = [m for m in manifest if m["regime"] == "appearance_ctrl"][0]
    assert app_ep["state_hash"] == base_ep["state_hash"]
    app_data = np.load(tmp_path / "ds" / app_ep["npz_file"])
    assert float(np.mean(np.abs(data["frames_iso"].astype(float) - app_data["frames_iso"].astype(float)))) > 2.0
