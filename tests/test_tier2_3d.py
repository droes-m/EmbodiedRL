"""Tier 2 verification tests: 4-DoF 3D Arm (arm3d_reach & arm3d_peg_in_hole) + headless 3D GIF rendering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from embodied_rl.eval.evaluator import evaluate_controller
from embodied_rl.eval.reference_controllers import (
    CRASH_CONTROLLER_CODE,
    NAIVE_ARM3D_PEG_CODE,
    PARTIAL_ARM3D_REACH_CODE,
    RANDOM_3D_CONTROLLER_CODE,
    REFERENCE_ARM3D_PEG_CODE,
    REFERENCE_ARM3D_REACH_CODE,
)
from embodied_rl.sim import make_env
from embodied_rl.tasks import generate_task
from embodied_rl.tracking import record_and_render_gif


def test_arm3d_determinism() -> None:
    for family in ("arm3d_reach", "arm3d_peg_in_hole"):
        spec = generate_task(family, seed=77, k_eval_seeds=2)
        code = REFERENCE_ARM3D_REACH_CODE if family == "arm3d_reach" else REFERENCE_ARM3D_PEG_CODE
        r1 = evaluate_controller(code, spec)
        r2 = evaluate_controller(code, spec)
        assert r1.valid and r2.valid
        assert r1.mean_reward == r2.mean_reward
        assert [e.final_state_hash for e in r1.episodes] == [e.final_state_hash for e in r2.episodes]


def test_arm3d_reach_reward_ordering() -> None:
    spec = generate_task("arm3d_reach", seed=101, k_eval_seeds=4)
    ref = evaluate_controller(REFERENCE_ARM3D_REACH_CODE, spec, reward_mode="shaped")
    partial = evaluate_controller(PARTIAL_ARM3D_REACH_CODE, spec, reward_mode="shaped")
    rand = evaluate_controller(RANDOM_3D_CONTROLLER_CODE, spec, reward_mode="shaped")
    crash = evaluate_controller(CRASH_CONTROLLER_CODE, spec, reward_mode="shaped")

    assert ref.valid and ref.success_rate == 1.0, f"Reference reach failed: {ref}"
    assert partial.valid and partial.success_rate == 0.0
    assert rand.valid and rand.success_rate == 0.0
    assert not crash.valid and crash.mean_reward == -1.0
    assert ref.mean_reward > partial.mean_reward > rand.mean_reward > crash.mean_reward

    # Binary AlphaNIST reward check
    ref_bin = evaluate_controller(REFERENCE_ARM3D_REACH_CODE, spec, reward_mode="binary")
    partial_bin = evaluate_controller(PARTIAL_ARM3D_REACH_CODE, spec, reward_mode="binary")
    assert ref_bin.mean_reward == 1.0
    assert partial_bin.mean_reward == 0.0


def test_arm3d_peg_in_hole_tactile_contact_and_ordering() -> None:
    spec = generate_task("arm3d_peg_in_hole", seed=202, k_eval_seeds=5)

    # 1. Verify real physical contact force when naive controller descends onto socket rim
    env = make_env(spec)
    obs, task_info = env.reset(spec.eval_seeds[0])
    peak_fz = 0.0
    min_z = 1.0
    est = task_info["hole_pos_est"]
    for _ in range(100):
        ee = obs["ee_pos"]
        vel = obs["ee_vel"]
        u = np.clip([16.0 * (est[0] - ee[0]) - 0.4 * vel[0], 16.0 * (est[1] - ee[1]) - 0.4 * vel[1], -0.8], -1.0, 1.0)
        obs, done, _ = env.step(u)
        peak_fz = max(peak_fz, float(obs["ee_force"][2]))
        min_z = min(min_z, float(obs["ee_pos"][2]))
        if done:
            break
    assert peak_fz > 2.0, f"Expected real upward rim contact force >2N, got {peak_fz:.2f}N (min_z={min_z:.4f})"

    # 2. Verify tactile reference controller solves high fraction while naive jams on rim
    ref = evaluate_controller(REFERENCE_ARM3D_PEG_CODE, spec, reward_mode="shaped")
    naive = evaluate_controller(NAIVE_ARM3D_PEG_CODE, spec, reward_mode="shaped")
    rand = evaluate_controller(RANDOM_3D_CONTROLLER_CODE, spec, reward_mode="shaped")
    crash = evaluate_controller(CRASH_CONTROLLER_CODE, spec, reward_mode="shaped")

    assert ref.valid and ref.success_rate >= 0.8, f"Tactile peg ref too weak: {ref}"
    assert naive.valid and naive.success_rate < ref.success_rate, f"Naive should jam on rim: {naive}"
    assert ref.mean_reward > naive.mean_reward > rand.mean_reward > crash.mean_reward

    # Binary AlphaNIST reward check
    ref_bin = evaluate_controller(REFERENCE_ARM3D_PEG_CODE, spec, reward_mode="binary")
    naive_bin = evaluate_controller(NAIVE_ARM3D_PEG_CODE, spec, reward_mode="binary")
    assert ref_bin.mean_reward >= 0.8
    assert ref_bin.mean_reward > naive_bin.mean_reward


def test_arm3d_headless_3d_gif_render(tmp_path: Path) -> None:
    spec = generate_task("arm3d_peg_in_hole", seed=202, k_eval_seeds=1)
    out_gif = tmp_path / "peg_3d.gif"
    res = record_and_render_gif(
        REFERENCE_ARM3D_PEG_CODE,
        spec,
        spec.eval_seeds[0],
        out_gif,
        title="t2_peg",
        frame_stride=6,
    )
    assert res["valid"] and res["gif"] == "peg_3d.gif"
    assert out_gif.exists() and out_gif.stat().st_size > 2000
    assert res["render_backend"] in ("mujoco_renderer", "macos_cgl_offline")

    with Image.open(out_gif) as im:
        assert getattr(im, "n_frames", 1) >= 4
        arr = np.asarray(im.convert("RGB"))
        # Verify frame is genuinely rendered (non-uniform / non-black)
        assert float(arr.std()) > 10.0
