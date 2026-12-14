"""Unit tests for Gate B1 MuJoCo intercept-push simulator, camera signs, determinism, and bounds."""

from __future__ import annotations

import numpy as np

from embodied_rl.b1.dataset import compute_analytical_no_history_bound, extract_rgb_tracker_features
from embodied_rl.sim.intercept import (
    ACTION_OFFSETS_MM,
    DecisionState,
    InterceptSim,
    ShapeSpec,
)


def _orange_centroid_row_col(frame: np.ndarray) -> tuple[float, float]:
    r = frame[:, :, 0].astype(np.int16)
    g = frame[:, :, 1].astype(np.int16)
    b = frame[:, :, 2].astype(np.int16)
    mask = (r > 150) & ((r - b) > 80) & ((r - g) > 25)
    ys, xs = np.nonzero(mask)
    assert xs.size > 20, "Expected visible orange object in overhead RGB frame"
    return float(ys.mean()), float(xs.mean())


def test_b1_camera_orientation_and_image_direction_signs() -> None:
    """Verify +Y world maps to UP in image (smaller row) and +X maps to RIGHT (larger col)."""
    shape = ShapeSpec(name="id_block", kind="box", length_m=0.076, width_m=0.042)
    with InterceptSim(shape, img_size=128, enable_renderer=True) as sim:
        st_up = DecisionState(0.0, 0.0, 0.0, 0.0, +0.25, 0.0, 0.5, "id_block")
        clip_up, _ = sim.generate_history_clip(st_up, render=True)
        assert clip_up is not None
        r0, c0 = _orange_centroid_row_col(clip_up[0])
        r_end, c_end = _orange_centroid_row_col(clip_up[-1])
        # Moving in +Y must move UP in image (row index decreases!)
        assert r_end < r0 - 3.0
        assert abs(c_end - c0) < 2.0

        # Moving in -Y must move DOWN in image (row index increases!)
        st_dn = DecisionState(0.0, 0.0, 0.0, 0.0, -0.25, 0.0, 0.5, "id_block")
        clip_dn, _ = sim.generate_history_clip(st_dn, render=True)
        assert clip_dn is not None
        r0_dn, _ = _orange_centroid_row_col(clip_dn[0])
        r_end_dn, _ = _orange_centroid_row_col(clip_dn[-1])
        assert r_end_dn > r0_dn + 3.0


def test_b1_paired_histories_byte_identical_t0_and_exact_arrival() -> None:
    """Paired (+vy, -vy) and (+omega, -omega) clips must be byte-identical at t=0 and distinct earlier."""
    shape = ShapeSpec(name="id_block", kind="box", length_m=0.076, width_m=0.042)
    with InterceptSim(shape, img_size=128, enable_renderer=True) as sim:
        # Lateral velocity pair
        st_pos = DecisionState(0.0, 0.015, 0.45, 0.0, +0.24, 1.1, 0.85, "id_block")
        st_neg = DecisionState(0.0, 0.015, 0.45, 0.0, -0.24, 1.1, 0.85, "id_block")
        clip_pos, d_pos = sim.generate_history_clip(st_pos, render=True)
        clip_neg, d_neg = sim.generate_history_clip(st_neg, render=True)
        assert clip_pos is not None and clip_neg is not None
        assert d_pos["pose_err"] < 1e-4 and d_neg["pose_err"] < 1e-4
        assert d_pos["history_contacts"] == 0 and d_neg["history_contacts"] == 0
        assert np.array_equal(clip_pos[-1], clip_neg[-1]), "Final t=0 RGB must be byte-for-byte identical!"
        assert not np.array_equal(clip_pos[0], clip_neg[0]), "Initial t=-280ms RGB must differ!"

        # Rotation diagnostic pair
        st_rp = DecisionState(0.0, -0.010, -0.3, 0.0, 0.18, +1.5, 0.6, "id_block")
        st_rn = DecisionState(0.0, -0.010, -0.3, 0.0, 0.18, -1.5, 0.6, "id_block")
        clip_rp, _ = sim.generate_history_clip(st_rp, render=True)
        clip_rn, _ = sim.generate_history_clip(st_rn, render=True)
        assert clip_rp is not None and clip_rn is not None
        assert np.array_equal(clip_rp[-1], clip_rn[-1])
        assert not np.array_equal(clip_rp[0], clip_rn[0])

        # Pure-RGB tracker must distinguish +vy vs -vy from clip features
        f_pos = extract_rgb_tracker_features(clip_pos)
        f_neg = extract_rgb_tracker_features(clip_neg)
        assert f_pos[3] < 0.0 and f_neg[3] > 0.0  # vy_short in image row coordinates has opposite sign


def test_b1_action_order_invariance_and_goal_swap_same_rgb() -> None:
    """Simulating all 49 actions in reverse order must yield exact identical outcomes; goal swap changes winners."""
    shape = ShapeSpec(name="id_block", kind="box", length_m=0.076, width_m=0.042)
    st = DecisionState(0.0, 0.005, 0.25, 0.0, +0.20, 0.0, 0.70, "id_block")
    with InterceptSim(shape, enable_renderer=False) as sim:
        fwd = sim.simulate_all_actions(st, offsets_mm=ACTION_OFFSETS_MM)
        rev = sim.simulate_all_actions(st, offsets_mm=tuple(reversed(ACTION_OFFSETS_MM)))
        rev.reverse()
        assert fwd == rev

        upper_wins = {o.offset_mm for o in fwd if o.success_by_goal[0]}
        lower_wins = {o.offset_mm for o in fwd if o.success_by_goal[1]}
        assert len(upper_wins) > 0 and len(lower_wins) > 0
        # Goal swap must require different actions on the exact same trajectory/RGB
        assert upper_wins != lower_wins


def test_b1_edge_cases_no_crossing_and_disk_control() -> None:
    """Verify miss action has crossed=False and disk control shape simulates & renders cleanly."""
    disk = ShapeSpec(name="disk_control", kind="disk", radius_m=0.030)
    st = DecisionState(0.0, 0.0, 0.0, 0.0, +0.22, 0.0, 0.6, "disk_control")
    with InterceptSim(disk, img_size=128, enable_renderer=True) as sim:
        clip, _ = sim.generate_history_clip(st, render=True)
        assert clip is not None and clip.shape == (8, 128, 128, 3)
        # Extreme negative offset when block moves upward misses the disk completely -> no crossing
        miss, _ = sim.simulate_action(st, -144)
        assert not miss.crossed and miss.cross_time_ms is None
        assert miss.success_by_goal == (False, False)


def test_b1_analytical_no_history_bound_known_cases() -> None:
    """Verify analytical no-history upper bound on synthetic pairs with exact bounds 0.0, 0.5, and 1.0."""
    # Pair 0: unsolvable -> bound 0.0; Pair 1: disjoint -> bound 0.5; Pair 2: shared winning action -> bound 1.0
    recs = [
        {"root_id": "r0", "variant": "pos", "action_success": [[False, False], [False, False]]},
        {"root_id": "r0", "variant": "neg", "action_success": [[False, False], [False, False]]},
        {"root_id": "r1", "variant": "pos", "action_success": [[True, False], [False, True]]},
        {"root_id": "r1", "variant": "neg", "action_success": [[False, True], [True, False]]},
        {"root_id": "r2", "variant": "pos", "action_success": [[True, False], [True, True]]},
        {"root_id": "r2", "variant": "neg", "action_success": [[True, False], [False, True]]},
    ]
    b_unsolv = compute_analytical_no_history_bound(recs[:2], n_goals=2)
    b_disj = compute_analytical_no_history_bound(recs[2:4], n_goals=2)
    b_shared = compute_analytical_no_history_bound(recs[4:6], n_goals=2)
    b_all = compute_analytical_no_history_bound(recs, n_goals=2)

    assert b_unsolv["overall_no_history_upper_bound"] == 0.0
    assert b_disj["overall_no_history_upper_bound"] == 0.5
    assert b_disj["disjoint_solvable_pairs_by_goal"] == [1.0, 1.0]
    assert b_shared["overall_no_history_upper_bound"] == 1.0
    assert b_shared["disjoint_solvable_pairs_by_goal"] == [0.0, 0.0]
    assert abs(b_all["overall_no_history_upper_bound"] - 0.5) < 1e-6
