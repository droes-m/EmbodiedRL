"""Checks for the Gate B3 visual gate, without V-JEPA."""

from __future__ import annotations

import numpy as np
import pytest

from embodied_rl.b3.scenes import load_b3_config, zone_pixel
from embodied_rl.b3.visual_gate import (
    GRID,
    LIMITS,
    N_TIME,
    PATCH,
    STRIP_COLUMNS,
    TOKEN_SETS,
    failed_limits,
    patch_colors,
    reduce_tokens,
    score,
    shares_a_cell,
    token_positions,
    train_probe,
)

CFG = load_b3_config("configs/gate_b3.yaml")


def test_token_sets_have_the_sizes_from_the_design() -> None:
    parts = token_positions()
    sizes = {name: sum(len(parts[p]) for p in names) for name, names in TOKEN_SETS.items()}
    assert sizes == {"grid_6x6": 144, "plus_strip_12x3": 180, "plus_strip_24x3": 216, "plus_last_12x12": 288}


def test_tokens_keep_their_place_and_only_the_last_time_step_is_refined() -> None:
    time, row, column = np.meshgrid(np.arange(N_TIME), np.arange(GRID), np.arange(GRID), indexing="ij")
    parts = reduce_tokens(np.stack([time, row, column], axis=-1).reshape(1, -1, 3).astype(float))
    assert parts["pooled"][0, 0].tolist() == [0, 1.5, 1.5] and parts["pooled"][0, -1].tolist() == [3, 21.5, 21.5]
    assert parts["last_12"][0, 1].tolist() == [3, 0.5, 2.5]
    assert parts["strip_12"][0, 3].tolist() == [3, 2.5, 18]
    assert parts["strip_24"][0, 4].tolist() == [3, 1, 19]


def test_the_strip_always_contains_the_zones() -> None:
    _, column = zone_pixel(CFG, 0.0)
    half_zone_pixels = 15
    assert STRIP_COLUMNS[0] * PATCH <= column - half_zone_pixels
    assert column + half_zone_pixels < (STRIP_COLUMNS[-1] + 1) * PATCH


def test_patch_colors_follow_the_image() -> None:
    frame = np.zeros((GRID * PATCH, GRID * PATCH, 3), dtype=np.uint8)
    frame[5 * PATCH : 6 * PATCH, 19 * PATCH : 20 * PATCH] = [255, 0, 0]
    colors = patch_colors(frame)
    assert colors.shape == (72, 3)
    assert colors[5 * 3 + 1].tolist() == [1, 0, 0] and colors.sum() == 1


def test_shared_cells_use_the_pixel_rows_of_the_camera() -> None:
    # A cell is 64 pixels high. The centres lie on pixel rows 248, 185, 143 and 262, 195, 122.
    centers = np.array([[-80.0, 10.0, 70.0], [-100.0, -5.0, 100.0]])
    assert shares_a_cell(centers, lambda c: zone_pixel(CFG, c)[0]).tolist() == [True, False]


def test_scores_and_limits() -> None:
    labels = {"colors": np.array([[0, 1, 2]] * 4), "centers_mm": np.zeros((4, 3)), "motion": np.array([0, 1, 0, 1])}
    predicted = {
        "colors": np.array([[0, 1, 2], [0, 1, 2], [0, 2, 1], [0, 1, 2]]),
        "centers_mm": np.full((4, 3), 4.0),
        "motion": np.array([0, 1, 0, 1]),
    }
    scores = score(predicted, labels, np.array([False, False, True, True]))
    assert scores["color_order"] == 0.75 and scores["color_order_shared_cell"] == 0.5
    assert scores["center_mean_error_mm"] == 4.0 and scores["motion"] == 1.0
    assert failed_limits(scores) == ["color_order", "color_order_shared_cell"]
    assert failed_limits({**LIMITS, "center_p95_error_mm": 16.1}) == ["center_p95_error_mm"]


def test_probe_learns_zones_from_pixels_and_motion_only_when_it_is_visible() -> None:
    """Synthetic strips: the probe must read the zones, and must stay at chance for a motion that is not shown."""
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    palette = np.eye(3)

    def make(n: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        tokens = np.ones((n, GRID, 3, 3), dtype=np.float32)
        colors = np.array([rng.permutation(3) for _ in range(n)])
        rows = np.sort(rng.permuted(np.tile(np.arange(2, 22, 2), (n, 1)), axis=1)[:, :3], axis=1)[:, ::-1]
        for i in range(n):
            tokens[i, rows[i]] = palette[colors[i]][:, None]
        centers = (11.5 - rows) * 23.0
        return tokens.reshape(n, -1, 3), {"colors": colors, "centers_mm": centers, "motion": rng.integers(0, 2, n)}

    train_tokens, train_labels = make(1024)
    val_tokens, val_labels = make(400)
    predict = train_probe(
        train_tokens,
        token_positions()["strip_24"],
        train_labels,
        n_colors=3,
        center_scale_mm=230.0,
        seed=0,
        epochs=30,
        device="cpu",
    )
    scores = score(predict(val_tokens), val_labels, np.ones(400, dtype=bool))
    assert scores["color_order"] > 0.9
    assert 0.4 < scores["motion"] < 0.6
