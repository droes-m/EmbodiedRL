"""Checks for the Gate B3 task prototype (no simulation, no torch)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("prototype_b3_task", Path("scripts/prototype_b3_task.py"))
proto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proto)


def _linear_crossings(n_roots: int) -> np.ndarray:
    """Every action crosses 2 mm further per mm of pusher offset, shifted by the motion direction."""
    line = 2.0 * proto.OFFSETS_MM
    return np.stack([np.stack([line - 20.0, line + 20.0])] * n_roots)


def _exact_motor(states: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Hits every chosen zone under `_linear_crossings`. `states[:, 0]` holds the shift of the motion direction."""
    return np.abs(2.0 * proto.OFFSETS_MM + states[:, :1] - centers[:, None]).argmin(axis=1)


def _relation_scenes(n_roots: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    crossings = _linear_crossings(n_roots)
    _, layouts, reachable = proto.sample_layouts(crossings, seed=4, min_reachable=3)
    assert reachable.all()
    states = np.zeros((n_roots, 2, 5))
    states[:, :, 0] = [-20.0, 20.0]
    return states, crossings, layouts


def test_split_evenly_keeps_every_root() -> None:
    assert proto.split_evenly(1203, 8) == [151, 151, 151, 150, 150, 150, 150, 150]


def test_layouts_keep_a_gap_and_mark_zones_reachable_in_both_clips() -> None:
    crossings = _linear_crossings(50)
    crossings[:, 0, proto.OFFSETS_MM > 30] = np.nan  # the first clip cannot reach the highest zones
    _, layouts, reachable = proto.sample_layouts(crossings, seed=1, min_reachable=2)
    assert np.diff(layouts, axis=1).min() >= 2 * proto.ZONE_HALF_WIDTH_MM + proto.ZONE_MIN_GAP_MM
    assert (reachable.sum(axis=1) >= 2).all() and not reachable.all()
    for root, place in zip(*np.nonzero(reachable), strict=True):
        assert proto.in_zone(crossings[root], layouts[root, place]).any(axis=1).all()


def test_scores_separate_goal_choice_from_precision() -> None:
    rows = {
        "crossings": np.tile(2.0 * proto.OFFSETS_MM, (3, 1)),
        "layout": np.tile([-60.0, 0.0, 60.0], (3, 1)),
        "center": np.array([60.0, 60.0, 60.0]),
        "place": np.array([2, 2, 2]),
    }
    hit, imprecise, wrong_zone = (int(np.flatnonzero(proto.OFFSETS_MM == mm)[0]) for mm in (30, 18, 0))
    assert proto.score_actions(np.array([hit] * 3), rows) == {"success": 1.0, "goal_choice": 1.0}
    assert proto.score_actions(np.array([imprecise] * 3), rows) == {"success": 0.0, "goal_choice": 1.0}
    assert proto.score_actions(np.array([wrong_zone] * 3), rows) == {"success": 0.0, "goal_choice": 0.0}


def test_rows_pair_both_clips_and_colours_carry_no_place_information() -> None:
    crossings = _linear_crossings(6000)
    _, layouts, askable = proto.sample_layouts(crossings, seed=2, min_reachable=2)
    colors = proto.assign_colors(6000, seed=3)
    assert all(len(set(row)) == 3 for row in colors.tolist())
    rows = proto.build_rows(np.zeros((6000, 2, 5)), crossings, layouts, askable, colors)
    assert len(rows["root"]) == 2 * askable.sum()
    assert (rows["variant"][::2] == 0).all() and (rows["variant"][1::2] == 1).all()
    assert (rows["color"] == colors[rows["root"], rows["place"]]).all()
    for color in range(len(proto.COLORS)):
        assert abs(rows["center"][rows["color"] == color].mean() - rows["center"].mean()) < 5.0


def test_only_full_understanding_passes_a_quartet() -> None:
    states, crossings, layouts = _relation_scenes(60)
    scores = proto.measure_quartets(states, crossings, layouts, layouts, _exact_motor)
    assert scores["right_zone_with_learned_push"]["quartet_success"] == 1.0
    for shortcut in ("ignores_direction", "ignores_named_zone", "ignores_instruction"):
        assert scores[shortcut]["quartet_success"] == 0.0
    # A direction pair alone is not enough: it does not notice that the named zone is ignored.
    assert scores["ignores_named_zone"]["direction_pair_success"] == 1.0
    assert scores["ignores_direction"]["right_zone"] == 0.75


def test_direction_word_is_almost_redundant_when_one_outer_zone_is_unreachable() -> None:
    layouts = np.array([[-100.0, -20.0, 40.0]])  # bottom unreachable, so "top" is the only outer answer
    crossings = _linear_crossings(1)
    states = np.zeros((1, 2, 5))
    states[:, :, 0] = [-20.0, 20.0]
    askable = np.array([[False, True, True]])
    result = proto.measure_relations_in_distractor_scenes(states, crossings, layouts, askable, _exact_motor)
    assert result == {"right_zone_without_direction_word": 1.0, "success_without_direction_word": 1.0}


def test_split_prototype_never_trains_held_out_combinations() -> None:
    pytest.importorskip("torch")
    import sys

    sys.modules["prototype_b3_task"] = proto
    split_spec = importlib.util.spec_from_file_location("prototype_b3_split", Path("scripts/prototype_b3_split.py"))
    split = importlib.util.module_from_spec(split_spec)
    split_spec.loader.exec_module(split)
    relations = split.all_questions(6)["relation"]
    assert len(relations) == 120 * 4
    above_first = (tuple([1, 0, 2]), 0, 3, 1, 2)  # colour 0 in the middle, "above": the answer is the top zone
    assert above_first in relations
    assert split.is_held_out(above_first, split.HELD_OUT["one_direction_of_two_colors"])
    below_first = (tuple([1, 0, 2]), 0, 3, 0, 0)
    assert below_first in relations
    assert not split.is_held_out(below_first, split.HELD_OUT["one_direction_of_two_colors"])
    assert split.is_held_out(below_first, split.HELD_OUT["both_directions_of_one_color"])
