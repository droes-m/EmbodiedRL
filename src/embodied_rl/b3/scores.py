"""Gate B3 scoring: from a push in mm to success per question, per group of questions and per comparison.

One kind of group is not enough to show that a policy listens (docs/GATE_B3_ONTWERP.md, section 13):
  - quartet: one colour named in every place. Fails without the direction word, but a policy that always starts from the
    colour that is neither green nor purple completes every known quartet.
  - color_and_motion: two named colours with the same direction word, for both motions. Fails without the colour word and
    without the motion.
  - same_clip: all four relation questions about one clip.
  - both_motions: one question for both motions.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any

import numpy as np

from embodied_rl.b2.evaluate import snap_offset_mm_to_grid
from embodied_rl.b3.dataset import winning_actions
from embodied_rl.b3.questions import MIDDLE, PLACES, QUARTET
from embodied_rl.b3.scenes import MOTIONS, action_offsets_mm, in_zone

BOOTSTRAP_SEED = 20261216
GROUPS = ("quartets_new", "quartets_known", "color_and_motion", "same_clip", "both_motions")
# How many of each group every relation scene of a `full_quartets` split has.
GROUPS_PER_SCENE = {"quartets_new": 4, "quartets_known": 2, "color_and_motion": 2, "same_clip": 6, "both_motions": 12}


@dataclass(frozen=True)
class Item:
    """One question about one clip."""

    scene: dict[str, Any]
    arrangement: int
    motion: str
    history_id: str
    question: dict[str, Any]


def make_items(scenes: list[dict[str, Any]], *, kinds: tuple[str, ...] = ("color", "place", "relation")) -> list[Item]:
    return [
        Item(scene, number, motion, arrangement["history_ids"][motion], question)
        for scene in scenes
        for number, arrangement in enumerate(scene["arrangements"])
        for motion in MOTIONS
        for question in arrangement["questions"]
        if question["kind"] in kinds
    ]


def first_scenes(scenes: list[dict[str, Any]], kind: str, count: int) -> list[dict[str, Any]]:
    """The scenes are independent draws, so the first ones are a random sample."""
    found = [scene for scene in scenes if scene["kind"] == kind][:count]
    if len(found) < count:
        raise ValueError(f"Asked for {count} {kind} scenes, but there are only {len(found)}.")
    return found


def score_items(cfg: dict[str, Any], items: list[Item], offsets_mm: np.ndarray) -> list[dict[str, Any]]:
    """One record per item. `right_zone` asks only which zone centre is nearest: understanding without precision."""
    grid = action_offsets_mm(cfg)
    records = []
    for item, offset in zip(items, offsets_mm.tolist(), strict=True):
        action, push_mm = snap_offset_mm_to_grid(offset, grid)
        crossing = item.scene["crossings_mm"][item.motion][action]
        answer = item.question["answer"]
        nearest, zone_hit, distance = None, None, None
        if crossing is not None:  # None: the block never reaches the line.
            distances = np.abs(np.array(item.scene["zone_centers_mm"]) - crossing)
            nearest = int(distances.argmin())
            zone_hit = nearest if distances[nearest] <= cfg["zones"]["half_width_mm"] else None
            distance = float(distances[answer])
        records.append(
            {
                "scene_id": item.scene["scene_id"],
                "arrangement": item.arrangement,
                "history_id": item.history_id,
                "motion": item.motion,
                **item.question,
                "offset_mm": offset,
                "push_mm": push_mm,
                "crossing_mm": crossing,
                "zone_hit": zone_hit,
                "success": zone_hit == answer,
                "right_zone": nearest == answer,
                "distance_mm": distance,
            }
        )
    return records


# --- Groups of questions that must all succeed ----------------------------------------------------------------------


def _collect(records: list[dict[str, Any]], key: Callable[[dict[str, Any]], Hashable]) -> dict[Any, list[dict[str, Any]]]:
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[key(record)].append(record)
    return groups


def _rows(groups: dict[Any, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    return [
        {
            "scene_id": group[0]["scene_id"],
            "group": key,
            "success": all(r["success"] for r in group),
            "right_zone": all(r["right_zone"] for r in group),
        }
        for key, group in groups.items()
    ]


def _is_full_quartet(group: list[dict[str, Any]]) -> bool:
    """Each of the four different questions exactly once. Direction and answer together give the named place."""
    asked = [(r["direction"], r["answer"]) for r in group]
    if len(set(asked)) < len(asked):
        raise ValueError(f"The same relation question is scored twice: {group[0]['scene_id']}.")
    return set(asked) == {(direction, answer) for _, direction, answer in QUARTET}


def group_rows(cfg: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """One row per complete group of relation questions, for every kind in `GROUPS`."""
    relations = [r for r in records if r["kind"] == "relation"]
    new_colors = {relation["color"] for relation in cfg["held_out_relations"]}

    quartets = _collect(relations, lambda r: (r["scene_id"], r["motion"], r["color"]))
    quartets = {key: group for key, group in quartets.items() if _is_full_quartet(group)}
    same_clip = _collect(relations, lambda r: r["history_id"])
    same_clip = {key: group for key, group in same_clip.items() if _is_full_quartet(group)}
    # Only trained relations, so this can be asked of every policy. Two colours give two different answers.
    trained = [r for r in relations if not r["held_out"]]
    color_and_motion = _collect(trained, lambda r: (r["scene_id"], r["arrangement"], r["direction"]))
    color_and_motion = {key: group for key, group in color_and_motion.items() if len(group) == 4}
    both_motions = _collect(relations, lambda r: (r["scene_id"], r["arrangement"], r["direction"], r["color"]))
    both_motions = {key: group for key, group in both_motions.items() if len(group) == 2}
    return {
        "quartets_new": _rows({key: group for key, group in quartets.items() if key[2] in new_colors}),
        "quartets_known": _rows({key: group for key, group in quartets.items() if key[2] not in new_colors}),
        "color_and_motion": _rows(color_and_motion),
        "same_clip": _rows(same_clip),
        "both_motions": _rows(both_motions),
    }


# --- Means, intervals and paired differences ------------------------------------------------------------------------


def mean_with_interval(rows: list[dict[str, Any]], key: str, n_bootstrap: int) -> dict[str, Any]:
    """Mean of `key` with a 95% interval. Whole scenes are redrawn, because the questions of a scene belong together."""
    by_scene: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_scene[row["scene_id"]].append(float(row[key]))
    sums = np.array([sum(values) for values in by_scene.values()])
    counts = np.array([len(values) for values in by_scene.values()])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = []
    for _ in range(n_bootstrap):
        drawn = rng.integers(len(sums), size=len(sums))
        means.append(sums[drawn].sum() / counts[drawn].sum())
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "mean": float(sums.sum() / counts.sum()),
        "interval_95": [float(low), float(high)],
        "n": int(counts.sum()),
        "scenes": len(sums),
    }


def paired_difference(rows: list[dict[str, Any]], others: list[dict[str, Any]], n_bootstrap: int) -> dict[str, Any]:
    """How much more often `rows` succeed than `others`. Both lists must describe the same questions or groups."""
    differences = []
    for row, other in zip(rows, others, strict=True):
        if row["scene_id"] != other["scene_id"] or row.get("group") != other.get("group"):
            raise ValueError("A paired difference needs the same questions in the same order.")
        difference = float(row["success"]) - float(other["success"])
        differences.append({"scene_id": row["scene_id"], "difference": difference})
    return mean_with_interval(differences, "difference", n_bootstrap)


def mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [row[key] for row in rows if row[key] is not None]
    return float(np.mean(values)) if values else None


def direction_habits(cfg: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per direction and colour, when the named zone is in the middle: the opposite direction is then a real mistake.

    Green is only trained with "above" and purple only with "below". A policy that learned this habit instead of the
    direction word goes to the opposite zone for the two held-out relations, but not for the other colours.
    """
    asked = [r for r in records if r["kind"] == "relation" and r["answer"] != MIDDLE]
    habits = {}
    for direction in ("above", "below"):
        for color in cfg["colors"]:
            rows = [r for r in asked if (r["direction"], r["color"]) == (direction, color)]
            if rows:
                opposite = [r["zone_hit"] == 2 - r["answer"] for r in rows]
                habits[f"{direction}_{color}"] = {
                    "held_out": {"direction": direction, "color": color} in cfg["held_out_relations"],
                    "n": len(rows),
                    "success": mean(rows, "success"),
                    "opposite_zone": float(np.mean(opposite)),
                    "neither_zone": 1.0 - mean(rows, "success") - float(np.mean(opposite)),
                }
    return habits


def summarize(cfg: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Plain means, used for every set of records. A score without any question is None."""
    relations = [r for r in records if r["kind"] == "relation"]
    distances = [r["distance_mm"] for r in records if r["distance_mm"] is not None]
    kinds = sorted({r["kind"] for r in records})
    per_place = [mean([r for r in records if r["answer"] == place], "success") for place in range(len(PLACES))]
    groups = group_rows(cfg, records)
    return {
        "questions": len(records),
        "success": mean(records, "success"),
        "success_mean_of_places": float(np.mean([p for p in per_place if p is not None])),
        "success_per_kind": {kind: mean([r for r in records if r["kind"] == kind], "success") for kind in kinds},
        "success_per_kind_and_place": {
            f"{kind}_{place}": mean([r for r in records if r["kind"] == kind and r["answer"] == p], "success")
            for kind in kinds
            for p, place in enumerate(PLACES)
        },
        "success_new_relations": mean([r for r in relations if r["held_out"]], "success"),
        "success_trained_relations": mean([r for r in relations if not r["held_out"]], "success"),
        "right_zone": mean(records, "right_zone"),
        "median_distance_mm": float(np.median(distances)) if distances else None,
        "never_reaches_line": float(np.mean([r["crossing_mm"] is None for r in records])),
        **{name: mean(groups[name], "success") for name in GROUPS},
        **{f"{name}_right_zone": mean(groups[name], "right_zone") for name in GROUPS},
    }


# --- Comparisons that need no extra predictions ---------------------------------------------------------------------


def order_only_offsets(cfg: dict[str, Any], items: list[Item], train_scenes: list[dict[str, Any]]) -> np.ndarray:
    """The best push for someone who understands everything except where the zones are in this scene.

    It knows the motion, the outcome of every push and the usual places of the bottom, middle and top zone in training.
    """
    centers = np.array([s["zone_centers_mm"] for s in train_scenes if s["kind"] == "relation"])
    grid = action_offsets_mm(cfg)
    best: dict[tuple[str, str, int], float] = {}
    offsets = []
    for item in items:
        key = (item.scene["scene_id"], item.motion, item.question["answer"])
        if key not in best:
            crossings = np.array(item.scene["crossings_mm"][item.motion], dtype=float)
            hits = in_zone(crossings[:, None], centers[:, item.question["answer"]], cfg)
            best[key] = grid[int(hits.mean(axis=1).argmax())]
        offsets.append(best[key])
    return np.array(offsets, dtype=float)


def swapped_instruction_records(
    cfg: dict[str, Any], items: list[Item], offsets_mm: np.ndarray
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Score every question with the push that the policy chose for another question about the same clip.

    Returns `(own, swapped)`: one pair of records per combination of two questions with different answers.
    """
    own_records = score_items(cfg, items, offsets_mm)
    by_clip: dict[str, list[int]] = defaultdict(list)
    for i, item in enumerate(items):
        by_clip[item.history_id].append(i)
    pairs = [
        (i, j)
        for indices in by_clip.values()
        for i in indices
        for j in indices
        if items[i].question["answer"] != items[j].question["answer"]
    ]
    swapped = score_items(cfg, [items[i] for i, _ in pairs], np.array([offsets_mm[j] for _, j in pairs]))
    return [own_records[i] for i, _ in pairs], swapped


def regression_target_mm(cfg: dict[str, Any], scene: dict[str, Any], motion: str, place: int) -> float:
    """The mean winning push, or the winning push nearest to it when the mean itself would miss.

    The winning pushes can have a gap, for example -120, -114, -102 and -96 mm: their mean, -108 mm, is a miss.
    """
    grid = np.array(action_offsets_mm(cfg), dtype=float)
    wins = winning_actions(cfg, scene, motion, place)
    target = float(grid[wins].mean())
    if wins[snap_offset_mm_to_grid(target, grid)[0]]:
        return target
    return float(min(grid[wins], key=lambda offset: (abs(offset - target), abs(offset), offset)))
