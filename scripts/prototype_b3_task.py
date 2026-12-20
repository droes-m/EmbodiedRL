#!/usr/bin/env python3
"""Prototype of the Gate B3 task: three coloured goal zones at variable positions. CPU only, no policy is trained.

It answers one question before any GPU budget is spent: how well can a policy do that ignores part of the input?
Two kinds of scenes exist:

- Distractor scenes: two or three zones are reachable. Used for colour and place questions.
- Relation scenes: all three zones are reachable, so "above" and "below" the middle zone are both possible.

The zones do not collide, so one set of simulated pushes can be scored against any zone layout.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from typing import Any

import numpy as np

from embodied_rl.b1.dataset import _sample_split_roots, load_b1_config
import embodied_rl.sim.intercept as intercept

PUSHER_RADIUS_M = 0.045
BLOCK = intercept.ShapeSpec("b3_block", "box", length_m=0.095, width_m=0.060)
BLOCK_SPEED_RANGE_MPS = [0.10, 0.24]
OFFSETS_MM = np.arange(-144, 145, 6)
ZONE_HALF_WIDTH_MM = 20.0
ZONE_MIN_GAP_MM = 8.0
ZONE_CENTER_RANGE_MM = 130.0
ZONE_DEPTH_MM = 40.0  # Visual only: the front edge stays on the crossing line.
VISIBLE_HEIGHT_MM = 2 * 650.0 * np.tan(np.radians(46.0 / 2))  # Overhead camera: 650 mm high, 46 degrees.
# Three of these six are visible per scene. `prototype_b3_split.py` shows why three colours in total are not enough.
COLORS = {
    "green": (0.10, 0.65, 0.25),
    "purple": (0.55, 0.15, 0.75),
    "black": (0.08, 0.08, 0.08),
    "red": (0.75, 0.05, 0.05),
    "brown": (0.35, 0.18, 0.06),
    "gray": (0.45, 0.45, 0.45),
}
PLACES = ("bottom", "middle", "top")
BOTTOM, MIDDLE, TOP = 0, 1, 2
BELOW, ABOVE = -1, 1
SPLIT_SEEDS = {"train": 50001, "val": 60001}
N_WORKERS = 8

# The four relation questions that exist in a scene: (place of the named zone, direction, place of the answer).
# Asked with one and the same colour in every place, they form a quartet: whoever ignores the direction or the place
# of the named zone gives the same answer to questions with different answers, and therefore fails the quartet.
QUARTET = ((MIDDLE, ABOVE, TOP), (MIDDLE, BELOW, BOTTOM), (BOTTOM, ABOVE, MIDDLE), (TOP, BELOW, MIDDLE))


def split_evenly(total: int, parts: int) -> list[int]:
    return [total // parts + (i < total % parts) for i in range(parts)]


def simulate_roots(job: tuple[str, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return hidden block states `(roots, 2, 5)` and crossing positions in mm `(roots, 2, actions)`; NaN = no crossing."""
    split, n_roots, seed = job
    cfg = load_b1_config("configs/gate_b1.yaml")
    cfg["sampling"]["vy_abs_range_mps"] = BLOCK_SPEED_RANGE_MPS
    cfg["splits"][split].update({"n_pairs": n_roots, "seed": seed})
    states, crossings = [], []
    with intercept.InterceptSim(BLOCK, enable_renderer=False, pusher_radius_m=PUSHER_RADIUS_M) as sim:
        for root in _sample_split_roots(cfg, split):
            variants = dict(root["variants"])
            pair = [variants["neg"], variants["pos"]]
            states.append([[s["y"], s["theta"], s["vy"], s["omega"], s["damp_rate"]] for s in pair])
            outcomes = [sim.simulate_all_actions(intercept.DecisionState(**s), tuple(OFFSETS_MM.tolist())) for s in pair]
            crossings.append([[np.nan if o.cross_y_m is None else 1000.0 * o.cross_y_m for o in row] for row in outcomes])
    return np.asarray(states), np.asarray(crossings, dtype=float)


def simulate_split(split: str, n_roots: int) -> tuple[np.ndarray, np.ndarray]:
    jobs = [(split, n, SPLIT_SEEDS[split] + i) for i, n in enumerate(split_evenly(n_roots, N_WORKERS))]
    with ProcessPoolExecutor(N_WORKERS, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(simulate_roots, jobs))
    return np.concatenate([r[0] for r in results]), np.concatenate([r[1] for r in results])


def in_zone(crossings: np.ndarray, centers: Any) -> np.ndarray:
    return np.abs(crossings - centers) <= ZONE_HALF_WIDTH_MM


def sample_layouts(crossings: np.ndarray, seed: int, *, min_reachable: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the kept roots, their sorted zone centres, and which zones are reachable for both motion directions.

    Both clips of a root share one layout, because their last frame must stay identical. With `min_reachable=2` one zone
    may be a distractor. That keeps "top" from always meaning the same place.
    """
    rng = np.random.default_rng(seed)
    kept, layouts, reachable_zones = [], [], []
    for root, pair_crossings in enumerate(crossings):
        for _ in range(300):
            centers = np.sort(rng.uniform(-ZONE_CENTER_RANGE_MM, ZONE_CENTER_RANGE_MM, 3))
            if np.diff(centers).min() < 2 * ZONE_HALF_WIDTH_MM + ZONE_MIN_GAP_MM:
                continue
            reachable = np.array([in_zone(pair_crossings, c).any(axis=-1).all() for c in centers])
            if reachable.sum() >= min_reachable:
                kept.append(root)
                layouts.append(centers)
                reachable_zones.append(reachable)
                break
    return np.asarray(kept), np.asarray(layouts), np.asarray(reachable_zones)


def assign_colors(n_roots: int, seed: int) -> np.ndarray:
    """Three different colours per root, in random places. The labels and the images must both use this one table."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.choice(len(COLORS), 3, replace=False) for _ in range(n_roots)])


def score_actions(action_idx: np.ndarray, rows: dict[str, np.ndarray]) -> dict[str, float]:
    """Success, and goal choice: does the block cross nearest to the requested zone, however imprecise the push was?"""
    crossed_at = rows["crossings"][np.arange(len(action_idx)), action_idx]
    nearest_zone = np.abs(np.nan_to_num(crossed_at, nan=1e9)[:, None] - rows["layout"]).argmin(axis=1)
    return {
        "success": float(in_zone(crossed_at, rows["center"]).mean()),
        "goal_choice": float((~np.isnan(crossed_at) & (nearest_zone == rows["place"])).mean()),
    }


def build_rows(
    states: np.ndarray, crossings: np.ndarray, layouts: np.ndarray, askable: np.ndarray, colors: np.ndarray
) -> dict[str, np.ndarray]:
    """One row per (root, askable zone, motion direction)."""
    root, place = np.nonzero(askable)
    root, place = np.repeat(root, 2), np.repeat(place, 2)
    variant = np.tile([0, 1], len(root) // 2)
    return {
        "root": root,
        "variant": variant,
        "place": place,
        "color": colors[root, place],
        "state": states[root, variant],
        "crossings": crossings[root, variant],
        "layout": layouts[root],
        "center": layouts[root, place],
    }


def measure_shortcuts(val: dict[str, np.ndarray], train: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Colour and place questions: the action with the best expected success when one part of the input is hidden.

    The hidden part is the only thing missing: the exact physics and, unless hidden, the exact layout are known.
    For the word shortcuts the expectation runs over the zone places in the train split.
    """
    success = in_zone(val["crossings"], val["center"][:, None]).astype(float)

    def best_for_shared(*keys: str) -> dict[str, float]:
        """One action for all rows that look the same when the missing input is hidden."""
        _, group = np.unique(np.stack([val[k] for k in keys]), axis=1, return_inverse=True)
        totals = np.zeros((group.max() + 1, success.shape[1]))
        np.add.at(totals, group, success)
        return score_actions(totals.argmax(axis=1)[group], val)

    def best_from_word(key: str) -> dict[str, float]:
        actions = np.empty(len(val["root"]), dtype=int)
        for word in np.unique(val[key]):
            rows = val[key] == word
            actions[rows] = best_for_usual_places(val["crossings"][rows], train["center"][train[key] == word])
        return score_actions(actions, val)

    return {
        "oracle": score_actions(success.argmax(axis=1), val),
        "ignores_instruction": best_for_shared("root", "variant"),
        "ignores_motion": best_for_shared("root", "place"),
        "ignores_zone_places_place_word": best_from_word("place"),
        "ignores_zone_places_color_word": best_from_word("color"),
    }


def best_for_usual_places(crossings: np.ndarray, usual_centers: np.ndarray) -> np.ndarray:
    return in_zone(crossings[:, :, None], usual_centers).mean(axis=-1).argmax(axis=1)


MotorBaseline = Callable[[np.ndarray, np.ndarray], np.ndarray]


def fit_motor_baseline(train: dict[str, np.ndarray]) -> MotorBaseline:
    """Kernel ridge from the true block state and a zone centre to an action: how precise can a learned push be?

    The damping is left out, because a video hardly shows it.
    """

    def features(states: np.ndarray, centers: np.ndarray) -> np.ndarray:
        y, theta, vy, omega, _ = states.T
        return np.stack([y, np.cos(2 * theta), np.sin(2 * theta), vy, omega, centers], axis=1)

    winning = in_zone(train["crossings"], train["center"][:, None])
    target = (winning * OFFSETS_MM).sum(axis=1) / winning.sum(axis=1)
    x_train = features(train["state"], train["center"])
    mean, std = x_train.mean(axis=0), x_train.std(axis=0)
    x_train = (x_train - mean) / std

    def fit(x_fit: np.ndarray, y_fit: np.ndarray, scale: float, ridge: float) -> Callable[[np.ndarray], np.ndarray]:
        def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            squared = (a**2).sum(1)[:, None] + (b**2).sum(1) - 2 * a @ b.T
            return np.exp(-squared / (2 * scale**2))

        weights = np.linalg.solve(kernel(x_fit, x_fit) + ridge * np.eye(len(x_fit)), y_fit - y_fit.mean())
        return lambda x_new: np.abs((kernel(x_new, x_fit) @ weights + y_fit.mean())[:, None] - OFFSETS_MM).argmin(axis=1)

    held_out = train["root"] % 5 == 0  # Hyperparameters are chosen on train roots only.
    held_rows = {k: v[held_out] for k, v in train.items()}
    settings = [(scale, ridge) for scale in (1.0, 1.5, 2.5, 4.0) for ridge in (1e-3, 1e-2, 1e-1, 1.0)]
    best = max(
        settings,
        key=lambda s: score_actions(fit(x_train[~held_out], target[~held_out], *s)(x_train[held_out]), held_rows)["success"],
    )
    predict = fit(x_train, target, *best)
    return lambda states, centers: predict((features(states, centers) - mean) / std)


# --- Relation questions -------------------------------------------------------------------------------------------


def answer_without_direction(named_place: np.ndarray, layouts: np.ndarray) -> np.ndarray:
    """Shortcut found by the reviewer: an outer zone has one neighbour, and else the outer zone nearest the centre wins."""
    nearest_outer = np.where(np.abs(layouts[:, TOP]) < np.abs(layouts[:, BOTTOM]), TOP, BOTTOM)
    return np.where(named_place == MIDDLE, nearest_outer, MIDDLE)


def measure_relations_in_distractor_scenes(
    states: np.ndarray, crossings: np.ndarray, layouts: np.ndarray, askable: np.ndarray, motor: MotorBaseline
) -> dict[str, float]:
    """Why relation questions need their own scenes: here the direction word is almost never needed."""
    chosen_right, pushed_right = [], []
    for named, _direction, answer in QUARTET:
        roots = np.flatnonzero(askable[:, answer])
        choice = answer_without_direction(np.full(len(roots), named), layouts[roots])
        for variant in (0, 1):
            action = motor(states[roots, variant], layouts[roots, choice])
            crossed_at = crossings[roots, variant, action]
            chosen_right.append(choice == answer)
            pushed_right.append(in_zone(crossed_at, layouts[roots, answer]))
    return {
        "right_zone_without_direction_word": float(np.concatenate(chosen_right).mean()),
        "success_without_direction_word": float(np.concatenate(pushed_right).mean()),
    }


def measure_quartets(
    states: np.ndarray,
    crossings: np.ndarray,
    layouts: np.ndarray,
    train_layouts: np.ndarray,
    motor: MotorBaseline,
) -> dict[str, dict[str, float]]:
    """Score policies on the four relation questions of every relation scene, for both motion directions."""
    n = len(layouts)
    named = np.array([q[0] for q in QUARTET])
    direction = np.array([q[1] for q in QUARTET])
    answer = np.array([q[2] for q in QUARTET])

    def score(choose: Callable[[int], np.ndarray], *, act: Callable[[int, int], np.ndarray] | None = None) -> dict[str, float]:
        """`choose(question)` gives the chosen place per scene. `act(question, variant)` replaces the motor baseline."""
        zone_right = np.zeros((n, 2, 4), dtype=bool)
        success = np.zeros((n, 2, 4), dtype=bool)
        for q in range(4):
            choice = choose(q)
            for variant in (0, 1):
                centers = layouts[np.arange(n), choice]
                action = motor(states[:, variant], centers) if act is None else act(q, variant)
                zone_right[:, variant, q] = choice == answer[q]
                success[:, variant, q] = in_zone(crossings[np.arange(n), variant, action], layouts[:, answer[q]])
        return {
            "right_zone": float(zone_right.mean()),
            "success": float(success.mean()),
            "direction_pair_success": float(success[:, :, :2].all(axis=-1).mean()),
            "quartet_success": float(success.all(axis=-1).mean()),
        }

    def constant(place: int) -> np.ndarray:
        return np.full(n, place)

    right = [constant(a) for a in answer]
    return {
        "right_zone_with_learned_push": score(lambda q: right[q]),
        "ignores_direction": score(lambda q: answer_without_direction(constant(named[q]), layouts)),
        "ignores_named_zone": score(lambda q: constant(TOP if direction[q] == ABOVE else BOTTOM)),
        "ignores_instruction": score(lambda q: constant(MIDDLE)),
        "knows_order_but_not_exact_places": score(
            lambda q: right[q],
            act=lambda q, variant: best_for_usual_places(crossings[:, variant], train_layouts[:, answer[q]]),
        ),
        "ignores_motion": score(
            lambda q: right[q],
            act=lambda q, _variant: in_zone(crossings[:, 0], layouts[:, answer[q], None]).argmax(axis=1),
        ),
    }


# --- Images -------------------------------------------------------------------------------------------------------


def zones_sharing_a_cell(layouts: np.ndarray, grid: int) -> float:
    """Fraction of layouts where two zone centres fall in the same cell of the pooled video grid."""
    cell = np.floor((layouts / VISIBLE_HEIGHT_MM + 0.5) * grid)
    return float((np.diff(cell, axis=1) == 0).any(axis=1).mean())


def render_examples(out_png: Path, states: np.ndarray, layouts: np.ndarray, colors: np.ndarray, n: int = 4) -> None:
    """Show the first frame of both clips and their shared last frame for a few roots."""
    from PIL import Image

    rgb = list(COLORS.values())
    strips = []
    for i in range(n):
        goals = tuple((name, layouts[i][place] / 1000.0, ZONE_HALF_WIDTH_MM / 1000.0) for place, name in enumerate(PLACES))
        with intercept.InterceptSim(BLOCK, goals=goals, pusher_radius_m=PUSHER_RADIUS_M) as sim:
            for place, name in enumerate(PLACES):
                geom = sim.model.geom(f"goal_{name}")
                geom.rgba[:3] = rgb[colors[i, place]]
                geom.size[0] = ZONE_DEPTH_MM / 2000.0
                geom.pos[0] = intercept.CROSS_X_M + ZONE_DEPTH_MM / 2000.0
            clips = []
            for y, theta, vy, omega, damp in states[i]:
                state = intercept.DecisionState(0.0, y, theta, 0.0, vy, omega, damp, BLOCK.name)
                clips.append(sim.generate_history_clip(state, history_times_ms=(-70, -60, -50, -40, -30, -20, -10, 0))[0])
        if not np.array_equal(clips[0][-1], clips[1][-1]):
            raise AssertionError("Both clips of a root must end in the same frame.")
        strips.append(np.concatenate([clips[0][0], clips[1][0], clips[0][-1]], axis=1))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(strips, axis=0)).save(out_png)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-train", type=int, default=1200)
    ap.add_argument("--n-val", type=int, default=400)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/b3/prototype"))
    args = ap.parse_args()

    report: dict[str, Any] = {"zone_half_width_mm": ZONE_HALF_WIDTH_MM, "zone_center_range_mm": ZONE_CENTER_RANGE_MM}
    rows: dict[str, dict[str, np.ndarray]] = {}
    distractor: dict[str, tuple[np.ndarray, ...]] = {}
    relation: dict[str, tuple[np.ndarray, ...]] = {}
    for split, n_roots in (("train", args.n_train), ("val", args.n_val)):
        states, crossings = simulate_split(split, n_roots)
        kept, layouts, askable = sample_layouts(crossings, SPLIT_SEEDS[split], min_reachable=2)
        colors = assign_colors(len(kept), SPLIT_SEEDS[split] + 1)
        distractor[split] = (states[kept], crossings[kept], layouts, askable)
        rows[split] = build_rows(states[kept], crossings[kept], layouts, askable, colors)
        rel_kept, rel_layouts, _ = sample_layouts(crossings, SPLIT_SEEDS[split] + 2, min_reachable=3)
        relation[split] = (states[rel_kept], crossings[rel_kept], rel_layouts)
        report[split] = {
            "roots_simulated": len(states),
            "distractor_scenes": len(kept),
            "distractor_scenes_with_all_zones_reachable": int(askable.all(axis=1).sum()),
            "distractor_decisions": len(rows[split]["root"]),
            "asked_per_place": dict(zip(PLACES, np.bincount(rows[split]["place"], minlength=3).tolist(), strict=True)),
            "mean_winning_actions": float(
                in_zone(rows[split]["crossings"], rows[split]["center"][:, None]).sum(axis=1).mean()
            ),
            "relation_scenes": len(rel_kept),
            "layouts_with_two_zones_in_one_grid_cell": {
                f"{g}x{g}": zones_sharing_a_cell(layouts, g) for g in (6, 8, 12, 24)
            },
        }
        if split == "val":
            render_examples(args.out_dir / "examples.png", states[kept], layouts, colors)

    # The motor baseline learns from both kinds of scenes, as the real policy would.
    relation_train = build_rows(
        *relation["train"], np.ones((len(relation["train"][2]), 3), dtype=bool), assign_colors(len(relation["train"][2]), 0)
    )
    motor = fit_motor_baseline({k: np.concatenate([rows["train"][k], relation_train[k]]) for k in relation_train})
    val = rows["val"]
    report["val_color_and_place_questions"] = {
        **measure_shortcuts(val, rows["train"]),
        "right_zone_with_learned_push": score_actions(motor(val["state"], val["center"]), val),
    }
    report["val_relations_in_distractor_scenes"] = measure_relations_in_distractor_scenes(*distractor["val"], motor)
    report["val_relation_quartets"] = measure_quartets(*relation["val"], relation["train"][2], motor)
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
