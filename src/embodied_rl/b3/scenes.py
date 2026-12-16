"""Gate B3 scenes: a moving block, three coloured zones, and the outcome of every possible push."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from embodied_rl.b3.questions import PLACES
import embodied_rl.sim.intercept as intercept

SCENE_KINDS = ("relation", "distractor")
MOTIONS = ("down", "up")  # Both clips of a scene end in the same frame, so only the motion tells them apart.
LAYOUT_ATTEMPTS = 300


@dataclass(frozen=True)
class Scene:
    """One physical situation. Arrays per zone run from bottom to top, arrays per motion follow `MOTIONS`."""

    scene_id: str
    states: tuple[intercept.DecisionState, intercept.DecisionState]
    crossings_mm: np.ndarray  # (2 motions, actions); NaN when the block never reaches the line.
    zone_centers_mm: np.ndarray  # (3,)
    zone_reachable: np.ndarray  # (3,) reachable for both motions
    color_arrangements: list[list[str]]


def load_b3_config(path: Path | str) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def dataset_hash(cfg: dict[str, Any]) -> str:
    """Identify everything that changes a clip or a label. The number of scenes and the prompt texts do not."""
    simulator = {k: v for k, v in vars(intercept).items() if k.isupper() and isinstance(v, (int, float, str, tuple))}
    content = {k: v for k, v in cfg.items() if k not in ("data_root", "splits", "vision", "prompts")}
    content["splits"] = {name: [s["seed"], s["full_quartets"]] for name, s in cfg["splits"].items()}
    blob = json.dumps({"simulator": simulator, "config": content}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def action_offsets_mm(cfg: dict[str, Any]) -> tuple[int, ...]:
    actions = cfg["actions"]
    return tuple(range(actions["min_offset_mm"], actions["max_offset_mm"] + 1, actions["step_mm"]))


def in_zone(crossings_mm: np.ndarray, centers_mm: Any, cfg: dict[str, Any]) -> np.ndarray:
    """NaN crossings are never in a zone."""
    return np.abs(crossings_mm - centers_mm) <= cfg["zones"]["half_width_mm"]


def make_simulator(cfg: dict[str, Any], *, enable_renderer: bool) -> intercept.InterceptSim:
    """One simulator for all scenes. `place_zones` moves and colours the three zones per scene."""
    zones, video = cfg["zones"], cfg["video"]
    return intercept.InterceptSim(
        intercept.ShapeSpec("b3_block", "box", length_m=cfg["block"]["length_m"], width_m=cfg["block"]["width_m"]),
        goals=tuple((place, 0.0, zones["half_width_mm"] / 1000.0) for place in PLACES),
        pusher_radius_m=cfg["pusher_radius_m"],
        img_size=video["img_size"],
        camera_pos=tuple(video["camera_pos"]),
        camera_fovy=video["camera_fovy"],
        enable_renderer=enable_renderer,
    )


def place_zones(sim: intercept.InterceptSim, cfg: dict[str, Any], centers_mm: np.ndarray, colors: list[str]) -> None:
    """The zones never touch anything, so moving them changes only the image."""
    half_depth_m = cfg["zones"]["depth_mm"] / 2000.0
    for place, center_mm, color in zip(PLACES, centers_mm, colors, strict=True):
        geom = sim.model.geom(f"goal_{place}")
        geom.pos[:2] = [intercept.CROSS_X_M + half_depth_m, center_mm / 1000.0]
        geom.size[0] = half_depth_m
        geom.rgba[:] = [*cfg["colors"][color], 1.0]


def zone_pixel(cfg: dict[str, Any], center_mm: float) -> tuple[int, int]:
    """Row and column of a zone centre in the overhead image. The camera looks straight down."""
    camera_x, _, camera_height = cfg["video"]["camera_pos"]
    half_size = cfg["video"]["img_size"] / 2
    pixels_per_m = half_size / (camera_height * np.tan(np.radians(cfg["video"]["camera_fovy"] / 2)))
    zone_x = intercept.CROSS_X_M + cfg["zones"]["depth_mm"] / 2000.0
    return round(half_size - center_mm / 1000.0 * pixels_per_m), round(half_size + (zone_x - camera_x) * pixels_per_m)


def sample_states(
    rng: np.random.Generator, sampling: dict[str, Any], scene_index: int
) -> tuple[intercept.DecisionState, intercept.DecisionState]:
    """The same pose moving down and up."""
    speed = rng.uniform(*sampling["vy_abs_range_mps"])
    signs = sampling["omega_signs_cycle"]
    shared = {
        "x": 0.0,
        "y": rng.uniform(*sampling["y_range_m"]),
        "theta": rng.uniform(*sampling["theta_range_rad"]),
        "vx": 0.0,
        "omega": signs[scene_index % len(signs)] * rng.uniform(*sampling["omega_abs_range_rps"]),
        "damp_rate": rng.uniform(*sampling["damp_rate_range_s"]),
        "shape_name": "b3_block",
    }
    return intercept.DecisionState(vy=-speed, **shared), intercept.DecisionState(vy=speed, **shared)


def simulate_pushes(
    sim: intercept.InterceptSim, states: tuple[intercept.DecisionState, ...], offsets_mm: tuple[int, ...]
) -> np.ndarray:
    outcomes = [sim.simulate_all_actions(state, offsets_mm) for state in states]
    return np.array([[np.nan if o.cross_y_m is None else 1000.0 * o.cross_y_m for o in row] for row in outcomes])


def sample_layout(
    rng: np.random.Generator, cfg: dict[str, Any], crossings_mm: np.ndarray, *, min_reachable: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return zone centres and which are reachable for both motions, or None when this block state allows no layout."""
    zones = cfg["zones"]
    min_distance = 2 * zones["half_width_mm"] + zones["min_gap_mm"]
    for _ in range(LAYOUT_ATTEMPTS):
        centers = np.sort(rng.uniform(-zones["center_range_mm"], zones["center_range_mm"], 3))
        if np.diff(centers).min() >= min_distance:
            reachable = np.array([in_zone(crossings_mm, c, cfg).any(axis=1).all() for c in centers])
            if reachable.sum() >= min_reachable:
                return centers, reachable
    return None


def sample_color_arrangements(
    rng: np.random.Generator, cfg: dict[str, Any], scene_index: int, *, full_quartets: bool
) -> list[list[str]]:
    """One random arrangement, or three rotations in which every visible colour visits every place once."""
    if not full_quartets:
        return [rng.choice(list(cfg["colors"]), 3, replace=False).tolist()]
    held_out = sorted({relation["color"] for relation in cfg["held_out_relations"]})
    others = [color for color in cfg["colors"] if color not in held_out]
    first = rng.permutation([*held_out, others[scene_index % len(others)]]).tolist()
    return [first[i:] + first[:i] for i in range(3)]


def sample_scene(sim: intercept.InterceptSim, cfg: dict[str, Any], split: str, kind: str, index: int) -> Scene:
    """Make scene `index`. It does not depend on other scenes, on the number of scenes or on the number of workers."""
    split_cfg = cfg["splits"][split]
    rng = np.random.default_rng([split_cfg["seed"], SCENE_KINDS.index(kind), index])
    while True:  # About one in ten block states has no layout with three reachable zones.
        states = sample_states(rng, cfg["sampling"], index)
        crossings = simulate_pushes(sim, states, action_offsets_mm(cfg))
        layout = sample_layout(rng, cfg, crossings, min_reachable=3 if kind == "relation" else 2)
        if layout is not None:
            break
    full_quartets = split_cfg["full_quartets"] and kind == "relation"
    return Scene(
        scene_id=f"{split}_{kind}_{index:05d}",
        states=states,
        crossings_mm=crossings,
        zone_centers_mm=layout[0],
        zone_reachable=layout[1],
        color_arrangements=sample_color_arrangements(rng, cfg, index, full_quartets=full_quartets),
    )
