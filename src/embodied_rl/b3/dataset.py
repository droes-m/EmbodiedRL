"""Write and check the Gate B3 dataset.

Files per split:
  - `manifest.jsonl`: one row per clip, without any label. Same format as Gate B1, so the V-JEPA encoder can read it.
  - `labels.jsonl`: one row per scene, with the hidden states, the outcome of every push, the zones and the questions.
  - `clips/*.npz`: the RGB frames.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import time
from typing import Any

import mujoco
import numpy as np

from embodied_rl.b3.questions import PLACES, QUARTET, is_held_out, questions_for_clip
from embodied_rl.b3.scenes import (
    MOTIONS,
    SCENE_KINDS,
    Scene,
    dataset_hash,
    in_zone,
    make_simulator,
    place_zones,
    sample_scene,
    zone_pixel,
)
from embodied_rl.sim.intercept import RENDERER_VERSION, InterceptSim

MIN_COLOR_DISTANCE = 60.0  # Smallest RGB distance between two rendered zone colours.


def dataset_dir(cfg: dict[str, Any], out_dir: Path | None = None) -> Path:
    return out_dir if out_dir is not None else Path(cfg["data_root"]) / dataset_hash(cfg)


def encoder_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """The config for the V-JEPA functions in `embodied_rl.b1.vision`, which do not know the Gate B3 sections."""
    return {**cfg, "dataset_hash": dataset_hash(cfg)}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _render_pair(sim: InterceptSim, cfg: dict[str, Any], scene: Scene, colors: list[str]) -> list[np.ndarray]:
    place_zones(sim, cfg, scene.zone_centers_mm, colors)
    times_ms = tuple(cfg["video"]["history_times_ms"])
    clips = [sim.generate_history_clip(state, history_times_ms=times_ms)[0] for state in scene.states]
    if not np.array_equal(clips[0][-1], clips[1][-1]):
        raise AssertionError(f"Both clips of {scene.scene_id} must end in the same frame.")
    return clips


def _collect_scenes(job: tuple[dict[str, Any], str, list[tuple[str, int]], Path]) -> list[tuple[list, dict]]:
    """Worker: make, render and save some scenes. Returns (manifest rows, label row) per scene."""
    cfg, split, scene_keys, clips_dir = job
    include_held_out = split != "train"
    results = []
    with make_simulator(cfg, enable_renderer=True) as sim:
        for kind, index in scene_keys:
            scene = sample_scene(sim, cfg, split, kind, index)
            manifest_rows, arrangements = [], []
            for arrangement, colors in enumerate(scene.color_arrangements):
                history_ids = [f"{scene.scene_id}_a{arrangement}_{motion}" for motion in MOTIONS]
                clips = _render_pair(sim, cfg, scene, colors)
                for history_id, motion, state, clip in zip(history_ids, MOTIONS, scene.states, clips, strict=True):
                    np.savez_compressed(clips_dir / f"{history_id}.npz", frames=clip)
                    manifest_rows.append(
                        {
                            "history_id": history_id,
                            "scene_id": scene.scene_id,
                            "split": split,
                            "clip_file": f"clips/{history_id}.npz",
                            "clip_hash": hashlib.sha256(clip.tobytes()).hexdigest()[:16],
                            "physics_hash": state.physics_hash(),
                        }
                    )
                arrangements.append(
                    {
                        "history_ids": dict(zip(MOTIONS, history_ids, strict=True)),
                        "colors": colors,
                        "questions": questions_for_clip(
                            cfg, colors, scene.zone_reachable.tolist(), include_held_out=include_held_out
                        ),
                    }
                )
            label_row = {
                "scene_id": scene.scene_id,
                "kind": kind,
                "hidden_states": {m: asdict(s) for m, s in zip(MOTIONS, scene.states, strict=True)},
                "crossings_mm": {
                    motion: [None if math.isnan(y) else round(y, 3) for y in row]
                    for motion, row in zip(MOTIONS, scene.crossings_mm.tolist(), strict=True)
                },
                "zone_centers_mm": scene.zone_centers_mm.tolist(),
                "zone_reachable": scene.zone_reachable.tolist(),
                "arrangements": arrangements,
            }
            results.append((manifest_rows, label_row))
    return results


def collect_split(
    cfg: dict[str, Any],
    split: str,
    *,
    out_dir: Path | None = None,
    relation_scenes: int | None = None,
    distractor_scenes: int | None = None,
    workers: int = 8,
    open_blind: bool = False,
) -> dict[str, Any]:
    """Generate one split. The scene counts default to the config."""
    split_cfg = cfg["splits"][split]
    if split_cfg.get("blind", False) and not open_blind:
        raise PermissionError(f"Split '{split}' is a blind test set. Generate it only for the final evaluation.")
    n_scenes = {
        "relation": split_cfg["relation_scenes"] if relation_scenes is None else relation_scenes,
        "distractor": split_cfg["distractor_scenes"] if distractor_scenes is None else distractor_scenes,
    }
    split_dir = dataset_dir(cfg, out_dir) / "splits" / split
    (split_dir / "clips").mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    scene_keys = [(kind, index) for kind in SCENE_KINDS for index in range(n_scenes[kind])]
    jobs = [(cfg, split, scene_keys[i::workers], split_dir / "clips") for i in range(workers)]
    if workers == 1:
        per_worker = [_collect_scenes(jobs[0])]
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            per_worker = list(pool.map(_collect_scenes, jobs))
    results = sorted((r for rows in per_worker for r in rows), key=lambda r: r[1]["scene_id"])
    manifest = [row for rows, _ in results for row in rows]
    _write_jsonl(split_dir / "manifest.jsonl", manifest)
    _write_jsonl(split_dir / "labels.jsonl", [label for _, label in results])
    summary = {
        "dataset_hash": dataset_hash(cfg),
        "split": split,
        "scenes": n_scenes,
        "clips": len(manifest),
        "renderer_version": RENDERER_VERSION,
        "mujoco_version": mujoco.__version__,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    (split_dir / "collect_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# --- Reading labels -----------------------------------------------------------------------------------------------


def winning_actions(cfg: dict[str, Any], scene: dict[str, Any], motion: str, place: int) -> np.ndarray:
    """Which of the pushes send the block through the zone at `place`?"""
    crossings = np.array(scene["crossings_mm"][motion], dtype=float)
    return in_zone(crossings, scene["zone_centers_mm"][place], cfg)


def quartets(cfg: dict[str, Any], scene: dict[str, Any]) -> list[dict[str, Any]]:
    """Group the relation questions of a scene per named colour. Only complete quartets are returned.

    `is_new` marks quartets with a colour that misses one direction in the train split: two of the four questions are new.
    """
    by_color: dict[str, list[dict[str, Any]]] = {}
    for arrangement in scene["arrangements"]:
        for question in arrangement["questions"]:
            if question["kind"] == "relation":
                entry = {"history_ids": arrangement["history_ids"], "question": question}
                by_color.setdefault(question["color"], []).append(entry)
    held_out_colors = {relation["color"] for relation in cfg["held_out_relations"]}
    return [
        {"color": color, "is_new": color in held_out_colors, "items": items}
        for color, items in by_color.items()
        if len(items) == len(QUARTET)
    ]


# --- Audit --------------------------------------------------------------------------------------------------------


def _load_frames(split_dir: Path, history_id: str) -> np.ndarray:
    with np.load(split_dir / "clips" / f"{history_id}.npz") as arrays:
        return arrays["frames"]


def audit_split(cfg: dict[str, Any], split: str, *, out_dir: Path | None = None) -> dict[str, Any]:
    """Read one split back from disk. Returns counts, shortcut scores, and a list of errors that must be empty."""
    split_dir = dataset_dir(cfg, out_dir) / "splits" / split
    manifest = {row["history_id"]: row for row in read_jsonl(split_dir / "manifest.jsonl")}
    scenes = read_jsonl(split_dir / "labels.jsonl")
    errors: list[str] = []
    seen_pixels: dict[str, list[np.ndarray]] = {color: [] for color in cfg["colors"]}
    asked: Counter[str] = Counter()
    answers: dict[str, Counter[str]] = {}
    relations: Counter[str] = Counter()
    n_quartets: Counter[str] = Counter()
    n_winning: list[int] = []
    shortcut_scores: dict[str, list[float]] = {"ignores_motion": [], "ignores_instruction": []}

    labelled_ids = [h for s in scenes for a in s["arrangements"] for h in a["history_ids"].values()]
    if sorted(labelled_ids) != sorted(manifest):
        errors.append("The manifest and the labels do not describe the same clips.")

    for scene in scenes:
        scene_id = scene["scene_id"]
        wins = np.array([[winning_actions(cfg, scene, m, p) for p in range(3)] for m in MOTIONS])
        for arrangement in scene["arrangements"]:
            clips = [_load_frames(split_dir, h) for h in arrangement["history_ids"].values()]
            for history_id, clip in zip(arrangement["history_ids"].values(), clips, strict=True):
                if hashlib.sha256(clip.tobytes()).hexdigest()[:16] != manifest[history_id]["clip_hash"]:
                    errors.append(f"{history_id}: the frames do not match the hash in the manifest.")
            if not np.array_equal(clips[0][-1], clips[1][-1]):
                errors.append(f"{scene_id}: the last frames of both motions differ.")
            if np.array_equal(clips[0], clips[1]):
                errors.append(f"{scene_id}: both motions look the same.")
            for center, color in zip(scene["zone_centers_mm"], arrangement["colors"], strict=True):
                seen_pixels[color].append(clips[0][-1][zone_pixel(cfg, center)])

            # One push per clip for all its questions. A place that is asked more often counts more often.
            asked_places = [q["answer"] for q in arrangement["questions"]]
            success_without_instruction = wins[:, asked_places].mean(axis=1).max(axis=1)
            for question in arrangement["questions"]:
                kind, answer = question["kind"], question["answer"]
                asked[kind] += 1
                answers.setdefault(kind, Counter())[PLACES[answer]] += 1
                if not wins[:, answer].any(axis=1).all():
                    errors.append(f"{scene_id}: no push can answer {question}.")
                n_winning.extend(wins[:, answer].sum(axis=1).tolist())
                shortcut_scores["ignores_motion"].append(float(wins[:, answer].mean(axis=0).max()))
                shortcut_scores["ignores_instruction"].append(float(success_without_instruction.mean()))
                if kind == "relation":
                    relations[f"{question['direction']} {question['color']}"] += 1
                    if split == "train" and is_held_out(cfg, question["direction"], question["color"]):
                        errors.append(f"{scene_id}: held-out relation in the train split: {question}.")
        found = quartets(cfg, scene)
        n_quartets.update("new" if q["is_new"] else "known" for q in found)
        if cfg["splits"][split]["full_quartets"] and scene["kind"] == "relation" and len(found) != 3:
            errors.append(f"{scene_id}: expected three quartets, found {len(found)}.")

    # One colour must always look the same, and two colours must never look alike.
    rendered = {color: np.array(pixels, dtype=float) for color, pixels in seen_pixels.items() if pixels}
    typical = {color: np.median(pixels, axis=0) for color, pixels in rendered.items()}
    for color, pixels in rendered.items():
        if np.linalg.norm(pixels - typical[color], axis=1).max() > MIN_COLOR_DISTANCE / 4:
            errors.append(f"Zones labelled '{color}' do not all have the same colour in the images.")
    names = list(typical)
    distances = {
        f"{a}-{b}": float(np.linalg.norm(typical[a] - typical[b])) for i, a in enumerate(names) for b in names[i + 1 :]
    }
    errors += [f"Colours {pair} look too much alike." for pair, d in distances.items() if d < MIN_COLOR_DISTANCE]

    return {
        "errors": errors,
        "scenes": len(scenes),
        "clips": len(manifest),
        "questions": dict(asked),
        "answers_per_place": {kind: dict(counts) for kind, counts in answers.items()},
        "relation_questions": dict(sorted(relations.items())),
        # A quartet is scored for both motions.
        "quartets_per_motion": dict(n_quartets),
        "mean_winning_actions": float(np.mean(n_winning)),
        # Best possible success when this input is hidden and everything else, including the physics, is known.
        "shortcut_success": {name: float(np.mean(scores)) for name, scores in shortcut_scores.items()},
        "rendered_rgb": {color: value.tolist() for color, value in typical.items()},
        "closest_colors": min(distances.items(), key=lambda item: item[1]) if distances else None,
    }


def audit_dataset(cfg: dict[str, Any], splits: list[str], *, out_dir: Path | None = None) -> dict[str, Any]:
    """Audit every split, and check that no physical situation or clip occurs in two splits."""
    root = dataset_dir(cfg, out_dir)
    report: dict[str, Any] = {"dataset_hash": dataset_hash(cfg)}
    report["splits"] = {split: audit_split(cfg, split, out_dir=out_dir) for split in splits}
    owners: dict[str, str] = {}
    shared = set()
    for split in splits:
        for row in read_jsonl(root / "splits" / split / "manifest.jsonl"):
            for key in (row["physics_hash"], row["clip_hash"]):
                if owners.setdefault(key, split) != split:
                    shared.add(key)
    report["shared_between_splits"] = sorted(shared)
    report["passed"] = not shared and not any(r["errors"] for r in report["splits"].values())
    return report
