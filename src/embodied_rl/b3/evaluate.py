"""Gate B3 evaluation: predictions of the policy, the official scores, controls, sentence contrasts and pilot criteria."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

import numpy as np

from embodied_rl.b2.evaluate import b2_eval_precision_context
from embodied_rl.b3.dataset import read_jsonl
from embodied_rl.b3.questions import format_instruction
from embodied_rl.b3.scenes import MOTIONS, action_offsets_mm
from embodied_rl.b3.scores import (
    GROUPS,
    GROUPS_PER_SCENE,
    Item,
    direction_habits,
    first_scenes,
    group_rows,
    make_items,
    mean_with_interval,
    order_only_offsets,
    paired_difference,
    score_items,
    summarize,
    swapped_instruction_records,
)

NO_INSTRUCTION = "Push the orange block."
CURVE_CONTROLS = ("no_instruction", "video_of_other_motion")

Records = list[dict[str, Any]]


# --- Predicting ---------------------------------------------------------------------------------------------------


def predict_offsets(
    policy: Any,
    features: dict[str, np.ndarray],
    instructions: list[str],
    video_ids: list[str],
    *,
    offset_scale_mm: float,
    class_offsets_mm: tuple[int, ...],
    clips_per_batch: int | None,
    adapter_enabled: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Per instruction the push in mm of the regression output, and of the most likely of the 49 classes.

    `clips_per_batch=None` is the official way: one decision at a time. Otherwise all questions about a video share it.
    """
    import torch

    if clips_per_batch is None:
        batches = [[i] for i in range(len(instructions))]
    else:
        by_video: dict[str, list[int]] = defaultdict(list)
        for i, video_id in enumerate(video_ids):
            by_video[video_id].append(i)
        groups = list(by_video.values())
        batches = [sum(groups[k : k + clips_per_batch], []) for k in range(0, len(groups), clips_per_batch)]

    offsets, class_pushes = np.full(len(instructions), np.nan), np.full(len(instructions), np.nan)
    grid = np.array(class_offsets_mm, dtype=float)
    policy.eval_mode()
    with torch.inference_mode(), b2_eval_precision_context(policy.device):
        for batch in batches:
            videos = list(dict.fromkeys(video_ids[i] for i in batch))
            out = policy.forward_motor(
                torch.from_numpy(np.stack([features[v] for v in videos])),
                [instructions[i] for i in batch],
                history_index=None if clips_per_batch is None else [videos.index(video_ids[i]) for i in batch],
                adapter_enabled=adapter_enabled,
            )
            offsets[batch] = out.offset_norm_pred.float().cpu().numpy() * offset_scale_mm
            class_pushes[batch] = grid[out.logits.float().argmax(dim=-1).cpu().numpy()]
    if not np.isfinite(offsets).all():
        raise ValueError("The policy gave a non-finite push.")
    return offsets, class_pushes


def make_predictor(
    policy: Any, run_cfg: dict[str, Any], cfg: dict[str, Any], features: dict[str, np.ndarray]
) -> Callable[..., Any]:
    """Bind everything that is the same for all predictions of a run, such as the language.

    `predict` gives the regression output, which is the official one. With `both_outputs` it also gives the classes.
    """

    def predict(
        items: list[Item],
        *,
        official: bool = False,
        contrast: str | None = None,
        instruction: str | None = None,
        videos: dict[str, str] | None = None,
        adapter_enabled: bool = True,
        both_outputs: bool = False,
    ) -> Any:
        language = run_cfg["training"]["language"]
        offsets, class_pushes = predict_offsets(
            policy,
            features,
            [
                instruction or format_instruction(cfg, item.question, language=language, contrast=contrast)
                for item in items
            ],
            [item.history_id if videos is None else videos[item.history_id] for item in items],
            offset_scale_mm=run_cfg["model"]["offset_scale_mm"],
            class_offsets_mm=action_offsets_mm(cfg),
            clips_per_batch=None if official else run_cfg["evaluation"]["clips_per_batch"],
            adapter_enabled=adapter_enabled,
        )
        return (offsets, class_pushes) if both_outputs else offsets

    return predict


# --- Videos that do not fit the question ----------------------------------------------------------------------------


def next_scenes(scenes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """For every scene id, another scene of the same kind."""
    others = {}
    for kind in sorted({scene["kind"] for scene in scenes}):
        group = [scene for scene in scenes if scene["kind"] == kind]
        if len(group) < 2:
            raise ValueError(f"Another video needs at least two {kind} scenes.")
        others.update({s["scene_id"]: other for s, other in zip(group, group[1:] + group[:1], strict=True)})
    return others


def video_of_next_scene(scenes: list[dict[str, Any]]) -> dict[str, str]:
    """For every clip, the clip of another scene with the same arrangement number and motion."""
    others = next_scenes(scenes)
    return {
        mine["history_ids"][m]: theirs["history_ids"][m]
        for scene in scenes
        for mine, theirs in zip(scene["arrangements"], others[scene["scene_id"]]["arrangements"], strict=True)
        for m in MOTIONS
    }


def fits_next_scene(item: Item, others: dict[str, dict[str, Any]]) -> bool:
    """Can this question also be asked about the clip that replaces its own?"""
    words = {key: item.question[key] for key in ("kind", "color", "place", "direction") if key in item.question}
    questions = others[item.scene["scene_id"]]["arrangements"][item.arrangement]["questions"]
    return any(words.items() <= question.items() for question in questions)


def video_of_other_motion(scenes: list[dict[str, Any]]) -> dict[str, str]:
    """For every clip, the clip with the same last frame and the opposite motion."""
    down, up = MOTIONS
    swapped = {}
    for scene in scenes:
        for arrangement in scene["arrangements"]:
            ids = arrangement["history_ids"]
            swapped.update({ids[down]: ids[up], ids[up]: ids[down]})
    return swapped


def changed_inputs(scenes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The controls: what `predict` gets instead of the right input."""
    return {
        "no_instruction": {"instruction": NO_INSTRUCTION},
        "video_of_other_motion": {"videos": video_of_other_motion(scenes)},
        "video_of_another_scene": {"videos": video_of_next_scene(scenes)},
        "lora_off": {"adapter_enabled": False},
    }


# --- Learning curve -------------------------------------------------------------------------------------------------


def _save(run_dir: Path, name: str, records: Records) -> Records:
    with (run_dir / f"predictions_{name}.jsonl").open("w", encoding="utf-8") as file:
        file.writelines(json.dumps(record) + "\n" for record in records)
    return records


def evaluate_curve_point(
    policy: Any,
    run_cfg: dict[str, Any],
    cfg: dict[str, Any],
    scenes: dict[str, list[dict[str, Any]]],
    features: dict[str, dict[str, np.ndarray]],
    *,
    run_dir: Path,
    update: int,
) -> dict[str, Any]:
    """The same scenes at every point. `scenes` and `features` have the keys "train" and "val"."""
    evaluation = run_cfg["evaluation"]
    point: dict[str, Any] = {}
    for split, count in (("val", evaluation["curve_val_scenes"]), ("train", evaluation["curve_train_scenes"])):
        items = make_items(first_scenes(scenes[split], "relation", count))
        offsets, class_pushes = make_predictor(policy, run_cfg, cfg, features[split])(items, both_outputs=True)
        records = score_items(cfg, items, offsets)
        point[f"{split}_classes"] = summarize(cfg, score_items(cfg, items, class_pushes))
        point[split] = summarize(cfg, _save(run_dir, f"curve_{update}_{split}", records))
        point[split]["direction_habits"] = direction_habits(cfg, records)

    predict = make_predictor(policy, run_cfg, cfg, features["val"])
    few = first_scenes(scenes["val"], "relation", evaluation["curve_control_scenes"])
    items = make_items(few)
    changes = changed_inputs(few)
    point["success_on_control_scenes"] = summarize(cfg, score_items(cfg, items, predict(items)))["success"]
    for name in CURVE_CONTROLS:
        point[name] = summarize(cfg, score_items(cfg, items, predict(items, **changes[name])))["success"]
    return point


def curve_change(run_cfg: dict[str, Any], cfg: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    """Did the scores still rise at the end? Paired over the same scenes, from the saved curve predictions."""
    evaluation = run_cfg["evaluation"]
    updates = (evaluation["curve_change_from"], run_cfg["training"]["total_updates"])
    change: dict[str, Any] = {"from_update": updates[0], "to_update": updates[1]}
    for split in ("val", "train"):
        before, after = (read_jsonl(run_dir / f"predictions_curve_{u}_{split}.jsonl") for u in updates)
        old, new = group_rows(cfg, before), group_rows(cfg, after)
        change[split] = {"success": paired_difference(after, before, evaluation["n_bootstrap"])}
        for name in GROUPS:
            if new[name]:
                change[split][name] = paired_difference(new[name], old[name], evaluation["n_bootstrap"])
    return change


# --- Final evaluation -----------------------------------------------------------------------------------------------


def official_items(run_cfg: dict[str, Any], val_scenes: list[dict[str, Any]]) -> list[Item]:
    scenes = first_scenes(val_scenes, "relation", run_cfg["evaluation"]["primary_relation_scenes"])
    return make_items(scenes, kinds=("relation",))


def official_report(
    run_cfg: dict[str, Any],
    cfg: dict[str, Any],
    records: Records,
    val_scenes: list[dict[str, Any]],
    train_scenes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Everything that follows from the official records. `verify.py` computes it again from the saved file."""
    n_bootstrap = run_cfg["evaluation"]["n_bootstrap"]
    items = official_items(run_cfg, val_scenes)
    order_only = score_items(cfg, items, order_only_offsets(cfg, items, train_scenes))
    groups, order_only_groups = group_rows(cfg, records), group_rows(cfg, order_only)
    report: dict[str, Any] = {
        "summary": summarize(cfg, records),
        "direction_habits": direction_habits(cfg, records),
        "order_only": summarize(cfg, order_only),
    }
    for name in GROUPS:
        report[name] = {
            "success": mean_with_interval(groups[name], "success", n_bootstrap),
            "right_zone": mean_with_interval(groups[name], "right_zone", n_bootstrap),
            "above_order_only": paired_difference(groups[name], order_only_groups[name], n_bootstrap),
        }
    return report


def count_errors(run_cfg: dict[str, Any], official: dict[str, Any]) -> list[str]:
    """Every question and every group must be there."""
    n_scenes = run_cfg["evaluation"]["primary_relation_scenes"]
    found = {name: official[name]["success"]["n"] for name in GROUPS}
    expected = {name: n_scenes * per_scene for name, per_scene in GROUPS_PER_SCENE.items()}
    found["questions"], expected["questions"] = official["summary"]["questions"], n_scenes * 24
    return [f"{name}: {found[name]} scored, expected {expected[name]}" for name in expected if found[name] != expected[name]]


def pilot_criteria(run_cfg: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    """The criteria for going on after the pilot. New combinations are reported but have no limit yet."""
    margin = run_cfg["evaluation"]["min_gain_over_order_only"]
    criteria = {}
    for name in ("quartets_known", "color_and_motion"):
        gain = report["official"][name]["above_order_only"]
        criteria[name] = {**gain, "passed": gain["mean"] >= margin and gain["interval_95"][0] > 0}
    for name in ("no_instruction", "video_of_other_motion"):
        loss = report["controls"][name]["loss_of_success"]
        criteria[f"uses_{'instruction' if name == 'no_instruction' else 'motion'}"] = {
            **loss,
            "passed": loss["interval_95"][0] > 0,
        }
    return {"criteria": criteria, "passed": all(c["passed"] for c in criteria.values())}


def compare_shared_video(cfg: dict[str, Any], shared: Records, official: Records) -> dict[str, Any]:
    """What changes when questions share a video instead of being asked one at a time?"""

    def key(record: dict[str, Any]) -> tuple[Any, ...]:
        return record["history_id"], record.get("direction"), record["color"]

    one_at_a_time = {key(r): r for r in official}
    pairs = [(r, one_at_a_time[key(r)]) for r in shared if r["kind"] == "relation" and key(r) in one_at_a_time]
    gaps = [abs(a["offset_mm"] - b["offset_mm"]) for a, b in pairs]
    groups_a, groups_b = (group_rows(cfg, [pair[side] for pair in pairs]) for side in (0, 1))
    return {
        "n": len(pairs),
        "mean_gap_mm": float(np.mean(gaps)),
        "max_gap_mm": float(np.max(gaps)),
        "other_push": float(np.mean([a["push_mm"] != b["push_mm"] for a, b in pairs])),
        "other_success": float(np.mean([a["success"] != b["success"] for a, b in pairs])),
        "other_group_success": {
            name: float(np.mean([a["success"] != b["success"] for a, b in zip(groups_a[name], groups_b[name], strict=True)]))
            for name in GROUPS
        },
    }


def evaluate_final(
    policy: Any,
    run_cfg: dict[str, Any],
    cfg: dict[str, Any],
    scenes: dict[str, list[dict[str, Any]]],
    features: dict[str, np.ndarray],
    *,
    run_dir: Path,
) -> dict[str, Any]:
    """The official scores, followed by the diagnostics. All records are saved. `features` are those of the val split."""
    evaluation = run_cfg["evaluation"]
    n_bootstrap = evaluation["n_bootstrap"]
    predict = make_predictor(policy, run_cfg, cfg, features)

    items = official_items(run_cfg, scenes["val"])
    offsets, class_pushes = predict(items, official=True, both_outputs=True)
    official = _save(run_dir, "official", score_items(cfg, items, offsets))
    # The same decisions read from the 49 classes: is a miss a wrong choice, or only an inaccurate regression output?
    by_class = _save(run_dir, "official_classes", score_items(cfg, items, class_pushes))
    report: dict[str, Any] = {
        "official": official_report(run_cfg, cfg, official, scenes["val"], scenes["train"]),
        "official_classes": official_report(run_cfg, cfg, by_class, scenes["val"], scenes["train"]),
    }

    # Diagnostics: all kinds of questions, with and without the right input.
    some = first_scenes(scenes["val"], "relation", evaluation["diagnostic_relation_scenes"])
    some = some + first_scenes(scenes["val"], "distractor", evaluation["diagnostic_distractor_scenes"])
    items = make_items(some)
    offsets = predict(items)
    records = _save(run_dir, "diagnostics", score_items(cfg, items, offsets))
    report["diagnostics"] = summarize(cfg, records)
    report["shared_video"] = compare_shared_video(cfg, records, official)

    report["controls"] = {}
    for name, change in changed_inputs(some).items():
        changed = _save(run_dir, name, score_items(cfg, items, predict(items, **change)))
        report["controls"][name] = {
            **summarize(cfg, changed),
            "loss_of_success": paired_difference(records, changed, n_bootstrap),
        }
        if name == "video_of_another_scene":
            others = next_scenes(some)
            fits = [fits_next_scene(item, others) for item in items]
            for label, wanted in (("question_still_fits", True), ("question_no_longer_fits", False)):
                part = [r for r, fit in zip(changed, fits, strict=True) if fit == wanted]
                report["controls"][name][label] = {"n": len(part), "success": float(np.mean([r["success"] for r in part]))}
    own, swapped = swapped_instruction_records(cfg, items, offsets)
    report["controls"]["instruction_of_another_question"] = {
        "success": float(np.mean([r["success"] for r in swapped])),
        "loss_of_success": paired_difference(own, swapped, n_bootstrap),
    }

    # Contrasts: the same questions in the base sentence and in a changed sentence.
    all_items = make_items(first_scenes(scenes["val"], "relation", evaluation["contrast_relation_scenes"]))
    base = score_items(cfg, all_items, predict(all_items))
    report["contrasts"] = {}
    for contrast, spec in cfg["prompts"]["contrasts"].items():
        items = [item for item in all_items if item.question["kind"] in spec]
        same_questions = [record for record in base if record["kind"] in spec]
        changed = _save(run_dir, f"contrast_{contrast}", score_items(cfg, items, predict(items, contrast=contrast)))
        report["contrasts"][contrast] = {
            "base_sentence": summarize(cfg, same_questions),
            "changed_sentence": summarize(cfg, changed),
            "loss_of_success": paired_difference(same_questions, changed, n_bootstrap),
        }
    report["pilot"] = pilot_criteria(run_cfg, report)
    return report
