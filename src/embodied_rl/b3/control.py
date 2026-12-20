"""Control 1: can the real language model learn 32 questions by heart? If not, a full training run would waste money.

Four training scenes show black, red, brown and gray once in every place. Their four relation questions for both motions
need the colour word, the direction word and the motion. The pilot starts afterwards with fresh weights.

The limits hold for the 49 classes, as in Gate B2. The regression output is reported next to them: it needs many more
updates to become accurate enough, also when the model already knows every answer.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from embodied_rl.b2.model import GateB2QwenPolicy
from embodied_rl.b2.train import B2UpdatePlan, read_peak_gpu_memory_gb
from embodied_rl.b3.evaluate import NO_INSTRUCTION, make_predictor, video_of_other_motion
from embodied_rl.b3.scores import Item, group_rows, make_items, mean, score_items
from embodied_rl.b3.train import (
    TEXT_CHECK,
    Decision,
    build_optimizer,
    check_language_model,
    library_versions,
    make_decision,
    run_update,
)


def control_scenes(run_cfg: dict[str, Any], train_scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {scene["scene_id"]: scene for scene in train_scenes}
    return [by_id[scene_id] for scene_id in run_cfg["control"]["scenes"]]


class ControlStream:
    """All questions equally often, in the base sentence: two per clip, with different answers, every update."""

    def __init__(self, items: list[Item], run_cfg: dict[str, Any], cfg: dict[str, Any]) -> None:
        self.training = run_cfg["training"]
        self.clips: list[list[Decision]] = []  # Per clip: above the middle, below the middle, above bottom, below top.
        by_clip: dict[str, list[Decision]] = {}
        for item in items:
            decision = make_decision(
                cfg, item.scene, item.history_id, item.motion, item.question,
                language=self.training["language"], template_idx=0,
            )  # fmt: skip
            by_clip.setdefault(item.history_id, []).append(decision)
        self.clips = list(by_clip.values())
        per_update = self.training["micro_batch"] * self.training["grad_accum"]
        if any(len(clip) != 4 for clip in self.clips) or 2 * len(self.clips) != per_update:
            raise ValueError(f"Control 1 needs four questions about each of {per_update // 2} clips.")

    def update(self, number: int) -> B2UpdatePlan:
        rng = np.random.default_rng([self.training["seed"], 2, number])
        # The last two questions have the middle zone as answer, so each pair takes one of the first two and one of these.
        # Every block of two updates uses all 32 questions; the next block makes the other pairs.
        first, block = (number - 1) % 2, (number - 1) // 2 % 2
        pair = (first, 2 + (first + block) % 2)
        order = rng.permutation(len(self.clips))
        decisions = [self.clips[clip][question] for clip in order for question in pair]
        size = self.training["micro_batch"]
        return B2UpdatePlan(
            update_idx=number,
            microbatches=tuple(tuple(decisions[i : i + size]) for i in range(0, len(decisions), size)),
            n_valid_decisions=len(decisions),
            start_consumed_histories=(number - 1) * len(self.clips),
            end_consumed_histories=number * len(self.clips),
            effective_epoch_end=float(number),
        )


def run_control(
    run_cfg: dict[str, Any],
    cfg: dict[str, Any],
    *,
    run_dir: Path,
    policy: GateB2QwenPolicy,
    train_scenes: list[dict[str, Any]],
    features: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Train on the 32 questions until all limits hold twice in a row, then check that weights and answers can be trusted."""
    import torch

    control = run_cfg["control"]
    run_dir.mkdir(parents=True, exist_ok=True)
    scenes = control_scenes(run_cfg, train_scenes)
    items = make_items(scenes, kinds=("relation",))
    stream = ControlStream(items, run_cfg, cfg)
    optimizer = build_optimizer(policy, run_cfg["training"])
    warmup = control["warmup_updates"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup))
    predict = make_predictor(policy, run_cfg, cfg, features)
    frozen_digest = policy.compute_frozen_llm_weight_digest()
    text_logits = policy.forward_text_logits(TEXT_CHECK).float().cpu()
    lora_before = policy.compute_motor_lora_weight_digest()
    other_motion = video_of_other_motion(scenes)

    def evaluate(number: int) -> dict[str, Any]:
        def classes_and_regression(**change: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            offsets, class_pushes = predict(items, official=True, both_outputs=True, **change)
            return score_items(cfg, items, class_pushes), score_items(cfg, items, offsets)

        records, by_regression = classes_and_regression()
        without, _ = classes_and_regression(instruction=NO_INSTRUCTION)
        opposite, _ = classes_and_regression(videos=other_motion)
        success = mean(records, "success")
        point = {
            "update": number,
            "success": success,
            "full_clips": mean(group_rows(cfg, records)["same_clip"], "success"),
            "loss_without_instruction": success - mean(without, "success"),
            "loss_with_other_motion": success - mean(opposite, "success"),
            "regression_success": mean(by_regression, "success"),
        }
        limits = {
            "success": control["min_success"],
            "full_clips": control["min_full_clips"],
            "loss_without_instruction": control["min_loss_without_input"],
            "loss_with_other_motion": control["min_loss_without_input"],
        }
        point["below_limit"] = [name for name, limit in limits.items() if point[name] < limit]
        print(f"[b3-control] {json.dumps(point)}", flush=True)
        return point

    evaluations: list[dict[str, Any]] = []
    losses, lora_gradients, update_seconds = [], [], []
    passed_in_a_row = 0
    policy.train_mode()
    for number in range(1, control["max_updates"] + 1):
        started = time.perf_counter()
        stats = run_update(policy, stream.update(number), features, run_cfg, optimizer, scheduler)
        update_seconds.append(time.perf_counter() - started)
        losses.append(stats["loss_total"])
        lora_gradients.append(stats["motor_lora_grad_norm"])
        since_first = number - control["first_evaluation"]
        if since_first >= 0 and since_first % control["evaluate_every"] == 0:
            evaluations.append(evaluate(number))
            policy.train_mode()
            passed_in_a_row = 0 if evaluations[-1]["below_limit"] else passed_in_a_row + 1
            if passed_in_a_row == control["evaluations_to_pass"]:
                break

    # The same question must always give the same push: in another order, and after saving and loading.
    offsets, class_pushes = predict(items, official=True, both_outputs=True)
    reversed_offsets, reversed_class_pushes = (x[::-1] for x in predict(items[::-1], official=True, both_outputs=True))
    shared_offsets = predict(items)
    policy.save_checkpoint(run_dir / "control_checkpoint")
    with torch.no_grad():
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                parameter.zero_()
    policy.load_checkpoint(run_dir / "control_checkpoint")
    reloaded_offsets, reloaded_class_pushes = predict(items, official=True, both_outputs=True)
    language_model = check_language_model(policy, frozen_digest, text_logits)

    checks = {
        "learned_by_heart": passed_in_a_row == control["evaluations_to_pass"],
        "lora_is_trained": min(lora_gradients) > 0 and policy.compute_motor_lora_weight_digest() != lora_before,
        "language_model_weights_unchanged": language_model["weights_unchanged"],
        "language_model_answers_unchanged": language_model["max_text_logit_change"] == 0.0,
        "order_does_not_matter": bool(
            np.array_equal(offsets, reversed_offsets) and np.array_equal(class_pushes, reversed_class_pushes)
        ),
        "reload_gives_the_same": bool(
            np.array_equal(offsets, reloaded_offsets) and np.array_equal(class_pushes, reloaded_class_pushes)
        ),
    }
    report = {
        "passed": all(checks.values()),
        "failed_checks": [name for name, ok in checks.items() if not ok],
        "updates": len(losses),
        "evaluations": evaluations,
        "losses": losses,
        "lora_gradient_norms": lora_gradients,
        "median_update_seconds": float(np.median(update_seconds)),
        "max_gap_shared_video_mm": float(np.abs(offsets - shared_offsets).max()),
        **read_peak_gpu_memory_gb(),
        "versions": library_versions(),
    }
    (run_dir / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
