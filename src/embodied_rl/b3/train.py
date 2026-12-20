"""Gate B3 trainer: the Gate B2 policy and update step, fed with colour, place and relation questions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import yaml

from embodied_rl.b2.evaluate import snap_offset_mm_to_grid
from embodied_rl.b2.model import GateB2QwenPolicy
from embodied_rl.b2.train import (
    B2DecisionSample,
    B2UpdatePlan,
    _build_warmup_cosine_scheduler,
    _step_one_update_plan,
    read_peak_gpu_memory_gb,
)
from embodied_rl.b3.checkpoints import find_checkpoint, write_checkpoint
from embodied_rl.b3.dataset import dataset_dir, read_jsonl, winning_actions
from embodied_rl.b3.evaluate import count_errors, curve_change, evaluate_curve_point, evaluate_final
from embodied_rl.b3.features import features_dir, load_features, sha256_file
from embodied_rl.b3.projector import build_strip_projector
from embodied_rl.b3.questions import PLACES, format_instruction, is_held_out
from embodied_rl.b3.scenes import MOTIONS, action_offsets_mm, dataset_hash, load_b3_config
from embodied_rl.b3.scores import regression_target_mm

TEXT_CHECK = ["Is Paris the capital of France?", "Is 15 greater than 42?"]  # The language model itself must not change.


def load_run_config(
    path: Path | str, *, language: str | None = None, seed: int | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return `(run config, dataset config)`. The runs of the language comparison differ only in language and seed."""
    run_cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = load_b3_config(run_cfg["dataset_config"])
    if dataset_hash(cfg) != run_cfg["expected_dataset_hash"]:
        raise ValueError(f"The dataset config has hash {dataset_hash(cfg)}, not {run_cfg['expected_dataset_hash']}.")
    if language is not None:
        run_cfg["training"]["language"] = language
    if seed is not None:
        run_cfg["training"]["seed"] = seed
    return run_cfg, cfg


def load_labels(
    run_cfg: dict[str, Any], cfg: dict[str, Any], split: str, *, out_dir: Path | None = None
) -> list[dict[str, Any]]:
    """Read the labels, after checking that the labels and the manifest are the registered ones."""
    folder = dataset_dir(cfg, out_dir) / "splits" / split
    for name in ("labels", "manifest"):
        if sha256_file(folder / f"{name}.jsonl") != run_cfg[f"expected_{name}_sha256"][split]:
            raise ValueError(f"The {name} of split '{split}' are not the registered ones.")
    return read_jsonl(folder / "labels.jsonl")


# --- Which questions are trained ----------------------------------------------------------------------------------


def draw_questions(
    questions: list[dict[str, Any]], mix: dict[str, float], count: int, rng: np.random.Generator
) -> list[dict[str, Any]]:
    """Draw questions with different answers: first the kind by its chance in `mix`, then a question of that kind."""
    chosen: list[dict[str, Any]] = []
    for _ in range(count):
        answered = {q["answer"] for q in chosen}
        options = [q for q in questions if q["answer"] not in answered]
        kinds = sorted({q["kind"] for q in options})
        chances = np.array([mix[kind] for kind in kinds])
        kind = rng.choice(kinds, p=chances / chances.sum())
        options = [q for q in options if q["kind"] == kind]
        chosen.append(options[rng.integers(len(options))])
    return chosen


@dataclass(frozen=True)
class Decision(B2DecisionSample):
    """One question about one clip. The update step of Gate B2 reads everything except `kind`."""

    kind: str = ""


def make_decision(
    cfg: dict[str, Any],
    scene: dict[str, Any],
    history_id: str,
    motion: str,
    question: dict[str, Any],
    *,
    language: str,
    template_idx: int,
) -> Decision:
    return Decision(
        history_id=history_id,
        root_id=scene["scene_id"],
        variant_dir=motion,
        goal_idx=question["answer"],
        goal_name=PLACES[question["answer"]],
        template_idx=template_idx,
        instruction=format_instruction(cfg, question, language=language, template_idx=template_idx),
        action_offsets_mm=action_offsets_mm(cfg),
        action_success=tuple(winning_actions(cfg, scene, motion, question["answer"]).tolist()),
        is_solvable=True,  # The dataset audit guarantees this for every question.
        offset_target_mm=regression_target_mm(cfg, scene, motion, question["answer"]),
        kind=question["kind"],
    )


class QuestionStream:
    """The exact decisions of every update. They follow from the seed and the update number alone.

    So a resumed run continues with the same questions, and both languages see the same clips and the same questions.
    """

    def __init__(self, scenes: list[dict[str, Any]], cfg: dict[str, Any], training: dict[str, Any]) -> None:
        self.cfg, self.training = cfg, training
        self.clips = [(scene, a, motion) for scene in scenes for a in scene["arrangements"] for motion in MOTIONS]
        self.clips_per_microbatch, rest = divmod(training["micro_batch"], training["questions_per_clip"])
        if rest:
            raise ValueError("micro_batch must be a multiple of questions_per_clip.")
        self.clips_per_update = self.clips_per_microbatch * training["grad_accum"]
        for scene, arrangement, _ in self.clips:
            for question in arrangement["questions"]:
                if question["kind"] == "relation" and is_held_out(cfg, question["direction"], question["color"]):
                    raise ValueError(f"{scene['scene_id']} trains a held-out relation: {question}")

    def _decisions(self, position: int) -> list[Decision]:
        """The questions about the clip at `position`, counted over all epochs."""
        epoch, cursor = divmod(position, len(self.clips))
        seed = self.training["seed"]
        order = np.random.default_rng([seed, 0, epoch]).permutation(len(self.clips))
        rng = np.random.default_rng([seed, 1, position])
        scene, arrangement, motion = self.clips[order[cursor]]
        decisions = []
        for question in draw_questions(
            arrangement["questions"], self.training["question_mix"], self.training["questions_per_clip"], rng
        ):
            template_idx = int(rng.integers(len(self.cfg["prompts"]["train"][question["kind"]])))
            decisions.append(
                make_decision(
                    self.cfg,
                    scene,
                    arrangement["history_ids"][motion],
                    motion,
                    question,
                    language=self.training["language"],
                    template_idx=template_idx,
                )
            )
        return decisions

    def update(self, number: int) -> B2UpdatePlan:
        """The plan of update `number`, counted from 1."""
        start = (number - 1) * self.clips_per_update
        microbatches = [
            tuple(
                decision
                for position in range(first, first + self.clips_per_microbatch)
                for decision in self._decisions(position)
            )
            for first in range(start, start + self.clips_per_update, self.clips_per_microbatch)
        ]
        end = start + self.clips_per_update
        return B2UpdatePlan(
            update_idx=number,
            microbatches=tuple(microbatches),
            n_valid_decisions=sum(len(m) for m in microbatches),
            start_consumed_histories=start,
            end_consumed_histories=end,
            effective_epoch_end=end / len(self.clips),
        )


# --- Training -----------------------------------------------------------------------------------------------------


def build_policy(
    run_cfg: dict[str, Any],
    cfg: dict[str, Any],
    *,
    d_vis: int,
    device: str | None = None,
    llm_override: Any = None,
    tokenizer_override: Any = None,
) -> GateB2QwenPolicy:
    return GateB2QwenPolicy.from_config(
        run_cfg,
        cfg,
        d_vis=d_vis,
        device=device,
        llm_override=llm_override,
        tokenizer_override=tokenizer_override,
        init_seed=run_cfg["training"]["seed"],
        projector_builder=build_strip_projector,
    )


def build_optimizer(policy: GateB2QwenPolicy, training: dict[str, Any]) -> Any:
    import torch

    return torch.optim.AdamW(
        policy.parameter_groups(
            lr_projector=training["lr_projector"],
            lr_motor_head=training["lr_motor_head"],
            lr_motor_lora=training["lr_motor_lora"],
        ),
        weight_decay=training["weight_decay"],
    )


def run_update(
    policy: GateB2QwenPolicy,
    plan: B2UpdatePlan,
    features: dict[str, np.ndarray],
    run_cfg: dict[str, Any],
    optimizer: Any,
    scheduler: Any,
    *,
    measure_visual_rms: bool = False,
) -> dict[str, Any]:
    training = run_cfg["training"]
    return _step_one_update_plan(
        policy,
        plan,
        features,
        offset_scale_mm=run_cfg["model"]["offset_scale_mm"],
        offset_weight=training["loss_offset_weight"],
        smooth_l1_beta=training["smooth_l1_beta"],
        optimizer=optimizer,
        scheduler=scheduler,
        grad_clip=training["grad_clip"],
        measure_visual_rms=measure_visual_rms,
        shared_visual_prefix=training["shared_visual_prefix"],
        return_decisions=True,
    )


def library_versions() -> dict[str, Any]:
    import torch
    import transformers

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "source_archive_sha256": os.environ.get("B3_SRC_TAR_SHA256"),
    }


def summarize_interval(plans: list[B2UpdatePlan], stats: list[dict[str, Any]]) -> dict[str, Any]:
    """Training scores over several updates. The official push is the regression output; classification is extra."""
    rows = []
    for plan, stat in zip(plans, stats, strict=True):
        decisions = [decision for microbatch in plan.microbatches for decision in microbatch]
        for decision, outcome in zip(decisions, stat["decisions"], strict=True):
            action, push_mm = snap_offset_mm_to_grid(outcome["offset_mm"], decision.action_offsets_mm)
            rows.append(
                {
                    "kind": decision.kind,
                    "push_mm": push_mm,
                    "success": decision.action_success[action],
                    "success_classification": decision.action_success[int(outcome["chosen_idx"])],
                    "offset_error_mm": abs(outcome["offset_mm"] - outcome["target_mm"]),
                    "loss_action": outcome["loss_action"],
                    "loss_offset": outcome["loss_offset"],
                }
            )
    means = ("success", "success_classification", "offset_error_mm", "loss_action", "loss_offset")

    def average(part: list[dict[str, Any]]) -> dict[str, float]:
        return {name: float(np.mean([row[name] for row in part])) for name in means}

    _, counts = np.unique([row["push_mm"] for row in rows], return_counts=True)
    return {
        **average(rows),
        "loss_total": float(np.mean([stat["loss_total"] for stat in stats])),
        "per_kind": {kind: average([r for r in rows if r["kind"] == kind]) for kind in sorted({r["kind"] for r in rows})},
        "different_pushes": len(counts),
        "most_common_push": float(counts.max() / len(rows)),
        "clipped_updates": float(np.mean([stat["clipped"] for stat in stats])),
    }


def check_language_model(policy: GateB2QwenPolicy, frozen_digest: str, text_logits: Any) -> dict[str, Any]:
    """The frozen weights and the answers of the language model without motor-LoRA must be exactly the same as before."""
    change = (policy.forward_text_logits(TEXT_CHECK).float().cpu() - text_logits).abs().max()
    return {
        "weights_unchanged": policy.compute_frozen_llm_weight_digest() == frozen_digest,
        "max_text_logit_change": float(change),
    }


def _drop_repeated_metrics(path: Path, update: int, total: int) -> None:
    """Everything after the checkpoint is done again, and so is the last point of the curve: it would count twice."""
    if path.exists():
        last_curve = ("curve", total)
        kept = [row for row in read_jsonl(path) if row["update"] <= update and (row["event"], row["update"]) != last_curve]
        path.write_text("".join(json.dumps(row) + "\n" for row in kept), encoding="utf-8")


def train_b3_policy(
    run_cfg: dict[str, Any],
    cfg: dict[str, Any],
    *,
    run_dir: Path,
    policy: GateB2QwenPolicy,
    scenes: dict[str, list[dict[str, Any]]],
    features: dict[str, dict[str, np.ndarray]],
    feature_hashes: dict[str, str],
    stop_at_update: int | None = None,
    on_checkpoint_saved: Callable[[], None] | None = None,
) -> dict[str, Any] | None:
    """Train, or continue from the latest checkpoint. Returns the final report, or None when stopped before the end.

    `scenes` and `features` have the keys "train" and "val". The final weights are evaluated, never the best
    intermediate ones. A report with `valid: false` says nothing about the policy.
    """
    import torch

    training, evaluation = run_cfg["training"], run_cfg["evaluation"]
    total = training["total_updates"]
    last = total if stop_at_update is None else min(stop_at_update, total)
    run_dir.mkdir(parents=True, exist_ok=True)
    stream = QuestionStream(scenes["train"], cfg, training)
    optimizer = build_optimizer(policy, training)
    scheduler = _build_warmup_cosine_scheduler(
        optimizer, total_updates=total, warmup_updates=round(training["warmup_ratio"] * total)
    )
    frozen_digest = policy.compute_frozen_llm_weight_digest()
    text_logits = policy.forward_text_logits(TEXT_CHECK).float().cpu()

    # Everything that must be the same before a run may continue from a checkpoint.
    identity = {
        "run_config": run_cfg,
        "dataset_hash": dataset_hash(cfg),
        "feature_hashes": feature_hashes,
        "frozen_llm_weight_digest": frozen_digest,
    }
    done = 0
    found = find_checkpoint(run_dir / "checkpoints")
    if found is not None:
        folder, latest = found
        state = torch.load(folder / "trainer_state.pt", map_location="cpu", weights_only=False)
        if state["identity"] != identity:
            raise ValueError("The checkpoint belongs to another config, dataset or language model.")
        if state["update"] != latest["update"]:
            raise ValueError("The checkpoint mixes files of different updates.")
        policy.load_checkpoint(folder)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        done = state["update"]
        _drop_repeated_metrics(run_dir / "metrics.jsonl", done, total)
        print(f"[b3-train] continues after update {done}", flush=True)
    else:
        (run_dir / "metrics.jsonl").unlink(missing_ok=True)
        meta = {**identity, "versions": library_versions(), "parameters": policy.trainable_parameter_audit()}
        (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    def log(record: dict[str, Any]) -> None:
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

    def save_checkpoint(update: int) -> None:
        def save_files(folder: Path) -> None:
            policy.save_checkpoint(folder, extra_meta={"update": update})
            state = {
                "identity": identity,
                "update": update,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }
            torch.save(state, folder / "trainer_state.pt")

        write_checkpoint(run_dir / "checkpoints", update, save_files)
        if on_checkpoint_saved is not None:
            on_checkpoint_saved()

    def log_curve_point(update: int) -> None:
        point = evaluate_curve_point(policy, run_cfg, cfg, scenes, features, run_dir=run_dir, update=update)
        log({"event": "curve", "update": update, **point})
        shown = {name: point["val"][name] for name in ("success", "quartets_known", "quartets_new", "color_and_motion")}
        shown["train success"] = point["train"]["success"]
        shown["success with classes"] = point["val_classes"]["success"]
        print(f"[b3-curve] {update}/{total}: {json.dumps({k: round(v, 3) for k, v in shown.items()})}", flush=True)

    seconds = {"updates": 0.0, "evaluation": 0.0, "checkpoints": 0.0}
    interval: tuple[list[B2UpdatePlan], list[dict[str, Any]]] = ([], [])
    policy.train_mode()
    for number in range(done + 1, last + 1):
        should_log = number == 1 or number % training["log_every_updates"] == 0 or number == last
        started = time.perf_counter()
        plan = stream.update(number)
        stats = run_update(
            policy, plan, features["train"], run_cfg, optimizer, scheduler, measure_visual_rms=should_log
        )
        seconds["updates"] += time.perf_counter() - started
        interval[0].append(plan)
        interval[1].append(stats)
        if should_log:
            scores = summarize_interval(*interval)
            mean_seconds = seconds["updates"] / (number - done)
            # Gradient norms, learning rates and visual tokens at the limit describe this one update.
            this_update = {k: v for k, v in stats.items() if k != "decisions" and v is not None and k not in scores}
            log(
                {
                    "event": "train",
                    "update": number,
                    "epoch": plan.effective_epoch_end,
                    "updates_in_interval": len(interval[0]),
                    "mean_update_seconds": mean_seconds,
                    "remaining_update_seconds": mean_seconds * (total - number),
                    **read_peak_gpu_memory_gb(),
                    **scores,
                    "this_update": this_update,
                }
            )
            print(
                f"[b3-train] {number}/{total}: loss={scores['loss_total']:.3f}, success={scores['success']:.2f}, "
                f"error={scores['offset_error_mm']:.1f} mm, {mean_seconds:.2f} s per update",
                flush=True,
            )
            interval = ([], [])
        if number in evaluation["curve_updates"] and number < total:
            started = time.perf_counter()
            log_curve_point(number)
            policy.train_mode()
            seconds["evaluation"] += time.perf_counter() - started
        if number % training["checkpoint_every_updates"] == 0 or number == last:
            started = time.perf_counter()
            save_checkpoint(number)
            seconds["checkpoints"] += time.perf_counter() - started

    if last < total:
        return None
    started = time.perf_counter()
    log_curve_point(total)
    report = evaluate_final(policy, run_cfg, cfg, scenes, features["val"], run_dir=run_dir)
    report["curve_change"] = curve_change(run_cfg, cfg, run_dir)
    seconds["evaluation"] += time.perf_counter() - started
    report["language_model"] = check_language_model(policy, frozen_digest, text_logits)
    report["seconds_in_this_process"] = {name: round(value, 1) for name, value in seconds.items()}
    report["invalid_reasons"] = find_invalid_reasons(run_cfg, report, read_jsonl(run_dir / "metrics.jsonl"))
    report["valid"] = not report["invalid_reasons"]
    (run_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _all_finite(value: Any) -> bool:
    if isinstance(value, dict):
        return all(_all_finite(v) for v in value.values())
    if isinstance(value, list):
        return all(_all_finite(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def find_invalid_reasons(run_cfg: dict[str, Any], report: dict[str, Any], metrics: list[dict[str, Any]]) -> list[str]:
    """Why this run may not be used, whatever its scores are."""
    reasons = count_errors(run_cfg, report["official"])
    if not report["language_model"]["weights_unchanged"]:
        reasons.append("A frozen weight of the language model changed.")
    if report["language_model"]["max_text_logit_change"] != 0.0:
        reasons.append("The language model without motor-LoRA gives other answers than before the training.")
    total = run_cfg["training"]["total_updates"]
    trained = sum(row["updates_in_interval"] for row in metrics if row["event"] == "train")
    if trained != total:
        reasons.append(f"{trained} updates are logged, expected {total}.")
    curve = [row["update"] for row in metrics if row["event"] == "curve"]
    if curve != [*run_cfg["evaluation"]["curve_updates"], total]:
        reasons.append(f"The learning curve has the updates {curve}.")
    if not _all_finite(report) or not _all_finite(metrics):
        reasons.append("A score or training statistic is not finite.")
    return reasons


def load_run_data(
    run_cfg: dict[str, Any], cfg: dict[str, Any], splits: tuple[str, ...] = ("train", "val")
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, np.ndarray]], dict[str, str]]:
    """Return `(scenes, features, hashes of the feature files)` of the registered data."""
    scenes = {split: load_labels(run_cfg, cfg, split) for split in splits}
    features, hashes = {}, {}
    for split in splits:
        features[split], index = load_features(cfg, split)
        hashes[f"{split}_features"] = index["features_sha256"]
        hashes[f"{split}_index"] = sha256_file(features_dir(cfg, split) / "index.json")
    return scenes, features, hashes
