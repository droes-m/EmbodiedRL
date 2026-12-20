#!/usr/bin/env python3
"""B3.4-1: can Qwen3.5 with motor-LoRA learn 152 questions about 16 clips by heart, with the three zones apart?

The pilot gave "the bottom zone" and "the middle zone" the same push on 512 of 600 validation clips, so even a perfect
reading of the instruction did not help it (Astra's replay, 17 December 2026). Before a full run, this small set shows
whether the motor output of the new policy can separate the zones at all. It trains with naming (B3.4 variant B).

Eight training relation scenes chosen by Astra (every colour in every place), both motions: 16 clips with 3 colour,
3 place and 2 to 4 relation questions (the held-out relations are never in train). All limits use the regression output
and were fixed before the first run (`overfit.limits`). The training stops at the first evaluation where everything
passes, at `max_updates`, or when the time of the stage runs short. The two controls also run once after a failure.

Kept for later analysis, written while it runs (and copied to `--mirror-dir`): every prediction of every evaluation
(push, 49 logits, three name log probabilities), the hidden states before and at the motor token, every update (loss
parts, gradient norms per group), and the trained parameters.

At update 0 and at the end, the 104 colour and relation questions are also asked in two phrasings that the original
model answers well (`overfit.diagnostic_phrasings`, B3.3b P1 and P3), with and without the LoRA: can the motor output use
knowledge it was not trained on? Only reported; the decision stays on the trained question.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
import yaml

from embodied_rl.b2.train import read_peak_gpu_memory_gb
from embodied_rl.b3.evaluate import NO_INSTRUCTION, video_of_other_motion
from embodied_rl.b3.qwen35 import question_text
from embodied_rl.b3.qwen35_policy import NAMED_KINDS
from embodied_rl.b3.qwen35_train import (
    build_optimizer,
    encode_items,
    instruction_of,
    load_overfit_set,
    load_policy,
    make_decisions,
    overfit_scores,
    overfit_update,
    predict,
    restore_state,
    run_update,
    trainable_digest,
    trainable_state,
)
from embodied_rl.b3.scenes import action_offsets_mm
from embodied_rl.b3.scores import score_items
from embodied_rl.b3.train import library_versions
from gate_b3_qwen35 import check_transformers_version
from kernels_b3_qwen35 import FallbackWarnings

LINEAR_ATTENTION_FALLBACK = "chunk_gated_delta_rule"  # Without flash-linear-attention: far too slow and large to train.


def below_limits(point: dict[str, Any], limits: dict[str, float]) -> list[str]:
    """The first four limits: those of the policy itself, without the two controls."""
    checks = {
        "success": point["success"],
        "full_clips": point["full_clips"],
        "naming": point["naming"],
        **{f"success_{zone}": value for zone, value in point["success_per_zone"].items()},
    }
    wanted = {**limits, **{f"success_{zone}": limits["success_per_zone"] for zone in point["success_per_zone"]}}
    return [name for name, value in checks.items() if value < wanted[name]]


def chosen_micro_batch(run_cfg: dict[str, Any], out_dir: Path) -> int:
    """The microbatch that B3.4-0 chose: that of the config, or the largest smaller one of `fallback_micro_batches`
    that fitted in memory. The loss of an update does not depend on it: microbatches only accumulate. With
    `overfit.micro_batch_from_kernel_check` false, always that of the config (the exploratory run: microbatch 1)."""
    report = out_dir / "b3_4_kernels.json"
    if not run_cfg["overfit"]["micro_batch_from_kernel_check"] or not report.exists():
        return run_cfg["training"]["micro_batch"]
    chosen = json.loads(report.read_text(encoding="utf-8"))["fla"]["speed"]["micro_batch"]
    if chosen is None:
        raise RuntimeError("No microbatch fitted in memory in B3.4-0.")
    return chosen


def prediction_rows(cfg: dict[str, Any], items: list[Any], prediction: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    records = score_items(cfg, items, prediction["offsets"])
    by_class = score_items(cfg, items, prediction["class_pushes"])
    return [
        {**record, "class_push_mm": c["push_mm"], "class_success": c["success"], "logits": logits.round(4).tolist(),
         "name_log_probs": names.round(5).tolist()}
        for record, c, logits, names in zip(records, by_class, prediction["logits"], prediction["name_log_probs"], strict=True)
    ]  # fmt: skip


def main() -> None:
    import torch

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("configs/gate_b3_4_start.yaml"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/b3/qwen35"))
    ap.add_argument("--mirror-dir", type=Path, help="copy the results here after every evaluation (Drive)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model-path", help="a local copy of a Qwen3.5 model, only for a rehearsal")
    ap.add_argument("--max-updates", type=int, help="fewer updates, only for a rehearsal")
    args = ap.parse_args()
    started = time.perf_counter()
    run_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    check_transformers_version(run_cfg)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    spec, training = run_cfg["overfit"], dict(run_cfg["training"])
    training["micro_batch"] = chosen_micro_batch(run_cfg, out)
    max_updates = args.max_updates or spec["max_updates"]
    # Leave time for the last evaluation, both controls, the confirmation and the copies.
    time_budget = run_cfg["stage_max_seconds"]["b3_4_overfit"] - spec["reserve_seconds"]
    fallbacks = FallbackWarnings()
    logging.getLogger("transformers").addHandler(fallbacks)

    def mirror() -> None:
        if args.mirror_dir is None:
            return
        args.mirror_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(out.iterdir()):
            if path.is_file() and not path.name.startswith("."):
                temporary = args.mirror_dir / f".{path.name}.tmp"
                shutil.copy2(path, temporary)
                temporary.replace(args.mirror_dir / path.name)

    def save(name: str, content: dict[str, Any]) -> None:
        (out / name).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
        mirror()

    cfg, scenes, items, split_dir = load_overfit_set(run_cfg)
    decisions = make_decisions(cfg, items)
    policy = load_policy(run_cfg, device=args.device, model_path=args.model_path)
    videos = encode_items(policy, items, split_dir)
    initial_digest = trainable_digest(policy)
    text_before = policy.text_logits()
    lora_before = [p.detach().clone() for p in policy.lora_parameters()]
    setup_seconds = time.perf_counter() - started
    optimizer, scheduler = build_optimizer(policy, training)
    scale = run_cfg["policy"]["offset_scale_mm"]
    instructions = [instruction_of(cfg, item) for item in items]
    clip_ids = [item.history_id for item in items]
    other_motion = video_of_other_motion(scenes)

    def run_prediction(texts: list[str], video_ids: list[str], *, batch_size: int, hidden: bool = False) -> dict[str, np.ndarray]:
        return predict(
            policy, videos, texts, video_ids, batch_size=batch_size, offset_scale_mm=scale,
            class_offsets_mm=action_offsets_mm(cfg), return_hidden=hidden,
        )  # fmt: skip

    def controls(point: dict[str, Any]) -> None:
        """Does the policy use the instruction and the motion, or did it learn the clips?"""
        batch = spec["eval_batch_size"]
        without = overfit_scores(cfg, items, run_prediction([NO_INSTRUCTION] * len(items), clip_ids, batch_size=batch))
        opposite = overfit_scores(cfg, items, run_prediction(instructions, [other_motion[c] for c in clip_ids], batch_size=batch))
        point["loss_without_instruction"] = point["success"] - without["success"]
        point["loss_with_other_motion"] = point["success"] - opposite["success"]
        point["controls_below_limit"] = [
            name for name in ("loss_without_instruction", "loss_with_other_motion") if point[name] < spec["limits"][name]
        ]

    named = [i for i, item in enumerate(items) if item.question["kind"] in NAMED_KINDS]

    def phrasings(label: str) -> dict[str, Any]:
        """The named questions in the diagnostic phrasings, with and without the LoRA: name, push and hidden states."""
        tick, found = time.perf_counter(), {}
        texts = {"questions": spec["diagnostic_phrasings"]}
        chosen = [items[i] for i in named]
        for phrasing in ("direct", "target"):
            questions = [question_text(texts, cfg, item.question, phrasing) for item in chosen]
            for lora in (True, False):
                name = f"{phrasing}_{'lora' if lora else 'no_lora'}"
                prediction = predict(
                    policy, videos, questions, [clip_ids[i] for i in named], batch_size=spec["eval_batch_size"],
                    offset_scale_mm=scale, class_offsets_mm=action_offsets_mm(cfg), adapter_enabled=lora,
                    return_hidden=True, prompt="{instruction}",
                )  # fmt: skip
                rows = prediction_rows(cfg, chosen, prediction)
                with (out / f"phrasing_{name}_{label}.jsonl").open("w", encoding="utf-8") as file:
                    file.writelines(json.dumps({**row, "question": q}) + "\n" for row, q in zip(rows, questions, strict=True))
                np.savez_compressed(out / f"hidden_{name}_{label}.npz", name=prediction["hidden_name"], motor=prediction["hidden_motor"])
                right_name = prediction["name_log_probs"].argmax(axis=1) == np.array([item.question["answer"] for item in chosen])
                found[name] = {
                    "naming": float(right_name.mean()),
                    "success": float(np.mean([row["success"] for row in rows])),
                    "success_with_classes": float(np.mean([row["class_success"] for row in rows])),
                    **{f"{kind}_{what}": float(np.mean([v for v, item in zip(values, chosen, strict=True) if item.question["kind"] == kind]))
                       for kind in NAMED_KINDS for what, values in (("naming", right_name), ("success", [row["success"] for row in rows]))},
                }  # fmt: skip
        found["seconds"] = time.perf_counter() - tick
        print(f"[b3-overfit] phrasings at {label}: {json.dumps(found)}", flush=True)
        return found

    def evaluate(number: int) -> dict[str, Any]:
        tick = time.perf_counter()
        prediction = run_prediction(instructions, clip_ids, batch_size=spec["eval_batch_size"], hidden=True)
        with (out / f"predictions_update_{number:03d}.jsonl").open("w", encoding="utf-8") as file:
            file.writelines(json.dumps(row) + "\n" for row in prediction_rows(cfg, items, prediction))
        np.savez_compressed(out / f"hidden_update_{number:03d}.npz", name=prediction["hidden_name"], motor=prediction["hidden_motor"])
        point = {"update": number, **overfit_scores(cfg, items, prediction)}
        point["below_limit"] = below_limits(point, spec["limits"])
        if not point["below_limit"]:  # The controls matter only once the policy itself passes.
            controls(point)
        point["seconds"] = time.perf_counter() - tick
        print(f"[b3-overfit] {json.dumps(point)}", flush=True)
        return point

    evaluations, update_seconds = [evaluate(0)], []
    phrasing_results = {"update_000": phrasings("update_000")}
    save("overfit_progress.json", {"evaluations": evaluations, "phrasings": phrasing_results})
    passed, stopped_for_time = False, False
    policy.train_mode()
    for number in range(1, max_updates + 1):
        tick = time.perf_counter()
        batch = overfit_update(decisions, number, spec["decisions_per_update"], training["seed"])
        stats = {"update": number, **run_update(policy, batch, videos, training, optimizer, scheduler, offset_scale_mm=scale)}
        update_seconds.append(time.perf_counter() - tick)
        with (out / "updates.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps({**stats, "seconds": update_seconds[-1]}) + "\n")
        if number == 1 and args.device == "cuda" and any(LINEAR_ATTENTION_FALLBACK in m for m in fallbacks.messages):
            raise RuntimeError("flash-linear-attention is not used; the PyTorch reference cannot train this model.")
        if number % spec["log_every"] == 0 or number == 1:
            print(f"[b3-overfit] update {number}: {json.dumps(stats)}, {update_seconds[-1]:.1f} s", flush=True)
        since = number - spec["evaluate_from"]
        out_of_time = time.perf_counter() - started > time_budget
        if (since >= 0 and since % spec["evaluate_every"] == 0) or number == max_updates or out_of_time:
            point = evaluate(number)
            evaluations.append(point)
            save("overfit_progress.json", {"evaluations": evaluations, "phrasings": phrasing_results})
            policy.train_mode()
            passed = not point["below_limit"] and not point["controls_below_limit"]
            stopped_for_time = out_of_time and not passed
            if passed or out_of_time:
                break

    final = evaluations[-1]
    if "controls_below_limit" not in final:  # Also after a failure: what does the policy use so far?
        controls(final)
    phrasing_results[f"update_{final['update']:03d}"] = phrasings(f"update_{final['update']:03d}")

    # The trained parameters, saved and loaded again, must give the same pushes one question at a time.
    torch.save({"state": trainable_state(policy), "update": final["update"]}, out / "trainable.pt")
    with torch.no_grad():
        for p in policy.head_parameters() + policy.lora_parameters():
            p.zero_()
    restore_state(policy, torch.load(out / "trainable.pt", weights_only=False)["state"])
    alone = run_prediction(instructions, clip_ids, batch_size=1)
    alone_scores = overfit_scores(cfg, items, alone)
    with (out / f"predictions_update_{final['update']:03d}.jsonl").open(encoding="utf-8") as file:
        together = [json.loads(line) for line in file]
    confirmation = {
        "success_one_at_a_time": alone_scores["success"],
        "below_limit_one_at_a_time": below_limits(alone_scores, spec["limits"]),
        "max_offset_change_mm": float(np.abs(alone["offsets"] - [row["offset_mm"] for row in together]).max()),
        "same_class_actions": bool((alone["class_pushes"] == [row["class_push_mm"] for row in together]).all()),
    }

    text_change = float((policy.text_logits() - text_before).abs().max())
    checks = {
        "learned_by_heart": passed,
        "confirmed_one_at_a_time_after_reload": passed and not confirmation["below_limit_one_at_a_time"],
        "lora_is_trained": any(not torch.equal(a, b) for a, b in zip(lora_before, policy.lora_parameters(), strict=True)),
        "language_model_weights_unchanged": policy.frozen_weights_unchanged(),
        "language_model_answers_unchanged": text_change == 0.0,
    }
    median_update = float(np.median(update_seconds))
    report = {
        "passed": all(checks.values()),
        "failed_checks": [name for name, ok in checks.items() if not ok],
        "checks": checks,
        "updates": len(update_seconds),
        "stopped_for_time": stopped_for_time,
        "micro_batch": training["micro_batch"],
        "eval_batch_size": spec["eval_batch_size"],
        "initial_trainable_digest": initial_digest,
        "review_decision": run_cfg.get("review_decision"),
        "evaluations": evaluations,
        "phrasings": phrasing_results,
        "confirmation": confirmation,
        "clips": sorted(set(clip_ids)),
        "decisions": len(decisions),
        "setup_seconds": setup_seconds,
        "median_update_seconds": median_update,
        "decisions_per_second": spec["decisions_per_update"] / median_update,
        # A full run of the pilot: 1,500 updates of 16 decisions, without evaluation.
        "full_run_hours_at_this_speed": 1500 * median_update / 3600,
        "max_text_logit_change": text_change,
        "fallback_warnings": sorted(set(fallbacks.messages)),
        **read_peak_gpu_memory_gb(),
        "versions": library_versions(),
    }
    save("overfit.json", report)
    print(f"[b3-overfit] passed={report['passed']} failed={report['failed_checks']} after {len(update_seconds)} updates", flush=True)


if __name__ == "__main__":
    main()
