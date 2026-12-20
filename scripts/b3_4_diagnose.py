#!/usr/bin/env python3
"""B3.4-0 diagnosis: why did a batch of four questions give other gradients than the same questions one by one, after
20 updates with flash-linear-attention (head norm ratio 0.243, a tensor with cosine -0.97)? Approved by Astra on
17 December 2026; the bounds and the decision rule below were fixed before the run.

The `fla` process trains 20 AdamW updates as in B3.4-0 and saves the trainable weights with the optimizer state
(`trained.pt`). The `torch` process (PyTorch reference) loads exactly that state; both check its hash and that of the
video tokens. Then both measure, with the trained weights:

1. `mixed`: the four questions of B3.4-0 (two prompt lengths) together against one by one: outputs and gradients, with
   per group (motor token, rest of the motor head, LoRA) how much the single gradients cancel (R) and the error of the
   batch relative to their total size (E). The single gradients also compare `fla` with `torch` one question at a time.
2. `same_length`: four other clips with the same prompt length: batch size without padding.
3. `padded`: each question of `mixed` alone, without and with four extra masked tokens: padding on exactly the same
   question, video, target and batch size.
4. Update 21 from the saved optimizer state, in microbatches of 4 and of 1: does the difference change the step?

Pre-registered rule (`b3_4_diagnose.json`, `verdict`):
- `blocked`: a hash differs, fla falls back to PyTorch, fla differs from torch one question at a time, or padding on one
  question fails with fla but not with torch.
- `micro_batch_4`: every batch and padding check passes (with R < 0.2: E <= 0.10 and E of fla at most twice that of
  torch, or 0.02); B3.4-1 may start as configured, with the new bounds.
- `micro_batch_1`: fla is right one question at a time, but batching is not: B3.4-1 trains and evaluates one question
  at a time, which removes padding between questions altogether (Astra's fallback; about as fast).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
from pathlib import Path
import subprocess
import sys
from typing import Any

import yaml

from b3_4_kernels import (
    GROUPS,
    LINEAR_ATTENTION_FALLBACK,
    VARIANTS,
    backward,
    batch_against_singles,
    cancellation,
    compare,
    cosine_and_ratio,
    gradient_differences,
    gradients_ok,
    output_differences,
    outputs_of,
    padding_decisions,
    take_gradients,
)


def digest(tensors: list[Any]) -> str:
    found = hashlib.sha256()
    for tensor in tensors:
        found.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
    return found.hexdigest()


def same_length_decisions(policy: Any, decisions: list[Any]) -> list[Any]:
    """Four different clips with the most common prompt length, preferably with different motions and targets."""
    by_length: dict[int, list[Any]] = {}
    for d in decisions:
        by_length.setdefault(len(policy._tokens(d.instruction)["input_ids"]), []).append(d)
    pool = max(by_length.values(), key=len)
    chosen: list[Any] = []
    for new_kind_only in (True, False):
        for d in pool:
            kinds = {(c.variant_dir, c.goal_idx) for c in chosen}
            if len(chosen) < 4 and d.history_id not in {c.history_id for c in chosen} and (not new_kind_only or (d.variant_dir, d.goal_idx) not in kinds):
                chosen.append(d)
    if len(chosen) < 4:
        raise ValueError("No four clips with the same prompt length.")
    return chosen


def padded_single(policy: Any, decision: Any, videos: dict[str, Any], run_cfg: dict[str, Any], extra: int) -> dict[str, Any]:
    """One question without and with `extra` masked tokens after it."""
    import torch

    training, scale = run_cfg["training"], run_cfg["policy"]["offset_scale_mm"]
    policy.eval_mode()
    with torch.inference_mode():
        plain, padded = (outputs_of(policy, [decision], videos, scale, extra_padding=e) for e in (0, extra))
    policy.train_mode()
    take_gradients(policy)
    gradients = []
    for e in (0, extra):
        backward(policy, [decision], videos, training, scale, divide_by=1, extra_padding=e)
        gradients.append(take_gradients(policy))
    return {"plain": plain, "padded": padded, "plain_gradients": gradients[0], "padded_gradients": gradients[1]}


def step_change(policy: Any, batch: list[Any], videos: dict[str, Any], run_cfg: dict[str, Any], saved: dict[str, Any], micro_batch: int) -> dict[str, Any]:
    """Update 21 from the saved weights and optimizer state: how far each part moves."""
    import torch

    from embodied_rl.b3.qwen35_train import build_optimizer, restore_state, run_update

    training = {**run_cfg["training"], "micro_batch": micro_batch}
    restore_state(policy, saved["trainable"])
    optimizer, scheduler = build_optimizer(policy, training)
    optimizer.load_state_dict(copy.deepcopy(saved["optimizer"]))
    scheduler.load_state_dict(saved["scheduler"])
    parts = policy.parameter_parts()
    before = {part: [p.detach().clone() for p in params] for part, params in parts.items()}
    policy.train_mode()
    stats = run_update(policy, batch, videos, training, optimizer, scheduler, offset_scale_mm=run_cfg["policy"]["offset_scale_mm"])
    change = {
        part: torch.cat([(p.detach() - old).double().flatten().cpu() for p, old in zip(params, before[part], strict=True)])
        for part, params in parts.items()
    }  # fmt: skip
    restore_state(policy, saved["trainable"])
    return {"change": change, "stats": stats}


def run_variant(name: str, run_cfg: dict[str, Any], args: argparse.Namespace) -> None:
    import torch

    from kernels_b3_qwen35 import FallbackWarnings

    fallbacks = FallbackWarnings()
    logging.getLogger("transformers").addHandler(fallbacks)
    from embodied_rl.b3.qwen35_train import (
        build_optimizer,
        encode_items,
        load_overfit_set,
        load_policy,
        make_decisions,
        overfit_update,
        restore_state,
        run_update,
        trainable_state,
    )

    spec, training = run_cfg["diagnose"], run_cfg["training"]
    tolerances = run_cfg["kernel_check"]["tolerances"]
    per_update = run_cfg["overfit"]["decisions_per_update"]
    cfg, _, items, split_dir = load_overfit_set(run_cfg)
    decisions = make_decisions(cfg, items)
    policy = load_policy(run_cfg, device=args.device, model_path=args.model_path)
    videos = encode_items(policy, items, split_dir)
    saved_path = args.out_dir / "trained.pt"
    if name == "fla":
        optimizer, scheduler = build_optimizer(policy, training)
        policy.train_mode()
        updates = [
            run_update(policy, overfit_update(decisions, number, per_update, training["seed"]), videos, training,
                       optimizer, scheduler, offset_scale_mm=run_cfg["policy"]["offset_scale_mm"])
            for number in range(1, spec["updates"] + 1)
        ]  # fmt: skip
        torch.save(
            {"trainable": trainable_state(policy), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
             "trainable_digest": digest(trainable_state(policy)), "updates": updates},
            saved_path,
        )  # fmt: skip
        del optimizer, scheduler
    saved = torch.load(saved_path, weights_only=False, map_location=args.device)
    restore_state(policy, saved["trainable"])
    report: dict[str, Any] = {
        "variant": name,
        "trainable_digest": digest(trainable_state(policy)),
        "saved_trainable_digest": saved["trainable_digest"],
        "video_digest": digest([videos[key] for key in sorted(videos)]),
    }
    mixed, same = padding_decisions(policy, decisions), same_length_decisions(policy, decisions)
    raw: dict[str, Any] = {"mixed": batch_against_singles(policy, mixed, videos, run_cfg)}
    raw["same_length"] = batch_against_singles(policy, same, videos, run_cfg)
    raw["padded"] = [padded_single(policy, d, videos, run_cfg, spec["extra_padding"]) for d in mixed]
    batch = overfit_update(decisions, spec["updates"] + 1, per_update, training["seed"])
    raw["step"] = {str(size): step_change(policy, batch, videos, run_cfg, saved, size) for size in (4, 1)}

    for key, chosen in (("mixed", mixed), ("same_length", same)):
        found = raw[key]
        report[key] = {
            "clips": [d.history_id for d in chosen],
            "lengths": [len(policy._tokens(d.instruction)["input_ids"]) for d in chosen],
            "targets": [[d.variant_dir, d.goal_idx, d.kind, d.offset_target_mm] for d in chosen],
            "outputs": output_differences(found["alone"], found["together"], tolerances),
            "gradients": cancellation(found["batch_gradients"], found["single_gradients"], tolerances),
        }
    report["padded"] = []
    for found in raw["padded"]:
        gradients = gradient_differences(found["plain_gradients"], found["padded_gradients"], tolerances)
        outputs = output_differences(found["plain"], found["padded"], tolerances)
        report["padded"].append({"outputs": outputs, "gradients": gradients, "within_tolerance": outputs["within_tolerance"] and gradients_ok(gradients, tolerances)})
    step = {size: raw["step"][size]["change"] for size in raw["step"]}
    report["step_micro_batch_4_against_1"] = {part: cosine_and_ratio(step["1"][part], step["4"][part]) for part in step["1"]}
    report["step_stats"] = {size: raw["step"][size]["stats"] for size in raw["step"]}
    report["fallback_warnings"] = sorted(set(fallbacks.messages))
    report["linear_attention_fallback"] = any(LINEAR_ATTENTION_FALLBACK in m for m in fallbacks.messages)
    raw["step"] = step
    torch.save(raw, args.out_dir / f"diagnose_{name}.pt")
    (args.out_dir / f"diagnose_{name}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    shown = {key: report[key] for key in ("trainable_digest", "video_digest", "step_micro_batch_4_against_1")}
    print(f"[b3-diagnose] {name}: {json.dumps(shown)}", flush=True)


def one_by_one(reference: dict[str, Any], other: dict[str, Any], run_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """`fla` against `torch` per question of `mixed`, alone: outputs, losses and gradients."""
    tolerances, weight = run_cfg["kernel_check"]["tolerances"], run_cfg["training"]["naming_weight"]

    def question(raw: dict[str, Any], i: int) -> dict[str, Any]:
        alone = raw["mixed"]["alone"]
        return {
            **{key: alone[key][i : i + 1] for key in alone},
            "losses": raw["mixed"]["single_losses"][i],
            "gradients": raw["mixed"]["single_gradients"][i],
        }

    return [compare(question(reference, i), question(other, i), tolerances, weight) for i in range(len(reference["mixed"]["single_losses"]))]


def summarise(reports: dict[str, dict[str, Any]], raw: dict[str, dict[str, Any]], run_cfg: dict[str, Any], errors: dict[str, str]) -> dict[str, Any]:
    """The pre-registered rule of the docstring."""
    fla, reference = reports.get("fla"), reports.get("torch")
    summary: dict[str, Any] = {"errors": errors}
    blocked = [f"{name} failed ({error})" for name, error in errors.items()]
    if fla is None or reference is None:
        summary.update({"verdict": "blocked", "reasons": blocked})
        return summary
    if len({r["trainable_digest"] for r in (fla, reference)} | {fla["saved_trainable_digest"]}) != 1:
        blocked.append("fla and torch did not use the same trained weights.")
    if fla["video_digest"] != reference["video_digest"]:
        blocked.append("fla and torch did not use the same video tokens.")
    if fla["linear_attention_fallback"]:
        blocked.append("flash-linear-attention was not used.")

    questions = one_by_one(raw["torch"], raw["fla"], run_cfg)
    summary["fla_against_torch_one_by_one"] = questions
    if not all(all(q["within_tolerance"].values()) for q in questions):
        blocked.append("fla differs from torch one question at a time.")

    padding = {name: all(p["within_tolerance"] for p in reports[name]["padded"]) for name in ("fla", "torch")}
    summary["padding_on_one_question_ok"] = padding
    if not padding["fla"] and padding["torch"]:
        blocked.append("Padding on one question fails with fla only.")

    batching = {}
    for key in ("mixed", "same_length"):
        groups_fla, groups_torch = fla[key]["gradients"]["groups"], reference[key]["gradients"]["groups"]
        comparable = {
            group: groups_fla[group]["cancellation_ratio"] >= run_cfg["kernel_check"]["tolerances"]["min_cancellation_ratio"]
            or groups_fla[group]["relative_error"] <= max(2 * groups_torch[group]["relative_error"], 0.02)
            for group in GROUPS
        }  # fmt: skip
        batching[key] = {
            "fla_outputs": fla[key]["outputs"]["within_tolerance"],
            "fla_gradients": fla[key]["gradients"]["within_tolerance"],
            "torch_outputs": reference[key]["outputs"]["within_tolerance"],
            "torch_gradients": reference[key]["gradients"]["within_tolerance"],
            "fla_comparable_to_torch": comparable,
        }
    summary["batching"] = batching
    batching_ok = padding["fla"] and all(
        b["fla_outputs"] and b["fla_gradients"] and all(b["fla_comparable_to_torch"].values()) for b in batching.values()
    )
    step_fla, step_torch = raw["fla"]["step"], raw["torch"]["step"]
    summary["step"] = {
        "fla_micro_batch_4_against_1": fla["step_micro_batch_4_against_1"],
        "torch_micro_batch_4_against_1": reference["step_micro_batch_4_against_1"],
        "fla_against_torch_micro_batch_1": {part: cosine_and_ratio(step_torch["1"][part], step_fla["1"][part]) for part in step_fla["1"]},
    }
    summary["reasons"] = blocked
    summary["verdict"] = "blocked" if blocked else ("micro_batch_4" if batching_ok else "micro_batch_1")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("configs/gate_b3_4_diagnose.yaml"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/b3/qwen35"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model-path", help="a local copy of a Qwen3.5 model, only for a rehearsal")
    ap.add_argument("--variant", choices=sorted(VARIANTS), help="run one variant in this process")
    args = ap.parse_args()
    run_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.variant is not None:
        from kernels_b3_qwen35 import block_imports

        block_imports(VARIANTS[args.variant])  # Before transformers is imported.
        from gate_b3_qwen35 import check_transformers_version

        check_transformers_version(run_cfg)
        run_variant(args.variant, run_cfg, args)
        return

    import torch

    errors, reports, raw = {}, {}, {}
    for name in ("fla", "torch"):  # fla first: it trains the weights that torch loads.
        command = [sys.executable, __file__, "--variant", name, "--config", str(args.config), "--out-dir", str(args.out_dir), "--device", args.device]
        if args.model_path:
            command += ["--model-path", args.model_path]
        code = subprocess.run(command).returncode
        if code != 0:
            errors[name] = f"exit code {code}"
            break
        reports[name] = json.loads((args.out_dir / f"diagnose_{name}.json").read_text(encoding="utf-8"))
        raw[name] = torch.load(args.out_dir / f"diagnose_{name}.pt", weights_only=False)
    summary = summarise(reports, raw, run_cfg, errors)
    (args.out_dir / "b3_4_diagnose.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[b3-diagnose] verdict={summary['verdict']} reasons={summary['reasons']}", flush=True)
    if errors:
        raise SystemExit(f"The diagnosis did not complete: {errors}")


if __name__ == "__main__":
    main()
