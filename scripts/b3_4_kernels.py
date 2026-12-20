#!/usr/bin/env python3
"""B3.4-0: does flash-linear-attention compute the same as the PyTorch reference, also the gradients of the policy?
And what does a real AdamW update of the B3.4 policy cost? B3.4-1 starts only when this script ends without error.

Each variant runs in its own process, because transformers chooses the implementation when it imports the model code:
`torch` cannot import `fla` (the reference), `fla` can. Both use the same policy, seed and decision, with gradient
checkpointing, so that the reference fits in memory with one decision. Per variant (`kernels_<variant>.pt`, `.json`):

1. One decision forward and backward: classes, push, names, every loss part and every trainable gradient.
2. Padding: four different clips of mixed prompt length, in one batch and one by one: outputs and accumulated gradients.

Only `fla`, starting each part from the same initial weights:

3. The gradient of the motor loss and of the weighted naming loss apart, and their cosine, on three updates of the
   overfit set (eight clips each).
4. Time and peak memory of updates with 1, 2 and 4 decisions per microbatch (out of memory is recorded, not fatal).
5. `updates` real AdamW updates of 16 decisions, as in B3.4-1; then padding and loss balance again, with the LoRA active.

The summary `b3_4_kernels.json` says `go` and why not. No go when: a variant failed (also the reference: then first a
smaller reference test), a value is not finite, a gradient is missing, flash-linear-attention was not used, `fla` and
`torch` or batch and one-by-one differ beyond the tolerances, or no microbatch fits.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import yaml

VARIANTS = {"torch": ("fla", "causal_conv1d"), "fla": ("causal_conv1d",)}  # The modules that may not be imported.
LINEAR_ATTENTION_FALLBACK = "chunk_gated_delta_rule"
GROUPS = ("motor_token", "motor_rest", "lora")  # `Qwen35MotorPolicy.parameter_parts`


def named_parameters(policy: Any) -> dict[str, Any]:
    return {f"{part}.{i}": p for part, params in policy.parameter_parts().items() for i, p in enumerate(params)}


def take_gradients(policy: Any) -> dict[str, Any]:
    """Every trainable gradient (None stays None, so a missing one shows), and clears them."""
    found = {}
    for name, p in named_parameters(policy).items():
        found[name] = None if p.grad is None else p.grad.detach().float().cpu()
        p.grad = None
    return found


def synchronize(device: str) -> None:
    import torch

    if device == "cuda":
        torch.cuda.synchronize()


def backward(
    policy: Any, decisions: list[Any], videos: dict[str, Any], training: dict[str, Any], scale: float, *, divide_by: int,
    extra_padding: int = 0,
) -> dict[str, float]:  # fmt: skip
    """Forward and backward of `decisions` in one batch; the loss is divided by `divide_by` as in an update."""
    import torch

    from embodied_rl.b3.qwen35_policy import decision_losses

    videos_of = torch.stack([videos[d.history_id] for d in decisions])
    output = policy.forward(videos_of, [d.instruction for d in decisions], extra_padding=extra_padding)
    losses = decision_losses(output, decisions, training, scale)
    ((losses["motor"] + training["naming_weight"] * losses["naming"]) / divide_by).backward()
    return {name: float(value) for name, value in losses.items() if name != "named"}


def one_decision(policy: Any, decision: Any, videos: dict[str, Any], training: dict[str, Any], scale: float) -> dict[str, Any]:
    from embodied_rl.b3.qwen35_policy import decision_losses

    policy.train_mode()
    take_gradients(policy)
    output = policy.forward(videos[decision.history_id][None], [decision.instruction])
    losses = decision_losses(output, [decision], training, scale)
    (losses["motor"] + training["naming_weight"] * losses["naming"]).backward()
    return {
        "logits": output.logits.detach().float().cpu(),
        "offset_mm": output.offset_norm.detach().float().cpu() * scale,
        "name_log_probs": output.name_log_probs.detach().float().cpu(),
        "losses": {name: float(value) for name, value in losses.items() if name != "named"},
        "gradients": take_gradients(policy),
    }


def group_vector(gradients: dict[str, Any], group: str, names: list[str]) -> Any:
    """The gradients of `names` (those present on both sides) in one group, as one float64 vector."""
    import torch

    return torch.cat([gradients[name].double().flatten() for name in names if name.startswith(f"{group}.")])


def present_in_both(reference: dict[str, Any], other: dict[str, Any]) -> list[str]:
    return [name for name in reference if reference[name] is not None and other[name] is not None]


def cosine_and_ratio(reference: Any, other: Any) -> dict[str, float]:
    import torch

    wanted, found = float(reference.norm()), float(other.norm())
    return {
        "cosine": float(torch.nn.functional.cosine_similarity(reference, other, dim=0)) if wanted and found else float(wanted == found),
        "norm_ratio": found / wanted if wanted else (1.0 if found == 0 else float("inf")),
    }


def presence(reference: dict[str, Any], other: dict[str, Any]) -> dict[str, list[str]]:
    import torch

    both = present_in_both(reference, other)
    return {
        "missing": sorted(name for name in reference if (reference[name] is None) != (other[name] is None)),
        "not_finite": sorted(n for n in both if not (torch.isfinite(reference[n]).all() and torch.isfinite(other[n]).all())),
    }


def gradient_differences(reference: dict[str, Any], other: dict[str, Any], tolerances: dict[str, float]) -> dict[str, Any]:
    """Cosine and norm ratio per group (the criterion); per tensor with a meaningful gradient only a warning."""
    import torch

    found: dict[str, Any] = presence(reference, other)
    present = present_in_both(reference, other)
    found["groups"] = {group: cosine_and_ratio(group_vector(reference, group, present), group_vector(other, group, present)) for group in GROUPS}
    largest = max(float(reference[name].norm()) for name in present)
    cosines = {
        name: float(torch.nn.functional.cosine_similarity(reference[name].double().flatten(), other[name].double().flatten(), dim=0))
        for name in present if float(reference[name].norm()) > tolerances["meaningful_gradient_fraction"] * largest
    }  # fmt: skip
    found["min_tensor_cosine"] = min(cosines.values())
    found["tensor_warnings"] = sorted(name for name, c in cosines.items() if c < tolerances["warn_tensor_gradient_cosine"])
    return found


def group_ok(stats: dict[str, float], tolerances: dict[str, Any]) -> bool:
    low, high = tolerances["gradient_norm_ratio"]
    return stats["cosine"] >= tolerances["min_group_gradient_cosine"] and low <= stats["norm_ratio"] <= high


def gradients_ok(found: dict[str, Any], tolerances: dict[str, Any]) -> bool:
    return not found["missing"] and not found["not_finite"] and all(group_ok(g, tolerances) for g in found["groups"].values())


def cancellation(batch: dict[str, Any], singles: list[dict[str, Any]], tolerances: dict[str, Any]) -> dict[str, Any]:
    """The gradient of a batch against the sum of the same decisions one by one (each with the loss scale of the batch).

    Per group (Astra, 17 December 2026): R = |sum g_i| / sum |g_i| says how much the single gradients cancel, and
    E = |g_batch - sum g_i| / sum |g_i| the error relative to their total size. With R >= `min_cancellation_ratio` the
    usual cosine and norm ratio hold; below it the ratio may drift, as long as E <= `max_cancelled_error`.
    """
    summed = {name: None if singles[0][name] is None else sum(s[name] for s in singles) for name in singles[0]}
    found: dict[str, Any] = presence(summed, batch)
    present = present_in_both(summed, batch)
    found["groups"] = {}
    for group in GROUPS:
        total = sum(float(group_vector(s, group, present).norm()) for s in singles)
        wanted, got = group_vector(summed, group, present), group_vector(batch, group, present)
        stats = {
            **cosine_and_ratio(wanted, got),
            "cancellation_ratio": float(wanted.norm()) / total if total else 1.0,
            "relative_error": float((got - wanted).norm()) / total if total else 0.0,
        }
        if stats["cancellation_ratio"] >= tolerances["min_cancellation_ratio"]:
            stats["ok"] = group_ok(stats, tolerances)
        else:
            stats["ok"] = stats["relative_error"] <= tolerances["max_cancelled_error"]
        found["groups"][group] = stats
    found["within_tolerance"] = not found["missing"] and not found["not_finite"] and all(g["ok"] for g in found["groups"].values())
    return found


def loss_differences(reference: dict[str, float], other: dict[str, float], naming_weight: float, tolerances: dict[str, Any]) -> dict[str, Any]:
    """The total training loss relatively; every part absolutely, at least `loss_part_absolute`: a small loss makes a
    relative bound meaningless (B3.4-0 on 17 December: naming 0.172 against 0.153)."""
    total = {name: x["motor"] + naming_weight * x["naming"] for name, x in (("reference", reference), ("other", other))}
    parts = {
        name: {"difference": abs(other[name] - wanted), "allowed": max(tolerances["loss_part_absolute"], tolerances["loss_part_relative"] * abs(wanted))}
        for name, wanted in reference.items()
    }  # fmt: skip
    found = {"total_relative_change": abs(total["other"] - total["reference"]) / abs(total["reference"]), "parts": parts}
    found["within_tolerance"] = found["total_relative_change"] <= tolerances["max_total_loss_relative_change"] and all(
        part["difference"] <= part["allowed"] for part in parts.values()
    )
    return found


def output_differences(reference: dict[str, Any], other: dict[str, Any], tolerances: dict[str, float]) -> dict[str, Any]:
    """Two sets of outputs of the same decisions: `logits`, `offset_mm`, `name_log_probs`."""
    import torch

    centred = [x["logits"] - x["logits"].mean(dim=-1, keepdim=True) for x in (reference, other)]
    found = {
        "max_offset_change_mm": float((reference["offset_mm"] - other["offset_mm"]).abs().max()),
        "max_name_log_prob_change": float((reference["name_log_probs"] - other["name_log_probs"]).abs().max()),
        "min_logit_cosine": float(torch.nn.functional.cosine_similarity(*centred, dim=-1).min()),
        "same_class": bool((reference["logits"].argmax(-1) == other["logits"].argmax(-1)).all()),
        "same_name": bool((reference["name_log_probs"].argmax(-1) == other["name_log_probs"].argmax(-1)).all()),
        "all_finite": all(bool(torch.isfinite(x[key]).all()) for x in (reference, other) for key in ("logits", "offset_mm", "name_log_probs")),
    }
    found["within_tolerance"] = (
        found["all_finite"] and found["max_offset_change_mm"] <= tolerances["max_offset_change_mm"]
        and found["max_name_log_prob_change"] <= tolerances["max_name_log_prob_change"]
        and found["min_logit_cosine"] >= tolerances["min_logit_cosine"]
    )  # fmt: skip
    return found


def padding_decisions(policy: Any, decisions: list[Any]) -> list[Any]:
    """Four decisions about four different clips, alternately the shortest and the longest prompt."""
    by_length: dict[int, list[Any]] = {}
    for d in decisions:
        by_length.setdefault(len(policy._tokens(d.instruction)["input_ids"]), []).append(d)
    pools = [by_length[min(by_length)], by_length[max(by_length)]]
    chosen: list[Any] = []
    while len(chosen) < 4:
        clips = {d.history_id for d in chosen}
        chosen.append(next(d for d in pools[len(chosen) % 2] if d.history_id not in clips))
    if len({len(policy._tokens(d.instruction)["input_ids"]) for d in chosen}) < 2:
        raise ValueError("The overfit set has no two prompt lengths.")
    return chosen


def outputs_of(policy: Any, rows: list[Any], videos: dict[str, Any], scale: float, extra_padding: int = 0) -> dict[str, Any]:
    import torch

    out = policy.forward(torch.stack([videos[d.history_id] for d in rows]), [d.instruction for d in rows], extra_padding=extra_padding)
    return {"logits": out.logits.float().cpu(), "offset_mm": out.offset_norm.float().cpu() * scale, "name_log_probs": out.name_log_probs.float().cpu()}


def batch_against_singles(policy: Any, chosen: list[Any], videos: dict[str, Any], run_cfg: dict[str, Any]) -> dict[str, Any]:
    """Outputs (evaluation mode) and gradients (training mode, with checkpointing) of `chosen` together and one by one."""
    import torch

    training, scale = run_cfg["training"], run_cfg["policy"]["offset_scale_mm"]
    policy.eval_mode()
    with torch.inference_mode():
        together = outputs_of(policy, chosen, videos, scale)
        alone = [outputs_of(policy, [d], videos, scale) for d in chosen]
    policy.train_mode()
    take_gradients(policy)  # An earlier update leaves its gradients behind.
    backward(policy, chosen, videos, training, scale, divide_by=len(chosen))
    batch = take_gradients(policy)
    singles, losses = [], []
    for d in chosen:
        losses.append(backward(policy, [d], videos, training, scale, divide_by=len(chosen)))
        singles.append(take_gradients(policy))
    return {
        "together": together,
        "alone": {key: torch.cat([a[key] for a in alone]) for key in together},
        "batch_gradients": batch,
        "single_gradients": singles,
        "single_losses": losses,
    }


def padding_check(policy: Any, decisions: list[Any], videos: dict[str, Any], run_cfg: dict[str, Any]) -> dict[str, Any]:
    """Four different clips of two prompt lengths: together against one by one, outputs and gradients."""
    tolerances = run_cfg["kernel_check"]["tolerances"]
    chosen = padding_decisions(policy, decisions)
    found = batch_against_singles(policy, chosen, videos, run_cfg)
    report = {
        "clips": [d.history_id for d in chosen],
        "lengths": [len(policy._tokens(d.instruction)["input_ids"]) for d in chosen],
        "outputs": output_differences(found["alone"], found["together"], tolerances),
        "gradients": cancellation(found["batch_gradients"], found["single_gradients"], tolerances),
    }
    report["within_tolerance"] = report["outputs"]["within_tolerance"] and report["gradients"]["within_tolerance"]
    return report


def representative_batches(decisions: list[Any], run_cfg: dict[str, Any]) -> list[list[Any]]:
    from embodied_rl.b3.qwen35_train import overfit_update

    spec = run_cfg["kernel_check"]
    per_update, seed = run_cfg["overfit"]["decisions_per_update"], run_cfg["training"]["seed"]
    return [overfit_update(decisions, number, per_update, seed) for number in spec["balance_updates"]]


def loss_balance(policy: Any, decisions: list[Any], videos: dict[str, Any], run_cfg: dict[str, Any]) -> dict[str, Any]:
    """Per batch: the LoRA gradient of the motor loss and of `naming_weight` x the naming loss, apart, and their cosine.
    Astra asked to see their size and direction before the naming weight is fixed for the full runs."""
    import torch

    from embodied_rl.b3.qwen35_policy import decision_losses

    training, scale = run_cfg["training"], run_cfg["policy"]["offset_scale_mm"]
    weight = training["naming_weight"]
    policy.train_mode()
    take_gradients(policy)  # An earlier update leaves its gradients behind.
    rows = []
    for batch in representative_batches(decisions, run_cfg):
        parts = {}
        for part in ("motor", "naming"):
            for start in range(0, len(batch), training["micro_batch"]):
                chunk = batch[start : start + training["micro_batch"]]
                output = policy.forward(torch.stack([videos[d.history_id] for d in chunk]), [d.instruction for d in chunk])
                losses = decision_losses(output, chunk, training, scale)
                ((losses["motor"] if part == "motor" else weight * losses["naming"]) / len(batch)).backward()
            grads = take_gradients(policy)
            parts[part] = torch.cat([g.flatten() for name, g in grads.items() if name.startswith("lora") and g is not None])
        rows.append({
            "clips": len({d.history_id for d in batch}),
            "motor_lora_norm": float(parts["motor"].norm()),
            "naming_lora_norm": float(parts["naming"].norm()),
            "naming_over_motor": float(parts["naming"].norm() / parts["motor"].norm()),
            "cosine": float(torch.nn.functional.cosine_similarity(parts["motor"], parts["naming"], dim=0)),
        })  # fmt: skip
    return {"batches": rows, "mean_naming_over_motor": float(np.mean([r["naming_over_motor"] for r in rows]))}


def speed(policy: Any, decisions: list[Any], videos: dict[str, Any], run_cfg: dict[str, Any], device: str) -> dict[str, Any]:
    """Real updates from the same initial weights: per microbatch size, then a short training."""
    import torch

    from embodied_rl.b3.qwen35_train import build_optimizer, overfit_update, restore_state, run_update, trainable_state

    training, spec = run_cfg["training"], run_cfg["kernel_check"]
    scale = run_cfg["policy"]["offset_scale_mm"]
    initial = trainable_state(policy)
    peak = (lambda: torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else (lambda: None)
    per_size: dict[int, dict[str, Any]] = {}
    for size in spec["speed_micro_batches"]:
        restore_state(policy, initial)
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        optimizer, scheduler = build_optimizer(policy, training)
        policy.train_mode()
        seconds = []
        try:
            for number in range(1, 4):
                synchronize(device)
                tick = time.perf_counter()
                batch = overfit_update(decisions, number, size, training["seed"])
                run_update(policy, batch, videos, {**training, "micro_batch": size}, optimizer, scheduler, offset_scale_mm=scale)
                synchronize(device)
                seconds.append(time.perf_counter() - tick)
            per_size[size] = {"seconds_per_decision": float(np.median(seconds[1:])) / size, "first_update_s": seconds[0], "peak_gpu_gb": peak()}
        except torch.OutOfMemoryError as error:
            per_size[size] = {"oom": str(error)[:200], "peak_gpu_gb": peak()}
            for p in policy.head_parameters() + policy.lora_parameters():
                p.grad = None
        del optimizer, scheduler
        print(f"[b3-kernels] microbatch {size}: {json.dumps(per_size[size])}", flush=True)

    fitting = [s for s in run_cfg["overfit"]["fallback_micro_batches"] if s <= training["micro_batch"] and "oom" not in per_size.get(s, {"oom": ""})]
    result: dict[str, Any] = {"per_micro_batch": per_size, "micro_batch": fitting[0] if fitting else None}
    if not fitting:
        return result
    restore_state(policy, initial)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    optimizer, scheduler = build_optimizer(policy, training)
    policy.train_mode()
    updates, seconds = [], []
    for number in range(1, spec["updates"] + 1):
        tick = time.perf_counter()
        batch = overfit_update(decisions, number, run_cfg["overfit"]["decisions_per_update"], training["seed"])
        updates.append(run_update(policy, batch, videos, {**training, "micro_batch": fitting[0]}, optimizer, scheduler, offset_scale_mm=scale))
        synchronize(device)
        seconds.append(time.perf_counter() - tick)
    update_s = float(np.median(seconds))
    overfit = run_cfg["overfit"]
    return {
        **result,
        "updates": updates,
        "update_seconds": update_s,
        "first_update_s": seconds[0],
        "peak_gpu_gb_training": peak(),
        "all_finite": all(np.isfinite([v for v in u.values() if not isinstance(v, bool)]).all() for u in updates),
        # Training time only; B3.4-1 stops in time by itself (`overfit.reserve_seconds`).
        "projected_overfit_training_s": overfit["max_updates"] * update_s,
        "projected_full_run_hours": 1500 * update_s / 3600,
    }


def run_variant(name: str, run_cfg: dict[str, Any], args: argparse.Namespace) -> None:
    import torch

    from kernels_b3_qwen35 import FallbackWarnings

    fallbacks = FallbackWarnings()
    logging.getLogger("transformers").addHandler(fallbacks)
    from embodied_rl.b3.qwen35_train import encode_items, load_overfit_set, load_policy, make_decisions

    cfg, _, items, split_dir = load_overfit_set(run_cfg)
    decisions = make_decisions(cfg, items)
    policy = load_policy(run_cfg, device=args.device, model_path=args.model_path)
    videos = encode_items(policy, items, split_dir)
    scale = run_cfg["policy"]["offset_scale_mm"]
    relation = next(d for d in decisions if d.kind == "relation")
    report: dict[str, Any] = {"variant": name}
    torch.save(one_decision(policy, relation, videos, run_cfg["training"], scale), args.out_dir / f"kernels_{name}.pt")
    report["padding"] = padding_check(policy, decisions, videos, run_cfg)
    if name == "fla":
        from embodied_rl.b3.qwen35_train import restore_state, trainable_state

        initial = trainable_state(policy)
        report["loss_balance"] = loss_balance(policy, decisions, videos, run_cfg)
        restore_state(policy, initial)
        report["speed"] = speed(policy, decisions, videos, run_cfg, args.device)
        if "updates" in report["speed"]:  # The weights are now those after the short training: the LoRA is active.
            report["padding_after_updates"] = padding_check(policy, decisions, videos, run_cfg)
            report["loss_balance_after_updates"] = loss_balance(policy, decisions, videos, run_cfg)
    report["fallback_warnings"] = sorted(set(fallbacks.messages))
    report["linear_attention_fallback"] = any(LINEAR_ATTENTION_FALLBACK in m for m in fallbacks.messages)
    (args.out_dir / f"kernels_{name}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[b3-kernels] {name}: {json.dumps({k: v for k, v in report.items() if k not in ('speed', 'fallback_warnings')})}", flush=True)


def compare(reference: dict[str, Any], other: dict[str, Any], tolerances: dict[str, Any], naming_weight: float) -> dict[str, Any]:
    """`fla` against `torch` for the same decision."""
    outputs = output_differences(reference, other, tolerances)
    losses = loss_differences(reference["losses"], other["losses"], naming_weight, tolerances)
    gradients = gradient_differences(reference["gradients"], other["gradients"], tolerances)
    return {
        "outputs": outputs,
        "losses": losses,
        "gradients": gradients,
        "within_tolerance": {
            "outputs": outputs["within_tolerance"],
            "losses": losses["within_tolerance"],
            "gradients": gradients_ok(gradients, tolerances),
        },
    }


def decide(summary: dict[str, Any], run_cfg: dict[str, Any]) -> list[str]:
    """Why B3.4-1 may not start. Empty: it may."""
    reasons = [f"{name} failed ({error})" for name, error in summary["errors"].items()]
    fla = summary.get("fla", {})
    if fla.get("linear_attention_fallback", True):
        reasons.append("flash-linear-attention was not used.")
    comparison = summary.get("fla_against_torch")
    if comparison is not None:
        reasons += [f"fla against torch: {part} beyond tolerance" for part, ok in comparison["within_tolerance"].items() if not ok]
    for variant in VARIANTS:
        for check in ("padding", "padding_after_updates"):
            if check in summary.get(variant, {}) and not summary[variant][check]["within_tolerance"]:
                reasons.append(f"{variant}: {check} beyond tolerance")
    speed_report = fla.get("speed", {})
    if fla and speed_report.get("micro_batch") is None:
        reasons.append("No microbatch fitted in memory.")
    elif fla and not speed_report.get("all_finite", False):
        reasons.append("The short training gave a non-finite value.")
    return reasons


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("configs/gate_b3_4_start.yaml"))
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

    spec = run_cfg["kernel_check"]
    errors = {}
    for name in spec["variants"]:
        command = [sys.executable, __file__, "--variant", name, "--config", str(args.config), "--out-dir", str(args.out_dir), "--device", args.device]
        if args.model_path:
            command += ["--model-path", args.model_path]
        code = subprocess.run(command).returncode
        if code != 0:
            errors[name] = f"exit code {code}"
    summary: dict[str, Any] = {"errors": errors}
    for name in spec["variants"]:
        path = args.out_dir / f"kernels_{name}.json"
        if path.exists():
            summary[name] = json.loads(path.read_text(encoding="utf-8"))
    if not errors:
        load = lambda name: torch.load(args.out_dir / f"kernels_{name}.pt", weights_only=False)  # noqa: E731
        summary["fla_against_torch"] = compare(load("torch"), load("fla"), spec["tolerances"], run_cfg["training"]["naming_weight"])
    summary["reasons_not_to_go"] = decide(summary, run_cfg)
    summary["go"] = not summary["reasons_not_to_go"]
    (args.out_dir / "b3_4_kernels.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    shown = {k: v for k, v in summary.items() if k not in VARIANTS}
    print(f"[b3-kernels] summary: {json.dumps(shown)}", flush=True)
    if not summary["go"]:
        raise SystemExit(f"B3.4-1 may not start: {summary['reasons_not_to_go']}")


if __name__ == "__main__":
    main()
