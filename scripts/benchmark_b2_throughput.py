#!/usr/bin/env python3
"""Measure the speed, GPU memory and numeric deviation of Gate B2 training variants. No full training.

Every variant starts from the same initial weights and sees the same decisions in the same order. P0 runs the
training step of the B2.2-Scale archive. P0 runs a second time at the end, which shows the measurement noise.
Without both P0 runs the benchmark is invalid. Before the timing, all batchings are compared on the trained
B2.2-Scale weights. Activation checkpointing is not a variant: Hugging Face skips it because the frozen LLM stays
in eval mode.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import numpy as np

from embodied_rl.b1.dataset import (
    compute_selected_subset_digest,
    get_dataset_dir,
    verify_feature_label_alignment,
)
from embodied_rl.b1.model import cuda_sync
from embodied_rl.b1.train import select_nested_lateral_records
from embodied_rl.b1.vision import load_split_manifest, load_vision_cache, resolve_vision_cache_dir
from embodied_rl.b2 import train as current_train
from embodied_rl.b2.model import GateB2QwenPolicy
from embodied_rl.b2.prompts import load_b2_config
from embodied_rl.b2.throughput import (
    MAX_REFERENCE_NOISE,
    REFERENCE,
    REFERENCE_REPEAT,
    VARIANTS,
    Variant,
    measure_goal_isolation,
    measure_numeric_deviation,
    reference_noise,
    rejection_reasons,
    select_variant,
    time_gains,
)


def write_json(path: Path, document: dict[str, Any]) -> None:
    """Write atomically, so a timeout never leaves half a report behind."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(document, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_reference_train_module(path: Path) -> Any:
    """Load the older `train.py` next to the current package, so both training steps share one model."""
    spec = importlib.util.spec_from_file_location("reference_b2_train", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def trainable_parameters(model: GateB2QwenPolicy) -> list[Any]:
    return [p for group in model.parameter_groups() for p in group["params"]]


def run_variant(
    model: GateB2QwenPolicy,
    variant: Variant,
    train_module: Any,
    initial_weights: list[Any],
    labels: list[dict[str, Any]],
    feats: dict[str, np.ndarray],
    b2_cfg: dict[str, Any],
    *,
    warmup_updates: int,
    measured_updates: int,
) -> tuple[dict[str, Any], list[Any]]:
    """Run one variant from the shared initial weights and return its measurements and final weights (on CPU).

    One extra update with the diagnostics of the real training follows after the timing. It needs more GPU memory,
    so without it a variant could pass here and still run out of memory in the first real update.
    """
    import torch

    tcfg = b2_cfg["training"]
    params = trainable_parameters(model)
    with torch.no_grad():
        for p, initial in zip(params, initial_weights, strict=True):
            p.copy_(initial)
            p.grad = None

    optimizer = torch.optim.AdamW(
        model.parameter_groups(
            lr_projector=float(tcfg["lr_projector"]),
            lr_motor_head=float(tcfg["lr_motor_head"]),
            lr_motor_lora=float(tcfg["lr_motor_lora"]),
        ),
        weight_decay=float(tcfg["weight_decay"]),
    )
    scheduler = current_train._build_warmup_cosine_scheduler(
        optimizer,
        total_updates=int(tcfg["total_updates"]),
        warmup_updates=round(float(tcfg["warmup_ratio"]) * int(tcfg["total_updates"])),
    )
    plans, _ = current_train.build_b2_update_stream(
        labels,
        b2_cfg,
        sampler_seed=int(tcfg["seed"]),
        total_updates=warmup_updates + measured_updates + 1,
        micro_batch=variant.micro_batch,
        grad_accum=variant.grad_accum,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    step_kwargs = {
        "offset_scale_mm": float(b2_cfg["model"]["offset_scale_mm"]),
        "offset_weight": float(tcfg["loss_offset_weight"]),
        "smooth_l1_beta": float(tcfg["smooth_l1_beta"]),
        "optimizer": optimizer,
        "scheduler": scheduler,
        "grad_clip": float(tcfg["grad_clip"]),
        # The reference code does not know this option, so only pass it when it is on.
        **({"shared_visual_prefix": True} if variant.shared_visual_prefix else {}),
    }
    model.train_mode()
    update_seconds: list[float] = []
    step_stats: list[dict[str, Any]] = []
    for plan in plans[:-1]:
        cuda_sync(model.device)
        t0 = time.perf_counter()
        stats = train_module._step_one_update_plan(model, plan, feats, **step_kwargs)
        cuda_sync(model.device)
        update_seconds.append(time.perf_counter() - t0)
        step_stats.append(stats)
    final_weights = [p.detach().float().cpu().clone() for p in params]
    train_module._step_one_update_plan(
        model,
        plans[-1],
        feats,
        measure_loss_grad_balance=True,
        measure_relative_updates=True,
        measure_visual_rms=True,
        **step_kwargs,
    )

    memory = current_train.read_peak_gpu_memory_gb()
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else None
    measured = update_seconds[warmup_updates:]
    decisions_per_update = variant.micro_batch * variant.grad_accum
    result = {
        "status": "ok",
        "micro_batch": variant.micro_batch,
        "grad_accum": variant.grad_accum,
        "shared_visual_prefix": variant.shared_visual_prefix,
        "mean_update_seconds": statistics.mean(measured),
        "median_update_seconds": statistics.median(measured),
        "decisions_per_second": decisions_per_update / statistics.mean(measured),
        **memory,
        "free_memory_fraction": None if total_gb is None else 1.0 - memory["gpu_peak_reserved_gb"] / total_gb,
        "loss_total": [s["loss_total"] for s in step_stats],
        "total_grad_norm": [s["total_grad_norm"] for s in step_stats],
        "update_seconds": update_seconds,
    }
    return result, final_weights


def compare_with_reference(
    model: GateB2QwenPolicy,
    result: dict[str, Any],
    weights: list[Any],
    reference: dict[str, Any],
    reference_weights: list[Any],
    initial_weights: list[Any],
) -> dict[str, Any]:
    """Compare losses, gradient norms and final weights with the first P0 run."""
    import torch

    def max_abs_diff(key: str) -> float:
        return max(abs(a - b) for a, b in zip(result[key], reference[key], strict=True))

    def flat(tensors: list[Any]) -> Any:
        return torch.cat([t.float().flatten() for t in tensors])

    # The weights hardly move in 25 updates, so also compare with the distance that P0 learned, per group.
    diff_vs_learned: dict[str, float] = {}
    start = 0
    for group in model.parameter_groups():
        end = start + len(group["params"])
        ref = flat(reference_weights[start:end])
        learned = (ref - flat(initial_weights[start:end])).norm()
        diff_vs_learned[group["name"]] = float((flat(weights[start:end]) - ref).norm() / learned)
        start = end
    return {
        "max_abs_loss_diff": max_abs_diff("loss_total"),
        "max_abs_grad_norm_diff": max_abs_diff("total_grad_norm"),
        "relative_weight_diff": float((flat(weights) - flat(reference_weights)).norm() / flat(reference_weights).norm()),
        "weight_diff_vs_learned_change": diff_vs_learned,
    }


def run_benchmark(
    model: GateB2QwenPolicy,
    reference_train: Any,
    labels: list[dict[str, Any]],
    feats: dict[str, np.ndarray],
    b2_cfg: dict[str, Any],
    *,
    out_json: Path,
    trained_checkpoint: Path,
    warmup_updates: int = 5,
    measured_updates: int = 20,
    numeric_plans: int = 4,
) -> dict[str, Any]:
    """Check the numbers, time all variants and propose one. The report is saved after every step.

    Raises when a P0 run fails: without a reference and a noise measurement the time gains mean nothing.
    """
    import torch

    initial_weights = [p.detach().cpu().clone() for p in trainable_parameters(model)]
    t0 = time.perf_counter()
    digest_before = model.compute_frozen_llm_weight_digest()
    full_hash_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    model.frozen_llm_weight_digest_for_checkpoint()
    report: dict[str, Any] = {
        "complete": False,
        "valid_for_selection": False,
        "environment": describe_environment(model),
        "warmup_updates": warmup_updates,
        "measured_updates": measured_updates,
        "full_hash_seconds": full_hash_seconds,
        "reference_hash_seconds": time.perf_counter() - t0,
        "variants": {},
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    model.load_checkpoint(trained_checkpoint)
    plans, _ = current_train.build_b2_update_stream(
        labels, b2_cfg, sampler_seed=int(b2_cfg["training"]["seed"]), total_updates=numeric_plans
    )
    report["goal_isolation"] = measure_goal_isolation(model, plans[0].microbatches[0], feats)
    report["numeric_deviation"] = measure_numeric_deviation(model, plans, feats, b2_cfg)
    report["numeric_check_seconds"] = time.perf_counter() - t0
    write_json(out_json, report)
    print(f"[b2-bench] goal isolation: {report['goal_isolation']}", flush=True)
    for name, deviation in report["numeric_deviation"].items():
        print(f"[b2-bench] numeric deviation {name}: {deviation}", flush=True)

    def measure(variant: Variant) -> tuple[dict[str, Any], list[Any] | None]:
        try:
            return run_variant(
                model,
                variant,
                reference_train if variant.uses_reference_code else current_train,
                initial_weights,
                labels,
                feats,
                b2_cfg,
                warmup_updates=warmup_updates,
                measured_updates=measured_updates,
            )
        except torch.cuda.OutOfMemoryError:
            pass
        gc.collect()  # Outside the except block, so the traceback no longer holds on to GPU tensors.
        return {"status": "out_of_memory", "micro_batch": variant.micro_batch}, None

    results = report["variants"]
    update_seconds: dict[str, list[float]] = {}
    reference_weights: list[Any] = []
    for variant in VARIANTS:
        result, weights = measure(variant)
        results[variant.name] = result
        if weights is not None:
            if variant.name == REFERENCE:
                reference_weights = weights
            result.update(
                compare_with_reference(model, result, weights, results[REFERENCE], reference_weights, initial_weights)
            )
            timing_key = REFERENCE if variant.name == REFERENCE_REPEAT else variant.name
            update_seconds.setdefault(timing_key, []).append(result["mean_update_seconds"])
            print(
                f"[b2-bench] {variant.name}: {result['mean_update_seconds']:.3f} s/update, "
                f"{result['decisions_per_second']:.1f} decisions/s, peak={result['gpu_peak_allocated_gb']} GB allocated / "
                f"{result['gpu_peak_reserved_gb']} GB reserved, loss diff={result['max_abs_loss_diff']:.2e}",
                flush=True,
            )
        write_json(out_json, report)
        if weights is None and variant.name in (REFERENCE, REFERENCE_REPEAT):
            raise RuntimeError(f"{variant.name} ran out of GPU memory, so this benchmark is not valid.")

    def propose() -> dict[str, Any]:
        gains = time_gains(update_seconds)
        reasons = rejection_reasons(results, report["numeric_deviation"], report["goal_isolation"], gains)
        conservative = {name: g["conservative"] for name, g in gains.items()}
        return {
            "reference_noise": reference_noise(update_seconds),
            "time_gains": gains,
            "rejected_because": reasons,
            "selected": select_variant(conservative, {name for name, found in reasons.items() if not found}),
        }

    proposal = propose()
    if proposal["reference_noise"] > MAX_REFERENCE_NOISE:
        # The two P0 runs differ too much: measure the fastest usable variants again, in the opposite order.
        usable = [v for v in VARIANTS if proposal["rejected_because"].get(v.name) == []]
        by_kind = [[v for v in usable if v.shared_visual_prefix is shared] for shared in (True, False)]
        fastest = [min(kind, key=lambda v: results[v.name]["mean_update_seconds"]) for kind in by_kind if kind]
        for variant in [*fastest, VARIANTS[0]]:
            result, weights = measure(variant)
            if weights is None:
                raise RuntimeError(f"{variant.name} ran out of GPU memory in its second run.")
            update_seconds[variant.name].append(result["mean_update_seconds"])
        proposal = propose()

    if model.compute_frozen_llm_weight_digest() != digest_before:
        raise RuntimeError("The frozen LLM weights changed during the benchmark.")
    report.update(
        {
            "mean_update_seconds_per_run": update_seconds,
            **proposal,
            "frozen_llm_weight_digest": digest_before,
            "complete": True,
            "valid_for_selection": True,
        }
    )
    write_json(out_json, report)
    for name, gain in proposal["time_gains"].items():
        print(f"[b2-bench] gain {name}: {gain} | rejected: {proposal['rejected_because'][name]}", flush=True)
    print(f"[b2-bench] P0 noise={proposal['reference_noise'] * 100:.1f}%, proposed={proposal['selected']}", flush=True)
    return report


def describe_environment(model: GateB2QwenPolicy) -> dict[str, Any]:
    import torch
    import transformers

    has_cuda = torch.cuda.is_available()
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "device": model.device,
        "gpu": torch.cuda.get_device_name(0) if has_cuda else None,
        "gpu_total_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 3) if has_cuda else None,
        "attention_implementation": model.llm.config._attn_implementation,
        "flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient_sdp_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math_sdp_enabled": torch.backends.cuda.math_sdp_enabled(),
    }


def load_pinned_train_data(
    b2_cfg: dict[str, Any], ds_cfg: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Load the labels and features of the Scale run and check both against the hashes pinned in the config."""
    tcfg = b2_cfg["training"]
    pinned = b2_cfg["pinned_references"]
    ds_dir = get_dataset_dir(ds_cfg)
    label_lines = (ds_dir / "splits/train/labels.jsonl").read_text(encoding="utf-8").splitlines()
    all_labels = [json.loads(ln) for ln in label_lines if ln.strip()]
    labels, _ = select_nested_lateral_records(all_labels, n_pairs=int(tcfg["n_pairs"]))
    subset_digest = compute_selected_subset_digest(all_labels, n_pairs=int(tcfg["n_pairs"]))
    for key in ("selected_root_ids_sha256", "selected_history_ids_sha256", "selected_action_success_matrix_sha256"):
        if subset_digest[key] != pinned[f"train_{key}"]:
            raise RuntimeError(f"Train labels do not match the pinned {key}.")

    cache_dir = resolve_vision_cache_dir(ds_cfg, "train", clip_mode=tcfg["clip_mode"], out_dir=ds_dir)
    feats, meta = load_vision_cache(cache_dir, verify_checksums=True)
    manifest = load_split_manifest(ds_dir, "train")
    alignment = verify_feature_label_alignment(
        feats,
        meta,
        labels,
        expected_clip_mode=tcfg["clip_mode"],
        expected_dataset_hash=b2_cfg["expected_dataset_hash"],
        expected_split="train",
        manifest_rows=manifest,
        full_split_history_ids={str(m["history_id"]) for m in manifest},
        expected_shards_sha256=pinned["train_full_shards_sha256"],
        expected_manifest_fingerprint=pinned["train_full_manifest_fingerprint"],
    )
    if not alignment["verified"]:
        raise RuntimeError(f"Features and labels do not belong together: {alignment['errors']}")
    return labels, feats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/gate_b2_2_scale.yaml")
    ap.add_argument("--reference-train-py", type=Path, required=True, help="train.py from the B2.2-Scale archive")
    ap.add_argument("--trained-checkpoint", type=Path, required=True, help="ckpt_best of the B2.2-Scale run")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    b2_cfg, ds_cfg = load_b2_config(args.config)
    labels, feats = load_pinned_train_data(b2_cfg, ds_cfg)
    model = GateB2QwenPolicy.from_config(
        b2_cfg, ds_cfg, d_vis=int(next(iter(feats.values())).shape[-1]), init_seed=int(b2_cfg["training"]["seed"])
    )
    if model.device != "cuda":
        raise RuntimeError(f"The benchmark must run on the GPU, but the model is on '{model.device}'.")
    run_benchmark(
        model,
        load_reference_train_module(args.reference_train_py),
        labels,
        feats,
        b2_cfg,
        out_json=args.out_json,
        trained_checkpoint=args.trained_checkpoint,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
