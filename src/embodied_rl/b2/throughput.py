"""Numeric checks and selection rule for the Gate B2 throughput benchmark (`scripts/benchmark_b2_throughput.py`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from embodied_rl.b2.model import GateB2QwenPolicy
from embodied_rl.b2.train import B2DecisionSample, B2UpdatePlan, build_video_batch, compute_b2_decision_losses

REFERENCE = "P0_scale_code"
REFERENCE_REPEAT = "P0_repeat"
BUNDLED = "P1_bundled_readback"


@dataclass(frozen=True)
class Variant:
    name: str
    uses_reference_code: bool
    micro_batch: int
    grad_accum: int
    shared_visual_prefix: bool = False


# Ordered from simple to complex. The selection rule below depends on that order.
VARIANTS = (
    Variant(REFERENCE, True, 4, 4),
    Variant(BUNDLED, False, 4, 4),
    Variant("P2_micro_batch_8", False, 8, 2),
    Variant("P3_micro_batch_16", False, 16, 1),
    Variant("P4_shared_video_micro_batch_4", False, 4, 4, shared_visual_prefix=True),
    Variant("P4_shared_video_micro_batch_8", False, 8, 2, shared_visual_prefix=True),
    Variant("P4_shared_video_micro_batch_16", False, 16, 1, shared_visual_prefix=True),
    Variant(REFERENCE_REPEAT, True, 4, 4),
)

# Registered before the benchmark (docs/GATE_B2_IMPLEMENTATIEPLAN.md, section 9.2).
MIN_GAIN_LARGER_MICRO_BATCH = 0.10
MIN_GAIN_SHARED_PREFIX = 0.20
MIN_EXTRA_GAIN = 0.05  # A more complex variant must be at least this much faster than a simpler one.
MIN_FREE_MEMORY_FRACTION = 0.15
MAX_REFERENCE_NOISE = 0.05
# Batching already changes BF16 rounding. A variant may deviate by the limit, or by this factor times P0's own deviation.
BATCH_NOISE_FACTOR = 1.5
NUMERIC_LIMITS = {
    "p95_offset_diff_mm": 0.3,
    "max_offset_diff_mm": 0.6,
    "max_relative_grad_diff": 0.02,
    "max_grad_cosine_distance": 0.001,
}
MAX_ISOLATION_DIFF = 1e-5


def _run_decisions(
    model: GateB2QwenPolicy,
    plans: list[B2UpdatePlan],
    feats: dict[str, np.ndarray],
    b2_cfg: dict[str, Any],
    *,
    batch_size: int,
    shared_visual_prefix: bool,
) -> dict[str, Any]:
    """Return the outputs of all decisions and one flat gradient per plan. The weights stay the same."""
    import torch

    tcfg = b2_cfg["training"]
    offset_scale_mm = float(b2_cfg["model"]["offset_scale_mm"])
    params = [p for group in model.parameter_groups() for p in group["params"]]
    logits, offsets_mm, plan_grads = [], [], []
    for plan in plans:
        decisions = tuple(s for mb in plan.microbatches for s in mb)
        for p in params:
            p.grad = None
        for start in range(0, len(decisions), batch_size):
            batch = decisions[start : start + batch_size]
            videos, history_index = build_video_batch(batch, feats, shared_visual_prefix=shared_visual_prefix)
            out = model.forward_motor(videos, [s.instruction for s in batch], history_index=history_index)
            losses = compute_b2_decision_losses(
                out.logits,
                out.offset_norm_pred,
                torch.tensor([s.action_success for s in batch], dtype=torch.float32),
                list(batch[0].action_offsets_mm),
                offset_scale_mm=offset_scale_mm,
                offset_weight=float(tcfg["loss_offset_weight"]),
                smooth_l1_beta=float(tcfg["smooth_l1_beta"]),
            )
            (losses["loss_total_per_item"].sum() / plan.n_valid_decisions).backward()
            logits.append(out.logits.detach().float().cpu())
            offsets_mm.append(out.offset_norm_pred.detach().float().cpu() * offset_scale_mm)
        plan_grads.append(torch.cat([p.grad.detach().float().flatten().cpu() for p in params]))
    for p in params:
        p.grad = None
    return {"logits": torch.cat(logits), "offsets_mm": torch.cat(offsets_mm), "plan_grads": plan_grads}


def _attention_kernels(model: GateB2QwenPolicy, batch: tuple[B2DecisionSample, ...], feats: Any, shared: bool) -> list[str]:
    """Names of the attention kernels PyTorch picked, because a slow kernel can hide the gain of fewer tokens."""
    import torch

    videos, history_index = build_video_batch(batch, feats, shared_visual_prefix=shared)
    with torch.no_grad(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        model.forward_motor(videos, [s.instruction for s in batch], history_index=history_index)
    return sorted({e.key for e in prof.key_averages() if e.key.startswith("aten::_scaled_dot_product")})


def measure_numeric_deviation(
    model: GateB2QwenPolicy, plans: list[B2UpdatePlan], feats: dict[str, np.ndarray], b2_cfg: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Compare every batching with one decision per forward, which is how the official evaluation runs.

    All batchings use the same trained weights. P0's own deviation shows how much BF16 batching changes anyway.
    """
    import torch

    model.train_mode()
    single = _run_decisions(model, plans, feats, b2_cfg, batch_size=1, shared_visual_prefix=False)
    report: dict[str, dict[str, Any]] = {}
    for variant in VARIANTS:
        if variant.name in (BUNDLED, REFERENCE_REPEAT):  # same forward pass as P0
            continue
        try:
            run = _run_decisions(
                model,
                plans,
                feats,
                b2_cfg,
                batch_size=variant.micro_batch,
                shared_visual_prefix=variant.shared_visual_prefix,
            )
        except torch.cuda.OutOfMemoryError:
            report[variant.name] = {"status": "out_of_memory", "passed": False}
            continue
        offset_diff = (run["offsets_mm"] - single["offsets_mm"]).abs()
        grad_pairs = list(zip(run["plan_grads"], single["plan_grads"], strict=True))
        metrics = {
            "max_logit_diff": float((run["logits"] - single["logits"]).abs().max()),
            "p95_offset_diff_mm": float(offset_diff.quantile(0.95)),
            "max_offset_diff_mm": float(offset_diff.max()),
            "max_relative_grad_diff": max(float((g - ref).norm() / ref.norm()) for g, ref in grad_pairs),
            "max_grad_cosine_distance": max(
                1.0 - float(torch.nn.functional.cosine_similarity(g.double(), ref.double(), dim=0)) for g, ref in grad_pairs
            ),
        }
        p0_metrics = report.get(REFERENCE, metrics)
        allowed = {k: max(limit, BATCH_NOISE_FACTOR * p0_metrics[k]) for k, limit in NUMERIC_LIMITS.items()}
        report[variant.name] = {
            "status": "ok",
            **metrics,
            "allowed": allowed,
            "passed": all(metrics[k] <= allowed[k] for k in allowed),
            "attention_kernels": _attention_kernels(
                model, plans[0].microbatches[0], feats, variant.shared_visual_prefix
            ),
        }
    return report


def measure_goal_isolation(
    model: GateB2QwenPolicy, decisions: tuple[B2DecisionSample, ...], feats: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Change one goal text and one video in a shared batch: the other decisions must keep their output.

    `decisions` holds both goals of two histories. The texts of both goals need the same number of tokens, because
    another tensor shape would already change the rounding.
    """
    import torch

    videos, history_index = build_video_batch(decisions, feats, shared_visual_prefix=True)
    if history_index != [0, 0, 1, 1]:
        raise ValueError(f"The isolation test needs two histories with two goals each, got {history_index}")
    texts = [s.instruction for s in decisions]
    other_text = [texts[0], texts[0], *texts[2:]]
    other_video = torch.stack([videos[0], videos[0]])

    model.eval_mode()
    with torch.no_grad():
        before = model.forward_motor(videos, texts, history_index=history_index).logits.float()
        after_text = model.forward_motor(videos, other_text, history_index=history_index).logits.float()
        after_video = model.forward_motor(other_video, texts, history_index=history_index).logits.float()
    text_effect = (after_text - before).abs().amax(dim=1).tolist()
    video_effect = (after_video - before).abs().amax(dim=1).tolist()
    unwanted = max(text_effect[0], *text_effect[2:], *video_effect[:2])
    wanted = min(text_effect[1], *video_effect[2:])
    return {
        "max_unwanted_logit_change": unwanted,
        "min_wanted_logit_change": wanted,  # Shows that the test can see an effect at all.
        "passed": unwanted <= MAX_ISOLATION_DIFF < wanted,
    }


def time_gains(update_seconds: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    """Time gain per variant versus P0. `conservative` compares the slowest own run with the fastest P0 run."""
    p0_runs = update_seconds[REFERENCE]
    p0_mean = sum(p0_runs) / len(p0_runs)
    return {
        name: {
            "vs_each_p0": [1.0 - (sum(runs) / len(runs)) / p0 for p0 in p0_runs],
            "vs_mean_p0": 1.0 - (sum(runs) / len(runs)) / p0_mean,
            "conservative": 1.0 - max(runs) / min(p0_runs),
        }
        for name, runs in update_seconds.items()
        if name != REFERENCE
    }


def reference_noise(update_seconds: dict[str, list[float]]) -> float:
    p0_runs = update_seconds[REFERENCE]
    return max(p0_runs) / min(p0_runs) - 1.0


def rejection_reasons(
    variants: dict[str, dict[str, Any]],
    numeric: dict[str, dict[str, Any]],
    isolation: dict[str, Any],
    gains: dict[str, dict[str, float]],
) -> dict[str, list[str]]:
    """List per variant why it may not be used. An empty list means that only its speed still counts."""
    reasons: dict[str, list[str]] = {}
    for variant in VARIANTS:
        if variant.name in (REFERENCE, REFERENCE_REPEAT):
            continue
        result = variants[variant.name]
        if result["status"] != "ok":
            reasons[variant.name] = [result["status"]]
            continue
        found = []
        free = result["free_memory_fraction"]
        if free is not None and free < MIN_FREE_MEMORY_FRACTION:
            found.append("too_little_free_memory")
        if variant.name == BUNDLED:
            # Two P0 runs can differ when the GPU is not deterministic, so allow twice their difference.
            if not result["relative_weight_diff"] <= 2.0 * variants[REFERENCE_REPEAT]["relative_weight_diff"]:
                found.append("deviates_more_than_p0_repeat")
            if gains[variant.name]["vs_mean_p0"] < -MAX_REFERENCE_NOISE:
                found.append("slower_than_p0")
        elif not numeric[variant.name]["passed"]:
            found.append("numeric_deviation")
        if variant.shared_visual_prefix and not isolation["passed"]:
            found.append("goals_not_isolated")
        reasons[variant.name] = found
    return reasons


def select_variant(gains: dict[str, float], usable: set[str]) -> str:
    """Pick the simplest variant, unless a more complex one clearly saves more time (conservative gains)."""

    def enough(gain: float, minimum: float) -> bool:
        return round(gain - minimum, 4) >= 0.0

    selected = BUNDLED if BUNDLED in usable else REFERENCE
    selected_gain = gains.get(selected, 0.0)
    fastest_separate = selected_gain
    for variant in VARIANTS:
        if variant.name not in usable or variant.name == BUNDLED:
            continue
        gain = gains[variant.name]
        if variant.shared_visual_prefix:
            minimum = max(MIN_GAIN_SHARED_PREFIX, fastest_separate + MIN_EXTRA_GAIN)
        else:
            minimum = MIN_GAIN_LARGER_MICRO_BATCH
            fastest_separate = max(fastest_separate, gain)
        if enough(gain, max(minimum, selected_gain + MIN_EXTRA_GAIN)):
            selected, selected_gain = variant.name, gain
    return selected
