"""CleanRL-style MLX 4-bit QLoRA Supervised Fine-Tuning (for Rejection-Sampling SFT / RFT)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from embodied_rl.train.mlx_grpo import MLXGRPOTrainer, _sequence_completion_logprobs


@dataclass
class SFTExample:
    """Single prompt + target completion pair for Rejection-Sampling SFT."""

    prompt_text: str
    completion_text: str
    reward: float


@dataclass
class SFTMetrics:
    """Diagnostics for one SFT epoch over filtered high-reward completions."""

    num_examples: int
    mean_nll: float
    mean_grad_norm: float
    seconds: float
    peak_metal_gb: float


def run_sft_epoch(
    trainer: MLXGRPOTrainer,
    examples: list[SFTExample],
    *,
    max_steps: int | None = None,
) -> SFTMetrics:
    """Run one epoch of token-averaged NLL QLoRA SFT using the same optimizer/LoRA setup as GRPO."""
    if not examples:
        return SFTMetrics(0, 0.0, 0.0, 0.0, mx.get_peak_memory() / (1024**3))

    trainer.model.train()
    t0 = time.perf_counter()
    losses: list[float] = []
    grad_norms: list[float] = []

    limit = len(examples) if max_steps is None else min(len(examples), max_steps)
    for ex in examples[:limit]:
        formatted = trainer.format_prompt(ex.prompt_text)
        prompt_ids = trainer.tokenizer.encode(formatted)
        comp_ids = trainer.tokenizer.encode(ex.completion_text, add_special_tokens=False)
        if not comp_ids:
            continue

        def _nll_loss(model: nn.Module) -> mx.array:
            lp = _sequence_completion_logprobs(model, prompt_ids, comp_ids)
            return -mx.mean(lp)

        loss_val, grads = nn.value_and_grad(trainer.model, _nll_loss)(trainer.model)
        mx.eval(loss_val, grads)

        loss_f = float(loss_val.item())
        if not math.isfinite(loss_f):
            raise FloatingPointError(f"Non-finite SFT loss: {loss_f}")

        gn_sq = sum(
            float(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)).item())
            for _, g in tree_flatten(grads)
        )
        gn = math.sqrt(gn_sq)
        if gn > trainer.cfg.max_grad_norm:
            scale = trainer.cfg.max_grad_norm / (gn + 1e-8)
            grads = tree_map(lambda g: g * scale, grads)

        trainer.optimizer.update(trainer.model, grads)
        mx.eval(trainer.model.parameters(), trainer.optimizer.state)
        mx.clear_cache()

        losses.append(loss_f)
        grad_norms.append(gn)

    dt = time.perf_counter() - t0
    return SFTMetrics(
        num_examples=len(losses),
        mean_nll=round(sum(losses) / max(len(losses), 1), 4),
        mean_grad_norm=round(sum(grad_norms) / max(len(grad_norms), 1), 4),
        seconds=round(dt, 2),
        peak_metal_gb=round(mx.get_peak_memory() / (1024**3), 3),
    )
