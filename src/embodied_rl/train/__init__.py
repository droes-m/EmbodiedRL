"""RL training backends (Apple Silicon MLX locally, PyTorch/vLLM CUDA on Google Colab Pro).

Uses lazy backend imports so importing `embodied_rl.train` works cleanly on both macOS
(without PyTorch/CUDA) and Linux Colab Pro (without MLX).
"""

from __future__ import annotations

import sys

from embodied_rl.train.base import (
    AdvantageMode,
    BackendKind,
    CompletionSample,
    GRPOConfig,
    PolicyBackend,
    StepMetrics,
    compute_advantages,
    compute_turn_advantages,
    has_repetition_loop,
    stitch_multiturn_samples,
)


def create_trainer(cfg: GRPOConfig) -> PolicyBackend:
    """Instantiate MLXGRPOTrainer (Apple Silicon) or TorchGRPOTrainer (CUDA/Linux)."""
    backend = cfg.backend
    if backend == "auto":
        backend = "mlx" if sys.platform == "darwin" else "torch"

    if backend == "mlx":
        from embodied_rl.train.mlx_grpo import MLXGRPOTrainer

        return MLXGRPOTrainer(cfg)
    if backend == "torch":
        from embodied_rl.train.torch_grpo import TorchGRPOTrainer

        return TorchGRPOTrainer(cfg)
    raise ValueError(f"Unsupported backend: {backend}")


def __getattr__(name: str):
    if name == "MLXGRPOTrainer":
        from embodied_rl.train.mlx_grpo import MLXGRPOTrainer

        return MLXGRPOTrainer
    if name == "TorchGRPOTrainer":
        from embodied_rl.train.torch_grpo import TorchGRPOTrainer

        return TorchGRPOTrainer
    if name in ("SFTExample", "SFTMetrics", "run_sft_epoch"):
        from embodied_rl.train import mlx_sft

        return getattr(mlx_sft, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AdvantageMode",
    "BackendKind",
    "CompletionSample",
    "GRPOConfig",
    "MLXGRPOTrainer",
    "PolicyBackend",
    "SFTExample",
    "SFTMetrics",
    "StepMetrics",
    "TorchGRPOTrainer",
    "compute_advantages",
    "compute_turn_advantages",
    "create_trainer",
    "has_repetition_loop",
    "run_sft_epoch",
    "stitch_multiturn_samples",
]
