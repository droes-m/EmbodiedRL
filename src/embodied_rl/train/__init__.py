"""RL training backends (Apple Silicon MLX locally, GPU backends later)."""

from embodied_rl.train.mlx_grpo import (
    CompletionSample,
    GRPOConfig,
    MLXGRPOTrainer,
    StepMetrics,
    compute_advantages,
    compute_turn_advantages,
    has_repetition_loop,
)
from embodied_rl.train.mlx_sft import SFTExample, SFTMetrics, run_sft_epoch

__all__ = [
    "CompletionSample",
    "GRPOConfig",
    "MLXGRPOTrainer",
    "SFTExample",
    "SFTMetrics",
    "StepMetrics",
    "compute_advantages",
    "compute_turn_advantages",
    "has_repetition_loop",
    "run_sft_epoch",
]
