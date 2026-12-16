"""Does the same seed give the same weights on this GPU, and what does that cost?

On the L4, two equal Gate B2 runs differed from the third update on. With few seeds per language, that noise matters.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from embodied_rl.b2.model import GateB2QwenPolicy
from embodied_rl.b3.train import QuestionStream, build_optimizer, run_update


def measure_determinism(
    run_cfg: dict[str, Any],
    cfg: dict[str, Any],
    *,
    run_dir: Path,
    policy: GateB2QwenPolicy,
    train_scenes: list[dict[str, Any]],
    features: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Train the same few updates twice with PyTorch's defaults and twice with deterministic algorithms."""
    import torch

    run_dir.mkdir(parents=True, exist_ok=True)
    stream = QuestionStream(train_scenes, cfg, run_cfg["training"])
    start = run_dir / "determinism_start"
    policy.save_checkpoint(start)

    def train_once() -> tuple[float, np.ndarray]:
        policy.load_checkpoint(start)
        optimizer = build_optimizer(policy, run_cfg["training"])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
        policy.train_mode()
        seconds = []
        for number in range(1, run_cfg["determinism"]["updates"] + 1):
            started = time.perf_counter()
            run_update(policy, stream.update(number), features, run_cfg, optimizer, scheduler)
            seconds.append(time.perf_counter() - started)
        weights = np.concatenate(
            [p.detach().float().cpu().numpy().ravel() for group in optimizer.param_groups for p in group["params"]]
        )
        return float(np.median(seconds)), weights

    report: dict[str, Any] = {"updates": run_cfg["determinism"]["updates"]}
    try:
        for name, deterministic in (("default", False), ("deterministic", True)):
            torch.use_deterministic_algorithms(deterministic)
            try:
                (seconds_a, weights_a), (seconds_b, weights_b) = train_once(), train_once()
                report[name] = {
                    "identical": bool(np.array_equal(weights_a, weights_b)),
                    "max_weight_difference": float(np.abs(weights_a - weights_b).max()),
                    "median_update_seconds": [seconds_a, seconds_b],
                }
            except RuntimeError as error:  # PyTorch refuses operations without a deterministic version.
                report[name] = {"error": str(error)}
    finally:
        torch.use_deterministic_algorithms(False)
    (run_dir / "determinism.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
