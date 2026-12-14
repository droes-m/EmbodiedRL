"""Gate B1: Visual Motion + Instruction -> Action Selection (Qwen3-4B + frozen V-JEPA 2.1)."""

from embodied_rl.b1.dataset import (
    audit_splits,
    collect_split,
    compute_dataset_hash,
    extract_rgb_tracker_features,
    load_b1_config,
)

__all__ = [
    "audit_splits",
    "collect_split",
    "compute_dataset_hash",
    "extract_rgb_tracker_features",
    "load_b1_config",
]
