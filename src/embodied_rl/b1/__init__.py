"""Gate B1: Visual Motion + Instruction -> Action Selection (Qwen3-4B + frozen V-JEPA 2.1)."""

from embodied_rl.b1.baselines import (
    compute_auprc,
    compute_balanced_accuracy,
    evaluate_vjepa_feature_probes,
    run_vjepa_dev_probes,
    summarize_vjepa_clip_feature,
)
from embodied_rl.b1.dataset import (
    audit_splits,
    collect_split,
    compute_dataset_hash,
    extract_rgb_tracker_features,
    load_b1_config,
)
from embodied_rl.b1.model import (
    VIDEO_MARKER,
    GateB1QwenModel,
    format_action_question,
    format_observation_question,
    format_offset_phrase,
    resolve_yes_no_token_ids,
    split_prompt_around_video_marker,
)
from embodied_rl.b1.vision import (
    compute_vision_cache_key,
    encode_split_vision_cache,
    load_vision_cache,
    pool_spatiotemporal_grid_np,
    transform_clip_for_mode,
)

__all__ = [
    "VIDEO_MARKER",
    "GateB1QwenModel",
    "audit_splits",
    "collect_split",
    "compute_auprc",
    "compute_balanced_accuracy",
    "compute_dataset_hash",
    "compute_vision_cache_key",
    "encode_split_vision_cache",
    "evaluate_vjepa_feature_probes",
    "extract_rgb_tracker_features",
    "format_action_question",
    "format_observation_question",
    "format_offset_phrase",
    "load_b1_config",
    "load_vision_cache",
    "pool_spatiotemporal_grid_np",
    "resolve_yes_no_token_ids",
    "run_vjepa_dev_probes",
    "split_prompt_around_video_marker",
    "summarize_vjepa_clip_feature",
    "transform_clip_for_mode",
]
