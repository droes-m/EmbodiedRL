"""Gate B2: Modular Dual-Stream Pretrained LLM + Direct Motor Policy."""

from embodied_rl.b2.prompts import (
    format_b2_goal_instruction,
    inspect_paraphrase_token_lengths,
    load_b2_config,
    split_b2_prompt_around_video_marker,
)

__all__ = [
    "format_b2_goal_instruction",
    "inspect_paraphrase_token_lengths",
    "load_b2_config",
    "split_b2_prompt_around_video_marker",
]
