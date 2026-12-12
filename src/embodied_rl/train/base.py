"""Backend-agnostic RL training contracts, advantage math, and multi-turn stitching.

Intentionally imports neither MLX nor PyTorch so both Apple Silicon (MLX) and
Google Colab Pro (CUDA PyTorch / vLLM) share 100% identical rollout, reward,
advantage, and checkpoint orchestration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol


AdvantageMode = Literal["dr_grpo", "rloo"]
BackendKind = Literal["auto", "mlx", "torch"]


def has_repetition_loop(text: str) -> bool:
    """Detect degenerate runaway repetition loops without false positives on normal code.

    Triggers only when the tail of `text` contains:
      - A non-trivial substring (32..400 chars) repeated 3+ times consecutively at the end, OR
      - The same 40-char chunk appearing 4+ times in the last 1400 chars.
    """
    if len(text) < 200:
        return False
    tail = text[-1600:]

    for period in range(32, min(401, len(tail) // 3 + 1)):
        block = tail[-period:]
        if len(block.strip()) < 16:
            continue
        if tail.endswith(block * 3):
            return True

    window = tail[-40:]
    if len(window.strip()) >= 16 and tail[-1400:].count(window) >= 4:
        return True

    return False


@dataclass
class GRPOConfig:
    """Hyperparameters shared by MLX (Apple Silicon) and PyTorch/vLLM (CUDA) trainers."""

    model_id: str = "mlx-community/Qwen3-1.7B-4bit"
    backend: BackendKind = "auto"
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_num_layers: int = 16
    learning_rate: float = 1e-5
    kl_beta: float = 0.02
    max_grad_norm: float = 0.5
    advantage_mode: AdvantageMode = "dr_grpo"
    group_size: int = 4
    max_completion_tokens: int = 4096
    temperature: float = 0.8
    top_p: float = 0.95
    grad_checkpoint: bool = True
    grad_checkpoint_threshold: int = 2048
    logit_chunk_size: int = 256
    detect_repetition_loops: bool = True
    enable_thinking: bool = False
    # CUDA / Colab Pro options (ignored by MLX backend)
    use_vllm: bool = False
    load_in_4bit: bool = False
    vllm_gpu_memory_utilization: float = 0.48
    vllm_max_model_len: int = 8192
    vllm_quantization: Literal["auto", "fp8", "none"] = "auto"


@dataclass
class CompletionSample:
    """One generated trajectory (single-turn or N-turn) and its tokenized IDs.

    For multi-turn trajectories, `completion_ids` spans everything after the initial
    turn-1 prompt, and `turn_mask` encodes token ownership:
      - 1: Turn-1 assistant tokens (receive Turn-1 advantage A_t1)
      - 0: Simulator/user feedback tokens (zero gradient, zero KL)
      - 2: Subsequent assistant revision/submit tokens (receive repair advantage A_t2)
    """

    prompt_text: str
    completion_text: str
    prompt_ids: list[int]
    completion_ids: list[int]
    gen_seconds: float
    loop_stopped: bool = False
    turn_mask: list[int] | None = None


@dataclass
class StepMetrics:
    """Diagnostics returned after one Dr. GRPO / MT-GRPO / RLOO optimization step."""

    skipped: bool
    loss: float
    kl: float
    grad_norm: float
    weight_delta_l2: float
    mean_reward: float
    reward_std: float
    tokens_generated: int
    gen_tok_per_s: float
    backward_seconds: float
    peak_metal_gb: float
    active_metal_gb: float


def compute_advantages(rewards: list[float], mode: AdvantageMode = "dr_grpo") -> list[float]:
    """Compute group-relative advantages without std division (Dr. GRPO / RLOO)."""
    g = len(rewards)
    if g <= 1:
        return [0.0] * g
    if mode == "rloo":
        total = sum(rewards)
        return [r - (total - r) / (g - 1) for r in rewards]
    mean_r = sum(rewards) / g
    return [r - mean_r for r in rewards]


def compute_turn_advantages(
    turn1_rewards: list[float],
    turn2_rewards: list[float | None] | None = None,
    *,
    mode: AdvantageMode = "dr_grpo",
    lookahead_lambda: float = 0.2,
) -> tuple[list[float], list[float], bool]:
    """Compute decoupled MT-GRPO / GiGPO turn-level advantages without std-dev bias.

    - Turn 1: R1_i = r1_i + lambda * (r2_i if executed else r1_i), centered across all G.
      Prevents broken Turn-1 code from free-riding on a Turn-2 repair.
    - Turn 2..T: R2_i = 0.5 * r_final_i + 0.5 * (r_final_i - r1_i) across active repair samples.
      Rewards both final quality and genuine error-driven improvement (r_final - r1).

    Returns:
        (adv_t1, adv_t2, should_skip)
    """
    n = len(turn1_rewards)
    if n < 2:
        return [0.0] * n, [0.0] * n, True

    if turn2_rewards is None:
        skip = (max(turn1_rewards) - min(turn1_rewards)) < 1e-6
        adv1 = compute_advantages(turn1_rewards, mode=mode)
        return adv1, [0.0] * n, skip

    r1_eff = [
        r1 + lookahead_lambda * (r2 if r2 is not None else r1)
        for r1, r2 in zip(turn1_rewards, turn2_rewards, strict=True)
    ]
    t1_has_var = (max(r1_eff) - min(r1_eff)) >= 1e-6
    adv_t1 = compute_advantages(r1_eff, mode=mode) if t1_has_var else [0.0] * n

    t2_idx = [i for i, r2 in enumerate(turn2_rewards) if r2 is not None]
    adv_t2 = [0.0] * n
    t2_has_var = False
    if len(t2_idx) >= 2:
        r2_obj = [0.5 * float(turn2_rewards[i]) + 0.5 * (float(turn2_rewards[i]) - turn1_rewards[i]) for i in t2_idx]  # type: ignore[arg-type]
        if (max(r2_obj) - min(r2_obj)) >= 1e-6:
            t2_has_var = True
            for i, a in zip(t2_idx, compute_advantages(r2_obj, mode=mode), strict=True):
                adv_t2[i] = a
    elif len(t2_idx) == 1:
        i = t2_idx[0]
        delta = float(turn2_rewards[i]) - turn1_rewards[i]  # type: ignore[arg-type]
        if abs(delta) >= 1e-6:
            t2_has_var = True
            adv_t2[i] = delta

    should_skip = not (t1_has_var or t2_has_var)
    return adv_t1, adv_t2, should_skip


def stitch_multiturn_samples(turn_samples: list[CompletionSample]) -> CompletionSample:
    """Stitch an N-turn rollout [s1, s2, ..., sT] into one masked trajectory.

    Assigns `turn_mask = 1` to Turn-1 assistant tokens, `0` to all simulator feedback /
    chat-template separator tokens, and `2` to Turn-2..T assistant tokens so policy
    gradient and KL act strictly on the model's own generated tokens.
    """
    if not turn_samples:
        raise ValueError("turn_samples must be non-empty")
    if len(turn_samples) == 1:
        return turn_samples[0]

    base_prompt_ids = turn_samples[0].prompt_ids
    combined_comp_ids: list[int] = []
    turn_mask: list[int] = []
    cursor = len(base_prompt_ids)

    for idx in range(len(turn_samples) - 1):
        cur = turn_samples[idx]
        nxt = turn_samples[idx + 1]
        middle_ids = nxt.prompt_ids[cursor:]
        n_asst = min(len(cur.completion_ids), len(middle_ids))
        n_fb = max(0, len(middle_ids) - n_asst)
        tag = 1 if idx == 0 else 2
        combined_comp_ids.extend(middle_ids)
        turn_mask.extend([tag] * n_asst)
        turn_mask.extend([0] * n_fb)
        cursor = len(nxt.prompt_ids)

    last = turn_samples[-1]
    combined_comp_ids.extend(last.completion_ids)
    turn_mask.extend([2] * len(last.completion_ids))

    return CompletionSample(
        prompt_text=turn_samples[0].prompt_text,
        completion_text=last.completion_text,
        prompt_ids=base_prompt_ids,
        completion_ids=combined_comp_ids,
        gen_seconds=sum(s.gen_seconds for s in turn_samples),
        loop_stopped=last.loop_stopped,
        turn_mask=turn_mask,
    )


class PolicyBackend(Protocol):
    """Minimal protocol implemented by both MLXGRPOTrainer (M5) and TorchGRPOTrainer (Colab)."""

    cfg: GRPOConfig
    load_seconds: float

    def trainable_param_count(self) -> int: ...

    def generate_batch(
        self,
        user_prompts: list[str],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> list[CompletionSample]: ...

    def generate_chat_batch(
        self,
        conversations: list[list[dict[str, str]]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> list[CompletionSample]: ...

    def build_multiturn_sample(
        self,
        turn1_sample: CompletionSample,
        turn2_sample: CompletionSample,
    ) -> CompletionSample: ...

    def build_nturn_sample(self, turn_samples: list[CompletionSample]) -> CompletionSample: ...

    def update_step(
        self,
        samples: list[CompletionSample],
        rewards: list[float],
        turn2_rewards: list[float | None] | None = None,
    ) -> StepMetrics: ...

    def save_adapters(self, path: Path) -> Path: ...

    def load_adapters(self, path: Path) -> None: ...
