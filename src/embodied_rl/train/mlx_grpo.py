"""CleanRL-style on-policy Dr. GRPO / RLOO trainer for Apple Silicon MLX (4-bit QLoRA).

Performance optimizations for Apple Silicon Unified Memory:
  1. Continuous-batching rollout & validation via `mlx_lm.generate.BatchGenerator`
     (with mid-batch `gen.remove([uid])` repetition-loop stopping).
  2. Gated gradient checkpointing active ONLY during training backward passes on LoRA
     layers when sequence length exceeds `grad_checkpoint_threshold` (zero overhead during
     eval/decode and `ref_lp`).
  3. Frozen bottom-layer hidden state reuse (`layers[:first_lora_idx]`) shared between
     `ref_lp` and `cur_lp` + checkpointed chunked `lm_head` log-probs.
  4. Fused gradient-norm & weight-delta reductions (single CPU-GPU sync per step).
"""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.base import create_attention_mask
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import linear_to_lora_layers


AdvantageMode = Literal["dr_grpo", "rloo"]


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
    """Hyperparameters for single-process MLX QLoRA Dr. GRPO / RLOO training."""

    model_id: str = "mlx-community/Qwen3-1.7B-4bit"
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_num_layers: int = 16
    learning_rate: float = 1e-5
    kl_beta: float = 0.02
    max_grad_norm: float = 1.0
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


@dataclass
class CompletionSample:
    """One generated trajectory (single-turn or multi-turn) and its tokenized IDs.

    For multi-turn trajectories, `completion_ids` spans everything after the initial
    turn-1 prompt, and `turn_mask` encodes token ownership:
      - 1: Turn-1 assistant tokens (receive Turn-1 advantage A_t1)
      - 0: Simulator/user feedback tokens (zero gradient, zero KL)
      - 2: Turn-2 assistant tokens (receive Turn-2 repair advantage A_t2)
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
    """Diagnostics returned after one Dr. GRPO / RLOO optimization step."""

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


@contextlib.contextmanager
def _disable_lora(model: nn.Module):
    """Temporarily zero LoRA adapter scales so the same base model acts as pi_ref."""
    saved: list[tuple[nn.Module, float]] = []
    for _, module in model.named_modules():
        if hasattr(module, "lora_a") and hasattr(module, "lora_b") and hasattr(module, "scale"):
            saved.append((module, float(module.scale)))
            module.scale = 0.0
    try:
        yield
    finally:
        for module, orig_scale in saved:
            module.scale = orig_scale


# --- Upgrade #2: Training-only, LoRA-only gated gradient checkpointing ---
_PATCHED_LAYER_TYPES: set[type] = set()
_CHECKPOINT_LAYER_IDS: set[int] = set()
_GRAD_CHECKPOINT_ACTIVE: bool = False


def _install_gated_grad_checkpoint(layers: list[nn.Module], start_idx: int) -> int:
    """Wrap TransformerBlock.__call__ once with a fast training-only gate (zero eval overhead)."""
    if not layers or start_idx >= len(layers):
        return 0
    layer_cls = type(layers[start_idx])
    if layer_cls not in _PATCHED_LAYER_TYPES:
        orig_call = layer_cls.__call__

        def _gated_call(self_layer, *args, **kwargs):
            if _GRAD_CHECKPOINT_ACTIVE and self_layer.training and id(self_layer) in _CHECKPOINT_LAYER_IDS:
                def _inner(params, *a, **kw):
                    self_layer.update(params)
                    return orig_call(self_layer, *a, **kw)

                return mx.checkpoint(_inner)(self_layer.trainable_parameters(), *args, **kwargs)
            return orig_call(self_layer, *args, **kwargs)

        layer_cls.__call__ = _gated_call
        _PATCHED_LAYER_TYPES.add(layer_cls)

    for layer in layers[start_idx:]:
        _CHECKPOINT_LAYER_IDS.add(id(layer))
    return len(layers) - start_idx


@contextlib.contextmanager
def _grad_checkpoint_scope(enabled: bool):
    """Enable gated gradient checkpointing strictly inside this backward scope."""
    global _GRAD_CHECKPOINT_ACTIVE
    prev = _GRAD_CHECKPOINT_ACTIVE
    _GRAD_CHECKPOINT_ACTIVE = enabled
    try:
        yield
    finally:
        _GRAD_CHECKPOINT_ACTIVE = prev


# --- Upgrade #3: Frozen bottom-layer reuse + checkpointed chunked lm_head ---
def _get_backbone_layers(model: nn.Module) -> list[nn.Module] | None:
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers") and hasattr(inner, "embed_tokens") and hasattr(inner, "norm"):
        return inner.layers
    return None


def _has_lora_params(module: nn.Module) -> bool:
    for _, sub in module.named_modules():
        if hasattr(sub, "lora_a") and hasattr(sub, "lora_b"):
            return True
    return False


def _find_first_lora_layer_idx(model: nn.Module) -> int:
    layers = _get_backbone_layers(model)
    if not layers:
        return 0
    for idx, layer in enumerate(layers):
        if _has_lora_params(layer):
            return idx
    return 0


def _project_hidden(model: nn.Module, h: mx.array) -> mx.array:
    """Project hidden states [..., D] to vocab logits [..., V] using tied or untied head."""
    args = getattr(model, "args", None)
    if args is not None and getattr(args, "tie_word_embeddings", False):
        return model.model.embed_tokens.as_linear(h)
    return model.lm_head(h)


def _chunked_logprobs_from_hidden(
    model: nn.Module,
    comp_h: mx.array,
    target: mx.array,
    *,
    chunk_size: int = 256,
    checkpoint_chunks: bool = True,
) -> mx.array:
    """Project [L, D] hidden states in chunks to compute exact per-token completion log-probs."""
    seq_len = int(target.shape[0])
    pieces: list[mx.array] = []
    for i in range(0, seq_len, chunk_size):
        j = min(i + chunk_size, seq_len)
        t_chunk = mx.stop_gradient(target[i:j])

        def _chunk_fn(h_chunk: mx.array, _t: mx.array = t_chunk) -> mx.array:
            logits_c = _project_hidden(model, h_chunk).astype(mx.float32)  # [C, V]
            lse = mx.logsumexp(logits_c, axis=-1)
            chosen = mx.take_along_axis(logits_c, mx.stop_gradient(_t)[:, None], axis=-1).squeeze(-1)
            return chosen - lse

        fn = mx.checkpoint(_chunk_fn) if checkpoint_chunks else _chunk_fn
        pieces.append(fn(comp_h[i:j]))
    return mx.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0]


def _compute_frozen_prefix(
    model: nn.Module,
    prompt_ids: list[int],
    completion_ids: list[int],
    first_lora_idx: int,
) -> tuple[mx.array, mx.array | str | None] | None:
    """Run frozen embedding + bottom layers [0..first_lora_idx) once (shared by ref_lp & cur_lp)."""
    layers = _get_backbone_layers(model)
    if layers is None or first_lora_idx <= 0:
        return None
    inner = model.model
    full_ids = prompt_ids + completion_ids
    tokens = mx.array(full_ids, dtype=mx.int32)[None, :]
    h = inner.embed_tokens(tokens)
    mask = create_attention_mask(h, None)
    for layer in layers[:first_lora_idx]:
        h = layer(h, mask, None)
    return mx.stop_gradient(h), mask


def _sequence_completion_logprobs(
    model: nn.Module,
    prompt_ids: list[int],
    completion_ids: list[int],
    *,
    chunk_size: int = 256,
    checkpoint_chunks: bool = True,
    frozen_prefix: tuple[mx.array, mx.array | str | None] | None = None,
    first_lora_idx: int = 0,
) -> mx.array:
    """Compute exact per-token log p(y_t | x, y_<t) for the completion tokens."""
    start = len(prompt_ids) - 1
    end = start + len(completion_ids)
    target = mx.array(completion_ids, dtype=mx.int32)

    layers = _get_backbone_layers(model)
    has_head = layers is not None and (
        hasattr(model, "lm_head")
        or (
            getattr(getattr(model, "args", None), "tie_word_embeddings", False)
            and hasattr(model.model.embed_tokens, "as_linear")
        )
    )

    if not has_head or chunk_size <= 0:
        full_ids = prompt_ids + completion_ids
        tokens = mx.array(full_ids, dtype=mx.int32)[None, :]
        logits = model(tokens)
        comp_logits = logits[0, start:end, :].astype(mx.float32)
        log_probs = comp_logits - mx.logsumexp(comp_logits, axis=-1, keepdims=True)
        return mx.take_along_axis(log_probs, target[:, None], axis=-1).squeeze(-1)

    if frozen_prefix is not None and first_lora_idx > 0:
        h, mask = frozen_prefix
        for layer in layers[first_lora_idx:]:
            h = layer(h, mask, None)
        hidden = model.model.norm(h)
    else:
        full_ids = prompt_ids + completion_ids
        tokens = mx.array(full_ids, dtype=mx.int32)[None, :]
        hidden = model.model(tokens)

    comp_h = hidden[0, start:end, :]  # [L, D]
    return _chunked_logprobs_from_hidden(
        model,
        comp_h,
        target,
        chunk_size=chunk_size,
        checkpoint_chunks=checkpoint_chunks,
    )


def compute_advantages(rewards: list[float], mode: AdvantageMode = "dr_grpo") -> list[float]:
    """Compute critic-free group advantages without length or std-dev bias."""
    n = len(rewards)
    if n <= 1:
        return [0.0] * n
    mean_r = sum(rewards) / n
    if mode == "rloo":
        return [r - (sum(rewards) - r) / (n - 1) for r in rewards]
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
    - Turn 2: R2_i = 0.5 * r2_i + 0.5 * (r2_i - r1_i) across active Turn-2 samples.
      Rewards both final quality and genuine error-driven improvement (r2 - r1).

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
        r2_obj = [0.5 * turn2_rewards[i] + 0.5 * (turn2_rewards[i] - turn1_rewards[i]) for i in t2_idx]  # type: ignore[operator]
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


def _fused_l2_norm(tree) -> float:
    """Compute global L2 norm across a parameter/gradient tree with a single CPU-GPU sync."""
    leaves = [v.astype(mx.float32) for _, v in tree_flatten(tree)]
    if not leaves:
        return 0.0
    total_sq = sum(mx.sum(v * v) for v in leaves)
    return math.sqrt(float(total_sq.item()))


class MLXGRPOTrainer:
    """Fast, transparent single-process MLX 4-bit QLoRA Dr. GRPO / RLOO trainer."""

    def __init__(self, cfg: GRPOConfig) -> None:
        self.cfg = cfg
        t0 = time.perf_counter()
        self.model, self.tokenizer = load(cfg.model_id)
        self.load_seconds = time.perf_counter() - t0

        self.model.freeze()
        lora_cfg = {
            "rank": cfg.lora_rank,
            "scale": cfg.lora_alpha / cfg.lora_rank,
            "dropout": 0.0,
        }
        linear_to_lora_layers(self.model, cfg.lora_num_layers, lora_cfg)
        self.model.train()

        self.first_lora_idx = _find_first_lora_layer_idx(self.model)
        layers = _get_backbone_layers(self.model)
        self.checkpointed_layers = (
            _install_gated_grad_checkpoint(layers, self.first_lora_idx)
            if (cfg.grad_checkpoint and layers is not None)
            else 0
        )
        self.optimizer = optim.AdamW(learning_rate=cfg.learning_rate)
        mx.eval(self.model.parameters())

    def trainable_param_count(self) -> int:
        return sum(v.size for _, v in tree_flatten(self.model.trainable_parameters()))

    def format_messages(self, messages: list[dict[str, str]]) -> str:
        """Apply chat template to a single-turn or multi-turn message list."""
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(
            self.tokenizer, "chat_template", None
        ):
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.cfg.enable_thinking,
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        return "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)

    def format_prompt(self, user_prompt: str) -> str:
        """Apply chat template to a single user prompt."""
        return self.format_messages(
            [
                {
                    "role": "system",
                    "content": "You are an expert robotics control engineer. Return clean, working Python code.",
                },
                {"role": "user", "content": user_prompt},
            ]
        )

    def generate_chat_batch(
        self,
        conversations: list[list[dict[str, str]]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> list[CompletionSample]:
        """Generate completions for a batch of chat message lists via mlx-lm BatchGenerator.

        Supports mid-batch repetition-loop eviction via `gen.remove([uid])` without
        interrupting sibling completions.
        """
        if not conversations:
            return []
        max_tok = max_tokens or self.cfg.max_completion_tokens
        temp = self.cfg.temperature if temperature is None else temperature
        sampler = make_sampler(temp=temp, top_p=self.cfg.top_p)

        formatted_prompts = [self.format_messages(msgs) for msgs in conversations]
        prompt_id_lists = [self.tokenizer.encode(fp) for fp in formatted_prompts]
        eos_ids = getattr(self.tokenizer, "eos_token_ids", None)
        stop_tokens = [[int(tid)] for tid in eos_ids] if eos_ids else None

        self.model.eval()
        t0 = time.perf_counter()
        gen = BatchGenerator(
            self.model,
            max_tokens=max_tok,
            stop_tokens=stop_tokens,
            sampler=sampler,
            completion_batch_size=max(len(prompt_id_lists), 8),
            prefill_batch_size=min(len(prompt_id_lists), 8),
        )
        try:
            uids = gen.insert(prompt_id_lists, max_tokens=[max_tok] * len(prompt_id_lists))
            tokens_by_uid: dict[int, list[int]] = {uid: [] for uid in uids}
            loop_stopped_by_uid: dict[int, bool] = {uid: False for uid in uids}

            while True:
                responses = gen.next_generated()
                if not responses:
                    break
                to_remove: list[int] = []
                for r in responses:
                    r.prompt_cache = None
                    uid = r.uid
                    if r.finish_reason == "stop":
                        continue
                    tokens_by_uid[uid].append(int(r.token))
                    if r.finish_reason is not None:
                        continue

                    n_gen = len(tokens_by_uid[uid])
                    if (
                        self.cfg.detect_repetition_loops
                        and n_gen >= 128
                        and (n_gen & 15) == 0
                    ):
                        tail_text = self.tokenizer.decode(tokens_by_uid[uid][-420:])
                        if has_repetition_loop(tail_text):
                            loop_stopped_by_uid[uid] = True
                            to_remove.append(uid)

                if to_remove:
                    gen.remove(to_remove)
        finally:
            gen.close()

        total_dt = time.perf_counter() - t0
        self.model.train()

        per_sample_dt = total_dt / len(uids)
        samples: list[CompletionSample] = []
        for idx, uid in enumerate(uids):
            comp_ids = tokens_by_uid[uid]
            text = self.tokenizer.decode(comp_ids) if comp_ids else ""
            if not comp_ids:
                comp_ids = [self.tokenizer.eos_token_id or 0]
            samples.append(
                CompletionSample(
                    prompt_text=formatted_prompts[idx],
                    completion_text=text,
                    prompt_ids=prompt_id_lists[idx],
                    completion_ids=comp_ids,
                    gen_seconds=per_sample_dt,
                    loop_stopped=loop_stopped_by_uid[uid],
                )
            )
        return samples

    def generate_batch(
        self,
        user_prompts: list[str],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> list[CompletionSample]:
        """Generate completions for multiple single-turn prompts concurrently."""
        conversations = [
            [
                {
                    "role": "system",
                    "content": "You are an expert robotics control engineer. Return clean, working Python code.",
                },
                {"role": "user", "content": p},
            ]
            for p in user_prompts
        ]
        return self.generate_chat_batch(
            conversations,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def build_multiturn_sample(
        self,
        turn1_sample: CompletionSample,
        turn2_sample: CompletionSample,
    ) -> CompletionSample:
        """Stitch a 2-turn rollout into one masked trajectory (1 on assistant tokens, 0 on feedback).

        Guarantees policy gradient & KL act strictly on the model's own generated tokens across
        Turn 1 and Turn 2, never on injected simulator feedback tokens.
        """
        t1_prompt_len = len(turn1_sample.prompt_ids)
        t1_comp_len = len(turn1_sample.completion_ids)
        t2_prompt_ids = turn2_sample.prompt_ids

        # Tokens between end of Turn 1 prompt and start of Turn 2 completion:
        # [turn1_completion_tokens..., chat_turn_sep + simulator_feedback_tokens...]
        middle_ids = t2_prompt_ids[t1_prompt_len:]
        # Align turn1 assistant tokens safely at the start of middle_ids
        n_t1_masked = min(t1_comp_len, len(middle_ids))
        n_feedback = max(0, len(middle_ids) - n_t1_masked)

        combined_comp_ids = middle_ids + turn2_sample.completion_ids
        turn_mask = (
            [1] * n_t1_masked
            + [0] * n_feedback
            + [2] * len(turn2_sample.completion_ids)
        )
        return CompletionSample(
            prompt_text=turn1_sample.prompt_text,
            completion_text=turn2_sample.completion_text,
            prompt_ids=turn1_sample.prompt_ids,
            completion_ids=combined_comp_ids,
            gen_seconds=turn1_sample.gen_seconds + turn2_sample.gen_seconds,
            loop_stopped=turn2_sample.loop_stopped,
            turn_mask=turn_mask,
        )

    def generate_group(
        self,
        user_prompt: str,
        group_size: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> list[CompletionSample]:
        """Sample G completions for a single prompt concurrently in one BatchGenerator pass."""
        g = group_size or self.cfg.group_size
        return self.generate_batch(
            [user_prompt] * g,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def _lora_flat_vector_norm_diff(self, before_params: dict[str, mx.array]) -> float:
        diffs = [
            (val - before_params[name]).astype(mx.float32)
            for name, val in tree_flatten(self.model.trainable_parameters())
        ]
        if not diffs:
            return 0.0
        total_sq = sum(mx.sum(d * d) for d in diffs)
        return math.sqrt(float(total_sq.item()))

    def update_step(
        self,
        samples: list[CompletionSample],
        rewards: list[float],
        turn2_rewards: list[float | None] | None = None,
    ) -> StepMetrics:
        """Run one memory-efficient on-policy Dr. GRPO / MT-GRPO update with gradient accumulation."""
        total_toks = sum(len(s.completion_ids) for s in samples)
        total_gen_s = sum(s.gen_seconds for s in samples)
        gen_tok_per_s = total_toks / max(total_gen_s, 1e-6)

        outcome_rewards = (
            [r2 if r2 is not None else r1 for r1, r2 in zip(rewards, turn2_rewards, strict=True)]
            if turn2_rewards is not None
            else rewards
        )
        mean_r = sum(outcome_rewards) / max(len(outcome_rewards), 1)
        var_r = sum((r - mean_r) ** 2 for r in outcome_rewards) / max(len(outcome_rewards), 1)
        std_r = math.sqrt(var_r)

        adv_t1, adv_t2, should_skip = compute_turn_advantages(
            rewards, turn2_rewards, mode=self.cfg.advantage_mode
        )
        # Dynamic sampling (DAPO): skip only when both Turn-1 and Turn-2 have zero variance
        if should_skip:
            return StepMetrics(
                skipped=True,
                loss=0.0,
                kl=0.0,
                grad_norm=0.0,
                weight_delta_l2=0.0,
                mean_reward=mean_r,
                reward_std=std_r,
                tokens_generated=total_toks,
                gen_tok_per_s=gen_tok_per_s,
                backward_seconds=0.0,
                peak_metal_gb=mx.get_peak_memory() / (1024**3),
                active_metal_gb=mx.get_active_memory() / (1024**3),
            )

        before_params = {
            k: mx.array(v) for k, v in tree_flatten(self.model.trainable_parameters())
        }
        mx.eval(*before_params.values())

        t_bwd = time.perf_counter()
        acc_grads = None
        total_loss = 0.0
        total_kl = 0.0
        has_t2 = turn2_rewards is not None and any(r2 is not None for r2 in turn2_rewards)
        norm_denom = float(self.cfg.max_completion_tokens) * float(len(samples)) * (2.0 if has_t2 else 1.0)

        for sample, a1, a2 in zip(samples, adv_t1, adv_t2, strict=True):
            full_len = len(sample.prompt_ids) + len(sample.completion_ids)

            # Compute frozen bottom layers [0..first_lora_idx) once (no grad checkpointing needed)
            with _grad_checkpoint_scope(False):
                frozen_prefix = _compute_frozen_prefix(
                    self.model, sample.prompt_ids, sample.completion_ids, self.first_lora_idx
                )
                if frozen_prefix is not None:
                    mx.eval(frozen_prefix[0])

                if self.cfg.kl_beta > 0.0:
                    with _disable_lora(self.model):
                        ref_lp = mx.stop_gradient(
                            _sequence_completion_logprobs(
                                self.model,
                                sample.prompt_ids,
                                sample.completion_ids,
                                chunk_size=self.cfg.logit_chunk_size,
                                checkpoint_chunks=False,
                                frozen_prefix=frozen_prefix,
                                first_lora_idx=self.first_lora_idx,
                            )
                        )
                    mx.eval(ref_lp)
                else:
                    ref_lp = None

            use_ckpt = self.cfg.grad_checkpoint and (full_len > self.cfg.grad_checkpoint_threshold)
            if sample.turn_mask is not None:
                adv_list = [float(a1) if m == 1 else (float(a2) if m == 2 else 0.0) for m in sample.turn_mask]
                kl_list = [1.0 if m > 0 else 0.0 for m in sample.turn_mask]
                adv_vec = mx.array(adv_list, dtype=mx.float32)
                kl_mask = mx.array(kl_list, dtype=mx.float32)
                mask_sum = max(sum(kl_list), 1.0)
            else:
                adv_vec = None
                kl_mask = None
                mask_sum = float(len(sample.completion_ids))

            def _loss_fn(model: nn.Module) -> tuple[mx.array, mx.array]:
                cur_lp = _sequence_completion_logprobs(
                    model,
                    sample.prompt_ids,
                    sample.completion_ids,
                    chunk_size=self.cfg.logit_chunk_size,
                    checkpoint_chunks=True,
                    frozen_prefix=frozen_prefix,
                    first_lora_idx=self.first_lora_idx,
                )
                if adv_vec is not None:
                    pg_loss = -mx.sum(cur_lp * adv_vec)
                else:
                    pg_loss = -float(a1) * mx.sum(cur_lp)
                if ref_lp is not None and self.cfg.kl_beta > 0.0:
                    log_ratio = ref_lp - cur_lp
                    kl_per_tok = mx.exp(mx.clip(log_ratio, -20.0, 20.0)) - log_ratio - 1.0
                    masked_kl = kl_per_tok * kl_mask if kl_mask is not None else kl_per_tok
                    kl_loss = self.cfg.kl_beta * mx.sum(masked_kl)
                    mean_kl = mx.sum(masked_kl) / mask_sum
                else:
                    kl_loss = mx.array(0.0, dtype=mx.float32)
                    mean_kl = mx.array(0.0, dtype=mx.float32)
                loss = (pg_loss + kl_loss) / norm_denom
                return loss, mean_kl

            with _grad_checkpoint_scope(use_ckpt):
                (loss_val, kl_val), grads = nn.value_and_grad(self.model, _loss_fn)(self.model)
            mx.eval(loss_val, kl_val, grads)

            loss_f = float(loss_val.item())
            if not math.isfinite(loss_f):
                raise FloatingPointError(f"Non-finite RL loss encountered: {loss_f}")

            total_loss += loss_f
            total_kl += float(kl_val.item()) / len(samples)

            if acc_grads is None:
                acc_grads = grads
            else:
                acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
            mx.eval(acc_grads)

        # Single-sync global gradient norm clipping
        grad_norm = _fused_l2_norm(acc_grads)
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite grad_norm: {grad_norm}")
        if grad_norm > self.cfg.max_grad_norm:
            clip_scale = self.cfg.max_grad_norm / (grad_norm + 1e-8)
            acc_grads = tree_map(lambda g: g * clip_scale, acc_grads)

        self.optimizer.update(self.model, acc_grads)
        mx.eval(self.model.parameters(), self.optimizer.state)
        mx.clear_cache()
        bwd_seconds = time.perf_counter() - t_bwd

        weight_delta = self._lora_flat_vector_norm_diff(before_params)
        return StepMetrics(
            skipped=False,
            loss=total_loss,
            kl=total_kl,
            grad_norm=grad_norm,
            weight_delta_l2=weight_delta,
            mean_reward=mean_r,
            reward_std=std_r,
            tokens_generated=total_toks,
            gen_tok_per_s=gen_tok_per_s,
            backward_seconds=bwd_seconds,
            peak_metal_gb=mx.get_peak_memory() / (1024**3),
            active_metal_gb=mx.get_active_memory() / (1024**3),
        )

    def save_adapters(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        weights = dict(tree_flatten(self.model.trainable_parameters()))
        mx.save_safetensors(str(path), weights)

    def load_adapters(self, path: Path) -> None:
        weights = mx.load(str(path))
        self.model.update(tree_unflatten(list(weights.items())))
        mx.eval(self.model.parameters())
