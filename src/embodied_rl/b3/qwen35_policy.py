"""B3.4: Qwen3.5-4B with its own frozen vision as a robot policy.

The frozen encoder and merger of Qwen3.5 turn a clip into 576 tokens, once. They keep their own place in the prompt, with
the positions the model computes itself (M-RoPE). The prompt is the robot question of B3.3, followed by one learned motor
token:

    <video> Push the orange block into the zone directly above the green one. Which zone is the target: bottom, middle
    or top? Answer with one word. <assistant> <MOTOR>

One pass gives both outputs. The language head at the last token before the motor token names the zone: the readout of
B3.3. The motor token gives the 49 classes and the push, with the heads of the pilot. The motor token never sees a name:
the language head only predicts the next word, which is never added to the input.

Trained are the motor token, the motor heads and a switchable LoRA in the last layers. With the LoRA switched off, the
model must give exactly its original answers.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np

from embodied_rl.b2.interfaces import (
    PRIMARY_ACTION_QUERY_TOKEN,
    build_action_decoder,
    build_motor_latent_encoder,
    build_motor_token_bank,
)
from embodied_rl.b2.model import _build_switchable_lora_linear, _compute_llm_frozen_base_digest
from embodied_rl.b3.qwen35 import Prompt, _chat_text, answer_tokens, check_video_input, video_arguments
from embodied_rl.b3.questions import PLACES

# The projections that get a LoRA: those of the full attention layers and of the linear attention layers.
LORA_TARGETS = {"self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"), "linear_attn": ("in_proj_qkv", "in_proj_z", "out_proj")}
QUERY_TEXT = "<|endoftext|>"  # Its embedding is replaced by the motor token; it only gives that place a text position.
NAMED_KINDS = ("color", "relation")  # A place question says the zone itself, so naming it teaches nothing.
# For the semantic control: every zone gets the name of another one, so no word keeps its meaning.
SWAPPED_NAME = {0: 2, 1: 0, 2: 1}  # bottom -> "top", middle -> "bottom", top -> "middle"
TEXT_CHECK = ["Is Paris the capital of France?", "Is 15 greater than 42?"]


@dataclass
class PolicyOutput:
    logits: Any  # (B, 49) of the motor classes
    offset_norm: Any  # (B,) the push, divided by `offset_scale_mm`
    name_log_probs: Any  # (B, 3) log probability of bottom, middle, top as the next word, all forms of a word together
    hidden_name: Any = None  # (B, hidden) last layer at the last question token, only with `return_hidden`
    hidden_motor: Any = None  # (B, hidden) last layer at the motor token, only with `return_hidden`


def inject_lora(language_model: Any, layers: list[int], *, r: int, alpha: float, seed: int) -> dict[str, Any]:
    """Wrap the projections of `LORA_TARGETS` in the given layers. The LoRA adds nothing until it is trained."""
    import torch

    modules: dict[str, Any] = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 10007)
        for index in layers:
            layer = language_model.layers[index]
            for block_name, names in LORA_TARGETS.items():
                block = getattr(layer, block_name, None)
                if block is None:  # Each layer has either full or linear attention.
                    continue
                for name in names:
                    wrapped = _build_switchable_lora_linear(getattr(block, name), r=r, alpha=alpha)
                    setattr(block, name, wrapped)
                    modules[f"layers.{index}.{block_name}.{name}"] = wrapped
    return modules


class Qwen35MotorPolicy:
    def __init__(self, model: Any, processor: Any, spec: dict[str, Any], *, seed: int) -> None:
        """`model` is a frozen `Qwen3_5ForConditionalGeneration`; `spec` is the `policy` part of the run config."""
        import torch

        self.model, self.processor, self.spec = model, processor, spec
        self.device = model.device
        self.frozen_digest = _compute_llm_frozen_base_digest(model)
        lora = spec["lora"]
        self.lora = inject_lora(model.model.language_model, lora["layers"], r=lora["r"], alpha=lora["alpha"], seed=seed)
        hidden = model.config.text_config.hidden_size
        target_rms = float(model.get_input_embeddings().weight.float().pow(2).mean().sqrt())
        self.text_embedding_rms = target_rms  # The motor token starts at this scale; B2.2 showed what drifting costs.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.motor_tokens = build_motor_token_bank(hidden, target_rms=target_rms).to(self.device)
            self.motor_encoder = build_motor_latent_encoder(hidden_size=hidden, latent_dim=spec["motor_latent_dim"]).to(self.device)
            self.action_decoder = build_action_decoder(
                decoder_type="intercept_1d", latent_dim=spec["motor_latent_dim"], n_actions=spec["n_actions"],
                offset_scale_mm=spec["offset_scale_mm"],
            ).to(self.device)  # fmt: skip
        self.word_tokens = answer_tokens(processor, PLACES, "all_forms")
        self.query_id = processor.tokenizer.convert_tokens_to_ids(QUERY_TEXT)
        self._token_cache: dict[tuple[str | None, str], dict[str, Any]] = {}
        self._blank_clip = np.zeros((spec["frames"], spec["frame_size"], spec["frame_size"], 3), dtype=np.uint8)

    # --- Parameters ---------------------------------------------------------------------------------------------------

    def head_parameters(self) -> list[Any]:
        return [p for module in (self.motor_tokens, self.motor_encoder, self.action_decoder) for p in module.parameters()]

    def lora_parameters(self) -> list[Any]:
        return [p for name in sorted(self.lora) for p in (self.lora[name].lora_A, self.lora[name].lora_B)]

    def parameter_parts(self) -> dict[str, list[Any]]:
        """The trainable parameters in three parts: the learned motor token runs through every layer of the model, so
        its gradient does too (Astra, 17 December 2026: it carries 87% of the squared head gradient)."""
        rest = [p for module in (self.motor_encoder, self.action_decoder) for p in module.parameters()]
        return {"motor_token": list(self.motor_tokens.parameters()), "motor_rest": rest, "lora": self.lora_parameters()}

    def parameter_groups(self, training: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {"name": "motor_head", "params": self.head_parameters(), "lr": training["lr_motor_head"]},
            {"name": "motor_lora", "params": self.lora_parameters(), "lr": training["lr_motor_lora"]},
        ]

    def train_mode(self) -> None:
        """Training mode switches on gradient checkpointing, if asked; Qwen3.5 has no dropout."""
        self.model.train()

    def eval_mode(self) -> None:
        self.model.eval()

    @contextmanager
    def adapter(self, enabled: bool):
        for module in self.lora.values():
            module.adapter_enabled = enabled
        try:
            yield
        finally:
            for module in self.lora.values():
                module.adapter_enabled = True

    def frozen_weights_unchanged(self) -> bool:
        return _compute_llm_frozen_base_digest(self.model) == self.frozen_digest

    def text_logits(self) -> Any:
        """The answers of the original model to two text questions: they may never change."""
        import torch

        inputs = self.processor.tokenizer(TEXT_CHECK, return_tensors="pt", padding=True).to(self.device)
        with torch.inference_mode(), self.adapter(False):
            return self.model(**inputs).logits.float().cpu()

    # --- Input ----------------------------------------------------------------------------------------------------------

    def encode_clips(self, clips: list[np.ndarray]) -> Any:
        """The 576 merged tokens per clip that the language model would receive: `(clips, 576, hidden)`, frozen."""
        import torch

        inputs = self.processor.video_processor(return_tensors="pt", **video_arguments(clips, self.spec["shown_fps"]))
        pixels, grid = inputs["pixel_values_videos"], inputs["video_grid_thw"]
        for clip, part, size in zip(clips, np.split(pixels.numpy(), len(clips)), grid.tolist(), strict=True):
            check_video_input(clip, part, size)
        with torch.inference_mode():
            parts = self.model.model.get_video_features(pixels.to(self.device), grid.to(self.device)).pooler_output
        return torch.stack(tuple(parts)).clone()  # Out of inference mode, so training may use it.

    def prompt_text(self, instruction: str, prompt: str | None = None) -> str:
        """`prompt` replaces the trained question (`spec['prompt']`), for an evaluation under another phrasing."""
        question = (prompt or self.spec["prompt"]).format(instruction=instruction)
        return _chat_text(self.processor, Prompt(question, "clip")) + QUERY_TEXT

    def _tokens(self, instruction: str, prompt: str | None = None) -> dict[str, Any]:
        """The tokens of one prompt. They do not depend on the pixels, so a blank clip of the right size gives them."""
        key = (prompt, instruction)
        if key not in self._token_cache:
            inputs = self.processor(
                text=[self.prompt_text(instruction, prompt)], return_tensors="pt",
                **video_arguments([self._blank_clip], self.spec["shown_fps"]),
            )  # fmt: skip
            tokens = {name: inputs[name][0] for name in ("input_ids", "mm_token_type_ids", "video_grid_thw")}
            if int(tokens["input_ids"][-1]) != self.query_id:
                raise ValueError("The prompt must end with the place of the motor token.")
            self._token_cache[key] = tokens
        return self._token_cache[key]

    # --- Forward --------------------------------------------------------------------------------------------------------

    def forward(
        self,
        video_tokens: Any,
        instructions: list[str],
        *,
        adapter_enabled: bool = True,
        return_hidden: bool = False,
        extra_padding: int = 0,
        prompt: str | None = None,
    ) -> PolicyOutput:
        """`video_tokens[i]` is the clip of `instructions[i]`. Rows of different length are padded on the right: the
        recurrent layers read left to right, so padding after the motor token cannot change anything before it.
        `extra_padding` adds masked tokens to every row, to test exactly that on one question. `prompt` replaces the
        trained question, only to evaluate.
        """
        import torch
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        rows = [self._tokens(instruction, prompt) for instruction in instructions]
        size, length = len(rows), max(len(row["input_ids"]) for row in rows) + extra_padding
        ids = torch.full((size, length), self.processor.tokenizer.pad_token_id, dtype=torch.long)
        types, mask = torch.zeros_like(ids), torch.zeros_like(ids)
        for i, row in enumerate(rows):
            n = len(row["input_ids"])
            ids[i, :n], types[i, :n], mask[i, :n] = row["input_ids"], row["mm_token_type_ids"], 1
        query = torch.tensor([len(row["input_ids"]) - 1 for row in rows], device=self.device)
        ids, types, mask = ids.to(self.device), types.to(self.device), mask.to(self.device)
        batch = torch.arange(size, device=self.device)

        embeds = self.model.get_input_embeddings()(ids)
        motor = self.motor_tokens.get_embeddings((PRIMARY_ACTION_QUERY_TOKEN,)).to(embeds.dtype)
        embeds = embeds.index_put((batch, query), motor.expand(size, -1))
        video = BaseModelOutputWithPooling(pooler_output=tuple(video_tokens.to(embeds.dtype)))
        with self.adapter(adapter_enabled):
            hidden = self.model.model(
                input_ids=ids, inputs_embeds=embeds, attention_mask=mask, mm_token_type_ids=types,
                video_grid_thw=torch.stack([row["video_grid_thw"] for row in rows]).to(self.device),
                mm_encoder_outputs={"video": video}, use_cache=False,
            ).last_hidden_state  # fmt: skip
            log_probs = self.model.lm_head(hidden[batch, query - 1]).float().log_softmax(dim=-1)
        name_log_probs = torch.stack([log_probs[:, group].logsumexp(dim=-1) for group in self.word_tokens], dim=1)
        logits, offset_norm = self.action_decoder.decode(self.motor_encoder(hidden[batch, query].float()), context=None)
        output = PolicyOutput(logits=logits, offset_norm=offset_norm, name_log_probs=name_log_probs)
        if return_hidden:
            output.hidden_name, output.hidden_motor = hidden[batch, query - 1].detach(), hidden[batch, query].detach()
        return output


def naming_targets(kinds: list[str], answers: list[int], words: str) -> tuple[list[bool], list[int]]:
    """Which decisions name their zone, and which word is the target: the right one, or that of `SWAPPED_NAME`."""
    if words not in ("correct", "swapped"):
        raise ValueError(f"Unknown naming words {words!r}.")
    named = [kind in NAMED_KINDS for kind in kinds]
    return named, [answer if words == "correct" else SWAPPED_NAME[answer] for answer in answers]


def decision_losses(output: PolicyOutput, decisions: list[Any], training: dict[str, Any], offset_scale_mm: float) -> dict[str, Any]:
    """Sums over the batch: the motor loss of the pilot (classes + 0.5 x offset, also apart) and the naming loss.

    The naming loss is -log of the probability of the target word, all its forms together (the `all_forms` readout of
    B3.3). B3.3 decided with `first_token`; for a loss the forms with a space must count too.
    """
    import torch

    from embodied_rl.b2.train import compute_b2_decision_losses

    motor = compute_b2_decision_losses(
        output.logits, output.offset_norm,
        torch.tensor([d.action_success for d in decisions], dtype=torch.float32),
        list(decisions[0].action_offsets_mm),
        offset_scale_mm=offset_scale_mm, offset_weight=training["loss_offset_weight"],
        smooth_l1_beta=training["smooth_l1_beta"], offset_targets_mm=[d.offset_target_mm for d in decisions],
    )  # fmt: skip
    named, targets = naming_targets([d.kind for d in decisions], [d.goal_idx for d in decisions], training["naming_words"])
    rows = torch.arange(len(decisions), device=output.name_log_probs.device)
    naming = -output.name_log_probs[rows, torch.tensor(targets, device=rows.device)]
    naming = torch.where(torch.tensor(named, device=rows.device), naming, torch.zeros_like(naming))
    return {
        "motor": motor["loss_total_per_item"].sum(),
        "action": motor["loss_action_per_item"].sum(),
        "offset": motor["loss_offset_per_item"].sum(),
        "naming": naming.sum(),
        "named": sum(named),
    }
