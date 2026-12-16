"""Gate B1 Qwen3-4B + VisualProjector (B1.1) + Optional Last-8-Layer LoRA (B1.2).

Implements Sections 3.2–3.4 of `docs/GATE_B1_IMPLEMENTATIEPLAN.md`:
  - Uses pristine pretrained `Qwen/Qwen3-4B` (BF16 on CUDA) with NO RLVR adapter loaded.
  - Injects 144 projected V-JEPA 2.1 tokens (`4 x 6 x 6`) at a fixed video marker via `inputs_embeds`.
  - Scores binary `Yes/No` questions from the existing LM-head at the exact last valid prompt token:
    `score = logit_yes - logit_no` (padding-invariant and candidate-order-invariant).
  - Supports fast evaluation via KV-cache prefix reuse over `[prefix + 144 visual tokens]`, verified
    against uncached full-forward passes.
  - Provides `run_smoke_test()` implementing the Section 4 Technical Coupling Gate (32-sample overfit
    test, gradient audit, VRAM/throughput measurement, 49-action cached selection timing, reload test).
"""

from __future__ import annotations

from contextlib import nullcontext
import inspect
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np


VIDEO_MARKER = "<|b1_video|>"


# ── Pure-Python Prompt Formatting (Framework-Free, Tested on Mac & Colab) ────

def format_offset_phrase(offset_mm: int) -> str:
    """Format signed millimeter offset into unambiguous English with neutral phrasing for zero."""
    v = int(offset_mm)
    if v == 0:
        return "0 mm (keep centered)"
    if v > 0:
        return f"{v} mm upward"
    return f"{abs(v)} mm downward"


def format_cm_offset_phrase(offset_mm: int) -> str:
    """Format signed millimeter offset into centimetres with unseen wording (Experiment A3: combined semantic transfer)."""
    v = int(offset_mm)
    if v == 0:
        return "zero centimetres sideways (stay centred)"
    cm = abs(v) / 10.0
    cm_str = f"{cm:.1f}".rstrip("0").rstrip(".")
    unit = "centimetre" if abs(cm - 1.0) < 1e-9 else "centimetres"
    if v > 0:
        return f"{cm_str} {unit} towards the top"
    return f"{cm_str} {unit} towards the bottom"


def format_cm_unit_only_phrase(offset_mm: int) -> str:
    """Format signed offset in cm keeping the exact training directional wording (Experiment A2: isolated unit transfer)."""
    v = int(offset_mm)
    if v == 0:
        return "0 cm (keep centered)"
    cm = abs(v) / 10.0
    cm_str = f"{cm:.1f}".rstrip("0").rstrip(".")
    if v > 0:
        return f"{cm_str} cm upward"
    return f"{cm_str} cm downward"


def build_ordered_action_code_map(cfg: dict[str, Any]) -> dict[int, str]:
    """Deterministic spatially ordered bijection from the 49 offsets (-144..+144 mm) to `K00..K48` (`b1.1_ordered`)."""
    ac = cfg["actions"]
    offsets = list(range(int(ac["min_offset_mm"]), int(ac["max_offset_mm"]) + 1, int(ac["step_mm"])))
    return {int(off): f"K{idx:02d}" for idx, off in enumerate(offsets)}


def build_arbitrary_action_code_map(cfg: dict[str, Any]) -> dict[int, str]:
    """Deterministic bijection from the 49 action offsets to opaque codes `K00..K48` (Experiment B: `b1.1_code`)."""
    ac = cfg["actions"]
    offsets = list(range(int(ac["min_offset_mm"]), int(ac["max_offset_mm"]) + 1, int(ac["step_mm"])))
    seed = int(cfg.get("prompts", {}).get("arbitrary_code_seed", 777))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(offsets))
    return {int(off): f"K{int(code_idx):02d}" for off, code_idx in zip(offsets, perm, strict=True)}


def format_action_question(
    cfg: dict[str, Any],
    offset_mm: int,
    goal_name: str,
    *,
    paraphrase_test: bool = False,
    template_idx: int = 0,
    prompt_mode: str | None = None,
) -> str:
    """Format one binary action-outcome question (`train`, `paraphrase`, `unit_only`, `semantic_transfer`, `ordered_code`, or `arbitrary_code`)."""
    prompts_cfg = cfg["prompts"]
    mode = prompt_mode if prompt_mode is not None else ("paraphrase" if paraphrase_test else "train")
    if mode == "train":
        templates = prompts_cfg["action_train"]
        zones = prompts_cfg["zone_phrases_train"]
        if goal_name not in zones:
            raise ValueError(f"Unknown goal_name '{goal_name}'; expected one of {list(zones.keys())}")
        tmpl = str(templates[template_idx % len(templates)])
        return tmpl.format(offset_phrase=format_offset_phrase(offset_mm), zone_phrase=str(zones[goal_name]))
    if mode == "unit_only":
        templates = prompts_cfg["action_train"]
        zones = prompts_cfg["zone_phrases_train"]
        if goal_name not in zones:
            raise ValueError(f"Unknown goal_name '{goal_name}'; expected one of {list(zones.keys())}")
        tmpl = str(templates[template_idx % len(templates)])
        return tmpl.format(offset_phrase=format_cm_unit_only_phrase(offset_mm), zone_phrase=str(zones[goal_name]))
    if mode == "paraphrase":
        templates = prompts_cfg["action_paraphrase_test"]
        zones = prompts_cfg["zone_phrases_test"]
        if goal_name not in zones:
            raise ValueError(f"Unknown goal_name '{goal_name}'; expected one of {list(zones.keys())}")
        tmpl = str(templates[template_idx % len(templates)])
        return tmpl.format(offset_phrase=format_offset_phrase(offset_mm), zone_phrase=str(zones[goal_name]))
    if mode == "semantic_transfer":
        templates = prompts_cfg["semantic_transfer_action"]
        zones = prompts_cfg["semantic_transfer_zones"]
        if goal_name not in zones:
            raise ValueError(f"Unknown goal_name '{goal_name}'; expected one of {list(zones.keys())}")
        tmpl = str(templates[template_idx % len(templates)])
        return tmpl.format(cm_phrase=format_cm_offset_phrase(offset_mm), zone_phrase=str(zones[goal_name]))
    if mode in ("arbitrary_code", "ordered_code"):
        code_map = build_ordered_action_code_map(cfg) if mode == "ordered_code" else build_arbitrary_action_code_map(cfg)
        target_map = prompts_cfg.get("arbitrary_target_codes", {"upper": "Z1", "lower": "Z2"})
        if int(offset_mm) not in code_map:
            raise ValueError(f"Offset {offset_mm} mm missing from {mode} action code map")
        if goal_name not in target_map:
            raise ValueError(f"Unknown goal_name '{goal_name}' for {mode} target codes")
        tmpl = str(prompts_cfg.get("arbitrary_code_template", "Execute action {action_code} for target {target_code}. Will the action succeed?"))
        return tmpl.format(action_code=code_map[int(offset_mm)], target_code=str(target_map[goal_name]))
    raise ValueError(f"Unsupported prompt_mode '{mode}'")


def format_observation_question(
    cfg: dict[str, Any],
    obs_kind: str,
    *,
    semantic_transfer: bool = False,
    prompt_mode: str | None = None,
) -> str:
    mode = prompt_mode if prompt_mode is not None else ("semantic_transfer" if semantic_transfer else "train")
    if mode == "semantic_transfer":
        key = "semantic_transfer_observation"
    elif mode in ("arbitrary_code", "ordered_code"):
        key = "arbitrary_observation_codes"
    else:
        key = "observation"
    obs_map = cfg["prompts"][key]
    if obs_kind not in obs_map:
        raise ValueError(f"Unknown obs_kind '{obs_kind}' in '{key}'; expected one of {list(obs_map.keys())}")
    return str(obs_map[obs_kind])


def cuda_sync(device: str) -> None:
    """Explicit CUDA synchronization for accurate GPU timing measurements."""
    if device == "cuda":
        import torch

        torch.cuda.synchronize()


def build_chat_prompt_with_marker(tokenizer: Any, question: str) -> str:
    """Format `[VIDEO_MARKER + question]` with Qwen3 chat template (thinking disabled)."""
    messages = [{"role": "user", "content": f"{VIDEO_MARKER}\n{question}"}]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except TypeError:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    return f"User: {VIDEO_MARKER}\n{question}\nAssistant: "


def split_prompt_around_video_marker(
    tokenizer: Any,
    question: str,
    *,
    n_visual_tokens: int = 144,
    max_seq_len: int = 256,
) -> tuple[list[int], list[int]]:
    """Tokenize prompt into `(prefix_ids, suffix_ids)` around `VIDEO_MARKER` and enforce `max_seq_len`."""
    rendered = build_chat_prompt_with_marker(tokenizer, question)
    if VIDEO_MARKER not in rendered:
        raise ValueError(f"VIDEO_MARKER '{VIDEO_MARKER}' disappeared during chat template formatting.")
    prefix_text, suffix_text = rendered.split(VIDEO_MARKER, 1)
    prefix_ids = [int(x) for x in tokenizer.encode(prefix_text, add_special_tokens=False)]
    suffix_ids = [int(x) for x in tokenizer.encode(suffix_text, add_special_tokens=False)]
    total_len = len(prefix_ids) + int(n_visual_tokens) + len(suffix_ids)
    if total_len > max_seq_len:
        raise ValueError(
            f"Gate B1 prompt sequence too long: {total_len} > max_seq_len={max_seq_len} "
            f"(prefix={len(prefix_ids)}, vis={n_visual_tokens}, suffix={len(suffix_ids)})"
        )
    return prefix_ids, suffix_ids


def resolve_yes_no_token_ids(
    tokenizer: Any,
    sample_question: str,
    *,
    yes_str: str = "Yes",
    no_str: str = "No",
) -> tuple[int, int]:
    """Verify `yes_str` and `no_str` each tokenize to exact single distinct continuation tokens."""
    prompt = build_chat_prompt_with_marker(tokenizer, sample_question).replace(VIDEO_MARKER, "")
    base_ids = [int(x) for x in tokenizer.encode(prompt, add_special_tokens=False)]
    yes_full = [int(x) for x in tokenizer.encode(prompt + yes_str, add_special_tokens=False)]
    no_full = [int(x) for x in tokenizer.encode(prompt + no_str, add_special_tokens=False)]

    if yes_full[: len(base_ids)] != base_ids or len(yes_full) != len(base_ids) + 1:
        raise ValueError(
            f"Token '{yes_str}' did not form a single clean continuation token "
            f"(base_len={len(base_ids)}, yes_len={len(yes_full)})."
        )
    if no_full[: len(base_ids)] != base_ids or len(no_full) != len(base_ids) + 1:
        raise ValueError(
            f"Token '{no_str}' did not form a single clean continuation token "
            f"(base_len={len(base_ids)}, no_len={len(no_full)})."
        )
    yes_id = yes_full[-1]
    no_id = no_full[-1]
    if yes_id == no_id:
        raise ValueError(f"yes_id and no_id collided on token id {yes_id}!")
    return yes_id, no_id


def _from_pretrained_dtype_kwargs(cls: Any, dtype: Any) -> dict[str, Any]:
    try:
        params = inspect.signature(cls.from_pretrained).parameters
        if "dtype" in params:
            return {"dtype": dtype}
    except (TypeError, ValueError):
        pass
    return {"torch_dtype": dtype}


def _set_activation_checkpointing(model: Any, enabled: bool) -> None:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if enabled:
        if hasattr(base, "activation_checkpointing_enable"):
            base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        elif hasattr(base, "gradient_checkpointing_enable"):
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        if hasattr(base, "activation_checkpointing_disable"):
            base.activation_checkpointing_disable()
        elif hasattr(base, "gradient_checkpointing_disable"):
            base.gradient_checkpointing_disable()


def _repeat_past_key_values(past_kv: Any, batch_size: int) -> Any:
    """Safely replicate a batch-1 `past_key_values` (DynamicCache or legacy tuple) to `batch_size`."""
    import torch

    # Transformers v4/v5 DynamicCache
    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        from transformers.cache_utils import DynamicCache

        new_cache = DynamicCache()
        for layer_idx, (k, v) in enumerate(zip(past_kv.key_cache, past_kv.value_cache, strict=True)):
            new_cache.update(
                k.expand(batch_size, -1, -1, -1).contiguous(),
                v.expand(batch_size, -1, -1, -1).contiguous(),
                layer_idx,
            )
        return new_cache
    # Newer transformers v5 layers API
    if hasattr(past_kv, "layers"):
        from transformers.cache_utils import DynamicCache

        new_cache = DynamicCache()
        for layer_idx, layer in enumerate(past_kv.layers):
            k = layer.keys
            v = layer.values
            new_cache.update(
                k.expand(batch_size, -1, -1, -1).contiguous(),
                v.expand(batch_size, -1, -1, -1).contiguous(),
                layer_idx,
            )
        return new_cache
    # Legacy tuple-of-tuples
    return tuple(
        (
            k.expand(batch_size, -1, -1, -1).contiguous(),
            v.expand(batch_size, -1, -1, -1).contiguous(),
        )
        for k, v in past_kv
    )


# ── PyTorch Model Architecture (B1.1 Projector + B1.2 Last-8-Layer LoRA) ────

def build_visual_projector(
    d_vis: int,
    hidden_size: int,
    *,
    mid_dim: int = 512,
    n_time: int = 4,
    pool_grid: int = 6,
    target_rms: float = 0.02,
):
    """Build `LayerNorm(D_v) -> Linear(D_v, 512) -> GELU -> Linear(512, H)` + factorized (time, row, col) embeddings."""
    import torch
    import torch.nn as nn

    class VisualProjector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.d_vis = int(d_vis)
            self.hidden_size = int(hidden_size)
            self.n_time = int(n_time)
            self.pool_grid = int(pool_grid)
            self.n_tokens = self.n_time * self.pool_grid * self.pool_grid

            self.norm = nn.LayerNorm(self.d_vis)
            self.fc1 = nn.Linear(self.d_vis, int(mid_dim))
            self.act = nn.GELU()
            self.fc2 = nn.Linear(int(mid_dim), self.hidden_size)

            # Factorized learnable spatiotemporal positional embeddings (ordered time, row, col)
            pos_std = max(float(target_rms) * 0.25, 1e-4)
            self.time_emb = nn.Parameter(torch.randn(1, self.n_time, 1, 1, self.hidden_size) * pos_std)
            self.row_emb = nn.Parameter(torch.randn(1, 1, self.pool_grid, 1, self.hidden_size) * pos_std)
            self.col_emb = nn.Parameter(torch.randn(1, 1, 1, self.pool_grid, self.hidden_size) * pos_std)

            # Initialize fc2 so initial projected token RMS matches Qwen3 text embedding RMS
            with torch.no_grad():
                nn.init.normal_(self.fc2.weight, mean=0.0, std=max(float(target_rms) / math.sqrt(mid_dim), 1e-4))
                nn.init.zeros_(self.fc2.bias)

        def forward(self, vis_grid: torch.Tensor) -> torch.Tensor:
            """Project `(B, n_time, g, g, D_v)` -> `(B, n_time * g * g, hidden_size)`."""
            b, t, gh, gw, d = vis_grid.shape
            if (t, gh, gw, d) != (self.n_time, self.pool_grid, self.pool_grid, self.d_vis):
                raise ValueError(
                    f"VisualProjector expected (*, {self.n_time}, {self.pool_grid}, {self.pool_grid}, {self.d_vis}), "
                    f"got {tuple(vis_grid.shape)}"
                )
            x = self.fc2(self.act(self.fc1(self.norm(vis_grid.float()))))
            x = x + self.time_emb + self.row_emb + self.col_emb
            return x.reshape(b, self.n_tokens, self.hidden_size)

    return VisualProjector()


class GateB1QwenModel:
    """Wrapper coupling frozen/LoRA `Qwen3-4B` with trainable `VisualProjector` for binary `Yes/No` scoring."""

    def __init__(
        self,
        *,
        llm: Any,
        tokenizer: Any,
        projector: Any,
        yes_token_id: int,
        no_token_id: int,
        variant: str,
        device: str,
        max_seq_len: int = 256,
    ) -> None:
        self.llm = llm
        self.tokenizer = tokenizer
        self.projector = projector
        self.yes_token_id = int(yes_token_id)
        self.no_token_id = int(no_token_id)
        self.variant = variant
        self.device = device
        self.max_seq_len = int(max_seq_len)

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        *,
        d_vis: int,
        variant: str = "b1.1",
        device: str | None = None,
        llm_override: Any = None,
        tokenizer_override: Any = None,
        projector_init_seed: int | None = None,
    ) -> GateB1QwenModel:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if variant not in ("b1.1", "b1.1_code", "b1.1_ordered", "b1.2"):
            raise ValueError(
                f"Supported Gate B1 variants are 'b1.1', 'b1.1_code', 'b1.1_ordered', or 'b1.2', got '{variant}'"
            )

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if dev == "cuda" else torch.float32
        mcfg = cfg["model"]
        vcfg = cfg["vision"]

        if tokenizer_override is not None:
            tok = tokenizer_override
        else:
            tok = AutoTokenizer.from_pretrained(mcfg["llm_id"], trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        if llm_override is not None:
            llm = llm_override.to(dev)
        else:
            llm = AutoModelForCausalLM.from_pretrained(
                mcfg["llm_id"],
                trust_remote_code=True,
                **_from_pretrained_dtype_kwargs(AutoModelForCausalLM, dtype),
            ).to(dev)

        hidden_size = int(llm.config.hidden_size)
        if llm_override is None and hidden_size != int(mcfg["hidden_size"]):
            raise ValueError(f"Expected Qwen hidden_size={mcfg['hidden_size']}, got {hidden_size}")

        # Freeze ALL pretrained Qwen weights (NO RLVR adapter!)
        for p in llm.parameters():
            p.requires_grad_(False)

        if variant == "b1.2":
            from peft import LoraConfig, get_peft_model

            n_layers = int(getattr(llm.config, "num_hidden_layers", 36))
            last_n = min(int(mcfg.get("lora_last_n_layers", 8)), n_layers)
            layers_to_transform = list(range(n_layers - last_n, n_layers))
            lora_cfg = LoraConfig(
                r=int(mcfg.get("lora_rank", 8)),
                lora_alpha=int(mcfg.get("lora_alpha", 16)),
                lora_dropout=0.0,
                target_modules=list(mcfg.get("lora_targets", ["q_proj", "v_proj"])),
                layers_to_transform=layers_to_transform,
                bias="none",
                task_type="CAUSAL_LM",
            )
            llm = get_peft_model(llm, lora_cfg)

        # Compute exact text embedding RMS to calibrate VisualProjector initialization
        embed_w = llm.get_input_embeddings().weight.detach().float()
        target_rms = float(torch.sqrt((embed_w * embed_w).mean()).item())

        n_time = int(cfg["video"]["history_frames"]) // 2
        pool_grid = int(vcfg["spatial_pool_grid"])
        if projector_init_seed is not None:
            fork_devices = [torch.cuda.current_device()] if dev == "cuda" and torch.cuda.is_available() else []
            with torch.random.fork_rng(devices=fork_devices):
                torch.manual_seed(int(projector_init_seed))
                if fork_devices:
                    torch.cuda.manual_seed_all(int(projector_init_seed))
                projector = build_visual_projector(
                    d_vis=d_vis,
                    hidden_size=hidden_size,
                    mid_dim=int(mcfg.get("projector_mid_dim", 512)),
                    n_time=n_time,
                    pool_grid=pool_grid,
                    target_rms=target_rms,
                ).to(dev)
        else:
            projector = build_visual_projector(
                d_vis=d_vis,
                hidden_size=hidden_size,
                mid_dim=int(mcfg.get("projector_mid_dim", 512)),
                n_time=n_time,
                pool_grid=pool_grid,
                target_rms=target_rms,
            ).to(dev)

        sample_q = format_observation_question(cfg, "direction")
        yes_id, no_id = resolve_yes_no_token_ids(
            tok,
            sample_q,
            yes_str=str(mcfg.get("yes_token", "Yes")),
            no_str=str(mcfg.get("no_token", "No")),
        )

        # Disable KV cache during training & enable non-reentrant activation checkpointing on CUDA
        llm.config.use_cache = False
        if dev == "cuda":
            _set_activation_checkpointing(llm, True)

        return cls(
            llm=llm,
            tokenizer=tok,
            projector=projector,
            yes_token_id=yes_id,
            no_token_id=no_id,
            variant=variant,
            device=dev,
            max_seq_len=int(mcfg.get("max_seq_len", 256)),
        )

    def trainable_parameter_audit(self) -> dict[str, Any]:
        proj_names = [f"projector.{n}" for n, p in self.projector.named_parameters() if p.requires_grad]
        proj_count = sum(p.numel() for p in self.projector.parameters() if p.requires_grad)
        llm_names = [f"llm.{n}" for n, p in self.llm.named_parameters() if p.requires_grad]
        llm_count = sum(p.numel() for p in self.llm.parameters() if p.requires_grad)
        llm_total = sum(p.numel() for p in self.llm.parameters())
        return {
            "variant": self.variant,
            "projector_trainable_params": proj_count,
            "llm_trainable_params": llm_count,
            "llm_frozen_params": llm_total - llm_count,
            "projector_param_names": proj_names,
            "llm_trainable_param_names": llm_names,
            "yes_token_id": self.yes_token_id,
            "no_token_id": self.no_token_id,
        }

    def parameter_groups(self, *, lr_projector: float = 1e-4, lr_lora: float = 2e-5) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = [
            {"params": [p for p in self.projector.parameters() if p.requires_grad], "lr": lr_projector}
        ]
        lora_params = [p for p in self.llm.parameters() if p.requires_grad]
        if lora_params:
            groups.append({"params": lora_params, "lr": lr_lora})
        return groups

    def train_mode(self) -> None:
        self.projector.train()
        self.llm.train()
        self.llm.config.use_cache = False

    def eval_mode(self) -> None:
        self.projector.eval()
        self.llm.eval()

    def _project_visual_features(self, vis_feats, emb_dtype):
        """Shared FP32 projector forward + single cast to LLM embedding dtype (100% identical cached vs uncached)."""
        import torch

        no_autocast = (
            torch.amp.autocast(device_type="cuda", enabled=False) if self.device == "cuda" else nullcontext()
        )
        with no_autocast:
            vis_fp32 = self.projector(vis_feats.to(device=self.device, dtype=torch.float32))
        return vis_fp32.to(dtype=emb_dtype)

    def _embed_tokens(self, token_ids: list[int]):
        import torch

        emb_layer = self.llm.get_input_embeddings()
        ids_t = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        return emb_layer(ids_t)  # (L, H)

    def _resolve_backbone_and_lm_head(self):
        """Return `(backbone, lm_head)` for both plain CausalLM (`B1.1`) and PEFT `PeftModel` (`B1.2`)."""
        causal_lm = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        backbone = getattr(causal_lm, "model", None)
        if backbone is None:
            backbone = getattr(causal_lm, "transformer", None)
        lm_head = (
            causal_lm.get_output_embeddings()
            if hasattr(causal_lm, "get_output_embeddings")
            else getattr(causal_lm, "lm_head", None)
        )
        return backbone, lm_head

    def _project_yes_no_fp32(self, last_hidden_states):
        """Compute exact FP32 `logit_yes - logit_no` directly from post-norm hidden states using frozen `lm_head`.

        Eliminates BF16 0.0625 quantization in the full-vocabulary LM head while keeping 100% identical pretrained
        `Yes`/`No` weights, full gradient flow to projector/LoRA, and lower VRAM (no `[B, L, V]` logits tensor).
        """
        import torch

        _backbone, lm_head = self._resolve_backbone_and_lm_head()
        if lm_head is None or not hasattr(lm_head, "weight"):
            raise RuntimeError("Could not resolve pretrained lm_head weights for FP32 Yes/No projection.")
        no_autocast = (
            torch.amp.autocast(device_type="cuda", enabled=False) if self.device == "cuda" else nullcontext()
        )
        with no_autocast:
            h_f32 = last_hidden_states.float()
            w_yes = lm_head.weight[self.yes_token_id].float()
            w_no = lm_head.weight[self.no_token_id].float()
            scores = torch.matmul(h_f32, w_yes - w_no)
            bias = getattr(lm_head, "bias", None)
            if bias is not None:
                scores = scores + (bias[self.yes_token_id].float() - bias[self.no_token_id].float())
        return scores

    def score_binary(
        self,
        vis_feats,
        questions: list[str],
        *,
        include_vision: bool = True,
    ):
        """Full-forward padding-invariant & candidate-order-invariant binary logit difference `yes - no`.

        Args:
            vis_feats: Tensor `(B, n_time, g, g, D_v)` (ignored if `include_vision=False`).
            questions: List of `B` English question strings.
        Returns:
            Tensor `(B,)` float32 of `logit_yes - logit_no` at each item's exact last valid prompt token.
        """
        import torch

        b_size = len(questions)
        emb_dtype = self.llm.get_input_embeddings().weight.dtype
        hidden_size = int(self.llm.config.hidden_size)

        if include_vision:
            vis_emb = self._project_visual_features(vis_feats, emb_dtype)  # (B, N_vis, H)
            n_vis = vis_emb.shape[1]
        else:
            vis_emb = None
            n_vis = 0

        seqs: list[torch.Tensor] = []
        lengths: list[int] = []
        for i, q in enumerate(questions):
            pref_ids, suff_ids = split_prompt_around_video_marker(
                self.tokenizer,
                q,
                n_visual_tokens=n_vis,
                max_seq_len=self.max_seq_len,
            )
            parts = []
            if pref_ids:
                parts.append(self._embed_tokens(pref_ids))
            if vis_emb is not None:
                parts.append(vis_emb[i])
            if suff_ids:
                parts.append(self._embed_tokens(suff_ids))
            seq_i = torch.cat(parts, dim=0)  # (L_i, H)
            seqs.append(seq_i)
            lengths.append(int(seq_i.shape[0]))

        max_l = max(lengths)
        # Right-pad with zeros, explicit attention_mask & exact position_ids -> 100% padding-invariant!
        inputs_embeds = torch.zeros((b_size, max_l, hidden_size), dtype=emb_dtype, device=self.device)
        attention_mask = torch.zeros((b_size, max_l), dtype=torch.long, device=self.device)
        for i, seq_i in enumerate(seqs):
            l_i = lengths[i]
            inputs_embeds[i, :l_i] = seq_i
            attention_mask[i, :l_i] = 1
        position_ids = (attention_mask.cumsum(dim=1) - 1).clamp(min=0)

        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if self.device == "cuda" else nullcontext()
        )
        batch_idx = torch.arange(b_size, device=self.device)
        last_pos = torch.tensor([l - 1 for l in lengths], dtype=torch.long, device=self.device)
        backbone, lm_head = self._resolve_backbone_and_lm_head()
        if backbone is not None and lm_head is not None and hasattr(lm_head, "weight"):
            with autocast_ctx:
                out = backbone(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                )
                last_h = out.last_hidden_state[batch_idx, last_pos]  # (B, H)
            return self._project_yes_no_fp32(last_h)

        with autocast_ctx:
            out = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            )
            logits = out.logits  # (B, max_l, V)
        last_logits = logits[batch_idx, last_pos]  # (B, V)
        scores = last_logits[:, self.yes_token_id].float() - last_logits[:, self.no_token_id].float()
        return scores

    def score_candidates_with_prefix_cache(
        self,
        vis_feat_single,
        questions: list[str],
        *,
        candidate_batch_size: int = 16,
    ):
        """Fast evaluation: compute `[prefix + 144 visual tokens]` KV-cache ONCE and score all candidate suffixes.

        Requires all `questions` to share the exact same prefix before `VIDEO_MARKER` (always true for
        identical chat template!).
        """
        import torch

        if not questions:
            return torch.zeros(0, dtype=torch.float32, device=self.device)

        self.eval_mode()
        emb_dtype = self.llm.get_input_embeddings().weight.dtype
        hidden_size = int(self.llm.config.hidden_size)
        n_vis = self.projector.n_tokens

        parsed = [
            split_prompt_around_video_marker(
                self.tokenizer, q, n_visual_tokens=n_vis, max_seq_len=self.max_seq_len
            )
            for q in questions
        ]
        shared_prefix_ids = parsed[0][0]
        if any(p != shared_prefix_ids for p, _s in parsed):
            raise ValueError("All questions in score_candidates_with_prefix_cache must share the exact same prefix!")

        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if self.device == "cuda" else nullcontext()
        )
        backbone, lm_head = self._resolve_backbone_and_lm_head()
        use_fp32_hidden_head = backbone is not None and lm_head is not None and hasattr(lm_head, "weight")
        all_scores: list[torch.Tensor] = []
        with torch.inference_mode():
            vf = vis_feat_single.unsqueeze(0) if vis_feat_single.ndim == 4 else vis_feat_single
            # Run projector explicitly in FP32 OUTSIDE autocast_ctx so cached & uncached embeddings are bit-identical!
            vis_emb = self._project_visual_features(vf, emb_dtype)  # (1, N_vis, H)
            with autocast_ctx:
                if shared_prefix_ids:
                    pref_emb = self._embed_tokens(shared_prefix_ids).unsqueeze(0)
                    prefix_full = torch.cat([pref_emb, vis_emb], dim=1)  # (1, L_pref, H)
                else:
                    prefix_full = vis_emb

                l_pref = int(prefix_full.shape[1])
                pref_mask = torch.ones((1, l_pref), dtype=torch.long, device=self.device)
                pref_pos = torch.arange(l_pref, dtype=torch.long, device=self.device).unsqueeze(0)
                pref_runner = backbone if use_fp32_hidden_head else self.llm
                pref_out = pref_runner(
                    inputs_embeds=prefix_full,
                    attention_mask=pref_mask,
                    position_ids=pref_pos,
                    use_cache=True,
                )
                base_kv = pref_out.past_key_values

                for s in range(0, len(parsed), candidate_batch_size):
                    chunk = parsed[s : s + candidate_batch_size]
                    bs = len(chunk)
                    suff_embs = [self._embed_tokens(s_ids) for _p, s_ids in chunk]
                    suff_lens = [int(e.shape[0]) for e in suff_embs]
                    max_s = max(suff_lens)

                    suff_in = torch.zeros((bs, max_s, hidden_size), dtype=emb_dtype, device=self.device)
                    attn_mask = torch.zeros((bs, l_pref + max_s), dtype=torch.long, device=self.device)
                    attn_mask[:, :l_pref] = 1
                    pos_ids = torch.zeros((bs, max_s), dtype=torch.long, device=self.device)
                    for bi, (se, sl) in enumerate(zip(suff_embs, suff_lens, strict=True)):
                        suff_in[bi, :sl] = se
                        attn_mask[bi, l_pref : l_pref + sl] = 1
                        pos_ids[bi, :sl] = torch.arange(l_pref, l_pref + sl, dtype=torch.long, device=self.device)

                    kv_b = _repeat_past_key_values(base_kv, bs)
                    cache_pos = torch.arange(l_pref, l_pref + max_s, dtype=torch.long, device=self.device)
                    b_idx = torch.arange(bs, device=self.device)
                    last_p = torch.tensor([sl - 1 for sl in suff_lens], dtype=torch.long, device=self.device)
                    if use_fp32_hidden_head:
                        out_b = backbone(
                            inputs_embeds=suff_in,
                            attention_mask=attn_mask,
                            position_ids=pos_ids,
                            cache_position=cache_pos,
                            past_key_values=kv_b,
                            use_cache=False,
                        )
                        last_h = out_b.last_hidden_state[b_idx, last_p]
                        sc_b = self._project_yes_no_fp32(last_h)
                    else:
                        out_b = self.llm(
                            inputs_embeds=suff_in,
                            attention_mask=attn_mask,
                            position_ids=pos_ids,
                            cache_position=cache_pos,
                            past_key_values=kv_b,
                            use_cache=False,
                        )
                        last_logits = out_b.logits[b_idx, last_p]
                        sc_b = last_logits[:, self.yes_token_id].float() - last_logits[:, self.no_token_id].float()
                    all_scores.append(sc_b)

        return torch.cat(all_scores, dim=0)

    def score_history_suite_with_prefix_cache(
        self,
        vis_feat_single,
        cfg: dict[str, Any],
        offsets_mm: list[int],
        *,
        goal_names: list[str] | None = None,
        obs_kinds: list[str] | None = None,
        prompt_mode: str = "train",
        template_idx: int = 0,
        candidate_batch_size: int = 16,
    ) -> dict[str, Any]:
        """Score ALL goals (2x49 actions) + observation questions in ONE shared `[prefix + 144 vis]` KV-cache pass."""
        g_names = goal_names if goal_names is not None else [str(g["name"]) for g in cfg["goals"]]
        o_kinds = obs_kinds if obs_kinds is not None else ["direction", "speed", "rotation"]
        sem_obs = prompt_mode == "semantic_transfer"

        questions: list[str] = []
        slices: list[tuple[str, str, int, int]] = []
        for gname in g_names:
            start = len(questions)
            for off in offsets_mm:
                questions.append(
                    format_action_question(cfg, int(off), gname, prompt_mode=prompt_mode, template_idx=template_idx)
                )
            slices.append(("action", gname, start, len(questions)))
        for okind in o_kinds:
            start = len(questions)
            questions.append(format_observation_question(cfg, okind, prompt_mode=prompt_mode))
            slices.append(("obs", okind, start, len(questions)))

        scores_np = (
            self.score_candidates_with_prefix_cache(
                vis_feat_single, questions, candidate_batch_size=candidate_batch_size
            )
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        action_scores: dict[str, np.ndarray] = {}
        obs_scores: dict[str, float] = {}
        for kind, name, st, en in slices:
            if kind == "action":
                action_scores[name] = scores_np[st:en]
            else:
                obs_scores[name] = float(scores_np[st])
        return {"action_scores": action_scores, "obs_scores": obs_scores}

    def save_checkpoint(self, ckpt_dir: Path | str) -> Path:
        import torch

        cdir = Path(ckpt_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        torch.save(self.projector.state_dict(), cdir / "projector.pt")
        if self.variant == "b1.2" and hasattr(self.llm, "save_pretrained"):
            self.llm.save_pretrained(str(cdir / "lora"))
        (cdir / "audit.json").write_text(
            json.dumps(self.trainable_parameter_audit(), indent=2) + "\n", encoding="utf-8"
        )
        return cdir

    def load_checkpoint(self, ckpt_dir: Path | str) -> None:
        import torch

        cdir = Path(ckpt_dir)
        audit_p = cdir / "audit.json"
        if audit_p.exists():
            audit_meta = json.loads(audit_p.read_text(encoding="utf-8"))
            ckpt_var = audit_meta.get("variant")
            if ckpt_var and ckpt_var != self.variant:
                raise ValueError(
                    f"Checkpoint variant mismatch at {cdir}: checkpoint='{ckpt_var}' vs model='{self.variant}'"
                )
        proj_p = cdir / "projector.pt"
        if not proj_p.exists():
            raise FileNotFoundError(f"Missing projector.pt in checkpoint directory: {cdir}")
        self.projector.load_state_dict(
            torch.load(proj_p, map_location=self.device, weights_only=True), strict=True
        )
        lora_dir = cdir / "lora"
        if self.variant == "b1.2":
            if not lora_dir.exists():
                raise FileNotFoundError(f"Variant 'b1.2' requires LoRA adapter directory, missing: {lora_dir}")
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            st_file = lora_dir / "adapter_model.safetensors"
            bin_file = lora_dir / "adapter_model.bin"
            if st_file.exists():
                sd = load_file(str(st_file))
            elif bin_file.exists():
                sd = torch.load(bin_file, map_location=self.device, weights_only=True)
            else:
                raise FileNotFoundError(f"No LoRA weights found in {lora_dir}")
            res = set_peft_model_state_dict(self.llm, sd)
            if res is not None:
                unexpected = getattr(res, "unexpected_keys", [])
                missing_lora = [k for k in getattr(res, "missing_keys", []) if "lora_" in k]
                if unexpected or missing_lora:
                    raise RuntimeError(
                        f"Incompatible LoRA weights in {lora_dir}: missing_lora={missing_lora[:5]}, unexpected={unexpected[:5]}"
                    )


def run_smoke_test(
    cfg: dict[str, Any],
    *,
    split_name: str = "dev",
    variant: str = "b1.1",
    out_dir: Path | None = None,
    run_dir: Path | None = None,
    max_updates: int = 200,
    batch_n: int = 32,
    seed: int = 101,
) -> dict[str, Any]:
    """Run Section 4 Technical Coupling Gate on `dev` V-JEPA 2.1 cache (L4 ~5 CU smoke test)."""
    import torch
    import torch.nn.functional as F

    from embodied_rl.b1.dataset import get_dataset_dir
    from embodied_rl.b1.vision import load_split_manifest, load_vision_cache, resolve_vision_cache_dir

    torch.manual_seed(seed)
    ds_dir = get_dataset_dir(cfg, out_dir=out_dir)
    manifest = load_split_manifest(ds_dir, split_name)
    expected_hids = {str(r["history_id"]) for r in manifest}
    cache_dir = resolve_vision_cache_dir(cfg, split_name, out_dir=out_dir, clip_mode="full")
    feats, vis_meta = load_vision_cache(cache_dir, verify_checksums=True, expected_history_ids=expected_hids)
    labels_path = ds_dir / "splits" / split_name / "labels.jsonl"
    labels = [json.loads(ln) for ln in labels_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lat_labels = [r for r in labels if r["pair_kind"] == "lateral" and r["history_id"] in feats]

    # Build exact balanced 32-sample batch (16 upward + 16 downward)
    ups = [r for r in lat_labels if r["obs_labels"]["moving_up"]][: batch_n // 2]
    dns = [r for r in lat_labels if not r["obs_labels"]["moving_up"]][: batch_n // 2]
    chosen = ups + dns
    if len(chosen) < 4:
        raise ValueError(f"Not enough lateral samples in '{split_name}' for smoke test (got {len(chosen)})")

    print(f"[GateB1/smoke:{variant}] Loading pristine Qwen3-4B + VisualProjector (D_v={vis_meta['d_vis']})...", flush=True)
    wrapper = GateB1QwenModel.from_config(cfg, d_vis=int(vis_meta["d_vis"]), variant=variant)
    audit = wrapper.trainable_parameter_audit()
    print(
        f"[GateB1/smoke:{variant}] Params: projector={audit['projector_trainable_params']:,} | "
        f"llm_trainable={audit['llm_trainable_params']:,} | llm_frozen={audit['llm_frozen_params']:,}",
        flush=True,
    )

    q_dir = format_observation_question(cfg, "direction")
    # 1) Text-only zero-vision bias check
    wrapper.eval_mode()
    with torch.inference_mode():
        text_only_score = float(wrapper.score_binary(None, [q_dir], include_vision=False)[0].item())

    # 2) Technical coupling overfit test on fixed balanced 32-sample direction batch (<= 200 updates -> >= 95% acc)
    vis_batch = torch.from_numpy(np.stack([feats[r["history_id"]] for r in chosen], axis=0))
    y_batch = torch.tensor(
        [1.0 if r["obs_labels"]["moving_up"] else 0.0 for r in chosen],
        dtype=torch.float32,
        device=wrapper.device,
    )
    q_batch = [q_dir] * len(chosen)

    tcfg = cfg["training"]
    opt = torch.optim.AdamW(
        wrapper.parameter_groups(
            lr_projector=float(tcfg.get("lr_projector", 1e-4)),
            lr_lora=float(tcfg.get("lr_lora", 2e-5)),
        ),
        weight_decay=1e-2,
    )
    micro_bs = 4 if wrapper.device == "cuda" else 2
    first_grad_norm = None
    best_acc = 0.0
    reached_95_at = None
    curve: list[dict[str, Any]] = []
    if wrapper.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    cuda_sync(wrapper.device)
    t_train0 = time.perf_counter()

    for upd in range(1, max_updates + 1):
        wrapper.train_mode()
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        correct = 0
        for s in range(0, len(chosen), micro_bs):
            e = min(len(chosen), s + micro_bs)
            scores = wrapper.score_binary(vis_batch[s:e], q_batch[s:e], include_vision=True)
            loss = F.binary_cross_entropy_with_logits(scores, y_batch[s:e]) * ((e - s) / len(chosen))
            loss.backward()
            total_loss += float(loss.item())
            correct += int(((scores.detach() > 0.0) == (y_batch[s:e] > 0.5)).sum().item())

        proj_grads = [p.grad for p in wrapper.projector.parameters() if p.grad is not None]
        if not proj_grads:
            raise RuntimeError("Projector received NO gradients during backward!")
        p_gnorm = float(torch.sqrt(sum((g.float() * g.float()).sum() for g in proj_grads)).item())
        if not math.isfinite(p_gnorm) or p_gnorm <= 0.0:
            raise RuntimeError(f"Invalid projector gradient norm on update {upd}: {p_gnorm}")
        if first_grad_norm is None:
            first_grad_norm = p_gnorm

        torch.nn.utils.clip_grad_norm_(
            [p for p in wrapper.projector.parameters() if p.requires_grad]
            + [p for p in wrapper.llm.parameters() if p.requires_grad],
            max_norm=float(tcfg.get("grad_clip", 1.0)),
        )
        opt.step()

        acc = correct / len(chosen)
        if acc > best_acc:
            best_acc = acc
        curve.append(
            {
                "update": upd,
                "loss": round(float(total_loss), 4),
                "acc": round(float(acc), 4),
                "proj_grad_norm": round(float(p_gnorm), 4),
            }
        )
        if upd % 20 == 0 or acc >= 0.95:
            print(
                f"[GateB1/smoke:{variant}] upd={upd:3d}/{max_updates} loss={total_loss:.4f} "
                f"acc={100*acc:.1f}% proj_gn={p_gnorm:.4f}",
                flush=True,
            )
        if acc >= 0.95:
            reached_95_at = upd
            break

    cuda_sync(wrapper.device)
    train_s = time.perf_counter() - t_train0

    # 3) Verify KV-cache prefix scoring equivalence (matched batch size 8 vs 8) & time full 49-action choice
    offsets = chosen[0]["action_offsets_mm"]
    action_qs = [format_action_question(cfg, off, "upper") for off in offsets]
    wrapper.eval_mode()
    with torch.inference_mode():
        cuda_sync(wrapper.device)
        t_eval0 = time.perf_counter()
        cached_49 = wrapper.score_candidates_with_prefix_cache(vis_batch[0], action_qs, candidate_batch_size=16)
        cuda_sync(wrapper.device)
        eval_49_s = time.perf_counter() - t_eval0
        cached_8 = wrapper.score_candidates_with_prefix_cache(vis_batch[0], action_qs[:8], candidate_batch_size=8)
        uncached_8 = wrapper.score_binary(vis_batch[0:1].expand(8, -1, -1, -1, -1), action_qs[:8], include_vision=True)
        cache_max_diff = float((cached_8 - uncached_8).abs().max().item())
        cache_prob_max_diff = float((torch.sigmoid(cached_8) - torch.sigmoid(uncached_8)).abs().max().item())

    # 4) Verify checkpoint save & reload equivalence (exact same call/batch size before vs after reload!)
    rdir = run_dir or (Path(cfg.get("runs_root", "runs/b1")) / f"smoke_{variant}_{split_name}")
    ckpt_path = wrapper.save_checkpoint(rdir / "ckpt")
    scores_before = cached_8.cpu().numpy()
    wrapper.load_checkpoint(ckpt_path)
    with torch.inference_mode():
        scores_after = wrapper.score_candidates_with_prefix_cache(
            vis_batch[0], action_qs[:8], candidate_batch_size=8
        ).cpu().numpy()
    reload_max_diff = float(np.max(np.abs(scores_before - scores_after)))

    peak_alloc_gb = (
        round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3) if wrapper.device == "cuda" else 0.0
    )
    peak_res_gb = (
        round(float(torch.cuda.max_memory_reserved()) / (1024**3), 3) if wrapper.device == "cuda" else 0.0
    )

    # CUDA bfloat16 on 36-layer Qwen3-4B has ~0.0625-0.1875 split-SDPA ULP variance (~0.04 prob near logit 0.5)
    kv_parity_ok = (
        (cache_max_diff < 0.25 and cache_prob_max_diff < 0.06)
        if wrapper.device == "cuda"
        else (cache_max_diff < 0.05)
    )
    report = {
        "variant": variant,
        "split": split_name,
        "device": wrapper.device,
        "trainable_audit": audit,
        "text_only_direction_logit": round(text_only_score, 4),
        "first_projector_grad_norm": round(first_grad_norm or 0.0, 6),
        "best_32sample_acc": round(best_acc, 4),
        "reached_95pct_at_update": reached_95_at,
        "train_seconds": round(train_s, 2),
        "eval_49_actions_seconds": round(eval_49_s, 3),
        "kv_cache_vs_full_max_diff": round(cache_max_diff, 5),
        "kv_cache_vs_full_prob_max_diff": round(cache_prob_max_diff, 5),
        "cached_8_sample": [round(float(x), 4) for x in cached_8.cpu().tolist()],
        "uncached_8_sample": [round(float(x), 4) for x in uncached_8.cpu().tolist()],
        "reload_max_diff": round(reload_max_diff, 6),
        "peak_vram_allocated_gb": peak_alloc_gb,
        "peak_vram_reserved_gb": peak_res_gb,
        "curve": curve,
        "technical_coupling_passed": bool(
            (first_grad_norm is not None and first_grad_norm > 0.0)
            and (reached_95_at is not None)
            and kv_parity_ok
            and (reload_max_diff < 1e-3)
        ),
    }
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
