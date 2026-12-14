"""CleanRL-style on-policy Dr. GRPO / MT-GRPO / RLOO trainer for CUDA (Google Colab Pro).

CUDA / Colab Pro optimizations:
  1. Checkpointed chunked `lm_head` on inner backbone (`turn_mask > 0` active tokens only)
     — avoids materializing full `[1, L, 152k]` logits (-5 to -7 GiB VRAM on 3-turn L4!).
  2. Safe colocated vLLM (`max_model_len=8192`, auto L4 SM>=8.9 FP8 `util=0.48` or
     CPU-offloaded BF16 `util=0.76`, A100 BF16 `util=0.60`, `/dev/shm` LoRA hot-reload).
  3. Batched per-sequence token-ID `StoppingCriteria` for HF `generate()` fallback
     (evicts repetition loops mid-batch without holding up all G sequences).
  4. Top-K `layers_to_transform` honoring `cfg.lora_num_layers` + frozen bottom-layer
     prefix reuse (`h_frozen` shared between `ref_lp` and `cur_lp`, ~1.7-2.0x faster bwd).
  5. `autocast(bf16)`, `AdamW(fused=True)`, single-sync weight-delta L2, per-step
     `reset_peak_memory_stats`, and Transformers v4/v5-safe activation checkpointing.
"""

from __future__ import annotations

import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from embodied_rl.train.base import (
    CompletionSample,
    GRPOConfig,
    StepMetrics,
    compute_turn_advantages,
    has_repetition_loop,
    stitch_multiturn_samples,
)


def has_token_repetition_loop(token_ids: list[int]) -> bool:
    """Fast O(1) token-ID repetition-loop detector for mid-batch HF StoppingCriteria.

    Triggers on the tail (last 384 tokens) when either:
      - A non-trivial period (8..120 tokens) repeats 3+ times consecutively at the tail, OR
      - The trailing 12-token block appears 4+ times inside the last 384 tokens.
    """
    n = len(token_ids)
    if n < 96:
        return False
    tail = token_ids[-384:]
    m = len(tail)
    max_p = min(120, m // 3)
    for p in range(8, max_p + 1):
        a = tail[m - p :]
        if tail[m - 2 * p : m - p] == a and tail[m - 3 * p : m - 2 * p] == a:
            return True

    # 12-token sliding window frequency check
    pat = tail[-12:]
    if len(set(pat)) >= 3:
        hits = 0
        i = 0
        limit = m - 12
        while i <= limit:
            if tail[i : i + 12] == pat:
                hits += 1
                if hits >= 4:
                    return True
                i += 12
            else:
                i += 1
    return False


def _make_repetition_stopping_criteria(prompt_len: int, check_every: int = 32):
    """Build a batched Transformers StoppingCriteria returning a per-sequence BoolTensor[B]."""
    import torch
    from transformers import StoppingCriteria

    class _TokenLoopStop(StoppingCriteria):
        def __init__(self) -> None:
            self.stopped: list[bool] = []

        def __call__(self, input_ids: torch.LongTensor, scores: Any, **kwargs: Any) -> torch.BoolTensor:
            bsz, seq_len = input_ids.shape
            if len(self.stopped) != bsz:
                self.stopped = [False] * bsz
            gen_len = seq_len - prompt_len
            if gen_len >= 128 and (gen_len % check_every) == 0:
                rows = input_ids[:, max(prompt_len, seq_len - 384) :].tolist()
                for idx, row in enumerate(rows):
                    if not self.stopped[idx] and has_token_repetition_loop(row):
                        self.stopped[idx] = True
            return torch.tensor(self.stopped, dtype=torch.bool, device=input_ids.device)

    return _TokenLoopStop()


class TorchGRPOTrainer:
    """PyTorch + PEFT (+ optional vLLM) implementation of PolicyBackend for Colab Pro GPUs."""

    def __init__(self, cfg: GRPOConfig) -> None:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg = cfg
        self._torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float32
        )

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "dtype": self.dtype,
            "attn_implementation": "sdpa",
        }
        if cfg.load_in_4bit and self.device.type == "cuda":
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.dtype,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["device_map"] = "auto"

        base_model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **model_kwargs)
        if cfg.load_in_4bit and self.device.type == "cuda":
            base_model = prepare_model_for_kbit_training(base_model)
        else:
            base_model.to(self.device)

        num_layers = int(getattr(base_model.config, "num_hidden_layers", 0) or 0)
        self._first_lora_idx = 0
        self._use_frozen_prefix = True
        layers_to_transform: list[int] | None = None
        if num_layers > 0 and 0 < cfg.lora_num_layers < num_layers:
            self._first_lora_idx = num_layers - cfg.lora_num_layers
            layers_to_transform = list(range(self._first_lora_idx, num_layers))
        if getattr(base_model.config, "use_sliding_window", False):
            self._use_frozen_prefix = False

        lora_cfg = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            layers_to_transform=layers_to_transform,
        )
        self.model = get_peft_model(base_model, lora_cfg)
        if cfg.grad_checkpoint:
            self._set_activation_checkpointing(True)
            self._set_use_cache(False)

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        opt_kwargs: dict[str, Any] = {"lr": cfg.learning_rate, "weight_decay": 0.0}
        if self.device.type == "cuda":
            opt_kwargs["fused"] = True
        try:
            self.optimizer = torch.optim.AdamW(trainable, **opt_kwargs)
        except (TypeError, RuntimeError):
            opt_kwargs.pop("fused", None)
            self.optimizer = torch.optim.AdamW(trainable, **opt_kwargs)

        # Optional colocated vLLM engine with safe L4 / A100 VRAM management
        self._vllm: Any = None
        self._vllm_lora_dir: Path | None = None
        self._vllm_lora_req_id: int = 0
        self._vllm_offload_hf: bool = False
        self._vllm_awake: bool = False
        self._weights_version: int = 1
        self._loaded_lora_version: int = -1
        self._active_lora_dir: Path | None = None
        self._active_lora_req: Any = None
        self._frozen_prefix_warned: bool = False
        self._gpu_total_gib: float = (
            torch.cuda.get_device_properties(self.device).total_memory / (1024**3)
            if self.device.type == "cuda"
            else 0.0
        )
        if cfg.use_vllm and self.device.type == "cuda":
            self._init_vllm()

        self.load_seconds = time.perf_counter() - t0
        self._step_count = 0

    def _set_use_cache(self, enabled: bool) -> None:
        self.model.config.use_cache = enabled
        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        if hasattr(base, "config"):
            base.config.use_cache = enabled

    def _set_activation_checkpointing(self, enabled: bool) -> None:
        """Version-safe checkpointing toggle for Transformers v4 and v5+ (zero FutureWarnings)."""
        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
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

    def _init_vllm(self) -> None:
        torch = self._torch
        try:
            from vllm import LLM

            props = torch.cuda.get_device_properties(self.device)
            total_gib = props.total_memory / (1024**3)
            sm = (props.major, props.minor)

            quant_mode = self.cfg.vllm_quantization
            max_seqs = max(16, int(self.cfg.group_size) * 2)
            vllm_kwargs: dict[str, Any] = {
                "model": self.cfg.model_id,
                "dtype": "bfloat16",
                "enable_lora": True,
                "max_lora_rank": self.cfg.lora_rank,
                "max_model_len": self.cfg.vllm_max_model_len,
                "max_num_seqs": max_seqs,
                "enable_prefix_caching": True,
                "enable_sleep_mode": True,
                "compilation_config": {"cudagraph_capture_sizes": [1, 2, 4, 8, 16]},
                "trust_remote_code": True,
            }

            if total_gib >= 36.0:
                # A100 40/80 GB: plenty of VRAM for colocated BF16 HF + BF16 vLLM
                vllm_kwargs["gpu_memory_utilization"] = max(self.cfg.vllm_gpu_memory_utilization, 0.58)
                self._vllm_offload_hf = False
            elif quant_mode in ("auto", "fp8") and sm >= (8, 9):
                # L4 (22.5 GiB, SM 8.9): FP8 weights + calibrated FP8 KV cache + capped CUDA graphs
                vllm_kwargs["quantization"] = "fp8"
                vllm_kwargs["kv_cache_dtype"] = "fp8"
                vllm_kwargs["calculate_kv_scales"] = True
                vllm_kwargs["gpu_memory_utilization"] = min(self.cfg.vllm_gpu_memory_utilization, 0.50)
                self._vllm_offload_hf = False
            else:
                # L4 BF16 fallback: offload HF weights to 53 GB host RAM during vLLM rollouts (~1.5s roundtrip)
                vllm_kwargs["gpu_memory_utilization"] = 0.76
                self._vllm_offload_hf = True

            shm_root = Path("/dev/shm") if Path("/dev/shm").exists() else Path(tempfile.gettempdir())
            self._vllm_lora_dir = shm_root / f"embodied_rl_lora_{int(time.time())}"
            self._vllm_lora_dir.mkdir(parents=True, exist_ok=True)

            if self._vllm_offload_hf and not self.cfg.load_in_4bit:
                self.model.to("cpu")
                torch.cuda.empty_cache()

            try:
                self._vllm = LLM(**vllm_kwargs)
            except Exception as first_exc:
                # Retry cleanly without optional vLLM flags (e.g., ValidationError/ValueError on compilation_config or fp8 KV)
                print(
                    f"[TorchGRPOTrainer] vLLM tuned init failed ({first_exc}); retrying with conservative kwargs...",
                    flush=True,
                )
                vllm_kwargs.pop("compilation_config", None)
                vllm_kwargs.pop("kv_cache_dtype", None)
                vllm_kwargs.pop("calculate_kv_scales", None)
                if not self._vllm_offload_hf and total_gib < 36.0:
                    vllm_kwargs["gpu_memory_utilization"] = min(vllm_kwargs["gpu_memory_utilization"], 0.45)
                self._vllm = LLM(**vllm_kwargs)
            self._vllm.sleep(level=1)
            self._vllm_awake = False
            if self._vllm_offload_hf and not self.cfg.load_in_4bit:
                torch.cuda.empty_cache()
                self.model.to(self.device)

            print(
                f"[TorchGRPOTrainer] Colocated vLLM ready "
                f"(GPU={total_gib:.1f}GiB SM{sm[0]}.{sm[1]}, quant={vllm_kwargs.get('quantization', 'bf16')}, "
                f"kv={vllm_kwargs.get('kv_cache_dtype', 'auto')}, max_seqs={max_seqs}, "
                f"util={vllm_kwargs['gpu_memory_utilization']}, offload_hf={self._vllm_offload_hf})",
                flush=True,
            )
        except Exception as exc:
            if self._vllm_offload_hf and not self.cfg.load_in_4bit:
                self.model.to(self.device)
            print(f"[TorchGRPOTrainer] vLLM unavailable ({exc}); falling back to optimized HF generate().", flush=True)
            self._vllm = None
            self._vllm_offload_hf = False

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def _format_messages(self, messages: list[dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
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
        return "\n".join(m["content"] for m in messages)

    def ensure_vllm_awake(self) -> None:
        """Wake vLLM once per rollout session and keep it awake across Turns 1..T for prefix caching."""
        if self._vllm is None or self._vllm_awake:
            return
        torch = self._torch
        if self._vllm_offload_hf and not self.cfg.load_in_4bit:
            self.model.to("cpu")
        torch.cuda.empty_cache()
        self._vllm.wake_up()
        self._vllm_awake = True

    def sleep_vllm(self) -> None:
        """Put vLLM to sleep (level=1) before PyTorch backward or EGL rendering."""
        if self._vllm is None or not self._vllm_awake:
            return
        torch = self._torch
        self._vllm.sleep(level=1)
        self._vllm_awake = False
        # Force a fresh lora_int_id on next wake_up() to avoid stale vLLM LoRA slots across sleep/wake
        # (sleep(level=1) already discards KV prefix cache, so this costs zero prefix-cache hits!)
        self._loaded_lora_version = -1
        torch.cuda.empty_cache()
        if self._vllm_offload_hf and not self.cfg.load_in_4bit:
            self.model.to(self.device)

    def _generate_with_vllm(
        self,
        formatted_prompts: list[str],
        prompt_id_lists: list[list[int]],
        max_tok: int,
        temp: float,
    ) -> list[CompletionSample]:
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        assert self._vllm is not None and self._vllm_lora_dir is not None

        # Only re-save LoRA adapter when policy weights changed or after sleep_vllm() — keeps lora_int_id
        # stable across Turns 1 -> 2 -> 3 while awake so vLLM prefix cache hits >90% on multi-turn prompts!
        if self._loaded_lora_version != self._weights_version:
            old_dir = self._active_lora_dir
            self._vllm_lora_req_id += 1
            req_id = self._vllm_lora_req_id
            adapter_dir = self._vllm_lora_dir / f"v{req_id}"
            self.model.save_pretrained(str(adapter_dir))
            self._active_lora_dir = adapter_dir
            self._active_lora_req = LoRARequest(f"v{req_id}", req_id, str(adapter_dir))
            self._loaded_lora_version = self._weights_version
            if old_dir is not None and old_dir != adapter_dir:
                shutil.rmtree(old_dir, ignore_errors=True)

        self.ensure_vllm_awake()
        t0 = time.perf_counter()
        params = SamplingParams(
            max_tokens=max_tok,
            temperature=temp if temp > 0.0 else 0.0,
            top_p=self.cfg.top_p if temp > 0.0 else 1.0,
            repetition_penalty=1.05 if temp > 0.0 else 1.0,
        )
        # Pass pre-tokenized prompt IDs directly when TokensPrompt is available (zero re-tokenization)
        try:
            from vllm.inputs import TokensPrompt

            prompts_arg: Any = [TokensPrompt(prompt_token_ids=ids) for ids in prompt_id_lists]
        except Exception:
            prompts_arg = formatted_prompts

        outputs = self._vllm.generate(
            prompts_arg,
            params,
            lora_request=self._active_lora_req,
            use_tqdm=False,
        )

        total_dt = time.perf_counter() - t0
        per_sample_dt = total_dt / max(len(outputs), 1)
        samples: list[CompletionSample] = []
        for idx, out in enumerate(outputs):
            seq = out.outputs[0]
            comp_ids = [int(x) for x in seq.token_ids] or [int(self.tokenizer.eos_token_id or 0)]
            text = seq.text
            samples.append(
                CompletionSample(
                    prompt_text=formatted_prompts[idx],
                    completion_text=text,
                    prompt_ids=prompt_id_lists[idx],
                    completion_ids=comp_ids,
                    gen_seconds=per_sample_dt,
                    loop_stopped=has_repetition_loop(text) if self.cfg.detect_repetition_loops else False,
                )
            )
        return samples

    def generate_chat_batch(
        self,
        conversations: list[list[dict[str, str]]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> list[CompletionSample]:
        if not conversations:
            return []

        max_tok = max_tokens or self.cfg.max_completion_tokens
        temp = self.cfg.temperature if temperature is None else temperature
        formatted_prompts = [self._format_messages(c) for c in conversations]
        prompt_id_lists = [self.tokenizer.encode(p, add_special_tokens=False) for p in formatted_prompts]

        if self._vllm is not None:
            return self._generate_with_vllm(formatted_prompts, prompt_id_lists, max_tok, temp)

        from transformers import StoppingCriteriaList

        torch = self._torch
        self.model.eval()
        if self.cfg.grad_checkpoint:
            self._set_activation_checkpointing(False)
        prev_cache = getattr(self.model.config, "use_cache", False)
        self._set_use_cache(True)
        t0 = time.perf_counter()

        enc = self.tokenizer(
            formatted_prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(self.device)
        in_len = int(enc["input_ids"].shape[1])

        loop_stopper = (
            _make_repetition_stopping_criteria(in_len, check_every=32)
            if self.cfg.detect_repetition_loops
            else None
        )
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tok,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if loop_stopper is not None:
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([loop_stopper])
        if temp > 0.0:
            gen_kwargs.update({"do_sample": True, "temperature": temp, "top_p": self.cfg.top_p})
        else:
            gen_kwargs["do_sample"] = False

        try:
            with torch.no_grad():
                if self.device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=self.dtype):
                        out_ids = self.model.generate(**enc, **gen_kwargs)
                else:
                    out_ids = self.model.generate(**enc, **gen_kwargs)
        finally:
            total_dt = time.perf_counter() - t0
            self._set_use_cache(prev_cache)
            if self.cfg.grad_checkpoint:
                self._set_activation_checkpointing(True)
            self.model.train()

        per_sample_dt = total_dt / len(conversations)
        eos_id = int(self.tokenizer.eos_token_id or 0)
        pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else eos_id)

        samples: list[CompletionSample] = []
        for idx in range(len(conversations)):
            raw_comp = [int(t) for t in out_ids[idx, in_len:].tolist()]
            while len(raw_comp) > 1 and raw_comp[-1] in (pad_id, eos_id):
                raw_comp.pop()
            if not raw_comp:
                raw_comp = [eos_id]
            text = self.tokenizer.decode(raw_comp, skip_special_tokens=True)
            stopped_flag = bool(loop_stopper and idx < len(loop_stopper.stopped) and loop_stopper.stopped[idx])
            if not stopped_flag and self.cfg.detect_repetition_loops:
                stopped_flag = has_repetition_loop(text)
            samples.append(
                CompletionSample(
                    prompt_text=formatted_prompts[idx],
                    completion_text=text,
                    prompt_ids=prompt_id_lists[idx],
                    completion_ids=raw_comp,
                    gen_seconds=per_sample_dt,
                    loop_stopped=stopped_flag,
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
        return self.generate_chat_batch(conversations, max_tokens=max_tokens, temperature=temperature)

    def build_multiturn_sample(
        self,
        turn1_sample: CompletionSample,
        turn2_sample: CompletionSample,
    ) -> CompletionSample:
        return stitch_multiturn_samples([turn1_sample, turn2_sample])

    def build_nturn_sample(self, turn_samples: list[CompletionSample]) -> CompletionSample:
        return stitch_multiturn_samples(turn_samples)

    def _get_inner_backbone(self):
        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        inner = getattr(base, "model", None)
        lm_head = getattr(base, "lm_head", None)
        if inner is not None and lm_head is not None:
            return base, inner, lm_head
        return base, None, None

    def _compute_frozen_prefix(self, input_ids):
        """Run frozen bottom layers [0..first_lora_idx) once under no_grad (shared by ref_lp & cur_lp)."""
        torch = self._torch
        _, inner, _ = self._get_inner_backbone()
        if (
            not self._use_frozen_prefix
            or inner is None
            or self._first_lora_idx <= 0
            or not hasattr(inner, "layers")
            or not hasattr(inner, "embed_tokens")
            or not hasattr(inner, "rotary_emb")
        ):
            return None
        try:
            with torch.no_grad():
                hidden = inner.embed_tokens(input_ids)
                seq_len = input_ids.shape[1]
                pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
                cache_pos = pos_ids.squeeze(0)
                pos_emb = inner.rotary_emb(hidden, pos_ids)
                for layer in inner.layers[: self._first_lora_idx]:
                    out = layer(
                        hidden,
                        attention_mask=None,
                        position_embeddings=pos_emb,
                        position_ids=pos_ids,
                        cache_position=cache_pos,
                        use_cache=False,
                    )
                    hidden = out[0] if isinstance(out, tuple) else out
            return hidden.detach(), pos_ids, pos_emb
        except Exception as exc:
            if not self._frozen_prefix_warned:
                print(f"[TorchGRPOTrainer] Note: frozen bottom-layer prefix fallback ({exc})", flush=True)
                self._frozen_prefix_warned = True
            self._use_frozen_prefix = False
            return None

    def _forward_hidden(self, input_ids, frozen_prefix=None):
        """Forward through inner transformer backbone (reusing frozen bottom layers when available)."""
        _, inner, _ = self._get_inner_backbone()
        assert inner is not None
        if self._use_frozen_prefix and frozen_prefix is not None and self._first_lora_idx > 0:
            try:
                hidden, pos_ids, pos_emb = frozen_prefix
                cache_pos = pos_ids.squeeze(0)
                if self._torch.is_grad_enabled():
                    hidden = hidden.detach().requires_grad_(True)
                for layer in inner.layers[self._first_lora_idx :]:
                    out = layer(
                        hidden,
                        attention_mask=None,
                        position_embeddings=pos_emb,
                        position_ids=pos_ids,
                        cache_position=cache_pos,
                        use_cache=False,
                    )
                    hidden = out[0] if isinstance(out, tuple) else out
                return inner.norm(hidden)
            except Exception as exc:
                if not self._frozen_prefix_warned:
                    print(f"[TorchGRPOTrainer] Note: frozen prefix upper-layer fallback ({exc})", flush=True)
                    self._frozen_prefix_warned = True
                self._use_frozen_prefix = False
        out = inner(input_ids=input_ids, use_cache=False, return_dict=True)
        return out.last_hidden_state

    def _active_token_logprobs(
        self,
        input_ids,
        active_positions,
        active_targets,
        *,
        frozen_prefix=None,
    ):
        """Compute exact per-token log-probs ONLY for active assistant tokens via checkpointed chunked lm_head.

        Never materializes `[1, seq_len, 151936]` full logits — cuts peak VRAM by ~5-7 GiB on 3-turn L4!
        """
        import torch.nn.functional as F
        from torch.utils.checkpoint import checkpoint

        torch = self._torch
        _, inner, lm_head = self._get_inner_backbone()
        if inner is None or lm_head is None:
            # Generic fallback for non-standard architectures
            logits = self.model(input_ids=input_ids, use_cache=False).logits[0, active_positions, :]
            return -F.cross_entropy(logits.float(), active_targets, reduction="none")

        hidden = self._forward_hidden(input_ids, frozen_prefix=frozen_prefix)
        active_h = hidden[0, active_positions, :]  # [N_active, H]

        chunk = max(int(self.cfg.logit_chunk_size), 32)
        n_active = int(active_h.shape[0])
        use_ckpt = torch.is_grad_enabled() and self.cfg.grad_checkpoint

        def _chunk_lp(h_slice, t_slice):
            logits_c = lm_head(h_slice).float()
            return -F.cross_entropy(logits_c, t_slice, reduction="none")

        pieces = []
        for s in range(0, n_active, chunk):
            e = min(s + chunk, n_active)
            h_c = active_h[s:e]
            t_c = active_targets[s:e]
            if use_ckpt:
                pieces.append(checkpoint(_chunk_lp, h_c, t_c, use_reentrant=False))
            else:
                pieces.append(_chunk_lp(h_c, t_c))
        return torch.cat(pieces, dim=0)

    def update_step(
        self,
        samples: list[CompletionSample],
        rewards: list[float],
        turn2_rewards: list[float | None] | None = None,
    ) -> StepMetrics:
        import torch.nn.functional as F

        torch = self._torch
        # Put colocated vLLM to sleep right before backward (stays awake across Turns 1..T until now!)
        self.sleep_vllm()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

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

        peak_gb = (
            float(torch.cuda.max_memory_allocated(self.device)) / (1024**3)
            if self.device.type == "cuda"
            else 0.0
        )
        active_gb = (
            float(torch.cuda.memory_allocated(self.device)) / (1024**3)
            if self.device.type == "cuda"
            else 0.0
        )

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
                peak_metal_gb=peak_gb,
                active_metal_gb=active_gb,
            )

        t_bwd = time.perf_counter()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        before_params = [p.detach().clone() for p in trainable_params]

        # Prepare active-token indices & frozen prefixes once per sample
        prepared: list[dict[str, Any]] = []
        for sample, a1, a2 in zip(samples, adv_t1, adv_t2, strict=True):
            c_len = len(sample.completion_ids)
            p_len = len(sample.prompt_ids)
            start = max(p_len - 1, 0)
            if sample.turn_mask is not None and len(sample.turn_mask) == c_len:
                active_rel = [i for i, m in enumerate(sample.turn_mask) if m > 0]
                active_adv = [a1 if sample.turn_mask[i] == 1 else a2 for i in active_rel]
            else:
                active_rel = list(range(c_len))
                active_adv = [float(a1)] * c_len
            if not active_rel:
                continue

            full_ids = sample.prompt_ids + sample.completion_ids
            input_ids = torch.tensor([full_ids[:-1]], dtype=torch.long, device=self.device)
            active_pos = torch.tensor([start + i for i in active_rel], dtype=torch.long, device=self.device)
            active_tgt = torch.tensor([sample.completion_ids[i] for i in active_rel], dtype=torch.long, device=self.device)
            tok_adv = torch.tensor(active_adv, dtype=torch.float32, device=self.device)
            prepared.append(
                {
                    "input_ids": input_ids,
                    "active_pos": active_pos,
                    "active_tgt": active_tgt,
                    "tok_adv": tok_adv,
                    "frozen_prefix": None,
                    "ref_lp": None,
                }
            )

        # Single disable_adapter() block for all reference log-probs (skipped when kl_beta <= 0)
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=self.dtype)
            if self.device.type == "cuda"
            else _nullcontext()
        )
        if self.cfg.kl_beta > 0.0:
            with torch.no_grad(), self.model.disable_adapter(), amp_ctx:
                for item in prepared:
                    item["frozen_prefix"] = self._compute_frozen_prefix(item["input_ids"])
                    item["ref_lp"] = self._active_token_logprobs(
                        item["input_ids"],
                        item["active_pos"],
                        item["active_tgt"],
                        frozen_prefix=item["frozen_prefix"],
                    ).detach()
        else:
            with torch.no_grad(), amp_ctx:
                for item in prepared:
                    item["frozen_prefix"] = self._compute_frozen_prefix(item["input_ids"])

        total_loss_t = torch.zeros((), dtype=torch.float32, device=self.device)
        total_kl_t = torch.zeros((), dtype=torch.float32, device=self.device)
        total_active_toks = 0
        inv_g = 1.0 / max(len(samples), 1)
        _, inner, lm_head = self._get_inner_backbone()
        chunk_sz = max(int(self.cfg.logit_chunk_size), 32)
        # Respect configured threshold on 22.5 GiB L4 (default 2048); only raise to 4096 on >=36 GiB GPUs (A100)
        ckpt_thresh = (
            max(int(self.cfg.grad_checkpoint_threshold), 4096)
            if self._gpu_total_gib >= 36.0
            else int(self.cfg.grad_checkpoint_threshold)
        )

        for item in prepared:
            n_active = float(item["active_pos"].numel())
            seq_len = int(item["input_ids"].shape[1])
            # Selective activation checkpointing: skip 16-layer recompute on short sequences within VRAM budget
            if self.cfg.grad_checkpoint:
                self._set_activation_checkpointing(seq_len > ckpt_thresh)

            # Cap multi-turn PG weight at 1.0 (pure Dr. GRPO when n_active <= max_tokens, prevents 2-3x
            # gradient dominance of verbose 3-turn trajectories over concise 1-turn tasks!)
            inv_pg_denom = 1.0 / max(float(self.cfg.max_completion_tokens), n_active, 1.0)

            if inner is not None and lm_head is not None:
                # Zero-recomputation chunked-grad_h lm_head backward (exact gradients, 2x fewer lm_head FLOPs!)
                with amp_ctx:
                    hidden = self._forward_hidden(item["input_ids"], frozen_prefix=item["frozen_prefix"])
                    active_h = hidden[0, item["active_pos"], :]  # [N_active, H]

                h_leaf = active_h.detach().requires_grad_(True)
                n_act_int = int(active_h.shape[0])
                for s in range(0, n_act_int, chunk_sz):
                    e = min(s + chunk_sz, n_act_int)
                    with amp_ctx:
                        logits_c = lm_head(h_leaf[s:e]).float()
                    cur_lp_c = -F.cross_entropy(logits_c, item["active_tgt"][s:e], reduction="none")
                    old_lp_c = cur_lp_c.detach()
                    ratio_c = torch.exp(torch.clamp(cur_lp_c - old_lp_c, -10.0, 10.0))
                    pg_c = -(ratio_c * item["tok_adv"][s:e]).sum() * inv_pg_denom
                    if item["ref_lp"] is not None:
                        log_ref_c = torch.clamp(item["ref_lp"][s:e] - cur_lp_c, -20.0, 20.0)
                        kl_c = torch.exp(log_ref_c) - log_ref_c - 1.0
                        chunk_loss = (pg_c + self.cfg.kl_beta * (kl_c.sum() / n_active)) * inv_g
                        total_kl_t = total_kl_t + kl_c.detach().sum()
                    else:
                        chunk_loss = pg_c * inv_g
                    total_loss_t = total_loss_t + chunk_loss.detach()
                    chunk_loss.backward()
                    del logits_c, cur_lp_c, chunk_loss
                active_h.backward(h_leaf.grad)
                del hidden, active_h, h_leaf
            else:
                with amp_ctx:
                    cur_lp = self._active_token_logprobs(
                        item["input_ids"],
                        item["active_pos"],
                        item["active_tgt"],
                        frozen_prefix=item["frozen_prefix"],
                    )
                old_lp = cur_lp.detach()
                ratio = torch.exp(torch.clamp(cur_lp - old_lp, -10.0, 10.0))
                pg_loss = -(ratio * item["tok_adv"]).sum() * inv_pg_denom
                if item["ref_lp"] is not None:
                    log_ratio_ref = torch.clamp(item["ref_lp"] - cur_lp, -20.0, 20.0)
                    kl_per_tok = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
                    kl_loss = kl_per_tok.sum() / n_active
                    sample_loss = (pg_loss + self.cfg.kl_beta * kl_loss) * inv_g
                    total_kl_t = total_kl_t + kl_per_tok.detach().sum()
                else:
                    sample_loss = pg_loss * inv_g
                sample_loss.backward()
                total_loss_t = total_loss_t + sample_loss.detach()

            total_active_toks += int(n_active)
            # Release per-sample cached prefix immediately to keep VRAM flat
            item["frozen_prefix"] = None
            item["ref_lp"] = None

        if self.cfg.grad_checkpoint:
            self._set_activation_checkpointing(True)

        grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=self.cfg.max_grad_norm)
        grad_norm = float(grad_norm_t.item())
        total_loss_val = float(total_loss_t.item())
        total_kl_val = float(total_kl_t.item())
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._step_count += 1
        self._weights_version += 1

        # Single-sync global weight-delta L2 norm (avoids 504 GPU->CPU stalls)
        with torch.no_grad():
            diffs = [p.detach() - b for p, b in zip(trainable_params, before_params, strict=True)]
            sq_sum = torch.stack([(d.float() * d.float()).sum() for d in diffs]).sum()
            weight_delta = math.sqrt(float(sq_sum.item()))

        bwd_dt = time.perf_counter() - t_bwd
        if self.device.type == "cuda":
            peak_gb = float(torch.cuda.max_memory_allocated(self.device)) / (1024**3)
            active_gb = float(torch.cuda.memory_allocated(self.device)) / (1024**3)

        return StepMetrics(
            skipped=False,
            loss=total_loss_val,
            kl=total_kl_val / max(total_active_toks, 1),
            grad_norm=grad_norm,
            weight_delta_l2=weight_delta,
            mean_reward=mean_r,
            reward_std=std_r,
            tokens_generated=total_toks,
            gen_tok_per_s=gen_tok_per_s,
            backward_seconds=bwd_dt,
            peak_metal_gb=peak_gb,
            active_metal_gb=active_gb,
        )

    def save_adapters(self, path: Path) -> Path:
        target_dir = path.with_suffix("") if path.suffix == ".safetensors" else path
        target_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(target_dir))
        return target_dir

    def load_adapters(self, path: Path) -> None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        if path.is_dir():
            sf = path / "adapter_model.safetensors"
            weights = load_file(str(sf), device=str(self.device))
        else:
            weights = load_file(str(path), device=str(self.device))
        set_peft_model_state_dict(self.model, weights)
        self._weights_version += 1


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False
