"""CleanRL-style on-policy Dr. GRPO / MT-GRPO / RLOO trainer for CUDA (Google Colab Pro).

Supports:
  - BF16 LoRA (default, recommended for Qwen3-4B and Qwen3.5-2B/4B hybrid GDN models on L4/A100)
  - Optional 4-bit QLoRA via bitsandbytes (`load_in_4bit=True`) for 7B-8B models on 24 GB L4
  - Optional colocated vLLM rollout engine (`use_vllm=True`) with `enable_sleep_mode=True`
    and fast `/dev/shm` LoRA hot-reload (<100 ms), with seamless fallback to batched HF generate()
  - Adapter-disabled zero-extra-VRAM KL reference policy (`model.disable_adapter()`)
  - Chunked `lm_head` log-probs + decoupled N-turn MT-GRPO advantages (`turn_mask` in {0, 1, 2})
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
    compute_advantages,
    compute_turn_advantages,
    has_repetition_loop,
    stitch_multiturn_samples,
)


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

        if cfg.grad_checkpoint:
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base_model.config.use_cache = False

        lora_cfg = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.model = get_peft_model(base_model, lora_cfg)
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=cfg.learning_rate,
            weight_decay=0.0,
        )

        # Optional colocated vLLM engine for 4-6x faster batched rollouts on L4/A100
        self._vllm: Any = None
        self._vllm_lora_dir: Path | None = None
        self._vllm_lora_step: int = 0
        if cfg.use_vllm and self.device.type == "cuda":
            self._init_vllm()

        self.load_seconds = time.perf_counter() - t0
        self._step_count = 0

    def _init_vllm(self) -> None:
        try:
            from vllm import LLM

            shm_root = Path("/dev/shm") if Path("/dev/shm").exists() else Path(tempfile.gettempdir())
            self._vllm_lora_dir = shm_root / f"embodied_rl_lora_{int(time.time())}"
            self._vllm_lora_dir.mkdir(parents=True, exist_ok=True)
            self._vllm = LLM(
                model=self.cfg.model_id,
                dtype="bfloat16",
                enable_lora=True,
                max_lora_rank=self.cfg.lora_rank,
                enable_sleep_mode=True,
                gpu_memory_utilization=self.cfg.vllm_gpu_memory_utilization,
                trust_remote_code=True,
            )
            self._vllm.sleep(level=1)
        except Exception as exc:
            print(f"[TorchGRPOTrainer] vLLM unavailable ({exc}); falling back to batched HF generate().", flush=True)
            self._vllm = None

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
        self._vllm_lora_step += 1
        adapter_dir = self._vllm_lora_dir / f"s{self._vllm_lora_step}"
        self.model.save_pretrained(str(adapter_dir))

        self._torch.cuda.empty_cache()
        self._vllm.wake_up()
        t0 = time.perf_counter()
        try:
            params = SamplingParams(
                max_tokens=max_tok,
                temperature=temp if temp > 0.0 else 0.0,
                top_p=self.cfg.top_p if temp > 0.0 else 1.0,
            )
            lora_req = LoRARequest(f"step_{self._vllm_lora_step}", self._vllm_lora_step, str(adapter_dir))
            outputs = self._vllm.generate(formatted_prompts, params, lora_request=lora_req, use_tqdm=False)
        finally:
            self._vllm.sleep(level=1)
            shutil.rmtree(adapter_dir, ignore_errors=True)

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

        torch = self._torch
        self.model.eval()
        # CRITICAL: HF transformers forces use_cache=False whenever gradient checkpointing is active,
        # which makes decoding O(L^2) (~30-50x slower!). Disable during generate(), re-enable after.
        if self.cfg.grad_checkpoint:
            self.model.gradient_checkpointing_disable()
        prev_cache = getattr(self.model.config, "use_cache", False)
        self.model.config.use_cache = True
        if hasattr(self.model, "base_model") and hasattr(self.model.base_model, "config"):
            self.model.base_model.config.use_cache = True
        t0 = time.perf_counter()

        enc = self.tokenizer(
            formatted_prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(self.device)
        in_len = enc["input_ids"].shape[1]

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tok,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if temp > 0.0:
            gen_kwargs.update({"do_sample": True, "temperature": temp, "top_p": self.cfg.top_p})
        else:
            gen_kwargs["do_sample"] = False

        try:
            with torch.no_grad():
                out_ids = self.model.generate(**enc, **gen_kwargs)
        finally:
            total_dt = time.perf_counter() - t0
            self.model.config.use_cache = prev_cache
            if hasattr(self.model, "base_model") and hasattr(self.model.base_model, "config"):
                self.model.base_model.config.use_cache = prev_cache
            if self.cfg.grad_checkpoint:
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.train()

        per_sample_dt = total_dt / len(conversations)
        eos_id = int(self.tokenizer.eos_token_id or 0)
        pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else eos_id)

        samples: list[CompletionSample] = []
        for idx in range(len(conversations)):
            raw_comp = [int(t) for t in out_ids[idx, in_len:].tolist()]
            # Trim trailing pad/eos tokens while keeping at least 1 token
            while len(raw_comp) > 1 and raw_comp[-1] in (pad_id, eos_id):
                raw_comp.pop()
            if not raw_comp:
                raw_comp = [eos_id]
            text = self.tokenizer.decode(raw_comp, skip_special_tokens=True)
            samples.append(
                CompletionSample(
                    prompt_text=formatted_prompts[idx],
                    completion_text=text,
                    prompt_ids=prompt_id_lists[idx],
                    completion_ids=raw_comp,
                    gen_seconds=per_sample_dt,
                    loop_stopped=has_repetition_loop(text) if self.cfg.detect_repetition_loops else False,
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

    def _completion_logprobs(self, prompt_ids: list[int], completion_ids: list[int]):
        """Compute per-token log-probabilities for completion tokens using chunked lm_head."""
        torch = self._torch
        full_ids = prompt_ids + completion_ids
        input_ids = torch.tensor([full_ids[:-1]], dtype=torch.long, device=self.device)
        targets = torch.tensor(completion_ids, dtype=torch.long, device=self.device)

        p_len = len(prompt_ids)
        c_len = len(completion_ids)
        start = max(p_len - 1, 0)

        out = self.model(input_ids=input_ids, use_cache=False, output_hidden_states=False)
        logits = out.logits[0, start : start + c_len, :]  # [c_len, vocab]

        chunk = max(int(self.cfg.logit_chunk_size), 32)
        pieces = []
        for s in range(0, c_len, chunk):
            e = min(s + chunk, c_len)
            sub_logits = logits[s:e].float()
            lse = torch.logsumexp(sub_logits, dim=-1)
            tgt = targets[s:e].unsqueeze(-1)
            picked = sub_logits.gather(-1, tgt).squeeze(-1)
            pieces.append(picked - lse)
        return torch.cat(pieces, dim=0)

    def update_step(
        self,
        samples: list[CompletionSample],
        rewards: list[float],
        turn2_rewards: list[float | None] | None = None,
    ) -> StepMetrics:
        torch = self._torch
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

        before_params = {
            n: p.detach().float().clone()
            for n, p in self.model.named_parameters()
            if p.requires_grad
        }

        total_loss_val = 0.0
        total_kl_val = 0.0
        total_active_toks = 0
        inv_g = 1.0 / len(samples)

        for sample, a1, a2 in zip(samples, adv_t1, adv_t2, strict=True):
            c_len = len(sample.completion_ids)
            if sample.turn_mask is not None and len(sample.turn_mask) == c_len:
                tok_adv = torch.tensor(
                    [a1 if m == 1 else (a2 if m == 2 else 0.0) for m in sample.turn_mask],
                    dtype=torch.float32,
                    device=self.device,
                )
                tok_mask = torch.tensor(
                    [1.0 if m > 0 else 0.0 for m in sample.turn_mask],
                    dtype=torch.float32,
                    device=self.device,
                )
            else:
                tok_adv = torch.full((c_len,), float(a1), dtype=torch.float32, device=self.device)
                tok_mask = torch.ones((c_len,), dtype=torch.float32, device=self.device)

            n_active = float(tok_mask.sum().item())
            if n_active <= 0.0:
                continue

            with torch.no_grad():
                with self.model.disable_adapter():
                    ref_lp = self._completion_logprobs(sample.prompt_ids, sample.completion_ids)

            cur_lp = self._completion_logprobs(sample.prompt_ids, sample.completion_ids)
            old_lp = cur_lp.detach()
            ratio = torch.exp(torch.clamp(cur_lp - old_lp, -10.0, 10.0))
            log_ratio_ref = torch.clamp(ref_lp - cur_lp, -20.0, 20.0)
            kl_per_tok = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0

            pg_loss = -(ratio * tok_adv * tok_mask).sum() / max(float(self.cfg.max_completion_tokens), 1.0)
            kl_loss = (kl_per_tok * tok_mask).sum() / n_active
            sample_loss = (pg_loss + self.cfg.kl_beta * kl_loss) * inv_g
            sample_loss.backward()

            total_loss_val += float(sample_loss.item())
            total_kl_val += float((kl_per_tok * tok_mask).sum().item())
            total_active_toks += int(n_active)

        grad_norm_t = torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad],
            max_norm=self.cfg.max_grad_norm,
        )
        grad_norm = float(grad_norm_t.item())
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._step_count += 1

        delta_sq = sum(
            float(((p.detach().float() - before_params[n]) ** 2).sum().item())
            for n, p in self.model.named_parameters()
            if p.requires_grad
        )
        weight_delta = math.sqrt(delta_sq)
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
        # Store PEFT adapter directory alongside the requested stem (e.g. step_0010_peft/)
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
