"""Gate B2.1 Dual-Stream Pretrained Qwen3-4B Direct Action Policy (`GateB2QwenPolicy`).

Core invariants:
  - Pretrained `Qwen/Qwen3-4B` stays 100% frozen (`requires_grad=False`, `llm_trainable_params == 0`)
    in `B2.1`, while autograd remains active through the frozen backbone so gradients flow cleanly
    from the motor loss back to `VisualProjector` and `MotorTokenBank`.
  - Original text vocabulary embeddings (`embed_tokens`) and output head (`lm_head`) are NEVER resized
    or mutated; `forward_text_logits()` preserves stock Qwen text output bit-for-bit.
  - `use_cache=False` ALWAYS (training and evaluation) — zero KV-cache dependency!
  - Exact parameter budget for `D_vis=1024, H=2560, latent_dim=256, n_actions=49`:
      VisualProjector:          1,881,088
      MotorTokenBank (1 token):     2,560
      MotorLatentEncoder:         660,736
      Intercept1DActionDecoder:    12,850
      Total trainable:          2,557,234
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from embodied_rl.b1.model import (
    _from_pretrained_dtype_kwargs,
    _set_activation_checkpointing,
    build_visual_projector,
)
from embodied_rl.b2.interfaces import (
    MotorOutput,
    MotorTokenSegment,
    PRIMARY_ACTION_QUERY_TOKEN,
    SequenceSegment,
    TextSegment,
    VisualSegment,
    build_action_decoder,
    build_motor_latent_encoder,
    build_motor_token_bank,
)
from embodied_rl.b2.prompts import split_b2_prompt_around_video_marker


def _resolve_hf_revision_metadata(llm: Any, tokenizer: Any) -> dict[str, Any]:
    """Extract resolved HuggingFace model/tokenizer revision identifiers when available."""
    cfg = getattr(llm, "config", None)
    return {
        "llm_name_or_path": str(getattr(cfg, "_name_or_path", "") or ""),
        "llm_commit_hash": getattr(cfg, "_commit_hash", None),
        "tokenizer_name_or_path": str(getattr(tokenizer, "name_or_path", "") or ""),
        "tokenizer_commit_hash": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash")
        if isinstance(getattr(tokenizer, "init_kwargs", None), dict)
        else None,
    }


def _save_state_atomic(obj: Any, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _canonical_frozen_base_param_name(name: str) -> str:
    """Normalize wrapped `SwitchableLoRALinear` base parameter names back to pre-injection Qwen names."""
    return name.replace(".base_layer.weight", ".weight").replace(".base_layer.bias", ".bias")


def _compute_llm_frozen_base_digest(llm: Any, *, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    """Full streaming SHA-256 over EVERY frozen base parameter of `llm` (excluding motor-LoRA adapters)."""
    import torch

    h = hashlib.sha256()
    with torch.no_grad():
        for nm, p in llm.named_parameters():
            if nm.endswith(".lora_A") or nm.endswith(".lora_B"):
                continue
            canon_nm = _canonical_frozen_base_param_name(nm)
            t = p.detach().contiguous()
            h.update(f"{canon_nm}:{tuple(t.shape)}:{t.dtype}:".encode("utf-8"))
            raw = t.view(torch.uint8).reshape(-1)
            n_bytes = int(raw.numel())
            for start in range(0, n_bytes, int(chunk_bytes)):
                end = min(start + int(chunk_bytes), n_bytes)
                chunk_np = raw[start:end].cpu().numpy()
                h.update(chunk_np.tobytes())
    return h.hexdigest()


def _compute_llm_frozen_base_checksum(llm: Any, *, chunk_values: int = 16 * 1024 * 1024) -> tuple[int, ...]:
    """Cheap change detector: one integer sum per frozen parameter, computed on the GPU.

    It catches any single changed value, but not changes that cancel out (such as two swapped values). It therefore
    only replaces a repeated SHA-256 on intermediate checkpoints, never the full hashes that prove the LLM is frozen.
    Summing in chunks keeps the temporary int64 copy small.
    """
    import torch

    int_dtypes = {2: torch.int16, 4: torch.int32, 8: torch.int64}
    with torch.no_grad():
        sums = [
            torch.stack(
                [c.sum(dtype=torch.int64) for c in p.detach().view(int_dtypes[p.element_size()]).flatten().split(chunk_values)]
            ).sum()
            for nm, p in llm.named_parameters()
            if not nm.endswith((".lora_A", ".lora_B"))
        ]
        return tuple(torch.stack(sums).cpu().tolist())


def _build_switchable_lora_linear(base_layer: Any, *, r: int, alpha: float, dropout: float = 0.0):
    """Wrap a frozen `nn.Linear` with a switchable, never-merged FP32 LoRA adapter (zero contribution at init)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SwitchableLoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, rank: int, lora_alpha: float, lora_dropout: float) -> None:
            super().__init__()
            if not isinstance(base, nn.Linear):
                raise TypeError(f"SwitchableLoRALinear requires nn.Linear, got {type(base)}")
            for p in base.parameters():
                p.requires_grad_(False)
            self.base_layer = base
            self.r = int(rank)
            self.alpha = float(lora_alpha)
            self.scaling = float(lora_alpha) / float(rank)
            self.adapter_enabled: bool = True
            self.dropout = nn.Dropout(p=float(lora_dropout)) if float(lora_dropout) > 0.0 else None

            dev = base.weight.device
            self.lora_A = nn.Parameter(torch.empty((self.r, int(base.in_features)), dtype=torch.float32, device=dev))
            self.lora_B = nn.Parameter(torch.zeros((int(base.out_features), self.r), dtype=torch.float32, device=dev))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base_layer(x)
            if not self.adapter_enabled:
                return base_out
            x_in = self.dropout(x) if self.dropout is not None else x
            no_amp = torch.amp.autocast(device_type="cuda", enabled=False) if x.is_cuda else nullcontext()
            with no_amp:
                delta = F.linear(F.linear(x_in.float(), self.lora_A), self.lora_B) * self.scaling
            return base_out + delta.to(dtype=base_out.dtype)

    return SwitchableLoRALinear(base_layer, r, alpha, dropout)


def _inject_switchable_motor_lora(
    llm: Any,
    *,
    layers: list[int],
    target_modules: list[str],
    r: int,
    alpha: float,
    dropout: float = 0.0,
    bias: str = "none",
    init_seed: int | None = None,
) -> dict[str, Any]:
    """Inject switchable motor-LoRA ONLY on the specified transformer layers and attention projections."""
    import torch
    import torch.nn as nn

    if str(bias) != "none":
        raise ValueError(f"Gate B2.2 motor_lora requires bias='none'; got {bias!r}")
    if int(r) <= 0 or float(alpha) <= 0.0:
        raise ValueError(f"Invalid LoRA r={r}, alpha={alpha}")
    if not layers or not target_modules:
        raise ValueError("motor_lora requires non-empty layers and target_modules")

    backbone = getattr(llm, "model", None) or getattr(llm, "transformer", None)
    layer_list = getattr(backbone, "layers", None) if backbone is not None else None
    if layer_list is None:
        raise RuntimeError("Could not locate transformer layers (`llm.model.layers`) for motor-LoRA injection.")

    n_layers = len(layer_list)
    unique_layers = sorted({int(i) for i in layers})
    for idx in unique_layers:
        if idx < 0 or idx >= n_layers:
            raise ValueError(f"motor_lora layer index {idx} out of range for model with {n_layers} layers.")

    wrapped: dict[str, Any] = {}

    def _do_inject() -> None:
        for idx in unique_layers:
            attn = getattr(layer_list[idx], "self_attn", None)
            if attn is None:
                raise RuntimeError(f"Layer {idx} has no `self_attn` module for motor-LoRA injection.")
            for mname in target_modules:
                orig = getattr(attn, str(mname), None)
                if not isinstance(orig, nn.Linear):
                    raise TypeError(
                        f"Expected nn.Linear at model.layers.{idx}.self_attn.{mname}, got {type(orig)}"
                    )
                mod = _build_switchable_lora_linear(orig, r=int(r), alpha=float(alpha), dropout=float(dropout))
                setattr(attn, str(mname), mod)
                wrapped[f"model.layers.{idx}.self_attn.{mname}"] = mod

    if init_seed is not None:
        dev = next(llm.parameters()).device
        fork_devices = [torch.cuda.current_device()] if dev.type == "cuda" and torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=fork_devices):
            lora_seed = int(init_seed) + 10007
            torch.manual_seed(lora_seed)
            if fork_devices:
                torch.cuda.manual_seed_all(lora_seed)
            _do_inject()
    else:
        _do_inject()
    return wrapped


class GateB2QwenPolicy:
    """Modular dual-stream policy coupling frozen `Qwen3-4B` (+ optional switchable motor-LoRA) with motor & text heads."""

    def __init__(
        self,
        *,
        llm: Any,
        tokenizer: Any,
        projector: Any,
        motor_tokens: Any,
        motor_encoder: Any,
        action_decoder: Any,
        variant: str,
        device: str,
        max_seq_len: int = 256,
        hf_revisions: dict[str, Any] | None = None,
        motor_lora_modules: dict[str, Any] | None = None,
        motor_lora_config: dict[str, Any] | None = None,
        pre_injection_base_digest: str | None = None,
        text_embedding_rms: float | None = None,
        visual_rms_cap_ratio: float | None = None,
    ) -> None:
        self.llm = llm
        self.tokenizer = tokenizer
        self.projector = projector
        self.motor_tokens = motor_tokens
        self.motor_encoder = motor_encoder
        self.action_decoder = action_decoder
        self.variant = str(variant)
        self.device = str(device)
        self.max_seq_len = int(max_seq_len)
        self.hf_revisions = dict(hf_revisions or {})
        self.motor_lora_modules: dict[str, Any] = dict(motor_lora_modules or {})
        self.motor_lora_config: dict[str, Any] = dict(motor_lora_config or {})
        self.pre_injection_base_digest = pre_injection_base_digest
        # (checksum, full SHA-256) of the frozen base weights at the last full hash in this process.
        self._hashed_frozen_base: tuple[tuple[int, ...], str] | None = None
        self.text_embedding_rms: float = float(text_embedding_rms) if text_embedding_rms is not None else 0.0
        self.visual_rms_cap_ratio: float | None = (
            float(visual_rms_cap_ratio) if visual_rms_cap_ratio is not None else None
        )
        if self.visual_rms_cap_ratio is not None and self.visual_rms_cap_ratio <= 0.0:
            raise ValueError(f"visual_rms_cap_ratio must be > 0, got {self.visual_rms_cap_ratio}")

    @property
    def has_motor_lora(self) -> bool:
        return len(self.motor_lora_modules) > 0

    @contextmanager
    def motor_adapter_disabled(self):
        """Temporarily disable motor-LoRA so Qwen executes its exact untouched pretrained base weights."""
        if not self.motor_lora_modules:
            yield
            return
        prev = {k: bool(m.adapter_enabled) for k, m in self.motor_lora_modules.items()}
        for m in self.motor_lora_modules.values():
            m.adapter_enabled = False
        try:
            yield
        finally:
            for k, m in self.motor_lora_modules.items():
                m.adapter_enabled = prev[k]

    @contextmanager
    def motor_adapter_enabled(self):
        """Explicitly enable motor-LoRA for motor forward passes and restore prior state afterward."""
        if not self.motor_lora_modules:
            yield
            return
        prev = {k: bool(m.adapter_enabled) for k, m in self.motor_lora_modules.items()}
        for m in self.motor_lora_modules.values():
            m.adapter_enabled = True
        try:
            yield
        finally:
            for k, m in self.motor_lora_modules.items():
                m.adapter_enabled = prev[k]

    def motor_lora_parameters(self) -> list[Any]:
        params: list[Any] = []
        for k in sorted(self.motor_lora_modules.keys()):
            m = self.motor_lora_modules[k]
            params.append(m.lora_A)
            params.append(m.lora_B)
        return params

    @classmethod
    def from_config(
        cls,
        b2_cfg: dict[str, Any],
        ds_cfg: dict[str, Any],
        *,
        d_vis: int,
        device: str | None = None,
        llm_override: Any = None,
        tokenizer_override: Any = None,
        init_seed: int | None = None,
        projector_builder: Any = build_visual_projector,
    ) -> GateB2QwenPolicy:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        mcfg = b2_cfg["model"]
        variant = str(mcfg.get("variant", "b2.1"))
        if variant not in ("b2.1", "b2.2"):
            raise ValueError(f"Gate B2 supports variants 'b2.1' and 'b2.2'; got '{variant}'.")
        if not bool(mcfg.get("freeze_llm", True)):
            raise ValueError(f"Gate {variant} requires freeze_llm=true (base LLM weights always remain frozen).")
        lora_cfg = dict(mcfg.get("motor_lora") or {})
        lora_enabled = bool(lora_cfg.get("enabled", False))
        if variant == "b2.1" and lora_enabled:
            raise ValueError("Gate B2.1 forbids motor_lora.enabled=true.")
        if variant == "b2.2" and not lora_enabled:
            raise ValueError("Gate B2.2 requires motor_lora.enabled=true.")

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if dev == "cuda" else torch.float32
        vcfg = ds_cfg["vision"]

        tok_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if mcfg.get("tokenizer_revision"):
            tok_kwargs["revision"] = str(mcfg["tokenizer_revision"])
        if tokenizer_override is not None:
            tok = tokenizer_override
        else:
            tok = AutoTokenizer.from_pretrained(mcfg["llm_id"], **tok_kwargs)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        llm_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            **_from_pretrained_dtype_kwargs(AutoModelForCausalLM, dtype),
        }
        if mcfg.get("llm_revision"):
            llm_kwargs["revision"] = str(mcfg["llm_revision"])
        if llm_override is not None:
            llm = llm_override.to(dev)
        else:
            llm = AutoModelForCausalLM.from_pretrained(mcfg["llm_id"], **llm_kwargs).to(dev)

        hidden_size = int(llm.config.hidden_size)
        if llm_override is None and hidden_size != int(mcfg["hidden_size"]):
            raise ValueError(f"Expected Qwen hidden_size={mcfg['hidden_size']}, got {hidden_size}")

        # Strictly freeze ALL pretrained Qwen base weights (NO vocab resize, NO lm_head mutation, NO merge_and_unload)
        for p in llm.parameters():
            p.requires_grad_(False)
        llm.config.use_cache = False
        if dev == "cuda":
            _set_activation_checkpointing(llm, True)

        pre_inject_digest = _compute_llm_frozen_base_digest(llm)
        motor_lora_modules: dict[str, Any] = {}
        if lora_enabled:
            motor_lora_modules = _inject_switchable_motor_lora(
                llm,
                layers=[int(i) for i in lora_cfg["layers"]],
                target_modules=[str(t) for t in lora_cfg["target_modules"]],
                r=int(lora_cfg.get("r", 8)),
                alpha=float(lora_cfg.get("alpha", 16)),
                dropout=float(lora_cfg.get("dropout", 0.0)),
                bias=str(lora_cfg.get("bias", "none")),
                init_seed=init_seed,
            )
            post_inject_digest = _compute_llm_frozen_base_digest(llm)
            if post_inject_digest != pre_inject_digest:
                raise RuntimeError("Frozen base LLM digest changed during motor-LoRA injection!")

        embed_w = llm.get_input_embeddings().weight.detach().float()
        target_rms = float(torch.sqrt((embed_w * embed_w).mean()).item())

        n_time = int(ds_cfg["video"]["history_frames"]) // 2
        pool_grid = int(vcfg["spatial_pool_grid"])
        latent_dim = int(mcfg.get("motor_latent_dim", 256))
        decoder_type = str(mcfg.get("decoder_type", "intercept_1d"))
        n_actions = int(mcfg.get("n_actions", 49))
        offset_scale_mm = float(mcfg.get("offset_scale_mm", 144.0))

        def _init_modules():
            proj = projector_builder(
                d_vis=int(d_vis),
                hidden_size=hidden_size,
                mid_dim=int(mcfg.get("projector_mid_dim", 512)),
                n_time=n_time,
                pool_grid=pool_grid,
                target_rms=target_rms,
            ).to(dev)
            mtok = build_motor_token_bank(
                hidden_size=hidden_size,
                active_tokens=(PRIMARY_ACTION_QUERY_TOKEN,),
                target_rms=target_rms,
            ).to(dev)
            menc = build_motor_latent_encoder(
                hidden_size=hidden_size,
                latent_dim=latent_dim,
            ).to(dev)
            adec = build_action_decoder(
                decoder_type=decoder_type,
                latent_dim=latent_dim,
                n_actions=n_actions,
                offset_scale_mm=offset_scale_mm,
            ).to(dev)
            return proj, mtok, menc, adec

        if init_seed is not None:
            fork_devices = [torch.cuda.current_device()] if dev == "cuda" and torch.cuda.is_available() else []
            with torch.random.fork_rng(devices=fork_devices):
                torch.manual_seed(int(init_seed))
                if fork_devices:
                    torch.cuda.manual_seed_all(int(init_seed))
                projector, motor_tokens, motor_encoder, action_decoder = _init_modules()
        else:
            projector, motor_tokens, motor_encoder, action_decoder = _init_modules()

        cap_ratio_raw = mcfg.get("visual_rms_cap_ratio", None)
        return cls(
            llm=llm,
            tokenizer=tok,
            projector=projector,
            motor_tokens=motor_tokens,
            motor_encoder=motor_encoder,
            action_decoder=action_decoder,
            variant=variant,
            device=dev,
            max_seq_len=int(mcfg.get("max_seq_len", 256)),
            hf_revisions=_resolve_hf_revision_metadata(llm, tok),
            motor_lora_modules=motor_lora_modules,
            motor_lora_config=lora_cfg if lora_enabled else {},
            pre_injection_base_digest=pre_inject_digest,
            text_embedding_rms=target_rms,
            visual_rms_cap_ratio=float(cap_ratio_raw) if cap_ratio_raw is not None else None,
        )

    def _resolve_backbone_and_lm_head(self):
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

    def trainable_parameter_audit(self) -> dict[str, Any]:
        proj_count = sum(p.numel() for p in self.projector.parameters() if p.requires_grad)
        mtok_count = sum(p.numel() for p in self.motor_tokens.parameters() if p.requires_grad)
        menc_count = sum(p.numel() for p in self.motor_encoder.parameters() if p.requires_grad)
        adec_count = sum(p.numel() for p in self.action_decoder.parameters() if p.requires_grad)

        lora_trainable = 0
        llm_base_trainable = 0
        llm_frozen_base = 0
        for nm, p in self.llm.named_parameters():
            if nm.endswith(".lora_A") or nm.endswith(".lora_B"):
                if p.requires_grad:
                    lora_trainable += p.numel()
            else:
                if p.requires_grad:
                    llm_base_trainable += p.numel()
                else:
                    llm_frozen_base += p.numel()

        llm_trainable = llm_base_trainable + lora_trainable
        total_trainable = proj_count + mtok_count + menc_count + adec_count + llm_trainable
        return {
            "variant": self.variant,
            "decoder_type": str(getattr(self.action_decoder, "decoder_type", "unknown")),
            "projector_trainable_params": proj_count,
            "motor_tokens_trainable_params": mtok_count,
            "motor_encoder_trainable_params": menc_count,
            "action_decoder_trainable_params": adec_count,
            "motor_lora_enabled": self.has_motor_lora,
            "motor_lora_trainable_params": lora_trainable,
            "motor_lora_module_count": len(self.motor_lora_modules),
            "motor_lora_modules": sorted(self.motor_lora_modules.keys()),
            "motor_lora_config": dict(self.motor_lora_config),
            "llm_base_trainable_params": llm_base_trainable,
            "llm_trainable_params": llm_trainable,
            "llm_frozen_params": llm_frozen_base,
            "total_trainable_params": total_trainable,
            "text_embedding_rms": self.text_embedding_rms,
            "visual_rms_cap_ratio": self.visual_rms_cap_ratio,
            "active_motor_tokens": list(self.motor_tokens.active_tokens),
            "hf_revisions": dict(self.hf_revisions),
        }

    def compute_frozen_llm_weight_digest(self, *, chunk_bytes: int = 16 * 1024 * 1024) -> str:
        """Full streaming SHA-256 over EVERY frozen base parameter of `self.llm` in native dtype (P0-C)."""
        digest = _compute_llm_frozen_base_digest(self.llm, chunk_bytes=chunk_bytes)
        self._hashed_frozen_base = (_compute_llm_frozen_base_checksum(self.llm), digest)
        return digest

    def frozen_llm_weight_digest_for_checkpoint(self) -> tuple[str, str]:
        """Return `(digest, source)`: the last full SHA-256 if the GPU checksum still matches, or a first full one.

        A different checksum proves that a frozen weight changed, so no checkpoint may be written.
        """
        if self._hashed_frozen_base is None:
            return self.compute_frozen_llm_weight_digest(), "full_sha256"
        checksum, digest = self._hashed_frozen_base
        if checksum != _compute_llm_frozen_base_checksum(self.llm):
            raise RuntimeError("Frozen LLM weights changed since the last full SHA-256. Training must stop.")
        return digest, "reference_to_last_full_sha256"

    def compute_motor_lora_weight_digest(self) -> str | None:
        """Deterministic SHA-256 over all switchable motor-LoRA `(lora_A, lora_B)` parameters (None if disabled)."""
        import torch

        if not self.has_motor_lora:
            return None
        h = hashlib.sha256()
        with torch.no_grad():
            for k in sorted(self.motor_lora_modules.keys()):
                mod = self.motor_lora_modules[k]
                for attr in ("lora_A", "lora_B"):
                    arr = getattr(mod, attr).detach().float().cpu().contiguous().numpy()
                    h.update(f"{k}.{attr}:{arr.shape}".encode("utf-8"))
                    h.update(arr.tobytes())
        return h.hexdigest()

    def compute_trainable_weight_digest(self) -> str:
        """Deterministic SHA-256 over projector + motor head parameters (directly comparable to B2.1)."""
        import torch

        h = hashlib.sha256()
        with torch.no_grad():
            for mod_name, mod in (
                ("projector", self.projector),
                ("motor_tokens", self.motor_tokens),
                ("motor_encoder", self.motor_encoder),
                ("action_decoder", self.action_decoder),
            ):
                for nm, p in mod.named_parameters():
                    arr = p.detach().float().cpu().contiguous().numpy()
                    h.update(f"{mod_name}.{nm}:{arr.shape}".encode("utf-8"))
                    h.update(arr.tobytes())
        return h.hexdigest()

    def parameter_groups(
        self,
        *,
        lr_projector: float = 1e-4,
        lr_motor_head: float = 3e-4,
        lr_motor_lora: float = 5e-5,
    ) -> list[dict[str, Any]]:
        motor_params = [
            *[p for p in self.motor_tokens.parameters() if p.requires_grad],
            *[p for p in self.motor_encoder.parameters() if p.requires_grad],
            *[p for p in self.action_decoder.parameters() if p.requires_grad],
        ]
        groups: list[dict[str, Any]] = [
            {
                "name": "projector",
                "params": [p for p in self.projector.parameters() if p.requires_grad],
                "lr": float(lr_projector),
            },
            {
                "name": "motor_head",
                "params": motor_params,
                "lr": float(lr_motor_head),
            },
        ]
        if self.has_motor_lora:
            groups.append(
                {
                    "name": "motor_lora",
                    "params": [p for p in self.motor_lora_parameters() if p.requires_grad],
                    "lr": float(lr_motor_lora),
                }
            )
        return groups

    def train_mode(self) -> None:
        self.projector.train()
        self.motor_tokens.train()
        self.motor_encoder.train()
        self.action_decoder.train()
        # Keep frozen LLM in eval mode so any dropout/norm layers stay deterministic while autograd flows
        self.llm.eval()
        self.llm.config.use_cache = False

    def eval_mode(self) -> None:
        self.projector.eval()
        self.motor_tokens.eval()
        self.motor_encoder.eval()
        self.action_decoder.eval()
        self.llm.eval()
        self.llm.config.use_cache = False

    def _no_autocast_ctx(self):
        import torch

        return torch.amp.autocast(device_type="cuda", enabled=False) if self.device == "cuda" else nullcontext()

    def _llm_autocast_ctx(self):
        """Precision of the LLM pass: BF16 on the GPU. A test that needs FP32 on the GPU must replace this method."""
        import torch

        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if self.device == "cuda" else nullcontext()

    def _apply_visual_rms_cap_fp32(self, x_fp32):
        """One-sided per-token FP32 RMS cap at `text_embedding_rms * visual_rms_cap_ratio` (Astra B2.2 v4)."""
        if self.visual_rms_cap_ratio is None:
            return x_fp32
        rms = x_fp32.square().mean(dim=-1, keepdim=True).sqrt()
        max_rms = float(self.text_embedding_rms) * float(self.visual_rms_cap_ratio)
        scale = (max_rms / rms.clamp_min(1e-8)).clamp(max=1.0)
        return x_fp32 * scale

    def _project_visual_features(self, vis_feats, emb_dtype):
        """Project `(B, T, g, g, D_v)` in strict FP32, apply optional one-sided RMS cap, and cast once."""
        import torch

        with self._no_autocast_ctx():
            vis_fp32 = self.projector(vis_feats.to(device=self.device, dtype=torch.float32))
            vis_fp32 = self._apply_visual_rms_cap_fp32(vis_fp32)
        return vis_fp32.to(dtype=emb_dtype)

    def measure_visual_rms_stats(self, vis_feats) -> dict[str, Any]:
        """Measure visual token RMS before/after one-sided cap and fraction of capped tokens."""
        import torch

        with torch.no_grad(), self._no_autocast_ctx():
            raw_fp32 = self.projector(vis_feats.to(device=self.device, dtype=torch.float32))
            rms_tok_before = raw_fp32.square().mean(dim=-1).sqrt()
            capped_fp32 = self._apply_visual_rms_cap_fp32(raw_fp32)
            rms_before = float(torch.sqrt((raw_fp32 * raw_fp32).mean()).item())
            rms_after = float(torch.sqrt((capped_fp32 * capped_fp32).mean()).item())
            if self.visual_rms_cap_ratio is not None:
                max_rms = float(self.text_embedding_rms) * float(self.visual_rms_cap_ratio)
                frac_capped = float((rms_tok_before > max_rms).float().mean().item())
            else:
                max_rms = None
                frac_capped = 0.0
        return {
            "visual_rms_before_cap": rms_before,
            "visual_rms_after_cap": rms_after,
            "fraction_visual_tokens_capped": frac_capped,
            "text_emb_rms": float(self.text_embedding_rms),
            "max_visual_rms": max_rms,
        }

    def _assemble_segment_batch(
        self,
        segments_per_item: list[list[SequenceSegment]],
        *,
        visual_turns: list[Any],
    ) -> tuple[Any, Any, Any, list[int]]:
        """Assemble right-padded `(inputs_embeds, attention_mask, position_ids, query_positions)`.

        Supports arbitrary typed sequences `[TextSegment, VisualSegment, ..., MotorTokenSegment]`
        so multi-turn V-JEPA closed-loop episodes and autoregressive motor tokens plug in cleanly later.
        """
        import torch

        emb_layer = self.llm.get_input_embeddings()
        emb_dtype = emb_layer.weight.dtype
        hidden_size = int(self.llm.config.hidden_size)
        b_size = len(segments_per_item)

        seq_embeds: list[torch.Tensor] = []
        seq_lens: list[int] = []
        query_positions: list[int] = []

        with self._no_autocast_ctx():
            # Cache active motor embeddings in FP32 once per forward so gradients flow cleanly
            motor_cache: dict[tuple[str, ...], torch.Tensor] = {}

        for i, segs in enumerate(segments_per_item):
            parts: list[torch.Tensor] = []
            cur_pos = 0
            last_motor_pos: int | None = None
            for seg in segs:
                if isinstance(seg, TextSegment):
                    if seg.token_ids:
                        ids_t = torch.tensor(seg.token_ids, dtype=torch.long, device=self.device)
                        part = emb_layer(ids_t)
                        parts.append(part)
                        cur_pos += int(part.shape[0])
                elif isinstance(seg, VisualSegment):
                    vis_batch = visual_turns[seg.visual_turn_idx]
                    part = vis_batch[i]
                    parts.append(part)
                    cur_pos += int(part.shape[0])
                elif isinstance(seg, MotorTokenSegment):
                    key = tuple(seg.token_names)
                    if key not in motor_cache:
                        with self._no_autocast_ctx():
                            motor_cache[key] = self.motor_tokens.get_embeddings(key)
                    part = motor_cache[key].to(dtype=emb_dtype)
                    parts.append(part)
                    cur_pos += int(part.shape[0])
                    last_motor_pos = cur_pos - 1
                else:
                    raise TypeError(f"Unsupported segment type: {type(seg)}")

            if cur_pos > self.max_seq_len:
                raise ValueError(f"Assembled sequence length {cur_pos} exceeds max_seq_len={self.max_seq_len}")
            if last_motor_pos is None:
                raise ValueError("Motor forward sequence must contain at least one MotorTokenSegment.")
            seq_embeds.append(torch.cat(parts, dim=0))
            seq_lens.append(cur_pos)
            query_positions.append(last_motor_pos)

        max_len = max(seq_lens)
        inputs_embeds = torch.zeros((b_size, max_len, hidden_size), dtype=emb_dtype, device=self.device)
        attention_mask = torch.zeros((b_size, max_len), dtype=torch.long, device=self.device)
        position_ids = torch.zeros((b_size, max_len), dtype=torch.long, device=self.device)
        for i, (emb_i, slen) in enumerate(zip(seq_embeds, seq_lens, strict=True)):
            inputs_embeds[i, :slen] = emb_i
            attention_mask[i, :slen] = 1
            position_ids[i, :slen] = torch.arange(slen, dtype=torch.long, device=self.device)

        return inputs_embeds, attention_mask, position_ids, query_positions

    def _assemble_shared_prefix_batch(
        self, vis_emb, prefix_ids: list[int], suffix_ids: list[list[int]], history_index: list[int]
    ) -> tuple[Any, Any, Any, list[int]]:
        """Build one row per history: `[PREFIX] [VIDEO] [INSTRUCTION 1] [ACTION_QUERY] [INSTRUCTION 2] [ACTION_QUERY] ...`.

        Every instruction sees the shared prefix and itself, never another instruction, and its positions continue
        right after the video. So each decision gets the same computation as in its own sequence.
        Returns `(inputs_embeds, attention_mask, position_ids, query_positions)` with a boolean 4D attention mask.
        """
        import torch
        from torch.nn.utils.rnn import pad_sequence

        emb_layer = self.llm.get_input_embeddings()
        with self._no_autocast_ctx():
            query_emb = self.motor_tokens.get_embeddings((PRIMARY_ACTION_QUERY_TOKEN,)).to(dtype=vis_emb.dtype)
        prefix_emb = emb_layer(torch.tensor(prefix_ids, dtype=torch.long, device=self.device))
        shared_len = len(prefix_ids) + int(vis_emb.shape[1])

        row_embeds: list[Any] = []
        row_positions: list[Any] = []
        row_branches: list[Any] = []  # 0 = shared prefix, 1.. = instruction number, -1 = padding
        query_positions = [0] * len(history_index)
        for h in range(int(vis_emb.shape[0])):
            embeds = [prefix_emb, vis_emb[h]]
            positions = list(range(shared_len))
            branches = [0] * shared_len
            items = [i for i, item_history in enumerate(history_index) if item_history == h]
            for branch, i in enumerate(items, start=1):
                embeds += [emb_layer(torch.tensor(suffix_ids[i], dtype=torch.long, device=self.device)), query_emb]
                branch_len = len(suffix_ids[i]) + 1
                positions += range(shared_len, shared_len + branch_len)
                branches += [branch] * branch_len
                query_positions[i] = len(branches) - 1
            row_embeds.append(torch.cat(embeds, dim=0))
            row_positions.append(torch.tensor(positions))
            row_branches.append(torch.tensor(branches))

        inputs_embeds = pad_sequence(row_embeds, batch_first=True)
        position_ids = pad_sequence(row_positions, batch_first=True).to(self.device)
        branch = pad_sequence(row_branches, batch_first=True, padding_value=-1).to(self.device)
        seq_len = int(branch.shape[1])
        causal = torch.ones((seq_len, seq_len), dtype=torch.bool, device=self.device).tril()
        is_shared_or_same_branch = (branch[:, None, :] == 0) | (branch[:, :, None] == branch[:, None, :])
        return inputs_embeds, (causal & is_shared_or_same_branch)[:, None], position_ids, query_positions

    def forward_motor(
        self,
        vis_feats,
        instructions: list[str],
        *,
        history_index: list[int] | None = None,
        return_hidden: bool = False,
        adapter_enabled: bool = True,
    ) -> MotorOutput:
        """Single-pass motor forward (`use_cache=False`) over `[VIDEO] [INSTRUCTION] [ACTION_QUERY]`.

        Without `history_index`, `vis_feats` holds one video per instruction. With it, `vis_feats` holds every video
        once and `history_index[i]` is the video of `instructions[i]`, so the LLM processes each video only once.
        """
        import torch

        b_size = len(instructions)
        if b_size == 0:
            raise ValueError("forward_motor requires non-empty instructions.")
        emb_dtype = self.llm.get_input_embeddings().weight.dtype

        vis_emb = self._project_visual_features(vis_feats, emb_dtype)  # (B, N_vis, H)
        n_vis = int(vis_emb.shape[1])

        prompt_ids = [
            split_b2_prompt_around_video_marker(
                self.tokenizer,
                instr,
                n_visual_tokens=n_vis,
                n_motor_tokens=1,
                max_seq_len=self.max_seq_len,
            )[:2]
            for instr in instructions
        ]
        if history_index is None:
            segments_per_item: list[list[SequenceSegment]] = [
                [
                    TextSegment(tuple(p_ids)),
                    VisualSegment(visual_turn_idx=0),
                    TextSegment(tuple(s_ids)),
                    MotorTokenSegment((PRIMARY_ACTION_QUERY_TOKEN,)),
                ]
                for p_ids, s_ids in prompt_ids
            ]
            inputs_embeds, attention_mask, position_ids, query_positions = self._assemble_segment_batch(
                segments_per_item,
                visual_turns=[vis_emb],
            )
        else:
            if len(history_index) != b_size or set(history_index) != set(range(int(vis_emb.shape[0]))):
                raise ValueError("history_index must give one video per instruction and use every video.")
            if self.llm.config._attn_implementation != "sdpa":
                raise ValueError("The shared visual prefix uses a boolean attention mask, which only SDPA reads correctly.")
            prefix_ids = prompt_ids[0][0]
            if any(p_ids != prefix_ids for p_ids, _ in prompt_ids):
                raise ValueError("A shared visual prefix requires the same text before the video in every prompt.")
            inputs_embeds, attention_mask, position_ids, query_positions = self._assemble_shared_prefix_batch(
                vis_emb, prefix_ids, [s_ids for _, s_ids in prompt_ids], history_index
            )

        backbone, _lm_head = self._resolve_backbone_and_lm_head()
        adapter_ctx = self.motor_adapter_enabled() if adapter_enabled else self.motor_adapter_disabled()
        with adapter_ctx, self._llm_autocast_ctx():
            if backbone is not None:
                out = backbone(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                    return_dict=True,
                )
                hidden_all = out.last_hidden_state
            else:
                out = self.llm(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
                hidden_all = out.hidden_states[-1]

        row_idx = torch.tensor(history_index if history_index is not None else range(b_size), device=self.device)
        q_pos_t = torch.tensor(query_positions, dtype=torch.long, device=self.device)
        action_h = hidden_all[row_idx, q_pos_t]  # (B, H)

        with self._no_autocast_ctx():
            z_motor = self.motor_encoder(action_h.float())
            logits, offset_norm_pred = self.action_decoder.decode(z_motor, context=None)

        return MotorOutput(
            logits=logits,
            offset_norm_pred=offset_norm_pred,
            z_motor=z_motor,
            decoder_type=str(getattr(self.action_decoder, "decoder_type", "unknown")),
            query_positions=query_positions,
            action_hidden_state=action_h.detach() if return_hidden else None,
        )

    def forward_text_logits(self, prompts: list[str]):
        """Pure text-only forward through untouched frozen Qwen `lm_head` with motor-LoRA disabled."""
        import torch

        if not prompts:
            raise ValueError("forward_text_logits requires non-empty prompts.")
        enc_seqs = [
            [int(x) for x in self.tokenizer.encode(p, add_special_tokens=True)]
            for p in prompts
        ]
        max_len = max(len(s) for s in enc_seqs)
        pad_id = int(self.tokenizer.pad_token_id)
        b_size = len(enc_seqs)

        input_ids = torch.full((b_size, max_len), pad_id, dtype=torch.long, device=self.device)
        attention_mask = torch.zeros((b_size, max_len), dtype=torch.long, device=self.device)
        position_ids = torch.zeros((b_size, max_len), dtype=torch.long, device=self.device)
        last_pos: list[int] = []
        for i, seq in enumerate(enc_seqs):
            L = len(seq)
            input_ids[i, :L] = torch.tensor(seq, dtype=torch.long, device=self.device)
            attention_mask[i, :L] = 1
            position_ids[i, :L] = torch.arange(L, dtype=torch.long, device=self.device)
            last_pos.append(L - 1)

        with self.motor_adapter_disabled(), torch.inference_mode(), self._llm_autocast_ctx():
            out = self.llm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                return_dict=True,
            )
            row_idx = torch.arange(b_size, device=self.device)
            lp_t = torch.tensor(last_pos, dtype=torch.long, device=self.device)
            logits_last = out.logits[row_idx, lp_t].float()
        return logits_last

    def save_checkpoint(self, out_dir: Path | str, *, extra_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """Atomically save modular motor components separately (+ `motor_lora.pt` when B2.2 enabled)."""
        digest, digest_source = self.frozen_llm_weight_digest_for_checkpoint()
        cdir = Path(out_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        _save_state_atomic(self.projector.state_dict(), cdir / "projector.pt")
        _save_state_atomic(self.motor_tokens.state_dict(), cdir / "motor_tokens.pt")
        _save_state_atomic(self.motor_encoder.state_dict(), cdir / "motor_encoder.pt")
        _save_state_atomic(self.action_decoder.state_dict(), cdir / "action_decoder.pt")
        if self.has_motor_lora:
            lora_state = {
                k: {
                    "lora_A": mod.lora_A.detach().cpu(),
                    "lora_B": mod.lora_B.detach().cpu(),
                }
                for k, mod in sorted(self.motor_lora_modules.items())
            }
            _save_state_atomic(lora_state, cdir / "motor_lora.pt")

        audit = self.trainable_parameter_audit()
        audit["frozen_llm_weight_digest"] = digest
        audit["frozen_llm_weight_digest_source"] = digest_source
        audit["trainable_weight_digest"] = self.compute_trainable_weight_digest()
        audit["motor_lora_weight_digest"] = self.compute_motor_lora_weight_digest()
        if extra_meta:
            audit["extra"] = extra_meta
        tmp = cdir / ".audit.json.tmp"
        tmp.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        tmp.replace(cdir / "audit.json")
        return audit

    def load_checkpoint(self, ckpt_dir: Path | str) -> dict[str, Any]:
        """Reload modular motor components strictly from `ckpt_dir` (+ `motor_lora.pt` for B2.2)."""
        import torch

        cdir = Path(ckpt_dir)
        for fname, mod in (
            ("projector.pt", self.projector),
            ("motor_tokens.pt", self.motor_tokens),
            ("motor_encoder.pt", self.motor_encoder),
            ("action_decoder.pt", self.action_decoder),
        ):
            p = cdir / fname
            if not p.exists():
                raise FileNotFoundError(f"Missing Gate B2 checkpoint component: {p}")
            state = torch.load(p, map_location=self.device, weights_only=True)
            mod.load_state_dict(state, strict=True)
        if self.has_motor_lora:
            lp = cdir / "motor_lora.pt"
            if not lp.exists():
                raise FileNotFoundError(f"Missing Gate B2.2 motor_lora checkpoint: {lp}")
            lstate = torch.load(lp, map_location=self.device, weights_only=True)
            if set(lstate.keys()) != set(self.motor_lora_modules.keys()):
                raise ValueError(
                    f"motor_lora checkpoint keys mismatch: expected {len(self.motor_lora_modules)}, got {len(lstate)}"
                )
            with torch.no_grad():
                for k, mod in self.motor_lora_modules.items():
                    mod.lora_A.copy_(lstate[k]["lora_A"].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                    mod.lora_B.copy_(lstate[k]["lora_B"].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
        audit_p = cdir / "audit.json"
        return json.loads(audit_p.read_text(encoding="utf-8")) if audit_p.exists() else {}
