"""Modular dual-stream motor interfaces for Gate B2 (and future multi-DoF / closed-loop extensions).

Design contracts:
  1. `MotorTokenBank` manages trainable motor/control embeddings OUTSIDE Qwen's pretrained vocabulary,
     so `embed_tokens` and `lm_head` remain 100% untouched. In B2.1 only `ACTION_QUERY` is active;
     future control tokens (`<MOTOR_START>`, `<MOTOR_END>`, `<OBSERVE>`, `<TASK_DONE>`) plug into
     the exact same named registry without resizing Qwen's vocab.
  2. `MotorLatentEncoder` maps the LLM post-norm hidden state `h ∈ ℝ^H` at the motor query position
     to a shared motor representation `z_motor ∈ ℝ^D_m` (`D_m = 256`, FP32).
  3. `RobotActionDecoder` is a swappable robot-specific head consuming `z_motor` (for B2.1:
     `Intercept1DActionDecoder`, strictly enforcing `context is None` to prevent shortcut inputs).
  4. Typed segment descriptors (`TextSegment`, `VisualSegment`, `MotorTokenSegment`) define a clean
     sequence-assembly boundary that works for single-pass B2.1 now and multi-turn V-JEPA closed-loop
     turns later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


# Future autoregressive motor/closed-loop control tokens (documented registry only; NOT instantiated in B2.1)
FUTURE_CONTROL_TOKEN_NAMES: tuple[str, ...] = (
    "<MOTOR_START>",
    "<MOTOR_END>",
    "<OBSERVE>",
    "<TASK_DONE>",
)
PRIMARY_ACTION_QUERY_TOKEN = "ACTION_QUERY"


@dataclass(frozen=True)
class TextSegment:
    """Tokenized text segment embedded through Qwen's frozen `embed_tokens`."""

    token_ids: tuple[int, ...]


@dataclass(frozen=True)
class VisualSegment:
    """Index into the projected visual feature batch (supports multiple visual turns in future closed-loop)."""

    visual_turn_idx: int = 0


@dataclass(frozen=True)
class MotorTokenSegment:
    """Named motor/control token(s) looked up in `MotorTokenBank` (outside Qwen's vocabulary)."""

    token_names: tuple[str, ...] = (PRIMARY_ACTION_QUERY_TOKEN,)


SequenceSegment = TextSegment | VisualSegment | MotorTokenSegment


@dataclass
class MotorOutput:
    """Structured output returned by `GateB2QwenPolicy.forward_motor()`."""

    logits: Any  # Tensor (B, n_actions), FP32
    offset_norm_pred: Any  # Tensor (B,), FP32 normalized in [-1, 1] scale (offset_mm / offset_scale_mm)
    z_motor: Any  # Tensor (B, latent_dim), FP32 shared motor representation
    decoder_type: str
    query_positions: list[int]
    action_hidden_state: Any | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class RobotActionDecoder(Protocol):
    """Protocol for swappable robot-specific action decoders consuming shared `z_motor`."""

    decoder_type: str

    def decode(self, z_motor: Any, *, context: dict[str, Any] | None = None) -> tuple[Any, Any]:
        """Map shared motor latent `(B, latent_dim)` to `(action_logits, aux_offset_norm_pred)`."""
        ...


def build_motor_token_bank(
    hidden_size: int,
    *,
    active_tokens: tuple[str, ...] = (PRIMARY_ACTION_QUERY_TOKEN,),
    target_rms: float = 0.02,
):
    """Build FP32 `MotorTokenBank` storing learnable motor/control embeddings outside Qwen's vocab."""
    import torch
    import torch.nn as nn

    if not active_tokens:
        raise ValueError("MotorTokenBank requires at least one active token name.")

    class MotorTokenBank(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.active_tokens = tuple(str(t) for t in active_tokens)
            self.target_rms = float(target_rms)
            std = max(self.target_rms, 1e-4)
            self.tokens = nn.ParameterDict(
                {
                    name: nn.Parameter(torch.randn(1, self.hidden_size, dtype=torch.float32) * std)
                    for name in self.active_tokens
                }
            )

        def get_embeddings(self, token_names: tuple[str, ...] | list[str]) -> torch.Tensor:
            """Return `(len(token_names), hidden_size)` FP32 embeddings for requested motor token(s)."""
            vecs = []
            for name in token_names:
                if name not in self.tokens:
                    raise KeyError(
                        f"Motor token '{name}' is not active in MotorTokenBank (active={list(self.tokens.keys())})."
                    )
                vecs.append(self.tokens[name])
            return torch.cat(vecs, dim=0)

        def forward(self, token_name: str = PRIMARY_ACTION_QUERY_TOKEN) -> torch.Tensor:
            return self.get_embeddings((token_name,))

    return MotorTokenBank()


def build_motor_latent_encoder(
    hidden_size: int,
    *,
    latent_dim: int = 256,
):
    """Build FP32 `MotorLatentEncoder`: `LayerNorm(H) -> Linear(H, latent_dim) -> GELU`."""
    import torch
    import torch.nn as nn

    class MotorLatentEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.latent_dim = int(latent_dim)
            self.norm = nn.LayerNorm(self.hidden_size)
            self.fc = nn.Linear(self.hidden_size, self.latent_dim)
            self.act = nn.GELU()

        def forward(self, action_hidden_state: torch.Tensor) -> torch.Tensor:
            """Encode post-norm LLM hidden state `(B, H)` -> shared `z_motor` `(B, latent_dim)` in FP32."""
            if action_hidden_state.ndim != 2 or action_hidden_state.shape[1] != self.hidden_size:
                raise ValueError(
                    f"MotorLatentEncoder expected (*, {self.hidden_size}), got {tuple(action_hidden_state.shape)}"
                )
            return self.act(self.fc(self.norm(action_hidden_state.float())))

    return MotorLatentEncoder()


def build_intercept_1d_action_decoder(
    latent_dim: int = 256,
    *,
    n_actions: int = 49,
    offset_scale_mm: float = 144.0,
):
    """Build FP32 `Intercept1DActionDecoder`: 49 discrete action logits + auxiliary continuous offset regression.

    Strictly rejects any non-None `context` in B2.1 (Astra §4.1 anti-shortcut guard).
    """
    import torch
    import torch.nn as nn

    class Intercept1DActionDecoder(nn.Module):
        decoder_type = "intercept_1d"

        def __init__(self) -> None:
            super().__init__()
            self.latent_dim = int(latent_dim)
            self.n_actions = int(n_actions)
            self.offset_scale_mm = float(offset_scale_mm)
            self.policy_head = nn.Linear(self.latent_dim, self.n_actions)
            self.offset_head = nn.Linear(self.latent_dim, 1)
            with torch.no_grad():
                nn.init.zeros_(self.policy_head.bias)
                nn.init.zeros_(self.offset_head.bias)

        def decode(
            self,
            z_motor: torch.Tensor,
            *,
            context: dict[str, Any] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if context is not None:
                raise ValueError(
                    "Intercept1DActionDecoder strictly enforces context=None in Gate B2.1 "
                    "(no goal IDs, simulator state, or V-JEPA skip features allowed)."
                )
            if z_motor.ndim != 2 or z_motor.shape[1] != self.latent_dim:
                raise ValueError(
                    f"Intercept1DActionDecoder expected (*, {self.latent_dim}), got {tuple(z_motor.shape)}"
                )
            zf = z_motor.float()
            logits = self.policy_head(zf)  # (B, 49)
            offset_norm = self.offset_head(zf).squeeze(-1)  # (B,)
            return logits, offset_norm

        def forward(
            self,
            z_motor: torch.Tensor,
            *,
            context: dict[str, Any] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return self.decode(z_motor, context=context)

    return Intercept1DActionDecoder()


def build_action_decoder(
    decoder_type: str,
    *,
    latent_dim: int = 256,
    n_actions: int = 49,
    offset_scale_mm: float = 144.0,
):
    """Factory for swappable robot-specific decoders (B2.1 implements `intercept_1d`)."""
    if decoder_type == "intercept_1d":
        return build_intercept_1d_action_decoder(
            latent_dim=latent_dim,
            n_actions=n_actions,
            offset_scale_mm=offset_scale_mm,
        )
    raise ValueError(
        f"Unsupported decoder_type '{decoder_type}'. Gate B2.1 implements 'intercept_1d' "
        f"(future extensions: 'multi_dof', 'semantic_catalog')."
    )
