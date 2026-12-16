"""The Gate B2 visual projector, extended with the zone strip of the last time step."""

from __future__ import annotations

from typing import Any

from embodied_rl.b1.model import build_visual_projector

STRIP_ROWS, STRIP_COLS = 12, 3


def build_strip_projector(
    d_vis: int, hidden_size: int, *, mid_dim: int, n_time: int, pool_grid: int, target_rms: float
) -> Any:
    """Project `(B, n_time * pool_grid^2 + 36, D)`: first the coarse grid of the whole clip, then the 12 x 3 strip.

    Both parts share the same weights. The strip has its own row and column embeddings, which also mark it as a strip.
    """
    import torch
    from torch import nn

    class StripProjector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.grid = build_visual_projector(
                d_vis, hidden_size, mid_dim=mid_dim, n_time=n_time, pool_grid=pool_grid, target_rms=target_rms
            )
            position_std = max(target_rms * 0.25, 1e-4)  # As for the grid embeddings.
            self.strip_row = nn.Parameter(torch.randn(STRIP_ROWS, 1, hidden_size) * position_std)
            self.strip_col = nn.Parameter(torch.randn(1, STRIP_COLS, hidden_size) * position_std)

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            n_grid = self.grid.n_tokens
            if tokens.shape[1] != n_grid + STRIP_ROWS * STRIP_COLS:
                raise ValueError(f"Expected {n_grid} grid tokens and a strip of 36, got {tokens.shape[1]} tokens.")
            grid = self.grid(tokens[:, :n_grid].reshape(-1, n_time, pool_grid, pool_grid, d_vis))
            strip = self.grid.fc2(self.grid.act(self.grid.fc1(self.grid.norm(tokens[:, n_grid:].float()))))
            return torch.cat([grid, strip + (self.strip_row + self.strip_col).flatten(0, 1)], dim=1)

    return StripProjector()
