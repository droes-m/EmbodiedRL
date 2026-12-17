"""Gate B3 visual gate: can the colours, places and motion be read from frozen V-JEPA features?

A small attention model (the probe) reads the same visual tokens that the policy would get. It never sees the
instruction. If it cannot name the zones from bottom to top, the language model cannot either.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from embodied_rl.b3.dataset import read_jsonl
from embodied_rl.b3.scenes import MOTIONS

PATCH = 16
GRID = 24  # V-JEPA gives 4 time steps x 24 x 24 patches for a 384-pixel clip of 8 frames.
N_TIME = 4
STRIP_COLUMNS = (18, 19, 20)  # The fixed camera always shows the zones in patch columns 18 and 19.

# Token sets from cheap to expensive. Each one adds parts of the last time step to the current 4 x 6 x 6 grid.
TOKEN_SETS = {
    "grid_6x6": ("pooled",),
    "plus_strip_12x3": ("pooled", "strip_12"),
    "plus_strip_24x3": ("pooled", "strip_24"),
    "plus_last_12x12": ("pooled", "last_12"),
}
PIXEL_CHECK = "pixels_24x3"  # Mean RGB per patch. It shows whether the probe itself can learn the task.

# How many scenes of each kind the gate uses, with one colour arrangement and both motions.
SAMPLE = {"train": {"relation": 700, "distractor": 300}, "val": {"relation": 400, "distractor": 200}}

LIMITS = {
    "color_order": 0.95,
    "color_order_shared_cell": 0.90,
    "center_mean_error_mm": 8.0,
    "center_p95_error_mm": 16.0,
    "motion": 0.95,
}


def reduce_tokens(tokens: Any) -> dict[str, Any]:
    """Turn `(B, 4 * 24 * 24, D)` encoder output into the parts that the token sets use, each `(B, n, D)`."""
    batch, _, dim = tokens.shape
    grid = tokens.reshape(batch, N_TIME, GRID, GRID, dim)
    last = grid[:, -1]
    strip = last[:, :, list(STRIP_COLUMNS)]
    return {
        "pooled": grid.reshape(batch, N_TIME, 6, 4, 6, 4, dim).mean((3, 5)).reshape(batch, -1, dim),
        "last_12": last.reshape(batch, 12, 2, 12, 2, dim).mean((2, 4)).reshape(batch, -1, dim),
        "strip_12": strip.reshape(batch, 12, 2, 3, dim).mean(2).reshape(batch, -1, dim),
        "strip_24": strip.reshape(batch, -1, dim),
    }


def token_positions() -> dict[str, np.ndarray]:
    """Time, row and column of every token between -1 and 1, in the same order as `reduce_tokens`."""
    time, row, column = np.meshgrid(np.arange(N_TIME), np.arange(GRID), np.arange(GRID), indexing="ij")
    scaled = [2 * time / (N_TIME - 1) - 1, 2 * (row + 0.5) / GRID - 1, 2 * (column + 0.5) / GRID - 1]
    return {name: part[0] for name, part in reduce_tokens(np.stack(scaled, axis=-1).reshape(1, -1, 3)).items()}


def patch_colors(last_frame: np.ndarray) -> np.ndarray:
    """Mean RGB per patch of the zone strip, `(72, 3)`, between 0 and 1."""
    patches = last_frame.reshape(GRID, PATCH, GRID, PATCH, 3).mean(axis=(1, 3)) / 255.0
    return patches[:, list(STRIP_COLUMNS)].reshape(-1, 3)


def select_clips(split_dir: Path, colors: list[str], *, relation: int, distractor: int) -> dict[str, np.ndarray]:
    """The first scenes of each kind, with one colour arrangement and both motions."""
    wanted = {"relation": relation, "distractor": distractor}
    rows: dict[str, list[Any]] = {key: [] for key in ("clip", "scene", "colors", "centers_mm", "motion")}
    for scene in read_jsonl(split_dir / "labels.jsonl"):
        if int(scene["scene_id"][-5:]) < wanted[scene["kind"]]:
            arrangement = scene["arrangements"][0]
            for motion, name in enumerate(MOTIONS):
                rows["clip"].append(arrangement["history_ids"][name])
                rows["scene"].append(scene["scene_id"])
                rows["colors"].append([colors.index(c) for c in arrangement["colors"]])
                rows["centers_mm"].append(scene["zone_centers_mm"])
                rows["motion"].append(motion)
    return {key: np.array(values) for key, values in rows.items()}


def shares_a_cell(centers_mm: np.ndarray, rows_of: Callable[[float], int], n_cells: int = 6) -> np.ndarray:
    """Do two zone centres fall in the same cell of the current grid? `rows_of` gives the pixel row of a centre."""
    cells = np.array([[rows_of(c) // (GRID * PATCH // n_cells) for c in centers] for centers in centers_mm])
    return (np.diff(cells, axis=1) == 0).any(axis=1)


def score(predicted: dict[str, np.ndarray], labels: dict[str, np.ndarray], shared_cell: np.ndarray) -> dict[str, float]:
    order_right = (predicted["colors"] == labels["colors"]).all(axis=1)
    errors = np.abs(predicted["centers_mm"] - labels["centers_mm"])
    return {
        "color_order": float(order_right.mean()),
        "color_order_shared_cell": float(order_right[shared_cell].mean()),
        "center_mean_error_mm": float(errors.mean()),
        "center_p95_error_mm": float(np.percentile(errors, 95)),
        "motion": float((predicted["motion"] == labels["motion"]).mean()),
    }


def failed_limits(scores: dict[str, float]) -> list[str]:
    """Errors in mm must stay below their limit, all other scores above it."""
    return [name for name, limit in LIMITS.items() if (scores[name] > limit if "mm" in name else scores[name] < limit)]


def build_probe(mean: Any, std: Any, positions: Any, n_colors: int, *, dim: int = 128) -> Any:
    """Two attention layers over the visual tokens, one query per zone and one query for the motion.

    Features are scaled with the train statistics. A LayerNorm per token would make black, gray and white pixels equal.
    """
    import torch
    from torch import nn

    class Probe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mean", mean)
            self.register_buffer("std", std)
            self.register_buffer("positions", positions)
            self.token = nn.Linear(len(mean), dim)
            self.position = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
            self.queries = nn.Parameter(0.02 * torch.randn(4, dim))
            layer = nn.TransformerEncoderLayer(dim, 4, 2 * dim, dropout=0.1, batch_first=True, norm_first=True)
            self.layers = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(dim)
            self.color, self.center, self.motion = nn.Linear(dim, n_colors), nn.Linear(dim, 1), nn.Linear(dim, 2)

        def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            visual = self.token((tokens - self.mean) / self.std) + self.position(self.positions)
            queries = self.queries.expand(len(tokens), -1, -1)
            answers = self.norm(self.layers(torch.cat([queries, visual], dim=1))[:, :4])
            return self.color(answers[:, :3]), self.center(answers[:, :3])[..., 0], self.motion(answers[:, 3])

    return Probe()


def train_probe(
    tokens: np.ndarray,
    positions: np.ndarray,
    labels: dict[str, np.ndarray],
    *,
    n_colors: int,
    center_scale_mm: float,
    seed: int,
    epochs: int,
    device: str,
) -> Callable[[np.ndarray], dict[str, np.ndarray]]:
    """Train on `(clips, tokens, D)` and return a function that predicts colours, centres and motion."""
    import torch
    from torch.nn import functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sample = tokens[::8].astype(np.float32)
    statistics = (torch.tensor(value) for value in (sample.mean(axis=(0, 1)), sample.std(axis=(0, 1)) + 1e-6))
    probe = build_probe(*statistics, torch.tensor(positions, dtype=torch.float32), n_colors).to(device)
    color = torch.tensor(labels["colors"], device=device)
    center = torch.tensor(labels["centers_mm"] / center_scale_mm, dtype=torch.float32, device=device)
    motion = torch.tensor(labels["motion"], device=device)
    batch_size, peak_lr = 64, 1e-3
    optimizer = torch.optim.AdamW(probe.parameters(), lr=peak_lr, weight_decay=0.05)
    steps = epochs * (len(tokens) // batch_size)
    tokens_on_device = torch.from_numpy(tokens).to(device)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, peak_lr, total_steps=steps, pct_start=0.1)
    for _ in range(epochs):
        order = rng.permutation(len(tokens))
        for start in range(0, len(tokens) - batch_size + 1, batch_size):
            rows = torch.from_numpy(np.sort(order[start : start + batch_size])).to(device)
            color_logits, center_pred, motion_logits = probe(tokens_on_device[rows].float())
            loss = (
                F.cross_entropy(color_logits.flatten(0, 1), color[rows].flatten())
                + 10.0 * F.mse_loss(center_pred, center[rows])
                + F.cross_entropy(motion_logits, motion[rows])
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            optimizer.step()
            schedule.step()
    probe.eval()

    def predict(new_tokens: np.ndarray) -> dict[str, np.ndarray]:
        outputs = []
        with torch.no_grad():
            for start in range(0, len(new_tokens), 256):
                outputs.append([o.cpu() for o in probe(torch.from_numpy(new_tokens[start : start + 256]).to(device).float())])
        color_logits, center_pred, motion_logits = (torch.cat(parts).numpy() for parts in zip(*outputs, strict=True))
        return {
            "colors": color_logits.argmax(axis=-1),
            "centers_mm": center_pred * center_scale_mm,
            "motion": motion_logits.argmax(axis=-1),
        }

    return predict
