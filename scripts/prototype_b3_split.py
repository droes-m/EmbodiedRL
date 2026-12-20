#!/usr/bin/env python3
"""How many colours does Gate B3 need, and which relation combinations can it hold out?

A tiny transformer gets perfect perception: three zones (colour and position) and an instruction. It points at a zone.
There is no robot and no pretrained language model. The question is only what the training questions themselves teach.
If "purple" is only ever combined with "below" during training, a model can learn that link. It then fails on
"above purple" for a reason that has nothing to do with language understanding.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from prototype_b3_task import ABOVE, BELOW, MIDDLE, QUARTET, ZONE_CENTER_RANGE_MM, ZONE_HALF_WIDTH_MM, ZONE_MIN_GAP_MM

N_COLORS = (3, 4, 5, 6)
# Held-out (direction, named colour) combinations. All other colours are trained with both directions.
HELD_OUT = {
    "one_direction_of_two_colors": {(ABOVE, 0), (BELOW, 1)},
    "both_directions_of_one_color": {(ABOVE, 0), (BELOW, 0)},
}

# One question: colours per place, colour word, place word, direction word (0 below, 1 above, 2 none), answer place.
Question = tuple[tuple[int, ...], int, int, int, int]


def all_questions(n_colors: int) -> dict[str, list[Question]]:
    """Every colour, place and relation question for every choice and order of three colours."""
    no_color, no_place, no_direction = n_colors, 3, 2
    questions: dict[str, list[Question]] = {"color": [], "place": [], "relation": []}
    for order in itertools.permutations(range(n_colors), 3):
        for place in range(3):
            questions["color"].append((order, order[place], no_place, no_direction, place))
            questions["place"].append((order, no_color, place, no_direction, place))
        for named, direction, answer in QUARTET:
            questions["relation"].append((order, order[named], no_place, int(direction == ABOVE), answer))
    return questions


def is_held_out(question: Question, held_out: set[tuple[int, int]]) -> bool:
    return (ABOVE if question[3] == 1 else BELOW, question[1]) in held_out


class PointerTransformer(torch.nn.Module):
    """Two attention layers over three word tokens and three zone tokens, then one score per zone."""

    def __init__(self, n_colors: int, dim: int = 64) -> None:
        super().__init__()
        self.words = torch.nn.ModuleList([torch.nn.Embedding(n, dim) for n in (n_colors + 1, 4, 3)])
        self.zone_color = torch.nn.Embedding(n_colors, dim)
        self.zone_position = torch.nn.Sequential(torch.nn.Linear(1, dim), torch.nn.GELU(), torch.nn.Linear(dim, dim))
        layer = torch.nn.TransformerEncoderLayer(dim, 4, 2 * dim, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = torch.nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.score = torch.nn.Linear(dim, 1)

    def forward(self, colors: torch.Tensor, positions: torch.Tensor, words: torch.Tensor) -> torch.Tensor:
        word_tokens = torch.stack([emb(words[:, i]) for i, emb in enumerate(self.words)], dim=1)
        zone_tokens = self.zone_color(colors) + self.zone_position(positions[..., None])
        return self.score(self.encoder(torch.cat([word_tokens, zone_tokens], dim=1))[:, 3:])[..., 0]


def make_batch(questions: list[Question], rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
    """Give every question random zone positions, with the same minimum gap as in the task."""
    spacing = 2 * ZONE_HALF_WIDTH_MM + ZONE_MIN_GAP_MM
    gaps = rng.dirichlet(np.ones(4), len(questions))[:, :3] * (2 * ZONE_CENTER_RANGE_MM - 2 * spacing)
    positions = -ZONE_CENTER_RANGE_MM + np.cumsum(gaps, axis=1) + spacing * np.arange(3)
    return (
        torch.tensor([q[0] for q in questions]),
        torch.tensor(positions / ZONE_CENTER_RANGE_MM, dtype=torch.float32),
        torch.tensor([q[1:4] for q in questions]),
        torch.tensor([q[4] for q in questions]),
    )


def train_and_test(job: tuple[int, str, int, int]) -> dict[str, float]:
    n_colors, split, seed, steps = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    held_out = HELD_OUT[split]
    questions = all_questions(n_colors)
    trained = {**questions, "relation": [q for q in questions["relation"] if not is_held_out(q, held_out)]}
    kinds = list(trained.values())
    model = PointerTransformer(n_colors)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    for _ in range(steps):
        batch = [kinds[k][rng.integers(len(kinds[k]))] for k in rng.integers(0, 3, 256)]
        colors, positions, words, answer = make_batch(batch, rng)
        loss = torch.nn.functional.cross_entropy(model(colors, positions, words), answer)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    def accuracy(chosen: list[Question]) -> float:
        repeated = chosen * (1 + 2000 // len(chosen))
        colors, positions, words, answer = make_batch(repeated, np.random.default_rng(10_000 + seed))
        with torch.no_grad():
            return float((model(colors, positions, words).argmax(dim=1) == answer).float().mean())

    new = [q for q in questions["relation"] if is_held_out(q, held_out)]
    return {
        "trained_relations": accuracy(trained["relation"]),
        "held_out_named_zone_in_middle": accuracy([q for q in new if q[0][MIDDLE] == q[1]]),
        "held_out_named_zone_outside": accuracy([q for q in new if q[0][MIDDLE] != q[1]]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--out-json", type=Path, default=Path("runs/b3/prototype/split_report.json"))
    args = ap.parse_args()

    settings = list(itertools.product(N_COLORS, HELD_OUT))
    jobs = [(n_colors, split, seed, args.steps) for n_colors, split in settings for seed in range(args.seeds)]
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(train_and_test, jobs))
    report: dict[str, object] = {"seeds": args.seeds, "steps": args.steps}
    for i, (n_colors, split) in enumerate(settings):
        runs = results[i * args.seeds : (i + 1) * args.seeds]
        report[f"{n_colors}_colors/{split}"] = {
            key: {"mean": float(np.mean([r[key] for r in runs])), "per_seed": [round(r[key], 3) for r in runs]}
            for key in runs[0]
        }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, result in report.items():
        print(name, {k: round(v["mean"], 3) for k, v in result.items()} if isinstance(result, dict) else result)


if __name__ == "__main__":
    main()
