#!/usr/bin/env python3
"""Two exploratory analyses of B3.3b, proposed by Astra on 17 December 2026. They do not replace the registered
criteria (docs/GATE_B3_3B_RESULTATEN.md).

1. Probability shift: the same relation question about two clips of one scene with different right answers. Even when
   both answers are wrong, does the right answer gain probability where it becomes right? For answers a and b of
   questions A and B: [log p_B(b) - log p_B(a)] - [log p_A(b) - log p_A(a)] > 0. Also within one clip: the same
   direction about two colours.
2. Two biases: per phrasing, constant corrections of the log probabilities of "bottom" and "top" ("middle" is the
   reference), fitted by maximum likelihood on the answers of B3.3 v2 (scenes 0-99, all questions) and applied
   unchanged to B3.3b (scenes 200-299). This uses labelled questions, held-out relations included: a diagnosis of the
   readout, not a zero-shot measurement.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from embodied_rl.b3.qwen35 import _groups
from embodied_rl.b3.scenes import load_b3_config
from embodied_rl.b3.scores import mean_with_interval, paired_difference

N_BOOTSTRAP = 10_000
SCORES = ("color_questions", "relation_known", "relation_new", "pairs_direction", "same_clip")


def read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def log_probabilities(records: list[dict[str, Any]], key: str = "probabilities") -> np.ndarray:
    """Over the three words only."""
    p = np.array([r[key] for r in records])
    return np.log(np.maximum(p / p.sum(axis=1, keepdims=True), 1e-30))


def shifted_right(a: dict[str, Any], b: dict[str, Any], key: str) -> bool:
    la, lb = (np.log(np.maximum(r[key], 1e-30)) for r in (a, b))
    ya, yb = a["answer"], b["answer"]
    return bool((lb[yb] - lb[ya]) - (la[yb] - la[ya]) > 0)


def probability_shift(records: list[dict[str, Any]]) -> dict[str, Any]:
    relation = [r for r in records if r["kind"] == "relation"]

    def pairs(key_of) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        groups = defaultdict(list)
        for r in relation:
            groups[key_of(r)].append(r)
        return [(a, b) for group in groups.values() for a, b in combinations(group, 2) if a["answer"] != b["answer"]]

    other_clip = pairs(lambda r: (r["scene_id"], r["color"], r["direction"]))  # Same words, other picture.
    same_clip = pairs(lambda r: (r["history_id"], r["direction"]))  # Same picture, other colour.

    def score(chosen, key="probabilities") -> dict[str, Any]:
        rows = [{"scene_id": a["scene_id"], "right": shifted_right(a, b, key)} for a, b in chosen]
        return mean_with_interval(rows, "right", N_BOOTSTRAP)

    return {
        "same_words_other_clip": score(other_clip),
        "same_words_other_clip_all_forms": score(other_clip, "probabilities_all_forms"),
        **{f"same_words_other_clip_{d}": score([p for p in other_clip if p[0]["direction"] == d]) for d in ("above", "below")},
        "same_clip_other_colour": score(same_clip),
    }


def fit_biases(records: list[dict[str, Any]], steps: int = 5000, rate: float = 2.0) -> np.ndarray:
    """Maximum likelihood of the right answer, with a bias on "bottom" and "top" (gradient descent; convex)."""
    logs, answers = log_probabilities(records), np.array([r["answer"] for r in records])
    target = np.bincount(answers, minlength=3) / len(answers)
    bias = np.zeros(3)
    for _ in range(steps):
        z = logs + bias
        p = np.exp(z - z.max(axis=1, keepdims=True))
        gradient = (p / p.sum(axis=1, keepdims=True)).mean(axis=0) - target
        gradient[1] = 0.0
        bias -= rate * gradient
    return bias


def corrected(cfg: dict[str, Any], train: list[dict[str, Any]], test: list[dict[str, Any]]) -> dict[str, Any]:
    bias = fit_biases(train)
    logs = log_probabilities(test) + bias
    fixed = [{**r, "predicted": int(row.argmax()), "success": bool(row.argmax() == r["answer"])} for r, row in zip(test, logs, strict=True)]
    before, after = _groups(cfg, test), _groups(cfg, fixed)

    def summary(records, groups) -> dict[str, float]:
        return {"all": float(np.mean([r["success"] for r in records])), **{n: float(np.mean([r["success"] for r in groups[n]])) for n in SCORES}}

    return {
        "bias_bottom": float(bias[0]),
        "bias_top": float(bias[2]),
        "original": summary(test, before),
        "corrected": summary(fixed, after),
        "same_clip_right": {"original": sum(r["success"] for r in before["same_clip"]), "corrected": sum(r["success"] for r in after["same_clip"]), "clips": len(after["same_clip"])},
        "same_clip_gain": paired_difference(after["same_clip"], before["same_clip"], N_BOOTSTRAP),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=Path("runs/b3/qwen35/b3_3b_1797522738_c8e85cfd"))
    ap.add_argument("--calibration-run", type=Path, default=Path("runs/b3/qwen35/b3_qwen35_4b_v2_1797508614_31ed8035"))
    ap.add_argument("--config", type=Path, default=Path("configs/gate_b3_3b.yaml"))
    args = ap.parse_args()
    cfg = load_b3_config(yaml.safe_load(args.config.read_text(encoding="utf-8"))["dataset_config"])
    phrasings = ("instruction", "scene_instruction", "target", "direct")
    report = {
        "probability_shift": {p: probability_shift(read(args.run / f"answers_{p}.jsonl")) for p in phrasings},
        # B3.3 v2 asked only these two phrasings.
        "two_biases": {
            p: corrected(cfg, read(args.calibration_run / f"answers_{p}.jsonl"), read(args.run / f"answers_{p}.jsonl"))
            for p in ("instruction", "direct")
        },
    }
    out = args.run / "exploratory_analyses.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for p, found in report["probability_shift"].items():
        shift = found["same_words_other_clip"]
        print(f"{p}: probability shift {shift['mean']:.3f} {shift['interval_95']}, same clip {found['same_clip_other_colour']['mean']:.3f}")
    for p, found in report["two_biases"].items():
        print(f"{p}: biases {found['bias_bottom']:+.2f}/{found['bias_top']:+.2f}, {found['original']} -> {found['corrected']}")
    print(f"written {out}")


if __name__ == "__main__":
    main()
