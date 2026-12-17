#!/usr/bin/env python3
"""Gate B3 pilot: when does the instruction start to change the push? Reads only the saved files of a finished run."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
from typing import Any

import numpy as np

from embodied_rl.b3.dataset import read_jsonl

WORDS = ("colour", "place", "direction", "colour in relation")


def changed_word(a: dict[str, Any], b: dict[str, Any]) -> str | None:
    """Which single word differs between two questions about one clip? None when more than one differs."""
    if a["kind"] != b["kind"]:
        return None
    if a["kind"] == "color":
        return "colour"
    if a["kind"] == "place":
        return "place"
    if a["color"] == b["color"]:
        return "direction"
    return "colour in relation" if a["direction"] == b["direction"] else None


def effect_of_words(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per clip: how many mm does the push move when one word changes, and does it move towards the new zone?

    A higher zone needs a more negative offset, so the push is right when offset and zone number move in opposite ways.
    """
    by_clip = defaultdict(list)
    for record in records:
        by_clip[record["history_id"]].append(record)
    moves, right_way = defaultdict(list), defaultdict(list)
    for group in by_clip.values():
        for a, b in combinations(group, 2):
            word = changed_word(a, b)
            if word is not None:
                move = a["offset_mm"] - b["offset_mm"]
                moves[word].append(abs(move))
                right_way[word].append(move * (a["answer"] - b["answer"]) < 0)
    return {
        "median_spread_mm": float(np.median([np.ptp([r["offset_mm"] for r in group]) for group in by_clip.values()])),
        "mean_move_mm": {word: float(np.mean(moves[word])) for word in WORDS},
        "moves_the_right_way": {word: float(np.mean(right_way[word])) for word in WORDS},
    }


def right_zone_per_kind(records: list[dict[str, Any]], answer: Any = None) -> dict[str, float]:
    """Of the model, or of a simple rule `answer(record)` that gives a zone number."""
    hits = defaultdict(list)
    for record in records:
        hit = record["right_zone"] if answer is None else answer(record) == record["answer"]
        hits[record["kind"]].append(hit)
        hits["all"].append(hit)
    return {kind: float(np.mean(values)) for kind, values in hits.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args()
    points = [row for row in read_jsonl(args.run_dir / "metrics.jsonl") if row["event"] == "curve"]
    report: dict[str, Any] = {"curve": {}}
    for point in points:
        records = read_jsonl(args.run_dir / f"predictions_curve_{point['update']}_val.jsonl")
        groups = ("quartets_known", "quartets_new", "same_clip", "color_and_motion")
        report["curve"][point["update"]] = {
            "train_success": point["train"]["success"],
            "val_success": point["val"]["success"],
            "control_success": point["success_on_control_scenes"],
            "no_instruction": point["no_instruction"],
            "effect_of_instruction": point["success_on_control_scenes"] - point["no_instruction"],
            "video_of_other_motion": point["video_of_other_motion"],
            **{name: point["val"][name] for name in groups},
            "right_zone": right_zone_per_kind(records),
            **effect_of_words(records),
        }
    report["always_the_middle_zone"] = right_zone_per_kind(records, lambda record: 1)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
