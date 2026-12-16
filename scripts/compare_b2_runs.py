#!/usr/bin/env python3
"""Compare two finished B2 runs on the same val roots with one decoder (paired root bootstrap).

Usage:
  .venv/bin/python scripts/compare_b2_runs.py \
    --reference runs/b2/train/b2.2_lora16_p250_s101_v4/b2_train_reports \
    --candidate runs/b2/train/b2.2_scale_p1000_u1500_s101/b2_train_reports
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from embodied_rl.b1.dataset import compute_action_success_matrix_sha256
from embodied_rl.b1.evaluate import compute_paired_bootstrap
from embodied_rl.b2.evaluate import DECODER_MODES, decode_prediction_records, summarize_b2_predictions


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def compare_runs(reference_dir: Path, candidate_dir: Path, *, decoder: str = "regression") -> dict[str, Any]:
    metrics: list[dict[str, Any]] = []
    label_hashes: list[str] = []
    weight_digests: list[str] = []
    for run_dir in (reference_dir, candidate_dir):
        labels = _read_jsonl(run_dir / "authoritative_val_labels.jsonl")
        raw_preds = _read_jsonl(run_dir / "predictions_val_final.jsonl")
        metrics.append(summarize_b2_predictions(decode_prediction_records(raw_preds, labels, decoder), labels))
        label_hashes.append(compute_action_success_matrix_sha256(labels))
        summary = json.loads((run_dir / "gate_b2_summary.json").read_text(encoding="utf-8"))
        weight_digests.append(summary["text_preservation"]["frozen_llm_weight_digest"])
    if label_hashes[0] != label_hashes[1]:
        raise ValueError(f"Runs were scored on different val labels: {label_hashes}")

    reference, candidate = metrics
    return {
        "decoder": decoder,
        "reference_success": reference["overall_success"],
        "candidate_success": candidate["overall_success"],
        "reference_both_goals_disjoint": reference["both_goals_disjoint_success"],
        "candidate_both_goals_disjoint": candidate["both_goals_disjoint_success"],
        "candidate_minus_reference": compute_paired_bootstrap(
            candidate["per_root_success"], reference["per_root_success"]
        ),
        "same_frozen_llm_weights": weight_digests[0] == weight_digests[1],
        "frozen_llm_weight_digests": weight_digests,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--decoder", choices=DECODER_MODES, default="regression")
    args = ap.parse_args()
    print(json.dumps(compare_runs(args.reference, args.candidate, decoder=args.decoder), indent=2))


if __name__ == "__main__":
    main()
