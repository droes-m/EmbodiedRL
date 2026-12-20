#!/usr/bin/env python3
"""B3.4-2B-R, step 3: offline motor decoders on the read-out pilot (docs/GATE_B3_4_2R_DECODERS_ONTWERP.md).

`select` reads only the training questions of the readout. It runs the five-fold CV over scenes of every decoder and
reference, chooses their hyperparameters and the primary decoder, and writes `selection.json` with the hashes of the
config, the design, this script and the decoder module.

`evaluate` fits every decoder once on all training questions with those choices and scores it on the 4,800 official
questions, with the B3 evaluator. It refuses when the selection is missing, comes from a rehearsal, or when anything it
was made with has changed since; it never overwrites its own report. Only the primary decoder decides.

A rehearsal (`select --rehearsal-shards K`) uses the training questions of the first K shards only, writes
`selection_rehearsal.json`, and can never be evaluated.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import yaml

from embodied_rl.b3 import decoders as dec
from embodied_rl.b3.dataset import read_jsonl
from embodied_rl.b3.evaluate import official_report
from embodied_rl.b3.features import sha256_file
from embodied_rl.b3.qwen35_pilot import other_motion_rows
from embodied_rl.b3.scenes import action_offsets_mm
from embodied_rl.b3.scores import direction_habits, mean_with_interval, paired_difference, score_items, summarize
from embodied_rl.b3.train import load_labels

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b3_4_extract import load_extract_config  # noqa: E402
from b3_4_pilot import evaluation_sets, write_json  # noqa: E402

QUESTION_FEATURES = ("motor_last", "name_last", "motor_L16", "name_L16", "motor_L24", "name_L24")
CONDITIONAL = ("D3", "D4", "D5", "R1")  # Motion classifier + one push regression per motion.
VISUAL = ("D5",)  # Also the visual summary of the clip.


# --- The data --------------------------------------------------------------------------------------------------------


@dataclass
class QuestionSet:
    rows: list[dict[str, Any]]
    features: dict[str, np.ndarray]  # per question, float32
    class_pushes: np.ndarray  # the push of the pilot's own head (mm)
    clip_of: np.ndarray  # per question, its clip in `visual`
    visual: np.ndarray  # (clips, 2, rows x hidden): the visual summary of every clip
    labels: dec.Labels
    scene_ids: np.ndarray
    scored: np.ndarray  # the questions the CV scores: relation questions of relation scenes


def visual_summary(tokens: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    """Per clip: the means over the columns of the last time step and of last - first. The rows stay."""
    t = tokens.astype(np.float32).reshape(len(tokens), spec["time_steps"], spec["rows"], spec["columns"], -1)
    last, change = t[:, -1].mean(axis=2), (t[:, -1] - t[:, 0]).mean(axis=2)
    return np.stack([last, change], axis=1).reshape(len(tokens), 2, -1)


def load_set(config: dict[str, Any], extract: dict[str, Any], name: str, shard_limit: int | None = None) -> QuestionSet:
    """Every question of `name` ("train" or "official") from the readout's shards, each checked against its hash."""
    run_dir = Path(config["extract_run"])
    shards_dir = run_dir.parent / f"{run_dir.name}_shards"
    rows = read_jsonl(run_dir / f"questions_{name}.jsonl")
    files = sorted(file for file in extract["shards"] if file.startswith(f"{name}_"))[:shard_limit]
    n, hidden = len(rows), extract["hidden_size"]
    features = {key: np.zeros((n, hidden), dtype=np.float32) for key in QUESTION_FEATURES}
    class_pushes, filled = np.zeros(n), np.zeros(n, dtype=int)
    clip_ids, blocks = [], []
    for file in files:
        if sha256_file(shards_dir / file) != extract["shards"][file]:
            raise ValueError(f"{file}: its bytes differ from those in extract.json.")
        with np.load(shards_dir / file) as shard:
            numbers = shard["rows"]
            for key in QUESTION_FEATURES:
                features[key][numbers] = shard[key]
            class_pushes[numbers] = shard["class_pushes"]
            filled[numbers] += 1
            clip_ids += shard["clip_ids"].tolist()
            blocks.append(visual_summary(shard["clip_tokens"], config["visual"]))
    if (filled > 1).any() or (shard_limit is None and not (filled == 1).all()):
        raise ValueError(f"{name}: the shards do not hold every question exactly once.")
    keep = np.flatnonzero(filled)
    rows = [rows[i] for i in keep]
    position = {clip: i for i, clip in enumerate(clip_ids)}
    scored = config["cv"]["scored"]
    return QuestionSet(
        rows=rows,
        features={key: value[keep] for key, value in features.items()},
        class_pushes=class_pushes[keep],
        clip_of=np.array([position[row["history_id"]] for row in rows]),
        visual=np.concatenate(blocks),
        labels=dec.Labels(
            wins=np.array([row["wins"] for row in rows], dtype=bool),
            target_mm=np.array([row["target_mm"] for row in rows], dtype=float),
            up=np.array([row["motion"] == "up" for row in rows]),
            answer=np.array([row["answer"] for row in rows]),
        ),
        scene_ids=np.array([row["scene_id"] for row in rows]),
        scored=np.array([row["kind"] == scored["kind"] and row["scene_id"].split("_")[1] == scored["scene_kind"] for row in rows]),
    )


def designs(config: dict[str, Any], name: str, train: QuestionSet, train_rows: np.ndarray, test: QuestionSet, test_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The features of decoder `name`; for D5 with the PCA of the visual summary, fitted on the training clips only."""
    keys = config["features"][name]
    x_train = np.concatenate([train.features[key][train_rows] for key in keys], axis=1)
    x_test = np.concatenate([test.features[key][test_rows] for key in keys], axis=1)
    if name not in VISUAL:
        return x_train, x_test
    clips = np.unique(train.clip_of[train_rows])
    to_fitted = np.searchsorted(clips, train.clip_of[train_rows])
    parts_train, parts_test = [x_train], [x_test]
    for block in range(train.visual.shape[1]):
        fitted, projected = dec.pca(train.visual[clips, block], [test.visual[:, block]], config["visual"]["pca_components"], config["seed"])
        parts_train.append(fitted[to_fitted])
        parts_test.append(projected[test.clip_of[test_rows]])
    return np.concatenate(parts_train, axis=1), np.concatenate(parts_test, axis=1)


# --- Hashes ------------------------------------------------------------------------------------------------------------


def hashes(config_path: Path, config: dict[str, Any]) -> dict[str, str]:
    """Everything that fixes the choice: the config, the design, this script and the decoder module."""
    files = {"config": config_path, "design": Path(config["design"]), "script": Path(__file__), "module": Path(dec.__file__)}
    return {name: sha256_file(path) for name, path in files.items()}


def checked_extract(config: dict[str, Any]) -> dict[str, Any]:
    """The readout's report, after checking that it and its verification are valid and of the registered state."""
    run_dir = Path(config["extract_run"])
    extract = json.loads((run_dir / "extract.json").read_text(encoding="utf-8"))
    verification = json.loads((run_dir / "extract_verification.json").read_text(encoding="utf-8"))
    if not (extract["valid"] and verification["valid"]):
        raise ValueError("The readout is not valid.")
    if extract["identity"]["trainable_sha256"] != config["expected_trainable_sha256"]:
        raise ValueError("The readout is of another state than the registered one.")
    return extract


# --- select: the CV on the training questions --------------------------------------------------------------------------


def _key(lam: float) -> str:
    return f"{lam:g}"


def _fold_mean(per_fold: list[np.ndarray]) -> float:
    return float(np.mean([values.mean() for values in per_fold]))


class CrossValidation:
    def __init__(self, config: dict[str, Any], data: QuestionSet, grid: np.ndarray) -> None:
        self.config, self.data, self.grid = config, data, grid
        folds = dec.scene_folds(data.scene_ids, config["cv"]["folds"], config["seed"])
        self.parts = [(np.flatnonzero(folds != f), np.flatnonzero((folds == f) & data.scored)) for f in range(config["cv"]["folds"])]
        self.core, self.full = dec.lambda_grid(config["ridge"])
        self.conditional_outputs: dict[str, list[dec.ConditionalOutputs]] = {}

    def success(self, test: np.ndarray, classes: np.ndarray) -> np.ndarray:
        return dec.success_of(self.data.labels.wins[test], classes)

    def choose(self, per_lambda: dict[float, float]) -> dict[str, Any]:
        return dec.choose_lambda(per_lambda, self.core, self.full, self.config["ridge"]["extension_steps"])

    def pilot_head(self) -> dict[str, Any]:
        """D0 on the training questions: the pilot's head, which saw them during training."""
        found = [self.success(test, dec.snap_to_grid(self.data.class_pushes[test], self.grid)) for _, test in self.parts]
        return {"cv_success": dec.mean_and_error([s.mean() for s in found])}

    def class_ridge(self, name: str) -> dict[str, Any]:
        per_fold = []
        for train, test in self.parts:
            x_train, x_test = designs(self.config, name, self.data, train, self.data, test)
            classes = dec.class_ridge(x_train, self.data.labels.take(train), x_test, self.full)
            per_fold.append({lam: self.success(test, found) for lam, found in classes.items()})
        scores = {lam: _fold_mean([fold[lam] for fold in per_fold]) for lam in self.full}
        choice = self.choose(scores)
        return {
            "lambda": choice,
            "cv_success": dec.mean_and_error([fold[choice["lambda"]].mean() for fold in per_fold]),
            "grid": {_key(lam): score for lam, score in scores.items()},
        }

    def conditional(self, name: str) -> dict[str, Any]:
        outputs = []
        for train, test in self.parts:
            x_train, x_test = designs(self.config, name, self.data, train, self.data, test)
            outputs.append(dec.conditional_ridge(x_train, self.data.labels.take(train), x_test, self.full, self.full))
        self.conditional_outputs[name] = outputs
        up = [self.data.labels.up[test] for _, test in self.parts]
        accuracy = {lam: _fold_mean([out.up[lam] == truth for out, truth in zip(outputs, up, strict=True)]) for lam in self.full}
        motion = self.choose(accuracy)

        def success(lam_push: float, true_motion: bool = False) -> list[float]:
            return [
                self.success(test, dec.snap_to_grid(out.pushes(motion["lambda"], lam_push, truth if true_motion else None), self.grid)).mean()
                for out, (_, test), truth in zip(outputs, self.parts, up, strict=True)
            ]

        scores = {lam: float(np.mean(success(lam))) for lam in self.full}
        push = self.choose(scores)
        return {
            "lambda_motion": motion,
            "lambda_push": push,
            "cv_motion_accuracy": dec.mean_and_error([(out.up[motion["lambda"]] == truth).mean() for out, truth in zip(outputs, up, strict=True)]),
            "cv_success": dec.mean_and_error(success(push["lambda"])),
            "cv_success_true_motion": dec.mean_and_error(success(push["lambda"], true_motion=True)),
            "grid_motion_accuracy": {_key(lam): value for lam, value in accuracy.items()},
            "grid_success": {_key(lam): value for lam, value in scores.items()},
        }

    def fixed_pushes(self, d3: dict[str, Any]) -> dict[str, Any]:
        """O0 with the motion of D3's classifier, and with the true motion."""
        lam = d3["lambda_motion"]["lambda"]
        found: dict[str, list[float]] = {"predicted_motion": [], "true_motion": []}
        for out, (train, test) in zip(self.conditional_outputs["D3"], self.parts, strict=True):
            table = dec.fixed_pushes(self.data.labels.take(train))
            answers = self.data.labels.answer[test]
            for label, up in (("predicted_motion", out.up[lam]), ("true_motion", self.data.labels.up[test])):
                found[label].append(self.success(test, table[answers, up.astype(int)]).mean())
        return {label: {"cv_success": dec.mean_and_error(values)} for label, values in found.items()}

    def pilot_head_again(self) -> dict[str, Any]:
        """D2: a new pilot head on the motor token."""
        spec = self.config["pilot_head"]
        found = []
        for train, test in self.parts:
            x_train, x_test = designs(self.config, "D2", self.data, train, self.data, test)
            classes = dec.train_pilot_head(x_train, self.data.labels.take(train), x_test, self.grid, spec, self.config["seed"])
            found.append(self.success(test, classes).mean())
        return {"cv_success": dec.mean_and_error(found)}

    def mlp(self) -> dict[str, Any]:
        """D6, for every registered weight decay; the best on CV success is chosen (ties: the larger)."""
        spec = self.config["mlp"]
        per_decay = {}
        for decay in spec["weight_decays"]:
            found = []
            for train, test in self.parts:
                x_train, x_test = designs(self.config, "D6", self.data, train, self.data, test)
                _, pushes = dec.train_mlp(x_train, self.data.labels.take(train), x_test, spec, decay, self.config["seed"])
                found.append(self.success(test, dec.snap_to_grid(pushes, self.grid)).mean())
            per_decay[decay] = dec.mean_and_error(found)
        chosen = max(per_decay, key=lambda decay: (per_decay[decay]["mean"], decay))
        return {"weight_decay": chosen, "cv_success": per_decay[chosen], "per_weight_decay": {_key(d): v for d, v in per_decay.items()}}


def select(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    _, _, cfg = load_extract_config(Path(config["extract_config"]))
    extract = checked_extract(config)
    rehearsal = args.rehearsal_shards is not None
    if args.only and not rehearsal:
        raise ValueError("--only is for a rehearsal.")
    wanted = args.only.split(",") if args.only else [*dec.SIMPLICITY, "R1"]
    data = load_set(config, extract, "train", args.rehearsal_shards)
    print(f"[b3-decoders] {len(data.rows)} training questions, {int(data.scored.sum())} scored, {time.perf_counter() - started:.0f} s", flush=True)
    cv = CrossValidation(config, data, np.array(action_offsets_mm(cfg), dtype=float))
    results: dict[str, Any] = {"D0": cv.pilot_head()}
    seconds = {}
    for name in [name for name in ("D1", "D3", "D2", "D4", "D5", "D6", "R1") if name in wanted]:
        start = time.perf_counter()
        if name == "D1":
            results[name] = cv.class_ridge(name)
        elif name in CONDITIONAL:
            results[name] = cv.conditional(name)
        elif name == "D2":
            results[name] = cv.pilot_head_again()
        else:
            results[name] = cv.mlp()
        seconds[name] = time.perf_counter() - start
        print(f"[b3-decoders] {name}: CV success {results[name]['cv_success']['mean']:.3f} in {seconds[name]:.0f} s", flush=True)
    if "D3" in results:
        results["O0"] = cv.fixed_pushes(results["D3"])
    primary = None
    if all(name in results for name in dec.SIMPLICITY):
        primary = dec.choose_primary({name: results[name]["cv_success"]["mean"] for name in dec.SIMPLICITY}, config["cv"]["primary_margin"])
    selection = {
        "rehearsal": rehearsal,
        "hashes": hashes(args.config, config),
        "trainable_sha256": config["expected_trainable_sha256"],
        "questions": {"train": len(data.rows), "scored": int(data.scored.sum()), "scenes": len(set(data.scene_ids.tolist()))},
        "decoders": results,
        "primary": primary,
        "seconds": {**seconds, "total": time.perf_counter() - started},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / ("selection_rehearsal.json" if rehearsal else "selection.json"), selection)
    print(f"[b3-decoders] primary: {primary}; total {selection['seconds']['total']:.0f} s", flush=True)


# --- evaluate: once, on the official questions ----------------------------------------------------------------------------


def check_items(items: list[Any], rows: list[dict[str, Any]]) -> None:
    """The official rows of the readout are the evaluator's items, in the same order."""
    for item, row in zip(items, rows, strict=True):
        question = item.question
        if (item.history_id, question["answer"], question.get("color"), question.get("direction")) != (
            row["history_id"], row["answer"], row["color"], row["direction"],
        ):  # fmt: skip
            raise ValueError(f"The official rows differ from the evaluator's items at {row['history_id']}.")


def official_pushes(config: dict[str, Any], selection: dict[str, Any], train: QuestionSet, official: QuestionSet, grid: np.ndarray) -> dict[str, np.ndarray]:
    """The push (mm, on the grid) of every decoder and reference for every official question."""
    chosen = selection["decoders"]
    every_train, every_official = np.arange(len(train.rows)), np.arange(len(official.rows))
    pushes = {"D0": grid[dec.snap_to_grid(official.class_pushes, grid)]}

    def x(name: str) -> tuple[np.ndarray, np.ndarray]:
        return designs(config, name, train, every_train, official, every_official)

    lam = chosen["D1"]["lambda"]["lambda"]
    x_train, x_test = x("D1")
    pushes["D1"] = grid[dec.class_ridge(x_train, train.labels, x_test, [lam])[lam]]
    x_train, x_test = x("D2")
    pushes["D2"] = grid[dec.train_pilot_head(x_train, train.labels, x_test, grid, config["pilot_head"], config["seed"])]
    for name in CONDITIONAL:
        motion, push = chosen[name]["lambda_motion"]["lambda"], chosen[name]["lambda_push"]["lambda"]
        x_train, x_test = x(name)
        out = dec.conditional_ridge(x_train, train.labels, x_test, [motion], [push])
        pushes[name] = grid[dec.snap_to_grid(out.pushes(motion, push), grid)]
        if name == "D3":
            pushes["D3_true_motion"] = grid[dec.snap_to_grid(out.pushes(motion, push, official.labels.up), grid)]
            table = dec.fixed_pushes(train.labels)
            pushes["O0_predicted_motion"] = grid[table[official.labels.answer, out.up[motion].astype(int)]]
            pushes["O0_true_motion"] = grid[table[official.labels.answer, official.labels.up.astype(int)]]
    x_train, x_test = x("D6")
    _, mlp_pushes = dec.train_mlp(x_train, train.labels, x_test, config["mlp"], chosen["D6"]["weight_decay"], config["seed"])
    pushes["D6"] = grid[dec.snap_to_grid(mlp_pushes, grid)]
    return pushes


def cv_success_of(selection: dict[str, Any], name: str) -> float:
    """The CV success on the training questions that goes with an official push of `official_pushes`."""
    found = selection["decoders"]
    if name == "D3_true_motion":
        return found["D3"]["cv_success_true_motion"]["mean"]
    if name.startswith("O0_"):
        return found["O0"][name.removeprefix("O0_")]["cv_success"]["mean"]
    return found[name]["cv_success"]["mean"]


def decoder_report(pilot_cfg: dict[str, Any], cfg: dict[str, Any], items: list[Any], scenes: dict[str, Any], records: list[dict[str, Any]], others: list[dict[str, Any]], references: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The official scores of one decoder: success, the B3 groups, the motion control and paired differences."""
    n_bootstrap = pilot_cfg["evaluation"]["n_bootstrap"]
    relations = {held_out: [r for r in records if r["held_out"] == held_out] for held_out in (False, True)}
    return {
        "success": mean_with_interval(records, "success", n_bootstrap),
        "right_zone": mean_with_interval(records, "right_zone", n_bootstrap),
        "success_trained_relations": mean_with_interval(relations[False], "success", n_bootstrap),
        "success_held_out_relations": mean_with_interval(relations[True], "success", n_bootstrap),
        "official": official_report(pilot_cfg, cfg, records, scenes["val"], scenes["train"]),
        "direction_habits": direction_habits(cfg, records),
        "video_of_other_motion": {**summarize(cfg, others), "loss_of_success": paired_difference(records, others, n_bootstrap)},
        "versus": {name: paired_difference(records, reference, n_bootstrap) for name, reference in references.items()},
    }


def quartets_passed(pilot_cfg: dict[str, Any], report: dict[str, Any]) -> bool:
    """Both quartet criteria of the pilot: a gain over "order only" of at least the margin, its interval above zero."""
    margin = pilot_cfg["evaluation"]["min_gain_over_order_only"]
    gains = [report["official"][name]["above_order_only"] for name in ("quartets_known", "color_and_motion")]
    return all(gain["mean"] >= margin and gain["interval_95"][0] > 0 for gain in gains)


def evaluate(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    _, pilot_cfg, cfg = load_extract_config(Path(config["extract_config"]))
    path, report_path = args.out_dir / "selection.json", args.out_dir / "decoders.json"
    if report_path.exists():
        raise SystemExit(f"{report_path} exists: the official questions are measured once.")
    if not path.exists():
        raise SystemExit("There is no selection.json: run `select` first.")
    selection = json.loads(path.read_text(encoding="utf-8"))
    if selection["rehearsal"] or selection["primary"] is None:
        raise SystemExit("The selection is a rehearsal or has no primary decoder.")
    if selection["hashes"] != hashes(args.config, config):
        raise SystemExit("The config, the design, the script or the decoder module changed since the selection.")
    extract = checked_extract(config)
    grid = np.array(action_offsets_mm(cfg), dtype=float)
    train, official = load_set(config, extract, "train"), load_set(config, extract, "official")
    scenes = {split: load_labels(pilot_cfg, cfg, split) for split in ("train", "val")}
    items = evaluation_sets(pilot_cfg, scenes)["official"]
    check_items(items, official.rows)
    partners = other_motion_rows(items)
    print(f"[b3-decoders] data read in {time.perf_counter() - started:.0f} s", flush=True)

    pushes = official_pushes(config, selection, train, official, grid)
    records = {name: score_items(cfg, items, values) for name, values in pushes.items()}
    for name, found in records.items():  # The evaluator and the readout's labels must agree on every success.
        classes = dec.snap_to_grid(pushes[name], grid)
        if [r["success"] for r in found] != dec.success_of(official.labels.wins, classes).tolist():
            raise ValueError(f"{name}: the evaluator's success differs from the readout's winning pushes.")
    references = {"D0": records["D0"], "O0_predicted_motion": records["O0_predicted_motion"]}
    reports = {
        name: decoder_report(pilot_cfg, cfg, items, scenes, found, score_items(cfg, items, pushes[name][partners]), references)
        for name, found in records.items()
    }
    primary = selection["primary"]
    chosen = reports[primary]
    uses_motion = chosen["video_of_other_motion"]["loss_of_success"]["interval_95"][0] > 0
    decision = dec.decide(chosen["success"], quartets_passed(pilot_cfg, chosen), uses_motion, config["decision"]["thresholds"])
    report = {
        "selection_sha256": sha256_file(path),
        "hashes": selection["hashes"],
        "primary": primary,
        "decision": decision,
        "summary": {
            name: {
                "official_success": reports[name]["success"]["mean"],
                "interval_95": reports[name]["success"]["interval_95"],
                "cv_success": cv_success_of(selection, name),
            }
            for name in reports
        },
        "decoders": reports,
        "seconds": time.perf_counter() - started,
    }
    np.savez(args.out_dir / "official_pushes.npz", **pushes)
    write_json(report_path, report)
    print(f"[b3-decoders] primary {primary}: {chosen['success']['mean']:.3f} {chosen['success']['interval_95']} -> {decision['band']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("select", "evaluate"))
    ap.add_argument("--config", type=Path, default=Path("configs/gate_b3_4_decoders.yaml"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/b3/qwen35/b3_4_decoders"))
    ap.add_argument("--threads", type=int, default=4, help="torch threads; fewer leave the laptop more usable")
    ap.add_argument("--rehearsal-shards", type=int, help="select only: the training questions of the first K shards")
    ap.add_argument("--only", help="select in a rehearsal only: a comma-separated list of decoders")
    args = ap.parse_args()
    import torch

    torch.set_num_threads(args.threads)
    select(args) if args.command == "select" else evaluate(args)


if __name__ == "__main__":
    main()
