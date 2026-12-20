#!/usr/bin/env python3
"""B3.4-2B: the full pilot with the Qwen3.5 policy and correct naming (docs/GATE_B3_4_2_ONTWERP.md).

`train`: the 1,500 updates of the V-JEPA pilot, one decision at a time, a checkpoint every `checkpoint_every` updates, a
small learning curve, and at the end the official evaluation on the 200 validation scenes with both controls and the
phrasings P1 and P3. A run that finds a checkpoint in `--out-dir` continues from it.

Every evaluation is bound to its update and to the sha256 of the trainable state it used (`states.json`, Astra's code
review). A resumed run deletes every evaluation after its checkpoint, and reuses a saved one only when the state matches.

`verify`: checks every saved output (count, shape, finite, the class push against its logits, update, state, fingerprint),
computes the report again from them and the registered labels without the model, and fails on an invalid run. A valid run
that does not pass the criteria is a result, not a failure.

The official push is the most likely of the 49 classes (`evaluation.primary_action_output`); the regression output is
reported next to it.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np

from embodied_rl.b2.train import read_peak_gpu_memory_gb
from embodied_rl.b3.checkpoints import find_checkpoint, mirror_checkpoint, write_checkpoint
from embodied_rl.b3.dataset import dataset_dir, read_jsonl
from embodied_rl.b3.evaluate import NO_INSTRUCTION, count_errors, official_items
from embodied_rl.b3.features import sha256_file
from embodied_rl.b3.qwen35 import question_text
from embodied_rl.b3.qwen35_pilot import (
    VideoCache,
    build_video_cache,
    final_report,
    load_training_state,
    question_stream,
    resume_mismatches,
    rms_watch,
    save_training_state,
    set_summary,
    stream_digest,
    update_decisions,
    usable_cache,
)
from embodied_rl.b3.qwen35_train import build_optimizer, instruction_of, load_policy, predict, run_update, trainable_digest
from embodied_rl.b3.scenes import action_offsets_mm
from embodied_rl.b3.scores import first_scenes, make_items
from embodied_rl.b3.train import library_versions, load_labels, load_run_config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_b3_qwen35 import check_transformers_version  # noqa: E402
from kernels_b3_qwen35 import FallbackWarnings  # noqa: E402

LINEAR_ATTENTION_FALLBACK = "chunk_gated_delta_rule"  # Without flash-linear-attention: far too slow to train.
FINAL_OUTPUTS = ("official", "no_instruction", "phrasing_P1", "phrasing_P3")
PAIRED_OUTPUTS = ("official", "no_instruction")  # Scored against each other: both from the same visual tokens.
EXPECTED_CHECKS = (
    "every_official_question_scored",
    "every_update_logged_once",
    "checkpoint_of_last_update",
    "registered_questions",
    "lora_is_trained",
    "language_model_weights_unchanged",
    "language_model_answers_unchanged",
)
N_NAMES = 3


# --- The questions of the evaluation -----------------------------------------------------------------------------------


def evaluation_sets(run_cfg: dict[str, Any], scenes: dict[str, list[dict[str, Any]]]) -> dict[str, list[Any]]:
    """The official relation questions, and the small sets of the learning curve and the phrasings.

    `val_relation` is the start of `official`: at the last update the curve takes it from the official outputs.
    `named` (colour, then relation) is asked in P1 and P3; in P0 it is `val_color` followed by `val_relation`.
    """
    evaluation = run_cfg["evaluation"]
    few = first_scenes(scenes["val"], "relation", evaluation["curve_val_scenes"])
    sets = {
        "official": official_items(run_cfg, scenes["val"]),
        "val_relation": make_items(few, kinds=("relation",)),
        "val_color": make_items(few, kinds=("color",)),
        "train": make_items(first_scenes(scenes["train"], "relation", evaluation["curve_train_scenes"])),
    }
    if sets["official"][: len(sets["val_relation"])] != sets["val_relation"]:
        raise ValueError("The curve's validation questions must be the first official ones.")
    sets["named"] = sets["val_color"] + sets["val_relation"]
    return sets


def clip_ids_of(items: list[Any]) -> list[str]:
    return list(dict.fromkeys(item.history_id for item in items))


def curve_set_names(run_cfg: dict[str, Any], update: int) -> list[str]:
    """The sets of one curve point. At the last update `val_relation` comes from the official outputs."""
    evaluation, total = run_cfg["evaluation"], run_cfg["training"]["total_updates"]
    names = ["val_relation", "train"] + (["val_color"] if update in evaluation["color_updates"] else [])
    return [name for name in names if not (update == total and name == "val_relation")]


@dataclass(frozen=True)
class Request:
    """One evaluation: the questions one at a time, with the policy in its state after `update`."""

    name: str
    update: int
    texts: tuple[str, ...]
    video_ids: tuple[str, ...]
    prompt: str | None = None
    hidden: bool = False

    def fingerprint(self, state_sha256: str) -> str:
        what = [list(self.texts), list(self.video_ids), self.prompt, self.update, state_sha256]
        return sha256(json.dumps(what).encode()).hexdigest()


def evaluation_requests(run_cfg: dict[str, Any], cfg: dict[str, Any], sets: dict[str, list[Any]]) -> dict[str, Request]:
    """Every evaluation of the run, by output name. The same function makes them in `train` and checks them in `verify`."""
    total = run_cfg["training"]["total_updates"]

    def ask(name: str, update: int, items: list[Any], **more: Any) -> Request:
        texts = tuple(more.pop("texts", None) or (instruction_of(cfg, item) for item in items))
        video_ids = tuple(more.pop("video_ids", None) or (item.history_id for item in items))
        return Request(name, update, texts, video_ids, **more)

    requests = [
        ask(f"curve_{update}_{name}", update, sets[name])
        for update in run_cfg["evaluation"]["curve_updates"]
        for name in curve_set_names(run_cfg, update)
    ]
    clips = clip_ids_of(sets["official"])
    requests += [
        ask("official", total, sets["official"], hidden=True),
        ask("no_instruction", total, [], texts=[NO_INSTRUCTION] * len(clips), video_ids=clips),
    ]
    phrasings = {"questions": run_cfg["evaluation"]["diagnostic_phrasings"]}
    for label, phrasing in (("P1", "direct"), ("P3", "target")):
        texts = [question_text(phrasings, cfg, item.question, phrasing) for item in sets["named"]]
        requests.append(ask(f"phrasing_{label}", total, sets["named"], texts=texts, prompt="{instruction}", hidden=True))
    return {request.name: request for request in requests}


# --- Saved outputs -------------------------------------------------------------------------------------------------------


def load_outputs(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as saved:
        return {name: saved[name] for name in saved.files}


def rows_between(outputs: dict[str, np.ndarray], start: int, stop: int | None) -> dict[str, np.ndarray]:
    names = ("offsets", "class_pushes", "logits", "name_log_probs")
    return {name: outputs[name][start:stop] for name in names}


def concat_outputs(*parts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def output_errors(request: Request, saved: dict[str, np.ndarray], state_sha256: str | None, grid: tuple[int, ...]) -> list[str]:
    """Everything one saved evaluation must satisfy (Astra's code review, P0.1)."""
    n, errors = len(request.texts), []
    shapes = {"offsets": (n,), "class_pushes": (n,), "logits": (n, len(grid)), "name_log_probs": (n, N_NAMES)}
    for name, shape in shapes.items():
        if name not in saved or saved[name].shape != shape:
            errors.append(f"{request.name}: {name} has shape {saved[name].shape if name in saved else None}, expected {shape}.")
        elif not np.isfinite(saved[name]).all():
            errors.append(f"{request.name}: {name} is not finite.")
    if "cache_tokens_sha256" not in saved:
        errors.append(f"{request.name}: does not say which visual tokens it used.")
    if errors:
        return errors
    if not np.array_equal(saved["class_pushes"], np.array(grid, dtype=float)[saved["logits"].argmax(axis=1)]):
        errors.append(f"{request.name}: the class pushes are not the most likely classes of the saved logits.")
    if int(saved["update"]) != request.update:
        errors.append(f"{request.name}: made after update {int(saved['update'])}, expected {request.update}.")
    if state_sha256 is None or str(saved["state_sha256"]) != state_sha256:
        errors.append(f"{request.name}: made with another trainable state than that of update {request.update}.")
    elif str(saved["fingerprint"]) != request.fingerprint(state_sha256):
        errors.append(f"{request.name}: the fingerprint does not match its questions, update and state.")
    return errors


# --- The report, also used by `verify` ---------------------------------------------------------------------------------


def curve_point(run_cfg: dict[str, Any], cfg: dict[str, Any], sets: dict[str, list[Any]], out: Path, update: int) -> dict[str, Any]:
    point: dict[str, Any] = {"update": update}
    if update == run_cfg["training"]["total_updates"]:
        official = load_outputs(out / "outputs_official.npz")
        point["val_relation"] = set_summary(cfg, sets["val_relation"], rows_between(official, 0, len(sets["val_relation"])))
    for name in curve_set_names(run_cfg, update):
        point[name] = set_summary(cfg, sets[name], load_outputs(out / f"outputs_curve_{update}_{name}.npz"))
    return point


def build_report(run_cfg: dict[str, Any], cfg: dict[str, Any], scenes: dict[str, Any], out: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Everything that follows from the saved outputs and the labels: the decision, both outputs and the phrasings."""
    sets = evaluation_sets(run_cfg, scenes)
    official = load_outputs(out / "outputs_official.npz")
    without = load_outputs(out / "outputs_no_instruction.npz")
    report, records = final_report(run_cfg, cfg, sets["official"], scenes, official, without, clip_ids_of(sets["official"]))
    total, n_color = run_cfg["training"]["total_updates"], len(sets["val_color"])
    p0 = concat_outputs(
        rows_between(load_outputs(out / f"outputs_curve_{total}_val_color.npz"), 0, None),
        rows_between(official, 0, len(sets["val_relation"])),
    )
    phrasings = {}
    for label in ("P0", "P1", "P3"):
        outputs = p0 if label == "P0" else load_outputs(out / f"outputs_phrasing_{label}.npz")
        phrasings[label] = {
            "color": set_summary(cfg, sets["val_color"], rows_between(outputs, 0, n_color)),
            "relation": set_summary(cfg, sets["val_relation"], rows_between(outputs, n_color, None)),
        }
    report["phrasings"] = phrasings
    return report, records


def record_files(records: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, list[dict[str, Any]]]:
    return {f"records_{output}_{name}.jsonl": rows for output, parts in records.items() for name, rows in parts.items()}


def write_json(path: Path, content: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)


def read_json(path: Path, default: Any) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def forget_after(out: Path, run_cfg: dict[str, Any], update: int) -> None:
    """A resumed run starts after `update`: everything later belongs to a state that no longer exists."""
    total = run_cfg["training"]["total_updates"]
    write_json(out / "states.json", {u: sha for u, sha in read_json(out / "states.json", {}).items() if int(u) <= update})
    write_json(out / "curve.json", [p for p in read_json(out / "curve.json", []) if p["update"] <= update])
    later = [p for p in out.glob("outputs_curve_*.npz") if int(p.name.split("_")[2]) > update]
    if update < total:
        later += [out / f"outputs_{name}.npz" for name in FINAL_OUTPUTS] + [*out.glob("records_*.jsonl"), out / "report.json"]
    for path in later:
        path.unlink(missing_ok=True)
    if (out / "updates.jsonl").exists():
        write_jsonl(out / "updates.jsonl", [row for row in read_jsonl(out / "updates.jsonl") if row["update"] <= update])


def register_restored_state(out: Path, update: int, state_sha256: str) -> None:
    """A run may stop between writing a checkpoint and `states.json` (Astra's heraudit): the verified checkpoint itself
    then gives the state of its update. A different registered state is never overwritten."""
    states = read_json(out / "states.json", {})
    if states.get(str(update), state_sha256) != state_sha256:
        raise ValueError(f"states.json names another state for update {update} than its checkpoint.")
    write_json(out / "states.json", {**states, str(update): state_sha256})


# --- Training ----------------------------------------------------------------------------------------------------------


def train(args: argparse.Namespace) -> None:
    import torch

    started = time.perf_counter()
    job_started = float(os.environ.get("B3_JOB_STARTED_UNIX", str(time.time())))
    previous_seconds = float(os.environ.get("B3_PREVIOUS_SECONDS", "0"))
    run_cfg, cfg = load_run_config(args.config)
    check_transformers_version(run_cfg)
    training, evaluation = dict(run_cfg["training"]), run_cfg["evaluation"]
    total, every = training["total_updates"], training["checkpoint_every"]
    if any(number % every for number in evaluation["curve_updates"]) or total not in evaluation["curve_updates"]:
        raise ValueError("Every curve point needs its own checkpoint, and the last update is a curve point.")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    fallbacks = FallbackWarnings()
    logging.getLogger("transformers").addHandler(fallbacks)

    def runtime() -> dict[str, float]:
        this = time.time() - job_started
        return {"seconds_this_attempt": this, "seconds_before": previous_seconds, "seconds_all_attempts": previous_seconds + this}

    def mirror() -> None:
        """Copy new or changed files to `--mirror-dir`, small files first; then the latest checkpoint, whose copied
        files are checked against their hashes before its `latest.json` is published."""
        write_json(out / "runtime.json", runtime())
        if args.mirror_dir is None:
            return
        files = sorted((p for p in out.iterdir() if p.is_file() and not p.name.startswith(".")), key=lambda p: p.stat().st_size)
        for path in files:
            target = args.mirror_dir / path.name
            if target.exists() and target.stat().st_size == path.stat().st_size and target.stat().st_mtime >= path.stat().st_mtime:
                continue
            args.mirror_dir.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(f".{target.name}.tmp")
            shutil.copy2(path, temporary)
            temporary.replace(target)
        mirror_checkpoint(out / "checkpoints", args.mirror_dir / "checkpoints")

    mirror()  # The runtime of this attempt is on Drive from the start.
    scenes = {split: load_labels(run_cfg, cfg, split) for split in ("train", "val")}
    train_scenes = scenes["train"] if args.rehearsal_train_scenes is None else scenes["train"][: args.rehearsal_train_scenes]
    stream = question_stream(run_cfg, cfg, train_scenes)
    digest = stream_digest(stream, total)
    if digest != run_cfg["expected_question_stream_sha256"]:
        raise ValueError(f"The questions per update differ from the registered ones: {digest}.")
    sets = evaluation_sets(run_cfg, scenes)
    requests = evaluation_requests(run_cfg, cfg, sets)

    splits = {"train": dataset_dir(cfg) / "splits/train", "val": dataset_dir(cfg) / "splits/val"}
    clip_paths = {arrangement["history_ids"][motion]: splits["train"] / "clips" / f"{arrangement['history_ids'][motion]}.npz"
                  for _, arrangement, motion in stream.clips}  # fmt: skip
    for name, split in (("official", "val"), ("train", "train")):
        clip_paths.update({item.history_id: splits[split] / "clips" / f"{item.history_id}.npz" for item in sets[name]})

    policy = load_policy(run_cfg, device=args.device, model_path=args.model_path)
    identity = {"model": run_cfg["model"]["revision"], **{k: run_cfg["policy"][k] for k in ("frames", "frame_size", "shown_fps")}}
    shape = (run_cfg["cache"]["tokens_per_clip"], policy.model.config.text_config.hidden_size)
    dtype = policy.model.dtype
    cache_dir = args.cache_dir or out.parent / f"{out.name}_video_cache"
    index = usable_cache(cache_dir, list(clip_paths), identity, [len(clip_paths), *shape], str(dtype).removeprefix("torch."))
    if index is None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        free_gib = shutil.disk_usage(cache_dir).free / 2**30
        if free_gib < run_cfg["cache"]["min_free_gib"]:
            raise OSError(f"Only {free_gib:.1f} GiB free for the visual tokens; {run_cfg['cache']['min_free_gib']} needed.")
        tick = time.perf_counter()
        index = build_video_cache(
            lambda paths: policy.encode_clips([np.load(path)["frames"] for path in paths]), clip_paths, cache_dir,
            identity, batch_size=run_cfg["cache"]["encode_batch_size"], shape=shape, dtype=dtype,
        )  # fmt: skip
        print(f"[b3-pilot] encoded {len(clip_paths)} clips in {time.perf_counter() - tick:.0f} s", flush=True)
    videos = VideoCache(cache_dir, policy.device)

    text_before = policy.text_logits()
    lora_before = [p.detach().clone() for p in policy.lora_parameters()]
    optimizer, scheduler = build_optimizer(policy, training)
    scale, grid = run_cfg["policy"]["offset_scale_mm"], action_offsets_mm(cfg)
    run_identity = {
        "config_sha256": sha256_file(args.config),
        "src_tar_sha256": os.environ.get("B3_SRC_TAR_SHA256"),
        "model": run_cfg["model"]["revision"],
        "question_stream_sha256": digest,
        "video_cache": index["digest"],
    }

    def outputs(name: str) -> dict[str, np.ndarray]:
        """The outputs of `requests[name]` in the current state, which must be the state saved after its update."""
        request = requests[name]
        state = read_json(out / "states.json", {}).get(str(request.update))
        if state is None or trainable_digest(policy) != state:
            raise RuntimeError(f"{name}: the policy is not in its state after update {request.update}.")
        path = out / f"outputs_{name}.npz"
        if path.exists():
            saved = load_outputs(path)
            same_tokens = str(saved.get("cache_tokens_sha256")) == index["tokens_sha256"] or name not in PAIRED_OUTPUTS
            if not output_errors(request, saved, state, grid) and same_tokens:
                return saved
        tick = time.perf_counter()
        found = predict(
            policy, videos, list(request.texts), list(request.video_ids), batch_size=1, offset_scale_mm=scale,
            class_offsets_mm=grid, return_hidden=request.hidden, prompt=request.prompt,
        )  # fmt: skip
        found.update(
            update=np.array(request.update), state_sha256=np.array(state), fingerprint=np.array(request.fingerprint(state)),
            cache_tokens_sha256=np.array(index["tokens_sha256"]),
        )  # fmt: skip
        temporary = out / f".outputs_{name}.tmp.npz"
        np.savez_compressed(temporary, **found)
        temporary.replace(path)
        print(f"[b3-pilot] {name}: {len(request.texts)} questions in {time.perf_counter() - tick:.0f} s", flush=True)
        policy.train_mode()
        return found

    def curve(number: int) -> None:
        for name in curve_set_names(run_cfg, number):
            outputs(f"curve_{number}_{name}")
        point = curve_point(run_cfg, cfg, sets, out, number)
        points = [p for p in read_json(out / "curve.json", []) if p["update"] != number]
        write_json(out / "curve.json", sorted([*points, point], key=lambda p: p["update"]))
        primary = evaluation["primary_action_output"]
        print(f"[b3-pilot] curve {number}: val {point['val_relation'][primary]['success']:.3f}, "
              f"train {point['train'][primary]['success']:.3f}", flush=True)  # fmt: skip

    # --- Continue from a checkpoint, if there is one, and forget everything after it.
    start, attempts = 1, read_json(out / "attempts.json", [])
    found = find_checkpoint(out / "checkpoints")
    if found is not None:
        meta = load_training_state(found[0], policy, optimizer, scheduler)
        mismatches = resume_mismatches(meta["identity"], run_identity)
        if trainable_digest(policy) != meta["trainable_sha256"]:
            mismatches.append("the loaded trainable state differs from the one saved")
        if mismatches:
            raise ValueError(f"The checkpoint belongs to another run: {mismatches}")
        start = meta["update"] + 1
        forget_after(out, run_cfg, meta["update"])
        register_restored_state(out, meta["update"], meta["trainable_sha256"])
        print(f"[b3-pilot] continuing after update {meta['update']}", flush=True)
        if meta["update"] in evaluation["curve_updates"] and meta["update"] != total:
            curve(meta["update"])  # It may have stopped between the checkpoint and its curve point.
    elif (out / "updates.jsonl").exists() or (out / "states.json").exists():
        raise RuntimeError("This folder holds an earlier run without a checkpoint; start in an empty folder.")
    attempts.append({"started_after_update": start - 1, "video_cache_tokens_sha256": index["tokens_sha256"]})
    write_json(out / "attempts.json", attempts)
    setup_seconds = time.perf_counter() - started
    mirror()

    policy.train_mode()
    watch = run_cfg["motor_token_watch"]
    warned: set[str] = set()
    for number in range(start, total + 1):
        tick = time.perf_counter()
        stats = run_update(policy, update_decisions(stream, number), videos, training, optimizer, scheduler, offset_scale_mm=scale)
        stats = {"update": number, **stats, "lr_next_update": scheduler.get_last_lr(), "seconds": time.perf_counter() - tick}
        with (out / "updates.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(stats) + "\n")
        if number == start and args.device == "cuda" and any(LINEAR_ATTENTION_FALLBACK in m for m in fallbacks.messages):
            raise RuntimeError("flash-linear-attention is not used; the PyTorch reference cannot train this model.")
        for level in ("warning", "review"):
            if stats["motor_token_rms_over_text"] > watch[level] and level not in warned:
                warned.add(level)
                print(f"[b3-pilot] motor token RMS {stats['motor_token_rms_over_text']:.3f} above the {level} limit", flush=True)
        if number % training["log_every"] == 0 or number == start:
            print(f"[b3-pilot] update {number}: loss {stats['loss_total']:.3f} (classes {stats['loss_action']:.3f}), "
                  f"rms {stats['motor_token_rms_over_text']:.3f}, {stats['seconds']:.1f} s", flush=True)  # fmt: skip
        if number % every == 0:
            state = trainable_digest(policy)
            meta = {"update": number, "identity": run_identity, "trainable_sha256": state, "runtime": runtime()}
            write_checkpoint(out / "checkpoints", number, lambda folder, meta=meta: save_training_state(folder, policy, optimizer, scheduler, meta))
            write_json(out / "states.json", {**read_json(out / "states.json", {}), str(number): state})
            if number in evaluation["curve_updates"] and number != total:
                curve(number)
            mirror()
        if number == args.stop_after_update:  # Only for a rehearsal of a resumed run.
            print(f"[b3-pilot] stopped after update {number}, as asked", flush=True)
            return

    # --- The final evaluation, after the checkpoint of the last update.
    for name in ("official", "no_instruction"):
        outputs(name)
        mirror()
    curve(total)
    mirror()
    for name in ("phrasing_P1", "phrasing_P3"):
        outputs(name)
        mirror()

    report, records = build_report(run_cfg, cfg, scenes, out)
    for name, rows in record_files(records).items():
        write_jsonl(out / name, rows)
    updates = read_jsonl(out / "updates.jsonl")
    text_change = float((policy.text_logits() - text_before).abs().max())
    checks = {  # Exactly EXPECTED_CHECKS.
        "every_official_question_scored": not count_errors(run_cfg, report["outputs"][report["primary_action_output"]]["official"]),
        "every_update_logged_once": [u["update"] for u in updates] == list(range(1, total + 1)),
        "checkpoint_of_last_update": (find_checkpoint(out / "checkpoints") or (None, {}))[1].get("update") == total,
        "registered_questions": digest == run_cfg["expected_question_stream_sha256"],
        "lora_is_trained": any(not torch.equal(a, b) for a, b in zip(lora_before, policy.lora_parameters(), strict=True)),
        "language_model_weights_unchanged": policy.frozen_weights_unchanged(),
        "language_model_answers_unchanged": text_change == 0.0,
    }
    report.update(
        valid=all(checks.values()),
        invalid_reasons=[name for name, ok in checks.items() if not ok],
        checks=checks,
        passed=all(checks.values()) and report["passed"],
        review_decision=run_cfg["review_decision"],
        attempts=read_json(out / "attempts.json", []),
        cache_tokens_sha256={name: str(load_outputs(out / f"outputs_{name}.npz")["cache_tokens_sha256"]) for name in FINAL_OUTPUTS},
        curve=read_json(out / "curve.json", []),
        motor_token_rms=rms_watch(updates, watch["warning"], watch["review"]),
        clipped_updates=sum(u["clipped"] for u in updates),
        median_update_seconds=float(np.median([u["seconds"] for u in updates])),
        setup_seconds=setup_seconds,
        runtime=runtime(),
        identity=run_identity,
        max_text_logit_change=text_change,
        fallback_warnings=sorted(set(fallbacks.messages)),
        **read_peak_gpu_memory_gb(),
        versions=library_versions(),
    )
    write_json(out / "report.json", report)
    mirror()
    primary = report["outputs"][report["primary_action_output"]]["pilot"]
    print(f"[b3-pilot] valid={report['valid']} passed={report['passed']} criteria="
          f"{json.dumps({k: v['passed'] for k, v in primary['criteria'].items()})}", flush=True)  # fmt: skip
    if not report["valid"]:
        raise SystemExit(f"Invalid run: {report['invalid_reasons']}")


# --- Verification ------------------------------------------------------------------------------------------------------


def verification_errors(run_cfg: dict[str, Any], cfg: dict[str, Any], scenes: dict[str, Any], out: Path) -> list[str]:
    """Everything that makes a finished run invalid. Empty for a valid run, whether or not it passed the criteria."""
    total, grid = run_cfg["training"]["total_updates"], action_offsets_mm(cfg)
    sets = evaluation_sets(run_cfg, scenes)
    states = read_json(out / "states.json", {})
    errors = []
    found = find_checkpoint(out / "checkpoints")  # Also checks the hash of every file.
    if found is None or found[1]["update"] != total:
        errors.append("There is no checkpoint of the last update.")
    elif json.loads((found[0] / "meta.json").read_text(encoding="utf-8"))["trainable_sha256"] != states.get(str(total)):
        errors.append("The state of the last checkpoint is not the state of the final evaluation.")
    for request in evaluation_requests(run_cfg, cfg, sets).values():
        path = out / f"outputs_{request.name}.npz"
        if not path.exists():
            errors.append(f"{request.name}: missing.")
            continue
        errors += output_errors(request, load_outputs(path), states.get(str(request.update)), grid)
    if errors:
        return errors  # The report cannot be computed from broken outputs.

    saved = read_json(out / "report.json", None)
    if saved is None:
        return ["There is no report."]
    checks = saved.get("checks", {})
    if (
        not saved.get("valid")
        or sorted(checks) != sorted(EXPECTED_CHECKS)
        or not all(value is True for value in checks.values())
        or saved.get("invalid_reasons") != []
        or saved.get("max_text_logit_change") != 0.0
    ):
        errors.append(f"The run itself is invalid: checks {checks}, reasons {saved.get('invalid_reasons')}.")
    tokens = {name: str(load_outputs(out / f"outputs_{name}.npz").get("cache_tokens_sha256")) for name in PAIRED_OUTPUTS}
    if len(set(tokens.values())) != 1:
        errors.append(f"The official outputs and the control without instruction used different visual tokens: {tokens}.")
    report, records = build_report(run_cfg, cfg, scenes, out)
    primary = run_cfg["evaluation"]["primary_action_output"]

    def same(a: Any, b: Any) -> bool:
        return json.loads(json.dumps(a)) == json.loads(json.dumps(b))

    if saved["primary_action_output"] != primary:
        errors.append(f"The report decides on {saved['primary_action_output']}, the config on {primary}.")
    for key in ("outputs", "phrasings", "naming"):
        if not same(saved[key], report[key]):
            errors.append(f"'{key}' does not follow from the saved outputs.")
    if saved["passed"] != (saved["valid"] and report["outputs"][primary]["pilot"]["passed"]):
        errors.append("'passed' is not the decision of the primary output of a valid run.")
    curve = [curve_point(run_cfg, cfg, sets, out, update) for update in run_cfg["evaluation"]["curve_updates"]]
    if not same(read_json(out / "curve.json", []), curve) or not same(saved["curve"], curve):
        errors.append("The learning curve does not follow from the saved outputs, or a point is missing.")
    for name, rows in record_files(records).items():
        if not (out / name).exists() or not same(read_jsonl(out / name), rows):
            errors.append(f"{name} does not follow from the saved outputs.")
    if [row["update"] for row in read_jsonl(out / "updates.jsonl")] != list(range(1, total + 1)):
        errors.append("updates.jsonl does not hold every update exactly once.")
    return errors


def verify(args: argparse.Namespace) -> None:
    """Exit code 1 for an invalid run. A valid run that does not pass the criteria is a scientific result: exit code 0."""
    run_cfg, cfg = load_run_config(args.config)
    scenes = {split: load_labels(run_cfg, cfg, split) for split in ("train", "val")}
    errors = verification_errors(run_cfg, cfg, scenes, args.out_dir)
    saved = read_json(args.out_dir / "report.json", {})
    result = {"valid": not errors, "errors": errors, "passed": bool(saved.get("passed")) and not errors}
    write_json(args.out_dir / "verification.json", result)
    print(f"[b3-pilot] verification: {json.dumps(result)}", flush=True)
    if errors:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("train", "verify"))
    ap.add_argument("--config", type=Path, default=Path("configs/gate_b3_4_pilot.yaml"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/b3/qwen35/b3_4_pilot"))
    ap.add_argument("--mirror-dir", type=Path, help="copy the results and the latest checkpoint here while it runs (Drive)")
    ap.add_argument("--cache-dir", type=Path, help="the visual tokens; by default next to --out-dir, never inside it")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model-path", help="a local copy of a Qwen3.5 model, only for a rehearsal")
    ap.add_argument("--rehearsal-train-scenes", type=int, help="train on the first scenes only, only for a rehearsal")
    ap.add_argument("--stop-after-update", type=int, help="stop after this update, only to rehearse a resumed run")
    args = ap.parse_args()
    train(args) if args.command == "train" else verify(args)


if __name__ == "__main__":
    main()
