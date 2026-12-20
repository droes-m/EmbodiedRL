#!/usr/bin/env python3
"""B3.4-2B-R, step 2 (Astra's review of 18 December 2026): read out the trained pilot policy, for offline motor decoders.

`extract` loads the trainable state of one checkpoint of the pilot and asks every question once, one at a time, as the
pilot evaluated:
- `train`: every distinct (clip, instruction) of the pilot's 1,500 updates, in the order they first came;
- `official`: the 4,800 official validation questions, again, so that both sets come from the same code.

Per question it keeps the outputs of the pilot (49 logits, the regression push, the three name log probabilities) and
the hidden states at two places: the last question token (where the language head names the zone) and the motor token.
Those come from the last layer (after the final norm, as the motor head reads them) and from the input of every layer in
`extract.layers`. Per clip it keeps the last layer at its visual tokens. The video comes before the instruction and the
model reads left to right, so those do not depend on the question: they are taken from the first question of the clip.

The files go to shards of `extract.clips_per_shard` clips, in their own folder next to `--out-dir` (about 12 GB in all),
each written in one step and copied to `--mirror-dir/shards` with a hash check as soon as it is complete. A shard that is
already there and belongs to these questions and this state is not made again.

`verify` checks every shard against `extract.json` and the question lists without the model, and fails on any error.

The official outputs must be those of the pilot run itself, up to the noise of the GPU (`extract.against_pilot`): a wrong
checkpoint or a wrong readout shows there first. The pilot's logits are nearly flat (its two best classes lie a median
0.046 apart), so near ties may flip; where its best class clearly leads, the class must be the same.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import yaml

from embodied_rl.b3.checkpoints import find_checkpoint
from embodied_rl.b3.dataset import dataset_dir, read_jsonl, winning_actions
from embodied_rl.b3.features import sha256_file
from embodied_rl.b3.qwen35_pilot import VideoCache, build_video_cache, question_stream, stream_digest, update_decisions, usable_cache
from embodied_rl.b3.qwen35_train import instruction_of, load_policy, restore_state, trainable_digest
from embodied_rl.b3.scenes import action_offsets_mm
from embodied_rl.b3.scores import regression_target_mm
from embodied_rl.b3.train import library_versions, load_labels, load_run_config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b3_4_pilot import evaluation_sets, load_outputs, write_json, write_jsonl  # noqa: E402
from gate_b3_qwen35 import check_transformers_version  # noqa: E402

SETS = ("train", "official")
POSITIONS = ("name", "motor")  # The last question token and the motor token.
QUESTION_ARRAYS = ("offsets", "class_pushes", "logits", "name_log_probs")
SOURCE_FILES = ("states.json", "outputs_official.npz")  # Besides the checkpoint, from the pilot run.


# --- The questions -----------------------------------------------------------------------------------------------------


def question_sets(pilot_cfg: dict[str, Any], cfg: dict[str, Any], scenes: dict[str, Any], train_scenes: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Every question to ask, with what an offline decoder needs to learn and score it.

    `train` holds each (clip, instruction) of the pilot's updates once, in the order of their first update; `official`
    the official validation questions in their own order. `wins` are the 49 winning pushes, `target_mm` the push that
    the regression output learned (or would learn).
    """
    total = pilot_cfg["training"]["total_updates"]
    stream = question_stream(pilot_cfg, cfg, train_scenes)
    digest = stream_digest(stream, total)
    if digest != pilot_cfg["expected_question_stream_sha256"]:
        raise ValueError(f"The questions per update differ from those of the pilot: {digest}.")
    train, seen = [], set()
    for number in range(1, total + 1):
        for d in update_decisions(stream, number):
            if (d.history_id, d.instruction) in seen:
                continue
            seen.add((d.history_id, d.instruction))
            train.append({
                "history_id": d.history_id, "text": d.instruction, "scene_id": d.root_id, "motion": d.variant_dir,
                "kind": d.kind, "answer": d.goal_idx, "template_idx": d.template_idx, "first_update": number,
                "wins": [bool(w) for w in d.action_success], "target_mm": d.offset_target_mm,
            })  # fmt: skip
    official = [
        {
            "history_id": item.history_id, "text": instruction_of(cfg, item), "scene_id": item.scene["scene_id"],
            "motion": item.motion, "kind": item.question["kind"], "answer": item.question["answer"],
            "color": item.question.get("color"), "direction": item.question.get("direction"),
            "held_out": item.question.get("held_out"),
            "wins": winning_actions(cfg, item.scene, item.motion, item.question["answer"]).tolist(),
            "target_mm": regression_target_mm(cfg, item.scene, item.motion, item.question["answer"]),
        }
        for item in evaluation_sets(pilot_cfg, scenes)["official"]
    ]
    return {"train": train, "official": official}


def shard_plan(rows: list[dict[str, Any]], clips_per_shard: int) -> list[list[int]]:
    """The row numbers of every shard: whole clips, in the order they first come, `clips_per_shard` clips at a time."""
    by_clip: dict[str, list[int]] = defaultdict(list)
    for number, row in enumerate(rows):
        by_clip[row["history_id"]].append(number)
    clips = list(by_clip)
    return [
        [number for clip in clips[start : start + clips_per_shard] for number in by_clip[clip]]
        for start in range(0, len(clips), clips_per_shard)
    ]


def shard_name(set_name: str, number: int) -> str:
    return f"{set_name}_{number:04d}.npz"


def shard_fingerprint(set_name: str, rows: list[dict[str, Any]], numbers: list[int], layers: list[int], state_sha256: str) -> str:
    what = [set_name, numbers, [[rows[n]["history_id"], rows[n]["text"]] for n in numbers], layers, state_sha256]
    return sha256(json.dumps(what).encode()).hexdigest()


# --- Reading the model out -----------------------------------------------------------------------------------------------


@contextmanager
def recorded_layers(policy: Any, layers: list[int]):
    """Hooks that keep the input of every layer in `layers` and the output of the final norm of the last forward."""
    language = policy.model.model.language_model
    found: dict[str, Any] = {}

    def keep(name: str):
        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            found[name] = (output[0] if isinstance(output, tuple) else output).detach()

        return hook

    handles = [language.layers[k - 1].register_forward_hook(keep(f"L{k}")) for k in layers]
    handles.append(language.norm.register_forward_hook(keep("last")))
    try:
        yield found
    finally:
        for handle in handles:
            handle.remove()


def ask(policy: Any, found: dict[str, Any], video: Any, text: str, layers: list[int], scale: float, tokens_per_clip: int) -> dict[str, Any]:
    """One question, one forward: the outputs, the hidden states at both places, and the visual tokens of the last layer."""
    import torch

    output = policy.forward(video[None], [text], return_hidden=True)
    tokens = policy._tokens(text)
    motor = len(tokens["input_ids"]) - 1
    if not torch.equal(found["last"][0, motor], output.hidden_motor[0]):
        raise RuntimeError("The recorded last layer is not what the motor head read.")
    visual = torch.nonzero(tokens["mm_token_type_ids"] != 0).flatten()
    if len(visual) != tokens_per_clip:
        raise RuntimeError(f"{len(visual)} visual positions, expected {tokens_per_clip}.")
    places = torch.tensor([motor - 1, motor])
    result = {
        "offsets": float(output.offset_norm.float()[0]) * scale,
        "logits": output.logits.float()[0].cpu().numpy(),
        "name_log_probs": output.name_log_probs.float()[0].cpu().numpy(),
        "visual": found["last"][0, visual.to(found["last"].device)],
    }
    for layer in ["last", *(f"L{k}" for k in layers)]:
        hidden = found[layer][0, places.to(found[layer].device)].float().cpu().numpy().astype(np.float16)
        for position, values in zip(POSITIONS, hidden, strict=True):
            result[f"{position}_{layer}"] = values
    return result


def make_shard(policy: Any, videos: Any, rows: list[dict[str, Any]], numbers: list[int], layers: list[int], run_cfg: dict[str, Any], grid: tuple[int, ...]) -> dict[str, np.ndarray]:
    import torch

    scale, tokens_per_clip = run_cfg["policy"]["offset_scale_mm"], run_cfg["cache"]["tokens_per_clip"]
    columns: dict[str, list[Any]] = defaultdict(list)
    clip_ids, clip_tokens, first_visual, visual_difference = [], [], {}, 0.0
    policy.eval_mode()
    with torch.inference_mode(), recorded_layers(policy, layers) as found:
        for number in numbers:
            row = rows[number]
            answer = ask(policy, found, videos[row["history_id"]], row["text"], layers, scale, tokens_per_clip)
            visual = answer.pop("visual")
            if row["history_id"] not in first_visual:  # The first question of the clip gives its visual tokens.
                first_visual[row["history_id"]] = visual
                clip_ids.append(row["history_id"])
                clip_tokens.append(visual.float().cpu().numpy().astype(np.float16))
            else:  # The others must give the same: the instruction comes after the video.
                difference = float((visual.float() - first_visual[row["history_id"]].float()).abs().max())
                visual_difference = max(visual_difference, difference)
            for name, value in answer.items():
                columns[name].append(value)
    shard = {name: np.stack(values) if np.ndim(values[0]) else np.array(values) for name, values in columns.items()}
    shard["class_pushes"] = np.array(grid, dtype=float)[shard["logits"].argmax(axis=1)]
    shard.update(
        rows=np.array(numbers), clip_ids=np.array(clip_ids), clip_tokens=np.stack(clip_tokens),
        visual_max_difference=np.array(visual_difference),
    )  # fmt: skip
    for name in ("offsets", "logits", "name_log_probs"):
        if not np.isfinite(shard[name]).all():
            raise ValueError(f"Rows {numbers[0]}..: {name} is not finite.")
    return shard


# --- Checks, also used by `verify` -----------------------------------------------------------------------------------------


def shard_errors(name: str, shard: dict[str, np.ndarray], rows: list[dict[str, Any]], numbers: list[int], fingerprint: str, layers: list[int], hidden_size: int, tokens_per_clip: int, grid: tuple[int, ...]) -> list[str]:
    """Everything one saved shard must satisfy."""
    n, errors = len(numbers), []
    clips = list(dict.fromkeys(rows[k]["history_id"] for k in numbers))
    shapes = {
        "offsets": (n,), "class_pushes": (n,), "logits": (n, len(grid)), "name_log_probs": (n, 3), "rows": (n,),
        "clip_ids": (len(clips),), "clip_tokens": (len(clips), tokens_per_clip, hidden_size),
        **{f"{p}_{layer}": (n, hidden_size) for p in POSITIONS for layer in ["last", *(f"L{k}" for k in layers)]},
    }  # fmt: skip
    for key, shape in shapes.items():
        if key not in shard or shard[key].shape != shape:
            errors.append(f"{name}: {key} has shape {shard[key].shape if key in shard else None}, expected {shape}.")
        elif shard[key].dtype.kind == "f" and not np.isfinite(shard[key]).all():
            errors.append(f"{name}: {key} is not finite.")
    if errors:
        return errors
    if shard["rows"].tolist() != numbers or shard["clip_ids"].tolist() != clips:
        errors.append(f"{name}: holds other questions or clips than planned.")
    if not np.array_equal(shard["class_pushes"], np.array(grid, dtype=float)[shard["logits"].argmax(axis=1)]):
        errors.append(f"{name}: the class pushes are not the most likely classes of its logits.")
    if str(shard.get("fingerprint")) != fingerprint:
        errors.append(f"{name}: the fingerprint does not match its questions, layers and state.")
    return errors


def agreement(saved: dict[str, np.ndarray], again: dict[str, np.ndarray], wins: np.ndarray, margin: float) -> dict[str, float]:
    """How well the official outputs read out now (in question order) agree with those of the pilot run. `wins` are the
    winning classes of every question; `margin` is how far the pilot's best class must lead to count as clear."""
    rows, before, now = np.arange(len(wins)), saved["logits"].argmax(1), again["logits"].argmax(1)
    best_two = np.sort(saved["logits"], axis=1)[:, -2:]
    clear = best_two[:, 1] - best_two[:, 0] > margin
    return {
        "class_agreement": float((before == now).mean()),
        "clear_share": float(clear.mean()),
        # None without any clear choice (only in a rehearsal with a tiny model: 47% of the pilot's choices are clear).
        "clear_class_agreement": float((before[clear] == now[clear]).mean()) if clear.any() else None,
        "name_agreement": float((saved["name_log_probs"].argmax(1) == again["name_log_probs"].argmax(1)).mean()),
        "success_pilot": float(wins[rows, before].mean()),
        "success_now": float(wins[rows, now].mean()),
        "mean_logit_difference": float(np.abs(saved["logits"] - again["logits"]).mean()),
        "max_logit_difference": float(np.abs(saved["logits"] - again["logits"]).max()),
        "max_motor_hidden_difference": float(np.abs(saved["hidden_motor"].astype(np.float32) - again["motor_last"].astype(np.float32)).max()),
    }


def against_pilot_failures(check: dict[str, float], limits: dict[str, float]) -> list[str]:
    """What makes the official outputs read out now not those of the pilot. Empty when they are."""
    failures = []
    if check["name_agreement"] < limits["min_name_agreement"]:
        failures.append(f"name agreement {check['name_agreement']:.4f} < {limits['min_name_agreement']}")
    if check["clear_class_agreement"] is not None and check["clear_class_agreement"] < limits["min_clear_class_agreement"]:
        failures.append(f"class agreement where the pilot was clear {check['clear_class_agreement']:.4f} < {limits['min_clear_class_agreement']}")
    if abs(check["success_now"] - check["success_pilot"]) > limits["max_success_difference"]:
        failures.append(f"push success {check['success_now']:.4f} against {check['success_pilot']:.4f} in the pilot")
    if check["mean_logit_difference"] > limits["max_mean_logit_difference"]:
        failures.append(f"mean logit difference {check['mean_logit_difference']:.4f} > {limits['max_mean_logit_difference']}")
    return failures


# --- Files -------------------------------------------------------------------------------------------------------------------


def save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def copy_verified(path: Path, target: Path) -> None:
    """Copy unless the target already has the same bytes; a copy is checked against its hash before it gets its name."""
    expected = sha256_file(path)
    if target.exists() and target.stat().st_size == path.stat().st_size and sha256_file(target) == expected:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    shutil.copyfile(path, temporary)
    if sha256_file(temporary) != expected:
        temporary.unlink()
        raise OSError(f"The copy of {path.name} differs from the original.")
    temporary.replace(target)


def load_extract_config(path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The extraction config, and the run config and dataset config of the pilot it reads out."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    pilot_cfg, cfg = load_run_config(Path(config["pilot_config"]))
    for key in ("expected_dataset_hash", "model"):
        if config[key] != pilot_cfg[key]:
            raise ValueError(f"{key} differs from the pilot's config.")
    return config, pilot_cfg, cfg


def shard_dir_of(args: argparse.Namespace) -> Path:
    return args.shard_dir or args.out_dir.parent / f"{args.out_dir.name}_shards"


# --- extract -------------------------------------------------------------------------------------------------------------------


def extract(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    config, pilot_cfg, cfg = load_extract_config(args.config)
    check_transformers_version(pilot_cfg)
    spec, out, shards_dir = config["extract"], args.out_dir, shard_dir_of(args)
    out.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)

    # The checkpoint and the official outputs of the pilot, copied with a hash check.
    source = out / "source"
    for name in SOURCE_FILES:
        copy_verified(args.source_dir / name, source / name)
    latest = json.loads((args.source_dir / "checkpoints/latest.json").read_text(encoding="utf-8"))
    if latest["update"] != spec["source_update"]:
        raise ValueError(f"The latest checkpoint of the pilot is of update {latest['update']}, not {spec['source_update']}.")
    for name in latest["files"]:
        copy_verified(args.source_dir / "checkpoints" / latest["generation"] / name, source / "checkpoints" / latest["generation"] / name)
    copy_verified(args.source_dir / "checkpoints/latest.json", source / "checkpoints/latest.json")  # Last: names a complete folder.
    folder, _ = find_checkpoint(source / "checkpoints")  # Checks every file against latest.json.
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    states = json.loads((source / "states.json").read_text(encoding="utf-8"))
    expected = spec["expected_trainable_sha256"]
    if meta["trainable_sha256"] != expected or states.get(str(spec["source_update"])) != expected:
        raise ValueError("The checkpoint is not the registered state of the pilot.")

    scenes = {split: load_labels(pilot_cfg, cfg, split) for split in ("train", "val")}
    train_scenes = scenes["train"] if args.rehearsal_train_scenes is None else scenes["train"][: args.rehearsal_train_scenes]
    rows = question_sets(pilot_cfg, cfg, scenes, train_scenes)
    for name in SETS:
        write_jsonl(out / f"questions_{name}.jsonl", rows[name])

    import torch

    policy = load_policy(pilot_cfg, device=args.device, model_path=args.model_path)
    state = torch.load(folder / "state.pt", weights_only=False, map_location="cpu")
    restore_state(policy, state["trainable"])
    if trainable_digest(policy) != expected:
        raise ValueError("The loaded trainable state differs from the registered one.")
    layers = spec["layers"]
    if not all(1 <= k < len(policy.model.model.language_model.layers) for k in layers):
        raise ValueError(f"Layers {layers} do not exist in this model.")

    splits = {"train": dataset_dir(cfg) / "splits/train", "official": dataset_dir(cfg) / "splits/val"}
    clip_paths = {row["history_id"]: splits[name] / "clips" / f"{row['history_id']}.npz" for name in SETS for row in rows[name]}
    identity = {"model": pilot_cfg["model"]["revision"], **{k: pilot_cfg["policy"][k] for k in ("frames", "frame_size", "shown_fps")}}
    hidden_size = policy.model.config.text_config.hidden_size
    shape = (pilot_cfg["cache"]["tokens_per_clip"], hidden_size)
    dtype = policy.model.dtype
    cache_dir = args.cache_dir or out.parent / f"{out.name}_video_cache"
    index = usable_cache(cache_dir, list(clip_paths), identity, [len(clip_paths), *shape], str(dtype).removeprefix("torch."))
    if index is None:
        free_gib = shutil.disk_usage(shards_dir).free / 2**30
        if free_gib < config["cache"]["min_free_gib"]:
            raise OSError(f"Only {free_gib:.1f} GiB free for the visual tokens and the shards; {config['cache']['min_free_gib']} needed.")
        tick = time.perf_counter()
        index = build_video_cache(
            lambda paths: policy.encode_clips([np.load(path)["frames"] for path in paths]), clip_paths, cache_dir,
            identity, batch_size=pilot_cfg["cache"]["encode_batch_size"], shape=shape, dtype=dtype,
        )  # fmt: skip
        print(f"[b3-extract] encoded {len(clip_paths)} clips in {time.perf_counter() - tick:.0f} s", flush=True)
    videos = VideoCache(cache_dir, policy.device)

    grid = action_offsets_mm(cfg)
    plan = {name: shard_plan(rows[name], spec["clips_per_shard"]) for name in SETS}
    hashes: dict[str, str] = {}
    timings: dict[str, tuple[float, int]] = {}  # Seconds and questions of every shard made in this attempt.
    for name in ("official", "train"):  # The check against the pilot comes first.
        for number, numbers in enumerate(plan[name]):
            file = shard_name(name, number)
            path, fingerprint = shards_dir / file, shard_fingerprint(name, rows[name], numbers, layers, expected)
            sizes = (pilot_cfg["cache"]["tokens_per_clip"], grid)
            if not (path.exists() and not shard_errors(file, load_outputs(path), rows[name], numbers, fingerprint, layers, hidden_size, *sizes)):
                tick = time.perf_counter()
                shard = make_shard(policy, videos, rows[name], numbers, layers, pilot_cfg, grid)
                save_npz(path, {**shard, "fingerprint": np.array(fingerprint), "state_sha256": np.array(expected)})
                timings[file] = (time.perf_counter() - tick, len(numbers))
                print(f"[b3-extract] {file}: {len(numbers)} questions in {timings[file][0]:.0f} s", flush=True)
            hashes[file] = sha256_file(path)
            if args.mirror_dir is not None:
                copy_verified(path, args.mirror_dir / "shards" / file)
        if name == "official":
            parts = [load_outputs(shards_dir / shard_name(name, i)) for i in range(len(plan[name]))]
            order = np.argsort(np.concatenate([part["rows"] for part in parts]))
            again = {k: np.concatenate([part[k] for part in parts])[order] for k in ("logits", "name_log_probs", "motor_last")}
            wins = np.array([row["wins"] for row in rows[name]], dtype=bool)
            limits = spec["against_pilot"]
            check = agreement(load_outputs(source / "outputs_official.npz"), again, wins, limits["margin"])
            print(f"[b3-extract] official against the pilot: {json.dumps(check)}", flush=True)
            failures = against_pilot_failures(check, limits)
            if failures:
                raise SystemExit(f"The official outputs differ from the pilot's: {failures}")

    pilot_outputs = load_outputs(source / "outputs_official.npz")
    report = {
        "valid": True,
        "identity": {
            "config_sha256": sha256_file(args.config),
            "pilot_config_sha256": sha256_file(Path(config["pilot_config"])),
            "src_tar_sha256": os.environ.get("B3_SRC_TAR_SHA256"),
            "source_generation": latest["generation"],
            "trainable_sha256": expected,
            "question_stream_sha256": pilot_cfg["expected_question_stream_sha256"],
            "video_cache": index["digest"],
            "cache_tokens_sha256": index["tokens_sha256"],
            "pilot_cache_tokens_sha256": str(pilot_outputs["cache_tokens_sha256"]),
        },
        "layers": layers,
        "positions": list(POSITIONS),
        "hidden_size": hidden_size,
        "sets": {name: {"questions": len(rows[name]), "clips": len({r["history_id"] for r in rows[name]}), "shards": len(plan[name])} for name in SETS},
        "shards": hashes,
        "official_against_pilot": check,
        # How far the visual tokens of later questions about a clip lay from those of its first question.
        "visual_max_difference": max(float(load_outputs(shards_dir / f)["visual_max_difference"]) for f in hashes),
        "seconds": time.perf_counter() - started,
        "seconds_per_question": sum(t for t, _ in timings.values()) / max(sum(n for _, n in timings.values()), 1),
        "versions": library_versions(),
    }
    write_json(out / "extract.json", report)
    if args.mirror_dir is not None:
        for path in sorted(p for p in out.rglob("*") if p.is_file() and not p.name.startswith(".")):
            copy_verified(path, args.mirror_dir / path.relative_to(out))
    print(f"[b3-extract] done: {json.dumps(report['sets'])} in {report['seconds']:.0f} s", flush=True)


# --- verify --------------------------------------------------------------------------------------------------------------------


def verification_errors(config: dict[str, Any], pilot_cfg: dict[str, Any], cfg: dict[str, Any], out: Path, shards_dir: Path) -> list[str]:
    """Everything that makes an extraction unusable. Empty when every shard is complete and belongs to its questions."""
    report = json.loads((out / "extract.json").read_text(encoding="utf-8")) if (out / "extract.json").exists() else None
    if report is None or not report.get("valid"):
        return ["There is no valid extract.json."]
    spec, grid, errors = config["extract"], action_offsets_mm(cfg), []
    if report["layers"] != spec["layers"] or report["identity"]["trainable_sha256"] != spec["expected_trainable_sha256"]:
        errors.append("extract.json names other layers or another state than the config.")
    failures = against_pilot_failures(report["official_against_pilot"], spec["against_pilot"])
    if failures:
        errors.append(f"The official outputs do not agree with the pilot's: {failures}")
    expected_files = set()
    for name in SETS:
        rows = read_jsonl(out / f"questions_{name}.jsonl")
        if report["sets"][name]["questions"] != len(rows):
            errors.append(f"{name}: {len(rows)} questions listed, {report['sets'][name]['questions']} in extract.json.")
        covered: list[int] = []
        for number, numbers in enumerate(shard_plan(rows, spec["clips_per_shard"])):
            file = shard_name(name, number)
            expected_files.add(file)
            path = shards_dir / file
            if not path.exists():
                errors.append(f"{file}: missing.")
                continue
            if sha256_file(path) != report["shards"].get(file):
                errors.append(f"{file}: its bytes differ from those in extract.json.")
                continue
            fingerprint = shard_fingerprint(name, rows, numbers, spec["layers"], spec["expected_trainable_sha256"])
            sizes = (report["hidden_size"], pilot_cfg["cache"]["tokens_per_clip"], grid)
            errors += shard_errors(file, load_outputs(path), rows, numbers, fingerprint, spec["layers"], *sizes)
            covered += numbers
        if sorted(covered) != list(range(len(rows))):
            errors.append(f"{name}: the shards do not hold every question exactly once.")
    if set(report["shards"]) != expected_files:
        errors.append("extract.json lists other shards than the plan.")
    return errors


def verify(args: argparse.Namespace) -> None:
    config, pilot_cfg, cfg = load_extract_config(args.config)
    errors = verification_errors(config, pilot_cfg, cfg, args.out_dir, shard_dir_of(args))
    result = {"valid": not errors, "errors": errors}
    write_json(args.out_dir / "extract_verification.json", result)
    print(f"[b3-extract] verification: {json.dumps(result)}", flush=True)
    if errors:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("extract", "verify"))
    ap.add_argument("--config", type=Path, default=Path("configs/gate_b3_4_extract.yaml"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/b3/qwen35/b3_4_extract"))
    ap.add_argument("--source-dir", type=Path, help="the folder of the pilot run, with checkpoints/ (on Drive)")
    ap.add_argument("--mirror-dir", type=Path, help="copy every finished shard and the results here (Drive)")
    ap.add_argument("--shard-dir", type=Path, help="the shards; by default next to --out-dir, never inside it")
    ap.add_argument("--cache-dir", type=Path, help="the frozen visual tokens; by default next to --out-dir")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model-path", help="a local copy of a Qwen3.5 model, only for a rehearsal")
    ap.add_argument("--rehearsal-train-scenes", type=int, help="the first training scenes only, as the rehearsal of the pilot")
    args = ap.parse_args()
    extract(args) if args.command == "extract" else verify(args)


if __name__ == "__main__":
    main()
