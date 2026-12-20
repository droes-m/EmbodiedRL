#!/usr/bin/env python3
"""Gate B3.3: ask the unchanged Qwen3.5 our questions (`questions`), and probe its visual tokens (`vision`)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

import numpy as np
import yaml

from embodied_rl.b3.dataset import dataset_dir, read_jsonl
from embodied_rl.b3.features import load_features, sha256_file
from embodied_rl.b3.qwen35 import (
    PHRASINGS,
    READOUTS,
    TOKEN_SETS,
    Prompt,
    _chat_text,
    answer_probabilities,
    encode_videos,
    load_clip,
    load_model,
    measure_latency,
    merged_positions,
    motion_report,
    question_items,
    question_report,
    question_text,
    reduce_merged,
    score_answers,
    video_arguments,
)
from embodied_rl.b3.questions import PLACES
from embodied_rl.b3.scenes import MOTIONS, dataset_hash, load_b3_config, zone_pixel
from embodied_rl.b3.visual_gate import (
    LIMITS,
    SAMPLE,
    failed_limits,
    score,
    select_clips,
    shares_a_cell,
    token_positions,
    train_probe,
)
from embodied_rl.b3.visual_gate import TOKEN_SETS as VJEPA_TOKEN_SETS
from kernels_b3_qwen35 import FallbackWarnings


def save_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def peak_gpu_memory_gb(device: str) -> float | None:
    import torch

    return torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None


def check_input_tokens(run_cfg: dict[str, Any], processor: Any, split_dir: Path) -> int:
    """The prompts of the reference questions must give exactly the tokens they gave on the Mac. Returns their number."""
    reference = json.loads(Path(run_cfg["model"]["reference_input_ids"]).read_text(encoding="utf-8"))
    fps = run_cfg["model"]["shown_fps"]
    for question, expected in zip(reference["questions_asked"], reference["questions"], strict=True):
        prompt = Prompt(question["text"], question["history_id"])
        clip = load_clip(split_dir, prompt.clip_id)
        found = processor(text=[_chat_text(processor, prompt)], return_tensors="pt", **video_arguments([clip], fps))
        if found["input_ids"][0].tolist() != expected["input_ids"]:
            raise RuntimeError(f"The prompt differs from the reference of the Mac: {question['text']!r}")
    return len(reference["questions"])


def run_questions(run_cfg: dict[str, Any], cfg: dict[str, Any], args: argparse.Namespace) -> None:
    split_dir = dataset_dir(cfg) / "splits/val"
    scenes = read_jsonl(split_dir / "labels.jsonl")
    items = question_items(run_cfg, scenes)
    fallbacks = FallbackWarnings()
    logging.getLogger("transformers").addHandler(fallbacks)
    # Never kernels of the Hub; flash-linear-attention when installed. Which one ran is in `fallback_warnings`.
    model, processor = load_model(run_cfg, device=args.device, path=args.model_path, use_kernels=False)
    spec, fps = run_cfg["questions"], run_cfg["model"]["shown_fps"]
    import transformers

    report: dict[str, Any] = {"model": args.model_path or run_cfg["model"], "transformers": transformers.__version__}
    if "reference_input_ids" in run_cfg["model"]:
        report["prompts_equal_to_reference"] = check_input_tokens(run_cfg, processor, split_dir)
        print(f"[b3-qwen35] the prompts of {report['prompts_equal_to_reference']} reference questions are exact", flush=True)

    def ask(prompts: list[Prompt], words: tuple[str, ...], shown_fps: float = fps) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return answer_probabilities(
            model, processor, prompts, words, split_dir=split_dir, fps=shown_fps, batch_size=spec["batch_size"]
        )

    # Per readout and phrasing. The decision uses the registered readout `first_token`.
    report |= {"phrasings": {}, "readouts": {readout: {} for readout in READOUTS}}
    for phrasing in spec.get("phrasings", PHRASINGS):  # B3.3b compares four; B3.3 asked two.
        texts = [question_text(run_cfg, cfg, item.question, phrasing) for item in items]
        seen = ask([Prompt(t, i.history_id) for t, i in zip(texts, items, strict=True)], PLACES)
        # Without the video the answer depends on the text alone, so every text is asked once.
        different = sorted(set(texts))
        unseen = ask([Prompt(text, None) for text in different], PLACES)
        rows = [{text: row for row, text in enumerate(different)}[text] for text in texts]
        records, blind = {}, {}
        for readout in READOUTS:
            records[readout] = score_answers(items, *seen[readout])
            blind[readout] = score_answers(items, unseen[readout][0][rows], unseen[readout][1][rows])
            report["readouts"][readout][phrasing] = question_report(run_cfg, cfg, records[readout], blind[readout])
        with (args.out_dir / f"answers_{phrasing}.jsonl").open("w", encoding="utf-8") as file:
            for record, unseen_record, other, text in zip(records["first_token"], blind["first_token"], records["all_forms"], texts, strict=True):
                extra = {"predicted_without_video": unseen_record["predicted"], "probabilities_all_forms": other["probabilities"], "predicted_all_forms": other["predicted"]}
                file.write(json.dumps({**record, "text": text, **extra}) + "\n")  # fmt: skip
        report["phrasings"][phrasing] = report["readouts"]["first_token"][phrasing]
        report.setdefault("all_forms_changes", {})[phrasing] = readout_changes(report["readouts"], phrasing, records)
        short = {name: round(value["mean"], 3) for name, value in report["phrasings"][phrasing]["scores"].items()}
        print(f"[b3-qwen35] {phrasing}: {json.dumps(short)}", flush=True)
        print(f"[b3-qwen35] {phrasing}, also with a space: {json.dumps(report['all_forms_changes'][phrasing])}", flush=True)
        save_json(args.out_dir / "questions.json", report)

    if "motion" in spec:
        report["motion"], prompts = ask_motion(run_cfg, items, ask, args.out_dir)
        report["latency"] = measure_latency(model, processor, prompts[0], split_dir=split_dir, fps=fps)
    report["gpu_peak_allocated_gb"] = peak_gpu_memory_gb(args.device)
    report["fallback_warnings"] = sorted(set(fallbacks.messages))
    # The decision uses the sentence that the policy hears. The direct question only helps to explain the result.
    primary = report["phrasings"][spec["primary_phrasing"]]
    report["decision"] = {"phrasing": spec["primary_phrasing"], "readout": "first_token", "passed": primary["passed"]}
    report["understands_questions"] = all(primary["passed"].values())
    report["understands_questions_all_forms"] = all(report["readouts"]["all_forms"][spec["primary_phrasing"]]["passed"].values())
    save_json(args.out_dir / "questions.json", report)
    if "motion" in report:
        both = {name: round(value["both_clips"]["mean"], 3) for name, value in report["motion"]["first_token"].items()}
        print("[b3-qwen35] motion, both clips right:", both, flush=True)
    print("[b3-qwen35] understands:", report["understands_questions"],
          "| also with a space:", report["understands_questions_all_forms"], flush=True)  # fmt: skip


def ask_motion(run_cfg: dict[str, Any], items: list[Any], ask: Any, out_dir: Path) -> tuple[dict[str, Any], list[Prompt]]:
    """Both clips of a pair end with the same picture: only the order of the frames tells the motion. Once as shown
    above, and once at the real speed, where the four time steps get almost the same time stamp."""
    spec, fps = run_cfg["questions"], run_cfg["model"]["shown_fps"]
    scene_ids = {item.scene["scene_id"]: item.scene for item in items}
    clips = [(scene, motion) for scene in scene_ids.values() for motion in MOTIONS]
    prompts = [Prompt(spec["motion"], scene["arrangements"][0]["history_ids"][motion]) for scene, motion in clips]
    result: dict[str, Any] = {readout: {} for readout in READOUTS}
    with (out_dir / "answers_motion.jsonl").open("w", encoding="utf-8") as file:
        for name, shown_fps in (("shown_fps", fps), ("real_fps", run_cfg["model"]["real_fps"])):
            answers = ask(prompts, MOTIONS, shown_fps)
            for readout, (probabilities, top) in answers.items():
                rows = [
                    {"scene_id": scene["scene_id"], "clip_id": prompt.clip_id, "motion": motion, "fps": shown_fps,
                     "readout": readout, "probabilities": p.tolist(), "predicted": MOTIONS[int(p.argmax())],
                     "success": MOTIONS[int(p.argmax())] == motion, "top_is_answer": bool(t)}
                    for (scene, motion), prompt, p, t in zip(clips, prompts, probabilities, top, strict=True)
                ]  # fmt: skip
                file.writelines(json.dumps(row) + "\n" for row in rows)
                result[readout][name] = {"fps": shown_fps, **motion_report(run_cfg, rows)}
    return result, prompts


def readout_changes(readouts: dict[str, Any], phrasing: str, records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """How many answers and decisions change when the forms with a space count too."""
    first, other = readouts["first_token"][phrasing], readouts["all_forms"][phrasing]
    return {
        "answers_changed": sum(a["predicted"] != b["predicted"] for a, b in zip(records["first_token"], records["all_forms"], strict=True)),
        "criteria_changed": [name for name in first["passed"] if first["passed"][name] != other["passed"][name]],
        "coverage": {kind: value["probability_of_the_words"] for kind, value in other["answer_coverage"].items()},
    }  # fmt: skip


def available_memory_gb() -> float | None:
    """What Linux can still give this process. None on other systems."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    fields = dict(line.split(":", 1) for line in meminfo.read_text().splitlines())
    return int(fields["MemAvailable"].split()[0]) / 1e6


def encode(
    run_cfg: dict[str, Any], clips: dict[str, list[str]], splits: Path, work_dir: Path, args: argparse.Namespace
) -> dict[str, dict[str, np.ndarray]]:
    """The tokens of all clips per split and token set, about 12 GB. They are written into files on the local disk, so
    the working memory holds only one batch."""
    model, processor = load_model(run_cfg, device=args.device, path=args.model_path)
    tokens: dict[str, dict[str, np.ndarray]] = {}
    for split, ids in clips.items():
        tokens[split] = {
            name: np.lib.format.open_memmap(work_dir / f"{split}_{name}.npy", mode="w+", dtype=np.float16, shape=(len(ids), n, model.config.text_config.hidden_size))
            for name, n in TOKEN_SETS.items()
        }  # fmt: skip
        start = 0
        for batch in encode_videos(
            model, processor, splits / split, ids, fps=run_cfg["model"]["shown_fps"], batch_size=run_cfg["vision"]["batch_size"]
        ):
            for name, part in reduce_merged(batch).items():
                tokens[split][name][start : start + len(part)] = part
            start += len(batch)
        for array in tokens[split].values():
            array.flush()
    return tokens


def run_vision(run_cfg: dict[str, Any], cfg: dict[str, Any], args: argparse.Namespace) -> None:
    import torch

    spec, splits = run_cfg["vision"], dataset_dir(cfg) / "splits"
    labels = {}
    for split, sample in SAMPLE.items():
        labels[split] = select_clips(splits / split, list(cfg["colors"]), **sample)
        if args.max_clips is not None:  # Only for a rehearsal.
            labels[split] = {key: values[: args.max_clips] for key, values in labels[split].items()}
    clips = {split: values["clip"].tolist() for split, values in labels.items()}
    shared_cell = shares_a_cell(labels["val"]["centers_mm"], lambda center: zone_pixel(cfg, center)[0])

    positions = token_positions()
    # The reference: the tokens that the pilot uses, with the same probe on the same GPU.
    sets = {"vjepa_pilot": {"positions": np.concatenate([positions[n] for n in VJEPA_TOKEN_SETS["plus_strip_12x3"]])}}
    for split, ids in clips.items():
        features, _ = load_features(cfg, split)
        sets["vjepa_pilot"][split] = np.stack([features[clip_id] for clip_id in ids])
        del features
    memory_before = available_memory_gb()
    work_dir = Path(tempfile.mkdtemp(prefix="b3_qwen35_tokens_"))  # Not in the output folder, which goes to Drive.
    qwen = encode(run_cfg, clips, splits, work_dir, args)
    for name, where in merged_positions().items():
        sets[name] = {"positions": where, **{split: qwen[split][name] for split in clips}}
    if args.device == "cuda":
        torch.cuda.empty_cache()

    report: dict[str, Any] = {
        "limits": LIMITS,
        "val_clips": len(shared_cell),
        "val_clips_with_shared_cell": int(shared_cell.sum()),
        "available_memory_gb": {"before_encoding": memory_before, "after_encoding": available_memory_gb()},
        "token_sets": {},
    }
    for name, data in sets.items():
        started = time.perf_counter()
        runs = []
        for seed in range(spec["seeds"]):
            predict = train_probe(
                data["train"],
                data["positions"],
                labels["train"],
                n_colors=len(cfg["colors"]),
                center_scale_mm=cfg["zones"]["center_range_mm"],
                seed=seed,
                epochs=spec["epochs"],
                device=args.device,
            )
            runs.append(score(predict(data["val"]), labels["val"], shared_cell))
        mean = {key: float(np.mean([run[key] for run in runs])) for key in LIMITS}
        report["token_sets"][name] = {
            "n_tokens": data["train"].shape[1],
            "dim": data["train"].shape[2],
            "mean": mean,
            "failed_limits": failed_limits(mean),
            "per_seed": runs,
        }
        print(f"[b3-qwen35] probe {name} ({data['train'].shape[1]} tokens, {time.perf_counter() - started:.0f} s):",
              {key: round(value, 3) for key, value in mean.items()}, "failed:", failed_limits(mean), flush=True)  # fmt: skip
        save_json(args.out_dir / "vision.json", report)
    shutil.rmtree(work_dir)


def check_transformers_version(run_cfg: dict[str, Any]) -> None:
    """The version decides how the video is put into the prompt, so a config may require one."""
    import transformers

    wanted = run_cfg["model"].get("transformers_version")
    if wanted is not None and transformers.__version__ != wanted:
        raise RuntimeError(f"This config needs transformers {wanted}, found {transformers.__version__}.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["questions", "vision"])
    ap.add_argument("--config", type=Path, default=Path("configs/gate_b3_qwen35.yaml"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/b3/qwen35"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model-path", help="a local copy of a Qwen3.5 model, only for a rehearsal")
    ap.add_argument("--max-clips", type=int, help="use fewer clips per split, only for a rehearsal")
    args = ap.parse_args()
    run_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    check_transformers_version(run_cfg)
    cfg = load_b3_config(Path(run_cfg["dataset_config"]))
    if dataset_hash(cfg) != run_cfg["expected_dataset_hash"]:
        raise ValueError(f"Another dataset: {dataset_hash(cfg)}, expected {run_cfg['expected_dataset_hash']}.")
    for split, expected in run_cfg["expected_labels_sha256"].items():
        if sha256_file(dataset_dir(cfg) / "splits" / split / "labels.jsonl") != expected:
            raise ValueError(f"The labels of split '{split}' are not the registered ones.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (run_questions if args.command == "questions" else run_vision)(run_cfg, cfg, args)


if __name__ == "__main__":
    main()
