"""Gate B3.3: what does the complete, unchanged Qwen3.5 already understand of our videos?

Measurement 1 asks which zone a colour or relation question means. The answer is the most likely of three words, so the
model cannot think first: the robot policy also has only one pass. Measurement 2 takes the visual tokens that Qwen3.5
gives to its own language model, for the same probe as in the visual gate of V-JEPA.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np

from embodied_rl.b3.questions import PLACES, format_instruction
from embodied_rl.b3.scenes import MOTIONS
from embodied_rl.b3.scores import Item, first_scenes, group_rows, make_items, mean_with_interval, paired_difference

N_FRAMES, FRAME_SIZE, PATCH = 8, 384, 16
N_TIME, GRID = 4, 12  # Qwen3.5 merges 2 frames and 2 x 2 patches: 4 x 12 x 12 = 576 tokens per clip.
STRIP_COLUMNS = (9, 10)  # The patch columns 18 to 21 of the zones, after merging.
PHRASINGS = ("direct", "instruction")
# The decision. Besides these pairs, all four relation questions about one clip must be right often enough (`same_clip`).
# Each must also be right more often than without the video, except the direction pairs: they always ask about the
# middle colour, so their answers are always "top" and "bottom", and the text alone tells them.
DECISIVE_PAIRS = ("pairs_color", "pairs_relation_known", "pairs_relation_new", "pairs_direction")
TOKEN_SETS = {"qwen_all": N_TIME * GRID * GRID, "qwen_compact": N_TIME * 36 + GRID * len(STRIP_COLUMNS)}


@dataclass(frozen=True)
class Prompt:
    text: str
    clip_id: str | None  # None: the same text without the video.


def load_model(
    run_cfg: dict[str, Any], *, device: str, path: str | None = None, use_kernels: bool | None = None
) -> tuple[Any, Any]:
    """The official weights at a fixed revision, or a local copy for a rehearsal.

    With the package `kernels` installed, transformers 5.27 uses kernels of the Hugging Face Hub unless `use_kernels` is
    False. Without it, flash-linear-attention is used when installed, else the PyTorch reference.
    """
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    spec = run_cfg["model"]
    source = {"pretrained_model_name_or_path": path or spec["llm_id"]}
    if path is None:
        source["revision"] = spec["revision"]
    options = {} if use_kernels is None else {"use_kernels": use_kernels}
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        **source, **options, dtype=torch.bfloat16, output_loading_info=True
    )
    # The official file may hold weights for a head that predicts several tokens at once. Nothing may be missing.
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"Qwen3.5 was not loaded completely: {info}")
    return model.to(device).eval().requires_grad_(False), AutoProcessor.from_pretrained(**source)


def load_clip(split_dir: Path, clip_id: str) -> np.ndarray:
    return np.load(split_dir / "clips" / f"{clip_id}.npz")["frames"]


# --- Input of the model ---------------------------------------------------------------------------------------------


def video_arguments(clips: list[np.ndarray], fps: float) -> dict[str, Any]:
    """Give all 8 frames at their own size. Without `do_sample_frames=False` the processor would pick some of them."""
    import torch
    from transformers.video_utils import VideoMetadata

    return {
        "videos": [torch.from_numpy(clip).permute(0, 3, 1, 2) for clip in clips],
        "video_metadata": [
            VideoMetadata(total_num_frames=N_FRAMES, fps=fps, frames_indices=list(range(N_FRAMES))) for _ in clips
        ],
        "do_sample_frames": False,
    }


def check_video_input(clip: np.ndarray, pixel_values: np.ndarray, grid: list[int]) -> None:
    """All frames in the right order and at the original size? Compare the mean colour of every patch with the clip."""
    side = FRAME_SIZE // PATCH
    if grid != [N_TIME, side, side]:
        raise ValueError(f"Expected a video grid of {[N_TIME, side, side]}, found {grid}.")
    # The processor orders patches per merged block of 2 x 2.
    patches = pixel_values.reshape(N_TIME, GRID, GRID, 2, 2, 3, 2, PATCH, PATCH).mean(axis=(-1, -2))
    given = patches.transpose(0, 6, 1, 3, 2, 4, 5).reshape(N_FRAMES, side, side, 3)
    wanted = clip.reshape(N_FRAMES, side, PATCH, side, PATCH, 3).mean(axis=(2, 4)) / 127.5 - 1.0
    if np.abs(given - wanted).max() > 1e-2:
        raise ValueError("The processor changed the frames or their order.")


def _chat_text(processor: Any, prompt: Prompt) -> str:
    content = [{"type": "text", "text": prompt.text}]
    if prompt.clip_id is not None:
        content.insert(0, {"type": "video"})
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


# Two ways to read the answer from the same logits. `first_token` is the one registered before the first run and decides.
# After that run the model turned out to say " bottom", with a space, as often: `all_forms` counts those too.
READOUTS = {"first_token": ("{w}", "{W}"), "all_forms": ("{w}", "{W}", " {w}", " {W}")}


def answer_tokens(processor: Any, words: tuple[str, ...], readout: str = "first_token") -> list[list[int]]:
    """The first token of every form of every word. No token may belong to two words."""
    tokens = [
        sorted({
            processor.tokenizer.encode(form.format(w=word, W=word.capitalize()), add_special_tokens=False)[0]
            for form in READOUTS[readout]
        })
        for word in words
    ]  # fmt: skip
    flat = [token for group in tokens for token in group]
    if len(set(flat)) != len(flat):
        raise ValueError(f"The first tokens of {words} are not different: {tokens}")
    return tokens


def answer_probabilities(
    model: Any,
    processor: Any,
    prompts: list[Prompt],
    words: tuple[str, ...],
    *,
    split_dir: Path,
    fps: float,
    batch_size: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per readout: the probability of every word as the next one, `(prompts, words)`, and whether the most likely token
    of the whole vocabulary is one of its forms, `(prompts,)`. The probabilities need not add up to one.

    Only prompts of equal length share a batch. Padding could change the recurrent layers of Qwen3.5.
    """
    import torch

    groups = {readout: answer_tokens(processor, words, readout) for readout in READOUTS}
    texts = [_chat_text(processor, prompt) for prompt in prompts]
    by_length: dict[tuple[bool, int], list[int]] = defaultdict(list)
    for i, (prompt, text) in enumerate(zip(prompts, texts, strict=True)):
        by_length[prompt.clip_id is not None, len(processor.tokenizer.encode(text))].append(i)
    batches = [rows[k : k + batch_size] for rows in by_length.values() for k in range(0, len(rows), batch_size)]

    result = {readout: np.full((len(prompts), len(words)), np.nan) for readout in READOUTS}
    top_is_answer = {readout: np.zeros(len(prompts), dtype=bool) for readout in READOUTS}
    started, done, reported = time.perf_counter(), 0, 0
    for batch in batches:
        clips = [load_clip(split_dir, prompts[i].clip_id) for i in batch if prompts[i].clip_id is not None]
        inputs = processor(
            text=[texts[i] for i in batch], return_tensors="pt", **(video_arguments(clips, fps) if clips else {})
        )
        if not bool(inputs["attention_mask"].all()):
            raise ValueError("A batch contains padding.")
        if clips:
            per_clip = np.split(inputs["pixel_values_videos"].numpy(), len(clips))
            for clip, pixels, grid in zip(clips, per_clip, inputs["video_grid_thw"].tolist(), strict=True):
                check_video_input(clip, pixels, grid)
        with torch.inference_mode():
            logits = model(**inputs.to(model.device), logits_to_keep=1).logits[:, -1].float()
        probabilities = logits.softmax(dim=-1).cpu().numpy()
        for readout, word_groups in groups.items():
            result[readout][batch] = np.stack([probabilities[:, group].sum(axis=1) for group in word_groups], axis=1)
            allowed = [token for group in word_groups for token in group]
            top_is_answer[readout][batch] = np.isin(probabilities.argmax(axis=1), allowed)
        done += len(batch)
        if done - reported >= 400 or done == len(prompts):
            reported = done
            print(f"[b3-qwen35] {done}/{len(prompts)} questions, {done / (time.perf_counter() - started):.1f} per second", flush=True)
    if not all(np.isfinite(values).all() for values in result.values()):
        raise ValueError("The model gave a non-finite probability.")
    return {readout: (result[readout], top_is_answer[readout]) for readout in READOUTS}


# --- Measurement 1: does the model understand the questions? --------------------------------------------------------


def question_items(run_cfg: dict[str, Any], val_scenes: list[dict[str, Any]]) -> list[Item]:
    """Colour and relation questions. Place questions are left out: their answer is in the question.

    The zones do not depend on the motion, so every scene uses one of its two motions, in turn. `relation_scenes_from`
    skips the first relation scenes, to ask questions about scenes that no earlier question used (B3.3b).
    """
    spec = run_cfg["questions"]
    start = spec.get("relation_scenes_from", 0)
    scenes = first_scenes(val_scenes, "relation", start + spec["relation_scenes"])[start:]
    motion_of = {scene["scene_id"]: MOTIONS[number % 2] for number, scene in enumerate(scenes)}
    items = make_items(scenes, kinds=("color", "relation"))
    return [item for item in items if item.motion == motion_of[item.scene["scene_id"]]]


def question_text(run_cfg: dict[str, Any], cfg: dict[str, Any], question: dict[str, Any], phrasing: str) -> str:
    spec = run_cfg["questions"]
    sentence = spec[phrasing][question["kind"]].format(
        color=question["color"], direction=question.get("direction"), instruction=format_instruction(cfg, question)
    )
    return sentence + spec["suffix"]


def score_answers(items: list[Item], probabilities: np.ndarray, top_is_answer: np.ndarray) -> list[dict[str, Any]]:
    """One record per question, with the field names of `scores.py`, so its groups can be used here too."""
    return [
        {
            "scene_id": item.scene["scene_id"],
            "arrangement": item.arrangement,
            "history_id": item.history_id,
            "motion": item.motion,
            **item.question,
            "predicted": int(p.argmax()),
            "probabilities": p.tolist(),
            "success": bool(p.argmax() == item.question["answer"]),
            "right_zone": bool(p.argmax() == item.question["answer"]),
            "top_is_answer": bool(top),
        }
        for item, p, top in zip(items, probabilities, top_is_answer, strict=True)
    ]


def question_pairs(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Two questions about one clip that differ in one word and have different answers. Both must be right.

    - color, relation_known, relation_new: only the colour word differs. Answering "top" to every "above" gives no such
      pair, but a model that finds the colour and ignores the direction word can still get half of the relation pairs.
    - direction: only "above" or "below" differs, around the colour of the middle zone. That model gets none of them.
    """
    by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_clip[record["history_id"]].append(record)
    pairs: dict[str, list[dict[str, Any]]] = {"color": [], "relation_known": [], "relation_new": [], "direction": []}
    for clip_id, group in by_clip.items():
        for number, a in enumerate(group):
            for b in group[number + 1 :]:
                if a["kind"] != b["kind"]:
                    continue
                if a["kind"] == "color":
                    name = "color"
                elif a["direction"] == b["direction"]:
                    name = f"relation_{'new' if a['held_out'] or b['held_out'] else 'known'}"
                elif a["color"] == b["color"]:
                    name = "direction"
                else:
                    continue
                key = (clip_id, a.get("direction"), b.get("direction"), a["color"], b["color"])
                pairs[name].append({"scene_id": a["scene_id"], "group": key, "success": a["success"] and b["success"]})
    return pairs


def _groups(cfg: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    relation = [r for r in records if r["kind"] == "relation"]
    rows = {
        "color_questions": [r for r in records if r["kind"] == "color"],
        "relation_known": [r for r in relation if not r["held_out"]],
        "relation_new": [r for r in relation if r["held_out"]],
        **{f"pairs_{name}": pairs for name, pairs in question_pairs(records).items()},
    }
    groups = group_rows(cfg, records)
    return {**rows, **{name: groups[name] for name in ("same_clip", "quartets_known", "quartets_new")}}


def question_report(
    run_cfg: dict[str, Any], cfg: dict[str, Any], records: list[dict[str, Any]], blind: list[dict[str, Any]]
) -> dict[str, Any]:
    """Scores with the video, and how much better they are than the same questions without it."""
    spec = run_cfg["questions"]
    seen, unseen = _groups(cfg, records), _groups(cfg, blind)
    scores = {
        name: {
            **mean_with_interval(rows, "success", spec["n_bootstrap"]),
            "without_video": float(np.mean([r["success"] for r in unseen[name]])),
            "gain_over_no_video": paired_difference(rows, unseen[name], spec["n_bootstrap"]),
        }
        for name, rows in seen.items()
    }
    confusion = {kind: np.zeros((3, 3), dtype=int) for kind in ("all", *sorted({r["kind"] for r in records}))}
    for r in records:
        for kind in ("all", r["kind"]):
            confusion[kind][r["answer"], r["predicted"]] += 1
    minimum = {name: spec["min_pairs_right"] for name in DECISIVE_PAIRS} | {"same_clip": spec["min_same_clip_right"]}
    passed = {
        name: scores[name]["mean"] >= limit
        and (name == "pairs_direction" or scores[name]["gain_over_no_video"]["interval_95"][0] > 0)
        for name, limit in minimum.items()
    }
    return {
        "questions": len(records),
        "success": float(np.mean([r["success"] for r in records])),
        "scores": scores,
        # Rows: the right zone. Columns: the predicted one, bottom to top.
        "confusion_answer_by_predicted": {
            kind: {PLACES[i]: matrix[i].tolist() for i in range(3)} for kind, matrix in confusion.items()
        },
        "success_per_color": {
            color: float(np.mean([r["success"] for r in records if r["kind"] == "color" and r["color"] == color]))
            for color in sorted({r["color"] for r in records if r["kind"] == "color"})
        },
        # Low values mean that the model wanted to say something else than one of the three words. A negative result then
        # only says that this way of reading the answer does not find the knowledge.
        "answer_coverage": answer_coverage(records),
        "passed": passed,
    }


def answer_coverage(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Per kind of question: the total probability of the allowed words, and how often the most likely token is one."""
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_kind[record["kind"]].append(record)
    return {
        kind: {
            "probability_of_the_words": float(np.mean([sum(r["probabilities"]) for r in rows])),
            "most_likely_token_is_a_word": float(np.mean([r["top_is_answer"] for r in rows])),
        }
        for kind, rows in by_kind.items()
    }


def motion_report(run_cfg: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The two clips of a pair end with the same picture, so one clip right and one wrong is guessing."""
    n_bootstrap = run_cfg["questions"]["n_bootstrap"]
    by_scene: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        by_scene[row["scene_id"]].append(row["success"])
    both = [{"scene_id": scene_id, "success": all(values)} for scene_id, values in by_scene.items()]
    return {
        "one_clip": mean_with_interval(rows, "success", n_bootstrap),
        "both_clips": mean_with_interval(both, "success", n_bootstrap),
        "most_likely_token_is_a_word": float(np.mean([row["top_is_answer"] for row in rows])),
    }


# --- Measurement 2: what do the visual tokens contain? ---------------------------------------------------------------


def reduce_merged(tokens: np.ndarray) -> dict[str, np.ndarray]:
    """All 576 tokens, or as few as the policy gets from V-JEPA: a 6 x 6 grid per time step and the zones of the last one."""
    n, _, dim = tokens.shape
    grid = tokens.reshape(n, N_TIME, GRID, GRID, dim)
    pooled = grid.reshape(n, N_TIME, 6, 2, 6, 2, dim).astype(np.float32).mean(axis=(3, 5)).reshape(n, -1, dim)
    strip = grid[:, -1][:, :, list(STRIP_COLUMNS)].reshape(n, -1, dim)
    return {"qwen_all": tokens, "qwen_compact": np.concatenate([pooled, strip], axis=1).astype(tokens.dtype)}


def merged_positions() -> dict[str, np.ndarray]:
    """Time, row and column of every token between -1 and 1, like `visual_gate.token_positions`."""
    time_step, row, column = np.meshgrid(np.arange(N_TIME), np.arange(GRID), np.arange(GRID), indexing="ij")
    scaled = [2 * time_step / (N_TIME - 1) - 1, 2 * (row + 0.5) / GRID - 1, 2 * (column + 0.5) / GRID - 1]
    return {name: part[0] for name, part in reduce_merged(np.stack(scaled, axis=-1).reshape(1, -1, 3)).items()}


def encode_videos(
    model: Any, processor: Any, split_dir: Path, clip_ids: list[str], *, fps: float, batch_size: int
) -> Iterator[np.ndarray]:
    """Per batch the merged tokens `(clips, 576, 2560)` that the language model would receive, in FP16."""
    import torch

    started = time.perf_counter()
    for start in range(0, len(clip_ids), batch_size):
        clips = [load_clip(split_dir, clip_id) for clip_id in clip_ids[start : start + batch_size]]
        inputs = processor.video_processor(return_tensors="pt", **video_arguments(clips, fps))
        pixels, grid = inputs["pixel_values_videos"], inputs["video_grid_thw"]
        for clip, part, size in zip(clips, np.split(pixels.numpy(), len(clips)), grid.tolist(), strict=True):
            check_video_input(clip, part, size)
        with torch.inference_mode():
            parts = model.get_video_features(pixels.to(model.device), grid.to(model.device)).pooler_output
        tokens = torch.stack(tuple(parts)).float().cpu().numpy().astype(np.float16)
        if not np.isfinite(tokens).all():
            raise ValueError("Qwen3.5 gave a non-finite visual token.")
        yield tokens
        done = start + len(clips)
        if done % 400 < batch_size or done == len(clip_ids):
            print(f"[b3-qwen35] {split_dir.name}: {done}/{len(clip_ids)} clips, {done / (time.perf_counter() - started):.1f} per second", flush=True)


def measure_latency(
    model: Any, processor: Any, prompt: Prompt, *, split_dir: Path, fps: float, repeats: int = 12
) -> dict[str, float]:
    """Milliseconds for one clip and one question. The first two repeats warm up."""
    import torch

    def wait() -> None:
        if model.device.type == "cuda":
            torch.cuda.synchronize()

    clip = load_clip(split_dir, prompt.clip_id)
    inputs = processor(text=[_chat_text(processor, prompt)], return_tensors="pt", **video_arguments([clip], fps)).to(model.device)
    encoder, complete = [], []
    with torch.inference_mode():
        for _ in range(repeats):
            wait()
            t0 = time.perf_counter()
            model.get_video_features(inputs["pixel_values_videos"], inputs["video_grid_thw"])
            wait()
            t1 = time.perf_counter()
            model(**inputs, logits_to_keep=1)
            wait()
            encoder.append(t1 - t0)
            complete.append(time.perf_counter() - t1)
    return {
        "tokens_in_prompt": int(inputs["input_ids"].shape[1]),
        "encoder_ms": 1000 * float(np.median(encoder[2:])),
        "encoder_and_language_model_ms": 1000 * float(np.median(complete[2:])),
    }
