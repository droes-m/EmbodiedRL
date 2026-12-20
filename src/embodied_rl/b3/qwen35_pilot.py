"""B3.4-2B: the full pilot with the Qwen3.5 policy (docs/GATE_B3_4_2_ONTWERP.md).

The questions per update are exactly those of the V-JEPA pilot: its `QuestionStream` with microbatch 8 x 2, two questions
per clip. Only the execution differs: the sixteen decisions go through the model one at a time, in the same order, and
the loss stays divided by sixteen (Astra's preflight, P0.1).

The frozen visual tokens of all clips are computed once and kept in one file on the local disk, never on the GPU (P0.3).

Every evaluation keeps its raw outputs in an `.npz` file: the push of the regression output, the 49 class logits, the
three name log probabilities. The report follows from those files and the labels alone, so the verifier can compute it
again, and a resumed run skips every evaluation whose file is already there. The official push is the most likely class
(`evaluation.primary_action_output`, fixed before the run, P0.4); the regression output is reported next to it.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import numpy as np

from embodied_rl.b3.evaluate import official_report, pilot_criteria, video_of_other_motion
from embodied_rl.b3.qwen35_policy import NAMED_KINDS
from embodied_rl.b3.scenes import MOTIONS
from embodied_rl.b3.scores import Item, direction_habits, paired_difference, score_items, summarize
from embodied_rl.b3.train import Decision, QuestionStream

# Which saved array gives the push of each output.
OUTPUT_ARRAYS = {"class_argmax": "class_pushes", "regression": "offsets"}
QUESTION_WORDS = ("kind", "color", "place", "direction")  # Together they say which question it is, apart from the clip.


# --- The questions of every update ------------------------------------------------------------------------------------


def question_stream(run_cfg: dict[str, Any], cfg: dict[str, Any], train_scenes: list[dict[str, Any]]) -> QuestionStream:
    """The stream of the V-JEPA pilot: `sampling` holds its microbatch, accumulation, questions per clip and mix."""
    sampling = {**run_cfg["sampling"], "seed": run_cfg["training"]["seed"]}
    return QuestionStream(train_scenes, cfg, sampling)


def update_decisions(stream: QuestionStream, number: int) -> list[Decision]:
    """The sixteen decisions of update `number` (from 1), in the order of the pilot's microbatches."""
    return [decision for microbatch in stream.update(number).microbatches for decision in microbatch]


def stream_digest(stream: QuestionStream, total_updates: int) -> str:
    """sha256 over every decision of every update, in order: clip, kind, answer, sentence template and instruction."""
    found = sha256()
    for number in range(1, total_updates + 1):
        for d in update_decisions(stream, number):
            found.update(json.dumps([number, d.history_id, d.kind, d.goal_idx, d.template_idx, d.instruction]).encode())
    return found.hexdigest()


# --- The visual tokens on the local disk ------------------------------------------------------------------------------


class VideoCache:
    """`(clips, tokens, hidden)` frozen visual tokens in one `.npy` file. Only the asked clip goes to the device.

    numpy has no bfloat16, so bfloat16 tokens are stored as their raw 16 bits and viewed as bfloat16 again on reading.
    """

    def __init__(self, folder: Path, device: str) -> None:
        self.index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        self.rows = {clip_id: row for row, clip_id in enumerate(self.index["clip_ids"])}
        self.array = np.load(folder / "tokens.npy", mmap_mode="r")
        self.device = device

    def __getitem__(self, clip_id: str) -> Any:
        import torch

        tokens = torch.from_numpy(np.array(self.array[self.rows[clip_id]]))
        if self.index["torch_dtype"] == "bfloat16":
            tokens = tokens.view(torch.bfloat16)
        return tokens.to(self.device)


def build_video_cache(
    encode: Any,
    clip_paths: dict[str, Path],
    folder: Path,
    identity: dict[str, Any],
    *,
    batch_size: int,
    shape: tuple[int, int],
    dtype: Any,
) -> dict[str, Any]:
    """Encode every clip once with `encode(list of clip paths) -> (clips, tokens, hidden)` and write the cache.

    Every batch must have the expected `(tokens, hidden)` shape and dtype and be finite; it is written to disk at once,
    and a sha256 runs over the stored bytes. `index.json` is written last, so a cache without it is incomplete.
    `identity` names what made the tokens (model revision, video settings).
    """
    import torch

    folder.mkdir(parents=True, exist_ok=True)
    clip_ids = sorted(clip_paths)
    stored = np.int16 if dtype == torch.bfloat16 else np.dtype(str(dtype).removeprefix("torch."))
    path = folder / "tokens.npy"
    array = np.lib.format.open_memmap(path, mode="w+", dtype=stored, shape=(len(clip_ids), *shape))
    for start in range(0, len(clip_ids), batch_size):
        part = clip_ids[start : start + batch_size]
        tokens = encode([clip_paths[clip_id] for clip_id in part]).detach()
        if tuple(tokens.shape) != (len(part), *shape) or tokens.dtype != dtype:
            raise ValueError(f"Clips {part[0]}..: tokens {tuple(tokens.shape)} {tokens.dtype}, expected {shape} {dtype}.")
        if not bool(torch.isfinite(tokens).all()):
            raise ValueError(f"Clips {part[0]}..: the visual tokens are not finite.")
        raw = tokens.view(torch.int16) if dtype == torch.bfloat16 else tokens
        array[start : start + len(part)] = raw.cpu().numpy()
    array.flush()
    del array
    index = {
        "clip_ids": clip_ids,
        "shape": [len(clip_ids), *shape],
        "torch_dtype": str(dtype).removeprefix("torch."),
        "identity": identity,
        "tokens_sha256": sha256_of_file(path),
    }
    index["digest"] = cache_digest(index)
    (folder / "index.json").write_text(json.dumps(index) + "\n", encoding="utf-8")
    return index


def sha256_of_file(path: Path) -> str:
    found = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 24), b""):
            found.update(chunk)
    return found.hexdigest()


def cache_digest(index: dict[str, Any]) -> str:
    """What the cache describes: the clips, the shape, the dtype and what made the tokens. A run continues only with a
    cache of the same description. The bytes themselves may differ by a bit between attempts on the GPU; they are
    checked against `tokens_sha256` of their own index (Astra: one changed bit must be noticed)."""
    described = {key: index[key] for key in ("clip_ids", "shape", "torch_dtype", "identity")}
    return sha256(json.dumps(described, sort_keys=True).encode()).hexdigest()


def usable_cache(folder: Path, clip_ids: list[str], identity: dict[str, Any], shape: list[int], dtype: str) -> dict[str, Any] | None:
    """The index of a complete cache with exactly these clips, shape and dtype and untouched bytes, else None."""
    if not (folder / "index.json").exists():
        return None
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    wanted = {"clip_ids": sorted(clip_ids), "shape": shape, "torch_dtype": dtype, "identity": identity}
    if any(index.get(key) != value for key, value in wanted.items()) or index["digest"] != cache_digest(index):
        return None
    return index if sha256_of_file(folder / "tokens.npy") == index["tokens_sha256"] else None


# --- Scoring the saved outputs ----------------------------------------------------------------------------------------


def output_pushes(prediction: dict[str, np.ndarray], output: str) -> np.ndarray:
    return prediction[OUTPUT_ARRAYS[output]]


def name_right(items: list[Item], prediction: dict[str, np.ndarray]) -> list[bool | None]:
    """Per question whether the most likely of the three names is the answer. None for place questions: not named."""
    best = prediction["name_log_probs"].argmax(axis=1)
    return [
        bool(choice == item.question["answer"]) if item.question["kind"] in NAMED_KINDS else None
        for item, choice in zip(items, best.tolist(), strict=True)
    ]


def set_summary(cfg: dict[str, Any], items: list[Item], prediction: dict[str, np.ndarray]) -> dict[str, Any]:
    """Both outputs of one set of questions, with naming and success per motion."""
    named = [right for right in name_right(items, prediction) if right is not None]
    found: dict[str, Any] = {"naming": float(np.mean(named)) if named else None}
    for output in OUTPUT_ARRAYS:
        records = score_items(cfg, items, output_pushes(prediction, output))
        found[output] = {
            **summarize(cfg, records),
            "success_per_motion": {m: float(np.mean([r["success"] for r in records if r["motion"] == m])) for m in MOTIONS},
            "different_pushes": len({r["push_mm"] for r in records}),
        }
    return found


def _question_key(item: Item, history_id: str) -> tuple[Any, ...]:
    return (history_id, *(item.question.get(word) for word in QUESTION_WORDS))


def other_motion_rows(items: list[Item]) -> np.ndarray:
    """For every item, the row of the same question about the clip with the same last frame and the opposite motion.

    The official questions contain both motions of every arrangement, so this control needs no extra predictions
    (Astra's preflight). Every item must have exactly one partner, and the pairing must be its own inverse.
    """
    rows = {_question_key(item, item.history_id): row for row, item in enumerate(items)}
    if len(rows) != len(items):
        raise ValueError("Two items are the same question about the same clip.")
    other = video_of_other_motion(list({item.scene["scene_id"]: item.scene for item in items}.values()))
    partners = np.array([rows[_question_key(item, other[item.history_id])] for item in items])
    if not (partners[partners] == np.arange(len(items))).all() or (partners == np.arange(len(items))).any():
        raise ValueError("The pairing of the two motions is not one to one.")
    return partners


def clip_rows(items: list[Item], clip_ids: list[str]) -> np.ndarray:
    """For every item, the row of its clip in `clip_ids`: without an instruction all questions about a clip are one."""
    position = {clip_id: row for row, clip_id in enumerate(clip_ids)}
    if len(position) != len(clip_ids):
        raise ValueError("A clip is in the list twice.")
    return np.array([position[item.history_id] for item in items])


def output_report(
    run_cfg: dict[str, Any],
    cfg: dict[str, Any],
    items: list[Item],
    scenes: dict[str, list[dict[str, Any]]],
    pushes: np.ndarray,
    without_instruction: np.ndarray,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """The official scores, both controls and the pilot criteria of one output. Also returns all scored records."""
    n_bootstrap = run_cfg["evaluation"]["n_bootstrap"]
    records = {
        "official": score_items(cfg, items, pushes),
        "no_instruction": score_items(cfg, items, without_instruction),
        "video_of_other_motion": score_items(cfg, items, pushes[other_motion_rows(items)]),
    }
    report: dict[str, Any] = {
        "official": official_report(run_cfg, cfg, records["official"], scenes["val"], scenes["train"]),
        "direction_habits": direction_habits(cfg, records["official"]),
        "controls": {
            name: {**summarize(cfg, records[name]), "loss_of_success": paired_difference(records["official"], records[name], n_bootstrap)}
            for name in ("no_instruction", "video_of_other_motion")
        },
    }
    report["pilot"] = pilot_criteria(run_cfg, report)
    return report, records


def final_report(
    run_cfg: dict[str, Any],
    cfg: dict[str, Any],
    items: list[Item],
    scenes: dict[str, list[dict[str, Any]]],
    official: dict[str, np.ndarray],
    without_instruction: dict[str, np.ndarray],
    clip_ids: list[str],
) -> tuple[dict[str, Any], dict[str, dict[str, list[dict[str, Any]]]]]:
    """Both outputs in full. The decision is that of `primary_action_output` alone; the other is only reported."""
    primary = run_cfg["evaluation"]["primary_action_output"]
    if primary not in OUTPUT_ARRAYS:
        raise ValueError(f"Unknown primary action output {primary!r}.")
    to_items = clip_rows(items, clip_ids)
    outputs, records = {}, {}
    for output in OUTPUT_ARRAYS:
        outputs[output], records[output] = output_report(
            run_cfg, cfg, items, scenes, output_pushes(official, output), output_pushes(without_instruction, output)[to_items]
        )
    named = [right for right in name_right(items, official) if right is not None]
    report = {
        "primary_action_output": primary,
        "passed": outputs[primary]["pilot"]["passed"],
        "naming": float(np.mean(named)),
        "outputs": outputs,
    }
    return report, records


# --- Checkpoints ------------------------------------------------------------------------------------------------------


def save_training_state(folder: Path, policy: Any, optimizer: Any, scheduler: Any, meta: dict[str, Any]) -> None:
    """Everything a resumed run needs: trainable values, AdamW, scheduler, random states, and what it belongs to."""
    import random

    import torch

    from embodied_rl.b3.qwen35_train import trainable_state

    torch.save(
        {
            "trainable": trainable_state(policy),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
        },
        folder / "state.pt",
    )
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def load_training_state(folder: Path, policy: Any, optimizer: Any, scheduler: Any) -> dict[str, Any]:
    import random

    import torch

    from embodied_rl.b3.qwen35_train import restore_state

    state = torch.load(folder / "state.pt", weights_only=False, map_location="cpu")
    restore_state(policy, state["trainable"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng"]["torch"])
    if state["rng"]["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    np.random.set_state(state["rng"]["numpy"])
    random.setstate(state["rng"]["python"])
    return json.loads((folder / "meta.json").read_text(encoding="utf-8"))


def resume_mismatches(saved: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """A checkpoint may only continue the same run: same config, model, questions and visual tokens."""
    return [f"{key}: {saved.get(key)} != {current[key]}" for key in current if saved.get(key) != current[key]]


def rms_watch(updates: list[dict[str, Any]], warn: float, review: float) -> dict[str, Any]:
    """Astra's prospective rule for the motor token: a warning above `warn`, an extra check above `review`, no stop.

    For the first update above each limit the report keeps its gradient norms and steps, for that extra check."""
    values = [u["motor_token_rms_over_text"] for u in updates]

    def first_above(limit: float) -> dict[str, Any] | None:
        found = next((u for u in updates if u["motor_token_rms_over_text"] > limit), None)
        if found is None:
            return None
        kept = ("update", "motor_token_rms_over_text", "grad_norm", "step_relative_motor_token")
        return {key: value for key, value in found.items() if key in kept or key.startswith(("grad_norm_", "step_norm_"))}

    return {
        "max": max(values) if values else None,
        "last": values[-1] if values else None,
        "first_above_warning": first_above(warn),
        "first_above_review": first_above(review),
    }
