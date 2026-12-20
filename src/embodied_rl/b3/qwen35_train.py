"""B3.4 with Qwen3.5: one update, predictions, and the small set that the policy must learn by heart (B3.4-1).

The loss of a decision is that of the pilot (49 classes + 0.5 x push offset) plus `naming_weight` times the naming loss of
colour and relation questions. Both are summed over the update and divided by its number of decisions.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from embodied_rl.b3.dataset import dataset_dir, read_jsonl
from embodied_rl.b3.features import sha256_file
from embodied_rl.b3.qwen35 import load_clip, load_model
from embodied_rl.b3.qwen35_policy import NAMED_KINDS, Qwen35MotorPolicy, decision_losses
from embodied_rl.b3.questions import PLACES, format_instruction
from embodied_rl.b3.scenes import dataset_hash, load_b3_config
from embodied_rl.b3.scores import Item, make_items, score_items
from embodied_rl.b3.train import Decision, make_decision


def make_decisions(cfg: dict[str, Any], items: list[Item]) -> list[Decision]:
    """The base sentence of every question, in natural language."""
    return [
        make_decision(cfg, item.scene, item.history_id, item.motion, item.question, language="natural", template_idx=0)
        for item in items
    ]


def group_norm(parameters: list[Any]) -> float:
    import torch

    grads = [p.grad.float().norm() for p in parameters if p.grad is not None]
    return float(torch.norm(torch.stack(grads))) if grads else 0.0


def run_update(
    policy: Qwen35MotorPolicy,
    decisions: list[Decision],
    videos: dict[str, Any],
    training: dict[str, Any],
    optimizer: Any,
    scheduler: Any,
    *,
    offset_scale_mm: float,
) -> dict[str, float]:
    """One AdamW update over `decisions`, in microbatches of `training['micro_batch']`. A non-finite gradient or
    weight stops the training.

    `loss_total` = (motor + `naming_weight` x naming) / decisions. `loss_naming` is per named decision, so the naming
    part of `loss_total` is `weighted_naming` = `naming_weight` x `loss_naming` x `named` / decisions. The gradient norms
    are logged per part before clipping (the LoRA also after), and `step_norm_*` is how far each part moved. The motor
    token also logs its step relative to its size and its RMS relative to that of the text embeddings (Astra).
    """
    import torch

    optimizer.zero_grad(set_to_none=True)
    totals = {"motor": 0.0, "action": 0.0, "offset": 0.0, "naming": 0.0, "named": 0}
    for start in range(0, len(decisions), training["micro_batch"]):
        chunk = decisions[start : start + training["micro_batch"]]
        output = policy.forward(torch.stack([videos[d.history_id] for d in chunk]), [d.instruction for d in chunk])
        losses = decision_losses(output, chunk, training, offset_scale_mm)
        ((losses["motor"] + training["naming_weight"] * losses["naming"]) / len(decisions)).backward()
        for name in totals:
            totals[name] += float(losses[name])
    heads, lora, parts = policy.head_parameters(), policy.lora_parameters(), policy.parameter_parts()
    norms = {"grad_norm_head": group_norm(heads), "grad_norm_lora": group_norm(lora)}
    norms.update({f"grad_norm_{part}": group_norm(params) for part, params in parts.items() if part != "lora"})
    before = {part: [p.detach().clone() for p in params] for part, params in parts.items()}
    grad_norm = float(torch.nn.utils.clip_grad_norm_(heads + lora, training["grad_clip"], error_if_nonfinite=True))
    norms["grad_norm_lora_after_clip"] = group_norm(lora)
    optimizer.step()
    scheduler.step()
    if not all(bool(torch.isfinite(p).all()) for p in heads + lora):
        raise FloatingPointError("A trainable weight is not finite after the update.")
    for part, params in parts.items():  # How far each part really moved.
        moved = torch.stack([(p.detach() - old).float().norm() for p, old in zip(params, before[part], strict=True)])
        norms[f"step_norm_{part}"] = float(torch.norm(moved))
    token = torch.cat([p.detach().float().flatten() for p in parts["motor_token"]])
    norms["step_relative_motor_token"] = norms["step_norm_motor_token"] / float(token.norm())
    norms["motor_token_rms_over_text"] = float(token.pow(2).mean().sqrt()) / policy.text_embedding_rms
    n = len(decisions)
    weighted_naming = training["naming_weight"] * totals["naming"] / n
    return {
        "loss_total": totals["motor"] / n + weighted_naming,
        "loss_motor": totals["motor"] / n,
        "loss_action": totals["action"] / n,
        "loss_offset": totals["offset"] / n,
        "loss_naming": totals["naming"] / max(totals["named"], 1),
        "weighted_naming": weighted_naming,
        "named": totals["named"],
        "grad_norm": grad_norm,
        **norms,
        "clipped": grad_norm > training["grad_clip"],
    }


def trainable_state(policy: Qwen35MotorPolicy) -> list[Any]:
    return [p.detach().clone() for p in policy.head_parameters() + policy.lora_parameters()]


def trainable_digest(policy: Qwen35MotorPolicy) -> str:
    """sha256 of every trainable value, in order: the start of a run must be exactly known (Astra)."""
    import hashlib

    found = hashlib.sha256()
    for value in trainable_state(policy):
        found.update(value.float().cpu().contiguous().numpy().tobytes())
    return found.hexdigest()


def restore_state(policy: Qwen35MotorPolicy, state: list[Any]) -> None:
    import torch

    with torch.no_grad():
        for p, value in zip(policy.head_parameters() + policy.lora_parameters(), state, strict=True):
            p.copy_(value)


def build_optimizer(policy: Qwen35MotorPolicy, training: dict[str, Any]) -> tuple[Any, Any]:
    """AdamW with a linear warmup. Then constant learning rates, as in Control 1 (B3.4-0 and B3.4-1, whose configs have
    no `schedule`), or with `schedule: warmup_cosine` the cosine decay to 0 at `total_updates` of the V-JEPA pilot."""
    import torch

    from embodied_rl.b2.train import _build_warmup_cosine_scheduler

    optimizer = torch.optim.AdamW(policy.parameter_groups(training), weight_decay=training["weight_decay"])
    warmup, schedule = training["warmup_updates"], training.get("schedule", "constant")
    if schedule == "warmup_cosine":
        return optimizer, _build_warmup_cosine_scheduler(optimizer, total_updates=training["total_updates"], warmup_updates=warmup)
    if schedule != "constant":
        raise ValueError(f"Unknown learning rate schedule {schedule!r}.")
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup))


def predict(
    policy: Qwen35MotorPolicy,
    videos: dict[str, Any],
    instructions: list[str],
    video_ids: list[str],
    *,
    batch_size: int,
    offset_scale_mm: float,
    class_offsets_mm: tuple[int, ...],
    adapter_enabled: bool = True,
    return_hidden: bool = False,
    prompt: str | None = None,
) -> dict[str, np.ndarray]:
    """Per instruction: the push of the regression output (official), that of the most likely class, the 49 logits,
    the log probabilities of the three zone names and, if asked, the hidden states before and at the motor token."""
    import torch

    found: dict[str, list[np.ndarray]] = defaultdict(list)
    grid = np.array(class_offsets_mm, dtype=float)
    policy.eval_mode()
    with torch.inference_mode():
        for start in range(0, len(instructions), batch_size):
            rows = list(range(start, min(start + batch_size, len(instructions))))
            output = policy.forward(
                torch.stack([videos[video_ids[i]] for i in rows]), [instructions[i] for i in rows],
                adapter_enabled=adapter_enabled, return_hidden=return_hidden, prompt=prompt,
            )  # fmt: skip
            found["offsets"].append(output.offset_norm.float().cpu().numpy() * offset_scale_mm)
            found["logits"].append(output.logits.float().cpu().numpy())
            found["name_log_probs"].append(output.name_log_probs.float().cpu().numpy())
            if return_hidden:
                found["hidden_name"].append(output.hidden_name.float().cpu().numpy().astype(np.float16))
                found["hidden_motor"].append(output.hidden_motor.float().cpu().numpy().astype(np.float16))
    result = {name: np.concatenate(parts) for name, parts in found.items()}
    result["class_pushes"] = grid[result["logits"].argmax(axis=1)]
    if not all(np.isfinite(result[name]).all() for name in ("offsets", "logits", "name_log_probs")):
        raise ValueError("The policy gave a non-finite output.")
    return result


# --- B3.4-1: learn a small set by heart -----------------------------------------------------------------------------


def overfit_update(decisions: list[Decision], number: int, per_update: int, seed: int) -> list[Decision]:
    """Update `number` (from 1) takes the next `per_update` decisions of an endless stream, in which every block of
    `len(decisions)` uses each decision once, in a new order per block."""
    orders: dict[int, np.ndarray] = {}
    chosen = []
    for position in range((number - 1) * per_update, number * per_update):
        block, index = divmod(position, len(decisions))
        if block not in orders:
            orders[block] = np.random.default_rng([seed, block]).permutation(len(decisions))
        chosen.append(decisions[orders[block][index]])
    return chosen


def instruction_of(cfg: dict[str, Any], item: Item) -> str:
    return format_instruction(cfg, item.question)


PAIRS = (("bottom", "middle"), ("middle", "top"), ("bottom", "top"))


def zone_separation(records: list[dict[str, Any]], class_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per pair of zones, over the place questions of each clip: how far apart the pushes of the regression output are
    (median, mm), and how often the most likely class is the same action. The pilot failed here for bottom and middle."""
    def per_clip(rows: list[dict[str, Any]], key: str) -> list[dict[str, float]]:
        clips: dict[str, dict[str, float]] = defaultdict(dict)
        for row in rows:
            if row["kind"] == "place":
                clips[row["history_id"]][row["place"]] = row[key]
        return list(clips.values())

    offsets, actions = per_clip(records, "offset_mm"), per_clip(class_records, "push_mm")
    return {
        f"{a}_{b}": {
            "median_offset_gap_mm": float(np.median([abs(c[a] - c[b]) for c in offsets])),
            "same_push": float(np.mean([c[a] == c[b] for c in per_clip(records, "push_mm")])),
            "same_class_action": float(np.mean([c[a] == c[b] for c in actions])),
        }
        for a, b in PAIRS
    }


def overfit_scores(cfg: dict[str, Any], items: list[Item], prediction: dict[str, np.ndarray]) -> dict[str, Any]:
    """Scores of the regression output (official) and of the classes, the names, and where it goes wrong.

    `name_and_push` splits the named questions by whether the name and the push are right: a right name with a wrong push
    points at the motor side, a wrong name at reading the video and the instruction.
    """
    records = score_items(cfg, items, prediction["offsets"])
    class_records = score_items(cfg, items, prediction["class_pushes"])
    for record, log_probs in zip(records, prediction["name_log_probs"], strict=True):
        record["named"] = record["kind"] in NAMED_KINDS
        record["name_right"] = bool(int(np.argmax(log_probs)) == record["answer"])
    by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_clip[record["history_id"]].append(record)

    def success(rows: list[dict[str, Any]]) -> float:
        return float(np.mean([r["success"] for r in rows]))

    kinds = sorted({r["kind"] for r in records})
    named = [r for r in records if r["named"]]
    return {
        "success": success(records),
        "success_per_zone": {name: success([r for r in records if r["answer"] == zone]) for zone, name in enumerate(PLACES)},
        "full_clips": float(np.mean([all(r["success"] for r in clip) for clip in by_clip.values()])),
        "naming": float(np.mean([r["name_right"] for r in named])),
        "success_with_classes": success(class_records),
        "per_kind": {kind: success([r for r in records if r["kind"] == kind]) for kind in kinds},
        "per_kind_and_zone": {
            kind: {name: success([r for r in records if r["kind"] == kind and r["answer"] == zone]) for zone, name in enumerate(PLACES)}
            for kind in kinds
        },
        "name_and_push": {
            f"name_{'right' if n else 'wrong'}_push_{'right' if p else 'wrong'}": sum(r["name_right"] == n and r["success"] == p for r in named)
            for n in (True, False) for p in (True, False)
        },  # fmt: skip
        "zone_separation": zone_separation(records, class_records),
        "different_pushes": len({r["push_mm"] for r in records}),
    }


# --- Loading ----------------------------------------------------------------------------------------------------------


def load_overfit_set(run_cfg: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], list[Item], Path]:
    """`(dataset config, scenes, items, folder of the train split)`: every question about both motions of the chosen
    relation scenes of train. Train relation scenes have one arrangement and only trained relations."""
    cfg = load_b3_config(Path(run_cfg["dataset_config"]))
    if dataset_hash(cfg) != run_cfg["expected_dataset_hash"]:
        raise ValueError(f"Another dataset: {dataset_hash(cfg)}, expected {run_cfg['expected_dataset_hash']}.")
    split_dir = dataset_dir(cfg) / "splits/train"
    if sha256_file(split_dir / "labels.jsonl") != run_cfg["expected_labels_sha256"]["train"]:
        raise ValueError("The labels of split 'train' are not the registered ones.")
    by_id = {scene["scene_id"]: scene for scene in read_jsonl(split_dir / "labels.jsonl")}
    scenes = [by_id[scene_id] for scene_id in run_cfg["overfit"]["scenes"]]
    items = make_items(scenes)
    if any(item.question.get("held_out") for item in items):
        raise ValueError("A held-out relation may never be trained.")
    return cfg, scenes, items, split_dir


def load_policy(run_cfg: dict[str, Any], *, device: str, model_path: str | None = None) -> Qwen35MotorPolicy:
    """Qwen3.5 without kernels of the Hub (flash-linear-attention when installed), with the motor parts added."""
    model, processor = load_model(run_cfg, device=device, path=model_path, use_kernels=False)
    if run_cfg["training"]["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return Qwen35MotorPolicy(model, processor, run_cfg["policy"], seed=run_cfg["training"]["seed"])


def encode_items(policy: Qwen35MotorPolicy, items: list[Item], split_dir: Path, batch_size: int = 4) -> dict[str, Any]:
    """The frozen visual tokens of every clip of `items`, computed once."""
    clip_ids = sorted({item.history_id for item in items})
    videos: dict[str, Any] = {}
    for start in range(0, len(clip_ids), batch_size):
        part = clip_ids[start : start + batch_size]
        videos.update(zip(part, policy.encode_clips([load_clip(split_dir, clip_id) for clip_id in part]), strict=True))
    return videos
