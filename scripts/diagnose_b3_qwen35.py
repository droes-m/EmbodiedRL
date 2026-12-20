#!/usr/bin/env python3
"""Gate B3.3 diagnosis: why does Qwen3.5-4B give other answers on the Colab L4 than on a Mac or a CPU?

On 8 questions a CPU in float32 and a Mac in bfloat16 agreed on every answer, with 64 to 99% probability on the three
words. The L4 run gave 0.2 to 18%, and another answer on 6 of them. This script computes the same fingerprint of the
model for a fixed set of questions:

- `--write-reference` on the Mac: the reference, written to `REFERENCE`.
- On the L4: the same fingerprint in a few variants (precision, attention, batch), compared with the reference.

A fingerprint holds per question the probabilities of the three words, the five most likely tokens and the input tokens;
per variant also the length of the last hidden state of every layer (where does the difference start?) and the visual
tokens of two clips (does the image encoder already differ?).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import random
from typing import Any

import numpy as np
import yaml

from embodied_rl.b3.dataset import dataset_dir
from embodied_rl.b3.qwen35 import Prompt, _chat_text, answer_probabilities, answer_tokens, load_clip, video_arguments
from embodied_rl.b3.questions import PLACES
from embodied_rl.b3.scenes import load_b3_config

REFERENCE = Path("configs/b3_qwen35_reference.json")
# Variants on the L4: (name, dtype, attention, batch size). The first one repeats the B3.3 run.
VARIANTS = (
    ("bf16_sdpa_batch8", "bfloat16", "sdpa", 8),
    ("bf16_sdpa_batch1", "bfloat16", "sdpa", 1),
    ("bf16_eager_batch1", "bfloat16", "eager", 1),
    ("fp32_sdpa_batch1", "float32", "sdpa", 1),
)
N_BLIND = 4  # Questions also asked without the video: does the text part alone already differ?
N_CLIPS = 2  # Clips whose visual tokens are compared.


def select_questions(run_dir: Path) -> list[dict[str, Any]]:
    """The 8 direct and 20 robot-sentence questions of the comparison on the Mac, with the answers of the L4 run."""
    direct = [json.loads(line) for line in (run_dir / "answers_direct.jsonl").open()][:8]
    instruction = [json.loads(line) for line in (run_dir / "answers_instruction.jsonl").open()]
    random.seed(1)
    instruction = random.sample(instruction, 40)[:20]
    keep = ("text", "history_id", "kind", "answer", "probabilities")
    return [{"phrasing": name, **{key: record[key] for key in keep}} for name, rows in (("direct", direct), ("instruction", instruction)) for record in rows]  # fmt: skip


def load(
    run_cfg: dict[str, Any], device: str, dtype: str, attention: str, *, use_kernels: bool | None = None
) -> tuple[Any, Any]:
    """`use_kernels`: the kernels of the Hub. None leaves the choice to transformers, which uses them when the package
    `kernels` is installed."""
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    source = {"pretrained_model_name_or_path": run_cfg["model"]["llm_id"], "revision": run_cfg["model"]["revision"]}
    options = {} if use_kernels is None else {"use_kernels": use_kernels}
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        **source, dtype=getattr(torch, dtype), attn_implementation=attention, **options
    )
    return model.to(device).eval().requires_grad_(False), AutoProcessor.from_pretrained(**source)


def last_token(model: Any, processor: Any, prompt: Prompt, split_dir: Path, fps: float) -> dict[str, Any]:
    """Everything about the next token of one prompt, without padding."""
    import torch

    clips = [load_clip(split_dir, prompt.clip_id)] if prompt.clip_id else []
    inputs = processor(
        text=[_chat_text(processor, prompt)], return_tensors="pt", **(video_arguments(clips, fps) if clips else {})
    ).to(model.device)
    with torch.inference_mode():
        out = model(**inputs, output_hidden_states=True, logits_to_keep=1)
    probabilities = out.logits[0, -1].float().softmax(-1).cpu()
    top = probabilities.topk(5)
    groups = answer_tokens(processor, PLACES)
    return {
        "words": [float(probabilities[group].sum()) for group in groups],
        "top5": [[processor.tokenizer.decode([int(i)]), float(p)] for p, i in zip(top.values, top.indices, strict=True)],
        "input_ids": inputs["input_ids"][0].tolist(),
        "hidden_norms": [float(h[0, -1].float().norm()) for h in out.hidden_states],
        "pixel_mean": float(inputs["pixel_values_videos"].float().mean()) if clips else None,
    }


def visual_tokens(model: Any, processor: Any, clip_id: str, split_dir: Path, fps: float) -> dict[str, list[float]]:
    import torch

    inputs = processor.video_processor(return_tensors="pt", **video_arguments([load_clip(split_dir, clip_id)], fps))
    with torch.inference_mode():
        tokens = model.get_video_features(
            inputs["pixel_values_videos"].to(model.device), inputs["video_grid_thw"].to(model.device)
        ).pooler_output[0].float().cpu()
    return {"norms": tokens.norm(dim=-1).tolist(), "mean": tokens.mean(dim=0).tolist()}


def fingerprint(model: Any, processor: Any, questions: list[dict[str, Any]], split_dir: Path, fps: float) -> dict[str, Any]:
    prompts = [Prompt(q["text"], q["history_id"]) for q in questions]
    different_clips = list(dict.fromkeys(prompt.clip_id for prompt in prompts))
    return {
        "questions": [last_token(model, processor, prompt, split_dir, fps) for prompt in prompts],
        "without_video": [last_token(model, processor, Prompt(p.text, None), split_dir, fps) for p in prompts[:N_BLIND]],
        "visual_tokens": [visual_tokens(model, processor, clip_id, split_dir, fps) for clip_id in different_clips[:N_CLIPS]],
    }


def compare(found: dict[str, Any], reference: dict[str, Any], questions: list[dict[str, Any]]) -> dict[str, Any]:
    """How far a fingerprint lies from the reference. Answers count among the three words, as in the run."""

    def answers(rows: list[dict[str, Any]]) -> np.ndarray:
        return np.array([int(np.argmax(row["words"])) for row in rows])

    mine, theirs = found["questions"], reference["questions"]
    cosine = []
    for a, b in zip(found["visual_tokens"], reference["visual_tokens"], strict=True):
        x, y = np.array(a["mean"]), np.array(b["mean"])
        cosine.append(float(x @ y / np.linalg.norm(x) / np.linalg.norm(y)))
    return {
        "same_input_ids": all(a["input_ids"] == b["input_ids"] for a, b in zip(mine, theirs, strict=True)),
        "pixel_mean_difference": max(abs(a["pixel_mean"] - b["pixel_mean"]) for a, b in zip(mine, theirs, strict=True)),
        "same_answer_as_reference": float(np.mean(answers(mine) == answers(theirs))),
        "right": float(np.mean(answers(mine) == np.array([q["answer"] for q in questions]))),
        "mass_of_the_words": float(np.mean([sum(row["words"]) for row in mine])),
        "without_video_same_answer": float(np.mean(answers(found["without_video"]) == answers(reference["without_video"]))),
        "without_video_mass": float(np.mean([sum(row["words"]) for row in found["without_video"]])),
        "visual_mean_cosine": cosine,
        "visual_norm_ratio": [
            float(np.mean(a["norms"]) / np.mean(b["norms"]))
            for a, b in zip(found["visual_tokens"], reference["visual_tokens"], strict=True)
        ],
        # Per layer: length of the last hidden state here divided by the one of the reference, first question.
        "hidden_norm_ratio_per_layer": [
            round(a / b, 4) for a, b in zip(mine[0]["hidden_norms"], theirs[0]["hidden_norms"], strict=True)
        ],
    }


def environment() -> dict[str, Any]:
    import torch
    import transformers

    info: dict[str, Any] = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__}
    if torch.cuda.is_available():
        info |= {
            "gpu": torch.cuda.get_device_name(),
            "cuda": torch.version.cuda,
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
        }
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("configs/gate_b3_qwen35_diagnose.yaml"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/b3/qwen35/diagnose"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--write-reference", type=Path, metavar="RUN_DIR", help="on the Mac: the run whose questions to use")
    ap.add_argument("--variants", nargs="*", help="only these variants")
    ap.add_argument("--report-name", default="diagnose.json")
    args = ap.parse_args()
    run_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    split_dir = dataset_dir(load_b3_config(Path(run_cfg["dataset_config"]))) / "splits/val"
    fps = run_cfg["model"]["shown_fps"]

    if args.write_reference:
        questions = select_questions(args.write_reference)
        model, processor = load(run_cfg, args.device, "bfloat16", "sdpa")
        reference = {"environment": environment(), "device": args.device, "questions_asked": questions}
        reference |= fingerprint(model, processor, questions, split_dir, fps)
        REFERENCE.write_text(json.dumps(reference) + "\n", encoding="utf-8")
        print(f"[b3-diagnose] reference with {len(questions)} questions written to {REFERENCE}", flush=True)
        return

    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    questions = reference["questions_asked"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"environment": environment(), "reference_environment": reference["environment"], "variants": {}}
    for name, dtype, attention, batch_size in VARIANTS:
        if args.variants and name not in args.variants:
            continue
        model, processor = load(run_cfg, args.device, dtype, attention)
        found = fingerprint(model, processor, questions, split_dir, fps)
        if batch_size > 1:
            # The way of the B3.3 run: prompts of equal length together. Only the word probabilities come from the batch;
            # the top 5 tokens and hidden states stay those of one question at a time.
            words, _ = answer_probabilities(
                model, processor, [Prompt(q["text"], q["history_id"]) for q in questions], PLACES,
                split_dir=split_dir, fps=fps, batch_size=batch_size,
            )["first_token"]  # fmt: skip
            for row, value in zip(found["questions"], words.tolist(), strict=True):
                row["words"] = value
            found["from_the_batch"] = "word probabilities only"
        result = compare(found, reference, questions)
        result["same_answer_as_l4_run"] = float(np.mean([
            int(np.argmax(row["words"])) == int(np.argmax(q["probabilities"])) for row, q in zip(found["questions"], questions, strict=True)
        ]))  # fmt: skip
        result["top5_first_questions"] = [row["top5"] for row in found["questions"][:3]]
        report["variants"][name] = {"result": result, "fingerprint": found}
        print(f"[b3-diagnose] {name}: {json.dumps({k: v for k, v in result.items() if k != 'top5_first_questions'})}", flush=True)
        (args.out_dir / args.report_name).write_text(json.dumps(report) + "\n", encoding="utf-8")
        del model
        import torch

        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
