#!/usr/bin/env python3
"""Before B3.4: do the fast kernels of Qwen3.5 work on the L4, how much faster are they, and do the answers stay the same?

Without them Qwen3.5 computes its linear attention and short convolution with a slow PyTorch reference. Each variant runs
in its own process, because transformers chooses the implementation when it imports the model code:

- `torch`: the reference, as in the B3.3 runs (`fla` and `causal_conv1d` cannot be imported).
- `fla`: the package flash-linear-attention, which transformers uses for the linear attention when it is installed.
- `hub`: the kernels of the Hugging Face Hub (`kernels-community`), for linear attention and convolution.

Per variant: the 28 reference questions (`configs/b3_qwen35_reference.json`), the time per question, and the time, loss
and gradient of a LoRA training step. The summary compares every variant with `torch` on the same GPU.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import yaml

VARIANTS = {  # name: (modules that may not be imported, kernels of the Hub)
    "torch": (("fla", "causal_conv1d"), False),
    "fla": (("causal_conv1d",), False),
    "hub": (("fla", "causal_conv1d"), True),
}
TRAIN_STEPS, WARMUP_STEPS = 5, 2
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj)"


def block_imports(modules: tuple[str, ...]) -> None:
    """Python raises ImportError for a module set to None, so transformers takes its PyTorch path."""
    for name in modules:
        sys.modules[name] = None  # type: ignore[assignment]


class FallbackWarnings(logging.Handler):
    """Collects the warnings of transformers that a function falls back to its PyTorch reference."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if "falling back" in message or "kernel" in message.lower():
            self.messages.append(message[:300])


def synchronize(device: str) -> None:
    import torch

    if device == "cuda":
        torch.cuda.synchronize()


def time_questions(model: Any, processor: Any, questions: list[dict[str, Any]], split_dir: Path, fps: float, device: str) -> dict[str, float]:
    """Twice the 28 questions in batches of equal length, as in the B3.3 run. The first round also compiles kernels."""
    from embodied_rl.b3.qwen35 import Prompt, answer_probabilities
    from embodied_rl.b3.questions import PLACES

    prompts = [Prompt(q["text"], q["history_id"]) for q in questions]
    seconds = []
    for _ in range(2):
        synchronize(device)
        started = time.perf_counter()
        answer_probabilities(model, processor, prompts, PLACES, split_dir=split_dir, fps=fps, batch_size=8)
        synchronize(device)
        seconds.append(time.perf_counter() - started)
    return {"first_round_s": seconds[0], "ms_per_question": 1000 * seconds[1] / len(prompts)}


def train_steps(model: Any, processor: Any, questions: list[dict[str, Any]], split_dir: Path, fps: float, device: str) -> dict[str, Any]:
    """LoRA on the language model, two questions of equal length, loss on the right answer word."""
    import torch
    from peft import LoraConfig, get_peft_model

    from embodied_rl.b3.qwen35 import Prompt, _chat_text, answer_tokens, load_clip, video_arguments
    from embodied_rl.b3.questions import PLACES

    texts = [_chat_text(processor, Prompt(q["text"], q["history_id"])) for q in questions]
    lengths = [len(processor.tokenizer.encode(text)) for text in texts]
    pair = next([i, j] for i in range(len(texts)) for j in range(i + 1, len(texts)) if lengths[i] == lengths[j])
    clips = [load_clip(split_dir, questions[i]["history_id"]) for i in pair]
    inputs = processor(text=[texts[i] for i in pair], return_tensors="pt", **video_arguments(clips, fps)).to(device)
    words = answer_tokens(processor, PLACES)
    target = torch.tensor([words[questions[i]["answer"]][0] for i in pair], device=device)

    torch.manual_seed(0)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=LORA_TARGETS))
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    seconds, first = [], {}
    for step in range(WARMUP_STEPS + TRAIN_STEPS):
        synchronize(device)
        started = time.perf_counter()
        logits = model(**inputs, logits_to_keep=1).logits[:, -1].float()
        loss = torch.nn.functional.cross_entropy(logits, target)
        loss.backward()
        synchronize(device)
        seconds.append(time.perf_counter() - started)
        if step == 0:  # Same LoRA start and same batch in every variant: these must agree.
            first = {"loss": float(loss), "grad_norm": float(torch.norm(torch.stack([p.grad.float().norm() for p in trainable])))}
        for p in trainable:
            p.grad = None
    return {
        "questions": pair,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "first_step_s": seconds[0],
        "step_s": float(np.median(seconds[WARMUP_STEPS:])),
        **first,
    }


def run_variant(name: str, run_cfg: dict[str, Any], args: argparse.Namespace) -> None:
    blocked, hub = VARIANTS[name]
    block_imports(blocked)
    handler = FallbackWarnings()
    logging.getLogger("transformers").addHandler(handler)

    import torch

    import diagnose_b3_qwen35 as diagnose
    from embodied_rl.b3.dataset import dataset_dir
    from embodied_rl.b3.scenes import load_b3_config

    split_dir = dataset_dir(load_b3_config(Path(run_cfg["dataset_config"]))) / "splits/val"
    fps = run_cfg["model"]["shown_fps"]
    reference = json.loads(diagnose.REFERENCE.read_text(encoding="utf-8"))
    questions = reference["questions_asked"]

    started = time.perf_counter()
    model, processor = diagnose.load(run_cfg, args.device, "bfloat16", "sdpa", use_kernels=hub)
    report: dict[str, Any] = {"variant": name, "environment": diagnose.environment(), "load_s": time.perf_counter() - started}
    found = diagnose.fingerprint(model, processor, questions, split_dir, fps)
    report["answers"] = [row["words"] for row in found["questions"]]
    report["compared_with_mac"] = {
        key: value for key, value in diagnose.compare(found, reference, questions).items() if key != "hidden_norm_ratio_per_layer"
    }  # fmt: skip
    report["inference"] = time_questions(model, processor, questions, split_dir, fps, args.device)
    if hub:  # The kernels of the Hub choose per mode; the model was kernelized for inference.
        from kernels import Mode

        model.set_use_kernels(True, mode=Mode.TRAINING)
    report["training"] = train_steps(model, processor, questions, split_dir, fps, args.device)
    report["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9 if args.device == "cuda" else None
    report["fallback_warnings"] = sorted(set(handler.messages))
    (args.out_dir / f"kernels_{name}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[b3-kernels] {name}: {json.dumps(summary_line(report))}", flush=True)


def summary_line(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "same_answer_as_mac": report["compared_with_mac"]["same_answer_as_reference"],
        "ms_per_question": round(report["inference"]["ms_per_question"], 1),
        "train_step_s": round(report["training"]["step_s"], 3),
        "loss": round(report["training"]["loss"], 4),
        "fallback_warnings": len(report["fallback_warnings"]),
    }


def summarize(names: list[str], out_dir: Path, errors: dict[str, str]) -> dict[str, Any]:
    """Every variant against `torch`: speed-up and how far answers, loss and gradient move."""
    reports = {name: json.loads((out_dir / f"kernels_{name}.json").read_text()) for name in names if name not in errors}
    summary: dict[str, Any] = {"errors": errors, "variants": {name: summary_line(r) for name, r in reports.items()}}
    base = reports.get("torch")
    if base is not None:
        for name, report in reports.items():
            a, b = np.array(report["answers"]), np.array(base["answers"])
            summary["variants"][name] |= {
                "inference_speedup": base["inference"]["ms_per_question"] / report["inference"]["ms_per_question"],
                "training_speedup": base["training"]["step_s"] / report["training"]["step_s"],
                "same_answer_as_torch": float(np.mean(a.argmax(1) == b.argmax(1))),
                "max_word_probability_change": float(np.abs(a - b).max()),
                "loss_change": report["training"]["loss"] - base["training"]["loss"],
                "grad_norm_ratio": report["training"]["grad_norm"] / base["training"]["grad_norm"],
            }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("configs/gate_b3_qwen35_kernels.yaml"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/b3/qwen35/kernels"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--variant", choices=VARIANTS, help="one variant in this process; without it, all in their own")
    args = ap.parse_args()
    run_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.variant:
        run_variant(args.variant, run_cfg, args)
        return

    names, errors = list(run_cfg["kernel_variants"]), {}
    for name in names:
        command = [sys.executable, __file__, "--variant", name, "--config", str(args.config), "--out-dir", str(args.out_dir), "--device", args.device]
        result = subprocess.run(command, check=False)
        if result.returncode != 0:  # One variant that fails must not hide the others.
            errors[name] = f"exit code {result.returncode}"
    summary = summarize(names, args.out_dir, errors)
    (args.out_dir / "kernels.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[b3-kernels] summary: {json.dumps(summary)}", flush=True)
    if "torch" in errors:
        raise RuntimeError("The reference variant failed, so nothing can be compared.")


if __name__ == "__main__":
    main()
