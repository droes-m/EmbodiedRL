"""Gate 5: Unseen task-family transfer (planar_reach -> planar_push) & general coding retention.

Evaluates three checkpoints of the same base model (greedy N=1, zero training):
  1. baseline        (unmodified Qwen3-1.7B-4bit)
  2. rft_sft         (Rejection-Sampling SFT adapters from Gate 4)
  3. online_dr_grpo  (Dr. GRPO step_0025 adapters from Gate 3)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import mlx.core as mx

from embodied_rl.eval.evaluator import evaluate_controller
from embodied_rl.sandbox.ast_check import extract_code
from embodied_rl.sandbox.seatbelt import SANDBOX_EXEC, _build_seatbelt_profile
from embodied_rl.tasks import generate_task
from embodied_rl.train import GRPOConfig, MLXGRPOTrainer


RETENTION_PROBLEMS: list[dict[str, str]] = [
    {
        "id": "two_sum",
        "prompt": (
            "Write a Python function `two_sum(nums: list[int], target: int) -> tuple[int, int] | None` "
            "that returns the indices `(i, j)` with `i < j` such that `nums[i] + nums[j] == target`, "
            "or `None` if no pair exists. Put your solution in a ```python``` block."
        ),
        "tests": (
            "assert two_sum([2, 7, 11, 15], 9) == (0, 1)\n"
            "assert two_sum([3, 2, 4], 6) == (1, 2)\n"
            "assert two_sum([1, 2, 3], 10) is None\n"
        ),
    },
    {
        "id": "merge_intervals",
        "prompt": (
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
            "that merges all overlapping intervals and returns them sorted by start. "
            "Put your solution in a ```python``` block."
        ),
        "tests": (
            "assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]\n"
            "assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]\n"
            "assert merge_intervals([]) == []\n"
        ),
    },
    {
        "id": "is_balanced",
        "prompt": (
            "Write a Python function `is_balanced(s: str) -> bool` that returns True iff the brackets "
            "`()`, `[]`, `{}` in string `s` are properly matched and nested (ignore other chars). "
            "Put your solution in a ```python``` block."
        ),
        "tests": (
            "assert is_balanced('([{}])') is True\n"
            "assert is_balanced('([)]') is False\n"
            "assert is_balanced('a+(b*[c-d])') is True\n"
            "assert is_balanced('(((') is False\n"
        ),
    },
    {
        "id": "flatten",
        "prompt": (
            "Write a Python function `flatten(nested: list) -> list` that recursively flattens "
            "arbitrarily nested lists into a single flat list. Put your solution in a ```python``` block."
        ),
        "tests": (
            "assert flatten([1, [2, [3, 4], 5], []]) == [1, 2, 3, 4, 5]\n"
            "assert flatten([]) == []\n"
            "assert flatten([[1], [[2]], 3]) == [1, 2, 3]\n"
        ),
    },
    {
        "id": "rle_encode",
        "prompt": (
            "Write a Python function `rle_encode(s: str) -> list[tuple[str, int]]` that performs "
            "run-length encoding on string `s` (e.g. `'aaabbc'` -> `[('a', 3), ('b', 2), ('c', 1)]`). "
            "Put your solution in a ```python``` block."
        ),
        "tests": (
            "assert rle_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]\n"
            "assert rle_encode('') == []\n"
            "assert rle_encode('x') == [('x', 1)]\n"
        ),
    },
    {
        "id": "longest_unique_sub",
        "prompt": (
            "Write a Python function `longest_unique_len(s: str) -> int` returning the length of "
            "the longest substring of `s` without repeating characters. "
            "Put your solution in a ```python``` block."
        ),
        "tests": (
            "assert longest_unique_len('abcabcbb') == 3\n"
            "assert longest_unique_len('bbbbb') == 1\n"
            "assert longest_unique_len('pwwkew') == 3\n"
            "assert longest_unique_len('') == 0\n"
        ),
    },
    {
        "id": "matrix_transpose",
        "prompt": (
            "Write a Python function `transpose(mat: list[list[int]]) -> list[list[int]]` that returns "
            "the transpose of a rectangular 2D list (return `[]` for `[]`). "
            "Put your solution in a ```python``` block."
        ),
        "tests": (
            "assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\n"
            "assert transpose([[1]]) == [[1]]\n"
            "assert transpose([]) == []\n"
        ),
    },
    {
        "id": "gcd_list",
        "prompt": (
            "Write a Python function `gcd_list(nums: list[int]) -> int` returning the greatest common "
            "divisor of a non-empty list of positive integers. Put your solution in a ```python``` block."
        ),
        "tests": (
            "assert gcd_list([12, 18, 24]) == 6\n"
            "assert gcd_list([7, 13]) == 1\n"
            "assert gcd_list([15]) == 15\n"
        ),
    },
    {
        "id": "invert_dict",
        "prompt": (
            "Write a Python function `invert_dict(d: dict) -> dict` that maps each value in `d` "
            "to a sorted list of keys that had that value. Put your solution in a ```python``` block."
        ),
        "tests": (
            "assert invert_dict({'b': 1, 'a': 1, 'c': 2}) == {1: ['a', 'b'], 2: ['c']}\n"
            "assert invert_dict({}) == {}\n"
        ),
    },
    {
        "id": "word_freq",
        "prompt": (
            "Write a Python function `top_k_words(text: str, k: int) -> list[str]` that lowercases "
            "whitespace-separated words, counts frequencies, and returns the top `k` words sorted by "
            "descending count then alphabetically. Put your solution in a ```python``` block."
        ),
        "tests": (
            "assert top_k_words('Apple banana apple orange banana apple', 2) == ['apple', 'banana']\n"
            "assert top_k_words('b a c a b', 2) == ['a', 'b']\n"
        ),
    },
    {
        "id": "point_in_circle",
        "prompt": (
            "Write a Python function `points_inside(pts: list[tuple[float, float]], cx: float, cy: float, r: float) -> int` "
            "returning how many points are inside or on the circle centered at `(cx, cy)` with radius `r`. "
            "Put your solution in a ```python``` block."
        ),
        "tests": (
            "assert points_inside([(0, 0), (1, 0), (2, 0)], 0, 0, 1.0) == 2\n"
            "assert points_inside([(3, 4)], 0, 0, 5.0) == 1\n"
        ),
    },
    {
        "id": "normalize_vec",
        "prompt": (
            "Write a Python function `normalize(vec: list[float]) -> list[float]` that returns the "
            "L2-normalized vector, or a zero vector of the same length if the norm is 0. "
            "Put your solution in a ```python``` block."
        ),
        "tests": (
            "out = normalize([3.0, 4.0])\n"
            "assert abs(out[0] - 0.6) < 1e-6 and abs(out[1] - 0.8) < 1e-6\n"
            "assert normalize([0.0, 0.0]) == [0.0, 0.0]\n"
        ),
    },
]


def _run_python_unit_test_sandboxed(code: str, tests: str) -> bool:
    script = f"{code}\n\n{tests}\n"
    cmd = [sys.executable, "-I", "-c", script]
    profile_path: Path | None = None
    try:
        if sys.platform == "darwin" and os.path.exists(SANDBOX_EXEC):
            fd, p = tempfile.mkstemp(prefix="embodied_ret_", suffix=".sb")
            with os.fdopen(fd, "w") as f:
                f.write(_build_seatbelt_profile())
            profile_path = Path(p)
            cmd = [SANDBOX_EXEC, "-f", p, *cmd]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=2.0,
            cwd="/tmp",
            env={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1"},
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        if profile_path is not None:
            profile_path.unlink(missing_ok=True)


def evaluate_model(
    name: str,
    model_id: str,
    adapter_path: Path | None,
    push_tasks: list,
    max_tokens: int,
) -> dict:
    print(f"\n=== Evaluating {name} ===", flush=True)
    trainer = MLXGRPOTrainer(GRPOConfig(model_id=model_id, grad_checkpoint=False))
    if adapter_path is not None:
        trainer.load_adapters(adapter_path)

    # 1. Unseen task-family transfer: planar_reach -> planar_push
    t0 = time.perf_counter()
    push_rewards, push_valids, push_succs = [], [], []
    for spec in push_tasks:
        sample = trainer.generate_group(
            spec.prompt, group_size=1, max_tokens=max_tokens, temperature=0.0
        )[0]
        res = evaluate_controller(sample.completion_text, spec)
        push_rewards.append(res.mean_reward)
        push_valids.append(1.0 if res.valid else 0.0)
        push_succs.append(res.success_rate)
    push_s = time.perf_counter() - t0

    # 2. General Python coding retention (12 problems)
    t1 = time.perf_counter()
    passed = 0
    per_prob = {}
    for prob in RETENTION_PROBLEMS:
        sample = trainer.generate_group(
            prob["prompt"], group_size=1, max_tokens=512, temperature=0.0
        )[0]
        code = extract_code(sample.completion_text)
        ok = _run_python_unit_test_sandboxed(code, prob["tests"])
        per_prob[prob["id"]] = ok
        passed += int(ok)
    ret_s = time.perf_counter() - t1

    del trainer
    mx.clear_cache()

    out = {
        "planar_push_transfer": {
            "mean_reward": round(sum(push_rewards) / len(push_rewards), 4),
            "valid_rate": round(sum(push_valids) / len(push_valids), 4),
            "success_rate": round(sum(push_succs) / len(push_succs), 4),
            "seconds": round(push_s, 1),
        },
        "python_retention": {
            "passed": passed,
            "total": len(RETENTION_PROBLEMS),
            "pass_rate": round(passed / len(RETENTION_PROBLEMS), 4),
            "seconds": round(ret_s, 1),
            "per_problem": per_prob,
        },
    }
    print(
        f"  Push transfer: valid={100*out['planar_push_transfer']['valid_rate']:5.1f}% "
        f"mean_r={out['planar_push_transfer']['mean_reward']:6.3f} "
        f"succ={100*out['planar_push_transfer']['success_rate']:5.1f}% ({push_s:.1f}s)",
        flush=True,
    )
    print(
        f"  Python retent: {passed}/{len(RETENTION_PROBLEMS)} "
        f"({100*out['python_retention']['pass_rate']:5.1f}%) ({ret_s:.1f}s)",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 5: Unseen task transfer & coding retention.")
    parser.add_argument("--model", default="mlx-community/Qwen3-1.7B-4bit")
    parser.add_argument(
        "--rl-checkpoint",
        type=Path,
        default=Path("runs/20261211_105954_gate3_reach_30s/checkpoints/step_0025.safetensors"),
    )
    parser.add_argument(
        "--rft-checkpoint",
        type=Path,
        default=Path("runs/20261211_113431_gate4_ab/rft_adapters.safetensors"),
    )
    parser.add_argument("--n-push", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=768)
    args = parser.parse_args()

    out_dir = Path("runs") / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_gate5_transfer_retention"
    out_dir.mkdir(parents=True, exist_ok=True)

    push_tasks = [
        generate_task("planar_push", seed=90000 + i, split="test_ood", k_eval_seeds=3)
        for i in range(args.n_push)
    ]

    summary = {}
    summary["baseline"] = evaluate_model("baseline", args.model, None, push_tasks, args.max_tokens)
    summary["rft_sft"] = evaluate_model("rft_sft", args.model, args.rft_checkpoint, push_tasks, args.max_tokens)
    summary["online_dr_grpo"] = evaluate_model(
        "online_dr_grpo", args.model, args.rl_checkpoint, push_tasks, args.max_tokens
    )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n================ GATE 5 SUMMARY ================", flush=True)
    print(
        f"{'Model':16s} | {'Push val%':>9s} {'Push rew':>9s} {'Push suc':>9s} | {'Py Retain':>10s}",
        flush=True,
    )
    print("-" * 64, flush=True)
    for name, d in summary.items():
        pt = d["planar_push_transfer"]
        pr = d["python_retention"]
        print(
            f"{name:16s} | {100*pt['valid_rate']:8.1f}% {pt['mean_reward']:9.3f} {100*pt['success_rate']:8.1f}% | "
            f"{pr['passed']:2d}/{pr['total']} ({100*pr['pass_rate']:4.0f}%)",
            flush=True,
        )
    print(f"\nSaved to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
