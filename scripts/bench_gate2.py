"""Gate 2: Zero-shot baseline benchmark comparing candidate <4B models on PlanarReach & PlanarPush.

Evaluates greedy (T=0.0) and sampled (T=0.8) generations on identical validation tasks,
measuring valid code rate, success rate (greedy & pass@N), reward distribution,
within-prompt reward variance (critical for GRPO signal), error breakdown, tok/s, and RAM.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import time
from datetime import datetime
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from embodied_rl.eval.evaluator import evaluate_controller
from embodied_rl.tasks import generate_task


DEFAULT_MODELS = [
    "mlx-community/Qwen3-1.7B-4bit",
    "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit",
]


def _format_prompt(tokenizer, user_prompt: str, enable_thinking: bool = False) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert robotics control engineer. You may reason briefly about "
                    "the physics and control law before providing a complete Python `Controller` "
                    "class in a fenced ```python``` block."
                ),
            },
            {"role": "user", "content": user_prompt},
        ]
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    return user_prompt


def benchmark_model(
    model_id: str,
    tasks: list,
    *,
    n_samples: int,
    max_tokens: int,
    temperature: float,
    out_jsonl: Path,
    enable_thinking: bool = False,
) -> dict:
    mx.reset_peak_memory()
    t_load = time.perf_counter()
    model, tokenizer = load(model_id)
    load_s = time.perf_counter() - t_load

    greedy_sampler = make_sampler(temp=0.0)
    stoch_sampler = make_sampler(temp=temperature, top_p=0.95)

    total_toks = 0
    total_gen_s = 0.0
    by_family: dict[str, dict] = {}
    unique_families = list(dict.fromkeys(spec.family for spec in tasks))

    for family in unique_families:
        by_family[family] = {
            "tasks": 0,
            "greedy_valid": 0,
            "greedy_success": 0,
            "greedy_rewards": [],
            "sample_total": 0,
            "sample_valid": 0,
            "sample_success": 0,
            "sample_rewards": [],
            "pass_at_n": 0,
            "nonzero_var_prompts": 0,
            "prompt_stds": [],
            "errors": collections.Counter(),
            "error_examples": [],
        }

    print(f"\n=== Benchmarking {model_id} (loaded in {load_s:.2f}s) ===", flush=True)

    with out_jsonl.open("a") as log_f:
        for spec in tasks:
            fam = by_family[spec.family]
            fam["tasks"] += 1
            formatted = _format_prompt(tokenizer, spec.prompt, enable_thinking=enable_thinking)

            # 1. Greedy generation (N=1)
            t0 = time.perf_counter()
            g_text = generate(
                model,
                tokenizer,
                prompt=formatted,
                max_tokens=max_tokens,
                sampler=greedy_sampler,
                verbose=False,
            )
            dt = time.perf_counter() - t0
            g_toks = len(tokenizer.encode(g_text, add_special_tokens=False))
            total_toks += g_toks
            total_gen_s += dt

            g_res = evaluate_controller(g_text, spec)
            fam["greedy_valid"] += int(g_res.valid)
            fam["greedy_success"] += int(g_res.success_rate >= 1.0)
            fam["greedy_rewards"].append(g_res.mean_reward)
            log_f.write(
                json.dumps(
                    {
                        "model": model_id,
                        "task_id": spec.task_id,
                        "family": spec.family,
                        "mode": "greedy",
                        "sample_idx": 0,
                        "tokens": g_toks,
                        "gen_s": round(dt, 3),
                        "valid": g_res.valid,
                        "mean_reward": g_res.mean_reward,
                        "success_rate": g_res.success_rate,
                        "error_type": g_res.error_type,
                        "error_message": g_res.error_message,
                        "completion": g_text,
                    }
                )
                + "\n"
            )

            # 2. Sampled generations (N=n_samples)
            s_rewards: list[float] = []
            any_solved = False
            for idx in range(n_samples):
                t0 = time.perf_counter()
                s_text = generate(
                    model,
                    tokenizer,
                    prompt=formatted,
                    max_tokens=max_tokens,
                    sampler=stoch_sampler,
                    verbose=False,
                )
                dt = time.perf_counter() - t0
                s_toks = len(tokenizer.encode(s_text, add_special_tokens=False))
                total_toks += s_toks
                total_gen_s += dt

                s_res = evaluate_controller(s_text, spec)
                fam["sample_total"] += 1
                fam["sample_valid"] += int(s_res.valid)
                fam["sample_success"] += int(s_res.success_rate >= 1.0)
                fam["sample_rewards"].append(s_res.mean_reward)
                s_rewards.append(s_res.mean_reward)
                if s_res.success_rate >= 1.0:
                    any_solved = True
                if not s_res.valid:
                    err_key = s_res.error_type or "unknown"
                    fam["errors"][err_key] += 1
                    if len(fam["error_examples"]) < 5:
                        fam["error_examples"].append(
                            f"{err_key}: {(s_res.error_message or '')[:100]}"
                        )

                log_f.write(
                    json.dumps(
                        {
                            "model": model_id,
                            "task_id": spec.task_id,
                            "family": spec.family,
                            "mode": "sampled",
                            "sample_idx": idx,
                            "tokens": s_toks,
                            "gen_s": round(dt, 3),
                            "valid": s_res.valid,
                            "mean_reward": s_res.mean_reward,
                            "success_rate": s_res.success_rate,
                            "error_type": s_res.error_type,
                            "error_message": s_res.error_message,
                            "completion": s_text,
                        }
                    )
                    + "\n"
                )
            log_f.flush()

            mean_sr = sum(s_rewards) / len(s_rewards)
            std_sr = math.sqrt(sum((r - mean_sr) ** 2 for r in s_rewards) / len(s_rewards))
            fam["prompt_stds"].append(std_sr)
            if (max(s_rewards) - min(s_rewards)) > 1e-4:
                fam["nonzero_var_prompts"] += 1
            if any_solved:
                fam["pass_at_n"] += 1

            print(
                f"  {spec.task_id:22s} | greedy={g_res.mean_reward:6.3f} (v={int(g_res.valid)}) | "
                f"sampled mean={mean_sr:6.3f} std={std_sr:.3f} max={max(s_rewards):6.3f} "
                f"valid={sum(1 for r in s_rewards if r > -1.0)}/{n_samples}",
                flush=True,
            )

    peak_gb = mx.get_peak_memory() / (1024**3)
    tok_per_s = total_toks / max(total_gen_s, 1e-6)

    # Free Metal memory before next model
    del model, tokenizer
    mx.clear_cache()

    summary = {
        "model": model_id,
        "load_s": round(load_s, 2),
        "tok_per_s": round(tok_per_s, 1),
        "total_tokens": total_toks,
        "peak_metal_gb": round(peak_gb, 2),
        "families": {},
    }
    for family, fam in by_family.items():
        n_t = max(fam["tasks"], 1)
        n_s = max(fam["sample_total"], 1)
        summary["families"][family] = {
            "greedy_valid_pct": round(100.0 * fam["greedy_valid"] / n_t, 1),
            "greedy_success_pct": round(100.0 * fam["greedy_success"] / n_t, 1),
            "greedy_mean_reward": round(sum(fam["greedy_rewards"]) / n_t, 3),
            "sample_valid_pct": round(100.0 * fam["sample_valid"] / n_s, 1),
            "sample_success_pct": round(100.0 * fam["sample_success"] / n_s, 1),
            "sample_mean_reward": round(sum(fam["sample_rewards"]) / n_s, 3),
            "sample_max_reward": round(max(fam["sample_rewards"]), 3),
            f"pass_at_{n_samples}_pct": round(100.0 * fam["pass_at_n"] / n_t, 1),
            "nonzero_var_prompts_pct": round(100.0 * fam["nonzero_var_prompts"] / n_t, 1),
            "mean_within_prompt_std": round(sum(fam["prompt_stds"]) / n_t, 3),
            "errors": dict(fam["errors"]),
            "error_examples": fam["error_examples"],
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 2 zero-shot A/B benchmark for <4B MLX models.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument(
        "--families",
        nargs="+",
        choices=["planar_reach", "planar_push", "two_link_arm", "arm3d_reach", "arm3d_peg_in_hole"],
        default=["planar_reach", "planar_push"],
    )
    parser.add_argument("--n-tasks", type=int, default=3, help="Validation tasks per family.")
    parser.add_argument("--n-samples", type=int, default=4, help="Stochastic samples per task.")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temp", type=float, default=0.8)
    args = parser.parse_args()

    run_dir = Path("runs") / f"gate2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = run_dir / "rollouts.jsonl"

    tasks = []
    for fam in args.families:
        for i in range(args.n_tasks):
            tasks.append(generate_task(fam, seed=1000 + i, split="val", k_eval_seeds=3))

    summaries = []
    for model_id in args.models:
        s = benchmark_model(
            model_id,
            tasks,
            n_samples=args.n_samples,
            max_tokens=args.max_tokens,
            temperature=args.temp,
            out_jsonl=out_jsonl,
        )
        summaries.append(s)

    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2))

    print("\n================ GATE 2 SUMMARY ================", flush=True)
    for s in summaries:
        print(
            f"\nModel: {s['model']} | {s['tok_per_s']} tok/s | Peak Metal: {s['peak_metal_gb']} GB",
            flush=True,
        )
        for fam, m in s["families"].items():
            print(
                f"  {fam:12s} | valid={m['sample_valid_pct']:5.1f}% | "
                f"succ={m['sample_success_pct']:5.1f}% | pass@{args.n_samples}={m[f'pass_at_{args.n_samples}_pct']:5.1f}% | "
                f"mean_r={m['sample_mean_reward']:6.3f} | max_r={m['sample_max_reward']:6.3f} | "
                f"var_prompts={m['nonzero_var_prompts_pct']:5.1f}% (std={m['mean_within_prompt_std']:.3f})",
                flush=True,
            )
            if m["errors"]:
                print(f"    errors: {m['errors']}", flush=True)
                for ex in m["error_examples"][:2]:
                    print(f"      - {ex}", flush=True)
    print(f"\nSaved full logs to: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
