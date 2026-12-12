"""Gate 4: Compute-matched A/B comparison on held-out ID and OOD splits.

Compares on identical unseen tasks (seeds 70000+ test_id, 80000+ test_ood):
  1. Baseline (Zero-Shot Greedy, N=1)
  2. Best-of-N (N=4, N=8 inference-time search, 0 training)
  3. Rejection-Sampling SFT (RFT: QLoRA SFT on top-scoring rollouts from the exact same
     120-rollout budget as Gate 3 Dr. GRPO)
  4. Online Dr. GRPO (trained LoRA checkpoint from Gate 3)
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import mlx.core as mx

from embodied_rl.eval.evaluator import evaluate_controller
from embodied_rl.tasks import generate_task
from embodied_rl.train import GRPOConfig, MLXGRPOTrainer, SFTExample, run_sft_epoch


def _eval_greedy(
    trainer: MLXGRPOTrainer,
    tasks: list,
    *,
    max_tokens: int,
    reward_mode: str = "shaped",
) -> dict:
    rewards: list[float] = []
    succs: list[float] = []
    valids: list[float] = []
    t0 = time.perf_counter()
    for spec in tasks:
        sample = trainer.generate_group(
            spec.prompt, group_size=1, max_tokens=max_tokens, temperature=0.0
        )[0]
        res = evaluate_controller(sample.completion_text, spec, reward_mode=reward_mode)
        rewards.append(res.mean_reward)
        succs.append(res.success_rate)
        valids.append(1.0 if res.valid else 0.0)
    return {
        "mean_reward": round(sum(rewards) / max(len(rewards), 1), 4),
        "success_rate": round(sum(succs) / max(len(succs), 1), 4),
        "valid_rate": round(sum(valids) / max(len(valids), 1), 4),
        "eval_seconds": round(time.perf_counter() - t0, 1),
    }


def _eval_best_of_n(
    trainer: MLXGRPOTrainer,
    tasks: list,
    *,
    n_values: tuple[int, ...] = (4, 8),
    max_tokens: int,
    temperature: float = 0.8,
    reward_mode: str = "shaped",
) -> dict[int, dict]:
    max_n = max(n_values)
    per_n: dict[int, dict[str, list[float]]] = {
        n: {"rewards": [], "succs": [], "valids": []} for n in n_values
    }
    t0 = time.perf_counter()
    for spec in tasks:
        samples = trainer.generate_group(
            spec.prompt, group_size=max_n, max_tokens=max_tokens, temperature=temperature
        )
        evals = [
            evaluate_controller(s.completion_text, spec, reward_mode=reward_mode) for s in samples
        ]
        for n in n_values:
            best = max(evals[:n], key=lambda r: r.mean_reward)
            per_n[n]["rewards"].append(best.mean_reward)
            per_n[n]["succs"].append(best.success_rate)
            per_n[n]["valids"].append(1.0 if best.valid else 0.0)
    dt = round(time.perf_counter() - t0, 1)
    out = {}
    for n in n_values:
        d = per_n[n]
        out[n] = {
            "mean_reward": round(sum(d["rewards"]) / max(len(d["rewards"]), 1), 4),
            "success_rate": round(sum(d["succs"]) / max(len(d["succs"]), 1), 4),
            "valid_rate": round(sum(d["valids"]) / max(len(d["valids"]), 1), 4),
            "eval_seconds": dt,
        }
    return out


def _load_rft_examples(rollouts_jsonl: Path, family: str, top_k: int = 20) -> list[SFTExample]:
    """Select top-K valid rollouts from the Gate 3 rollout log (matched simulator budget)."""
    rows = [
        json.loads(line)
        for line in rollouts_jsonl.read_text().splitlines()
        if line.strip()
    ]
    valid_rows = [r for r in rows if r.get("valid") and r.get("reward", -1.0) > 0.0]
    valid_rows.sort(key=lambda r: r["reward"], reverse=True)
    selected = valid_rows[:top_k]

    examples: list[SFTExample] = []
    for r in selected:
        seed = int(r["task_id"].split("_s")[-1])
        spec = generate_task(family, seed=seed, split="train", k_eval_seeds=3)
        examples.append(
            SFTExample(
                prompt_text=spec.prompt,
                completion_text=r["completion"],
                reward=float(r["reward"]),
            )
        )
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 4 controlled A/B comparison (ID + OOD).")
    parser.add_argument("--model", default="mlx-community/Qwen3-1.7B-4bit")
    parser.add_argument("--family", choices=["planar_reach", "planar_push"], default="planar_reach")
    parser.add_argument(
        "--rl-checkpoint",
        type=Path,
        default=Path("runs/20261211_105954_gate3_reach_30s/checkpoints/step_0025.safetensors"),
    )
    parser.add_argument(
        "--rollouts-log",
        type=Path,
        default=Path("runs/20261211_105954_gate3_reach_30s/rollouts.jsonl"),
    )
    parser.add_argument("--n-id", type=int, default=6, help="Held-out in-distribution tasks.")
    parser.add_argument("--n-ood", type=int, default=6, help="Held-out OOD-physics tasks.")
    parser.add_argument("--rft-top-k", type=int, default=20)
    parser.add_argument("--rft-epochs", type=int, default=2)
    parser.add_argument("--rft-lr", type=float, default=1e-5)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--dry-run", action="store_true", help="Minimal 1-task + 1-SFT-step check.")
    args = parser.parse_args()

    n_id = 1 if args.dry_run else args.n_id
    n_ood = 1 if args.dry_run else args.n_ood
    bon_ns = (2,) if args.dry_run else (4, 8)
    rft_epochs = 1 if args.dry_run else args.rft_epochs
    rft_max_steps = 1 if args.dry_run else None

    tag = "gate4_dryrun" if args.dry_run else "gate4_ab"
    out_dir = Path("runs") / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    id_tasks = [generate_task(args.family, seed=70000 + i, split="test_id", k_eval_seeds=3) for i in range(n_id)]
    ood_tasks = [generate_task(args.family, seed=80000 + i, split="test_ood", k_eval_seeds=3) for i in range(n_ood)]

    results: dict[str, dict] = {}
    mx.reset_peak_memory()

    # 1. Baseline & Best-of-N (fresh un-tuned model)
    print(f"=== [1/3] Baseline & Best-of-{bon_ns} ({args.model}) ===", flush=True)
    base_trainer = MLXGRPOTrainer(
        GRPOConfig(model_id=args.model, learning_rate=args.rft_lr, grad_checkpoint=False)
    )
    results["baseline_greedy"] = {
        "test_id": _eval_greedy(base_trainer, id_tasks, max_tokens=args.max_tokens),
        "test_ood": _eval_greedy(base_trainer, ood_tasks, max_tokens=args.max_tokens),
    }
    bon_id = _eval_best_of_n(base_trainer, id_tasks, n_values=bon_ns, max_tokens=args.max_tokens)
    bon_ood = _eval_best_of_n(base_trainer, ood_tasks, n_values=bon_ns, max_tokens=args.max_tokens)
    for n in bon_ns:
        results[f"best_of_{n}"] = {"test_id": bon_id[n], "test_ood": bon_ood[n]}

    # 2. Online Dr. GRPO checkpoint
    print(f"\n=== [2/3] Online Dr. GRPO ({args.rl_checkpoint.name}) ===", flush=True)
    base_trainer.load_adapters(args.rl_checkpoint)
    results["online_dr_grpo"] = {
        "test_id": _eval_greedy(base_trainer, id_tasks, max_tokens=args.max_tokens),
        "test_ood": _eval_greedy(base_trainer, ood_tasks, max_tokens=args.max_tokens),
    }
    del base_trainer
    mx.clear_cache()

    # 3. Rejection-Sampling SFT (RFT) trained from fresh LoRA adapters on matched rollout budget
    print(f"\n=== [3/3] Rejection-Sampling SFT (RFT, top-{args.rft_top_k} x {rft_epochs} ep) ===", flush=True)
    rft_examples = _load_rft_examples(args.rollouts_log, args.family, top_k=args.rft_top_k)
    rft_trainer = MLXGRPOTrainer(
        GRPOConfig(model_id=args.model, learning_rate=args.rft_lr, grad_checkpoint=False)
    )
    sft_logs = []
    for ep in range(rft_epochs):
        m = run_sft_epoch(rft_trainer, rft_examples, max_steps=rft_max_steps)
        sft_logs.append(m.__dict__)
        print(
            f"  RFT epoch {ep+1}/{rft_epochs}: n={m.num_examples} nll={m.mean_nll:.3f} "
            f"gn={m.mean_grad_norm:.3f} {m.seconds:.1f}s RAM={m.peak_metal_gb:.2f}GB",
            flush=True,
        )
    rft_trainer.save_adapters(out_dir / "rft_adapters.safetensors")
    results["rft_sft"] = {
        "train": sft_logs,
        "test_id": _eval_greedy(rft_trainer, id_tasks, max_tokens=args.max_tokens),
        "test_ood": _eval_greedy(rft_trainer, ood_tasks, max_tokens=args.max_tokens),
    }

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2))
    print("\n================ GATE 4 A/B TABLE ================", flush=True)
    print(
        f"{'Method':18s} | {'ID rew':>7s} {'ID succ':>7s} {'ID val%':>7s} | "
        f"{'OOD rew':>7s} {'OOD suc':>7s} {'OOD val':>7s}",
        flush=True,
    )
    print("-" * 74, flush=True)
    for name, data in results.items():
        ti, to = data["test_id"], data["test_ood"]
        print(
            f"{name:18s} | {ti['mean_reward']:7.3f} {100*ti['success_rate']:6.1f}% {100*ti['valid_rate']:6.1f}% | "
            f"{to['mean_reward']:7.3f} {100*to['success_rate']:6.1f}% {100*to['valid_rate']:6.1f}%",
            flush=True,
        )
    print(f"\nPeak Metal RAM: {mx.get_peak_memory() / (1024**3):.2f} GB | Saved to: {out_dir}")


if __name__ == "__main__":
    main()
