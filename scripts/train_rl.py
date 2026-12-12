"""Gate 3+: On-policy MLX QLoRA Dr. GRPO / RLOO trainer (single-turn or multi-turn).

Supports:
  - Single-turn (`--turns 1`) and Multi-Turn RL with simulator feedback (`--turns 2`)
  - Single-task or Multi-Task round-robin training (`--families planar_reach two_link_arm ...`)
  - Batched generation (`BatchGenerator`), mid-batch repetition-loop guard, DAPO soft
    overlong penalty, chunked `lm_head`, frozen bottom-layer reuse, and live dashboard GIFs.

Always run with `--dry-run` (1 step) first to verify RAM and throughput before multi-step runs.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import mlx.core as mx
import yaml

from embodied_rl.eval.evaluator import (
    apply_soft_overlong_penalty,
    evaluate_controller,
    format_simulator_feedback,
    probe_controller,
)
from embodied_rl.sandbox import extract_code
from embodied_rl.tasks import generate_task
from embodied_rl.tracking import record_and_render_gif
from embodied_rl.train import CompletionSample, GRPOConfig, MLXGRPOTrainer


SYSTEM_PROMPT = "You are an expert robotics control engineer. Return clean, working Python code."


def rollout_tasks(
    trainer: MLXGRPOTrainer,
    specs: list,
    *,
    turns: int,
    reward_mode: str,
    max_tokens: int,
    temperature: float,
    trace_points: int = 4,
) -> list[dict]:
    """Run 1-turn or 2-turn batched rollouts with simulator feedback across a list of TaskSpecs."""
    t1_samples = trainer.generate_batch(
        [s.prompt for s in specs],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    t1_evals = [
        evaluate_controller(
            sample.completion_text, spec, reward_mode=reward_mode, trace_points=trace_points
        )
        for sample, spec in zip(t1_samples, specs, strict=True)
    ]

    records: list[dict] = []
    need_t2_indices: list[int] = []
    t2_convs: list[list[dict[str, str]]] = []

    for idx, (spec, s1, ev1) in enumerate(zip(specs, t1_samples, t1_evals, strict=True)):
        records.append(
            {
                "spec": spec,
                "turn1_sample": s1,
                "turn1_eval": ev1,
                "turn2_sample": None,
                "turn2_eval": None,
                "final_sample": s1,
                "final_eval": ev1,
                "best_code_text": s1.completion_text,
                "feedback": None,
                "repaired": False,
            }
        )
        if turns >= 2:
            # RHO-REaaS isolation: both the Turn-2 trigger AND feedback come strictly from
            # disjoint probe_seeds (with bounded print() capture), never leaking eval_seeds.
            if ev1.valid or ev1.error_type in ("runtime_error", "invalid_action", "timeout", "memory_limit"):
                probe1 = probe_controller(
                    s1.completion_text,
                    spec,
                    reward_mode=reward_mode,
                    trace_points=trace_points,
                )
            else:
                probe1 = ev1
            records[idx]["probe1_eval"] = probe1
            if probe1.success_rate < 1.0:
                fb = format_simulator_feedback(probe1, spec)
                records[idx]["feedback"] = fb
                need_t2_indices.append(idx)
                t2_convs.append(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": spec.prompt},
                        {"role": "assistant", "content": s1.completion_text},
                        {"role": "user", "content": fb},
                    ]
                )

    if t2_convs:
        t2_samples = trainer.generate_chat_batch(
            t2_convs,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        for idx, s2 in zip(need_t2_indices, t2_samples, strict=True):
            rec = records[idx]
            spec = rec["spec"]
            ev1 = rec["turn1_eval"]
            ev2 = evaluate_controller(
                s2.completion_text, spec, reward_mode=reward_mode, trace_points=trace_points
            )
            combined: CompletionSample = trainer.build_multiturn_sample(rec["turn1_sample"], s2)

            rec["turn2_sample"] = s2
            rec["turn2_eval"] = ev2
            rec["final_sample"] = combined
            # Evaluate trajectory outcome on Turn 2 (or keep Turn 1 code for GIF if Turn 1 beat Turn 2)
            rec["final_eval"] = ev2
            rec["best_code_text"] = (
                s2.completion_text if ev2.mean_reward >= ev1.mean_reward else rec["turn1_sample"].completion_text
            )
            rec["repaired"] = ev2.mean_reward > (ev1.mean_reward + 1e-4)

    return records


def run_validation(
    trainer: MLXGRPOTrainer,
    val_tasks: list,
    *,
    step: int,
    run_dir: Path,
    turns: int,
    reward_mode: str,
    max_tokens: int,
    trace_points: int = 4,
    render_gifs: bool = True,
) -> dict:
    """Evaluate greedy policy on fixed held-out validation tasks and render 2D GIFs."""
    records = rollout_tasks(
        trainer,
        val_tasks,
        turns=turns,
        reward_mode=reward_mode,
        max_tokens=max_tokens,
        temperature=0.0,
        trace_points=trace_points,
    )
    rewards: list[float] = []
    successes: list[float] = []
    valids: list[float] = []
    t1_rewards: list[float] = []
    repairs: list[float] = []

    manifest_path = run_dir / "eval_media" / "manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    for idx, rec in enumerate(records):
        spec = rec["spec"]
        ev1 = rec["turn1_eval"]
        ev = rec["final_eval"]
        # In multi-turn val, report best achieved across turns (turn 1 if solved, else max(t1, t2))
        best_ev = ev if ev.mean_reward >= ev1.mean_reward else ev1
        rewards.append(best_ev.mean_reward)
        successes.append(best_ev.success_rate)
        valids.append(1.0 if best_ev.valid else 0.0)
        t1_rewards.append(ev1.mean_reward)
        repairs.append(1.0 if rec["repaired"] else 0.0)

        if render_gifs and idx < 2 and best_ev.valid:
            gif_name = f"step{step:04d}_{spec.task_id}.gif"
            gif_path = run_dir / "eval_media" / gif_name
            meta = record_and_render_gif(
                rec["best_code_text"],
                spec,
                spec.eval_seeds[0],
                gif_path,
                title=f"s{step} {spec.family}",
                reward_mode=reward_mode,
            )
            if meta.get("gif"):
                with manifest_path.open("a") as mf:
                    mf.write(
                        json.dumps(
                            {
                                "step": step,
                                "task_id": spec.task_id,
                                "file": gif_name,
                                "reward": meta["reward"],
                                "success": meta["success"],
                            }
                        )
                        + "\n"
                    )

    n = max(len(records), 1)
    out = {
        "val_mean_reward": round(sum(rewards) / n, 4),
        "val_success_rate": round(sum(successes) / n, 4),
        "val_valid_rate": round(sum(valids) / n, 4),
    }
    if turns >= 2:
        out["val_t1_reward"] = round(sum(t1_rewards) / n, 4)
        out["val_repair_rate"] = round(sum(repairs) / n, 4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="EmbodiedRL Gate 3+ MLX QLoRA Dr. GRPO trainer.")
    parser.add_argument("--name", default="gate3_reach")
    parser.add_argument("--model", default="mlx-community/Qwen3-1.7B-4bit")
    parser.add_argument(
        "--family",
        choices=["planar_reach", "planar_push", "two_link_arm", "arm3d_reach", "arm3d_peg_in_hole"],
        default=None,
        help="Single task family (deprecated alias for --families).",
    )
    parser.add_argument(
        "--families",
        nargs="+",
        choices=["planar_reach", "planar_push", "two_link_arm", "arm3d_reach", "arm3d_peg_in_hole"],
        default=["planar_reach"],
        help="One or more task families for single-task or multi-task RL.",
    )
    parser.add_argument("--turns", type=int, choices=[1, 2], default=1, help="1=single-turn, 2=multi-turn w/ sim feedback.")
    parser.add_argument("--trace-points", type=int, default=4, help="Number of trajectory checkpoints in simulator feedback (0 disables).")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--free-tokens", type=int, default=1000, help="DAPO soft penalty free budget per turn.")
    parser.add_argument("--length-penalty", type=float, default=0.25, help="Max DAPO overlong penalty.")
    parser.add_argument("--logit-chunk-size", type=int, default=256, help="Chunked lm_head token block.")
    parser.add_argument("--no-grad-checkpoint", action="store_true", help="Disable grad checkpointing.")
    parser.add_argument("--enable-thinking", action="store_true", help="Enable model <think> scratchpad.")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-layers", type=int, default=16)
    parser.add_argument("--advantage-mode", choices=["dr_grpo", "rloo"], default="dr_grpo")
    parser.add_argument("--reward-mode", choices=["shaped", "binary"], default="shaped")
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--val-tasks", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from", type=Path, default=None, help="Path to LoRA .safetensors checkpoint.")
    parser.add_argument("--dry-run", action="store_true", help="Run 1 step + 1 eval to check RAM & speed.")
    args = parser.parse_args()

    families = [args.family] if args.family is not None else args.families
    total_steps = 1 if args.dry_run else args.steps
    n_val = 2 if args.dry_run else args.val_tasks
    tag = f"{args.name}_dryrun" if args.dry_run else args.name
    run_dir = Path("runs") / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    (run_dir / "eval_media").mkdir(exist_ok=True)

    with (run_dir / "config.yaml").open("w") as f:
        cfg_dump = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        yaml.safe_dump(cfg_dump, f, sort_keys=True)

    mx.reset_peak_memory()
    cfg = GRPOConfig(
        model_id=args.model,
        lora_rank=args.lora_rank,
        lora_alpha=float(args.lora_rank * 2),
        lora_num_layers=args.lora_layers,
        learning_rate=args.lr,
        kl_beta=args.kl_beta,
        advantage_mode=args.advantage_mode,
        group_size=args.group_size,
        max_completion_tokens=args.max_tokens,
        grad_checkpoint=not args.no_grad_checkpoint,
        logit_chunk_size=args.logit_chunk_size,
        enable_thinking=args.enable_thinking,
    )
    trainer = MLXGRPOTrainer(cfg)
    if args.resume_from is not None:
        trainer.load_adapters(args.resume_from)
        print(f"Resumed LoRA adapters from: {args.resume_from}", flush=True)
    print(
        f"Run dir: {run_dir} | turns={args.turns} | families={families}\n"
        f"Model: {args.model} (loaded in {trainer.load_seconds:.2f}s, "
        f"{trainer.trainable_param_count():,} LoRA params)",
        flush=True,
    )

    val_tasks = [
        generate_task(families[i % len(families)], seed=50000 + i, split="val", k_eval_seeds=3)
        for i in range(n_val)
    ]

    metrics_path = run_dir / "metrics.jsonl"
    rollouts_path = run_dir / "rollouts.jsonl"
    best_reward = -999.0

    # Step 0 baseline validation
    t_val0 = time.perf_counter()
    val0 = run_validation(
        trainer,
        val_tasks,
        step=0,
        run_dir=run_dir,
        turns=args.turns,
        reward_mode=args.reward_mode,
        max_tokens=args.max_tokens,
        trace_points=args.trace_points,
    )
    t1_extra = (
        f" (t1={val0['val_t1_reward']:.3f}, repair={100*val0['val_repair_rate']:.0f}%)"
        if args.turns >= 2
        else ""
    )
    print(
        f"[Step   0 / VAL] val_r={val0['val_mean_reward']:.3f} "
        f"val_succ={100*val0['val_success_rate']:.0f}% "
        f"val_valid={100*val0['val_valid_rate']:.0f}%{t1_extra} ({time.perf_counter()-t_val0:.1f}s)",
        flush=True,
    )
    with metrics_path.open("a") as mf:
        mf.write(
            json.dumps(
                {
                    "step": 0,
                    "peak_metal_gb": round(mx.get_peak_memory() / (1024**3), 3),
                    **val0,
                }
            )
            + "\n"
        )

    for step in range(1, total_steps + 1):
        t_step = time.perf_counter()
        cur_family = families[(step - 1) % len(families)]
        spec = generate_task(cur_family, seed=args.seed + step * 17, split="train", k_eval_seeds=3)

        records = rollout_tasks(
            trainer,
            [spec] * args.group_size,
            turns=args.turns,
            reward_mode=args.reward_mode,
            max_tokens=args.max_tokens,
            temperature=cfg.temperature,
            trace_points=args.trace_points,
        )

        samples: list[CompletionSample] = []
        t1_penalized_rewards: list[float] = []
        t2_penalized_rewards: list[float | None] = []
        raw_rewards: list[float] = []
        t1_rewards: list[float] = []
        t1_valids: list[float] = []
        valids: list[float] = []
        succs: list[float] = []
        repairs: list[float] = []
        truncated_flags: list[float] = []
        tok_counts: list[int] = []

        with rollouts_path.open("a") as rf:
            for idx, rec in enumerate(records):
                sample: CompletionSample = rec["final_sample"]
                ev1 = rec["turn1_eval"]
                ev2 = rec["turn2_eval"]
                ev_final = rec["final_eval"]
                t1_toks = len(rec["turn1_sample"].completion_ids)
                t2_toks = len(rec["turn2_sample"].completion_ids) if rec["turn2_sample"] is not None else 0
                n_assistant_toks = t1_toks + t2_toks
                tok_counts.append(n_assistant_toks)
                is_trunc = sample.loop_stopped or (
                    t1_toks >= args.max_tokens - 2
                    or (rec["turn2_sample"] is not None and t2_toks >= args.max_tokens - 2)
                )
                truncated_flags.append(1.0 if is_trunc else 0.0)

                # Independent per-turn DAPO soft overlong penalty (prevents Turn 2 verbosity penalizing Turn 1)
                r1_pen = apply_soft_overlong_penalty(
                    ev1.mean_reward,
                    valid=ev1.valid,
                    num_tokens=t1_toks,
                    free_tokens=args.free_tokens,
                    max_tokens=args.max_tokens,
                    max_penalty=args.length_penalty,
                )
                r2_pen: float | None = None
                if args.turns >= 2 and ev2 is not None:
                    r2_pen = apply_soft_overlong_penalty(
                        ev2.mean_reward,
                        valid=ev2.valid,
                        num_tokens=t2_toks,
                        free_tokens=args.free_tokens,
                        max_tokens=args.max_tokens,
                        max_penalty=args.length_penalty,
                    )

                samples.append(sample)
                t1_penalized_rewards.append(r1_pen)
                t2_penalized_rewards.append(r2_pen)
                raw_rewards.append(ev_final.mean_reward)
                t1_rewards.append(ev1.mean_reward)
                t1_valids.append(1.0 if ev1.valid else 0.0)
                valids.append(1.0 if ev_final.valid else 0.0)
                succs.append(ev_final.success_rate)
                repairs.append(1.0 if rec["repaired"] else 0.0)

                rf.write(
                    json.dumps(
                        {
                            "step": step,
                            "task_id": spec.task_id,
                            "sample_idx": idx,
                            "turns_used": 2 if rec["turn2_sample"] is not None else 1,
                            "t1_valid": ev1.valid,
                            "t1_reward": ev1.mean_reward,
                            "t1_penalized_reward": r1_pen,
                            "t1_error": ev1.error_type,
                            "valid": ev_final.valid,
                            "raw_reward": ev_final.mean_reward,
                            "reward": r2_pen if r2_pen is not None else r1_pen,
                            "repaired": rec["repaired"],
                            "success_rate": ev_final.success_rate,
                            "error_type": ev_final.error_type,
                            "error_message": ev_final.error_message,
                            "t1_tokens": t1_toks,
                            "t2_tokens": t2_toks,
                            "tokens": n_assistant_toks,
                            "truncated": is_trunc,
                            "loop_stopped": sample.loop_stopped,
                            "feedback": rec["feedback"],
                            "turn1_completion": rec["turn1_sample"].completion_text,
                            "turn2_completion": (
                                rec["turn2_sample"].completion_text if rec["turn2_sample"] is not None else None
                            ),
                            "completion": rec["best_code_text"],
                        }
                    )
                    + "\n"
                )
                best_ev = ev_final if ev_final.mean_reward >= ev1.mean_reward else ev1
                if best_ev.valid and best_ev.mean_reward > best_reward:
                    best_reward = best_ev.mean_reward
                    (run_dir / "best_controller.json").write_text(
                        json.dumps(
                            {
                                "step": step,
                                "task_id": spec.task_id,
                                "reward": best_ev.mean_reward,
                                "success_rate": best_ev.success_rate,
                                "code": extract_code(rec["best_code_text"]),
                            },
                            indent=2,
                        )
                    )

        step_metrics = trainer.update_step(
            samples,
            t1_penalized_rewards,
            turn2_rewards=t2_penalized_rewards if args.turns >= 2 else None,
        )
        step_s = time.perf_counter() - t_step

        row = {
            "step": step,
            "task_id": spec.task_id,
            "raw_mean_reward": round(sum(raw_rewards) / len(raw_rewards), 4),
            "mean_reward": round(step_metrics.mean_reward, 4),
            "max_reward": round(max(raw_rewards), 4),
            "reward_std": round(step_metrics.reward_std, 4),
            "t1_valid_rate": round(sum(t1_valids) / len(t1_valids), 4),
            "t1_mean_reward": round(sum(t1_rewards) / len(t1_rewards), 4),
            "valid_rate": round(sum(valids) / len(valids), 4),
            "success_rate": round(sum(succs) / len(succs), 4),
            "repair_rate": round(sum(repairs) / len(repairs), 4),
            "mean_tokens": round(sum(tok_counts) / max(len(tok_counts), 1), 1),
            "max_tokens_seen": max(tok_counts) if tok_counts else 0,
            "truncated_rate": round(sum(truncated_flags) / max(len(truncated_flags), 1), 4),
            "skipped": step_metrics.skipped,
            "loss": round(step_metrics.loss, 6),
            "kl": round(step_metrics.kl, 6),
            "grad_norm": round(step_metrics.grad_norm, 6),
            "weight_delta_l2": round(step_metrics.weight_delta_l2, 6),
            "tokens_generated": step_metrics.tokens_generated,
            "gen_tok_per_s": round(step_metrics.gen_tok_per_s, 1),
            "backward_seconds": round(step_metrics.backward_seconds, 2),
            "step_seconds": round(step_s, 2),
            "peak_metal_gb": round(step_metrics.peak_metal_gb, 3),
            "active_metal_gb": round(step_metrics.active_metal_gb, 3),
        }

        if step % args.eval_every == 0 or step == total_steps:
            val_metrics = run_validation(
                trainer,
                val_tasks,
                step=step,
                run_dir=run_dir,
                turns=args.turns,
                reward_mode=args.reward_mode,
                max_tokens=args.max_tokens,
                trace_points=args.trace_points,
            )
            row.update(val_metrics)
            trainer.save_adapters(run_dir / "checkpoints" / f"step_{step:04d}.safetensors")

        with metrics_path.open("a") as mf:
            mf.write(json.dumps(row) + "\n")

        val_str = (
            f" | val_r={row['val_mean_reward']:.3f} val_succ={100*row['val_success_rate']:.0f}%"
            if "val_mean_reward" in row
            else ""
        )
        mt_str = (
            f" t1v={100*row['t1_valid_rate']:3.0f}% rep={100*row['repair_rate']:3.0f}%"
            if args.turns >= 2
            else ""
        )
        print(
            f"[Step {step:3d}/{total_steps}] r={row['mean_reward']:6.3f} (max={row['max_reward']:6.3f}) "
            f"valid={100*row['valid_rate']:3.0f}%{mt_str} trunc={100*row['truncated_rate']:3.0f}% "
            f"tok={row['mean_tokens']:5.0f} skip={int(row['skipped'])} "
            f"kl={row['kl']:.4f} gn={row['grad_norm']:.3f} "
            f"{row['gen_tok_per_s']:.1f}tok/s {row['step_seconds']:.1f}s "
            f"RAM={row['peak_metal_gb']:.2f}GB{val_str}",
            flush=True,
        )

    print(f"\nFinished! Inspect in dashboard: .venv/bin/python scripts/dashboard.py\nRun: {run_dir}")


if __name__ == "__main__":
    main()
