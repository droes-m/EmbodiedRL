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
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path

import yaml

from embodied_rl.eval.evaluator import (
    apply_soft_overlong_penalty,
    evaluate_controller,
    format_simulator_feedback,
    probe_controller,
)
from embodied_rl.sandbox import (
    extract_code,
    has_unclosed_code_fence,
    parse_code_intent,
    validate_controller_code,
)
from embodied_rl.tasks import generate_task
from embodied_rl.tracking import record_and_render_gif
from embodied_rl.train import CompletionSample, GRPOConfig, PolicyBackend, create_trainer


SYSTEM_PROMPT = "You are an expert robotics control engineer. Return clean, working Python code."


def _get_peak_mem_gb(backend: str) -> float:
    if backend == "mlx":
        try:
            import mlx.core as mx

            return round(mx.get_peak_memory() / (1024**3), 3)
        except Exception:
            return 0.0
    try:
        import torch

        if torch.cuda.is_available():
            return round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3)
    except Exception:
        pass
    return 0.0


def _parallel_map(fn, items: list) -> list:
    """Run sandboxed MuJoCo evaluations concurrently across CPU cores (each worker is a subprocess)."""
    if len(items) <= 1:
        return [fn(x) for x in items]
    max_workers = min(len(items), os.cpu_count() or 4, 12)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(fn, items))


def _write_atomic_archive(run_dir: Path, archive_path: Path) -> None:
    tmp_path = archive_path.with_suffix(archive_path.suffix + ".tmp")
    with tarfile.open(tmp_path, "w:gz", compresslevel=1) as tf:
        tf.add(run_dir, arcname=run_dir.name)
    os.replace(tmp_path, archive_path)


def _extract_error_label(error_type: str | None, error_message: str | None) -> str:
    """Return a concise error bucket (e.g. 'PermissionError', 'ValueError', 'syntax_error')."""
    msg = (error_message or "").strip()
    if msg:
        head = msg.split(":", 1)[0].split(" ", 1)[0].strip()
        if head.endswith("Error") or head.endswith("Exception"):
            return head
    return error_type or "unknown_error"


def _is_sandbox_infra_warning(error_type: str | None, error_message: str | None) -> bool:
    """Detect errors likely caused by sandbox/infra bugs rather than bad model code."""
    msg = error_message or ""
    if "PermissionError" in msg or "Operation not permitted" in msg:
        return True
    if "dist-packages" in msg or "site-packages" in msg:
        return True
    if error_type == "sandbox_error":
        return True
    return False


def _write_live_sync_archive(run_dir: Path, archive_path: Path) -> None:
    """Pack lightweight dashboard & val forensic files atomically for 15s live sync."""
    tmp_path = archive_path.with_suffix(archive_path.suffix + ".tmp")

    def _skip_tmp(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
        return None if tarinfo.name.endswith(".tmp") else tarinfo

    with tarfile.open(tmp_path, "w:gz", compresslevel=1) as tf:
        for rel in ("config.yaml", "metrics.jsonl", "val_rollouts.jsonl", "best_controller.json", "eval_media"):
            p = run_dir / rel
            if p.exists():
                tf.add(p, arcname=f"{run_dir.name}/{rel}", filter=_skip_tmp)
    os.replace(tmp_path, archive_path)


class _AsyncLiveSync:
    """Non-blocking background live-sync archiver (coalesces overlapping calls, flushes cleanly on exit)."""

    def __init__(self, run_dir: Path, archive_path: Path | None) -> None:
        self._run_dir = run_dir
        self._archive_path = archive_path
        self._pool = ThreadPoolExecutor(max_workers=1) if archive_path is not None else None
        self._future = None

    def _safe_write(self) -> None:
        assert self._archive_path is not None
        try:
            _write_live_sync_archive(self._run_dir, self._archive_path)
        except OSError as exc:
            print(f"  [LiveSync] skipped archive due to transient IO error: {exc}", flush=True)

    def trigger(self) -> None:
        if self._pool is None or self._archive_path is None:
            return
        if self._future is not None:
            if not self._future.done():
                return
            exc = self._future.exception()
            if exc is not None:
                print(f"  [LiveSync] previous background sync error: {exc}", flush=True)
        self._future = self._pool.submit(self._safe_write)

    def flush(self) -> None:
        if self._future is not None:
            try:
                self._future.result()
            except Exception as exc:
                print(f"  [LiveSync] flush warning: {exc}", flush=True)
        if self._archive_path is not None:
            self._safe_write()
        if self._pool is not None:
            self._pool.shutdown(wait=True)


def rollout_tasks(
    trainer: PolicyBackend,
    specs: list,
    *,
    turns: int,
    reward_mode: str,
    max_tokens: int,
    temperature: float,
    trace_points: int = 4,
) -> list[dict]:
    """Run 1..N-turn batched rollouts with RHO-REaaS probe/eval isolation & FreeHand budget meter."""
    t1_samples = trainer.generate_batch(
        [s.prompt for s in specs],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    # Merge Turn-1 eval + probe into ONE parallel wave (preserves strict RHO-REaaS disjoint seed isolation!)
    if turns >= 2:
        ast_ok = [
            (not has_unclosed_code_fence(s1.completion_text))
            and validate_controller_code(extract_code(s1.completion_text))[0]
            for s1 in t1_samples
        ]
        jobs: list[tuple[str, int]] = [("eval", i) for i in range(len(specs))]
        jobs.extend(("probe", i) for i in range(len(specs)) if ast_ok[i])

        def _run_t1_job(job: tuple[str, int]):
            kind, i = job
            if kind == "eval":
                return (
                    kind,
                    i,
                    evaluate_controller(
                        t1_samples[i].completion_text, specs[i], reward_mode=reward_mode, trace_points=trace_points
                    ),
                )
            return (
                kind,
                i,
                probe_controller(
                    t1_samples[i].completion_text, specs[i], reward_mode=reward_mode, trace_points=trace_points
                ),
            )

        t1_evals: list = [None] * len(specs)
        probe1_map: dict[int, object] = {}
        for kind, i, res in _parallel_map(_run_t1_job, jobs):
            if kind == "eval":
                t1_evals[i] = res
            else:
                probe1_map[i] = res
    else:
        t1_evals = _parallel_map(
            lambda pair: evaluate_controller(
                pair[0].completion_text, pair[1], reward_mode=reward_mode, trace_points=trace_points
            ),
            list(zip(t1_samples, specs, strict=True)),
        )
        probe1_map = {}

    records: list[dict] = []
    convs: list[list[dict[str, str]]] = []
    active_indices: list[int] = []
    max_probes = max(1, turns - 1)

    for idx, (spec, s1, ev1) in enumerate(zip(specs, t1_samples, t1_evals, strict=True)):
        convs.append(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": spec.prompt},
                {"role": "assistant", "content": s1.completion_text},
            ]
        )
        records.append(
            {
                "spec": spec,
                "turn1_sample": s1,
                "turn1_eval": ev1,
                "turn_samples": [s1],
                "turn2_sample": None,
                "turn2_eval": None,
                "final_sample": s1,
                "final_eval": ev1,
                "best_code_text": s1.completion_text,
                "feedback": None,
                "repaired": False,
                "probes_used": 0,
                "probe1_eval": probe1_map.get(idx, ev1),
            }
        )

    if turns >= 2:
        for idx, rec in enumerate(records):
            spec = rec["spec"]
            probe1 = rec["probe1_eval"]
            _, intent = parse_code_intent(rec["turn1_sample"].completion_text)
            should_continue = (intent == "probe") or (probe1.success_rate < 1.0)
            if turns >= 3 and intent == "submit" and probe1.success_rate >= 1.0:
                should_continue = False
            if should_continue:
                rec["probes_used"] = 1
                budget = (1, max_probes) if turns >= 3 else None
                fb = format_simulator_feedback(probe1, spec, probe_budget=budget)
                rec["feedback"] = fb
                convs[idx].append({"role": "user", "content": fb})
                active_indices.append(idx)

    # Turns 2 .. T
    for turn_num in range(2, turns + 1):
        if not active_indices:
            break
        batch_convs = [convs[i] for i in active_indices]
        batch_samples = trainer.generate_chat_batch(
            batch_convs,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        next_active: list[int] = []
        to_finalize: list[tuple[int, CompletionSample]] = []
        is_last_turn = turn_num == turns

        for idx, s_cur in zip(active_indices, batch_samples, strict=True):
            records[idx]["turn_samples"].append(s_cur)
            convs[idx].append({"role": "assistant", "content": s_cur.completion_text})

        if not is_last_turn:
            probe_results = _parallel_map(
                lambda pair: probe_controller(
                    pair[1].completion_text,
                    records[pair[0]]["spec"],
                    reward_mode=reward_mode,
                    trace_points=trace_points,
                ),
                list(zip(active_indices, batch_samples, strict=True)),
            )
            for idx, s_cur, probe_cur in zip(active_indices, batch_samples, probe_results, strict=True):
                rec = records[idx]
                _, intent = parse_code_intent(s_cur.completion_text)
                if intent == "probe" or probe_cur.success_rate < 1.0:
                    rec["probes_used"] += 1
                    fb = format_simulator_feedback(
                        probe_cur,
                        rec["spec"],
                        probe_budget=(rec["probes_used"], max_probes),
                    )
                    rec["feedback"] = fb
                    convs[idx].append({"role": "user", "content": fb})
                    next_active.append(idx)
                else:
                    to_finalize.append((idx, s_cur))
        else:
            to_finalize = list(zip(active_indices, batch_samples, strict=True))

        if to_finalize:
            final_evals = _parallel_map(
                lambda pair: evaluate_controller(
                    pair[1].completion_text,
                    records[pair[0]]["spec"],
                    reward_mode=reward_mode,
                    trace_points=trace_points,
                ),
                to_finalize,
            )
            for (idx, s_cur), ev_last in zip(to_finalize, final_evals, strict=True):
                rec = records[idx]
                ev1 = rec["turn1_eval"]
                combined: CompletionSample = trainer.build_nturn_sample(rec["turn_samples"])
                rec["turn2_sample"] = s_cur
                rec["turn2_eval"] = ev_last
                rec["final_sample"] = combined
                rec["final_eval"] = ev_last
                rec["best_code_text"] = (
                    s_cur.completion_text
                    if ev_last.mean_reward >= ev1.mean_reward
                    else rec["turn1_sample"].completion_text
                )
                rec["repaired"] = ev_last.mean_reward > (ev1.mean_reward + 1e-4)

        active_indices = next_active

    return records


def run_validation(
    trainer: PolicyBackend,
    val_tasks: list,
    *,
    step: int,
    run_dir: Path,
    turns: int,
    reward_mode: str,
    max_tokens: int,
    trace_points: int = 4,
    render_gifs: bool = True,
    val_temperature: float = 0.6,
) -> dict:
    """Evaluate policy on fixed held-out validation tasks (sampled to avoid correlated prompt cliffs) and render GIFs."""
    records = rollout_tasks(
        trainer,
        val_tasks,
        turns=turns,
        reward_mode=reward_mode,
        max_tokens=max_tokens,
        temperature=val_temperature,
        trace_points=trace_points,
    )
    rewards: list[float] = []
    successes: list[float] = []
    valids: list[float] = []
    t1_rewards: list[float] = []
    repairs: list[float] = []
    val_err_counts: collections.Counter[str] = collections.Counter()
    fam_buckets: dict[str, dict[str, list[float]]] = {}

    manifest_path = run_dir / "eval_media" / "manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    val_rollouts_path = run_dir / "val_rollouts.jsonl"

    gif_jobs: list[tuple[int, object, str, Path, str]] = []
    with val_rollouts_path.open("a") as vrf:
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

            fb = fam_buckets.setdefault(spec.family, {"r": [], "s": [], "v": []})
            fb["r"].append(best_ev.mean_reward)
            fb["s"].append(best_ev.success_rate)
            fb["v"].append(1.0 if best_ev.valid else 0.0)
            if not best_ev.valid:
                val_err_counts[_extract_error_label(best_ev.error_type, best_ev.error_message)] += 1

            vrf.write(
                json.dumps(
                    {
                        "step": step,
                        "task_id": spec.task_id,
                        "family": spec.family,
                        "valid": best_ev.valid,
                        "reward": best_ev.mean_reward,
                        "success_rate": best_ev.success_rate,
                        "t1_reward": ev1.mean_reward,
                        "turns_used": len(rec["turn_samples"]),
                        "tokens": sum(len(ts.completion_ids) for ts in rec["turn_samples"]),
                        "error_type": best_ev.error_type,
                        "error_message": (best_ev.error_message or "")[:200] if not best_ev.valid else None,
                    }
                )
                + "\n"
            )

            if render_gifs and idx < 2 and best_ev.valid:
                gif_name = f"step{step:04d}_{spec.task_id}.gif"
                gif_path = run_dir / "eval_media" / gif_name
                gif_jobs.append((idx, spec, rec["best_code_text"], gif_path, gif_name))

    if gif_jobs:
        if hasattr(trainer, "sleep_vllm"):
            trainer.sleep_vllm()
        # Render <=2 GIFs sequentially on the main thread (MuJoCo's global EGL_DISPLAY/CGL is NOT thread-safe!)
        with manifest_path.open("a") as mf:
            for _idx, spec, code_text, gif_path, gif_name in gif_jobs:
                meta = record_and_render_gif(
                    code_text,
                    spec,
                    spec.eval_seeds[0],
                    gif_path,
                    title=f"s{step} {spec.family}",
                    reward_mode=reward_mode,
                )
                if meta.get("gif"):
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
    val_by_family = {
        fam: {
            "reward": round(sum(vals["r"]) / max(len(vals["r"]), 1), 4),
            "success_rate": round(sum(vals["s"]) / max(len(vals["s"]), 1), 4),
            "valid_rate": round(sum(vals["v"]) / max(len(vals["v"]), 1), 4),
        }
        for fam, vals in fam_buckets.items()
    }
    out = {
        "val_mean_reward": round(sum(rewards) / n, 4),
        "val_success_rate": round(sum(successes) / n, 4),
        "val_valid_rate": round(sum(valids) / n, 4),
        "val_by_family": val_by_family,
        "val_error_counts": dict(val_err_counts),
    }
    if turns >= 2:
        out["val_t1_reward"] = round(sum(t1_rewards) / n, 4)
        out["val_repair_rate"] = round(sum(repairs) / n, 4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="EmbodiedRL Gate 3+ MLX / CUDA PyTorch Dr. GRPO trainer.")
    parser.add_argument("--name", default="gate3_reach")
    parser.add_argument("--model", default="mlx-community/Qwen3-1.7B-4bit")
    parser.add_argument("--backend", choices=["auto", "mlx", "torch"], default="auto")
    parser.add_argument("--use-vllm", action="store_true", help="CUDA only: enable colocated vLLM rollout engine.")
    parser.add_argument(
        "--vllm-quant",
        choices=["auto", "fp8", "none"],
        default="auto",
        help="CUDA vLLM quantization: auto (FP8 on L4 SM>=8.9, BF16 on A100), fp8, or none (BF16 + CPU offload on L4).",
    )
    parser.add_argument("--load-in-4bit", action="store_true", help="CUDA only: 4-bit QLoRA (default is BF16 LoRA).")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"), help="Root directory for run logs & checkpoints.")
    parser.add_argument(
        "--checkpoint-archive",
        type=Path,
        default=None,
        help="Optional .tar.gz path updated atomically after every eval checkpoint (for preemption-safe rescue).",
    )
    parser.add_argument(
        "--live-sync-archive",
        type=Path,
        default=None,
        help="Optional lightweight .tar.gz (metrics + best_controller + eval_media) updated every step for live local dashboard.",
    )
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
    parser.add_argument(
        "--turns",
        type=int,
        choices=[1, 2, 3, 4],
        default=1,
        help="1=single-turn, 2=multi-turn w/ probe feedback, 3-4=agentic # probe / # submit loop.",
    )
    parser.add_argument(
        "--curriculum",
        action="store_true",
        help="Auto-curriculum for arm3d_peg_in_hole (easy 11-14mm -> medium 7-9mm -> standard 4-6mm, gated on success).",
    )
    parser.add_argument("--val-temp", type=float, default=0.6, help="Sampling temperature for validation (0.6 de-correlates identical prompts).")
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
    parser.add_argument("--grad-clip", type=float, default=0.5, help="Max global gradient norm clip.")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-layers", type=int, default=16)
    parser.add_argument("--advantage-mode", choices=["dr_grpo", "rloo"], default="dr_grpo")
    parser.add_argument("--reward-mode", choices=["shaped", "binary"], default="shaped")
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--val-tasks", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from", type=Path, default=None, help="Path to LoRA .safetensors or PEFT adapter dir.")
    parser.add_argument("--dry-run", action="store_true", help="Run 1 step + 1 eval to check RAM & speed.")
    args = parser.parse_args()

    resolved_backend = ("mlx" if sys.platform == "darwin" else "torch") if args.backend == "auto" else args.backend
    families = [args.family] if args.family is not None else args.families
    total_steps = 1 if args.dry_run else args.steps
    n_val = 2 if args.dry_run else args.val_tasks
    tag = f"{args.name}_dryrun" if args.dry_run else args.name
    run_dir = args.runs_root / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    (run_dir / "eval_media").mkdir(exist_ok=True)

    with (run_dir / "config.yaml").open("w") as f:
        cfg_dump = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        cfg_dump["resolved_backend"] = resolved_backend
        yaml.safe_dump(cfg_dump, f, sort_keys=True)

    if resolved_backend == "mlx":
        import mlx.core as mx

        mx.reset_peak_memory()
    cfg = GRPOConfig(
        model_id=args.model,
        backend=resolved_backend,
        lora_rank=args.lora_rank,
        lora_alpha=float(args.lora_rank * 2),
        lora_num_layers=args.lora_layers,
        learning_rate=args.lr,
        kl_beta=args.kl_beta,
        max_grad_norm=args.grad_clip,
        advantage_mode=args.advantage_mode,
        group_size=args.group_size,
        max_completion_tokens=args.max_tokens,
        grad_checkpoint=not args.no_grad_checkpoint,
        logit_chunk_size=args.logit_chunk_size,
        enable_thinking=args.enable_thinking,
        use_vllm=args.use_vllm,
        vllm_quantization=args.vllm_quant,
        load_in_4bit=args.load_in_4bit,
    )
    trainer = create_trainer(cfg)
    if args.resume_from is not None:
        trainer.load_adapters(args.resume_from)
        print(f"Resumed LoRA adapters from: {args.resume_from}", flush=True)
    print(
        f"Run dir: {run_dir} | backend={resolved_backend} | turns={args.turns} | "
        f"curriculum={args.curriculum} | families={families}\n"
        f"Model: {args.model} (loaded in {trainer.load_seconds:.2f}s, "
        f"{trainer.trainable_param_count():,} LoRA params)",
        flush=True,
    )

    enable_probe_mode = args.turns >= 3
    val_tasks = [
        generate_task(
            families[i % len(families)],
            seed=50000 + i,
            split="val",
            k_eval_seeds=3,
            difficulty="standard",
            enable_probe_mode=enable_probe_mode,
        )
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
        val_temperature=args.val_temp,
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
                    "peak_metal_gb": _get_peak_mem_gb(resolved_backend),
                    **val0,
                }
            )
            + "\n"
        )
    live_sync = _AsyncLiveSync(run_dir, args.live_sync_archive)
    live_sync.trigger()

    peg_difficulty = "easy" if args.curriculum else "standard"
    peg_recent_succ: collections.deque[float] = collections.deque(maxlen=3)

    try:
        for step in range(1, total_steps + 1):
            t_step = time.perf_counter()
            cur_family = families[(step - 1) % len(families)]
            cur_diff = peg_difficulty if cur_family == "arm3d_peg_in_hole" else "standard"
            spec = generate_task(
                cur_family,
                seed=args.seed + step * 17,
                split="train",
                k_eval_seeds=3,
                difficulty=cur_diff,
                enable_probe_mode=enable_probe_mode,
            )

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
            step_err_counts: collections.Counter[str] = collections.Counter()
            step_sandbox_warns: list[str] = []

            with rollouts_path.open("a") as rf:
                for idx, rec in enumerate(records):
                    sample: CompletionSample = rec["final_sample"]
                    ev1 = rec["turn1_eval"]
                    ev2 = rec["turn2_eval"]
                    ev_final = rec["final_eval"]
                    t1_toks = len(rec["turn1_sample"].completion_ids)
                    post_t1_samples = rec["turn_samples"][1:]
                    t2_toks = max((len(ts.completion_ids) for ts in post_t1_samples), default=0)
                    n_assistant_toks = sum(len(ts.completion_ids) for ts in rec["turn_samples"])
                    tok_counts.append(n_assistant_toks)
                    is_trunc = sample.loop_stopped or any(
                        len(ts.completion_ids) >= args.max_tokens - 2 for ts in rec["turn_samples"]
                    )
                    truncated_flags.append(1.0 if is_trunc else 0.0)

                    # Independent per-turn DAPO soft overlong penalty across Turn 1 AND max(Turns 2..T)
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
                    if not ev_final.valid:
                        lbl = _extract_error_label(ev_final.error_type, ev_final.error_message)
                        step_err_counts[lbl] += 1
                        if _is_sandbox_infra_warning(ev_final.error_type, ev_final.error_message):
                            warn_msg = f"{lbl}: {(ev_final.error_message or '')[:140]}"
                            if warn_msg not in step_sandbox_warns:
                                step_sandbox_warns.append(warn_msg)
                    elif not ev1.valid and _is_sandbox_infra_warning(ev1.error_type, ev1.error_message):
                        lbl = _extract_error_label(ev1.error_type, ev1.error_message)
                        warn_msg = f"[t1] {lbl}: {(ev1.error_message or '')[:140]}"
                        if warn_msg not in step_sandbox_warns:
                            step_sandbox_warns.append(warn_msg)

                    rf.write(
                        json.dumps(
                            {
                                "step": step,
                                "task_id": spec.task_id,
                                "difficulty": cur_diff,
                                "sample_idx": idx,
                                "turns_used": len(rec["turn_samples"]),
                                "probes_used": rec.get("probes_used", 0),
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
                        best_path = run_dir / "best_controller.json"
                        best_tmp = run_dir / "best_controller.json.tmp"
                        best_tmp.write_text(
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
                        os.replace(best_tmp, best_path)

            step_metrics = trainer.update_step(
                samples,
                t1_penalized_rewards,
                turn2_rewards=t2_penalized_rewards if args.turns >= 2 else None,
            )
            step_s = time.perf_counter() - t_step

            row = {
                "step": step,
                "task_id": spec.task_id,
                "difficulty": cur_diff,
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
                "error_counts": dict(step_err_counts),
                "sandbox_warnings": step_sandbox_warns[:3],
            }

            # Strictly mastery-gated 3-tier curriculum (easy -> medium -> standard; never blind step-count promotion!)
            if args.curriculum and cur_family == "arm3d_peg_in_hole" and peg_difficulty in ("easy", "medium"):
                peg_recent_succ.append(row["success_rate"])
                rolling_succ = sum(peg_recent_succ) / len(peg_recent_succ)
                if len(peg_recent_succ) >= 2 and rolling_succ >= 0.35:
                    next_diff = "medium" if peg_difficulty == "easy" else "standard"
                    print(
                        f"  [Curriculum] Promoted arm3d_peg_in_hole: {peg_difficulty} -> {next_diff} "
                        f"(step={step}, rolling_succ={100*rolling_succ:.0f}%)",
                        flush=True,
                    )
                    peg_difficulty = next_diff
                    peg_recent_succ.clear()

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
                    val_temperature=args.val_temp,
                )
                row.update(val_metrics)
                trainer.save_adapters(run_dir / "checkpoints" / f"step_{step:04d}.safetensors")

            with metrics_path.open("a") as mf:
                mf.write(json.dumps(row) + "\n")

            live_sync.trigger()

            if args.checkpoint_archive is not None and (step % args.eval_every == 0 or step == total_steps):
                _write_atomic_archive(run_dir, args.checkpoint_archive)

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
            err_str = ""
            if step_err_counts:
                top_errs = ",".join(f"{k}:{v}" for k, v in step_err_counts.most_common(3))
                err_str = f" errs={{{top_errs}}}"
            print(
                f"[Step {step:3d}/{total_steps}] r={row['mean_reward']:6.3f} (max={row['max_reward']:6.3f}) "
                f"valid={100*row['valid_rate']:3.0f}%{mt_str} trunc={100*row['truncated_rate']:3.0f}% "
                f"tok={row['mean_tokens']:5.0f} skip={int(row['skipped'])} "
                f"kl={row['kl']:.4f} gn={row['grad_norm']:.3f} "
                f"{row['gen_tok_per_s']:.1f}tok/s {row['step_seconds']:.1f}s "
                f"RAM={row['peak_metal_gb']:.2f}GB{err_str}{val_str}",
                flush=True,
            )
            if step_sandbox_warns:
                print(
                    f"  [SANDBOX WARN] Potential sandbox/infra error on step {step}: {step_sandbox_warns[0]}",
                    flush=True,
                )
    finally:
        live_sync.flush()
        if hasattr(trainer, "sleep_vllm"):
            trainer.sleep_vllm()
    print(f"\nFinished! Inspect in dashboard: .venv/bin/python scripts/dashboard.py\nRun: {run_dir}")


if __name__ == "__main__":
    main()
