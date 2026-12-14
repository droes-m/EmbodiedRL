"""Gate B1 Week 3 deterministic trainer with hard-negative sampling, LR warmup, crash-resume, and throughput benchmark.

Implements Section 3.3–3.4 of `docs/GATE_B1_IMPLEMENTATIEPLAN.md` and `docs/GATE_B1_WEEK3_PLAN.md`:
  - Nested pair subsets (`50 ⊂ 250 ⊂ 1000` pairs -> `100 ⊂ 500 ⊂ 2000` histories) per seed.
  - 50% observation / 50% action balance per epoch, with hard-negative action mining
    (50% within 6–12 mm of a winning offset, 25% 18–48 mm medium, 25% uniform random) and deterministic fallbacks.
  - Identical sample bank & example order across `b1.1`, `b1.1_code`, `b1.1_repeat_last`, `b1.1_repeat_first`, `b1.2`,
    and non-Qwen MLP baselines for apples-to-apples comparisons.
  - Linear LR warmup + cosine decay, non-reentrant activation checkpointing, VRAM/NaN/grad guards,
    atomic `ckpt_latest/` resume, and earliest-tie `ckpt_best/` selection on validation task success.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import numpy as np

from embodied_rl.b1.dataset import compute_dataset_hash, get_dataset_dir
from embodied_rl.b1.model import (
    GateB1QwenModel,
    cuda_sync,
    format_action_question,
    format_observation_question,
)
from embodied_rl.b1.vision import load_split_manifest, load_vision_cache, resolve_vision_cache_dir


@dataclass(frozen=True)
class B1TrainExample:
    """One deterministic binary supervision question bound to a visual history."""

    history_id: str
    root_id: str
    kind: str  # "action" | "obs_direction" | "obs_speed" | "obs_rotation"
    question: str
    label: float  # 1.0 or 0.0
    goal_idx: int | None = None
    goal_name: str | None = None
    offset_mm: int | None = None
    neg_bucket: str | None = None  # "positive" | "hard_6_12mm" | "medium_18_48mm" | "uniform" | "fallback_single_class"


def select_nested_lateral_records(
    labels: list[dict[str, Any]],
    *,
    n_pairs: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Select nested prefix of sorted lateral `root_id`s so 50 ⊂ 250 ⊂ 1000 pairs are strictly nested."""
    lat = [r for r in labels if r.get("pair_kind") == "lateral"]
    uniq_roots = sorted({str(r["root_id"]) for r in lat})
    if n_pairs is not None:
        if n_pairs > len(uniq_roots):
            raise ValueError(f"Requested n_pairs={n_pairs}, but split only has {len(uniq_roots)} lateral pairs.")
        chosen_roots = uniq_roots[: int(n_pairs)]
    else:
        chosen_roots = uniq_roots
    root_set = set(chosen_roots)
    selected = [r for r in lat if str(r["root_id"]) in root_set]
    selected.sort(key=lambda r: (str(r["root_id"]), str(r["variant"])))
    return selected, chosen_roots


def _pick_negative_index(
    offsets_arr: np.ndarray,
    succ_vec: np.ndarray,
    rng: np.random.Generator,
    ratios: tuple[float, float, float] = (0.50, 0.25, 0.25),
) -> tuple[int, str]:
    """Sample a failing action index using 50% hard (6-12 mm) / 25% medium (18-48 mm) / 25% uniform with fallback."""
    pos_idx = np.nonzero(succ_vec)[0]
    neg_idx = np.nonzero(~succ_vec)[0]
    if neg_idx.size == 0:
        raise ValueError("No negative actions available")
    if pos_idx.size == 0:
        return int(rng.choice(neg_idx)), "fallback_single_class"

    # Compute minimum millimeter distance from each failing action to any winning action
    pos_offs = offsets_arr[pos_idx]
    neg_offs = offsets_arr[neg_idx]
    min_dist = np.min(np.abs(neg_offs[:, None] - pos_offs[None, :]), axis=1)

    hard = neg_idx[(min_dist >= 6) & (min_dist <= 12)]
    medium = neg_idx[(min_dist >= 18) & (min_dist <= 48)]
    uniform = neg_idx

    r_hard, r_med, r_uni = ratios
    u = float(rng.random())
    if u < r_hard:
        order = [("hard_6_12mm", hard), ("medium_18_48mm", medium), ("uniform", uniform)]
    elif u < r_hard + r_med:
        order = [("medium_18_48mm", medium), ("hard_6_12mm", hard), ("uniform", uniform)]
    else:
        order = [("uniform", uniform), ("medium_18_48mm", medium), ("hard_6_12mm", hard)]

    for bucket_name, pool in order:
        if pool.size > 0:
            return int(rng.choice(pool)), bucket_name
    return int(rng.choice(uniform)), "uniform"


def build_b1_training_examples(
    labels: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    seed: int = 101,
    epoch: int = 0,
    n_pairs: int | None = None,
    prompt_mode: str = "train",
    valid_history_ids: set[str] | None = None,
) -> tuple[list[B1TrainExample], dict[str, Any]]:
    """Build deterministic 50% action / 50% observation examples with hard negatives for one epoch.

    The exact `(history_id, goal_idx, offset_mm, label, obs_kind)` selection and shuffle order depend ONLY
    on `(seed, epoch, n_pairs)` — NEVER on `variant` or `prompt_mode` — guaranteeing an exact paired comparison
    across `b1.1`, `b1.1_code`, `b1.1_repeat_last`, `b1.1_repeat_first`, `b1.2`, and non-Qwen MLP baselines.
    """
    if prompt_mode not in ("train", "arbitrary_code"):
        raise ValueError(f"Training prompt_mode must be 'train' or 'arbitrary_code', got '{prompt_mode}'")

    selected, chosen_roots = select_nested_lateral_records(labels, n_pairs=n_pairs)
    if valid_history_ids is not None:
        selected = [r for r in selected if str(r["history_id"]) in valid_history_ids]
    if not selected:
        raise ValueError("No matching lateral training records available.")

    tcfg = cfg.get("training", {})
    raw_ratios = tcfg.get("hard_negative_ratios", [0.50, 0.25, 0.25])
    ratios = (float(raw_ratios[0]), float(raw_ratios[1]), float(raw_ratios[2]))
    goals = cfg["goals"]
    n_tmpl = len(cfg["prompts"]["action_train"])

    # Separate RNG streams so action sampling, observation balancing, and final shuffle are fully reproducible
    rng_act = np.random.default_rng(int(seed) * 1009 + int(epoch) * 37 + 1)
    rng_obs = np.random.default_rng(int(seed) * 1009 + int(epoch) * 37 + 2)
    rng_shuf = np.random.default_rng(int(seed) * 1009 + int(epoch) * 37 + 3)

    action_examples: list[B1TrainExample] = []
    neg_bucket_counts: dict[str, int] = {
        "hard_6_12mm": 0,
        "medium_18_48mm": 0,
        "uniform": 0,
        "fallback_single_class": 0,
    }
    single_class_cases = 0
    unique_trajectories: set[tuple[str, int]] = set()

    for rec in selected:
        hid = str(rec["history_id"])
        rid = str(rec["root_id"])
        offsets_arr = np.asarray(rec["action_offsets_mm"], dtype=np.int64)
        for g_idx, g_cfg in enumerate(goals):
            g_name = str(g_cfg["name"])
            succ_vec = np.asarray(rec["action_success"][g_idx], dtype=bool)
            pos_idx = np.nonzero(succ_vec)[0]
            neg_idx = np.nonzero(~succ_vec)[0]

            picked: list[tuple[int, float, str]] = []
            if pos_idx.size > 0 and neg_idx.size > 0:
                p_i = int(rng_act.choice(pos_idx))
                n_i, bkt = _pick_negative_index(offsets_arr, succ_vec, rng_act, ratios=ratios)
                picked.append((p_i, 1.0, "positive"))
                picked.append((n_i, 0.0, bkt))
                neg_bucket_counts[bkt] = neg_bucket_counts.get(bkt, 0) + 1
            else:
                single_class_cases += 1
                pool = pos_idx if pos_idx.size > 0 else neg_idx
                lbl = 1.0 if pos_idx.size > 0 else 0.0
                chosen_idxs = (
                    rng_act.choice(pool, size=2, replace=False).tolist()
                    if pool.size >= 2
                    else [int(pool[0]), int(pool[0])]
                )
                bkt_name = "fallback_single_class_pos" if lbl > 0.5 else "fallback_single_class"
                for idx_i in chosen_idxs:
                    picked.append((int(idx_i), lbl, bkt_name))
                if lbl <= 0.5:
                    neg_bucket_counts["fallback_single_class"] += len(chosen_idxs)

            for idx_i, lbl, bkt in picked:
                off_mm = int(offsets_arr[idx_i])
                unique_trajectories.add((hid, off_mm))
                tmpl_i = int(rng_act.integers(0, max(n_tmpl, 1)))
                q_str = format_action_question(
                    cfg,
                    off_mm,
                    g_name,
                    prompt_mode=prompt_mode,
                    template_idx=tmpl_i,
                )
                action_examples.append(
                    B1TrainExample(
                        history_id=hid,
                        root_id=rid,
                        kind="action",
                        question=q_str,
                        label=lbl,
                        goal_idx=g_idx,
                        goal_name=g_name,
                        offset_mm=off_mm,
                        neg_bucket=bkt,
                    )
                )

    # Balanced observation questions: match total count of action_examples (exact 50/50 mix!)
    target_obs_total = len(action_examples)
    obs_families = [
        ("direction", "moving_up"),
        ("speed", "fast_speed"),
        ("rotation", "rotating_cw"),
    ]
    obs_pools: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for fam, key in obs_families:
        pos_recs = [r for r in selected if r["obs_labels"].get(key) is True]
        neg_recs = [r for r in selected if r["obs_labels"].get(key) is False]
        if pos_recs and neg_recs:
            obs_pools[fam] = (pos_recs, neg_recs)

    obs_examples: list[B1TrainExample] = []
    obs_counts: dict[str, int] = {fam: 0 for fam, _ in obs_families}
    active_fams = list(obs_pools.keys())
    if active_fams:
        per_fam = target_obs_total // len(active_fams)
        rem = target_obs_total - per_fam * len(active_fams)
        for fi, fam in enumerate(active_fams):
            n_fam = per_fam + (1 if fi < rem else 0)
            n_pos = n_fam // 2
            n_neg = n_fam - n_pos
            pos_recs, neg_recs = obs_pools[fam]
            q_obs = format_observation_question(cfg, fam, prompt_mode=prompt_mode)
            for _ in range(n_pos):
                r = pos_recs[int(rng_obs.integers(0, len(pos_recs)))]
                obs_examples.append(
                    B1TrainExample(
                        history_id=str(r["history_id"]),
                        root_id=str(r["root_id"]),
                        kind=f"obs_{fam}",
                        question=q_obs,
                        label=1.0,
                    )
                )
            for _ in range(n_neg):
                r = neg_recs[int(rng_obs.integers(0, len(neg_recs)))]
                obs_examples.append(
                    B1TrainExample(
                        history_id=str(r["history_id"]),
                        root_id=str(r["root_id"]),
                        kind=f"obs_{fam}",
                        question=q_obs,
                        label=0.0,
                    )
                )
            obs_counts[fam] = n_fam

    all_examples = action_examples + obs_examples
    order = rng_shuf.permutation(len(all_examples))
    shuffled = [all_examples[int(i)] for i in order]

    stats = {
        "seed": int(seed),
        "epoch": int(epoch),
        "n_pairs": len(chosen_roots),
        "n_unique_histories": len({r["history_id"] for r in selected}),
        "n_unique_trajectories_sampled": len(unique_trajectories),
        "n_action_examples": len(action_examples),
        "n_obs_examples": len(obs_examples),
        "n_total_examples": len(shuffled),
        "obs_counts_by_family": obs_counts,
        "neg_bucket_counts": neg_bucket_counts,
        "single_class_goal_cases": single_class_cases,
        "prompt_mode": prompt_mode,
    }
    return shuffled, stats


def compute_warmup_cosine_lr_mult(step_idx: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    """Linear warmup over `warmup_steps` updates followed by cosine decay to `min_ratio`."""
    if total_steps <= 1:
        return 1.0
    w = max(1, min(int(warmup_steps), max(1, total_steps // 2)))
    if step_idx < w:
        return 0.05 + 0.95 * (float(step_idx + 1) / float(w))
    prog = float(step_idx - w) / max(float(total_steps - w), 1.0)
    prog = min(max(prog, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def _git_head_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        return out
    except Exception:
        return "unknown"


def _sync_dir_to_drive(src_dir: Path, drive_dest: Path | None) -> None:
    """Non-destructive sync to Google Drive FUSE: atomically replaces files without wiping prior checkpoints first."""
    if drive_dest is None or not src_dir.exists():
        return
    drive_dest.mkdir(parents=True, exist_ok=True)
    for item in src_dir.rglob("*"):
        rel = item.relative_to(src_dir)
        dst = drive_dest / rel
        if item.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".{dst.name}.sync_tmp"
        shutil.copy2(item, tmp)
        tmp.replace(dst)


def _save_trainer_checkpoint(
    wrapper: GateB1QwenModel,
    opt: Any,
    sched: Any,
    ckpt_dir: Path,
    state_meta: dict[str, Any],
) -> Path:
    import torch

    tmp_dir = ckpt_dir.parent / f"{ckpt_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    wrapper.save_checkpoint(tmp_dir)
    torch.save(
        {
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "meta": state_meta,
        },
        tmp_dir / "trainer_state.pt",
    )
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    tmp_dir.replace(ckpt_dir)
    return ckpt_dir


def _load_trainer_checkpoint(
    wrapper: GateB1QwenModel,
    opt: Any,
    sched: Any,
    ckpt_dir: Path,
) -> dict[str, Any] | None:
    import torch

    st_path = ckpt_dir / "trainer_state.pt"
    if not (ckpt_dir / "projector.pt").exists() or not st_path.exists():
        return None
    wrapper.load_checkpoint(ckpt_dir)
    st = torch.load(st_path, map_location="cpu", weights_only=False)
    opt.load_state_dict(st["optimizer"])
    sched.load_state_dict(st["scheduler"])
    return dict(st.get("meta") or {})


def _check_vram_guard(device: str, min_free_gib: float = 2.0) -> tuple[float, float]:
    import torch

    if device != "cuda":
        return 0.0, 0.0
    alloc_gb = float(torch.cuda.max_memory_allocated()) / (1024**3)
    res_gb = float(torch.cuda.max_memory_reserved()) / (1024**3)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    # Account for live driver free memory plus PyTorch's reusable cached headroom
    reusable_bytes = max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
    eff_free_gb = float(free_bytes + reusable_bytes) / (1024**3)
    total_gb = float(total_bytes) / (1024**3)
    if min_free_gib > 0.0 and eff_free_gb < min_free_gib:
        raise RuntimeError(
            f"VRAM headroom guard triggered: allocated={alloc_gb:.2f} GiB / total={total_gb:.2f} GiB "
            f"(effective_free={eff_free_gb:.2f} GiB < {min_free_gib:.2f} GiB)"
        )
    return round(alloc_gb, 3), round(res_gb, 3)


def train_b1_variant(
    cfg: dict[str, Any],
    *,
    variant: str = "b1.1",
    clip_mode: str = "full",
    train_split: str = "train",
    val_split: str = "val",
    n_pairs: int | None = None,
    seed: int = 101,
    max_epochs: int | None = None,
    run_dir: Path | str | None = None,
    out_dir: Path | None = None,
    resume: bool = True,
    max_updates: int | None = None,
    val_max_pairs: int | None = None,
    drive_sync_dir: Path | None = None,
    llm_override: Any = None,
    tokenizer_override: Any = None,
) -> dict[str, Any]:
    """Train one Gate B1 variant (`b1.1`, `b1.1_code`, `b1.2`) with deterministic hard negatives, warmup, and resume."""
    import torch
    import torch.nn.functional as F

    from embodied_rl.b1.evaluate import evaluate_b1_model_split

    if variant not in ("b1.1", "b1.1_code", "b1.2"):
        raise ValueError(f"Unsupported variant '{variant}'")
    prompt_mode = "arbitrary_code" if variant == "b1.1_code" else "train"

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    ds_dir = get_dataset_dir(cfg, out_dir=out_dir)
    tr_manifest = load_split_manifest(ds_dir, train_split)
    tr_expected_hids = {str(r["history_id"]) for r in tr_manifest}
    tr_cache_dir = resolve_vision_cache_dir(cfg, train_split, out_dir=out_dir, clip_mode=clip_mode)
    tr_feats, vis_meta = load_vision_cache(tr_cache_dir, verify_checksums=True, expected_history_ids=tr_expected_hids)
    tr_labels = [
        json.loads(ln)
        for ln in (ds_dir / "splits" / train_split / "labels.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    # Validation cache (optional if val_split is present)
    val_feats = None
    val_labels: list[dict[str, Any]] = []
    val_labels_path = ds_dir / "splits" / val_split / "labels.jsonl"
    if val_labels_path.exists():
        va_manifest = load_split_manifest(ds_dir, val_split)
        va_expected_hids = {str(r["history_id"]) for r in va_manifest}
        va_cache_dir = resolve_vision_cache_dir(cfg, val_split, out_dir=out_dir, clip_mode=clip_mode)
        if (va_cache_dir / "index.json").exists():
            val_feats, _ = load_vision_cache(va_cache_dir, verify_checksums=True, expected_history_ids=va_expected_hids)
            val_labels = [
                json.loads(ln) for ln in val_labels_path.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]

    tcfg = cfg["training"]
    eff_epochs = int(max_epochs if max_epochs is not None else tcfg.get("max_epochs", 3))
    micro_bs = int(tcfg.get("micro_batch", 4))
    grad_accum = int(tcfg.get("grad_accum", 4))
    eff_bs = micro_bs * grad_accum
    grad_clip = float(tcfg.get("grad_clip", 1.0))

    pair_tag = f"p{n_pairs}" if n_pairs is not None else "pall"
    rdir = (
        Path(run_dir)
        if run_dir is not None
        else Path(cfg.get("runs_root", "runs/b1")) / f"{variant}_{clip_mode}_{pair_tag}_s{seed}"
    )
    rdir.mkdir(parents=True, exist_ok=True)
    metrics_path = rdir / "metrics.jsonl"
    ckpt_latest = rdir / "ckpt_latest"
    ckpt_best = rdir / "ckpt_best"

    wrapper = GateB1QwenModel.from_config(
        cfg,
        d_vis=int(vis_meta["d_vis"]),
        variant=variant,
        llm_override=llm_override,
        tokenizer_override=tokenizer_override,
    )
    param_audit = wrapper.trainable_parameter_audit()

    # Pre-build epoch 0 to compute exact update schedule
    ep0_examples, ep0_stats = build_b1_training_examples(
        tr_labels,
        cfg,
        seed=seed,
        epoch=0,
        n_pairs=n_pairs,
        prompt_mode=prompt_mode,
        valid_history_ids=set(tr_feats.keys()),
    )
    updates_per_epoch = max(1, math.ceil(len(ep0_examples) / eff_bs))
    total_updates = updates_per_epoch * eff_epochs
    if max_updates is not None:
        total_updates = min(total_updates, int(max_updates))
    warmup_updates = max(
        int(tcfg.get("min_warmup_updates", 20)),
        int(round(float(tcfg.get("warmup_ratio", 0.05)) * total_updates)),
    )
    warmup_updates = min(warmup_updates, max(1, total_updates // 2))

    opt = torch.optim.AdamW(
        wrapper.parameter_groups(
            lr_projector=float(tcfg.get("lr_projector", 1e-4)),
            lr_lora=float(tcfg.get("lr_lora", 2e-5)),
        ),
        weight_decay=float(tcfg.get("weight_decay", 1e-2)),
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda st: compute_warmup_cosine_lr_mult(st, total_updates, warmup_updates),
    )

    start_epoch = 0
    resume_b_start = 0
    global_update = 0
    best_val_success = -1.0
    best_epoch = -1
    if resume:
        restored = _load_trainer_checkpoint(wrapper, opt, sched, ckpt_latest)
        if restored is not None:
            start_epoch = int(restored.get("next_epoch", 0))
            resume_b_start = int(restored.get("next_batch_start", 0))
            global_update = int(restored.get("global_update", 0))
            best_val_success = float(restored.get("best_val_success", -1.0))
            best_epoch = int(restored.get("best_epoch", -1))
            print(
                f"[GateB1/train:{variant}] Resumed from {ckpt_latest} "
                f"(epoch={start_epoch}, b_start={resume_b_start}, update={global_update}, best_val={best_val_success:.4f})",
                flush=True,
            )

    # Guard: if already completed all epochs/updates, preserve existing cost.json instead of overwriting with wall_s=0!
    cost_path = rdir / "cost.json"
    already_done = (start_epoch >= eff_epochs) or (max_updates is not None and global_update >= max_updates)
    if already_done and cost_path.exists():
        print(f"[GateB1/train:{variant}] Run already complete at {rdir}; preserving existing cost.json.", flush=True)
        existing_cost = json.loads(cost_path.read_text(encoding="utf-8"))
        del wrapper, opt, sched
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return existing_cost

    run_meta = {
        "variant": variant,
        "clip_mode": clip_mode,
        "prompt_mode": prompt_mode,
        "train_split": train_split,
        "val_split": val_split,
        "n_pairs": ep0_stats["n_pairs"],
        "n_train_histories": ep0_stats["n_unique_histories"],
        "seed": seed,
        "max_epochs": eff_epochs,
        "micro_batch": micro_bs,
        "grad_accum": grad_accum,
        "effective_batch": eff_bs,
        "total_updates": total_updates,
        "warmup_updates": warmup_updates,
        "dataset_hash": compute_dataset_hash(cfg),
        "train_cache_key": vis_meta["cache_key"],
        "checkpoint_sha256": vis_meta.get("checkpoint_sha256", ""),
        "git_sha": _git_head_sha(),
        "trainable_audit": param_audit,
        "epoch0_sampling_stats": ep0_stats,
    }
    (rdir / "run_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")

    t_wall0 = time.perf_counter()
    if wrapper.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    last_val_report: dict[str, Any] | None = None
    trainable_params = [p for p in wrapper.projector.parameters() if p.requires_grad] + [
        p for p in wrapper.llm.parameters() if p.requires_grad
    ]

    for ep in range(start_epoch, eff_epochs):
        if max_updates is not None and global_update >= max_updates:
            break
        examples, ep_stats = (
            (ep0_examples, ep0_stats)
            if ep == 0
            else build_b1_training_examples(
                tr_labels,
                cfg,
                seed=seed,
                epoch=ep,
                n_pairs=n_pairs,
                prompt_mode=prompt_mode,
                valid_history_ids=set(tr_feats.keys()),
            )
        )
        print(
            f"[GateB1/train:{variant}:s{seed}] Epoch {ep + 1}/{eff_epochs} "
            f"({ep_stats['n_total_examples']} ex = {ep_stats['n_action_examples']} act + {ep_stats['n_obs_examples']} obs, "
            f"buckets={ep_stats['neg_bucket_counts']})",
            flush=True,
        )

        wrapper.train_mode()
        ep_loss_sum = 0.0
        ep_correct = 0
        ep_seen = 0
        last_proj_gn = 0.0
        last_lora_gn = 0.0
        cuda_sync(wrapper.device)
        t_ep0 = time.perf_counter()

        stopped_mid_epoch = False
        b_init = resume_b_start if ep == start_epoch else 0
        resume_b_start = 0

        for b_start in range(b_init, len(examples), eff_bs):
            if max_updates is not None and global_update >= max_updates:
                stopped_mid_epoch = True
                break
            chunk = examples[b_start : b_start + eff_bs]
            opt.zero_grad(set_to_none=True)
            upd_loss = 0.0
            cuda_sync(wrapper.device)
            t_u0 = time.perf_counter()

            for m_start in range(0, len(chunk), micro_bs):
                sub = chunk[m_start : m_start + micro_bs]
                vis_np = np.stack([tr_feats[ex.history_id] for ex in sub], axis=0)
                vis_t = torch.from_numpy(vis_np)
                qs = [ex.question for ex in sub]
                ys = torch.tensor([ex.label for ex in sub], dtype=torch.float32, device=wrapper.device)

                scores = wrapper.score_binary(vis_t, qs, include_vision=True)
                if not bool(torch.isfinite(scores).all().item()):
                    raise RuntimeError(f"Non-finite scores at update {global_update + 1}!")
                loss = F.binary_cross_entropy_with_logits(scores, ys) * (len(sub) / len(chunk))
                if not bool(torch.isfinite(loss).item()):
                    raise RuntimeError(f"Non-finite loss at update {global_update + 1}!")
                loss.backward()

                upd_loss += float(loss.item())
                ep_loss_sum += float(loss.item()) * len(chunk)
                ep_correct += int(((scores.detach() > 0.0) == (ys > 0.5)).sum().item())
                ep_seen += len(sub)

            proj_grads = [p.grad for p in wrapper.projector.parameters() if p.grad is not None]
            if not proj_grads:
                raise RuntimeError(f"Missing projector gradients at update {global_update + 1}!")
            last_proj_gn = float(torch.sqrt(sum((g.float() * g.float()).sum() for g in proj_grads)).item())
            if not math.isfinite(last_proj_gn) or last_proj_gn <= 0.0:
                raise RuntimeError(f"Invalid projector grad norm {last_proj_gn} at update {global_update + 1}!")

            lora_grads = [p.grad for p in wrapper.llm.parameters() if p.requires_grad and p.grad is not None]
            if variant == "b1.2":
                if not lora_grads:
                    raise RuntimeError(f"Missing LoRA gradients for b1.2 at update {global_update + 1}!")
                last_lora_gn = float(torch.sqrt(sum((g.float() * g.float()).sum() for g in lora_grads)).item())
                if not math.isfinite(last_lora_gn) or last_lora_gn <= 0.0:
                    raise RuntimeError(f"Invalid LoRA grad norm {last_lora_gn} at update {global_update + 1}!")
            else:
                last_lora_gn = 0.0

            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)
            opt.step()
            sched.step()
            global_update += 1
            cuda_sync(wrapper.device)
            u_sec = time.perf_counter() - t_u0
            alloc_gb, res_gb = _check_vram_guard(wrapper.device, min_free_gib=2.0)

            if global_update % 25 == 0 or global_update == 1:
                row = {
                    "step": global_update,
                    "epoch": ep + 1,
                    "variant": variant,
                    "clip_mode": clip_mode,
                    "seed": seed,
                    "n_train_histories": ep_stats["n_unique_histories"],
                    "loss_qa": round(upd_loss, 5),
                    "train_running_acc": round(ep_correct / max(ep_seen, 1), 4),
                    "proj_grad_norm": round(last_proj_gn, 4),
                    "lora_grad_norm": round(last_lora_gn, 4),
                    "lr_projector": round(float(opt.param_groups[0]["lr"]), 8),
                    "peak_vram_gb": res_gb,
                    "peak_vram_alloc_gb": alloc_gb,
                    "step_seconds": round(u_sec, 3),
                }
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(row) + "\n")

            # Periodic mid-epoch checkpointing (every 250 updates) so timeouts never lose hours of work
            next_b = b_start + eff_bs
            if global_update % 250 == 0 and next_b < len(examples):
                _save_trainer_checkpoint(
                    wrapper,
                    opt,
                    sched,
                    ckpt_latest,
                    {
                        "next_epoch": ep,
                        "next_batch_start": next_b,
                        "global_update": global_update,
                        "best_val_success": best_val_success,
                        "best_epoch": best_epoch,
                    },
                )
                if drive_sync_dir is not None:
                    _sync_dir_to_drive(rdir, drive_sync_dir / rdir.name)

        if stopped_mid_epoch:
            _save_trainer_checkpoint(
                wrapper,
                opt,
                sched,
                ckpt_latest,
                {
                    "next_epoch": ep,
                    "next_batch_start": b_start,
                    "global_update": global_update,
                    "best_val_success": best_val_success,
                    "best_epoch": best_epoch,
                },
            )
            if drive_sync_dir is not None:
                _sync_dir_to_drive(rdir, drive_sync_dir / rdir.name)
            break

        cuda_sync(wrapper.device)
        ep_sec = time.perf_counter() - t_ep0
        alloc_gb, res_gb = _check_vram_guard(wrapper.device, min_free_gib=2.0)

        # End-of-epoch validation
        val_metrics: dict[str, Any] = {}
        if val_feats is not None and val_labels:
            last_val_report = evaluate_b1_model_split(
                wrapper,
                cfg,
                val_feats,
                val_labels,
                split_name=val_split,
                prompt_mode=prompt_mode,
                max_pairs=val_max_pairs,
                predictions_path=rdir / f"predictions_{val_split}_ep{ep + 1}.jsonl",
                run_kv_parity_check=(ep == 0),
                n_kv_parity_histories=min(8, int(tcfg.get("kv_parity_eval_histories", 16))),
            )
            val_metrics = {
                "val_dir_bacc": last_val_report["obs_metrics"]["direction"]["balanced_accuracy"],
                "val_spd_bacc": last_val_report["obs_metrics"]["speed"]["balanced_accuracy"],
                "val_rot_bacc": last_val_report["obs_metrics"]["rotation"]["balanced_accuracy"],
                "val_task_success": last_val_report["task_metrics"]["overall_success"],
                "val_both_directions": last_val_report["task_metrics"]["both_directions_success"],
                "val_both_goals": last_val_report["task_metrics"]["both_goals_success"],
                "val_auprc": last_val_report["task_metrics"]["auprc"],
                "val_adjacent_pair_acc": last_val_report["task_metrics"]["adjacent_action_pair_acc"],
            }
            cur_val = float(val_metrics["val_task_success"] or 0.0)
            # Earliest checkpoint wins ties (Section 3.4)
            if cur_val > best_val_success:
                best_val_success = cur_val
                best_epoch = ep + 1
                _save_trainer_checkpoint(
                    wrapper,
                    opt,
                    sched,
                    ckpt_best,
                    {
                        "best_epoch": best_epoch,
                        "global_update": global_update,
                        "best_val_success": best_val_success,
                        "variant": variant,
                        "clip_mode": clip_mode,
                        "seed": seed,
                    },
                )
                # Copy winning predictions to canonical predictions.jsonl for dashboard heatmap!
                src_pred = rdir / f"predictions_{val_split}_ep{ep + 1}.jsonl"
                if src_pred.exists():
                    shutil.copy2(src_pred, rdir / "predictions.jsonl")

        ep_row = {
            "step": global_update,
            "epoch": ep + 1,
            "event": "epoch_end",
            "variant": variant,
            "clip_mode": clip_mode,
            "seed": seed,
            "n_train_histories": ep_stats["n_unique_histories"],
            "loss_qa": round(ep_loss_sum / max(ep_seen, 1), 5),
            "train_acc": round(ep_correct / max(ep_seen, 1), 4),
            "proj_grad_norm": round(last_proj_gn, 4),
            "lora_grad_norm": round(last_lora_gn, 4),
            "peak_vram_gb": res_gb,
            "epoch_seconds": round(ep_sec, 2),
            "examples_per_sec": round(ep_seen / max(ep_sec, 1e-3), 2),
            **val_metrics,
        }
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(ep_row) + "\n")

        _save_trainer_checkpoint(
            wrapper,
            opt,
            sched,
            ckpt_latest,
            {
                "next_epoch": ep + 1,
                "next_batch_start": 0,
                "global_update": global_update,
                "best_val_success": best_val_success,
                "best_epoch": best_epoch,
            },
        )
        if wrapper.device == "cuda":
            torch.cuda.empty_cache()
        if drive_sync_dir is not None:
            _sync_dir_to_drive(rdir, drive_sync_dir / rdir.name)
        print(
            f"[GateB1/train:{variant}:s{seed}] End epoch {ep + 1}: train_acc={100*ep_row['train_acc']:.1f}% "
            f"| val_succ={val_metrics.get('val_task_success')} | val_dir={val_metrics.get('val_dir_bacc')} "
            f"| adj_acc={val_metrics.get('val_adjacent_pair_acc')} | {ep_row['examples_per_sec']} ex/s",
            flush=True,
        )

    total_wall_s = time.perf_counter() - t_wall0
    cost_summary = {
        "variant": variant,
        "clip_mode": clip_mode,
        "seed": seed,
        "n_pairs": ep0_stats["n_pairs"],
        "n_train_histories": ep0_stats["n_unique_histories"],
        "total_updates": global_update,
        "wall_seconds": round(total_wall_s, 2),
        "best_epoch": best_epoch,
        "best_val_task_success": round(best_val_success, 4) if best_val_success >= 0 else None,
        "last_val_report": last_val_report,
    }
    (rdir / "cost.json").write_text(json.dumps(cost_summary, indent=2) + "\n", encoding="utf-8")

    # Release GPU memory cleanly
    del wrapper, opt, sched
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cost_summary


def benchmark_b1_throughput(
    cfg: dict[str, Any],
    *,
    variant: str = "b1.1",
    train_split: str = "train",
    val_split: str = "val",
    n_warmup_updates: int = 3,
    n_timed_updates: int = 20,
    n_eval_histories: int = 50,
    out_dir: Path | None = None,
    report_path: Path | None = None,
    llm_override: Any = None,
    tokenizer_override: Any = None,
) -> dict[str, Any]:
    """Phase 3B CUDA-synchronized throughput benchmark: 20 updates + 50-history eval + KV action parity."""
    import torch
    import torch.nn.functional as F

    from embodied_rl.b1.evaluate import evaluate_b1_model_split

    ds_dir = get_dataset_dir(cfg, out_dir=out_dir)
    tr_manifest = load_split_manifest(ds_dir, train_split)
    tr_cache = resolve_vision_cache_dir(cfg, train_split, out_dir=out_dir, clip_mode="full")
    tr_feats, vis_meta = load_vision_cache(
        tr_cache, verify_checksums=True, expected_history_ids={str(r["history_id"]) for r in tr_manifest}
    )
    tr_labels = [
        json.loads(ln)
        for ln in (ds_dir / "splits" / train_split / "labels.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    va_split_eff = val_split if (ds_dir / "splits" / val_split / "labels.jsonl").exists() else train_split
    va_manifest = load_split_manifest(ds_dir, va_split_eff)
    va_cache = resolve_vision_cache_dir(cfg, va_split_eff, out_dir=out_dir, clip_mode="full")
    va_feats, _ = load_vision_cache(
        va_cache, verify_checksums=True, expected_history_ids={str(r["history_id"]) for r in va_manifest}
    )
    va_labels = [
        json.loads(ln)
        for ln in (ds_dir / "splits" / va_split_eff / "labels.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    tcfg = cfg["training"]
    micro_bs = int(tcfg.get("micro_batch", 4))
    grad_accum = int(tcfg.get("grad_accum", 4))
    eff_bs = micro_bs * grad_accum
    examples, _ = build_b1_training_examples(
        tr_labels, cfg, seed=101, epoch=0, valid_history_ids=set(tr_feats.keys())
    )

    wrapper = GateB1QwenModel.from_config(
        cfg, d_vis=int(vis_meta["d_vis"]), variant=variant, llm_override=llm_override, tokenizer_override=tokenizer_override
    )
    opt = torch.optim.AdamW(
        wrapper.parameter_groups(
            lr_projector=float(tcfg.get("lr_projector", 1e-4)),
            lr_lora=float(tcfg.get("lr_lora", 2e-5)),
        ),
        weight_decay=float(tcfg.get("weight_decay", 1e-2)),
    )
    if wrapper.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    wrapper.train_mode()
    total_run_upd = n_warmup_updates + n_timed_updates
    t_start = 0.0
    timed_examples = 0
    for u in range(total_run_upd):
        if u == n_warmup_updates:
            cuda_sync(wrapper.device)
            t_start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for m in range(grad_accum):
            idx0 = ((u * eff_bs) + m * micro_bs) % len(examples)
            sub = [examples[(idx0 + k) % len(examples)] for k in range(micro_bs)]
            vis_t = torch.from_numpy(np.stack([tr_feats[ex.history_id] for ex in sub], axis=0))
            ys = torch.tensor([ex.label for ex in sub], dtype=torch.float32, device=wrapper.device)
            scores = wrapper.score_binary(vis_t, [ex.question for ex in sub], include_vision=True)
            loss = F.binary_cross_entropy_with_logits(scores, ys) / grad_accum
            loss.backward()
            if u >= n_warmup_updates:
                timed_examples += micro_bs
        opt.step()
    cuda_sync(wrapper.device)
    train_s = time.perf_counter() - t_start
    ex_per_s = timed_examples / max(train_s, 1e-6)

    # Timed pure cached evaluation (unpolluted by uncached KV-parity pass!), clamped to available pairs
    avail_val_pairs = len({str(r["root_id"]) for r in va_labels if r.get("pair_kind") == "lateral"})
    eval_pairs = max(1, min(avail_val_pairs, max(2, n_eval_histories // 2)))
    cuda_sync(wrapper.device)
    t_e0 = time.perf_counter()
    eval_rep = evaluate_b1_model_split(
        wrapper,
        cfg,
        va_feats,
        va_labels,
        split_name=va_split_eff,
        max_pairs=eval_pairs,
        run_kv_parity_check=False,
    )
    cuda_sync(wrapper.device)
    eval_s = time.perf_counter() - t_e0
    n_eval_actual = int(eval_rep["n_histories_evaluated"])
    hist_per_s = n_eval_actual / max(eval_s, 1e-6)

    # Separate untimed KV-cache action & task-success parity audit (Astra Section 5)
    parity_pairs = max(1, min(eval_pairs, 8))
    parity_rep = evaluate_b1_model_split(
        wrapper,
        cfg,
        va_feats,
        va_labels,
        split_name=va_split_eff,
        max_pairs=parity_pairs,
        run_kv_parity_check=True,
        n_kv_parity_histories=min(16, parity_pairs * 2),
    )
    alloc_gb, res_gb = _check_vram_guard(wrapper.device, min_free_gib=0.0)

    # Project realistic Wall-Clock minutes for 2000-history 3-epoch training + 400-history val
    projected_2000_train_min = (48000.0 / max(ex_per_s, 1e-3)) / 60.0
    projected_400_val_min = (400.0 / max(hist_per_s, 1e-3)) / 60.0

    report = {
        "variant": variant,
        "device": wrapper.device,
        "micro_batch": micro_bs,
        "grad_accum": grad_accum,
        "n_timed_updates": n_timed_updates,
        "timed_examples": timed_examples,
        "train_seconds": round(train_s, 3),
        "examples_per_sec": round(ex_per_s, 3),
        "eval_histories": n_eval_actual,
        "eval_seconds": round(eval_s, 3),
        "eval_histories_per_sec": round(hist_per_s, 3),
        "peak_vram_allocated_gb": alloc_gb,
        "peak_vram_reserved_gb": res_gb,
        "kv_cache_action_parity": parity_rep.get("kv_cache_action_parity"),
        "projected_2000hist_3ep_train_min": round(projected_2000_train_min, 2),
        "projected_400hist_val_min": round(projected_400_val_min, 2),
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    del wrapper, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report
