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
import hashlib
import json
import math
import os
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


@dataclass(frozen=True)
class B1ActionUnit:
    """Two action candidates for the exact same `(history_id, goal_idx)` with identical prompt template.

    When `is_ranking_pair=True`, `first` is the winning action (`label=1.0`) and `second` is the failing action
    (`label=0.0`), trained via pairwise `softplus(s_neg - s_pos)`. When `is_ranking_pair=False` (unsolvable or
    all-positive single-class root), both candidates are trained via standard BCE (no fictitious ranking).
    """

    is_ranking_pair: bool
    first: B1TrainExample
    second: B1TrainExample


@dataclass(frozen=True)
class B1RankingUpdateBatch:
    """One optimizer update batch for pairwise ranking training (e.g. 4 action pairs = 8 fwds + 8 obs fwds = 16)."""

    action_units: tuple[B1ActionUnit, ...]
    obs_examples: tuple[B1TrainExample, ...]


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
) -> tuple[int, str, str]:
    """Sample a failing action index using a mixture of 50% hard (6-12 mm), 25% medium (18-48 mm), 25% uniform.

    Returns `(chosen_idx, sampling_bucket, actual_distance_bucket)` so both the chosen mixture component
    and the realized physical distance to the nearest winning offset are logged transparently.
    """
    pos_idx = np.nonzero(succ_vec)[0]
    neg_idx = np.nonzero(~succ_vec)[0]
    if neg_idx.size == 0:
        raise ValueError("No negative actions available")
    if pos_idx.size == 0:
        return int(rng.choice(neg_idx)), "fallback_single_class", "unsolvable"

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

    chosen_idx = int(rng.choice(uniform))
    chosen_bucket = "uniform"
    for bucket_name, pool in order:
        if pool.size > 0:
            chosen_idx = int(rng.choice(pool))
            chosen_bucket = bucket_name
            break

    d_mm = int(np.min(np.abs(int(offsets_arr[chosen_idx]) - pos_offs)))
    if d_mm <= 12:
        dist_bkt = "dist_6_12mm"
    elif d_mm <= 48:
        dist_bkt = "dist_18_48mm"
    else:
        dist_bkt = "dist_gt_48mm"
    return chosen_idx, chosen_bucket, dist_bkt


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
    across `b1.1`, `b1.1_ordered`, `b1.1_code`, `b1.1_repeat_last`, `b1.1_repeat_first`, `b1.2`, and non-Qwen MLP baselines.
    """
    if prompt_mode not in ("train", "arbitrary_code", "ordered_code"):
        raise ValueError(f"Training prompt_mode must be 'train', 'ordered_code', or 'arbitrary_code', got '{prompt_mode}'")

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

    rng_act = np.random.default_rng(int(seed) * 1009 + int(epoch) * 37 + 1)
    rng_obs = np.random.default_rng(int(seed) * 1009 + int(epoch) * 37 + 2)
    rng_shuf = np.random.default_rng(int(seed) * 1009 + int(epoch) * 37 + 3)
    rng_tmpl = np.random.default_rng(int(seed) * 1009 + int(epoch) * 37 + 4)

    action_examples: list[B1TrainExample] = []
    neg_bucket_counts: dict[str, int] = {
        "hard_6_12mm": 0,
        "medium_18_48mm": 0,
        "uniform": 0,
        "fallback_single_class": 0,
    }
    neg_distance_counts: dict[str, int] = {
        "dist_6_12mm": 0,
        "dist_18_48mm": 0,
        "dist_gt_48mm": 0,
        "unsolvable": 0,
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
                n_i, bkt, dist_bkt = _pick_negative_index(offsets_arr, succ_vec, rng_act, ratios=ratios)
                picked.append((p_i, 1.0, "positive"))
                picked.append((n_i, 0.0, bkt))
                neg_bucket_counts[bkt] = neg_bucket_counts.get(bkt, 0) + 1
                neg_distance_counts[dist_bkt] = neg_distance_counts.get(dist_bkt, 0) + 1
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
                    neg_distance_counts["unsolvable"] += len(chosen_idxs)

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
        "neg_actual_distance_counts": neg_distance_counts,
        "single_class_goal_cases": single_class_cases,
        "prompt_mode": prompt_mode,
    }
    return shuffled, stats


def build_b1_ranking_updates(
    labels: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    seed: int = 101,
    epoch: int = 0,
    n_pairs: int | None = None,
    prompt_mode: str = "train",
    eff_bs: int = 16,
    valid_history_ids: set[str] | None = None,
) -> tuple[list[B1RankingUpdateBatch], dict[str, Any]]:
    """Build deterministic pairwise-ranking update batches (50% action units / 50% obs questions, shared template per pair).

    Uses the exact same `(history_id, goal_idx, pos_offset, neg_offset)` selection RNGs as `build_b1_training_examples`,
    but binds both candidates of each `(history, goal)` into a `B1ActionUnit` sharing the exact same prompt template,
    and interleaves 4 action units (8 fwds) + 8 obs questions (8 fwds) per effective batch of 16 forwards.
    """
    if prompt_mode not in ("train", "arbitrary_code", "ordered_code"):
        raise ValueError(f"Training prompt_mode must be 'train', 'ordered_code', or 'arbitrary_code', got '{prompt_mode}'")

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

    rng_act = np.random.default_rng(int(seed) * 1009 + int(epoch) * 37 + 1)
    rng_obs = np.random.default_rng(int(seed) * 1009 + int(epoch) * 37 + 2)
    rng_shuf = np.random.default_rng(int(seed) * 1009 + int(epoch) * 37 + 3)
    rng_tmpl = np.random.default_rng(int(seed) * 1009 + int(epoch) * 37 + 4)

    action_units: list[B1ActionUnit] = []
    neg_bucket_counts: dict[str, int] = {
        "hard_6_12mm": 0,
        "medium_18_48mm": 0,
        "uniform": 0,
        "fallback_single_class": 0,
    }
    neg_distance_counts: dict[str, int] = {
        "dist_6_12mm": 0,
        "dist_18_48mm": 0,
        "dist_gt_48mm": 0,
        "unsolvable": 0,
    }
    single_class_cases = 0
    ranking_pair_cases = 0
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

            if pos_idx.size > 0 and neg_idx.size > 0:
                p_i = int(rng_act.choice(pos_idx))
                n_i, bkt, dist_bkt = _pick_negative_index(offsets_arr, succ_vec, rng_act, ratios=ratios)
                picked = [(p_i, 1.0, "positive"), (n_i, 0.0, bkt)]
                neg_bucket_counts[bkt] = neg_bucket_counts.get(bkt, 0) + 1
                neg_distance_counts[dist_bkt] = neg_distance_counts.get(dist_bkt, 0) + 1
                is_rank = True
                ranking_pair_cases += 1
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
                picked = [(int(idx_i), lbl, bkt_name) for idx_i in chosen_idxs]
                if lbl <= 0.5:
                    neg_bucket_counts["fallback_single_class"] += len(chosen_idxs)
                    neg_distance_counts["unsolvable"] += len(chosen_idxs)
                is_rank = False

            # Advance rng_act identically to build_b1_training_examples (2 draws) so 100% of sampled (pos, neg) offsets
            # match the BCE pilot identically, while drawing the shared pair template from an isolated rng_tmpl!
            for _ in picked:
                _ = int(rng_act.integers(0, max(n_tmpl, 1)))
            tmpl_i = int(rng_tmpl.integers(0, max(n_tmpl, 1)))
            pair_exs: list[B1TrainExample] = []
            for idx_i, lbl, bkt in picked:
                off_mm = int(offsets_arr[idx_i])
                unique_trajectories.add((hid, off_mm))
                q_str = format_action_question(
                    cfg,
                    off_mm,
                    g_name,
                    prompt_mode=prompt_mode,
                    template_idx=tmpl_i,
                )
                pair_exs.append(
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
            action_units.append(B1ActionUnit(is_ranking_pair=is_rank, first=pair_exs[0], second=pair_exs[1]))

    target_obs_total = 2 * len(action_units)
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

    act_order = rng_shuf.permutation(len(action_units))
    obs_order = rng_shuf.permutation(len(obs_examples))
    shuf_units = [action_units[int(i)] for i in act_order]
    shuf_obs = [obs_examples[int(i)] for i in obs_order]

    # Exact 50/50 forwards per optimizer update: e.g. eff_bs=16 -> 4 action units (8 fwds) + 8 obs (8 fwds)
    units_per_upd = max(1, int(eff_bs) // 4)
    obs_per_upd = max(1, int(eff_bs) - 2 * units_per_upd) if shuf_obs else 0
    n_updates = max(
        math.ceil(len(shuf_units) / units_per_upd) if shuf_units else 0,
        math.ceil(len(shuf_obs) / obs_per_upd) if (shuf_obs and obs_per_upd > 0) else 0,
    )
    batches: list[B1RankingUpdateBatch] = []
    for u_idx in range(n_updates):
        u_slice = tuple(shuf_units[u_idx * units_per_upd : (u_idx + 1) * units_per_upd])
        o_slice = tuple(shuf_obs[u_idx * obs_per_upd : (u_idx + 1) * obs_per_upd]) if obs_per_upd > 0 else ()
        if u_slice or o_slice:
            batches.append(B1RankingUpdateBatch(action_units=u_slice, obs_examples=o_slice))

    stats = {
        "seed": int(seed),
        "epoch": int(epoch),
        "n_pairs": len(chosen_roots),
        "n_unique_histories": len({r["history_id"] for r in selected}),
        "n_unique_trajectories_sampled": len(unique_trajectories),
        "n_action_units": len(action_units),
        "n_ranking_pairs": ranking_pair_cases,
        "n_action_examples": 2 * len(action_units),
        "n_obs_examples": len(obs_examples),
        "n_total_examples": 2 * len(action_units) + len(obs_examples),
        "n_updates": len(batches),
        "obs_counts_by_family": obs_counts,
        "neg_bucket_counts": neg_bucket_counts,
        "neg_actual_distance_counts": neg_distance_counts,
        "single_class_goal_cases": single_class_cases,
        "prompt_mode": prompt_mode,
        "action_loss_type": "rank",
    }
    return batches, stats


def _new_epoch_accum() -> dict[str, float]:
    return {
        "loss_sum": 0.0,
        "upd_count": 0.0,
        "correct": 0.0,
        "seen": 0.0,
        "obs_dir_loss": 0.0,
        "obs_dir_n": 0.0,
        "obs_spd_loss": 0.0,
        "obs_spd_n": 0.0,
        "obs_rot_loss": 0.0,
        "obs_rot_n": 0.0,
        "act_bce_loss": 0.0,
        "act_bce_n": 0.0,
        "act_rank_loss": 0.0,
        "act_rank_n": 0.0,
        "act_rank_correct": 0.0,
        "act_rank_margin_sum": 0.0,
        "grad_clipped_n": 0.0,
    }


def _summarize_epoch_accum(acc: dict[str, float]) -> dict[str, float | None]:
    def _avg(num_k: str, den_k: str, digits: int = 5) -> float | None:
        den = acc.get(den_k, 0.0)
        return round(acc[num_k] / den, digits) if den > 0.0 else None

    return {
        "loss_obs_direction": _avg("obs_dir_loss", "obs_dir_n"),
        "loss_obs_speed": _avg("obs_spd_loss", "obs_spd_n"),
        "loss_obs_rotation": _avg("obs_rot_loss", "obs_rot_n"),
        "loss_action_rank": _avg("act_rank_loss", "act_rank_n"),
        "loss_action_bce": _avg("act_bce_loss", "act_bce_n"),
        "train_pair_accuracy": _avg("act_rank_correct", "act_rank_n", digits=4),
        "mean_pos_neg_margin": _avg("act_rank_margin_sum", "act_rank_n", digits=4),
        "gradient_clip_fraction": _avg("grad_clipped_n", "upd_count", digits=4),
    }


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


def _sha256_file_train(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint_generation_sha256(
    src_run_dir: Path,
    dst_gen_dir: Path,
    *,
    variant: str,
) -> dict[str, Any]:
    """Verify required checkpoint artifacts in `dst_gen_dir` exist and match exact SHA-256 of `src_run_dir`."""
    required_rel_groups = [
        ("ckpt_latest/projector.pt",),
        ("ckpt_latest/trainer_state.pt",),
        ("ckpt_latest/audit.json",),
    ]
    if variant == "b1.2":
        required_rel_groups.append(("ckpt_latest/lora/adapter_model.safetensors", "ckpt_latest/lora/adapter_model.bin"))
    if (src_run_dir / "ckpt_best" / "projector.pt").exists():
        required_rel_groups.extend(
            [
                ("ckpt_best/projector.pt",),
                ("ckpt_best/trainer_state.pt",),
                ("ckpt_best/audit.json",),
            ]
        )
        if variant == "b1.2":
            required_rel_groups.append(("ckpt_best/lora/adapter_model.safetensors", "ckpt_best/lora/adapter_model.bin"))

    verified_files: dict[str, str] = {}
    errors: list[str] = []
    for candidates in required_rel_groups:
        src_match = None
        for rel in candidates:
            if (src_run_dir / rel).exists():
                src_match = rel
                break
        if src_match is None:
            errors.append(f"Source run missing required checkpoint file (one of {candidates})")
            continue
        dst_p = dst_gen_dir / src_match
        if not dst_p.exists():
            errors.append(f"Destination Drive generation missing required checkpoint file: {src_match}")
            continue
        src_sha = _sha256_file_train(src_run_dir / src_match)
        dst_sha = _sha256_file_train(dst_p)
        if src_sha != dst_sha:
            errors.append(f"SHA-256 mismatch for {src_match} (src={src_sha[:12]}, dst={dst_sha[:12]})")
            continue
        verified_files[src_match] = dst_sha

    return {
        "verified": len(errors) == 0 and len(verified_files) > 0,
        "errors": errors,
        "verified_files": verified_files,
    }


_DRIVE_ADMIN_NAMES = {
    "generations",
    "latest_manifest.json",
    "job_verification.json",
    "b1_train_reports.tar.gz",
    "b1_train_remote.log",
}


def _is_snapshot_excluded(rel: Path) -> bool:
    if not rel.parts:
        return True
    if rel.parts[0] in _DRIVE_ADMIN_NAMES:
        return True
    return any(".tmp" in p or ".sync_tmp" in p for p in rel.parts)


def _sync_dir_to_drive(src_dir: Path, drive_dest: Path | str | None, *, variant: str = "b1.1") -> dict[str, Any] | None:
    """Generationed, SHA-256-verified checkpoint sync to Google Drive (mounted FUSE or `rclone:` URI)."""
    if drive_dest is None or not src_dir.exists():
        return None
    from embodied_rl.b1.rclone_sync import is_rclone_uri, sync_checkpoint_generation_to_rclone

    if is_rclone_uri(drive_dest):
        return sync_checkpoint_generation_to_rclone(src_dir, str(drive_dest), variant=variant)
    drive_dest = Path(drive_dest)
    drive_dest.mkdir(parents=True, exist_ok=True)
    gens_root = drive_dest / "generations"
    gens_root.mkdir(parents=True, exist_ok=True)
    existing = sorted(p.name for p in gens_root.iterdir() if p.is_dir() and p.name.startswith("gen_"))
    next_idx = (int(existing[-1].split("_")[1]) + 1) if existing else 1
    gen_name = f"gen_{next_idx:04d}"
    gen_dir = gens_root / gen_name
    gen_dir.mkdir(parents=True, exist_ok=True)

    for item in src_dir.rglob("*"):
        if item.is_dir():
            continue
        rel = item.relative_to(src_dir)
        if _is_snapshot_excluded(rel):
            continue
        dst_gen_file = gen_dir / rel
        dst_gen_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, dst_gen_file)

    ver = verify_checkpoint_generation_sha256(src_dir, gen_dir, variant=variant)
    if not ver["verified"]:
        raise RuntimeError(f"Drive checkpoint generation verification FAILED for {gen_dir}: {ver['errors']}")

    # Mirror flat files using SHA-256 comparison (never skips same-size mutated files, excludes generations/!)
    for item in src_dir.rglob("*"):
        if item.is_dir():
            continue
        rel = item.relative_to(src_dir)
        if _is_snapshot_excluded(rel):
            continue
        dst = drive_dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.stat().st_size == item.stat().st_size and _sha256_file_train(dst) == _sha256_file_train(item):
            continue
        tmp = dst.parent / f".{dst.name}.sync_tmp"
        shutil.copy2(item, tmp)
        tmp.replace(dst)

    manifest_obj = {
        "generation": gen_name,
        "generation_relpath": f"generations/{gen_name}",
        "variant": variant,
        "verified": True,
        "verified_files": ver["verified_files"],
        "timestamp": round(time.time(), 2),
    }
    tmp_man = drive_dest / ".latest_manifest.json.tmp"
    tmp_man.write_text(json.dumps(manifest_obj, indent=2) + "\n", encoding="utf-8")
    tmp_man.replace(drive_dest / "latest_manifest.json")
    if hasattr(os, "sync"):
        os.sync()
    return manifest_obj


def restore_verified_generation_from_drive(
    drive_run_dir: Path,
    local_run_dir: Path,
    *,
    variant: str | None = None,
) -> dict[str, Any] | None:
    """Restore ONLY the latest SHA-256-verified generation named in `latest_manifest.json` (never flat Drive files!)."""
    man_path = drive_run_dir / "latest_manifest.json"
    if not man_path.exists():
        return None
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if not man.get("verified"):
        raise RuntimeError(f"Refusing to restore unverified Drive manifest: {man_path}")
    gen_name = str(man.get("generation") or "")
    if not gen_name:
        raise RuntimeError(f"Drive manifest missing 'generation': {man_path}")
    if variant is not None and man.get("variant") and str(man["variant"]) != variant:
        raise RuntimeError(f"Drive manifest variant mismatch: manifest={man['variant']} != expected={variant}")
    gen_dir = drive_run_dir / "generations" / gen_name
    if not gen_dir.exists():
        raise FileNotFoundError(f"Drive generation directory referenced by manifest is missing: {gen_dir}")

    verified_files = dict(man.get("verified_files") or {})
    if not verified_files:
        raise RuntimeError(f"Drive manifest has empty verified_files: {man_path}")
    for rel, exp_sha in verified_files.items():
        p = gen_dir / rel
        if not p.exists():
            raise FileNotFoundError(f"Verified generation missing file {rel} in {gen_dir}")
        got_sha = _sha256_file_train(p)
        if got_sha != exp_sha:
            raise RuntimeError(
                f"SHA-256 corruption detected in Drive generation {gen_dir}/{rel}: got {got_sha[:12]}, expected {exp_sha[:12]}"
            )

    local_run_dir.mkdir(parents=True, exist_ok=True)
    for item in gen_dir.rglob("*"):
        if item.is_dir():
            continue
        rel = item.relative_to(gen_dir)
        if _is_snapshot_excluded(rel):
            continue
        dst = local_run_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".{dst.name}.sync_tmp"
        shutil.copy2(item, tmp)
        tmp.replace(dst)
    # Re-verify restored local files match the manifest hashes!
    for rel, exp_sha in verified_files.items():
        if _sha256_file_train(local_run_dir / rel) != exp_sha:
            raise RuntimeError(f"Restored local file {local_run_dir / rel} failed SHA-256 verification!")
    return man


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
    *,
    expected_meta: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    import torch

    st_path = ckpt_dir / "trainer_state.pt"
    if not (ckpt_dir / "projector.pt").exists() or not st_path.exists():
        return None
    st = torch.load(st_path, map_location="cpu", weights_only=False)
    meta = dict(st.get("meta") or {})
    if expected_meta:
        mismatches: list[str] = []
        for k, exp_v in expected_meta.items():
            if k not in meta:
                mismatches.append(f"{k}: missing in saved checkpoint (expected={exp_v!r})")
            elif meta[k] != exp_v:
                mismatches.append(f"{k}: saved={meta[k]!r} != current={exp_v!r}")
        if mismatches:
            raise ValueError(
                f"Resume compatibility mismatch for {ckpt_dir} — refusing to resume with missing/mismatched config/horizon: "
                + "; ".join(mismatches)
            )
    wrapper.load_checkpoint(ckpt_dir)
    opt.load_state_dict(st["optimizer"])
    sched.load_state_dict(st["scheduler"])
    return meta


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
    intermediate_val_pairs: int | None = None,
    train_eval_pairs: int | None = None,
    action_loss_type: str | None = None,
    drive_sync_dir: Path | str | None = None,
    llm_override: Any = None,
    tokenizer_override: Any = None,
    strict_kv_parity: bool = False,
) -> dict[str, Any]:
    """Train one Gate B1 variant (`b1.1`, `b1.1_ordered`, `b1.1_code`, `b1.2`) with BCE or pairwise ranking loss."""
    import torch
    import torch.nn.functional as F

    from embodied_rl.b1.evaluate import evaluate_b1_model_split

    if variant not in ("b1.1", "b1.1_ordered", "b1.1_code", "b1.2"):
        raise ValueError(f"Unsupported variant '{variant}'")
    if variant == "b1.1_code":
        prompt_mode = "arbitrary_code"
    elif variant == "b1.1_ordered":
        prompt_mode = "ordered_code"
    else:
        prompt_mode = "train"

    tcfg = cfg["training"]
    eff_loss_type = str(action_loss_type or tcfg.get("action_loss_type", "bce")).strip().lower()
    if eff_loss_type not in ("bce", "rank"):
        raise ValueError(f"Unsupported action_loss_type '{eff_loss_type}'; expected 'bce' or 'rank'.")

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

    eff_epochs = int(max_epochs if max_epochs is not None else tcfg.get("max_epochs", 3))
    micro_bs = int(tcfg.get("micro_batch", 4))
    grad_accum = int(tcfg.get("grad_accum", 4))
    eff_bs = micro_bs * grad_accum
    grad_clip = float(tcfg.get("grad_clip", 1.0))

    pair_tag = f"p{n_pairs}" if n_pairs is not None else "pall"
    loss_tag = "_rank" if eff_loss_type == "rank" else ""
    rdir = (
        Path(run_dir)
        if run_dir is not None
        else Path(cfg.get("runs_root", "runs/b1")) / f"{variant}{loss_tag}_{clip_mode}_{pair_tag}_s{seed}"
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
        projector_init_seed=int(seed) + 10000,
    )
    param_audit = wrapper.trainable_parameter_audit()

    # Pre-build epoch 0 to compute exact update schedule
    if eff_loss_type == "rank":
        ep0_rank_batches, ep0_stats = build_b1_ranking_updates(
            tr_labels,
            cfg,
            seed=seed,
            epoch=0,
            n_pairs=n_pairs,
            prompt_mode=prompt_mode,
            eff_bs=eff_bs,
            valid_history_ids=set(tr_feats.keys()),
        )
        ep0_examples: list[B1TrainExample] = []
        updates_per_epoch = max(1, len(ep0_rank_batches))
    else:
        ep0_examples, ep0_stats = build_b1_training_examples(
            tr_labels,
            cfg,
            seed=seed,
            epoch=0,
            n_pairs=n_pairs,
            prompt_mode=prompt_mode,
            valid_history_ids=set(tr_feats.keys()),
        )
        ep0_rank_batches = []
        updates_per_epoch = max(1, math.ceil(len(ep0_examples) / eff_bs))

    planned_total_updates = updates_per_epoch * eff_epochs
    # Keep cosine schedule & compat_meta anchored to planned_total_updates so early-stop `max_updates` resumes bit-identically!
    total_updates = planned_total_updates
    warmup_updates = max(
        int(tcfg.get("min_warmup_updates", 20)),
        int(round(float(tcfg.get("warmup_ratio", 0.05)) * total_updates)),
    )
    warmup_updates = min(warmup_updates, max(1, total_updates // 2))
    ckpt_interval = max(1, int(tcfg.get("checkpoint_every_updates", 100)))
    ds_hash = compute_dataset_hash(cfg)
    compat_meta = {
        "variant": variant,
        "clip_mode": clip_mode,
        "action_loss_type": eff_loss_type,
        "dataset_hash": ds_hash,
        "train_split": train_split,
        "n_pairs": ep0_stats["n_pairs"],
        "seed": int(seed),
        "max_epochs": eff_epochs,
        "planned_total_updates": total_updates,
    }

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
    restored_ep_acc: dict[str, float] | None = None
    if resume:
        restored = _load_trainer_checkpoint(wrapper, opt, sched, ckpt_latest, expected_meta=compat_meta)
        if restored is not None:
            start_epoch = int(restored.get("next_epoch", 0))
            resume_b_start = int(restored.get("next_batch_start", 0))
            global_update = int(restored.get("global_update", 0))
            best_val_success = float(restored.get("best_val_success", -1.0))
            best_epoch = int(restored.get("best_epoch", -1))
            if isinstance(restored.get("epoch_accum"), dict):
                restored_ep_acc = {k: float(v) for k, v in restored["epoch_accum"].items()}
            print(
                f"[GateB1/train:{variant}:{eff_loss_type}] Resumed from {ckpt_latest} "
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
        "action_loss_type": eff_loss_type,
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
        "intermediate_val_pairs": intermediate_val_pairs,
        "train_eval_pairs": train_eval_pairs,
        "dataset_hash": compute_dataset_hash(cfg),
        "train_cache_key": vis_meta["cache_key"],
        "checkpoint_sha256": vis_meta.get("checkpoint_sha256", ""),
        "git_sha": _git_head_sha(),
        "trainable_audit": param_audit,
        "epoch0_sampling_stats": ep0_stats,
    }
    (rdir / "run_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")

    # Pre-select fixed training subset records if train_eval_pairs is requested (for optimization vs generalization check!)
    tr_eval_labels: list[dict[str, Any]] = []
    if train_eval_pairs is not None and train_eval_pairs > 0:
        tr_sub_lat, _ = select_nested_lateral_records(tr_labels, n_pairs=min(int(train_eval_pairs), ep0_stats["n_pairs"]))
        tr_eval_labels = [r for r in tr_sub_lat if str(r["history_id"]) in tr_feats]

    t_wall0 = time.perf_counter()
    if wrapper.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    last_val_report: dict[str, Any] | None = None
    trainable_params = [p for p in wrapper.projector.parameters() if p.requires_grad] + [
        p for p in wrapper.llm.parameters() if p.requires_grad
    ]

    def _record_obs_losses(sub_exs: list[B1TrainExample], per_ex_losses, scores_det, ys_det, ep_acc: dict[str, float]) -> None:
        losses_cpu = per_ex_losses.detach().cpu().tolist()
        preds_pos = (scores_det > 0.0).cpu().tolist()
        trues_pos = (ys_det > 0.5).cpu().tolist()
        for ex, lv, pp, tp in zip(sub_exs, losses_cpu, preds_pos, trues_pos, strict=True):
            ep_acc["correct"] += 1.0 if (pp == tp) else 0.0
            ep_acc["seen"] += 1.0
            if ex.kind == "obs_direction":
                ep_acc["obs_dir_loss"] += float(lv)
                ep_acc["obs_dir_n"] += 1.0
            elif ex.kind == "obs_speed":
                ep_acc["obs_spd_loss"] += float(lv)
                ep_acc["obs_spd_n"] += 1.0
            elif ex.kind == "obs_rotation":
                ep_acc["obs_rot_loss"] += float(lv)
                ep_acc["obs_rot_n"] += 1.0
            else:
                ep_acc["act_bce_loss"] += float(lv)
                ep_acc["act_bce_n"] += 1.0

    for ep in range(start_epoch, eff_epochs):
        if max_updates is not None and global_update >= max_updates:
            break
        if eff_loss_type == "rank":
            rank_batches, ep_stats = (
                (ep0_rank_batches, ep0_stats)
                if ep == 0
                else build_b1_ranking_updates(
                    tr_labels,
                    cfg,
                    seed=seed,
                    epoch=ep,
                    n_pairs=n_pairs,
                    prompt_mode=prompt_mode,
                    eff_bs=eff_bs,
                    valid_history_ids=set(tr_feats.keys()),
                )
            )
            examples = []
            ep_n_steps = len(rank_batches)
        else:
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
            rank_batches = []
            ep_n_steps = len(examples)

        print(
            f"[GateB1/train:{variant}:{eff_loss_type}:s{seed}] Epoch {ep + 1}/{eff_epochs} "
            f"({ep_stats['n_total_examples']} ex = {ep_stats['n_action_examples']} act + {ep_stats['n_obs_examples']} obs, "
            f"buckets={ep_stats['neg_bucket_counts']})",
            flush=True,
        )

        wrapper.train_mode()
        b_init = resume_b_start if ep == start_epoch else 0
        resume_b_start = 0
        if ep == start_epoch and b_init > 0 and restored_ep_acc is not None:
            ep_acc = dict(_new_epoch_accum())
            ep_acc.update(restored_ep_acc)
        else:
            ep_acc = _new_epoch_accum()
        restored_ep_acc = None

        last_proj_gn = 0.0
        last_lora_gn = 0.0
        cuda_sync(wrapper.device)
        t_ep0 = time.perf_counter()
        ep_fwds_session = 0
        stopped_mid_epoch = False

        step_stride = 1 if eff_loss_type == "rank" else eff_bs
        for b_start in range(b_init, ep_n_steps, step_stride):
            if max_updates is not None and global_update >= max_updates:
                stopped_mid_epoch = True
                break
            opt.zero_grad(set_to_none=True)
            upd_loss = 0.0
            cuda_sync(wrapper.device)
            t_u0 = time.perf_counter()

            if eff_loss_type == "rank":
                rb = rank_batches[b_start]
                n_act_u = len(rb.action_units)
                n_obs_e = len(rb.obs_examples)
                w_act = 0.5 if (n_act_u > 0 and n_obs_e > 0) else (1.0 if n_act_u > 0 else 0.0)
                w_obs = 0.5 if (n_act_u > 0 and n_obs_e > 0) else (1.0 if n_obs_e > 0 else 0.0)

                # Action units in micro-batches keeping each (pos, neg) pair together in the SAME forward!
                units_per_mb = max(1, micro_bs // 2)
                for u_s in range(0, n_act_u, units_per_mb):
                    u_sub = rb.action_units[u_s : u_s + units_per_mb]
                    flat_exs: list[B1TrainExample] = []
                    for u in u_sub:
                        flat_exs.append(u.first)
                        flat_exs.append(u.second)
                    vis_t = torch.from_numpy(np.stack([tr_feats[ex.history_id] for ex in flat_exs], axis=0))
                    qs = [ex.question for ex in flat_exs]
                    scores = wrapper.score_binary(vis_t, qs, include_vision=True)
                    if not bool(torch.isfinite(scores).all().item()):
                        raise RuntimeError(f"Non-finite action scores at update {global_update + 1}!")

                    unit_losses = []
                    for ui, u in enumerate(u_sub):
                        s0 = scores[2 * ui]
                        s1 = scores[2 * ui + 1]
                        if u.is_ranking_pair:
                            # u.first = winning action, u.second = failing action -> softplus(s_neg - s_pos)
                            ul = F.softplus(s1 - s0)
                            margin = float((s0.detach() - s1.detach()).item())
                            ep_acc["act_rank_loss"] += float(ul.detach().item())
                            ep_acc["act_rank_n"] += 1.0
                            ep_acc["act_rank_correct"] += 1.0 if margin > 0.0 else 0.0
                            ep_acc["act_rank_margin_sum"] += margin
                            ep_acc["correct"] += 1.0 if margin > 0.0 else 0.0
                            ep_acc["seen"] += 1.0
                        else:
                            ys_u = torch.tensor([u.first.label, u.second.label], dtype=torch.float32, device=wrapper.device)
                            per_u = F.binary_cross_entropy_with_logits(torch.stack([s0, s1]), ys_u, reduction="none")
                            ul = per_u.mean()
                            _record_obs_losses([u.first, u.second], per_u, torch.stack([s0, s1]).detach(), ys_u.detach(), ep_acc)
                        unit_losses.append(ul)

                    mb_loss = torch.stack(unit_losses).sum() * (w_act / max(n_act_u, 1))
                    if not bool(torch.isfinite(mb_loss).item()):
                        raise RuntimeError(f"Non-finite action ranking loss at update {global_update + 1}!")
                    mb_loss.backward()
                    upd_loss += float(mb_loss.detach().item())
                    ep_fwds_session += len(flat_exs)

                # Observation questions in micro-batches of micro_bs
                for o_s in range(0, n_obs_e, micro_bs):
                    o_sub = list(rb.obs_examples[o_s : o_s + micro_bs])
                    vis_t = torch.from_numpy(np.stack([tr_feats[ex.history_id] for ex in o_sub], axis=0))
                    qs = [ex.question for ex in o_sub]
                    ys = torch.tensor([ex.label for ex in o_sub], dtype=torch.float32, device=wrapper.device)
                    scores = wrapper.score_binary(vis_t, qs, include_vision=True)
                    if not bool(torch.isfinite(scores).all().item()):
                        raise RuntimeError(f"Non-finite obs scores at update {global_update + 1}!")
                    per_o = F.binary_cross_entropy_with_logits(scores, ys, reduction="none")
                    mb_loss = per_o.sum() * (w_obs / max(n_obs_e, 1))
                    if not bool(torch.isfinite(mb_loss).item()):
                        raise RuntimeError(f"Non-finite obs loss at update {global_update + 1}!")
                    mb_loss.backward()
                    upd_loss += float(mb_loss.detach().item())
                    _record_obs_losses(o_sub, per_o, scores.detach(), ys.detach(), ep_acc)
                    ep_fwds_session += len(o_sub)
            else:
                chunk = examples[b_start : b_start + eff_bs]
                for m_start in range(0, len(chunk), micro_bs):
                    sub = chunk[m_start : m_start + micro_bs]
                    vis_np = np.stack([tr_feats[ex.history_id] for ex in sub], axis=0)
                    vis_t = torch.from_numpy(vis_np)
                    qs = [ex.question for ex in sub]
                    ys = torch.tensor([ex.label for ex in sub], dtype=torch.float32, device=wrapper.device)

                    scores = wrapper.score_binary(vis_t, qs, include_vision=True)
                    if not bool(torch.isfinite(scores).all().item()):
                        raise RuntimeError(f"Non-finite scores at update {global_update + 1}!")
                    per_ex = F.binary_cross_entropy_with_logits(scores, ys, reduction="none")
                    loss = per_ex.mean() * (len(sub) / len(chunk))
                    if not bool(torch.isfinite(loss).item()):
                        raise RuntimeError(f"Non-finite loss at update {global_update + 1}!")
                    loss.backward()

                    upd_loss += float(loss.detach().item())
                    _record_obs_losses(sub, per_ex, scores.detach(), ys.detach(), ep_acc)
                    ep_fwds_session += len(sub)

            ep_acc["loss_sum"] += upd_loss
            ep_acc["upd_count"] += 1.0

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

            pre_clip_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip).item())
            if pre_clip_norm > grad_clip:
                ep_acc["grad_clipped_n"] += 1.0
            opt.step()
            sched.step()
            global_update += 1
            cuda_sync(wrapper.device)
            u_sec = time.perf_counter() - t_u0
            alloc_gb, res_gb = _check_vram_guard(wrapper.device, min_free_gib=2.0)

            if global_update % 25 == 0 or global_update == 1:
                fam_summary = _summarize_epoch_accum(ep_acc)
                row = {
                    "step": global_update,
                    "epoch": ep + 1,
                    "variant": variant,
                    "clip_mode": clip_mode,
                    "action_loss_type": eff_loss_type,
                    "seed": seed,
                    "n_train_histories": ep_stats["n_unique_histories"],
                    "loss_qa": round(upd_loss, 5),
                    "train_running_acc": round(ep_acc["correct"] / max(ep_acc["seen"], 1.0), 4),
                    "proj_grad_norm": round(last_proj_gn, 4),
                    "lora_grad_norm": round(last_lora_gn, 4),
                    "lr_projector": round(float(opt.param_groups[0]["lr"]), 8),
                    "peak_vram_gb": res_gb,
                    "peak_vram_alloc_gb": alloc_gb,
                    "step_seconds": round(u_sec, 3),
                    **fam_summary,
                }
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(row) + "\n")
                pair_str = (
                    f" pair_acc={100.0 * fam_summary['train_pair_accuracy']:.1f}% margin={fam_summary['mean_pos_neg_margin']:.3f}"
                    if fam_summary.get("train_pair_accuracy") is not None
                    else ""
                )
                print(
                    f"[GateB1/train:{variant}:{eff_loss_type}:s{seed}] ep={ep + 1}/{eff_epochs} "
                    f"step={global_update}/{total_updates} loss={upd_loss:.4f} "
                    f"acc={100.0 * row['train_running_acc']:.1f}%{pair_str} p_gn={last_proj_gn:.2f} "
                    f"lr={opt.param_groups[0]['lr']:.2e} vram={res_gb:.2f}GB ({u_sec:.2f}s/upd)",
                    flush=True,
                )

            # Periodic mid-epoch recovery checkpointing (default every 100 updates for pilot!)
            next_b = b_start + step_stride
            if global_update % ckpt_interval == 0 and next_b < ep_n_steps:
                _save_trainer_checkpoint(
                    wrapper,
                    opt,
                    sched,
                    ckpt_latest,
                    {
                        **compat_meta,
                        "next_epoch": ep,
                        "next_batch_start": next_b,
                        "global_update": global_update,
                        "best_val_success": best_val_success,
                        "best_epoch": best_epoch,
                        "epoch_accum": ep_acc,
                    },
                )
                if drive_sync_dir is not None:
                    from embodied_rl.b1.rclone_sync import is_rclone_uri, join_rclone_uri

                    sync_target = (
                        join_rclone_uri(str(drive_sync_dir), rdir.name)
                        if is_rclone_uri(drive_sync_dir)
                        else (Path(drive_sync_dir) / rdir.name)
                    )
                    man = _sync_dir_to_drive(rdir, sync_target, variant=variant)
                    gen_lbl = man["generation"] if man else "local"
                    print(
                        f"[GateB1/train:{variant}:{eff_loss_type}:s{seed}] Synced recovery checkpoint at update "
                        f"{global_update}/{total_updates} -> Drive ({gen_lbl})",
                        flush=True,
                    )

        if stopped_mid_epoch:
            _save_trainer_checkpoint(
                wrapper,
                opt,
                sched,
                ckpt_latest,
                {
                    **compat_meta,
                    "next_epoch": ep,
                    "next_batch_start": b_start,
                    "global_update": global_update,
                    "best_val_success": best_val_success,
                    "best_epoch": best_epoch,
                    "epoch_accum": ep_acc,
                },
            )
            if drive_sync_dir is not None:
                from embodied_rl.b1.rclone_sync import is_rclone_uri, join_rclone_uri

                sync_target = (
                    join_rclone_uri(str(drive_sync_dir), rdir.name)
                    if is_rclone_uri(drive_sync_dir)
                    else (Path(drive_sync_dir) / rdir.name)
                )
                _sync_dir_to_drive(rdir, sync_target, variant=variant)
            break

        cuda_sync(wrapper.device)
        ep_sec = time.perf_counter() - t_ep0
        alloc_gb, res_gb = _check_vram_guard(wrapper.device, min_free_gib=2.0)

        # Optional fixed train-subset full-49-action diagnostic (separates optimization vs generalization!)
        train_eval_metrics: dict[str, Any] = {}
        if tr_eval_labels:
            tr_rep = evaluate_b1_model_split(
                wrapper,
                cfg,
                tr_feats,
                tr_eval_labels,
                split_name=f"{train_split}_sub",
                prompt_mode=prompt_mode,
                max_pairs=int(train_eval_pairs),
                run_kv_parity_check=False,
            )
            train_eval_metrics = {
                "train_sub_task_success": tr_rep["task_metrics"]["overall_success"],
                "train_sub_both_goals_disjoint": tr_rep["task_metrics"]["both_goals_disjoint_success"],
                "train_sub_adjacent_pair_acc": tr_rep["task_metrics"]["adjacent_action_pair_acc"],
                "train_sub_goal_swap_same_action": tr_rep["task_metrics"].get("goal_swap_same_action_rate"),
            }

        # End-of-epoch validation (supports fast fixed subset on intermediate epochs + full primary eval at final epoch!)
        val_metrics: dict[str, Any] = {}
        is_final_epoch = (ep == eff_epochs - 1)
        use_interm = (intermediate_val_pairs is not None and not is_final_epoch)
        eff_val_pairs = int(intermediate_val_pairs) if use_interm else val_max_pairs
        run_ep_kv = not use_interm

        if val_feats is not None and val_labels:
            kv_ep_path = (rdir / f"kv_parity_{val_split}_ep{ep + 1}.json") if run_ep_kv else None
            obs_ep_path = rdir / f"obs_predictions_{val_split}_ep{ep + 1}.jsonl"
            last_val_report = evaluate_b1_model_split(
                wrapper,
                cfg,
                val_feats,
                val_labels,
                split_name=val_split,
                prompt_mode=prompt_mode,
                max_pairs=eff_val_pairs,
                predictions_path=rdir / f"predictions_{val_split}_ep{ep + 1}.jsonl",
                obs_predictions_path=obs_ep_path,
                run_kv_parity_check=run_ep_kv,
                n_kv_parity_pairs=int(tcfg.get("kv_parity_eval_pairs", 32)),
                kv_parity_out_path=kv_ep_path,
                strict_kv_parity=strict_kv_parity if run_ep_kv else False,
            )
            kvp_ep = last_val_report.get("kv_cache_action_parity") or {}
            tm = last_val_report["task_metrics"]
            om = last_val_report["obs_metrics"]
            val_metrics = {
                "val_is_full_split": not use_interm,
                "val_n_roots": tm["n_roots"],
                "val_dir_bacc": om["direction"]["balanced_accuracy"],
                "val_dir_roc_auc": om["direction"].get("roc_auc"),
                "val_spd_bacc": om["speed"]["balanced_accuracy"],
                "val_spd_roc_auc": om["speed"].get("roc_auc"),
                "val_spd_best_thresh_bacc": om["speed"].get("best_threshold_bacc"),
                "val_rot_bacc": om["rotation"]["balanced_accuracy"],
                "val_rot_roc_auc": om["rotation"].get("roc_auc"),
                "val_task_success": tm["overall_success"],
                "val_both_directions": tm["both_directions_success"],
                "val_both_directions_disjoint": tm["both_directions_disjoint_success"],
                "val_both_goals": tm["both_goals_success"],
                "val_both_goals_disjoint": tm["both_goals_disjoint_success"],
                "val_auprc": tm["auprc"],
                "val_adjacent_pair_acc": tm["adjacent_action_pair_acc"],
                "val_adjacent_pair_wlt": tm.get("adjacent_action_pair_wlt"),
                "val_goal_swap_same_action": tm.get("goal_swap_same_action_rate"),
                "val_goal_swap_score_corr": tm.get("goal_swap_median_score_corr"),
                "val_top1_tie_rate": tm.get("top1_tie_rate"),
                "val_median_top1_top2_margin": tm.get("median_top1_top2_margin"),
                "val_kv_argmax_match": kvp_ep.get("argmax_match_rate"),
                "val_kv_win_to_fail_flips": kvp_ep.get("success_to_fail_flips"),
                "val_kv_max_logit_diff": kvp_ep.get("max_logit_diff"),
                "val_kv_parity_passed": kvp_ep.get("parity_passed"),
            }
            cur_val = float(val_metrics["val_task_success"] or 0.0)
            # When intermediate_val_pairs is active, final epoch is the pre-registered primary full eval!
            # Otherwise earliest full-val checkpoint wins ties (Section 3.4).
            should_save_best = (is_final_epoch if intermediate_val_pairs is not None else (cur_val > best_val_success))
            if should_save_best:
                best_val_success = cur_val
                best_epoch = ep + 1
                _save_trainer_checkpoint(
                    wrapper,
                    opt,
                    sched,
                    ckpt_best,
                    {
                        **compat_meta,
                        "best_epoch": best_epoch,
                        "global_update": global_update,
                        "best_val_success": best_val_success,
                    },
                )
                src_pred = rdir / f"predictions_{val_split}_ep{ep + 1}.jsonl"
                if src_pred.exists():
                    shutil.copy2(src_pred, rdir / "predictions.jsonl")
                if obs_ep_path.exists():
                    shutil.copy2(obs_ep_path, rdir / "obs_predictions.jsonl")
                if kv_ep_path is not None and kv_ep_path.exists():
                    shutil.copy2(kv_ep_path, rdir / "kv_parity_best.json")

        fam_ep_summary = _summarize_epoch_accum(ep_acc)
        ep_row = {
            "step": global_update,
            "epoch": ep + 1,
            "event": "epoch_end",
            "variant": variant,
            "clip_mode": clip_mode,
            "action_loss_type": eff_loss_type,
            "seed": seed,
            "n_train_histories": ep_stats["n_unique_histories"],
            "loss_qa": round(ep_acc["loss_sum"] / max(ep_acc["upd_count"], 1.0), 5),
            "train_acc": round(ep_acc["correct"] / max(ep_acc["seen"], 1.0), 4),
            "proj_grad_norm": round(last_proj_gn, 4),
            "lora_grad_norm": round(last_lora_gn, 4),
            "peak_vram_gb": res_gb,
            "epoch_seconds": round(ep_sec, 2),
            "examples_per_sec": round(ep_fwds_session / max(ep_sec, 1e-3), 2),
            **fam_ep_summary,
            **train_eval_metrics,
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
                **compat_meta,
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
            from embodied_rl.b1.rclone_sync import is_rclone_uri, join_rclone_uri

            sync_target = (
                join_rclone_uri(str(drive_sync_dir), rdir.name)
                if is_rclone_uri(drive_sync_dir)
                else (Path(drive_sync_dir) / rdir.name)
            )
            _sync_dir_to_drive(rdir, sync_target, variant=variant)
        print(
            f"[GateB1/train:{variant}:{eff_loss_type}:s{seed}] End epoch {ep + 1}: train_acc={100*ep_row['train_acc']:.1f}% "
            f"| val_succ={val_metrics.get('val_task_success')} | val_dir={val_metrics.get('val_dir_bacc')} "
            f"| val_spd={val_metrics.get('val_spd_bacc')} | both_goals_disj={val_metrics.get('val_both_goals_disjoint')} "
            f"| adj_acc={val_metrics.get('val_adjacent_pair_acc')} | ties={val_metrics.get('val_top1_tie_rate')} "
            f"| {ep_row['examples_per_sec']} ex/s",
            flush=True,
        )

    total_wall_s = time.perf_counter() - t_wall0
    cost_summary = {
        "variant": variant,
        "clip_mode": clip_mode,
        "action_loss_type": eff_loss_type,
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

    # Separate untimed KV-cache action & task-success parity audit (all 4 direction x goal quadrants, post-warmup+timed updates!)
    parity_pairs = max(1, min(avail_val_pairs, int(tcfg.get("kv_parity_eval_pairs", 32))))
    parity_rep = evaluate_b1_model_split(
        wrapper,
        cfg,
        va_feats,
        va_labels,
        split_name=va_split_eff,
        max_pairs=parity_pairs,
        run_kv_parity_check=True,
        n_kv_parity_pairs=parity_pairs,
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
