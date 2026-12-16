"""Gate B2.1 Paired-Goal Trainer, Exact Masked Loss Normalization, Control 1 Smoke Gate, and Epoch-Boundary Resume.

Implements all Astra P0 training contracts:
  - Continuous paired-goal stream over exact `total_updates=750` (= 12.0 effective epochs on 500 histories x 2 goals),
    with each microbatch of 4 containing 2 histories x both goals (`upper`, `lower`), shared template per history,
    and deterministic randomized internal goal order (`[upper, lower]` vs `[lower, upper]`).
  - Exact loss normalization over ALL valid (solvable) decisions in the full optimizer update (`sum / n_valid_update`),
    zero `0 * NaN` risk, safe skipping of all-unsolvable microbatches and updates.
  - Crash-resume state capturing `global_update`, `consumed_histories`, `current_epoch`, `history_cursor`,
    `sampler_seed`, `optimizer`, `scheduler`, and `model` so resuming across epoch boundaries (e.g. update 62 -> 63)
    produces identical trajectories.
  - Control 1 mandatory smoke gate (32 solvable decisions overfit >= 90%, finite non-zero gradients, zero LLM
    trainable params & 0.0 text logit drift, reload <= 1e-5, 64-decision batch invariance = 64/64, strict reset).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from embodied_rl.b1.dataset import (
    compute_selected_subset_digest,
    get_dataset_dir,
    verify_feature_label_alignment,
)
from embodied_rl.b1.model import cuda_sync
from embodied_rl.b1.train import select_nested_lateral_records
from embodied_rl.b1.vision import load_split_manifest, load_vision_cache, resolve_vision_cache_dir
from embodied_rl.b2.evaluate import (
    OFFICIAL_EVAL_PRECISION_MODE,
    b2_eval_precision_context,
    capture_cuda_precision_state,
    compare_prediction_batches,
    compute_goal_swap_counterfactual,
    decode_prediction_records,
    evaluate_b2_full_suite,
    evaluate_batch_size_invariance,
    inspect_llm_attention_implementation,
    predict_b2_decisions,
    resolve_primary_decoder,
    summarize_b2_predictions,
)
from embodied_rl.b2.model import GateB2QwenPolicy
from embodied_rl.b2.prompts import format_b2_goal_instruction


@dataclass(frozen=True)
class B2DecisionSample:
    """One goal-conditioned physical decision in a paired-goal microbatch."""

    history_id: str
    root_id: str
    variant_dir: str
    goal_idx: int
    goal_name: str
    template_idx: int
    instruction: str
    action_offsets_mm: tuple[int, ...]
    action_success: tuple[bool, ...]
    is_solvable: bool
    offset_target_mm: float | None = None  # None: the mean of the winning offsets.


@dataclass(frozen=True)
class B2UpdatePlan:
    """Exact deterministic microbatches for one optimizer update (spanning epoch boundaries cleanly)."""

    update_idx: int  # 1-based (1..total_updates)
    microbatches: tuple[tuple[B2DecisionSample, ...], ...]
    n_valid_decisions: int
    start_consumed_histories: int
    end_consumed_histories: int
    effective_epoch_end: float


def _epoch_history_order_and_templates(
    ordered_histories: list[dict[str, Any]],
    *,
    sampler_seed: int,
    epoch_idx: int,
    n_templates: int,
) -> tuple[list[int], list[int], list[tuple[int, int]]]:
    """Deterministic per-epoch shuffle, balanced template assignment, and randomized `(upper, lower)` order.

    Uses completely separate RNG streams for history shuffling vs. template/order selection (Astra §4.4).
    """
    n_h = len(ordered_histories)
    rng_order = np.random.default_rng(int(sampler_seed) + 100003 * int(epoch_idx) + 17)
    perm = [int(i) for i in rng_order.permutation(n_h).tolist()]

    rng_tmpl = np.random.default_rng(int(sampler_seed) + 200003 * int(epoch_idx) + 7919)
    # Strictly balanced template assignment across histories in each epoch
    base_tmpls = np.array([i % max(1, int(n_templates)) for i in range(n_h)], dtype=np.int64)
    rng_tmpl.shuffle(base_tmpls)
    tmpls = [int(x) for x in base_tmpls.tolist()]

    # Deterministic randomized internal goal order per history: (0, 1) or (1, 0)
    flips = rng_tmpl.integers(0, 2, size=n_h)
    goal_orders = [(0, 1) if int(f) == 0 else (1, 0) for f in flips.tolist()]
    return perm, tmpls, goal_orders


def build_b2_update_stream(
    selected_labels: list[dict[str, Any]],
    b2_cfg: dict[str, Any],
    *,
    sampler_seed: int,
    total_updates: int,
    micro_batch: int = 4,
    grad_accum: int = 4,
    start_update_idx: int = 0,
) -> tuple[list[B2UpdatePlan], dict[str, Any]]:
    """Build exact deterministic paired-goal update plans from `start_update_idx` to `total_updates`.

    Each microbatch of `micro_batch` decisions (`micro_batch` must be even, default 4) contains
    `micro_batch // 2` histories x both goals (`upper`, `lower`) with shared template per history.
    Supports seamless crossing of epoch boundaries (e.g. update 62 -> 63 on 500 histories).
    """
    if int(micro_batch) % 2 != 0 or int(micro_batch) < 2:
        raise ValueError(f"Gate B2 paired-goal micro_batch must be even and >= 2, got {micro_batch}")
    ordered_h = sorted(selected_labels, key=lambda r: (str(r["root_id"]), str(r["variant"]), str(r["history_id"])))
    n_h = len(ordered_h)
    if n_h == 0:
        raise ValueError("Cannot build B2 update stream from empty selected_labels.")

    n_templates = len(b2_cfg["prompts"]["goal_train"])
    hist_per_mb = int(micro_batch) // 2
    hist_per_upd = hist_per_mb * int(grad_accum)
    goal_names = ("upper", "lower")

    epoch_cache: dict[int, tuple[list[int], list[int], list[tuple[int, int]]]] = {}

    def _get_history_pair(global_hist_pos: int) -> tuple[B2DecisionSample, B2DecisionSample]:
        ep = global_hist_pos // n_h
        cur = global_hist_pos % n_h
        if ep not in epoch_cache:
            epoch_cache[ep] = _epoch_history_order_and_templates(
                ordered_h,
                sampler_seed=sampler_seed,
                epoch_idx=ep,
                n_templates=n_templates,
            )
        perm, tmpls, goal_orders = epoch_cache[ep]
        rec = ordered_h[perm[cur]]
        t_idx = tmpls[cur]
        g_order = goal_orders[cur]
        offs = tuple(int(x) for x in rec["action_offsets_mm"])
        pair: list[B2DecisionSample] = []
        for g_idx in g_order:
            g_name = goal_names[g_idx]
            succ = tuple(bool(b) for b in rec["action_success"][g_idx])
            pair.append(
                B2DecisionSample(
                    history_id=str(rec["history_id"]),
                    root_id=str(rec["root_id"]),
                    variant_dir=str(rec["variant"]),
                    goal_idx=g_idx,
                    goal_name=g_name,
                    template_idx=t_idx,
                    instruction=format_b2_goal_instruction(
                        b2_cfg, g_name, prompt_mode="train", template_idx=t_idx
                    ),
                    action_offsets_mm=offs,
                    action_success=succ,
                    is_solvable=any(succ),
                )
            )
        return pair[0], pair[1]

    plans: list[B2UpdatePlan] = []
    n_empty_updates = 0
    n_empty_microbatches = 0
    tmpl_goal_counts: dict[tuple[int, int], int] = {}

    for u_zero in range(int(start_update_idx), int(total_updates)):
        start_h = u_zero * hist_per_upd
        mbs: list[tuple[B2DecisionSample, ...]] = []
        n_valid_upd = 0
        for mb_i in range(int(grad_accum)):
            mb_samples: list[B2DecisionSample] = []
            mb_valid = 0
            for h_off in range(hist_per_mb):
                s0, s1 = _get_history_pair(start_h + mb_i * hist_per_mb + h_off)
                for s in (s0, s1):
                    mb_samples.append(s)
                    if s.is_solvable:
                        mb_valid += 1
                    tmpl_goal_counts[(s.template_idx, s.goal_idx)] = (
                        tmpl_goal_counts.get((s.template_idx, s.goal_idx), 0) + 1
                    )
            if mb_valid == 0:
                n_empty_microbatches += 1
            n_valid_upd += mb_valid
            mbs.append(tuple(mb_samples))
        if n_valid_upd == 0:
            n_empty_updates += 1
        end_h = start_h + hist_per_upd
        plans.append(
            B2UpdatePlan(
                update_idx=u_zero + 1,
                microbatches=tuple(mbs),
                n_valid_decisions=n_valid_upd,
                start_consumed_histories=start_h,
                end_consumed_histories=end_h,
                effective_epoch_end=float(end_h / n_h),
            )
        )

    audit = {
        "n_unique_histories": n_h,
        "start_update_idx": int(start_update_idx),
        "total_updates": int(total_updates),
        "histories_per_update": hist_per_upd,
        "decisions_per_update": hist_per_upd * 2,
        "n_empty_updates": n_empty_updates,
        "n_empty_microbatches": n_empty_microbatches,
        "template_goal_counts": {f"t{k[0]}_g{k[1]}": v for k, v in sorted(tmpl_goal_counts.items())},
    }
    return plans, audit


def compute_b2_decision_losses(
    logits,
    offset_norm_pred,
    action_success_batch,
    offsets_mm,
    *,
    offset_scale_mm: float = 144.0,
    offset_weight: float = 0.5,
    smooth_l1_beta: float = 0.1,
    offset_targets_mm=None,
) -> dict[str, Any]:
    """Compute per-decision masked soft-target listwise CE + auxiliary SmoothL1 offset regression.

    Strictly guarantees:
      - Safe denominator `n_pos.clamp(min=1.0)` BEFORE masking so `0 * NaN` can NEVER occur.
      - Unsolvable decisions (`|S| == 0`) contribute exact `0.0` to both losses and gradients.
    """
    import torch
    import torch.nn.functional as F

    logits_f = logits.float()
    reg_f = offset_norm_pred.float()
    succ_f = action_success_batch.to(device=logits_f.device, dtype=torch.float32)  # (B, 49)
    offs_t = torch.as_tensor(offsets_mm, device=logits_f.device, dtype=torch.float32)  # (49,)

    n_pos = succ_f.sum(dim=-1)  # (B,)
    valid_mask = n_pos > 0.5
    safe_denom = n_pos.clamp(min=1.0)

    # Soft-target listwise CE over all 49 actions
    q_target = succ_f / safe_denom.unsqueeze(-1)
    log_probs = F.log_softmax(logits_f, dim=-1)
    ce_raw = -(q_target * log_probs).sum(dim=-1)
    ce_masked = torch.where(valid_mask, ce_raw, torch.zeros_like(ce_raw))

    # Auxiliary continuous offset regression toward mean winning offset / 144.0, or toward the given targets
    if offset_targets_mm is None:
        mu_star_mm = (succ_f * offs_t.unsqueeze(0)).sum(dim=-1) / safe_denom
    else:
        mu_star_mm = torch.as_tensor(offset_targets_mm, device=logits_f.device, dtype=torch.float32)
    mu_star_norm = mu_star_mm / float(offset_scale_mm)
    reg_raw = F.smooth_l1_loss(reg_f, mu_star_norm, beta=float(smooth_l1_beta), reduction="none")
    reg_masked = torch.where(valid_mask, reg_raw, torch.zeros_like(reg_raw))

    total_masked = ce_masked + float(offset_weight) * reg_masked
    return {
        "loss_action_per_item": ce_masked,
        "loss_offset_per_item": reg_masked,
        "loss_total_per_item": total_masked,
        "valid_mask": valid_mask,
        "n_valid": valid_mask.sum(),
        "mu_star_mm": mu_star_mm,
    }


def _build_warmup_cosine_scheduler(optimizer, *, total_updates: int, warmup_updates: int):
    import torch

    tot = max(1, int(total_updates))
    wu = max(1, min(int(warmup_updates), tot))

    def _lr_lambda(step: int) -> float:
        s = step + 1
        if s <= wu:
            return float(s) / float(wu)
        if tot == wu:
            return 1.0
        prog = float(s - wu) / float(tot - wu)
        prog = min(max(prog, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _squared_grad_sums(params: Any) -> list[Any]:
    """Return one squared gradient sum per parameter as GPU scalars, so they can be read back in one transfer."""
    grads = [p.grad.detach().float() for p in params if p.requires_grad and p.grad is not None]
    return [(g * g).sum() for g in grads]


def _sum_valid(per_item: Any, valid_mask: Any, *, all_valid: bool) -> Any:
    """Sum the valid decisions. Boolean indexing forces a GPU sync, so skip it when every decision is valid."""
    return per_item.sum() if all_valid else per_item[valid_mask].sum()


def _snapshot_group_weights(optimizer: Any) -> dict[str, list[Any]]:
    return {
        str(g.get("name", f"group_{i}")): [p.detach().float().clone() for p in g["params"]]
        for i, g in enumerate(optimizer.param_groups)
    }


def _compute_relative_param_updates(optimizer: Any, before: dict[str, list[Any]]) -> dict[str, float]:
    import torch

    out: dict[str, float] = {}
    for i, g in enumerate(optimizer.param_groups):
        name = str(g.get("name", f"group_{i}"))
        w_sq = 0.0
        dw_sq = 0.0
        for p, p0 in zip(g["params"], before[name], strict=True):
            pf = p.detach().float()
            w_sq += float(torch.sum(p0 * p0).item())
            dw = pf - p0
            dw_sq += float(torch.sum(dw * dw).item())
        w_norm = math.sqrt(w_sq)
        dw_norm = math.sqrt(dw_sq)
        out[name] = float(dw_norm / w_norm) if w_norm > 1e-12 else float(dw_norm)
    return out


def read_peak_gpu_memory_gb() -> dict[str, float | None]:
    """Peak GPU memory since the last `reset_peak_memory_stats()` (None without CUDA)."""
    import torch

    if not torch.cuda.is_available():
        return {"gpu_peak_allocated_gb": None, "gpu_peak_reserved_gb": None}
    return {
        "gpu_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "gpu_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
    }


def build_video_batch(
    decisions: tuple[B2DecisionSample, ...], feats: dict[str, np.ndarray], *, shared_visual_prefix: bool
) -> tuple[Any, list[int] | None]:
    """Stack the videos of a microbatch: one per decision, or one per history plus the index of each decision."""
    import torch

    history_ids = [s.history_id for s in decisions]
    history_index: list[int] | None = None
    if shared_visual_prefix:
        unique_ids = list(dict.fromkeys(history_ids))
        history_index = [unique_ids.index(hid) for hid in history_ids]
        history_ids = unique_ids
    return torch.from_numpy(np.stack([feats[hid] for hid in history_ids], axis=0)), history_index


def _step_one_update_plan(
    model: GateB2QwenPolicy,
    plan: B2UpdatePlan,
    feats: dict[str, np.ndarray],
    *,
    offset_scale_mm: float,
    offset_weight: float,
    smooth_l1_beta: float,
    optimizer: Any,
    scheduler: Any,
    grad_clip: float,
    measure_loss_grad_balance: bool = False,
    measure_relative_updates: bool = False,
    measure_visual_rms: bool = False,
    shared_visual_prefix: bool = False,
    return_decisions: bool = False,
) -> dict[str, Any]:
    """Execute one optimizer update with exact P0.4 valid-decision loss normalization (`sum / n_valid_update`)."""
    import torch

    if plan.n_valid_decisions == 0:
        return {
            "skipped": True,
            "n_valid": 0,
            "loss_total": 0.0,
            "loss_action": 0.0,
            "loss_offset": 0.0,
            "weighted_loss_offset": 0.0,
            "train_acc": 0.0,
            "clipped": False,
        }

    optimizer.zero_grad(set_to_none=True)
    n_valid_tot = float(plan.n_valid_decisions)
    # Filled on the GPU and read back once per update, right before `optimizer.step()`.
    microbatch_stats: list[tuple[tuple[B2DecisionSample, ...], Any]] = []
    action_enc_grad_norm: float | None = None
    offset_enc_grad_norm: float | None = None
    visual_emb_rms: float | None = None
    visual_rms_before_cap: float | None = None
    visual_rms_after_cap: float | None = None
    fraction_visual_tokens_capped: float | None = None
    text_emb_rms: float | None = None
    action_h_goal_l2_diff: float | None = None
    action_h_goal_cos_sim: float | None = None
    measured_balance = False
    measured_vrms = False
    weights_before = (
        _snapshot_group_weights(optimizer) if (measure_loss_grad_balance or measure_relative_updates) else None
    )
    applied_lrs = {str(g.get("name", f"group_{i}")): float(g["lr"]) for i, g in enumerate(optimizer.param_groups)}

    for mb in plan.microbatches:
        mb_valid = sum(1 for s in mb if s.is_solvable)
        if mb_valid == 0:
            continue
        vis_t, history_index = build_video_batch(mb, feats, shared_visual_prefix=shared_visual_prefix)
        instrs = [s.instruction for s in mb]
        succ_t = torch.tensor(
            [[1.0 if b else 0.0 for b in s.action_success] for s in mb],
            dtype=torch.float32,
        )
        offs = list(mb[0].action_offsets_mm)
        targets = [s.offset_target_mm for s in mb]

        out = model.forward_motor(
            vis_t,
            instrs,
            history_index=history_index,
            return_hidden=bool(measure_loss_grad_balance and not measured_balance),
        )
        losses = compute_b2_decision_losses(
            out.logits,
            out.offset_norm_pred,
            succ_t,
            offs,
            offset_scale_mm=offset_scale_mm,
            offset_weight=offset_weight,
            smooth_l1_beta=smooth_l1_beta,
            offset_targets_mm=None if None in targets else targets,
        )
        valid_mask = losses["valid_mask"]
        all_valid = mb_valid == len(mb)
        ce_sum = _sum_valid(losses["loss_action_per_item"], valid_mask, all_valid=all_valid)
        reg_sum = _sum_valid(losses["loss_offset_per_item"], valid_mask, all_valid=all_valid)
        tot_sum = _sum_valid(losses["loss_total_per_item"], valid_mask, all_valid=all_valid)

        if (measure_visual_rms or measure_loss_grad_balance) and not measured_vrms:
            vstats = model.measure_visual_rms_stats(vis_t)
            visual_rms_before_cap = vstats["visual_rms_before_cap"]
            visual_rms_after_cap = vstats["visual_rms_after_cap"]
            fraction_visual_tokens_capped = vstats["fraction_visual_tokens_capped"]
            visual_emb_rms = visual_rms_after_cap
            text_emb_rms = vstats["text_emb_rms"]
            measured_vrms = True

        # Optional separate gradient-norm + ACTION_QUERY goal-separation probe (Astra §3.3 / §4.2)
        if measure_loss_grad_balance and not measured_balance:
            enc_params = [p for p in model.motor_encoder.parameters() if p.requires_grad]
            g_act = torch.autograd.grad(ce_sum / n_valid_tot, enc_params, retain_graph=True, allow_unused=True)
            g_off = torch.autograd.grad(
                (float(offset_weight) * reg_sum) / n_valid_tot, enc_params, retain_graph=True, allow_unused=True
            )
            action_enc_grad_norm = math.sqrt(sum(float((g.detach().float() ** 2).sum().item()) for g in g_act if g is not None))
            offset_enc_grad_norm = math.sqrt(sum(float((g.detach().float() ** 2).sum().item()) for g in g_off if g is not None))
            with torch.no_grad():
                if out.action_hidden_state is not None and len(mb) >= 2 and mb[0].history_id == mb[1].history_id and mb[0].goal_idx != mb[1].goal_idx:
                    h0 = out.action_hidden_state[0].float()
                    h1 = out.action_hidden_state[1].float()
                    action_h_goal_l2_diff = float(torch.norm(h0 - h1).item())
                    denom = float((torch.norm(h0) * torch.norm(h1)).item())
                    action_h_goal_cos_sim = float(torch.dot(h0, h1).item() / denom) if denom > 1e-12 else 1.0
            measured_balance = True

        scaled_loss = tot_sum / n_valid_tot
        scaled_loss.backward()

        with torch.no_grad():
            stats = torch.cat(
                [
                    torch.stack([ce_sum, reg_sum, tot_sum]).float(),
                    out.logits.argmax(dim=-1).float(),
                    out.offset_norm_pred.float(),
                    losses["mu_star_mm"].float(),
                    losses["loss_action_per_item"].float(),
                    losses["loss_offset_per_item"].float(),
                ]
            )
        microbatch_stats.append((mb, stats))

    lora_modules = list(model.motor_lora_modules.values())
    grad_sums_by_group = {
        "projector": _squared_grad_sums(model.projector.parameters()),
        "motor_tokens": _squared_grad_sums(model.motor_tokens.parameters()),
        "motor_encoder": _squared_grad_sums(model.motor_encoder.parameters()),
        "action_decoder": _squared_grad_sums(model.action_decoder.parameters()),
        "lora_a": _squared_grad_sums(m.lora_A for m in lora_modules),
        "lora_b": _squared_grad_sums(m.lora_B for m in lora_modules),
    }
    all_trainable = [p for g in optimizer.param_groups for p in g["params"]]
    total_grad_norm = torch.nn.utils.clip_grad_norm_(all_trainable, float(grad_clip))

    # The only GPU -> CPU transfer of a normal update.
    flat_grad_sums = [s for sums in grad_sums_by_group.values() for s in sums]
    host = torch.cat([*(s for _, s in microbatch_stats), torch.stack([*flat_grad_sums, total_grad_norm])]).cpu()

    sum_ce = 0.0
    sum_reg = 0.0
    sum_tot = 0.0
    n_correct_valid = 0
    reg_abs_errs: list[float] = []
    decisions: list[dict[str, float]] = []
    cursor = 0
    for mb, stats in microbatch_stats:
        values = host[cursor : cursor + stats.numel()]
        cursor += stats.numel()
        mb_ce, mb_reg, mb_tot = values[:3].tolist()
        sum_ce += mb_ce
        sum_reg += mb_reg
        sum_tot += mb_tot
        pred_idx, pred_reg_norm, mu_star, item_ce, item_reg = values[3:].reshape(5, len(mb))
        pred_reg_mm = pred_reg_norm * float(offset_scale_mm)
        for s, pi, rmm, mstar in zip(mb, pred_idx.tolist(), pred_reg_mm.tolist(), mu_star.tolist(), strict=True):
            if s.is_solvable:
                n_correct_valid += int(s.action_success[int(pi)])
                reg_abs_errs.append(abs(rmm - mstar))
        columns = (pred_idx, pred_reg_mm, mu_star, item_ce, item_reg)
        names = ("chosen_idx", "offset_mm", "target_mm", "loss_action", "loss_offset")
        decisions += [dict(zip(names, row, strict=True)) for row in zip(*(c.tolist() for c in columns), strict=True)]

    total_gn = float(host[-1])
    if not torch.isfinite(host).all():
        raise RuntimeError(
            f"Non-finite training statistics at update {plan.update_idx}: loss={sum_tot / n_valid_tot}, grad_norm={total_gn}"
        )

    grad_norms: dict[str, float] = {}
    for name, sums in grad_sums_by_group.items():
        grad_norms[name] = math.sqrt(sum(host[cursor : cursor + len(sums)].tolist()))
        cursor += len(sums)
    proj_gn = grad_norms["projector"]
    mtok_gn = grad_norms["motor_tokens"]
    menc_gn = grad_norms["motor_encoder"]
    adec_gn = grad_norms["action_decoder"]
    lora_a_gn = grad_norms["lora_a"]
    lora_b_gn = grad_norms["lora_b"]
    lora_gn = math.sqrt(lora_a_gn * lora_a_gn + lora_b_gn * lora_b_gn)
    clip_coeff = min(1.0, float(grad_clip) / total_gn) if total_gn > 0.0 else 1.0
    head_sq_frac = float((menc_gn * menc_gn + adec_gn * adec_gn) / (total_gn * total_gn)) if total_gn > 0.0 else 0.0

    optimizer.step()
    scheduler.step()
    rel_updates = _compute_relative_param_updates(optimizer, weights_before) if weights_before is not None else None

    return {
        "skipped": False,
        "n_valid": plan.n_valid_decisions,
        "loss_total": sum_tot / n_valid_tot,
        "loss_action": sum_ce / n_valid_tot,
        "loss_offset": sum_reg / n_valid_tot,
        "weighted_loss_offset": float(offset_weight) * (sum_reg / n_valid_tot),
        "train_acc": float(n_correct_valid / plan.n_valid_decisions),
        "regression_mae_mm": float(np.mean(reg_abs_errs)) if reg_abs_errs else math.nan,
        "proj_grad_norm": proj_gn,
        "action_token_grad_norm": mtok_gn,
        "motor_encoder_grad_norm": menc_gn,
        "action_decoder_grad_norm": adec_gn,
        "motor_lora_grad_norm": lora_gn,
        "motor_lora_a_grad_norm": lora_a_gn,
        "motor_lora_b_grad_norm": lora_b_gn,
        "total_grad_norm": total_gn,
        "motor_head_squared_grad_fraction": head_sq_frac,
        "gradient_clip_coefficient": clip_coeff,
        "clipped": bool(total_gn > float(grad_clip)),
        "applied_lrs": applied_lrs,
        "encoder_grad_norm_action_loss": action_enc_grad_norm,
        "encoder_grad_norm_weighted_offset_loss": offset_enc_grad_norm,
        "visual_emb_rms": visual_emb_rms,
        "visual_rms_before_cap": visual_rms_before_cap,
        "visual_rms_after_cap": visual_rms_after_cap,
        "fraction_visual_tokens_capped": fraction_visual_tokens_capped,
        "text_emb_rms": text_emb_rms,
        "action_h_goal_l2_diff": action_h_goal_l2_diff,
        "action_h_goal_cos_sim": action_h_goal_cos_sim,
        "relative_param_update_norm": rel_updates,
        **({"decisions": decisions} if return_decisions else {}),
    }


def _mean_listwise_ce_from_preds(preds: list[dict[str, Any]], labels: list[dict[str, Any]]) -> float:
    """Compute exact multi-positive listwise cross-entropy over solvable decisions from saved `scores_49`."""
    lbl_by_hid = {str(r["history_id"]): r for r in labels}
    ces: list[float] = []
    for pr in preds:
        rec = lbl_by_hid.get(str(pr["history_id"]))
        if rec is None:
            continue
        succ = np.asarray(rec["action_success"][int(pr["goal_idx"])], dtype=np.float64)
        n_pos = float(succ.sum())
        if n_pos <= 0.0:
            continue
        sc = np.asarray(pr["scores_49"], dtype=np.float64)
        m = float(np.max(sc))
        log_probs = (sc - m) - math.log(float(np.sum(np.exp(sc - m))))
        ces.append(float(-np.sum((succ / n_pos) * log_probs)))
    return float(np.mean(ces)) if ces else math.nan


def _evaluate_smoke_30step_diagnostics(
    model: GateB2QwenPolicy,
    b2_cfg: dict[str, Any],
    smoke_h: list[dict[str, Any]],
    train_feats: dict[str, np.ndarray],
    *,
    primary_bs: int,
    preds_on: list[dict[str, Any]],
) -> dict[str, Any]:
    """Astra B2.2 v3 30-step diagnostics over all smoke videos (adapter ON/OFF, goal-swap, both-goals, hidden sep)."""
    import torch

    on_succ = float(np.mean([1.0 if p["chosen_success"] else 0.0 for p in preds_on]))
    on_ce = _mean_listwise_ce_from_preds(preds_on, smoke_h)

    if model.has_motor_lora:
        preds_off, _ = predict_b2_decisions(
            model,
            b2_cfg,
            smoke_h,
            train_feats,
            prompt_mode="train",
            template_idx=0,
            batch_size=primary_bs,
            adapter_enabled=False,
        )
        off_succ: float | None = float(np.mean([1.0 if p["chosen_success"] else 0.0 for p in preds_off]))
        off_ce: float | None = _mean_listwise_ce_from_preds(preds_off, smoke_h)
    else:
        off_succ = None
        off_ce = None

    gs = compute_goal_swap_counterfactual(preds_on, smoke_h, n_resamples=200, seed=42)
    by_h: dict[str, dict[int, dict[str, Any]]] = {}
    for pr in preds_on:
        by_h.setdefault(str(pr["history_id"]), {})[int(pr["goal_idx"])] = pr

    both_ok = 0
    n_pairs_h = 0
    off_shifts: list[float] = []
    reg_shifts: list[float] = []
    for hid, gm in sorted(by_h.items()):
        if 0 in gm and 1 in gm:
            n_pairs_h += 1
            if bool(gm[0]["chosen_success"]) and bool(gm[1]["chosen_success"]):
                both_ok += 1
            off_shifts.append(abs(float(gm[0]["chosen_offset_mm"]) - float(gm[1]["chosen_offset_mm"])))
            reg_shifts.append(abs(float(gm[0]["pred_offset_mm_reg"]) - float(gm[1]["pred_offset_mm_reg"])))

    # Measure ACTION_QUERY hidden-state separation across ALL smoke videos (upper vs lower on same video)
    model.eval_mode()
    instr_u = format_b2_goal_instruction(b2_cfg, "upper", prompt_mode="train", template_idx=0)
    instr_l = format_b2_goal_instruction(b2_cfg, "lower", prompt_mode="train", template_idx=0)
    cos_sims: list[float] = []
    l2_diffs: list[float] = []
    with torch.inference_mode(), b2_eval_precision_context(model.device, mode=OFFICIAL_EVAL_PRECISION_MODE):
        for rec in smoke_h:
            vis_t = torch.from_numpy(train_feats[str(rec["history_id"])][None, ...])
            if model.has_motor_lora:
                hu = model.forward_motor(vis_t, [instr_u], return_hidden=True, adapter_enabled=True).action_hidden_state[0].float()
                hl = model.forward_motor(vis_t, [instr_l], return_hidden=True, adapter_enabled=True).action_hidden_state[0].float()
            else:
                hu = model.forward_motor(vis_t, [instr_u], return_hidden=True).action_hidden_state[0].float()
                hl = model.forward_motor(vis_t, [instr_l], return_hidden=True).action_hidden_state[0].float()
            l2_diffs.append(float(torch.norm(hu - hl).item()))
            denom = float((torch.norm(hu) * torch.norm(hl)).item())
            cos_sims.append(float(torch.dot(hu, hl).item() / denom) if denom > 1e-12 else 1.0)

    vis_all = torch.from_numpy(np.stack([train_feats[str(rec["history_id"])] for rec in smoke_h], axis=0))
    smoke_vrms = model.measure_visual_rms_stats(vis_all)

    return {
        "adapter_on_success": on_succ,
        "adapter_off_success": off_succ,
        "adapter_on_cross_entropy": on_ce,
        "adapter_off_cross_entropy": off_ce,
        "goal_swap_advantage_pp": float(gs["goal_swap_advantage_pp"]),
        "both_goals_success": float(both_ok / max(1, n_pairs_h)),
        "both_goals_counts": [both_ok, n_pairs_h],
        "median_goal_offset_shift_mm": float(np.median(off_shifts)) if off_shifts else math.nan,
        "median_goal_reg_shift_mm": float(np.median(reg_shifts)) if reg_shifts else math.nan,
        "median_action_h_goal_cos_sim": float(np.median(cos_sims)) if cos_sims else math.nan,
        "median_action_h_goal_l2_diff": float(np.median(l2_diffs)) if l2_diffs else math.nan,
        "visual_rms_before_cap": smoke_vrms["visual_rms_before_cap"],
        "visual_rms_after_cap": smoke_vrms["visual_rms_after_cap"],
        "fraction_visual_tokens_capped": smoke_vrms["fraction_visual_tokens_capped"],
    }


def evaluate_policy_collapse_probe(
    model: GateB2QwenPolicy,
    b2_cfg: dict[str, Any],
    subset_labels: list[dict[str, Any]],
    feats: dict[str, np.ndarray],
    *,
    primary_bs: int,
    recent_head_sq_grad_fracs: list[float],
) -> dict[str, Any]:
    """Astra B2.2 v4 operational collapse probe on a fixed 32-root train subset (updates 100, 200, 250)."""
    import torch

    preds_on, _ = predict_b2_decisions(
        model, b2_cfg, subset_labels, feats, prompt_mode="train", template_idx=0, batch_size=primary_bs
    )
    # Actions and successes follow the official decoder; the raw logits are only used for `centered_logit_rms`.
    primary_decoder = resolve_primary_decoder(b2_cfg)
    decoded_on = decode_prediction_records(preds_on, subset_labels, primary_decoder)
    n_dec = len(preds_on)
    train_sub_succ = float(np.mean([1.0 if p["chosen_success"] else 0.0 for p in decoded_on])) if n_dec else 0.0
    chosen_counts: dict[int, int] = {}
    centered_rows: list[np.ndarray] = []
    for p in decoded_on:
        ci = int(p["chosen_idx"])
        chosen_counts[ci] = chosen_counts.get(ci, 0) + 1
    for p in preds_on:
        sc = np.asarray(p["scores_49"], dtype=np.float64)
        centered_rows.append(sc - float(sc.mean()))

    unique_actions = len(chosen_counts)
    dominant_frac = float(max(chosen_counts.values()) / n_dec) if (n_dec and chosen_counts) else 1.0
    if centered_rows:
        mat = np.stack(centered_rows, axis=0)
        mean_vec = mat.mean(axis=0, keepdims=True)
        centered_logit_rms = float(np.sqrt(np.mean((mat - mean_vec) ** 2)))
    else:
        centered_logit_rms = 0.0

    adapter_off_succ: float | None = None
    if model.has_motor_lora:
        preds_off, _ = predict_b2_decisions(
            model,
            b2_cfg,
            subset_labels,
            feats,
            prompt_mode="train",
            template_idx=0,
            batch_size=primary_bs,
            adapter_enabled=False,
        )
        decoded_off = decode_prediction_records(preds_off, subset_labels, primary_decoder)
        adapter_off_succ = float(np.mean([1.0 if p["chosen_success"] else 0.0 for p in decoded_off])) if preds_off else 0.0

    model.eval_mode()
    instr_u = format_b2_goal_instruction(b2_cfg, "upper", prompt_mode="train", template_idx=0)
    instr_l = format_b2_goal_instruction(b2_cfg, "lower", prompt_mode="train", template_idx=0)
    cos_sims: list[float] = []
    with torch.inference_mode(), b2_eval_precision_context(model.device, mode=OFFICIAL_EVAL_PRECISION_MODE):
        for rec in subset_labels:
            vis_t = torch.from_numpy(feats[str(rec["history_id"])][None, ...])
            if model.has_motor_lora:
                hu = model.forward_motor(vis_t, [instr_u], return_hidden=True, adapter_enabled=True).action_hidden_state[0].float()
                hl = model.forward_motor(vis_t, [instr_l], return_hidden=True, adapter_enabled=True).action_hidden_state[0].float()
            else:
                hu = model.forward_motor(vis_t, [instr_u], return_hidden=True).action_hidden_state[0].float()
                hl = model.forward_motor(vis_t, [instr_l], return_hidden=True).action_hidden_state[0].float()
            denom = float((torch.norm(hu) * torch.norm(hl)).item())
            cos_sims.append(float(torch.dot(hu, hl).item() / denom) if denom > 1e-12 else 1.0)
    median_h_cos = float(np.median(cos_sims)) if cos_sims else 1.0
    med_head_sq_25 = float(np.median(recent_head_sq_grad_fracs[-25:])) if recent_head_sq_grad_fracs else 0.0

    criteria = {
        "dominant_action_ge_95pct": dominant_frac >= 0.95,
        "train_sub_success_le_20pct": train_sub_succ <= 0.20,
        "median_h_cos_ge_0999": median_h_cos >= 0.999,
        "median_head_sq_grad_frac_ge_99pct": med_head_sq_25 >= 0.99,
    }
    return {
        "primary_decoder": primary_decoder,
        "n_decisions": n_dec,
        "unique_chosen_actions": unique_actions,
        "dominant_action_fraction": dominant_frac,
        "centered_logit_rms_across_videos": centered_logit_rms,
        "regression_offset_std_mm": float(np.std([p["pred_offset_mm_reg"] for p in preds_on])) if n_dec else 0.0,
        "argmax_train_sub_success": float(np.mean([bool(p["chosen_success"]) for p in preds_on])) if n_dec else 0.0,
        "train_sub_task_success": train_sub_succ,
        "adapter_on_success": train_sub_succ,
        "adapter_off_success": adapter_off_succ,
        "median_action_h_goal_cos_sim": median_h_cos,
        "median_motor_head_sq_grad_frac_last_25": med_head_sq_25,
        "criteria": criteria,
        "collapse_triggered": all(criteria.values()),
    }


def run_b2_coupling_smoke(
    b2_cfg: dict[str, Any],
    ds_cfg: dict[str, Any],
    train_labels: list[dict[str, Any]],
    train_feats: dict[str, np.ndarray],
    val_labels: list[dict[str, Any]],
    val_feats: dict[str, np.ndarray],
    *,
    out_dir: Path,
    device: str | None = None,
    llm_override: Any = None,
    tokenizer_override: Any = None,
) -> dict[str, Any]:
    """Control 1: mandatory technical coupling gate before real training (model & optimizer discarded after)."""
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    ccfg = b2_cfg["controls"]
    tcfg = b2_cfg["training"]
    mcfg = b2_cfg["model"]

    n_target_dec = int(ccfg.get("smoke_n_solvable_decisions", 32))
    n_target_hist = max(2, n_target_dec // 2)
    max_updates = int(ccfg.get("smoke_max_updates", 120))
    min_overfit = float(ccfg.get("smoke_min_overfit_success", 0.90))
    parity_pairs = int(ccfg.get("smoke_batch_parity_pairs", 16))
    parity_min_match = float(ccfg.get("smoke_batch_parity_min_match", 1.0))
    reload_tol = float(ccfg.get("smoke_reload_max_logit_diff", 1e-5))
    text_tol = float(ccfg.get("smoke_text_drift_max_diff", 0.0))
    primary_bs = int(tcfg.get("primary_eval_batch_size", 4))

    # Pick fixed histories where BOTH upper and lower goals are solvable (exact 32 solvable decisions)
    ordered_train = sorted(train_labels, key=lambda r: (str(r["root_id"]), str(r["variant"]), str(r["history_id"])))
    solvable_h = [r for r in ordered_train if any(r["action_success"][0]) and any(r["action_success"][1])]
    if len(solvable_h) < n_target_hist:
        raise ValueError(f"Smoke test requires {n_target_hist} both-goals-solvable histories, found {len(solvable_h)}.")
    smoke_h = solvable_h[:n_target_hist]

    sample_feat = next(iter(train_feats.values()))
    d_vis = int(sample_feat.shape[-1])
    smoke_seed = int(tcfg.get("seed", 101)) + 9001

    model = GateB2QwenPolicy.from_config(
        b2_cfg,
        ds_cfg,
        d_vis=d_vis,
        device=device,
        llm_override=llm_override,
        tokenizer_override=tokenizer_override,
        init_seed=smoke_seed,
    )
    audit = model.trainable_parameter_audit()
    frozen_digest_before = model.compute_frozen_llm_weight_digest()
    lora_digest_before = model.compute_motor_lora_weight_digest()
    reg_qs = list(b2_cfg.get("prompts", {}).get("language_regression_questions", []))
    text_logits_before = model.forward_text_logits(reg_qs).detach().float().cpu() if reg_qs else None

    # Build fixed 1-epoch-per-update plan over all 32 solvable decisions
    mb_size = min(int(tcfg.get("micro_batch", 4)), len(smoke_h) * 2)
    grad_accum = max(1, (len(smoke_h) * 2) // mb_size)
    plans, _ = build_b2_update_stream(
        smoke_h,
        b2_cfg,
        sampler_seed=smoke_seed,
        total_updates=max_updates,
        micro_batch=mb_size,
        grad_accum=grad_accum,
    )

    optimizer = torch.optim.AdamW(
        model.parameter_groups(
            lr_projector=float(tcfg["lr_projector"]),
            lr_motor_head=float(tcfg["lr_motor_head"]),
            lr_motor_lora=float(tcfg.get("lr_motor_lora", 5e-5)),
        ),
        weight_decay=float(tcfg["weight_decay"]),
    )
    scheduler = _build_warmup_cosine_scheduler(
        optimizer,
        total_updates=max_updates,
        warmup_updates=max(5, int(round(0.05 * max_updates))),
    )

    t0 = time.perf_counter()
    model.train_mode()
    first_grad_norms: dict[str, float] = {}
    lora_u1_b_nonzero = False
    lora_later_ab_nonzero = False
    lora_grad_history: list[dict[str, float]] = []
    best_overfit = 0.0
    reached_step: int | None = None
    final_step_stats: dict[str, Any] = {}
    smoke_curve_every_10: list[dict[str, Any]] = []
    smoke_ablation_every_30: list[dict[str, Any]] = []

    for plan in plans:
        is_eval_10 = (plan.update_idx % 10 == 0) or (plan.update_idx == max_updates)
        is_eval_30 = (plan.update_idx % 30 == 0) or (plan.update_idx == max_updates)
        st = _step_one_update_plan(
            model,
            plan,
            train_feats,
            offset_scale_mm=float(mcfg.get("offset_scale_mm", 144.0)),
            offset_weight=float(tcfg.get("loss_offset_weight", 0.5)),
            smooth_l1_beta=float(tcfg.get("smooth_l1_beta", 0.1)),
            optimizer=optimizer,
            scheduler=scheduler,
            grad_clip=float(tcfg.get("grad_clip", 1.0)),
            measure_loss_grad_balance=(plan.update_idx in (1, max_updates)),
            measure_relative_updates=is_eval_10,
            shared_visual_prefix=bool(tcfg.get("shared_visual_prefix", False)),
        )
        final_step_stats = st
        if plan.update_idx == 1:
            first_grad_norms = {
                "projector": st["proj_grad_norm"],
                "motor_tokens": st["action_token_grad_norm"],
                "motor_encoder": st["motor_encoder_grad_norm"],
                "action_decoder": st["action_decoder_grad_norm"],
            }
            if model.has_motor_lora:
                first_grad_norms["motor_lora_b"] = st["motor_lora_b_grad_norm"]
                lora_u1_b_nonzero = math.isfinite(st["motor_lora_b_grad_norm"]) and st["motor_lora_b_grad_norm"] > 0.0
        if model.has_motor_lora and plan.update_idx <= 5:
            la = float(st["motor_lora_a_grad_norm"])
            lb = float(st["motor_lora_b_grad_norm"])
            lora_grad_history.append({"update": plan.update_idx, "lora_a": la, "lora_b": lb})
            if plan.update_idx >= 2 and math.isfinite(la) and math.isfinite(lb) and la > 0.0 and lb > 0.0:
                lora_later_ab_nonzero = True
        # Evaluate on fixed A0 template 0 every 10 updates (and at final update)
        if is_eval_10:
            smoke_preds, _ = predict_b2_decisions(
                model,
                b2_cfg,
                smoke_h,
                train_feats,
                prompt_mode="train",
                template_idx=0,
                batch_size=primary_bs,
            )
            acc_now = float(np.mean([1.0 if p["chosen_success"] else 0.0 for p in smoke_preds]))
            best_overfit = max(best_overfit, acc_now)
            rel_u = st.get("relative_param_update_norm") or {}
            lrs_u = st.get("applied_lrs") or {}
            curve_entry = {
                "step": int(plan.update_idx),
                "lr_projector": lrs_u.get("projector"),
                "lr_motor_head": lrs_u.get("motor_head"),
                "lr_motor_lora": lrs_u.get("motor_lora"),
                "loss_action": float(st["loss_action"]),
                "loss_offset": float(st["loss_offset"]),
                "overfit_success": acc_now,
                "regression_mae_mm": float(st["regression_mae_mm"]),
                "gradient_clip_coefficient": float(st["gradient_clip_coefficient"]),
                "relative_update_projector": rel_u.get("projector"),
                "relative_update_motor_head": rel_u.get("motor_head"),
                "relative_update_motor_lora": rel_u.get("motor_lora"),
            }
            smoke_curve_every_10.append(curve_entry)
            print(
                f"[b2-smoke] step {plan.update_idx}/{max_updates}: loss={st['loss_total']:.4f}, "
                f"overfit_acc={acc_now*100:.1f}% (best={best_overfit*100:.1f}%), "
                f"mae={st['regression_mae_mm']:.1f}mm, clip_c={st['gradient_clip_coefficient']:.4f}",
                flush=True,
            )
            if is_eval_30:
                abl_entry = _evaluate_smoke_30step_diagnostics(
                    model, b2_cfg, smoke_h, train_feats, primary_bs=primary_bs, preds_on=smoke_preds
                )
                abl_entry["step"] = int(plan.update_idx)
                smoke_ablation_every_30.append(abl_entry)
                off_s_str = (
                    f"{abl_entry['adapter_off_success']*100:.1f}%"
                    if abl_entry["adapter_off_success"] is not None
                    else "n/a"
                )
                print(
                    f"[b2-smoke-30] step {plan.update_idx}: on={abl_entry['adapter_on_success']*100:.1f}% "
                    f"off={off_s_str} | gswap={abl_entry['goal_swap_advantage_pp']:+.1f}pp "
                    f"bg={abl_entry['both_goals_success']*100:.1f}% "
                    f"shift={abl_entry['median_goal_offset_shift_mm']:.1f}mm "
                    f"h_cos={abl_entry['median_action_h_goal_cos_sim']:.4f}",
                    flush=True,
                )
            # Early stop only at >= 95% (31/32), strictly above the official 29/32 (90.625%) gate
            if acc_now >= max(min_overfit, 0.95):
                reached_step = plan.update_idx
                break
            model.train_mode()

    # Final eval on the 32 solvable decisions
    smoke_preds_before_reload, _ = predict_b2_decisions(
        model, b2_cfg, smoke_h, train_feats, prompt_mode="train", template_idx=0, batch_size=primary_bs
    )
    final_overfit = float(np.mean([1.0 if p["chosen_success"] else 0.0 for p in smoke_preds_before_reload]))
    best_overfit = max(best_overfit, final_overfit)
    # The overfit gate stays on argmax (same technical coupling test as v4); the regression score is reported next to it.
    final_overfit_regression = float(
        np.mean([bool(p["chosen_success"]) for p in decode_prediction_records(smoke_preds_before_reload, smoke_h, "regression")])
    )

    # Check 3: Freeze & text-only lm_head preservation
    frozen_digest_after = model.compute_frozen_llm_weight_digest()
    text_max_diff = 0.0
    if reg_qs and text_logits_before is not None:
        text_logits_after = model.forward_text_logits(reg_qs).detach().float().cpu()
        text_max_diff = float((text_logits_after - text_logits_before).abs().max().item())

    # Check 4: Checkpoint save -> reload exactness (+ motor-LoRA ON vs OFF check for B2.2)
    smoke_ckpt_dir = out_dir / "smoke_ckpt"
    smoke_digest = model.compute_trainable_weight_digest()
    smoke_lora_digest = model.compute_motor_lora_weight_digest()
    model.save_checkpoint(smoke_ckpt_dir, extra_meta={"smoke": True})
    model.load_checkpoint(smoke_ckpt_dir)
    smoke_preds_after_reload, _ = predict_b2_decisions(
        model, b2_cfg, smoke_h, train_feats, prompt_mode="train", template_idx=0, batch_size=primary_bs
    )
    reload_max_diff = max(
        float(np.max(np.abs(np.asarray(a["scores_49"]) - np.asarray(b["scores_49"]))))
        for a, b in zip(smoke_preds_before_reload, smoke_preds_after_reload, strict=True)
    )
    reload_regression_max_diff_mm = max(
        abs(float(a["pred_offset_mm_reg"]) - float(b["pred_offset_mm_reg"]))
        for a, b in zip(smoke_preds_before_reload, smoke_preds_after_reload, strict=True)
    )
    reload_argmax_match = float(
        np.mean(
            [
                1.0 if int(a["chosen_idx"]) == int(b["chosen_idx"]) else 0.0
                for a, b in zip(smoke_preds_before_reload, smoke_preds_after_reload, strict=True)
            ]
        )
    )

    adapter_on_vs_off_max_diff: float | None = None
    if model.has_motor_lora:
        smoke_preds_adapter_off, _ = predict_b2_decisions(
            model,
            b2_cfg,
            smoke_h,
            train_feats,
            prompt_mode="train",
            template_idx=0,
            batch_size=primary_bs,
            adapter_enabled=False,
        )
        adapter_on_vs_off_max_diff = max(
            float(np.max(np.abs(np.asarray(a["scores_49"]) - np.asarray(b["scores_49"]))))
            for a, b in zip(smoke_preds_after_reload, smoke_preds_adapter_off, strict=True)
        )

    # Check 5: Numerical parity / repeatability micro-diagnosis on fixed 64 val decisions (16 pairs)
    val_sub, _ = select_nested_lateral_records(val_labels, n_pairs=min(parity_pairs, len(val_labels) // 2))
    cuda_state_before_diag = capture_cuda_precision_state()
    attn_info = inspect_llm_attention_implementation(model)
    diag_cross_bs = int(tcfg.get("diagnostic_cross_batch_size", 4)) if primary_bs == 1 else primary_bs

    # 5a. Reference: default BF16 (bs=diag_cross_bs vs bs=1)
    diag_default_bf16 = evaluate_batch_size_invariance(
        model,
        b2_cfg,
        val_sub,
        val_feats,
        primary_batch_size=diag_cross_bs,
        min_argmax_match=parity_min_match,
        max_success_diff_pp=0.0,
        eval_precision_mode="default_bf16",
    )
    # 5b. Strict BF16 GEMM/math-SDP reductions only (bs=diag_cross_bs vs bs=1)
    diag_strict_bf16 = evaluate_batch_size_invariance(
        model,
        b2_cfg,
        val_sub,
        val_feats,
        primary_batch_size=diag_cross_bs,
        min_argmax_match=parity_min_match,
        max_success_diff_pp=0.0,
        eval_precision_mode="strict_bf16_reduction",
    )
    # 5c. Official strict math SDPA cross-batch (bs=diag_cross_bs vs bs=1)
    preds_off_bs_cross, t_off_cross = predict_b2_decisions(
        model,
        b2_cfg,
        val_sub,
        val_feats,
        prompt_mode="train",
        template_idx=0,
        batch_size=diag_cross_bs,
        eval_precision_mode=OFFICIAL_EVAL_PRECISION_MODE,
    )
    preds_off_bs1, t_off_bs1 = predict_b2_decisions(
        model,
        b2_cfg,
        val_sub,
        val_feats,
        prompt_mode="train",
        template_idx=0,
        batch_size=1,
        eval_precision_mode=OFFICIAL_EVAL_PRECISION_MODE,
    )
    diag_official_cross = compare_prediction_batches(
        preds_off_bs_cross,
        preds_off_bs1,
        min_argmax_match=parity_min_match,
        max_success_diff_pp=0.0,
    )
    diag_official_cross["primary_batch_size"] = int(diag_cross_bs)
    diag_official_cross["eval_precision_mode"] = OFFICIAL_EVAL_PRECISION_MODE
    diag_official_cross["primary_eval_seconds"] = t_off_cross["eval_seconds"]
    diag_official_cross["bs1_eval_seconds"] = t_off_bs1["eval_seconds"]

    # 5d. Repeatability: official mode, bs=1 forward vs bs=1 reversed order
    preds_off_bs1_rev, t_off_rev = predict_b2_decisions(
        model,
        b2_cfg,
        val_sub,
        val_feats,
        prompt_mode="train",
        template_idx=0,
        batch_size=1,
        reverse_order=True,
        eval_precision_mode=OFFICIAL_EVAL_PRECISION_MODE,
    )
    diag_official_bs1_rev = compare_prediction_batches(
        preds_off_bs1_rev,
        preds_off_bs1,
        min_argmax_match=parity_min_match,
        max_success_diff_pp=0.0,
    )
    diag_official_bs1_rev["primary_batch_size"] = 1
    diag_official_bs1_rev["reverse_order"] = True
    diag_official_bs1_rev["eval_precision_mode"] = OFFICIAL_EVAL_PRECISION_MODE
    diag_official_bs1_rev["reversed_eval_seconds"] = t_off_rev["eval_seconds"]
    regression_repeatability = compare_prediction_batches(
        decode_prediction_records(preds_off_bs1_rev, val_sub, "regression"),
        decode_prediction_records(preds_off_bs1, val_sub, "regression"),
        min_argmax_match=1.0,
        max_success_diff_pp=0.0,
    )

    # Official smoke parity gate follows Option B (bs=1 reversed repeatability) when primary_bs == 1
    batch_parity_smoke = diag_official_bs1_rev if primary_bs == 1 else diag_official_cross

    cuda_state_after_diag = capture_cuda_precision_state()
    cuda_backend_restored = cuda_state_before_diag == cuda_state_after_diag

    micro_diagnostics = {
        "llm_attention_implementation": attn_info,
        "cuda_state_before": cuda_state_before_diag,
        "cuda_state_after": cuda_state_after_diag,
        "cuda_backend_restored": cuda_backend_restored,
        "default_bf16": diag_default_bf16,
        "strict_bf16_reduction": diag_strict_bf16,
        "official_strict_math_sdpa": diag_official_cross,
        "official_bs1_reversed_order": diag_official_bs1_rev,
    }
    print(
        f"[b2-smoke-diag] variant={model.variant} | llm_attn={attn_info['attn_implementation']} "
        f"(uses_sdpa={attn_info['uses_sdpa']}) | cuda_restored={cuda_backend_restored} | primary_bs={primary_bs}",
        flush=True,
    )
    for label_d, rep_d in (
        (f"1) default_bf16 (bs{diag_cross_bs} vs bs1)", diag_default_bf16),
        (f"2) strict_bf16_reduction (bs{diag_cross_bs} vs bs1)", diag_strict_bf16),
        (f"3) official_strict_math_sdpa (bs{diag_cross_bs} vs bs1)", diag_official_cross),
        ("4) official_bs1_reversed_order (bs1 vs bs1 rev)", diag_official_bs1_rev),
    ):
        print(
            f"[b2-smoke-diag] {label_d}: {rep_d['n_matched']}/{rep_d['n_decisions']} "
            f"({rep_d['argmax_match_rate']*100:.2f}%), max_diff={rep_d['max_logit_diff']:.6f}, "
            f"succ={rep_d['n_success_primary']} vs {rep_d['n_success_bs1']}, passed={rep_d['passed']}",
            flush=True,
        )

    base_grads_ok = all(
        math.isfinite(first_grad_norms[k]) and first_grad_norms[k] > 0.0
        for k in ("projector", "motor_tokens", "motor_encoder", "action_decoder")
        if k in first_grad_norms
    ) and all(k in first_grad_norms for k in ("projector", "motor_tokens", "motor_encoder", "action_decoder"))
    repeatability_ok = bool(diag_official_bs1_rev["passed"]) and (float(diag_official_bs1_rev["max_logit_diff"]) <= reload_tol)
    checks: dict[str, bool] = {
        "overfit_ge_threshold": final_overfit >= min_overfit,
        "all_module_gradients_nonzero_finite": base_grads_ok,
        "zero_llm_base_trainable_params": audit["llm_base_trainable_params"] == 0,
        "frozen_llm_weights_unchanged": frozen_digest_after == frozen_digest_before,
        "text_lm_head_zero_drift": text_max_diff <= text_tol,
        "reload_exact": (reload_max_diff <= reload_tol) and (reload_argmax_match == 1.0),
        "regression_reload_exact": reload_regression_max_diff_mm <= reload_tol,
        "llm_uses_sdpa": bool(attn_info["uses_sdpa"]),
        "cuda_backend_restored": bool(cuda_backend_restored),
        "smoke_batch_invariance_passed": bool(batch_parity_smoke["passed"]) and (repeatability_ok if primary_bs == 1 else True),
        "official_bs1_repeatable": repeatability_ok,
        "regression_bs1_repeatable": bool(regression_repeatability["passed"])
        and float(regression_repeatability["max_logit_diff"]) <= reload_tol,
    }
    if model.has_motor_lora:
        checks["motor_lora_grads_active_finite"] = bool(lora_u1_b_nonzero and (lora_later_ab_nonzero or max_updates < 2))
        checks["motor_lora_weights_changed"] = (smoke_lora_digest is not None) and (smoke_lora_digest != lora_digest_before)
        checks["motor_lora_on_vs_off_differs"] = (
            adapter_on_vs_off_max_diff is not None and adapter_on_vs_off_max_diff > 1e-4
        )
    else:
        checks["zero_llm_trainable_params"] = audit["llm_trainable_params"] == 0

    smoke_passed = all(checks.values())
    report = {
        "smoke_passed": smoke_passed,
        "checks": checks,
        "failed_checks": [k for k, v in checks.items() if not v],
        "n_solvable_decisions": len(smoke_h) * 2,
        "final_overfit_success": final_overfit,
        "final_overfit_success_regression": final_overfit_regression,
        "best_overfit_success": best_overfit,
        "reached_step": reached_step,
        "first_update_grad_norms": first_grad_norms,
        "motor_lora_early_grad_history": lora_grad_history,
        "motor_lora_on_vs_off_max_logit_diff": adapter_on_vs_off_max_diff,
        "smoke_curve_every_10": smoke_curve_every_10,
        "smoke_ablation_every_30": smoke_ablation_every_30,
        "final_step_stats": final_step_stats,
        "parameter_audit": audit,
        "llm_attention_implementation": attn_info,
        "eval_precision_mode": OFFICIAL_EVAL_PRECISION_MODE,
        "text_logit_max_abs_diff": text_max_diff,
        "reload_max_logit_diff": reload_max_diff,
        "reload_argmax_match": reload_argmax_match,
        "reload_regression_max_diff_mm": reload_regression_max_diff_mm,
        "regression_bs1_repeatability": regression_repeatability,
        "smoke_batch_parity": batch_parity_smoke,
        "batch_invariance_micro_diagnostics": micro_diagnostics,
        "smoke_trainable_weight_digest": smoke_digest,
        "smoke_motor_lora_weight_digest": smoke_lora_digest,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "smoke_control1_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Explicitly release smoke model VRAM before fresh pilot instantiation
    del model, optimizer, scheduler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def _save_trainer_state_atomic(state: dict[str, Any], path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train_b2_policy(
    b2_cfg: dict[str, Any],
    ds_cfg: dict[str, Any],
    *,
    run_dir: Path,
    run_smoke_first: bool = True,
    max_updates_override: int | None = None,
    resume: bool = True,
    device: str | None = None,
    llm_override: Any = None,
    tokenizer_override: Any = None,
    train_labels_override: list[dict[str, Any]] | None = None,
    val_labels_override: list[dict[str, Any]] | None = None,
    train_feats_override: tuple[dict[str, np.ndarray], dict[str, Any]] | None = None,
    val_feats_override: tuple[dict[str, np.ndarray], dict[str, Any]] | None = None,
    reference_per_root_maps: dict[str, dict[str, float]] | None = None,
    on_checkpoint_saved: Any | None = None,
) -> dict[str, Any]:
    """Run full Gate B2.1 pilot (data/feature binding checks -> Control 1 smoke -> reset -> 750 updates -> Controls 2 & 3)."""
    import torch

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    tcfg = b2_cfg["training"]
    mcfg = b2_cfg["model"]

    clip_mode = str(tcfg.get("clip_mode", "full"))
    n_pairs = int(tcfg.get("n_pairs", 250))
    seed = int(tcfg.get("seed", 101))
    planned_total_updates = int(tcfg.get("total_updates", 750))
    stop_at_update = int(max_updates_override) if max_updates_override is not None else planned_total_updates
    micro_batch = int(tcfg.get("micro_batch", 4))
    grad_accum = int(tcfg.get("grad_accum", 4))
    # Training only: the official evaluation always gives every decision its own sequence.
    shared_visual_prefix = bool(tcfg.get("shared_visual_prefix", False))
    primary_bs = int(tcfg.get("primary_eval_batch_size", 4))
    ckpt_every = int(tcfg.get("checkpoint_every_updates", 150))
    eval_updates = {int(u) for u in tcfg.get("eval_updates", [250, 500])}
    inter_val_pairs = int(tcfg.get("intermediate_val_pairs", 32))
    train_eval_pairs = int(tcfg.get("train_eval_pairs", 32))
    primary_decoder = resolve_primary_decoder(b2_cfg)
    expected_ds_hash = str(b2_cfg.get("expected_dataset_hash", ""))

    # 1. Load labels, manifests, and vision caches + P0.3A/P0.3B strict verification
    ds_dir = get_dataset_dir(ds_cfg)
    if train_labels_override is not None:
        all_train_labels = train_labels_override
        train_manifest = None
    else:
        tr_lbl_p = ds_dir / "splits" / "train" / "labels.jsonl"
        all_train_labels = [json.loads(ln) for ln in tr_lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        train_manifest = load_split_manifest(ds_dir, "train")

    if val_labels_override is not None:
        val_labels = val_labels_override
        val_manifest = None
    else:
        va_lbl_p = ds_dir / "splits" / "val" / "labels.jsonl"
        val_labels = [json.loads(ln) for ln in va_lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        val_manifest = load_split_manifest(ds_dir, "val")

    selected_train_labels, _ = select_nested_lateral_records(all_train_labels, n_pairs=n_pairs)
    train_subset_digest = compute_selected_subset_digest(all_train_labels, n_pairs=n_pairs)
    val_subset_digest = compute_selected_subset_digest(val_labels, n_pairs=None)

    if train_feats_override is not None:
        train_feats, train_meta = train_feats_override
    else:
        tr_cache = resolve_vision_cache_dir(ds_cfg, "train", clip_mode=clip_mode, out_dir=ds_dir)
        train_feats, train_meta = load_vision_cache(tr_cache, verify_checksums=True)

    if val_feats_override is not None:
        val_feats, val_meta = val_feats_override
    else:
        va_cache = resolve_vision_cache_dir(ds_cfg, "val", clip_mode=clip_mode, out_dir=ds_dir)
        val_feats, val_meta = load_vision_cache(va_cache, verify_checksums=True)

    # P0.3 strict reference verification against pre-pinned trusted B1 hashes
    pinned = b2_cfg.get("pinned_references") or {}
    using_synthetic_overrides = (train_feats_override is not None) or (val_feats_override is not None)
    req_pinned = bool(pinned.get("require_pinned_references", False)) and not using_synthetic_overrides
    pin_errors: list[str] = []

    def _check_pin(label: str, actual: str, key: str) -> None:
        expected = pinned.get(key)
        if req_pinned and not expected:
            pin_errors.append(f"Missing required pinned reference '{key}' for {label}")
        elif expected is not None and str(actual) != str(expected):
            pin_errors.append(f"Pinned {key} mismatch for {label}: actual={actual}, expected={expected}")

    _check_pin(f"train_{n_pairs}_roots", train_subset_digest["selected_root_ids_sha256"], "train_selected_root_ids_sha256")
    _check_pin(
        f"train_{n_pairs}_histories", train_subset_digest["selected_history_ids_sha256"], "train_selected_history_ids_sha256"
    )
    _check_pin(
        f"train_{n_pairs}_action_matrix",
        train_subset_digest["selected_action_success_matrix_sha256"],
        "train_selected_action_success_matrix_sha256",
    )
    _check_pin(
        "val_200_action_matrix",
        val_subset_digest["selected_action_success_matrix_sha256"],
        "val_action_success_matrix_sha256",
    )

    tr_full_ids = (
        {str(m["history_id"]) for m in train_manifest}
        if train_manifest is not None
        else {str(r["history_id"]) for r in all_train_labels}
    )
    va_full_ids = (
        {str(m["history_id"]) for m in val_manifest}
        if val_manifest is not None
        else {str(r["history_id"]) for r in val_labels}
    )

    tr_align = verify_feature_label_alignment(
        train_feats,
        train_meta,
        selected_train_labels,
        expected_clip_mode=clip_mode,
        expected_dataset_hash=expected_ds_hash if not using_synthetic_overrides else None,
        expected_split="train",
        manifest_rows=train_manifest,
        full_split_history_ids=tr_full_ids,
        expected_shards_sha256=None if using_synthetic_overrides else pinned.get("train_full_shards_sha256"),
        expected_manifest_fingerprint=None if using_synthetic_overrides else pinned.get("train_full_manifest_fingerprint"),
        expected_binding_sha256=None if using_synthetic_overrides else pinned.get("train_selected_feature_binding_sha256"),
        require_pinned_references=req_pinned,
    )
    va_align = verify_feature_label_alignment(
        val_feats,
        val_meta,
        val_labels,
        expected_clip_mode=clip_mode,
        expected_dataset_hash=expected_ds_hash if not using_synthetic_overrides else None,
        expected_split="val",
        manifest_rows=val_manifest,
        full_split_history_ids=va_full_ids,
        expected_shards_sha256=None if using_synthetic_overrides else pinned.get("val_full_shards_sha256"),
        expected_manifest_fingerprint=None if using_synthetic_overrides else pinned.get("val_full_manifest_fingerprint"),
        expected_binding_sha256=None if using_synthetic_overrides else pinned.get("val_full_feature_binding_sha256"),
        require_pinned_references=req_pinned,
    )
    data_integrity_verified = bool(tr_align["verified"] and va_align["verified"] and len(pin_errors) == 0)
    data_binding_report = {
        "verified": data_integrity_verified,
        "require_pinned_references": req_pinned,
        "pinned_reference_errors": pin_errors,
        "train_selected_subset": train_subset_digest,
        "val_subset": val_subset_digest,
        "train_feature_alignment": tr_align,
        "val_feature_alignment": va_align,
    }
    (run_dir / "data_binding_verify.json").write_text(json.dumps(data_binding_report, indent=2), encoding="utf-8")
    if not data_integrity_verified:
        raise RuntimeError(
            f"Feature/label/pinned-reference verification FAILED! "
            f"pin_errors={pin_errors}, train_errors={tr_align['errors']}, val_errors={va_align['errors']}"
        )

    # 2. Control 1 mandatory smoke gate (skipped only when resuming an already-started run OR explicitly disabled)
    ckpt_latest_dir = run_dir / "ckpt_latest"
    resuming_existing = bool(resume and (ckpt_latest_dir / "trainer_state.pt").exists())
    smoke_report: dict[str, Any] | None = None
    if run_smoke_first and not resuming_existing:
        smoke_report = run_b2_coupling_smoke(
            b2_cfg,
            ds_cfg,
            selected_train_labels,
            train_feats,
            val_labels,
            val_feats,
            out_dir=run_dir / "smoke_control1",
            device=device,
            llm_override=llm_override,
            tokenizer_override=tokenizer_override,
        )
        if not smoke_report["smoke_passed"]:
            raise RuntimeError(f"Gate B2 Control 1 smoke gate FAILED: {smoke_report['failed_checks']}")

    # 3. Fresh model instantiation on seed (strictly reset after Control 1 smoke!)
    d_vis = int(next(iter(train_feats.values())).shape[-1])
    model = GateB2QwenPolicy.from_config(
        b2_cfg,
        ds_cfg,
        d_vis=d_vis,
        device=device,
        llm_override=llm_override,
        tokenizer_override=tokenizer_override,
        init_seed=seed,
    )
    fresh_digest = model.compute_trainable_weight_digest()
    fresh_lora_digest = model.compute_motor_lora_weight_digest()
    if smoke_report is not None and fresh_digest == smoke_report["smoke_trainable_weight_digest"]:
        raise RuntimeError("Model reset verification failed: fresh pilot weights matched smoke weights!")
    if (
        smoke_report is not None
        and model.has_motor_lora
        and fresh_lora_digest == smoke_report.get("smoke_motor_lora_weight_digest")
    ):
        raise RuntimeError("Model reset verification failed: fresh pilot motor-LoRA weights matched smoke weights!")

    param_audit = model.trainable_parameter_audit()
    baseline_frozen_digest = model.compute_frozen_llm_weight_digest()
    reg_qs = list(b2_cfg.get("prompts", {}).get("language_regression_questions", []))
    baseline_text_logits = model.forward_text_logits(reg_qs).detach().float().cpu() if reg_qs else None

    optimizer = torch.optim.AdamW(
        model.parameter_groups(
            lr_projector=float(tcfg["lr_projector"]),
            lr_motor_head=float(tcfg["lr_motor_head"]),
            lr_motor_lora=float(tcfg.get("lr_motor_lora", 5e-5)),
        ),
        weight_decay=float(tcfg["weight_decay"]),
    )
    warmup_updates = max(
        int(tcfg.get("min_warmup_updates", 20)),
        int(round(float(tcfg.get("warmup_ratio", 0.05)) * planned_total_updates)),
    )
    scheduler = _build_warmup_cosine_scheduler(
        optimizer,
        total_updates=planned_total_updates,
        warmup_updates=warmup_updates,
    )

    global_update = 0
    updates_executed = 0
    consumed_histories = 0
    skipped_empty_updates = 0
    if resuming_existing:
        ckpt_audit = model.load_checkpoint(ckpt_latest_dir)
        if ckpt_audit["frozen_llm_weight_digest"] != baseline_frozen_digest:
            raise RuntimeError("Resume refused: the frozen LLM weights differ from those used for this checkpoint.")
        tstate = torch.load(ckpt_latest_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(tstate["optimizer"])
        scheduler.load_state_dict(tstate["scheduler"])
        global_update = int(tstate["global_update"])
        updates_executed = int(tstate.get("updates_executed", global_update - int(tstate.get("skipped_empty_updates", 0))))
        consumed_histories = int(tstate["consumed_histories"])
        skipped_empty_updates = int(tstate.get("skipped_empty_updates", 0))
        if int(tstate["sampler_seed"]) != seed:
            raise ValueError(f"Resume sampler_seed mismatch: ckpt={tstate['sampler_seed']} vs cfg={seed}")
        print(
            f"[b2-train] Resumed from ckpt_latest at global_update={global_update} (executed={updates_executed}), "
            f"consumed_histories={consumed_histories} (epoch={tstate['current_epoch']}, cursor={tstate['history_cursor']})",
            flush=True,
        )

    # Build remaining deterministic update plans & audit for empty updates
    plans, stream_audit = build_b2_update_stream(
        selected_train_labels,
        b2_cfg,
        sampler_seed=seed,
        total_updates=stop_at_update,
        micro_batch=micro_batch,
        grad_accum=grad_accum,
        start_update_idx=global_update,
    )
    run_meta = {
        "experiment_version": b2_cfg.get("experiment_version"),
        "expected_dataset_hash": expected_ds_hash,
        "variant": model.variant,
        "seed": seed,
        "n_pairs": n_pairs,
        "planned_total_updates": planned_total_updates,
        "stop_at_update": stop_at_update,
        "warmup_updates": warmup_updates,
        "primary_decoder": primary_decoder,
        "shared_visual_prefix": shared_visual_prefix,
        "eval_precision_mode": OFFICIAL_EVAL_PRECISION_MODE,
        "llm_attention_implementation": inspect_llm_attention_implementation(model),
        "cuda_state_before_train": capture_cuda_precision_state(),
        "parameter_audit": param_audit,
        "stream_audit": stream_audit,
        "data_binding": data_binding_report,
        "smoke_control1_passed": None if smoke_report is None else bool(smoke_report["smoke_passed"]),
        "fresh_init_weight_digest": fresh_digest,
        "fresh_init_motor_lora_digest": fresh_lora_digest,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    # Preselect fixed intermediate subsets
    train_sub_labels, _ = select_nested_lateral_records(
        selected_train_labels, n_pairs=min(train_eval_pairs, n_pairs)
    )
    val_sub_labels, _ = select_nested_lateral_records(
        val_labels, n_pairs=min(inter_val_pairs, len(val_labels) // 2)
    )

    metrics_path = run_dir / "metrics.jsonl"
    grad_balance_steps = {1, 100, 250, 500, planned_total_updates}
    vrms_diag_steps = {1, 10, 25, 38, 50, 75, 100, 150, 200, 250, 500, planned_total_updates}
    collapse_probe_steps = {100, 200, 250}
    recent_head_sq_fracs: list[float] = []
    collapse_probes: dict[int, dict[str, Any]] = {}
    early_stop_policy_collapse = False
    n_h = len(selected_train_labels)
    t_train0 = time.perf_counter()
    clipped_count = 0
    step_count_since_log = 0
    # Wall time per part of the run. One update ends with a GPU read-back, so averages over updates are reliable.
    stage_seconds = {"updates": 0.0, "checkpoints": 0.0, "collapse_probes": 0.0, "intermediate_evals": 0.0}
    update_seconds_at_last_log = 0.0
    updates_at_last_log = 0
    updates_this_process = 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def _save_latest_checkpoint(upd: int, cons_h: int) -> None:
        t_ckpt0 = time.perf_counter()
        model.save_checkpoint(
            ckpt_latest_dir,
            extra_meta={
                "global_update": upd,
                "consumed_histories": cons_h,
                "current_epoch": cons_h // n_h,
                "history_cursor": cons_h % n_h,
            },
        )
        _save_trainer_state_atomic(
            {
                "global_update": upd,
                "updates_executed": updates_executed,
                "consumed_histories": cons_h,
                "current_epoch": cons_h // n_h,
                "history_cursor": cons_h % n_h,
                "sampler_seed": seed,
                "skipped_empty_updates": skipped_empty_updates,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            ckpt_latest_dir / "trainer_state.pt",
        )
        if on_checkpoint_saved is not None:
            on_checkpoint_saved(ckpt_latest_dir, upd)
        stage_seconds["checkpoints"] += time.perf_counter() - t_ckpt0

    model.train_mode()
    for plan in plans:
        t_update0 = time.perf_counter()
        st = _step_one_update_plan(
            model,
            plan,
            train_feats,
            offset_scale_mm=float(mcfg.get("offset_scale_mm", 144.0)),
            offset_weight=float(tcfg.get("loss_offset_weight", 0.5)),
            smooth_l1_beta=float(tcfg.get("smooth_l1_beta", 0.1)),
            optimizer=optimizer,
            scheduler=scheduler,
            grad_clip=float(tcfg.get("grad_clip", 1.0)),
            measure_loss_grad_balance=(plan.update_idx in grad_balance_steps),
            measure_visual_rms=(plan.update_idx in vrms_diag_steps),
            shared_visual_prefix=shared_visual_prefix,
        )
        stage_seconds["updates"] += time.perf_counter() - t_update0
        updates_this_process += 1
        global_update = plan.update_idx
        consumed_histories = plan.end_consumed_histories
        if st["skipped"]:
            skipped_empty_updates += 1
        else:
            updates_executed += 1
            step_count_since_log += 1
            recent_head_sq_fracs.append(float(st.get("motor_head_squared_grad_fraction", 0.0)))
            if st["clipped"]:
                clipped_count += 1

        if (
            global_update % 25 == 0
            or global_update in grad_balance_steps
            or global_update in vrms_diag_steps
            or global_update == stop_at_update
        ):
            clip_frac = float(clipped_count / max(1, step_count_since_log))
            lr_proj = float(optimizer.param_groups[0]["lr"])
            lr_head = float(optimizer.param_groups[1]["lr"])
            rec_log = {
                "event": "train_step",
                "step": global_update,
                "effective_epoch": round(plan.effective_epoch_end, 4),
                "consumed_histories": consumed_histories,
                "lr_projector": lr_proj,
                "lr_motor_head": lr_head,
                "gradient_clip_fraction": clip_frac,
                "mean_update_seconds": (stage_seconds["updates"] - update_seconds_at_last_log)
                / (updates_this_process - updates_at_last_log),
                **read_peak_gpu_memory_gb(),
                **st,
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec_log) + "\n")
            vcap_str = (
                f", vrms={st['visual_rms_before_cap']:.4f}->{st['visual_rms_after_cap']:.4f} "
                f"(cap={st['fraction_visual_tokens_capped']*100:.0f}%)"
                if st.get("visual_rms_before_cap") is not None
                else ""
            )
            print(
                f"[b2-train] upd {global_update}/{planned_total_updates} (ep={plan.effective_epoch_end:.2f}): "
                f"loss={st['loss_total']:.4f} (act={st['loss_action']:.4f}, off={st['loss_offset']:.4f}), "
                f"acc={st['train_acc']*100:.1f}%, clip={clip_frac*100:.0f}%{vcap_str}",
                flush=True,
            )
            clipped_count = 0
            step_count_since_log = 0
            update_seconds_at_last_log = stage_seconds["updates"]
            updates_at_last_log = updates_this_process

        if global_update in collapse_probe_steps and global_update < stop_at_update:
            t_probe0 = time.perf_counter()
            cprobe = evaluate_policy_collapse_probe(
                model,
                b2_cfg,
                train_sub_labels,
                train_feats,
                primary_bs=primary_bs,
                recent_head_sq_grad_fracs=recent_head_sq_fracs,
            )
            stage_seconds["collapse_probes"] += time.perf_counter() - t_probe0
            cprobe["step"] = int(global_update)
            collapse_probes[int(global_update)] = cprobe
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps({"event": "collapse_probe", **cprobe}) + "\n")
            print(
                f"[b2-collapse-probe] upd {global_update}: uniq={cprobe['unique_chosen_actions']}, "
                f"dom={cprobe['dominant_action_fraction']*100:.1f}%, tr_succ={cprobe['train_sub_task_success']*100:.1f}%, "
                f"h_cos={cprobe['median_action_h_goal_cos_sim']:.5f}, head_sq25={cprobe['median_motor_head_sq_grad_frac_last_25']*100:.2f}%, "
                f"triggered={cprobe['collapse_triggered']}",
                flush=True,
            )
            model.train_mode()
            if (
                global_update == 250
                and collapse_probes.get(200, {}).get("collapse_triggered") is True
                and cprobe["collapse_triggered"] is True
            ):
                early_stop_policy_collapse = True
                _save_latest_checkpoint(global_update, consumed_histories)
                (run_dir / "collapse_guard_report.json").write_text(
                    json.dumps(
                        {
                            "early_stop_policy_collapse": True,
                            "stopped_at_update": int(global_update),
                            "probes": {str(k): v for k, v in sorted(collapse_probes.items())},
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                print(
                    "[b2-collapse-guard] EARLY_STOP_POLICY_COLLAPSE triggered at update 250 (both 200 & 250 failed all 4 criteria). Stopping cleanly.",
                    flush=True,
                )
                break

        if global_update in eval_updates and global_update < stop_at_update:
            t_eval0 = time.perf_counter()
            tr_p, _ = predict_b2_decisions(
                model, b2_cfg, train_sub_labels, train_feats, prompt_mode="train", template_idx=0, batch_size=primary_bs
            )
            va_p, _ = predict_b2_decisions(
                model, b2_cfg, val_sub_labels, val_feats, prompt_mode="train", template_idx=0, batch_size=primary_bs
            )
            tr_m = summarize_b2_predictions(
                decode_prediction_records(tr_p, train_sub_labels, primary_decoder), train_sub_labels
            )
            va_m = summarize_b2_predictions(
                decode_prediction_records(va_p, val_sub_labels, primary_decoder), val_sub_labels
            )
            stage_seconds["intermediate_evals"] += time.perf_counter() - t_eval0
            ev_rec = {
                "event": "intermediate_eval",
                "step": global_update,
                "effective_epoch": round(plan.effective_epoch_end, 4),
                "train_sub_task_success": tr_m["overall_success"],
                "train_sub_both_goals_disjoint": tr_m["both_goals_disjoint_success"],
                "val_sub_task_success": va_m["overall_success"],
                "val_sub_both_goals_disjoint": va_m["both_goals_disjoint_success"],
                "val_sub_adjacent_pair_acc": va_m["adjacent_action_pair_acc"],
                "val_sub_regression_head_success": va_m["regression_head_success"],
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(ev_rec) + "\n")
            print(
                f"[b2-eval] upd {global_update}: train_sub={tr_m['overall_success']*100:.2f}%, "
                f"val_sub={va_m['overall_success']*100:.2f}%, val_bg_disj={va_m['both_goals_disjoint_success']*100:.2f}%",
                flush=True,
            )
            model.train_mode()

        if ckpt_every > 0 and (global_update % ckpt_every == 0 or global_update == stop_at_update):
            _save_latest_checkpoint(global_update, consumed_histories)

    train_wall_s = time.perf_counter() - t_train0
    t_final0 = time.perf_counter()

    # 4. Primary final evaluation (ONLY when reaching planned_total_updates without early collapse stop)
    final_report: dict[str, Any] | None = None
    train_sub_final: dict[str, Any] | None = None
    if global_update >= planned_total_updates and not early_stop_policy_collapse:
        tr_p_fin, _ = predict_b2_decisions(
            model, b2_cfg, train_sub_labels, train_feats, prompt_mode="train", template_idx=0, batch_size=primary_bs
        )
        train_sub_final = summarize_b2_predictions(
            decode_prediction_records(tr_p_fin, train_sub_labels, primary_decoder), train_sub_labels
        )
        final_report = evaluate_b2_full_suite(
            model,
            b2_cfg,
            val_labels,
            val_feats,
            run_dir=run_dir,
            train_sub_task_success=train_sub_final["overall_success"],
            data_integrity_ok=data_integrity_verified,
            baseline_text_logits=baseline_text_logits,
            baseline_frozen_digest=baseline_frozen_digest,
            reference_per_root_maps=reference_per_root_maps,
            updates_executed=updates_executed,
            planned_total_updates=planned_total_updates,
            require_text_preservation=True,
        )
        # Save ckpt_best = primary final checkpoint (no post-hoc best-epoch cherry-picking!)
        model.save_checkpoint(
            run_dir / "ckpt_best",
            extra_meta={
                "global_update": global_update,
                "primary_eval_update": planned_total_updates,
                "val_task_success": final_report["task_metrics"]["overall_success"],
                "gate_decision": final_report["gate_b2_verdict"]["decision"],
            },
        )
        fin_log = {
            "event": "final_eval",
            "step": global_update,
            "effective_epoch": round(consumed_histories / n_h, 4),
            "train_sub_task_success": train_sub_final["overall_success"],
            "val_task_success": final_report["task_metrics"]["overall_success"],
            "val_both_goals_disjoint": final_report["task_metrics"]["both_goals_disjoint_success"],
            "val_adjacent_pair_acc": final_report["task_metrics"]["adjacent_action_pair_acc"],
            "val_regression_head_success": final_report["task_metrics"]["regression_head_success"],
            "val_goal_swap_advantage_pp": final_report["counterfactuals"]["goal_swap"]["goal_swap_advantage_pp"],
            "val_video_specificity_advantage_pp": final_report["counterfactuals"]["video_permutation_specificity"][
                "video_specificity_advantage_pp"
            ],
            "val_batch_parity_argmax_match": final_report["final_batch_parity"]["argmax_match_rate"],
            "gate_b2_decision": final_report["gate_b2_verdict"]["decision"],
            "verdicts": final_report["verdicts"],
        }
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(fin_log) + "\n")

    cost_doc = {
        "variant": model.variant,
        "clip_mode": clip_mode,
        "seed": seed,
        "n_pairs": n_pairs,
        "n_train_histories": n_h,
        "planned_total_updates": planned_total_updates,
        "updates_completed": global_update,
        "updates_executed": updates_executed,
        "consumed_histories": consumed_histories,
        "effective_epochs_completed": round(consumed_histories / n_h, 4),
        "skipped_empty_updates": skipped_empty_updates,
        "train_wall_seconds": round(train_wall_s, 2),
        "stage_seconds": {
            **{k: round(v, 2) for k, v in stage_seconds.items()},
            "final_evaluation_and_checkpoint": round(time.perf_counter() - t_final0, 2),
        },
        **read_peak_gpu_memory_gb(),
        "early_stop_policy_collapse": early_stop_policy_collapse,
        "collapse_probes": {str(k): v for k, v in sorted(collapse_probes.items())},
        "train_sub_final_success": None if train_sub_final is None else train_sub_final["overall_success"],
        "final_val_report": final_report,
    }
    (run_dir / "cost.json").write_text(json.dumps(cost_doc, indent=2), encoding="utf-8")
    return cost_doc
