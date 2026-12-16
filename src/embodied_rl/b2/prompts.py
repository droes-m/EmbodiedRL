"""Gate B2 config loading and goal-conditioned natural-language prompt formatting (framework-free).

Strict P0.3C separation:
  - `load_b2_config()` loads `configs/gate_b2.yaml` (`experiment_version`) and its referenced
    `dataset_config` (`configs/gate_b1.yaml`), immediately asserting that `compute_dataset_hash(ds_cfg)`
    equals `expected_dataset_hash` (`932a8ea02942`). Any mismatch raises `ValueError` immediately.
  - All B2.1 instructions specify ONLY the natural-language goal zone (never numeric action offsets or goal IDs).
  - Exact sequence contract:
      `[chat_prefix_ids] + [n_visual_tokens] + [chat_suffix_ids (incl. assistant generation prompt)] + [n_motor_tokens]`
    with total length strictly enforced against `max_seq_len`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from embodied_rl.b1.dataset import compute_dataset_hash, load_b1_config
from embodied_rl.b1.model import VIDEO_MARKER, build_chat_prompt_with_marker


def load_b2_config(config_path: Path | str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load `(b2_cfg, ds_cfg)` and strictly verify `expected_dataset_hash` against `dataset_config`."""
    path = Path(config_path)
    b2_cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(b2_cfg, dict):
        raise ValueError(f"Invalid Gate B2 YAML config at {path}")

    ds_cfg_rel = b2_cfg.get("dataset_config")
    if not ds_cfg_rel:
        raise ValueError(f"Gate B2 config {path} missing required 'dataset_config' reference (P0.3C).")
    ds_cfg_path = Path(str(ds_cfg_rel))
    if not ds_cfg_path.is_absolute() and not ds_cfg_path.exists():
        # Resolve relative to repo root (parent of configs/) when invoked from another cwd
        candidate = path.resolve().parent.parent / ds_cfg_path
        if candidate.exists():
            ds_cfg_path = candidate
    ds_cfg = load_b1_config(ds_cfg_path)

    expected_hash = str(b2_cfg.get("expected_dataset_hash") or "").strip()
    if not expected_hash:
        raise ValueError(
            f"Gate B2 config {path} missing required non-empty 'expected_dataset_hash' (P0.3C)."
        )
    actual_hash = compute_dataset_hash(ds_cfg)
    if actual_hash != expected_hash:
        raise ValueError(
            f"Gate B2 dataset_hash mismatch! Expected '{expected_hash}' from {path}, "
            f"got '{actual_hash}' from {ds_cfg_path}. Refusing to proceed."
        )
    return b2_cfg, ds_cfg


def list_paraphrase_conditions(b2_cfg: dict[str, Any]) -> list[str]:
    """Return deterministic ordered list of unseen symmetric A1 paraphrase condition names."""
    conds = b2_cfg.get("prompts", {}).get("paraphrase_conditions", {})
    return sorted(str(k) for k in conds.keys())


def list_compositional_conditions(b2_cfg: dict[str, Any]) -> list[str]:
    """Return deterministic ordered list of compositional (order x ordinal) condition names (eval-only)."""
    conds = b2_cfg.get("prompts", {}).get("compositional_conditions", {}) or {}
    return sorted(str(k) for k in conds.keys())


def format_b2_goal_instruction(
    b2_cfg: dict[str, Any],
    goal_name: str,
    *,
    prompt_mode: str = "train",
    template_idx: int = 0,
) -> str:
    """Format a goal-only natural-language instruction (no action offset or numeric goal ID)."""
    pcfg = b2_cfg["prompts"]
    gname = str(goal_name)

    if prompt_mode == "train":
        templates = pcfg["goal_train"]
        zones = pcfg["zone_phrases_train"]
        if gname not in zones:
            raise ValueError(f"Unknown goal_name '{gname}'; expected one of {list(zones.keys())}")
        tmpl = str(templates[int(template_idx) % len(templates)])
        return tmpl.format(zone_phrase=str(zones[gname]))

    paraphrase_conds = pcfg.get("paraphrase_conditions", {})
    if prompt_mode in paraphrase_conds:
        cond = paraphrase_conds[prompt_mode]
        zones = cond["zones"]
        if gname not in zones:
            raise ValueError(f"Unknown goal_name '{gname}' in '{prompt_mode}'; expected one of {list(zones.keys())}")
        return str(cond["template"]).format(zone_phrase=str(zones[gname]))

    comp_conds = pcfg.get("compositional_conditions", {}) or {}
    if prompt_mode in comp_conds:
        # Compositional eval-only prompt: the goal is determined by BOTH the listed zone order and the ordinal
        # ("first"/"second"), so a single spatial/code keyword is no longer sufficient to identify the goal.
        cc = comp_conds[prompt_mode]
        order = [str(x) for x in cc["order"]]
        if gname not in order or len(order) != 2:
            raise ValueError(f"Unknown goal_name '{gname}' in '{prompt_mode}'; order={order}")
        zone_words = cc["zone_words"]
        ordinals = cc["ordinals"]
        ordinal = str(ordinals["first"] if order[0] == gname else ordinals["second"])
        return str(cc["template"]).format(
            zone_a=str(zone_words[order[0]]),
            zone_b=str(zone_words[order[1]]),
            ordinal=ordinal,
        )

    if prompt_mode == "goal_code":
        ccfg = pcfg["goal_code"]
        zones = ccfg["zones"]
        if gname not in zones:
            raise ValueError(f"Unknown goal_name '{gname}' in 'goal_code'; expected one of {list(zones.keys())}")
        return str(ccfg["template"]).format(zone_phrase=str(zones[gname]))

    raise ValueError(
        f"Unsupported B2 prompt_mode '{prompt_mode}'. Expected 'train', 'goal_code', "
        f"or one of {sorted(paraphrase_conds.keys()) + sorted(comp_conds.keys())}."
    )


def split_b2_prompt_around_video_marker(
    tokenizer: Any,
    instruction: str,
    *,
    n_visual_tokens: int = 144,
    n_motor_tokens: int = 1,
    max_seq_len: int = 256,
) -> tuple[list[int], list[int], int]:
    """Tokenize `[VIDEO_MARKER + instruction]` around `VIDEO_MARKER` and account for appended motor tokens.

    Explicit placement contract:
      1. `prefix_ids` = tokens before `VIDEO_MARKER` in Qwen's chat template (`enable_thinking=False`).
      2. `n_visual_tokens` projected V-JEPA embeddings are inserted at `VIDEO_MARKER`.
      3. `suffix_ids` = instruction tokens + chat assistant generation prompt tokens.
      4. `n_motor_tokens` (`ACTION_QUERY` in B2.1) are appended immediately AFTER `suffix_ids`, so the
         motor query sits at exact index `query_pos = len(prefix_ids) + n_visual_tokens + len(suffix_ids) + n_motor_tokens - 1`.

    Returns `(prefix_ids, suffix_ids, total_len)` and raises `ValueError` if `total_len > max_seq_len`.
    """
    rendered = build_chat_prompt_with_marker(tokenizer, instruction)
    if VIDEO_MARKER not in rendered:
        raise ValueError(f"VIDEO_MARKER '{VIDEO_MARKER}' disappeared during chat template formatting.")
    prefix_text, suffix_text = rendered.split(VIDEO_MARKER, 1)
    prefix_ids = [int(x) for x in tokenizer.encode(prefix_text, add_special_tokens=False)]
    suffix_ids = [int(x) for x in tokenizer.encode(suffix_text, add_special_tokens=False)]
    total_len = len(prefix_ids) + int(n_visual_tokens) + len(suffix_ids) + int(n_motor_tokens)
    if total_len > int(max_seq_len):
        raise ValueError(
            f"Gate B2 prompt sequence too long: {total_len} > max_seq_len={max_seq_len} "
            f"(prefix={len(prefix_ids)}, vis={n_visual_tokens}, suffix={len(suffix_ids)}, motor={n_motor_tokens})"
        )
    return prefix_ids, suffix_ids, total_len


def inspect_paraphrase_token_lengths(
    b2_cfg: dict[str, Any],
    tokenizer: Any,
    *,
    n_visual_tokens: int = 144,
    n_motor_tokens: int = 1,
    max_seq_len: int = 256,
) -> dict[str, Any]:
    """Measure and report exact Qwen token lengths for upper vs lower across A0 and A1a/A1b/A1c."""
    report: dict[str, Any] = {}
    for tmpl_idx in range(len(b2_cfg["prompts"]["goal_train"])):
        key = f"A0_train_t{tmpl_idx}"
        entry: dict[str, Any] = {}
        for gname in ("upper", "lower"):
            text = format_b2_goal_instruction(b2_cfg, gname, prompt_mode="train", template_idx=tmpl_idx)
            p_ids, s_ids, tot = split_b2_prompt_around_video_marker(
                tokenizer,
                text,
                n_visual_tokens=n_visual_tokens,
                n_motor_tokens=n_motor_tokens,
                max_seq_len=max_seq_len,
            )
            entry[gname] = {
                "text": text,
                "prefix_len": len(p_ids),
                "suffix_len": len(s_ids),
                "total_len": tot,
            }
        entry["upper_minus_lower_tokens"] = entry["upper"]["total_len"] - entry["lower"]["total_len"]
        report[key] = entry

    for cname in list_paraphrase_conditions(b2_cfg):
        entry = {}
        for gname in ("upper", "lower"):
            text = format_b2_goal_instruction(b2_cfg, gname, prompt_mode=cname)
            p_ids, s_ids, tot = split_b2_prompt_around_video_marker(
                tokenizer,
                text,
                n_visual_tokens=n_visual_tokens,
                n_motor_tokens=n_motor_tokens,
                max_seq_len=max_seq_len,
            )
            entry[gname] = {
                "text": text,
                "prefix_len": len(p_ids),
                "suffix_len": len(s_ids),
                "total_len": tot,
            }
        entry["upper_minus_lower_tokens"] = entry["upper"]["total_len"] - entry["lower"]["total_len"]
        report[cname] = entry

    for cname in list_compositional_conditions(b2_cfg):
        entry = {}
        for gname in ("upper", "lower"):
            text = format_b2_goal_instruction(b2_cfg, gname, prompt_mode=cname)
            p_ids, s_ids, tot = split_b2_prompt_around_video_marker(
                tokenizer,
                text,
                n_visual_tokens=n_visual_tokens,
                n_motor_tokens=n_motor_tokens,
                max_seq_len=max_seq_len,
            )
            entry[gname] = {
                "text": text,
                "prefix_len": len(p_ids),
                "suffix_len": len(s_ids),
                "total_len": tot,
            }
        entry["upper_minus_lower_tokens"] = entry["upper"]["total_len"] - entry["lower"]["total_len"]
        report[cname] = entry
    return report
