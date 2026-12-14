"""Unit tests for Gate B1 Week 3: hard-negative sampling, semantic transfer, codes, bootstrap, freeze, and trainer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from embodied_rl.b1.dataset import collect_split, load_b1_config
from embodied_rl.b1.evaluate import (
    choose_action_index_deterministic,
    compute_adjacent_action_pair_accuracy,
    compute_paired_bootstrap,
    evaluate_b1_model_split,
    freeze_b1_selection,
    generate_b1_scorecard_md,
    select_end_review_examples,
    summarize_predictions_records,
    verify_freeze_lock,
    verify_predictions_with_mujoco,
)
from embodied_rl.b1.model import (
    GateB1QwenModel,
    build_arbitrary_action_code_map,
    format_action_question,
    format_cm_offset_phrase,
    format_observation_question,
)
from embodied_rl.b1.train import (
    build_b1_training_examples,
    compute_warmup_cosine_lr_mult,
    select_nested_lateral_records,
)


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "gate_b1.yaml"


def _synthetic_labels(n_pairs: int = 20) -> list[dict]:
    offsets = list(range(-144, 145, 6))
    labels: list[dict] = []
    for i in range(n_pairs):
        rid = f"tr_lat_{i:05d}"
        for sign, var in ((+1, "pos"), (-1, "neg")):
            # Put 3 consecutive winning offsets at distinct indices per direction & goal
            win_u = 34 if sign > 0 else 12
            win_l = 28 if sign > 0 else 18
            su = [j in (win_u, win_u + 1, win_u + 2) for j in range(49)]
            sl = [j in (win_l, win_l + 1, win_l + 2) for j in range(49)]
            labels.append(
                {
                    "root_id": rid,
                    "history_id": f"{rid}_{var}",
                    "split": "train",
                    "pair_kind": "lateral",
                    "variant": var,
                    "shape_name": "id_block",
                    "hidden_state": {"x": 0.0, "y": 0.0, "theta": 0.0, "vx": 0.0, "vy": 0.2 * sign, "omega": 0.0, "damp_rate": 0.5, "shape_name": "id_block"},
                    "obs_labels": {
                        "moving_up": sign > 0,
                        "fast_speed": (i % 2 == 0),
                        "rotating_cw": (None if i % 4 >= 2 else (i % 4 == 0)),
                    },
                    "action_offsets_mm": offsets,
                    "action_success": [su, sl],
                }
            )
    return labels


def test_b1_semantic_transfer_and_arbitrary_code_prompts() -> None:
    """Verify Experiment A (mm->cm semantic transfer) and Experiment B (deterministic shuffled K00..K48 codes)."""
    cfg = load_b1_config(CONFIG_PATH)

    # Experiment A: cm conversion & unseen wording
    assert format_cm_offset_phrase(0) == "zero centimetres sideways (stay centred)"
    assert format_cm_offset_phrase(48) == "4.8 centimetres towards the top"
    assert format_cm_offset_phrase(-30) == "3 centimetres towards the bottom"
    assert format_cm_offset_phrase(10) == "1 centimetre towards the top"

    q_sem_up = format_action_question(cfg, 48, "upper", prompt_mode="semantic_transfer")
    q_sem_lo = format_action_question(cfg, -36, "lower", prompt_mode="semantic_transfer")
    assert "4.8 centimetres towards the top" in q_sem_up
    assert "closest to the top edge" in q_sem_up
    assert "3.6 centimetres towards the bottom" in q_sem_lo
    assert "below the other one" in q_sem_lo
    assert "mm" not in q_sem_up and "upper green zone" not in q_sem_up

    q_obs_sem = format_observation_question(cfg, "direction", semantic_transfer=True)
    assert q_obs_sem != format_observation_question(cfg, "direction", semantic_transfer=False)

    # Experiment B: deterministic shuffled bijection over 49 offsets
    cmap1 = build_arbitrary_action_code_map(cfg)
    cmap2 = build_arbitrary_action_code_map(cfg)
    assert cmap1 == cmap2
    assert len(cmap1) == 49 and len(set(cmap1.values())) == 49
    # Must be shuffled (not monotonic K00..K48)
    sorted_vals = [cmap1[k] for k in sorted(cmap1.keys())]
    assert sorted_vals != [f"K{i:02d}" for i in range(49)]

    q_code = format_action_question(cfg, 48, "upper", prompt_mode="arbitrary_code")
    assert cmap1[48] in q_code and "Z1" in q_code and "48" not in q_code and "upward" not in q_code


def test_b1_hard_negative_sampling_nested_subsets_and_identical_order() -> None:
    """Verify nested pair subsets, 50/50 obs/action balance, ~50% hard 6-12 mm negatives, and identical order across modes."""
    cfg = load_b1_config(CONFIG_PATH)
    labels = _synthetic_labels(n_pairs=40)

    # Nested subset guarantee: 10 ⊂ 25 ⊂ 40
    _, r10 = select_nested_lateral_records(labels, n_pairs=10)
    _, r25 = select_nested_lateral_records(labels, n_pairs=25)
    assert set(r10).issubset(set(r25)) and len(r10) == 10 and len(r25) == 25

    ex_en, st_en = build_b1_training_examples(labels, cfg, seed=101, epoch=0, n_pairs=40, prompt_mode="train")
    ex_cd, st_cd = build_b1_training_examples(labels, cfg, seed=101, epoch=0, n_pairs=40, prompt_mode="arbitrary_code")

    # Exact 50/50 action/obs balance
    assert st_en["n_action_examples"] == st_en["n_obs_examples"]
    assert st_en["n_action_examples"] == 40 * 2 * 2 * 2  # 40 pairs * 2 dirs * 2 goals * 2 samples

    # Hard negatives (6-12 mm) should be ~50% of sampled negatives
    bkts = st_en["neg_bucket_counts"]
    total_neg = bkts["hard_6_12mm"] + bkts["medium_18_48mm"] + bkts["uniform"]
    hard_frac = bkts["hard_6_12mm"] / total_neg
    assert 0.38 <= hard_frac <= 0.62, f"Expected ~50% hard negatives, got {hard_frac:.3f} ({bkts})"

    # Identical (history_id, kind, goal_idx, offset_mm, label) order between English & arbitrary_code!
    sig_en = [(e.history_id, e.kind, e.goal_idx, e.offset_mm, e.label) for e in ex_en]
    sig_cd = [(e.history_id, e.kind, e.goal_idx, e.offset_mm, e.label) for e in ex_cd]
    assert sig_en == sig_cd
    assert st_en["neg_bucket_counts"] == st_cd["neg_bucket_counts"]

    # LR warmup + cosine curve sanity
    assert compute_warmup_cosine_lr_mult(0, 200, 20) < 0.15
    assert compute_warmup_cosine_lr_mult(19, 200, 20) == pytest.approx(1.0)
    assert compute_warmup_cosine_lr_mult(200, 200, 20) == pytest.approx(0.1)


def test_b1_evaluation_adjacent_acc_bootstrap_freeze_and_mujoco_replay(tmp_path: Path) -> None:
    """Verify deterministic tie-break, adjacent 6mm precision, paired bootstrap, freeze-lock tamper guard, and MuJoCo replay."""
    cfg = load_b1_config(CONFIG_PATH)
    offsets = list(range(-144, 145, 6))

    # Tie-break must choose closest to 0 mm (index 24)
    assert choose_action_index_deterministic(np.zeros(49), offsets) == 24

    # Adjacent 6 mm action-pair accuracy
    succ = np.zeros(49, dtype=bool)
    succ[20:23] = True  # boundary pairs: (19,20) and (22,23) -> 2 boundary pairs
    scores = np.zeros(49)
    scores[20:23] = 1.0
    assert compute_adjacent_action_pair_accuracy(scores, succ) == (2, 2)
    scores[19] = 2.0  # beat winner at left boundary
    assert compute_adjacent_action_pair_accuracy(scores, succ) == (1, 2)

    # Analytical paired bootstrap on known roots (1.0 vs 0.5 -> exact +50.0 pp, CI95=[+50, +50])
    roots_a = {f"r{i}": 1.0 for i in range(40)}
    roots_b = {f"r{i}": 0.5 for i in range(40)}
    boot = compute_paired_bootstrap(roots_a, roots_b, n_resamples=2000, seed=42)
    assert boot["diff_pp"] == pytest.approx(50.0)
    assert boot["ci95_low_pp"] == pytest.approx(50.0)
    assert boot["p_diff_gt_zero"] == 1.0

    # Real MuJoCo replay verification + scorecard generation from predictions
    ds_dir = tmp_path / "ds_eval"
    collect_split(cfg, "dev", out_dir=ds_dir, img_size=64, render=False, max_pairs=2, workers=1)
    labels = [
        json.loads(ln)
        for ln in (ds_dir / "splits" / "dev" / "labels.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    lat = [r for r in labels if r["pair_kind"] == "lateral"]
    preds = []
    for r in lat:
        for g_idx, g_name in enumerate(["upper", "lower"]):
            # Oracle-like scores for upper, constant scores for lower
            sv = np.asarray(r["action_success"][g_idx], dtype=np.float64)
            sc = sv * 2.0 if g_idx == 0 else np.zeros(49)
            ci = choose_action_index_deterministic(sc, r["action_offsets_mm"])
            preds.append(
                {
                    "root_id": r["root_id"],
                    "history_id": r["history_id"],
                    "goal_idx": g_idx,
                    "goal_name": g_name,
                    "chosen_idx": ci,
                    "chosen_offset_mm": int(r["action_offsets_mm"][ci]),
                    "chosen_success": bool(r["action_success"][g_idx][ci]),
                    "oracle_success": bool(any(r["action_success"][g_idx])),
                    "scores_49": sc.tolist(),
                }
            )
    replay = verify_predictions_with_mujoco(cfg, preds, lat, max_verify=8)
    assert replay["all_matched"] is True and replay["n_replayed"] == 8

    summ = summarize_predictions_records(preds, lat)
    end_rev = select_end_review_examples(preds, lat, seed=101)
    md = generate_b1_scorecard_md(
        title="Test Scorecard",
        split_name="dev",
        qwen_summary=summ,
        baseline_summary=summ,
        bootstrap=compute_paired_bootstrap(summ["per_root_success"], summ["per_root_success"], n_resamples=500),
        end_review_examples=end_rev,
        out_path=tmp_path / "scorecard.md",
    )
    assert "Adjacent 6 mm Action-Pair Acc" in md and (tmp_path / "scorecard.md").exists()

    # Freeze lock & tamper detection
    run_a = tmp_path / "run_b11"
    (run_a / "ckpt_best").mkdir(parents=True)
    (run_a / "ckpt_best" / "projector.pt").write_bytes(b"weights_v1")
    (run_a / "cost.json").write_text(json.dumps({"variant": "b1.1", "seed": 101, "best_val_task_success": 0.88}), encoding="utf-8")
    sel = freeze_b1_selection(
        tmp_path / "locked",
        cfg,
        qwen_run_dirs=[run_a],
        strongest_cheap_baseline="enhanced_rgb_ridge",
        baseline_val_success=0.81,
    )
    assert sel["selected_qwen_variant"] == "b1.1"
    assert verify_freeze_lock(tmp_path / "locked" / "selection.json", cfg)["selected_qwen_variant"] == "b1.1"

    # Tampering checkpoint after freeze MUST raise ValueError!
    (run_a / "ckpt_best" / "projector.pt").write_bytes(b"tampered_weights")
    with pytest.raises(ValueError, match="SHA-256 tampered"):
        verify_freeze_lock(tmp_path / "locked" / "selection.json", cfg)


def test_b1_torch_unified_101_kv_cache_and_eval_parity(tmp_path: Path) -> None:
    """PyTorch test (runs on Colab): verifies unified 101-question KV-cache suite matches uncached scoring exactly."""
    torch = pytest.importorskip("torch")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tests.test_b1_model import _MockWordTokenizer

    cfg = load_b1_config(CONFIG_PATH)
    tok = _MockWordTokenizer()
    tiny_llm = Qwen2ForCausalLM(
        Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, use_cache=False)
    )
    wrapper = GateB1QwenModel.from_config(cfg, d_vis=16, variant="b1.1", device="cpu", llm_override=tiny_llm, tokenizer_override=tok)

    labels = _synthetic_labels(n_pairs=2)
    rng = np.random.default_rng(9)
    feats = {r["history_id"]: rng.standard_normal((4, 6, 6, 16)).astype(np.float16) for r in labels}

    rep = evaluate_b1_model_split(
        wrapper,
        cfg,
        feats,
        labels,
        split_name="dev",
        prompt_mode="semantic_transfer",
        predictions_path=tmp_path / "preds.jsonl",
        run_kv_parity_check=True,
        n_kv_parity_histories=2,
    )
    assert rep["n_histories_evaluated"] == 4
    kvp = rep["kv_cache_action_parity"]
    assert kvp is not None
    assert kvp["argmax_match_rate"] == 1.0
    assert kvp["success_to_fail_flips"] == 0
    assert kvp["max_logit_diff"] < 1e-4
