"""B3.4 with Qwen3.5: the policy on a tiny random Qwen3.5, the small overfit set, and the job.

The tiny model has the layer types, vision and token ids of Qwen3.5-4B, with a few small layers. Its processor is the
real one, so these tests need it in the Hugging Face cache and are skipped elsewhere.
"""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from embodied_rl.b3.qwen35_policy import NAMED_KINDS, SWAPPED_NAME, naming_targets  # noqa: E402
from embodied_rl.b3.qwen35_train import overfit_update  # noqa: E402

RUN_CFG = yaml.safe_load((ROOT / "configs/gate_b3_4_start.yaml").read_text(encoding="utf-8"))


def _processor():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoProcessor.from_pretrained(
            RUN_CFG["model"]["llm_id"], revision=RUN_CFG["model"]["revision"], local_files_only=True
        )
    except OSError:
        pytest.skip("The processor of Qwen3.5-4B is not in the Hugging Face cache.")


@pytest.fixture(scope="module")
def tiny():
    """A random Qwen3.5 with 3 linear and 1 full attention layer, in float32, and the real processor."""
    import torch
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    processor = _processor()
    config = Qwen3_5Config(
        text_config={
            "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4, "full_attention_interval": 4,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"], "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": 64, "linear_num_key_heads": 1, "linear_num_value_heads": 2,
            "linear_key_head_dim": 16, "linear_value_head_dim": 16, "vocab_size": 248320, "tie_word_embeddings": True,
            "rope_parameters": {"mrope_interleaved": True, "mrope_section": [3, 3, 2], "rope_type": "default",
                                "rope_theta": 10000000, "partial_rotary_factor": 0.25},
        },
        vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 64},
        image_token_id=248056, video_token_id=248057, vision_start_token_id=248053, vision_end_token_id=248054,
        tie_word_embeddings=True,
    )  # fmt: skip
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(config).float().eval().requires_grad_(False)
    return model, processor


def _policy(tiny, seed: int = 1):
    from embodied_rl.b3.qwen35_policy import Qwen35MotorPolicy

    model, processor = tiny
    spec = {**RUN_CFG["policy"], "motor_latent_dim": 16, "lora": {"layers": [2, 3], "r": 4, "alpha": 8}}
    return Qwen35MotorPolicy(model, processor, spec, seed=seed)


def _remove_lora(policy) -> None:
    """The fixture model is shared: put the original projections back."""
    for name, module in policy.lora.items():
        _, index, block, projection = name.split(".")
        setattr(getattr(policy.model.model.language_model.layers[int(index)], block), projection, module.base_layer)


def _clips(count: int):
    rng = np.random.default_rng(3)
    return [rng.integers(0, 256, (8, 384, 384, 3), dtype=np.uint8) for _ in range(count)]


INSTRUCTIONS = [
    "Push the orange block into the zone directly above the green one.",
    "Push the orange block into the bottom zone.",
    "Push the orange block into the purple zone.",
]


def test_the_name_is_the_b3_3_readout_of_the_untouched_model(tiny) -> None:
    """Cached visual tokens and the motor token must not change what the model says at the end of the question."""
    import torch

    from embodied_rl.b3.qwen35 import Prompt, _chat_text, video_arguments

    policy = _policy(tiny)
    try:
        clips = _clips(2)
        output = policy.forward(policy.encode_clips(clips), INSTRUCTIONS[:2])
        for i, clip in enumerate(clips):
            text = _chat_text(policy.processor, Prompt(policy.spec["prompt"].format(instruction=INSTRUCTIONS[i]), "clip"))
            inputs = policy.processor(text=[text], return_tensors="pt", **video_arguments([clip], policy.spec["shown_fps"]))
            with torch.no_grad():
                log_probs = policy.model(**inputs).logits[0, -1].float().log_softmax(dim=-1)
            wanted = torch.stack([log_probs[group].logsumexp(dim=-1) for group in policy.word_tokens])
            assert torch.allclose(output.name_log_probs[i].detach(), wanted, atol=1e-4)
    finally:
        _remove_lora(policy)


def test_padding_after_the_motor_token_changes_nothing(tiny) -> None:
    import torch

    policy = _policy(tiny)
    try:
        for module in policy.lora.values():  # A trained LoRA, so that it takes part.
            torch.nn.init.normal_(module.lora_B, std=0.1)
        videos = policy.encode_clips(_clips(3))
        lengths = {len(policy._tokens(text)["input_ids"]) for text in INSTRUCTIONS}
        assert len(lengths) > 1  # The batch needs padding.
        with torch.no_grad():
            together = policy.forward(videos, INSTRUCTIONS)
            for i, text in enumerate(INSTRUCTIONS):
                alone = policy.forward(videos[i : i + 1], [text])
                assert torch.allclose(together.offset_norm[i], alone.offset_norm[0], atol=1e-5)
                assert torch.allclose(together.logits[i], alone.logits[0], atol=1e-4)
                assert torch.allclose(together.name_log_probs[i], alone.name_log_probs[0], atol=1e-4)
    finally:
        _remove_lora(policy)


def test_without_its_lora_the_policy_names_like_the_original_model(tiny) -> None:
    import torch

    policy = _policy(tiny)
    try:
        videos = policy.encode_clips(_clips(1))
        with torch.no_grad():
            before = policy.forward(videos, INSTRUCTIONS[:1]).name_log_probs
            for module in policy.lora.values():
                torch.nn.init.normal_(module.lora_B, std=0.1)
            changed = policy.forward(videos, INSTRUCTIONS[:1]).name_log_probs
            switched_off = policy.forward(videos, INSTRUCTIONS[:1], adapter_enabled=False).name_log_probs
        assert not torch.allclose(before, changed)
        assert torch.equal(before, switched_off)
        assert all(module.adapter_enabled for module in policy.lora.values())
    finally:
        _remove_lora(policy)


def test_an_update_trains_the_motor_parts_and_leaves_qwen_alone(tiny) -> None:
    import torch

    from embodied_rl.b3.qwen35_train import build_optimizer, run_update
    from embodied_rl.b3.train import Decision

    policy = _policy(tiny)
    try:
        videos = dict(zip("abc", policy.encode_clips(_clips(3)), strict=True))
        decisions = [
            Decision(
                history_id=clip, root_id="s", variant_dir="down", goal_idx=answer, goal_name="", template_idx=0,
                instruction=text, action_offsets_mm=tuple(range(-72, 75, 3)),
                action_success=tuple(i == 10 + answer for i in range(49)), is_solvable=True,
                offset_target_mm=-40.0 + 30 * answer, kind=kind,
            )
            for clip, text, answer, kind in zip("abc", INSTRUCTIONS, (2, 0, 1), ("relation", "place", "color"), strict=True)
        ]  # fmt: skip
        training = {**RUN_CFG["training"], "micro_batch": 2, "lr_motor_lora": 1e-2}
        optimizer, scheduler = build_optimizer(policy, training)
        text_before = policy.text_logits()
        lora_before = [p.detach().clone() for p in policy.lora_parameters()]
        policy.train_mode()
        stats = run_update(policy, decisions, videos, training, optimizer, scheduler, offset_scale_mm=144.0)
        assert np.isfinite(list(stats.values())).all() and stats["loss_naming"] > 0
        assert any(not torch.equal(a, b) for a, b in zip(lora_before, policy.lora_parameters(), strict=True))
        assert policy.frozen_weights_unchanged()
        assert torch.equal(policy.text_logits(), text_before)
    finally:
        _remove_lora(policy)


def test_the_overfit_set_is_the_registered_one_and_perfect_pushes_pass(tmp_path: Path) -> None:
    """Needs the B3 dataset on this machine."""
    from embodied_rl.b3.qwen35_train import load_overfit_set, make_decisions, overfit_scores
    from embodied_rl.b3.scores import regression_target_mm

    try:
        cfg, scenes, items, _ = load_overfit_set(RUN_CFG)
    except FileNotFoundError:
        pytest.skip("The B3 dataset is not on this machine.")
    # Training scenes leave out the held-out relations, so three of these clips have fewer relation questions.
    assert len(scenes) == 8 and len(items) == 152 and len({item.history_id for item in items}) == 16
    decisions = make_decisions(cfg, items)
    assert all(d.instruction.startswith("Push the orange block") for d in decisions)
    perfect = np.array([regression_target_mm(cfg, item.scene, item.motion, item.question["answer"]) for item in items])
    names = np.full((len(items), 3), -5.0)
    names[np.arange(len(items)), [item.question["answer"] for item in items]] = 0.0
    scores = overfit_scores(cfg, items, {"offsets": perfect, "class_pushes": perfect, "name_log_probs": names})
    assert scores["success"] == 1.0 and scores["full_clips"] == 1.0 and scores["naming"] == 1.0
    assert all(pair["same_push"] == 0.0 and pair["median_offset_gap_mm"] > 0 for pair in scores["zone_separation"].values())
    assert scores["name_and_push"]["name_right_push_right"] == sum(item.question["kind"] != "place" for item in items)
    assert [scene["scene_id"] for scene in scenes] == RUN_CFG["overfit"]["scenes"]
    overfit = importlib.import_module("b3_4_overfit")
    assert overfit.below_limits(scores, RUN_CFG["overfit"]["limits"]) == []
    worse = {**scores, "success_per_zone": {**scores["success_per_zone"], "bottom": 0.5}}
    assert overfit.below_limits(worse, RUN_CFG["overfit"]["limits"]) == ["success_bottom"]


def test_every_block_of_the_stream_uses_each_decision_once() -> None:
    decisions = list(range(152))  # The overfit set: some clips lack a held-out relation.
    stream = [d for number in range(1, 20) for d in overfit_update(decisions, number, 16, 101)]
    assert sorted(stream[:152]) == decisions and sorted(stream[152:304]) == decisions
    assert stream[:152] != stream[152:304]
    assert overfit_update(decisions, 3, 16, 101) == overfit_update(decisions, 3, 16, 101)


def test_naming_skips_place_questions_and_the_swapped_words_keep_no_meaning() -> None:
    named, targets = naming_targets(["color", "place", "relation"], [0, 1, 2], "correct")
    assert named == [True, False, True] and targets == [0, 1, 2] and set(NAMED_KINDS) == {"color", "relation"}
    _, swapped = naming_targets(["color"] * 3, [0, 1, 2], "swapped")
    assert all(SWAPPED_NAME[a] == b != a for a, b in zip([0, 1, 2], swapped, strict=True))
    assert sorted(swapped) == [0, 1, 2]


def test_the_b3_4_job_checks_the_kernels_before_the_overfit_and_installs_no_hub_kernels(tmp_path: Path, monkeypatch) -> None:
    from test_b3_qwen35 import _run_fake_job

    code, ran, result = _run_fake_job(tmp_path, monkeypatch, RUN_CFG, None)
    assert ran == ["install transformers==5.27.0", "install fla-core==0.6.1", "tests", "b3_4_kernels", "b3_4_overfit"]
    assert (code, result["run_status"], result["missing_files"]) == (0, "COMPLETED", [])
    assert not any("kernels==" in package for package in RUN_CFG["extra_packages"])


def test_the_overfit_does_not_start_when_the_kernel_check_fails(tmp_path: Path, monkeypatch) -> None:
    from test_b3_qwen35 import _run_fake_job

    code, ran, result = _run_fake_job(tmp_path, monkeypatch, RUN_CFG, "b3_4_kernels")
    assert ran == ["install transformers==5.27.0", "install fla-core==0.6.1", "tests", "b3_4_kernels"]
    assert code == 1 and result["stages"]["b3_4_overfit"]["skipped"]
    assert any("b3_4_overfit: not started" in error for error in result["errors"])


def test_the_diagnostic_phrasings_are_those_of_b3_3b() -> None:
    b3_3b = yaml.safe_load((ROOT / "configs/gate_b3_3b.yaml").read_text(encoding="utf-8"))["questions"]
    spec = RUN_CFG["overfit"]["diagnostic_phrasings"]
    assert spec["suffix"] == b3_3b["suffix"]
    for phrasing in ("direct", "target"):
        assert spec[phrasing] == b3_3b[phrasing], phrasing
    # The trained question is P0 of B3.3b: the same sentence around the robot instruction.
    assert RUN_CFG["policy"]["prompt"] == b3_3b["instruction"]["relation"] + b3_3b["suffix"]


def test_another_phrasing_only_changes_the_question(tiny) -> None:
    policy = _policy(tiny)
    try:
        text = "Three coloured zones lie above each other. Which zone is directly below the red one: bottom, middle or top? Answer with one word."
        assert text in policy.prompt_text(text, "{instruction}") and RUN_CFG["policy"]["prompt"][:20] not in policy.prompt_text(text, "{instruction}")
        trained, other = policy._tokens(INSTRUCTIONS[0]), policy._tokens(text, "{instruction}")
        assert int(other["input_ids"][-1]) == policy.query_id and len(other["input_ids"]) != len(trained["input_ids"])
        assert policy._tokens(INSTRUCTIONS[0]) is trained  # The cache keeps both apart.
    finally:
        _remove_lora(policy)


# --- B3.4-1 exploratory overfit (Astra, 17 December 2026) -----------------------------------------------------------

OVERFIT = yaml.safe_load((ROOT / "configs/gate_b3_4_overfit.yaml").read_text(encoding="utf-8"))


def test_the_exploratory_overfit_runs_alone_one_question_at_a_time(tmp_path: Path, monkeypatch) -> None:
    from test_b3_qwen35 import _run_fake_job

    code, ran, result = _run_fake_job(tmp_path, monkeypatch, OVERFIT, None)
    assert ran == ["install transformers==5.27.0", "install fla-core==0.6.1", "tests", "b3_4_overfit"]
    assert (code, result["run_status"], result["missing_files"]) == (0, "COMPLETED", [])
    assert OVERFIT["training"]["micro_batch"] == 1 and OVERFIT["overfit"]["eval_batch_size"] == 1
    assert "BLOCKED" in OVERFIT["review_decision"]


def test_the_exploratory_overfit_changes_nothing_else_of_b3_4() -> None:
    changed = {("training", "micro_batch"), ("overfit", "eval_batch_size"), ("overfit", "micro_batch_from_kernel_check")}
    for section in ("model", "policy", "training", "overfit", "kernel_check"):
        for key, value in RUN_CFG[section].items():
            if (section, key) not in changed:
                assert OVERFIT[section][key] == value, (section, key)
    assert OVERFIT["overfit"]["limits"] == RUN_CFG["overfit"]["limits"]


def test_an_old_kernel_report_never_sets_the_microbatch_of_the_exploratory_overfit(tmp_path: Path) -> None:
    import json

    overfit = importlib.import_module("b3_4_overfit")
    (tmp_path / "b3_4_kernels.json").write_text(json.dumps({"fla": {"speed": {"micro_batch": 4}}}), encoding="utf-8")
    assert overfit.chosen_micro_batch(OVERFIT, tmp_path) == 1
    assert overfit.chosen_micro_batch(RUN_CFG, tmp_path) == 4


def test_the_overfit_still_waits_for_the_kernel_check_when_both_are_in_one_job(tmp_path: Path, monkeypatch) -> None:
    from test_b3_qwen35 import _run_fake_job

    _, ran, result = _run_fake_job(tmp_path, monkeypatch, RUN_CFG, "b3_4_kernels")
    assert "b3_4_overfit" not in ran and result["stages"]["b3_4_overfit"]["skipped"]


# --- B3.4-0 diagnosis ------------------------------------------------------------------------------------------------

DIAGNOSE = yaml.safe_load((ROOT / "configs/gate_b3_4_diagnose.yaml").read_text(encoding="utf-8"))


def test_the_diagnosis_job_runs_only_the_diagnosis_with_the_settings_of_b3_4(tmp_path: Path, monkeypatch) -> None:
    from test_b3_qwen35 import _run_fake_job

    code, ran, result = _run_fake_job(tmp_path, monkeypatch, DIAGNOSE, None)
    assert ran == ["install transformers==5.27.0", "install fla-core==0.6.1", "tests", "b3_4_diagnose"]
    assert (code, result["run_status"], result["missing_files"]) == (0, "COMPLETED", [])
    for key in ("model", "policy", "training", "kernel_check", "extra_packages", "expected_labels_sha256"):
        assert DIAGNOSE[key] == RUN_CFG[key], key
    added_after_the_diagnosis = ("reserve_seconds", "diagnostic_phrasings", "micro_batch_from_kernel_check")  # Overfit only.
    assert {k: v for k, v in RUN_CFG["overfit"].items() if k not in added_after_the_diagnosis} == {
        k: v for k, v in DIAGNOSE["overfit"].items() if k not in added_after_the_diagnosis
    }


def _diagnosis(**changes: dict) -> tuple[dict, dict]:
    """Reports and raw results of two variants that agree; `changes[variant]` overrides parts of a report."""
    import torch

    def raw() -> dict:
        result = _kernel_result()
        alone = {key: torch.cat([result[key]] * 4) for key in ("logits", "offset_mm", "name_log_probs")}
        step = {size: {part: torch.ones(3, dtype=torch.float64) for part in ("motor_token", "motor_rest", "lora")} for size in ("1", "4")}
        return {"mixed": {"alone": alone, "single_losses": [result["losses"]] * 4, "single_gradients": [result["gradients"]] * 4}, "step": step}

    def report(name: str) -> dict:
        groups = {g: {"cancellation_ratio": 1.0, "relative_error": 0.0} for g in ("motor_token", "motor_rest", "lora")}
        batch = {"outputs": {"within_tolerance": True}, "gradients": {"within_tolerance": True, "groups": groups}}
        found = {
            "trainable_digest": "w", "saved_trainable_digest": "w", "video_digest": "v", "linear_attention_fallback": False,
            "padded": [{"within_tolerance": True}] * 4, "mixed": batch, "same_length": batch, "step_micro_batch_4_against_1": {},
        }  # fmt: skip
        return {**found, **changes.get(name, {})}

    return {name: report(name) for name in ("fla", "torch")}, {name: raw() for name in ("fla", "torch")}


def _cancelled(error: float) -> dict:
    groups = {g: {"cancellation_ratio": 0.1, "relative_error": error} for g in ("motor_token", "motor_rest", "lora")}
    return {"outputs": {"within_tolerance": True}, "gradients": {"within_tolerance": error <= 0.1, "groups": groups}}


@pytest.mark.parametrize(
    ("changes", "verdict"),
    [
        ({}, "micro_batch_4"),
        ({"fla": {"mixed": {"outputs": {"within_tolerance": True}, "gradients": {"within_tolerance": False, "groups": _cancelled(0.3)["gradients"]["groups"]}}}}, "micro_batch_1"),
        ({"fla": {"mixed": _cancelled(0.08)}, "torch": {"mixed": _cancelled(0.05)}}, "micro_batch_4"),
        ({"fla": {"mixed": _cancelled(0.08)}, "torch": {"mixed": _cancelled(0.01)}}, "micro_batch_1"),
        ({"fla": {"padded": [{"within_tolerance": False}]}, "torch": {"padded": [{"within_tolerance": False}]}}, "micro_batch_1"),
        ({"fla": {"padded": [{"within_tolerance": False}]}}, "blocked"),
        ({"torch": {"trainable_digest": "other"}}, "blocked"),
        ({"fla": {"linear_attention_fallback": True}}, "blocked"),
    ],
)  # fmt: skip
def test_the_diagnosis_follows_the_registered_rule(changes: dict, verdict: str) -> None:
    diagnose = importlib.import_module("b3_4_diagnose")
    reports, raw = _diagnosis(**changes)
    assert diagnose.summarise(reports, raw, DIAGNOSE, {})["verdict"] == verdict


def test_the_diagnosis_is_blocked_when_fla_differs_one_question_at_a_time() -> None:
    import torch

    diagnose = importlib.import_module("b3_4_diagnose")
    reports, raw = _diagnosis()
    raw["fla"]["mixed"]["alone"]["offset_mm"] = raw["fla"]["mixed"]["alone"]["offset_mm"] + torch.tensor([0.0, 0.0, 5.0, 0.0])
    summary = diagnose.summarise(reports, raw, DIAGNOSE, {})
    assert summary["verdict"] == "blocked" and "fla differs from torch one question at a time." in summary["reasons"]
    assert diagnose.summarise({"fla": reports["fla"]}, raw, DIAGNOSE, {"torch": "exit code 1"})["verdict"] == "blocked"


# --- B3.3b ----------------------------------------------------------------------------------------------------------

B3_3B = yaml.safe_load((ROOT / "configs/gate_b3_3b.yaml").read_text(encoding="utf-8"))


def test_b3_3b_asks_about_scenes_200_to_299_and_keeps_everything_else_of_b3_3() -> None:
    from embodied_rl.b3.qwen35 import question_items

    v2 = yaml.safe_load((ROOT / "configs/gate_b3_qwen35_v2.yaml").read_text(encoding="utf-8"))
    scenes = [
        {"scene_id": f"val_relation_{n:05d}", "kind": "relation", "arrangements": [
            {"history_ids": {"down": f"{n}_down", "up": f"{n}_up"}, "questions": [{"kind": "color", "color": "red", "answer": 0}]}
        ]}
        for n in range(400)
    ]  # fmt: skip
    chosen = {item.scene["scene_id"] for item in question_items(B3_3B, scenes)}
    assert chosen == {f"val_relation_{n:05d}" for n in range(200, 300)}
    assert not chosen & {item.scene["scene_id"] for item in question_items(v2, scenes)}
    for key in ("suffix", "instruction", "direct", "min_pairs_right", "min_same_clip_right", "n_bootstrap", "batch_size"):
        assert B3_3B["questions"][key] == v2["questions"][key]
    assert B3_3B["model"] == {key: v2["model"][key] for key in B3_3B["model"]}
    assert B3_3B["questions"]["primary_phrasing"] == B3_3B["questions"]["phrasings"][0] == "scene_instruction"


def test_the_four_phrasings_say_the_same_question() -> None:
    from embodied_rl.b3.qwen35 import question_text

    cfg = yaml.safe_load((ROOT / "configs/gate_b3.yaml").read_text(encoding="utf-8"))
    relation = {"kind": "relation", "direction": "above", "color": "green", "answer": 2, "held_out": False}
    texts = {p: question_text(B3_3B, cfg, relation, p) for p in B3_3B["questions"]["phrasings"]}
    assert texts["target"] == "The target is the zone directly above the green one. Which zone is the target: bottom, middle or top? Answer with one word."
    assert texts["scene_instruction"] == "Three coloured zones lie above each other. " + texts["instruction"]
    assert all("above the green" in text and text.endswith("Answer with one word.") for text in texts.values())


def test_the_b3_3b_job_asks_the_four_phrasings_with_flash_linear_attention(tmp_path: Path, monkeypatch) -> None:
    from test_b3_qwen35 import _run_fake_job

    import colab_b3_qwen35_job as job

    code, ran, result = _run_fake_job(tmp_path, monkeypatch, B3_3B, None)
    assert ran == ["install transformers==5.27.0", "install fla-core==0.6.1", "tests", "questions"]
    assert (code, result["run_status"], result["missing_files"]) == (0, "COMPLETED", [])
    wanted = {f"answers_{p}.jsonl" for p in B3_3B["questions"]["phrasings"]}
    assert wanted <= set(job.COMMANDS["prompts"].files)


# --- B3.4-0: the checks must fail when something is wrong (Astra's negative tests) ----------------------------------


def _kernel_result(scale: float = 1.0, reverse_logits: bool = False, offset_shift: float = 0.0) -> dict:
    import torch

    torch.manual_seed(0)
    logits = torch.randn(1, 49)
    return {
        "logits": -logits if reverse_logits else logits,
        "offset_mm": torch.tensor([10.0 + offset_shift]),
        "name_log_probs": torch.log(torch.tensor([[0.2, 0.5, 0.3]])),
        "losses": {"motor": 3.0, "action": 2.5, "offset": 1.0, "naming": 1.2},
        "gradients": {
            "motor_token.0": torch.ones(4) * scale, "motor_rest.0": torch.ones(4, 4) * scale,
            "lora.0": torch.arange(6.0) * scale, "lora.1": torch.zeros(3),
        },  # fmt: skip
    }


def _kernels():
    return importlib.import_module("b3_4_kernels")


def _compare(reference: dict, other: dict) -> dict:
    return _kernels().compare(reference, other, RUN_CFG["kernel_check"]["tolerances"], RUN_CFG["training"]["naming_weight"])


def test_the_kernel_comparison_accepts_the_same_result() -> None:
    assert all(_compare(_kernel_result(), _kernel_result())["within_tolerance"].values())


@pytest.mark.parametrize(
    ("change", "failing"),
    [({"scale": 100.0}, "gradients"), ({"reverse_logits": True}, "outputs"), ({"offset_shift": 3.5}, "outputs")],
)
def test_the_kernel_comparison_rejects_larger_gradients_reversed_logits_and_other_pushes(change: dict, failing: str) -> None:
    assert not _compare(_kernel_result(), _kernel_result(**change))["within_tolerance"][failing]


def test_bf16_noise_of_the_first_l4_run_is_accepted() -> None:
    """B3.4-0 of 17 December: 1.43 mm, 0.105 in log probability, naming loss 0.172 against 0.153."""
    import torch

    other = _kernel_result(offset_shift=1.43)
    other["name_log_probs"] = other["name_log_probs"] + torch.tensor([[0.0, 0.0, 0.105]])
    other["losses"] = {**other["losses"], "naming": 1.2 - 0.019}
    assert all(_compare(_kernel_result(), other)["within_tolerance"].values())


def test_a_missing_gradient_or_another_loss_part_is_rejected() -> None:
    import torch

    other = _kernel_result()
    other["gradients"]["lora.1"] = None
    assert not _compare(_kernel_result(), other)["within_tolerance"]["gradients"]
    other = _kernel_result()
    other["losses"]["naming"] = 1.3
    assert not _compare(_kernel_result(), other)["within_tolerance"]["losses"]
    other = _kernel_result()
    other["gradients"]["motor_rest.0"] = torch.full((4, 4), float("nan"))
    assert _compare(_kernel_result(), other)["gradients"]["not_finite"] == ["motor_rest.0"]


def test_cancelling_gradients_may_drift_in_ratio_but_not_in_error() -> None:
    """Two single gradients that almost cancel: a small absolute error changes the ratio, not E."""
    import torch

    tolerances = RUN_CFG["kernel_check"]["tolerances"]

    def gradients(token: float, rest: float = 1.0) -> dict:
        return {"motor_token.0": torch.tensor([token, 0.0]), "motor_rest.0": torch.full((2,), rest), "lora.0": torch.full((2,), rest)}

    singles = [gradients(1.0), gradients(-0.95)]  # The motor token: R = 0.05 / 1.95.
    nearby = _kernels().cancellation(gradients(0.02, rest=2.0), singles, tolerances)  # ratio 0.4, E = 0.03 / 1.95
    assert nearby["groups"]["motor_token"]["cancellation_ratio"] < 0.2
    assert nearby["groups"]["motor_token"]["norm_ratio"] < 0.9 and nearby["within_tolerance"]
    far = _kernels().cancellation(gradients(-0.4, rest=2.0), singles, tolerances)  # E = 0.45 / 1.95
    assert not far["within_tolerance"]
    larger_rest = _kernels().cancellation(gradients(0.05, rest=2.5), singles, tolerances)  # no cancellation: ratio 1.25
    assert not larger_rest["groups"]["lora"]["ok"] and larger_rest["groups"]["motor_token"]["ok"]


def test_b3_4_1_may_only_start_after_a_clean_kernel_check() -> None:
    good = {
        "errors": {},
        "fla": {"linear_attention_fallback": False, "padding": {"within_tolerance": True},
                "padding_after_updates": {"within_tolerance": True}, "speed": {"micro_batch": 4, "all_finite": True}},
        "torch": {"padding": {"within_tolerance": True}},
        "fla_against_torch": {"within_tolerance": {"outputs": True, "losses": True, "gradients": True}},
    }  # fmt: skip
    decide = _kernels().decide
    assert decide(good, RUN_CFG) == []
    for change in (
        {"errors": {"torch": "exit code 1"}},
        {"fla": {**good["fla"], "linear_attention_fallback": True}},
        {"fla": {**good["fla"], "padding_after_updates": {"within_tolerance": False}}},
        {"fla": {**good["fla"], "speed": {"micro_batch": None}}},
        {"fla": {**good["fla"], "speed": {"micro_batch": 2, "all_finite": False}}},
        {"fla_against_torch": {"within_tolerance": {"outputs": True, "losses": True, "gradients": False}}},
    ):
        assert decide({**good, **change}, RUN_CFG) != []


def test_padding_check_uses_four_clips_and_compares_gradients(tiny) -> None:
    import torch

    from embodied_rl.b3.train import Decision

    policy = _policy(tiny)
    try:
        for module in policy.lora.values():
            torch.nn.init.normal_(module.lora_B, std=0.1)
            module.lora_A.grad = torch.ones_like(module.lora_A)  # Left behind by an earlier update.
        texts = INSTRUCTIONS + ["Push the orange block into the zone directly below the purple one."]
        videos = dict(zip("abcd", policy.encode_clips(_clips(4)), strict=True))
        decisions = [
            Decision(
                history_id=clip, root_id="s", variant_dir="down", goal_idx=i % 3, goal_name="", template_idx=0,
                instruction=text, action_offsets_mm=tuple(range(-72, 75, 3)),
                action_success=tuple(j == 10 + i for j in range(49)), is_solvable=True, offset_target_mm=-30.0 + 20 * i,
                kind=("relation", "place", "color", "relation")[i],
            )
            for i, (clip, text) in enumerate(zip("abcd", texts, strict=True))
        ]  # fmt: skip
        found = _kernels().padding_check(policy, decisions, videos, {**RUN_CFG, "training": {**RUN_CFG["training"], "micro_batch": 4}})
        assert len(set(found["clips"])) == 4 and len(set(found["lengths"])) >= 2
        assert found["within_tolerance"], found
        assert all(p.grad is None for p in policy.lora_parameters())
    finally:
        _remove_lora(policy)
