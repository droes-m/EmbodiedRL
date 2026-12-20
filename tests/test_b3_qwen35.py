"""Gate B3.3: the questions, pairs, video input and Colab job around Qwen3.5. The model itself is not needed here."""

from __future__ import annotations

from collections import Counter
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import colab_b3_qwen35_job as job  # noqa: E402
from embodied_rl.b3.qwen35 import (  # noqa: E402
    TOKEN_SETS,
    answer_tokens,
    check_video_input,
    merged_positions,
    motion_report,
    question_items,
    question_pairs,
    question_report,
    question_text,
    reduce_merged,
    score_answers,
    video_arguments,
)
from embodied_rl.b3.questions import BOTTOM, MIDDLE, TOP, questions_for_clip  # noqa: E402
from embodied_rl.b3.scenes import MOTIONS, load_b3_config  # noqa: E402

CFG = load_b3_config(ROOT / "configs/gate_b3.yaml")
RUN_CFG = yaml.safe_load((ROOT / "configs/gate_b3_qwen35.yaml").read_text(encoding="utf-8"))
RUN_CFG["questions"].update(relation_scenes=6, n_bootstrap=200)
ARRANGEMENTS = (("red", "purple", "green"), ("purple", "green", "red"), ("green", "red", "purple"))


def _scenes() -> list[dict]:
    return [
        {
            "scene_id": f"val_relation_{number:05d}",
            "kind": "relation",
            "arrangements": [
                {
                    "colors": list(colors),
                    "history_ids": {motion: f"{number}_{k}_{motion}" for motion in MOTIONS},
                    "questions": questions_for_clip(CFG, list(colors), [True] * 3, include_held_out=True),
                }
                for k, colors in enumerate(ARRANGEMENTS)
            ],
        }
        for number in range(6)
    ]


ITEMS = question_items(RUN_CFG, _scenes())


def _answer_with(choose) -> list[dict]:
    """Records of a model that answers `choose(item)` with certainty."""
    return score_answers(ITEMS, np.eye(3)[[choose(item) for item in ITEMS]], np.ones(len(ITEMS), dtype=bool))


def _direction_only(item) -> int:
    return {"above": TOP, "below": BOTTOM, None: MIDDLE}[item.question.get("direction")]


def test_every_clip_gets_all_colour_and_relation_questions_and_both_motions_are_used() -> None:
    assert len(ITEMS) == 6 * 3 * 7
    assert Counter(item.motion for item in ITEMS) == {motion: len(ITEMS) // 2 for motion in MOTIONS}
    assert Counter(item.question["kind"] for item in ITEMS) == {"color": 54, "relation": 72}


def test_the_question_holds_the_sentence_of_the_policy_and_never_the_answer() -> None:
    question = next(item.question for item in ITEMS if item.question["kind"] == "relation")
    text = question_text(RUN_CFG, CFG, question, "instruction")
    assert text.startswith("Push the orange block into the zone directly above the purple one. Which zone is the target")
    assert text.endswith("bottom, middle or top? Answer with one word.")


def test_a_perfect_model_passes_and_a_model_that_hears_only_the_direction_gets_no_relation_pair() -> None:
    perfect, direction_only = _answer_with(lambda item: item.question["answer"]), _answer_with(_direction_only)
    report = question_report(RUN_CFG, CFG, perfect, direction_only)
    assert report["success"] == 1.0 and all(report["passed"].values())
    assert all(report["scores"][name]["mean"] == 1.0 for name in ("same_clip", "quartets_known", "quartets_new"))

    # The text alone answers every direction pair, so the direction pairs are not compared with no video.
    assert report["scores"]["pairs_direction"]["without_video"] == 1.0

    report = question_report(RUN_CFG, CFG, direction_only, direction_only)
    assert report["scores"]["relation_known"]["mean"] == 0.5  # It looks like half an understanding, but it is not.
    assert report["scores"]["pairs_relation_known"]["mean"] == report["scores"]["pairs_relation_new"]["mean"] == 0.0
    assert report["passed"] == {
        "pairs_color": False, "pairs_relation_known": False, "pairs_relation_new": False,
        "pairs_direction": True, "same_clip": False,
    }  # fmt: skip


def _colour_without_direction(item) -> int:
    """Finds the named colour perfectly, but ignores "above" and "below": a model found by Astra's review."""
    question = item.question
    if question["kind"] == "color":
        return question["answer"]
    zone_of_colour = question["answer"] + (-1 if question["direction"] == "above" else 1)
    return TOP if zone_of_colour == MIDDLE else MIDDLE


def test_a_model_that_ignores_above_and_below_fails_although_it_gets_half_of_the_colour_pairs_of_relations() -> None:
    report = question_report(RUN_CFG, CFG, _answer_with(_colour_without_direction), _answer_with(lambda _: MIDDLE))
    scores = {name: value["mean"] for name, value in report["scores"].items()}
    assert scores["pairs_color"] == 1.0
    assert scores["pairs_relation_known"] == scores["pairs_relation_new"] == 0.5  # Enough for the colour pairs alone.
    assert scores["pairs_direction"] == scores["same_clip"] == 0.0
    assert report["passed"] == {
        "pairs_color": True, "pairs_relation_known": True, "pairs_relation_new": True,
        "pairs_direction": False, "same_clip": False,
    }  # fmt: skip


def test_answer_coverage_tells_how_often_the_model_wanted_another_word() -> None:
    records = _answer_with(lambda item: item.question["answer"])
    for record in records[::2]:
        record["top_is_answer"] = False
    coverage = question_report(RUN_CFG, CFG, records, records)["answer_coverage"]
    assert set(coverage) == {"color", "relation"}
    assert all(value["probability_of_the_words"] == 1.0 for value in coverage.values())
    assert all(0.4 < value["most_likely_token_is_a_word"] < 0.6 for value in coverage.values())


def test_pairs_differ_in_one_word_and_have_different_answers() -> None:
    pairs = question_pairs(_answer_with(lambda item: item.question["answer"]))
    counts = {name: len(rows) for name, rows in pairs.items()}
    assert counts == {"color": 54, "relation_known": 12, "relation_new": 24, "direction": 18}  # One per clip.
    # A model that gives one answer to a clip can never get a pair.
    for answer in (BOTTOM, MIDDLE, TOP):
        assert not any(row["success"] for rows in question_pairs(_answer_with(lambda _, a=answer: a)).values() for row in rows)


def test_one_constant_motion_is_never_right_for_both_clips() -> None:
    rows = [{"scene_id": str(n), "success": motion == "down", "top_is_answer": True} for n in range(5) for motion in MOTIONS]
    report = motion_report(RUN_CFG, rows)
    assert (report["one_clip"]["mean"], report["both_clips"]["mean"]) == (0.5, 0.0)


def test_answer_words_need_different_first_tokens() -> None:
    tokens = {"bottom": [1], "Bottom": [2], "top": [3], "Top": [4], "middle": [1], "Middle": [5]}
    processor = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda text, add_special_tokens: tokens[text]))
    assert answer_tokens(processor, ("bottom", "top")) == [[1, 2], [3, 4]]
    with pytest.raises(ValueError, match="not different"):
        answer_tokens(processor, ("bottom", "middle"))


def test_the_second_readout_also_counts_the_words_with_a_space() -> None:
    tokens = {"bottom": [1], "Bottom": [2], " bottom": [6], " Bottom": [7], "top": [3], "Top": [4], " top": [8], " Top": [9]}
    processor = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda text, add_special_tokens: tokens[text]))
    assert answer_tokens(processor, ("bottom", "top"), "all_forms") == [[1, 2, 6, 7], [3, 4, 8, 9]]


def test_the_processor_keeps_all_frames_in_order_and_a_changed_order_is_noticed() -> None:
    pytest.importorskip("torchvision")
    from transformers import Qwen3VLVideoProcessor

    # The settings of Qwen/Qwen3.5-4B.
    processor = Qwen3VLVideoProcessor(
        patch_size=16, temporal_patch_size=2, merge_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3,
        size={"longest_edge": 25165824, "shortest_edge": 4096},
    )  # fmt: skip
    clips = [np.random.default_rng(seed).integers(0, 256, (8, 384, 384, 3), dtype=np.uint8) for seed in (0, 1)]
    inputs = processor(return_tensors="pt", **video_arguments(clips, 2.0))
    first, second = np.split(inputs["pixel_values_videos"].numpy(), 2)
    check_video_input(clips[0], first, inputs["video_grid_thw"][0].tolist())
    check_video_input(clips[1], second, inputs["video_grid_thw"][1].tolist())
    for changed in (clips[0][::-1], clips[1]):
        with pytest.raises(ValueError, match="changed the frames"):
            check_video_input(changed, first, [4, 24, 24])


def test_token_sets_keep_their_place() -> None:
    positions = merged_positions()
    assert {name: len(where) for name, where in positions.items()} == TOKEN_SETS == {"qwen_all": 576, "qwen_compact": 168}
    # Tokens that hold their own position must still agree with it after the reduction.
    reduced = reduce_merged(positions["qwen_all"][None].astype(np.float32))
    for name, where in positions.items():
        np.testing.assert_allclose(reduced[name][0], where, atol=1e-6)
    strip = positions["qwen_compact"][-24:]
    assert set(strip[:, 0]) == {1.0} and len(set(strip[:, 2])) == 2  # The last time step, two columns.


# --- The Colab job --------------------------------------------------------------------------------------------------


def _fake_command_name(command: list[str]) -> str:
    if command[1:3] == ["-m", "pip"]:
        return "install " + command[-1]
    scripts = {
        "diagnose_b3_qwen35.py": "diagnose", "kernels_b3_qwen35.py": "kernels",
        "b3_4_kernels.py": "b3_4_kernels", "b3_4_overfit.py": "b3_4_overfit",
        "b3_4_diagnose.py": "b3_4_diagnose",
    }  # fmt: skip
    return scripts.get(Path(command[1]).name, command[2])


def _run_fake_job(tmp_path: Path, monkeypatch, run_cfg: dict, broken: str | None) -> tuple[int, list[str], dict]:
    """The job with every command replaced: it writes the files the command should leave, or fails if `broken`."""
    drive, repo = tmp_path / "drive", tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    (repo / "configs/run.yaml").write_text(yaml.safe_dump(run_cfg), encoding="utf-8")
    ran = []

    def fake_command(command: list[str], **_: object) -> None:
        if "pytest" in command:
            name = "tests"
        else:
            name = _fake_command_name(command)
        ran.append(name)
        if name == broken:
            raise RuntimeError("broken")
        if "--out-dir" in command:  # Every command of the job that runs this script with this task.
            out_dir = Path(command[command.index("--out-dir") + 1])
            for spec in job.COMMANDS.values():
                if spec.script == command[1] and spec.subcommand in (None, command[2]):
                    for file in spec.files:
                        (out_dir / file).write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(job, "run_cmd_with_watchdog", fake_command)
    monkeypatch.setattr(job, "install_packages", lambda *_: None)
    monkeypatch.setattr(job, "read_gpu_name", lambda: "NVIDIA L4")
    monkeypatch.setattr(job, "unpack_dataset", lambda *_: None)
    monkeypatch.setattr(job, "restore_features", lambda *_: [] if broken == "features" else list(job.SPLITS))
    monkeypatch.chdir(tmp_path)  # The job changes the folder; this puts it back.
    for name, value in {
        "REPO_DIR": repo, "DRIVE_CACHE": drive, "CONFIG": "configs/run.yaml", "RUN_NAME": "test", "ATTEMPT_ID": "1",
        "SRC_TAR_SHA256": "a", "DATA_TAR_SHA256": "b", "MAX_RUNTIME_S": 3000, "SHUTDOWN_MARGIN_S": 240,
    }.items():  # fmt: skip
        monkeypatch.setenv(f"B3_{name}", str(value))

    code = job.main()
    return code, ran, json.loads((drive / "runs_b3/qwen35/test_1/job_verification.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("broken", [None, "questions", "features", "vision", "tests"])
def test_the_job_runs_both_measurements_even_when_one_fails(tmp_path: Path, monkeypatch, broken: str | None) -> None:
    code, ran, result = _run_fake_job(tmp_path, monkeypatch, RUN_CFG, broken)
    assert code == (0 if broken is None else 1)
    expected = {"tests": ["tests"], "features": ["tests", "questions"]}.get(broken, ["tests", "questions", "vision"])
    assert ran == expected  # The questions do not wait for the V-JEPA features.
    assert result["run_status"] == ("COMPLETED" if broken is None else "FAILED")
    if broken in ("questions", "features", "vision"):  # The results of the other measurement are safe on Drive.
        assert len(result["missing_files"]) == (4 if broken == "questions" else 1)


def test_the_diagnosis_config_runs_only_the_diagnosis(tmp_path: Path, monkeypatch) -> None:
    run_cfg = yaml.safe_load((ROOT / "configs/gate_b3_qwen35_diagnose.yaml").read_text(encoding="utf-8"))
    code, ran, result = _run_fake_job(tmp_path, monkeypatch, run_cfg, None)
    assert (code, ran, result["run_status"], result["missing_files"]) == (0, ["tests", "diagnose"], "COMPLETED", [])
    assert "features" not in result["stages"]


def test_the_second_run_installs_the_pinned_transformers_and_asks_only_the_questions(tmp_path: Path, monkeypatch) -> None:
    run_cfg = yaml.safe_load((ROOT / "configs/gate_b3_qwen35_v2.yaml").read_text(encoding="utf-8"))
    code, ran, result = _run_fake_job(tmp_path, monkeypatch, run_cfg, None)
    assert ran == ["install transformers==5.27.0", "tests", "questions"]
    assert (code, result["run_status"], result["missing_files"]) == (0, "COMPLETED", [])
    # The limits of the decision are those set before the first run.
    first = yaml.safe_load((ROOT / "configs/gate_b3_qwen35.yaml").read_text(encoding="utf-8"))
    assert run_cfg["questions"] == first["questions"]
    added = {"transformers_version": None, "reference_input_ids": None}  # Only these two are new.
    assert run_cfg["model"] | added == first["model"] | added


def test_a_config_with_another_transformers_version_is_refused() -> None:
    import transformers

    gate = importlib.import_module("gate_b3_qwen35")
    gate.check_transformers_version({"model": {"transformers_version": transformers.__version__}})
    with pytest.raises(RuntimeError, match="needs transformers"):
        gate.check_transformers_version({"model": {"transformers_version": "0.0.1"}})


def test_the_kernel_test_installs_its_packages_and_runs_only_the_kernel_comparison(tmp_path: Path, monkeypatch) -> None:
    run_cfg = yaml.safe_load((ROOT / "configs/gate_b3_qwen35_kernels.yaml").read_text(encoding="utf-8"))
    code, ran, result = _run_fake_job(tmp_path, monkeypatch, run_cfg, None)
    assert ran == ["install transformers==5.27.0", "install kernels==0.19.3", "tests", "kernels"]
    assert (code, result["run_status"], result["missing_files"]) == (0, "COMPLETED", [])


def test_the_kernel_summary_compares_every_variant_with_the_pytorch_reference(tmp_path: Path) -> None:
    kernels = importlib.import_module("kernels_b3_qwen35")

    def report(answers: list[list[float]], ms: float, step: float, loss: float) -> dict:
        return {
            "answers": answers, "compared_with_mac": {"same_answer_as_reference": 1.0}, "fallback_warnings": [],
            "inference": {"ms_per_question": ms}, "training": {"step_s": step, "loss": loss, "grad_norm": 2.0},
        }  # fmt: skip

    (tmp_path / "kernels_torch.json").write_text(json.dumps(report([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]], 300.0, 3.0, 1.0)))
    (tmp_path / "kernels_fla.json").write_text(json.dumps(report([[0.6, 0.3, 0.1], [0.1, 0.5, 0.4]], 100.0, 1.0, 1.01)))
    summary = kernels.summarize(["torch", "fla", "hub"], tmp_path, {"hub": "exit code 1"})
    fla = summary["variants"]["fla"]
    assert (fla["inference_speedup"], fla["training_speedup"], fla["same_answer_as_torch"]) == (3.0, 3.0, 0.5)
    assert abs(fla["max_word_probability_change"] - 0.3) < 1e-9 and abs(fla["loss_change"] - 0.01) < 1e-9
    assert summary["errors"] == {"hub": "exit code 1"} and "hub" not in summary["variants"]


def test_a_blocked_package_cannot_be_imported(monkeypatch) -> None:
    kernels = importlib.import_module("kernels_b3_qwen35")
    monkeypatch.setitem(sys.modules, "a_fast_kernel", object())
    kernels.block_imports(("a_fast_kernel",))
    with pytest.raises(ImportError):
        importlib.import_module("a_fast_kernel")

