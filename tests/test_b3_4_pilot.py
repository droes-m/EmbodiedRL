"""B3.4-2B: the questions of every update, the learning rates, the visual cache, the official output and the job.

Tests that need the registered labels are skipped where the dataset is not there (Colab runs the tests before it unpacks
the dataset; the run itself checks the same hash of the questions before it trains).
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from embodied_rl.b3.qwen35_pilot import (  # noqa: E402
    VideoCache,
    build_video_cache,
    cache_digest,
    clip_rows,
    final_report,
    other_motion_rows,
    resume_mismatches,
    rms_watch,
    usable_cache,
)

PILOT = yaml.safe_load((ROOT / "configs/gate_b3_4_pilot.yaml").read_text(encoding="utf-8"))
VJEPA = yaml.safe_load((ROOT / "configs/gate_b3_pilot.yaml").read_text(encoding="utf-8"))


def _labels():
    from embodied_rl.b3.train import load_labels, load_run_config

    try:
        run_cfg, cfg = load_run_config(ROOT / "configs/gate_b3_4_pilot.yaml")
        return run_cfg, cfg, {split: load_labels(run_cfg, cfg, split) for split in ("train", "val")}
    except FileNotFoundError:
        pytest.skip("The B3 dataset is not here.")


# --- Equal to the V-JEPA pilot ----------------------------------------------------------------------------------------


def test_the_pilot_keeps_the_data_questions_and_optimisation_of_the_v_jepa_pilot() -> None:
    old, new = VJEPA["training"], PILOT["training"]
    for key in ("micro_batch", "grad_accum", "questions_per_clip", "question_mix", "language"):
        assert PILOT["sampling"][key] == old[key]
    for key in ("seed", "total_updates", "lr_motor_head", "lr_motor_lora", "weight_decay", "grad_clip",
                "loss_offset_weight", "smooth_l1_beta"):  # fmt: skip
        assert new[key] == old[key], key
    assert new["schedule"] == "warmup_cosine" and new["warmup_updates"] == old["warmup_ratio"] * old["total_updates"]
    for key in ("expected_dataset_hash", "expected_labels_sha256", "expected_manifest_sha256", "dataset_config"):
        assert PILOT[key] == VJEPA[key]
    for key in ("primary_relation_scenes", "min_gain_over_order_only", "n_bootstrap"):
        assert PILOT["evaluation"][key] == VJEPA["evaluation"][key]


def test_the_official_push_is_the_most_likely_class() -> None:
    assert PILOT["evaluation"]["primary_action_output"] == "class_argmax"
    assert PILOT["training"]["micro_batch"] == 1 and PILOT["training"]["naming_weight"] == 0.2


def test_every_curve_point_has_its_own_checkpoint() -> None:
    training, evaluation = PILOT["training"], PILOT["evaluation"]
    assert all(number % training["checkpoint_every"] == 0 for number in evaluation["curve_updates"])
    assert training["total_updates"] in evaluation["curve_updates"]
    assert set(evaluation["color_updates"]) <= set(evaluation["curve_updates"])
    assert training["total_updates"] in evaluation["color_updates"]  # P0 colour for the phrasings comes from there.


def test_the_phrasings_are_those_of_b3_3b() -> None:
    b3_3b = yaml.safe_load((ROOT / "configs/gate_b3_3b.yaml").read_text(encoding="utf-8"))["questions"]
    for phrasing in ("direct", "target"):
        assert PILOT["evaluation"]["diagnostic_phrasings"][phrasing] == b3_3b[phrasing]
    assert PILOT["evaluation"]["diagnostic_phrasings"]["suffix"] == b3_3b["suffix"]


def test_the_questions_of_every_update_are_those_of_the_v_jepa_pilot() -> None:
    """Astra's counts over all 1,500 updates, and the registered hash over the ordered decisions."""
    from embodied_rl.b3.qwen35_pilot import question_stream, stream_digest, update_decisions
    from embodied_rl.b3.train import QuestionStream

    run_cfg, cfg, scenes = _labels()
    stream = question_stream(run_cfg, cfg, scenes["train"])
    old = QuestionStream(scenes["train"], cfg, VJEPA["training"])
    kinds, clips = Counter(), Counter()
    for number in range(1, 1501):
        decisions = update_decisions(stream, number)
        assert len(decisions) == 16
        if number in (1, 750, 1500):
            assert decisions == [d for microbatch in old.update(number).microbatches for d in microbatch]
        kinds.update(d.kind for d in decisions)
        clips.update(d.history_id for d in decisions)
    assert kinds == {"color": 8336, "place": 5013, "relation": 10651}
    assert len(clips) == 3000 and set(clips.values()) == {8}
    assert stream_digest(stream, 1500) == PILOT["expected_question_stream_sha256"]


# --- Learning rates ---------------------------------------------------------------------------------------------------


class _Policy:
    def __init__(self) -> None:
        import torch

        self.head, self.lora = torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(2))

    def parameter_groups(self, training):
        return [{"params": [self.head], "lr": training["lr_motor_head"]}, {"params": [self.lora], "lr": training["lr_motor_lora"]}]


def test_the_learning_rate_follows_the_cosine_of_the_v_jepa_pilot() -> None:
    """P0.2: warmup to update 75, then cosine to 0 at 1,500. The overfit configs keep their constant rates."""
    pytest.importorskip("torch")
    from embodied_rl.b3.qwen35_train import build_optimizer

    optimizer, scheduler = build_optimizer(_Policy(), PILOT["training"])
    factors = {}
    for update in range(1, 1501):
        optimizer.step()
        scheduler.step()
        factors[update] = scheduler.get_last_lr()[0] / PILOT["training"]["lr_motor_head"]
    # After update u the next one uses the factor of step u + 1.
    assert factors[74] == pytest.approx(1.0)
    assert factors[899] == pytest.approx(0.5 * (1 + math.cos(math.pi * (900 - 75) / 1425)))
    assert factors[899] == pytest.approx(0.377, abs=0.001)
    assert factors[1499] == pytest.approx(0.0, abs=1e-12)
    overfit = yaml.safe_load((ROOT / "configs/gate_b3_4_overfit.yaml").read_text(encoding="utf-8"))["training"]
    optimizer, scheduler = build_optimizer(_Policy(), overfit)
    for _ in range(500):
        optimizer.step()
        scheduler.step()
    assert scheduler.get_last_lr()[0] == overfit["lr_motor_head"]


# --- The visual cache -------------------------------------------------------------------------------------------------


def _cache(tmp_path, torch, count: int = 5):
    made = {f"clip_{i}": torch.randn(3, 4).to(torch.bfloat16) for i in range(count)}

    def encode(paths):
        return torch.stack([made[path.stem] for path in paths])

    paths = {name: tmp_path / f"{name}.npz" for name in made}
    index = build_video_cache(encode, paths, tmp_path / "cache", {"model": "x"}, batch_size=2, shape=(3, 4), dtype=torch.bfloat16)
    return made, index


def test_the_video_cache_gives_back_the_exact_bfloat16_tokens(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    made, index = _cache(tmp_path, torch)
    assert index["shape"] == [5, 3, 4] and index["torch_dtype"] == "bfloat16"
    assert index["digest"] == cache_digest(index)
    cache = VideoCache(tmp_path / "cache", "cpu")
    for name, tokens in made.items():
        assert cache[name].dtype == torch.bfloat16 and torch.equal(cache[name], tokens)
    assert usable_cache(tmp_path / "cache", list(made), {"model": "x"}, [5, 3, 4], "bfloat16") == index


def test_a_cache_with_one_changed_bit_is_not_used(tmp_path) -> None:
    """Astra changed one bit (1.0 became 1.0078125) and the cache was still accepted."""
    torch = pytest.importorskip("torch")
    made, _ = _cache(tmp_path, torch)
    tokens = np.load(tmp_path / "cache/tokens.npy", mmap_mode="r+")
    tokens[0, 0, 0] ^= 1
    tokens.flush()
    del tokens
    assert usable_cache(tmp_path / "cache", list(made), {"model": "x"}, [5, 3, 4], "bfloat16") is None
    assert usable_cache(tmp_path / "cache", list(made)[:4], {"model": "x"}, [4, 3, 4], "bfloat16") is None


def test_the_video_cache_refuses_tokens_of_another_shape_or_that_are_not_finite(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    shape = {"a": tmp_path / "a.npz"}
    with pytest.raises(ValueError, match="expected"):
        build_video_cache(lambda paths: torch.zeros(len(paths), 2, 3), shape, tmp_path / "c1", {}, batch_size=1,
                          shape=(2, 2), dtype=torch.float32)  # fmt: skip
    with pytest.raises(ValueError, match="not finite"):
        build_video_cache(lambda paths: torch.full((len(paths), 2, 2), float("nan")), shape, tmp_path / "c2", {},
                          batch_size=1, shape=(2, 2), dtype=torch.float32)  # fmt: skip
    assert not (tmp_path / "c2/index.json").exists()  # Without its index the cache is never used.


# --- The official output and the controls -----------------------------------------------------------------------------


def _small_pilot(scenes_count: int = 4) -> dict:
    run_cfg = json.loads(json.dumps(PILOT))
    run_cfg["evaluation"].update(primary_relation_scenes=scenes_count, n_bootstrap=500)
    return run_cfg


def _right_and_wrong_pushes(cfg, items) -> tuple[np.ndarray, np.ndarray]:
    """Per question a push that succeeds and one that misses."""
    from embodied_rl.b3.qwen35_train import make_decisions

    right, wrong = [], []
    for decision in make_decisions(cfg, items):
        success = np.array(decision.action_success)
        grid = np.array(decision.action_offsets_mm, dtype=float)
        right.append(grid[success.argmax()])
        wrong.append(grid[(~success).argmax()])
    return np.array(right), np.array(wrong)


def test_the_opposite_motion_is_found_for_every_official_question() -> None:
    from embodied_rl.b3.evaluate import official_items, video_of_other_motion

    run_cfg, _, scenes = _labels()
    items = official_items(run_cfg, scenes["val"])
    partners = other_motion_rows(items)
    assert len(items) == 4800 and sorted(partners.tolist()) == list(range(4800))
    other = video_of_other_motion(scenes["val"])
    for item, row in zip(items[:200], partners[:200], strict=True):
        partner = items[row]
        assert partner.history_id == other[item.history_id] and partner.motion != item.motion
        assert partner.question == item.question


def test_the_decision_follows_the_primary_output_only() -> None:
    """P0.4: classes perfect and regression always wrong passes on classes and fails on regression, and the other way."""
    from embodied_rl.b3.evaluate import official_items

    run_cfg, cfg, scenes = _labels()
    items = official_items(_small_pilot(), scenes["val"])
    right, wrong = _right_and_wrong_pushes(cfg, items)
    clips = list(dict.fromkeys(item.history_id for item in items))
    blind = {"offsets": np.full(len(clips), 144.0), "class_pushes": np.full(len(clips), 144.0)}
    results = {}
    for primary, (classes, regression) in (("class_argmax", (right, wrong)), ("regression", (wrong, right))):
        prediction = {"class_pushes": classes, "offsets": regression, "name_log_probs": np.zeros((len(items), 3))}
        for asked in ("class_argmax", "regression"):
            run_cfg = _small_pilot()
            run_cfg["evaluation"]["primary_action_output"] = asked
            report, _ = final_report(run_cfg, cfg, items, scenes, prediction, blind, clips)
            results[(primary, asked)] = report
            assert report["passed"] == report["outputs"][asked]["pilot"]["passed"]
        perfect = results[(primary, primary)]["outputs"][primary]
        assert perfect["official"]["summary"]["success"] == 1.0
    assert results[("class_argmax", "class_argmax")]["passed"] is True
    assert results[("class_argmax", "regression")]["passed"] is False
    assert results[("regression", "regression")]["passed"] is True
    assert results[("regression", "class_argmax")]["passed"] is False


def test_an_unknown_primary_output_is_refused() -> None:
    run_cfg = _small_pilot()
    run_cfg["evaluation"]["primary_action_output"] = "mean_of_classes"
    with pytest.raises(ValueError, match="Unknown primary"):
        final_report(run_cfg, {}, [], {}, {}, {}, [])


# --- Resuming and the motor token -------------------------------------------------------------------------------------


def test_a_checkpoint_only_continues_the_same_run() -> None:
    current = {"config_sha256": "a", "question_stream_sha256": "b", "video_cache": "c"}
    assert resume_mismatches(dict(current), current) == []
    assert resume_mismatches({**current, "video_cache": "d"}, current) == ["video_cache: d != c"]


def test_the_motor_token_watch_warns_but_never_stops() -> None:
    updates = [
        {"update": u, "motor_token_rms_over_text": value, "grad_norm": 2.0, "grad_norm_motor_token": 1.5, "step_norm_lora": 0.1, "loss_total": 1.0}
        for u, value in ((1, 1.0), (2, 1.31), (3, 1.2), (4, 1.6))
    ]
    watch = rms_watch(updates, 1.3, 1.5)
    assert watch["max"] == 1.6 and watch["first_above_warning"]["update"] == 2
    assert watch["first_above_review"] == {
        "update": 4, "motor_token_rms_over_text": 1.6, "grad_norm": 2.0, "grad_norm_motor_token": 1.5, "step_norm_lora": 0.1,
    }  # fmt: skip
    assert rms_watch(updates[:1], 1.3, 1.5)["first_above_review"] is None


def test_a_clip_twice_in_the_list_is_refused() -> None:
    with pytest.raises(ValueError, match="twice"):
        clip_rows([], ["a", "b", "a"])


# --- The Colab job ----------------------------------------------------------------------------------------------------


def test_the_job_trains_then_verifies() -> None:
    job = __import__("colab_b3_qwen35_job")
    assert PILOT["job_commands"] == ["b3_4_pilot", "b3_4_pilot_verify"]
    assert job.COMMANDS["b3_4_pilot"].mirror and job.COMMANDS["b3_4_pilot"].subcommand == "train"
    assert job.COMMANDS["b3_4_pilot_verify"].requires == "b3_4_pilot"
    assert "tests/test_b3_4_pilot.py" in PILOT["test_files"]


def _attempt(runs, name, *, elapsed=None, runtime=None, checkpoint=False):
    folder = runs / name
    folder.mkdir(parents=True)
    (folder / "job_verification.json").write_text(json.dumps({} if elapsed is None else {"elapsed_seconds": elapsed}), encoding="utf-8")
    if runtime is not None:
        (folder / "runtime.json").write_text(json.dumps({"seconds_this_attempt": runtime, "seconds_all_attempts": runtime}), encoding="utf-8")
    if checkpoint:
        (folder / "checkpoints/gen_00150").mkdir(parents=True)
        (folder / "checkpoints/gen_00150/state.pt").write_text("x", encoding="utf-8")
        (folder / "checkpoints/latest.json").write_text("{}", encoding="utf-8")
    return folder


def test_every_earlier_attempt_counts_against_the_cap(tmp_path) -> None:
    """Also two attempts that continued from the same checkpoint, and one that left no runtime behind."""
    job = __import__("colab_b3_qwen35_job")
    runs = tmp_path / "runs"
    _attempt(runs, "b3_4_pilot_100_aaaaaaaa", runtime=7200.0, checkpoint=True)
    _attempt(runs, "b3_4_pilot_200_bbbbbbbb", runtime=3000.0, checkpoint=True)
    _attempt(runs, "b3_4_pilot_300_cccccccc", elapsed=600.0)
    _attempt(runs, "b3_4_pilot_400_dddddddd")
    _attempt(runs, "b3_4_pilot_500_eeeeeeee")  # This attempt itself.
    _attempt(runs, "b3_4_pilot_verify_600_ffffffff", runtime=99999.0)  # Another run.
    left = job.resume_budget(PILOT, runs, "b3_4_pilot", "100_aaaaaaaa", "500_eeeeeeee")
    expected = (7200 + 1800) + (3000 + 1800) + (600 + 300) + 1800
    assert left["previous_seconds"] == expected
    assert left["seconds_left"] == pytest.approx(17.0 / 2.75 * 3600 - expected)
    assert job.budget_left(PILOT, expected)["budget"]["hard_max_cu"] == pytest.approx(17.0 - expected / 3600 * 2.75)
    assert PILOT["budget"]["hard_max_cu"] == 17.0  # The config itself is not changed.


def test_a_resume_without_runtime_checkpoint_or_budget_is_refused(tmp_path) -> None:
    job = __import__("colab_b3_qwen35_job")
    runs = tmp_path / "runs"
    _attempt(runs, "b3_4_pilot_100_aaaaaaaa", checkpoint=True)
    with pytest.raises(FileNotFoundError, match="runtime.json"):
        job.resume_budget(PILOT, runs, "b3_4_pilot", "100_aaaaaaaa", "900_99999999")
    _attempt(runs, "b3_4_pilot_200_bbbbbbbb", runtime=10.0)
    with pytest.raises(FileNotFoundError, match="latest.json"):
        job.resume_budget(PILOT, runs, "b3_4_pilot", "200_bbbbbbbb", "900_99999999")
    _attempt(runs, "b3_4_pilot_300_cccccccc", runtime=17.0 / 2.75 * 3600, checkpoint=True)
    with pytest.raises(RuntimeError, match="whole budget"):
        job.resume_budget(PILOT, runs, "b3_4_pilot", "300_cccccccc", "900_99999999")


def test_a_checkpoint_pointer_is_copied_last(tmp_path, monkeypatch) -> None:
    """Astra saw meta.json, latest.json, state.pt: a copy that stopped there named an incomplete checkpoint."""
    job = __import__("colab_b3_qwen35_job")
    folder = _attempt(tmp_path, "run", runtime=1.0, checkpoint=True)
    (folder / "checkpoints/gen_00150/meta.json").write_text("{}", encoding="utf-8")
    (folder / "checkpoints/gen_00150/state.pt").write_text("x" * 5000, encoding="utf-8")
    order = []
    monkeypatch.setattr(job, "_copy_atomic_verified", lambda src, dst: order.append(str(src.relative_to(folder))))
    job.restore_attempt(folder, tmp_path / "local")
    assert order[-1] == "checkpoints/latest.json"
    assert "job_verification.json" not in order and "checkpoints/gen_00150/state.pt" in order




# --- Verification and resuming on a finished small run ----------------------------------------------------------------


def _pilot_script():
    import importlib

    return importlib.import_module("b3_4_pilot")


def _small_config(tmp_path) -> Path:
    small = json.loads(json.dumps(PILOT))
    small["training"].update(total_updates=4, checkpoint_every=2)
    small["evaluation"].update(curve_updates=[2, 4], color_updates=[2, 4], primary_relation_scenes=2, curve_val_scenes=1,
                               curve_train_scenes=1, n_bootstrap=200)  # fmt: skip
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump(small), encoding="utf-8")
    return path


def _save(path: Path, outputs: dict) -> None:
    np.savez(path, **outputs)


def _fake_run(tmp_path):
    """A finished small run with random but consistent outputs, as `train` leaves it."""
    from embodied_rl.b3.checkpoints import write_checkpoint
    from embodied_rl.b3.scenes import action_offsets_mm
    from embodied_rl.b3.train import load_labels, load_run_config

    pilot = _pilot_script()
    config = _small_config(tmp_path)
    try:
        run_cfg, cfg = load_run_config(config)
        scenes = {split: load_labels(run_cfg, cfg, split) for split in ("train", "val")}
    except FileNotFoundError:
        pytest.skip("The B3 dataset is not here.")
    out = tmp_path / "run"
    out.mkdir()
    sets = pilot.evaluation_sets(run_cfg, scenes)
    states = {"2": "state-after-2", "4": "state-after-4"}
    pilot.write_json(out / "states.json", states)
    rng, grid = np.random.default_rng(0), np.array(action_offsets_mm(cfg), dtype=float)
    for request in pilot.evaluation_requests(run_cfg, cfg, sets).values():
        n, state = len(request.texts), states[str(request.update)]
        logits = rng.normal(size=(n, len(grid)))
        _save(out / f"outputs_{request.name}.npz", {
            "offsets": rng.uniform(-144, 144, n), "logits": logits, "class_pushes": grid[logits.argmax(axis=1)],
            "name_log_probs": np.log(rng.dirichlet(np.ones(3), n)), "update": np.array(request.update),
            "state_sha256": np.array(state), "fingerprint": np.array(request.fingerprint(state)),
            "cache_tokens_sha256": np.array("tokens"),
        })  # fmt: skip
    for update in (2, 4):
        meta = json.dumps({"update": update, "trainable_sha256": states[str(update)]})
        write_checkpoint(out / "checkpoints", update, lambda folder, m=meta: (folder / "meta.json").write_text(m, encoding="utf-8"))
    curve = [pilot.curve_point(run_cfg, cfg, sets, out, update) for update in (2, 4)]
    pilot.write_json(out / "curve.json", curve)
    report, records = pilot.build_report(run_cfg, cfg, scenes, out)
    checks = dict.fromkeys(pilot.EXPECTED_CHECKS, True)
    report.update(valid=True, invalid_reasons=[], checks=checks, max_text_logit_change=0.0, curve=curve)
    pilot.write_json(out / "report.json", report)
    for name, rows in pilot.record_files(records).items():
        pilot.write_jsonl(out / name, rows)
    pilot.write_jsonl(out / "updates.jsonl", [{"update": u} for u in range(1, 5)])
    return pilot, config, run_cfg, cfg, scenes, out


def _change(out: Path, name: str, **changes) -> None:
    path = out / f"outputs_{name}.npz"
    with np.load(path) as saved:
        outputs = {key: saved[key] for key in saved.files}
    _save(path, {**outputs, **changes})


def test_verification_accepts_a_complete_run_that_did_not_pass(tmp_path) -> None:
    """A valid scientific NO-GO is a result: no errors and no failing exit code."""
    import argparse

    pilot, config, run_cfg, cfg, scenes, out = _fake_run(tmp_path)
    assert pilot.verification_errors(run_cfg, cfg, scenes, out) == []
    pilot.verify(argparse.Namespace(config=config, out_dir=out))
    assert json.loads((out / "verification.json").read_text(encoding="utf-8"))["valid"] is True


@pytest.mark.parametrize("damage", ["logits", "fingerprint", "missing_curve_point", "state", "update", "shape",
                                   "not_finite", "curve_file", "invalid_report", "no_checks", "text_drift",
                                   "other_tokens"])  # fmt: skip
def test_verification_refuses_every_damage_astra_tried(tmp_path, damage: str) -> None:
    import argparse

    pilot, config, run_cfg, cfg, scenes, out = _fake_run(tmp_path)
    with np.load(out / "outputs_official.npz") as saved:
        logits, n = saved["logits"].copy(), len(saved["offsets"])
    expected = {
        "logits": "most likely classes", "fingerprint": "fingerprint", "missing_curve_point": "missing",
        "state": "another trainable state", "update": "made after update", "shape": "shape", "not_finite": "not finite",
        "curve_file": "learning curve", "invalid_report": "invalid", "no_checks": "invalid", "text_drift": "invalid",
        "other_tokens": "different visual tokens",
    }[damage]  # fmt: skip
    if damage == "logits":  # Astra: logits that choose -144 mm everywhere, the old pushes kept.
        logits[:, 0] = 100.0
        _change(out, "official", logits=logits)
    elif damage == "fingerprint":
        _change(out, "official", fingerprint=np.array("another"))
    elif damage == "missing_curve_point":
        (out / "outputs_curve_2_train.npz").unlink()
    elif damage == "state":
        pilot.write_json(out / "states.json", {"2": "state-after-2", "4": "a state after a resume"})
    elif damage == "update":
        _change(out, "curve_2_train", update=np.array(4))
    elif damage == "shape":
        _change(out, "official", name_log_probs=np.zeros((n, 2)))
    elif damage == "not_finite":
        offsets = np.zeros(n)
        offsets[3] = np.nan
        _change(out, "official", offsets=offsets)
    elif damage == "curve_file":
        pilot.write_json(out / "curve.json", json.loads((out / "curve.json").read_text(encoding="utf-8"))[1:])
    elif damage == "other_tokens":  # The control without instruction from another attempt's visual tokens.
        _change(out, "no_instruction", cache_tokens_sha256=np.array("tokens of another attempt"))
    else:  # Astra: a failed check, no checks at all (all() of nothing is True), and text drift were accepted.
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        report.update({
            "invalid_report": {"valid": False, "checks": {**report["checks"], "language_model_weights_unchanged": False},
                               "invalid_reasons": ["language_model_weights_unchanged"]},
            "no_checks": {"checks": {}, "invalid_reasons": ["language_model_weights_unchanged"]},
            "text_drift": {"max_text_logit_change": 33.0},
        }[damage])  # fmt: skip
        pilot.write_json(out / "report.json", report)
    errors = pilot.verification_errors(run_cfg, cfg, scenes, out)
    assert any(expected in error for error in errors), errors
    with pytest.raises(SystemExit) as stopped:
        pilot.verify(argparse.Namespace(config=config, out_dir=out))
    assert stopped.value.code == 1


def test_a_resumed_run_forgets_everything_after_its_checkpoint(tmp_path) -> None:
    pilot, _, run_cfg, _, _, out = _fake_run(tmp_path)
    pilot.forget_after(out, run_cfg, 2)
    assert json.loads((out / "states.json").read_text(encoding="utf-8")) == {"2": "state-after-2"}
    assert [p["update"] for p in json.loads((out / "curve.json").read_text(encoding="utf-8"))] == [2]
    assert sorted(p.name for p in out.glob("outputs_*.npz")) == ["outputs_curve_2_train.npz", "outputs_curve_2_val_color.npz",
                                                                 "outputs_curve_2_val_relation.npz"]  # fmt: skip
    assert not (out / "report.json").exists() and not list(out.glob("records_*.jsonl"))
    assert [row["update"] for row in map(json.loads, (out / "updates.jsonl").read_text().splitlines())] == [1, 2]


def test_a_resume_registers_the_state_of_its_checkpoint(tmp_path) -> None:
    """Astra stopped a run between its checkpoint and states.json: the verified checkpoint must give the state."""
    pilot = _pilot_script()
    pilot.write_json(tmp_path / "states.json", {"150": "a"})
    pilot.register_restored_state(tmp_path, 300, "b")
    pilot.register_restored_state(tmp_path, 300, "b")
    assert json.loads((tmp_path / "states.json").read_text(encoding="utf-8")) == {"150": "a", "300": "b"}
    with pytest.raises(ValueError, match="another state"):
        pilot.register_restored_state(tmp_path, 150, "c")


def _checkpoint(root: Path, update: int, content: str) -> None:
    from embodied_rl.b3.checkpoints import write_checkpoint

    def save(folder: Path) -> None:
        (folder / "meta.json").write_text("{}", encoding="utf-8")
        (folder / "state.pt").write_text(content, encoding="utf-8")

    write_checkpoint(root, update, save)


def test_mirroring_the_same_checkpoint_again_never_touches_its_files(tmp_path, monkeypatch) -> None:
    """Astra broke the connection while state.pt was copied a second time: the good checkpoint was damaged."""
    from embodied_rl.b3 import checkpoints

    _checkpoint(tmp_path / "run", 4, "x" * 1000)
    checkpoints.mirror_checkpoint(tmp_path / "run", tmp_path / "mirror")

    def broken(*_args, **_kwargs):
        raise OSError("connection lost")

    monkeypatch.setattr(checkpoints.shutil, "copyfile", broken)
    checkpoints.mirror_checkpoint(tmp_path / "run", tmp_path / "mirror")  # Nothing to copy, so nothing breaks.
    assert checkpoints.find_checkpoint(tmp_path / "mirror")[1]["update"] == 4


def test_a_broken_copy_leaves_the_last_good_checkpoint(tmp_path, monkeypatch) -> None:
    from embodied_rl.b3 import checkpoints

    _checkpoint(tmp_path / "run", 2, "old")
    checkpoints.mirror_checkpoint(tmp_path / "run", tmp_path / "mirror")
    _checkpoint(tmp_path / "run", 4, "new" * 1000)
    real = checkpoints.shutil.copyfile

    def half(source, target):
        if Path(source).name == "state.pt":
            Path(target).write_text("ne", encoding="utf-8")
            raise OSError("connection lost")
        return real(source, target)

    monkeypatch.setattr(checkpoints.shutil, "copyfile", half)
    with pytest.raises(OSError):
        checkpoints.mirror_checkpoint(tmp_path / "run", tmp_path / "mirror")
    assert checkpoints.find_checkpoint(tmp_path / "mirror")[1]["update"] == 2
    monkeypatch.setattr(checkpoints.shutil, "copyfile", real)
    (tmp_path / "mirror/gen_00004/state.pt").write_text("damaged", encoding="utf-8")
    checkpoints.mirror_checkpoint(tmp_path / "run", tmp_path / "mirror")  # A wrong file is copied again.
    assert checkpoints.find_checkpoint(tmp_path / "mirror")[1]["update"] == 4
