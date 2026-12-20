"""B3.4-2B-R, step 2: reading out the trained pilot policy (scripts/b3_4_extract.py).

The forward with the real model is rehearsed with a tiny Qwen3.5; here: the questions, the shards, the hooks, the copies
and the verification. Tests that need the registered labels are skipped where the dataset is not there.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

CONFIG = ROOT / "configs/gate_b3_4_extract.yaml"
EXTRACT = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
PILOT = yaml.safe_load((ROOT / "configs/gate_b3_4_pilot.yaml").read_text(encoding="utf-8"))


def _script():
    import importlib

    return importlib.import_module("b3_4_extract")


# --- The config ------------------------------------------------------------------------------------------------------------


def test_the_extraction_reads_out_the_last_checkpoint_of_the_pilot() -> None:
    spec = EXTRACT["extract"]
    assert spec["source_update"] == PILOT["training"]["total_updates"]
    assert EXTRACT["source_run"].startswith("runs_b3/qwen35/b3_4_pilot_")
    assert EXTRACT["model"] == PILOT["model"] and EXTRACT["expected_dataset_hash"] == PILOT["expected_dataset_hash"]
    lora = PILOT["policy"]["lora"]["layers"]
    assert spec["layers"][0] == lora[0]  # The input of the first LoRA layer: the frozen model's own representation.
    assert all(lora[0] <= k <= lora[-1] for k in spec["layers"])


def test_the_job_extracts_then_verifies() -> None:
    job = __import__("colab_b3_qwen35_job")
    assert EXTRACT["job_commands"] == ["b3_4_extract", "b3_4_extract_verify"]
    command = job.COMMANDS["b3_4_extract"]
    assert command.source and command.mirror and command.subcommand == "extract"
    assert job.COMMANDS["b3_4_extract_verify"].requires == "b3_4_extract"
    assert not job.COMMANDS["b3_4_pilot"].source
    assert "tests/test_b3_4_extract.py" in EXTRACT["test_files"]


def test_the_budget_covers_the_estimate() -> None:
    budget = EXTRACT["budget"]
    assert budget["max_runtime_s"] / 3600 * budget["estimated_cu_per_hour"]["L4"] <= budget["hard_max_cu"]
    assert sum(EXTRACT["stage_max_seconds"].values()) < budget["max_runtime_s"]


# --- The questions -----------------------------------------------------------------------------------------------------------


def test_every_question_of_the_pilot_is_asked_once() -> None:
    from embodied_rl.b3.qwen35_pilot import question_stream, update_decisions
    from embodied_rl.b3.train import load_labels

    extract = _script()
    try:
        _, pilot_cfg, cfg = extract.load_extract_config(CONFIG)
        scenes = {split: load_labels(pilot_cfg, cfg, split) for split in ("train", "val")}
    except FileNotFoundError:
        pytest.skip("The B3 dataset is not here.")
    rows = extract.question_sets(pilot_cfg, cfg, scenes, scenes["train"])
    stream = question_stream(pilot_cfg, cfg, scenes["train"])
    decisions = [d for n in range(1, pilot_cfg["training"]["total_updates"] + 1) for d in update_decisions(stream, n)]
    pairs = list(dict.fromkeys((d.history_id, d.instruction) for d in decisions))
    assert [(r["history_id"], r["text"]) for r in rows["train"]] == pairs
    assert len(rows["train"]) == 22210 and len({r["history_id"] for r in rows["train"]}) == 3000
    assert Counter(r["kind"] for r in rows["train"]) == Counter(
        next(d.kind for d in decisions if (d.history_id, d.instruction) == p) for p in pairs
    )
    assert all(r["target_mm"] is not None and any(r["wins"]) for r in rows["train"])

    pilot = __import__("b3_4_pilot")
    official = pilot.evaluation_requests(pilot_cfg, cfg, pilot.evaluation_sets(pilot_cfg, scenes))["official"]
    assert [r["text"] for r in rows["official"]] == list(official.texts)
    assert [r["history_id"] for r in rows["official"]] == list(official.video_ids)
    assert len(rows["official"]) == 4800 and all(r["kind"] == "relation" for r in rows["official"])


def _rows(clips: int = 10, per_clip: int = 3) -> list[dict]:
    """Questions about clips in an interleaved order, as the stream asks them."""
    return [{"history_id": f"clip{i % clips}", "text": f"question {i}"} for i in range(clips * per_clip)]


def test_a_shard_holds_whole_clips_in_the_order_they_first_come() -> None:
    extract = _script()
    rows = _rows()
    plan = extract.shard_plan(rows, 4)
    assert [len({rows[n]["history_id"] for n in numbers}) for numbers in plan] == [4, 4, 2]
    assert sorted(n for numbers in plan for n in numbers) == list(range(len(rows)))
    first_clips = [rows[numbers[0]]["history_id"] for numbers in plan]
    assert first_clips == ["clip0", "clip4", "clip8"]
    for numbers in plan:  # Every clip lies in one shard only.
        assert all({rows[n]["history_id"] for n in numbers}.isdisjoint({rows[m]["history_id"] for m in other})
                   for other in plan if other is not numbers)  # fmt: skip


# --- The hooks ---------------------------------------------------------------------------------------------------------------


def test_the_hooks_keep_the_input_of_each_asked_layer_and_the_last_norm() -> None:
    torch = pytest.importorskip("torch")
    extract = _script()

    class Language(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList(torch.nn.Linear(3, 3) for _ in range(4))
            self.norm = torch.nn.LayerNorm(3)

        def forward(self, x):
            inputs = []
            for layer in self.layers:
                inputs.append(x)
                x = layer(x)
            return inputs, self.norm(x)

    language = Language()
    policy = argparse.Namespace(model=argparse.Namespace(model=argparse.Namespace(language_model=language)))
    x = torch.randn(1, 5, 3)
    with extract.recorded_layers(policy, [2, 3]) as found:
        inputs, last = language(x)
    assert torch.equal(found["L2"], inputs[2]) and torch.equal(found["L3"], inputs[3]) and torch.equal(found["last"], last)
    assert all(not layer._forward_hooks for layer in language.layers) and not language.norm._forward_hooks


# --- The check against the pilot ----------------------------------------------------------------------------------------


def _pilot_like(rng, n: int = 400) -> dict:
    """Logits as flat as the pilot's: the two best classes often lie within a few hundredths."""
    logits = rng.normal(scale=0.05, size=(n, 49))
    logits[:, 10] += np.where(np.arange(n) % 2 == 0, 0.5, 0.0)  # Half of the questions have a clear best class.
    hidden = rng.normal(size=(n, 4)).astype(np.float16)
    return {"logits": logits, "name_log_probs": np.log(rng.dirichlet(np.ones(3) * 5, n)), "hidden_motor": hidden}


def test_noise_that_only_flips_near_ties_passes_the_check_against_the_pilot() -> None:
    extract, rng = _script(), np.random.default_rng(1)
    limits = EXTRACT["extract"]["against_pilot"]
    saved = _pilot_like(rng)
    wins = np.zeros((400, 49), dtype=bool)
    wins[:, 10] = True  # Success hangs on the clear choices only, as in the pilot (13.44% against 13.33%).
    again = {"logits": saved["logits"] + rng.normal(scale=0.01, size=saved["logits"].shape),
             "name_log_probs": saved["name_log_probs"], "motor_last": saved["hidden_motor"]}  # fmt: skip
    check = extract.agreement(saved, again, wins, limits["margin"])
    assert check["class_agreement"] < 0.98  # The old check would have stopped here, as on 18 December.
    assert extract.against_pilot_failures(check, limits) == []


@pytest.mark.parametrize("wrong", ["other_questions", "names", "clear_classes"])
def test_a_wrong_checkpoint_or_readout_fails_the_check_against_the_pilot(wrong: str) -> None:
    extract, rng = _script(), np.random.default_rng(2)
    limits = EXTRACT["extract"]["against_pilot"]
    saved = _pilot_like(rng)
    wins = rng.random((400, 49)) < 0.1
    again = {"logits": saved["logits"].copy(), "name_log_probs": saved["name_log_probs"].copy(), "motor_last": saved["hidden_motor"]}
    if wrong == "other_questions":  # Outputs in another order, or of another state.
        again["logits"] = saved["logits"][rng.permutation(400)] * 3
    elif wrong == "names":
        again["name_log_probs"] = saved["name_log_probs"][:, ::-1].copy()
    else:  # Every clear choice moves to another class.
        again["logits"][::2, 11] += 1.0
    assert extract.against_pilot_failures(extract.agreement(saved, again, wins, limits["margin"]), limits)


# --- Copies ------------------------------------------------------------------------------------------------------------------


def test_a_copy_with_the_same_bytes_is_left_alone_and_a_broken_one_never_replaces(tmp_path, monkeypatch) -> None:
    extract = _script()
    source, target = tmp_path / "a.npz", tmp_path / "mirror/a.npz"
    source.write_bytes(b"shard one")
    extract.copy_verified(source, target)
    assert target.read_bytes() == b"shard one"
    stamp = target.stat().st_mtime_ns
    extract.copy_verified(source, target)
    assert target.stat().st_mtime_ns == stamp  # Not written again.

    source.write_bytes(b"shard two")
    monkeypatch.setattr(shutil, "copyfile", lambda _a, b: Path(b).write_bytes(b"broken"))
    with pytest.raises(OSError):
        extract.copy_verified(source, target)
    assert target.read_bytes() == b"shard one" and not list(target.parent.glob(".*.tmp"))


# --- Verification ------------------------------------------------------------------------------------------------------------

HIDDEN = 4


def _fake_extraction(tmp_path):
    """A finished extraction of two small sets with random but consistent shards, as `extract` leaves them."""
    from embodied_rl.b3.scenes import action_offsets_mm
    from embodied_rl.b3.train import load_run_config

    extract = _script()
    config = json.loads(json.dumps(EXTRACT))
    config["extract"]["clips_per_shard"] = 4
    pilot_cfg, cfg = load_run_config(ROOT / "configs/gate_b3_4_pilot.yaml")
    spec, tokens = config["extract"], pilot_cfg["cache"]["tokens_per_clip"]
    out, shards = tmp_path / "run", tmp_path / "run_shards"
    out.mkdir()
    shards.mkdir()
    rng, grid = np.random.default_rng(0), np.array(action_offsets_mm(cfg), dtype=float)
    hashes, sets = {}, {}
    for name, rows in (("train", _rows(10, 3)), ("official", _rows(6, 4))):
        extract.write_jsonl(out / f"questions_{name}.jsonl", rows)
        plan = extract.shard_plan(rows, spec["clips_per_shard"])
        for number, numbers in enumerate(plan):
            n, clips = len(numbers), list(dict.fromkeys(rows[k]["history_id"] for k in numbers))
            logits = rng.normal(size=(n, len(grid)))
            arrays = {
                "offsets": rng.uniform(-144, 144, n), "logits": logits, "class_pushes": grid[logits.argmax(axis=1)],
                "name_log_probs": np.log(rng.dirichlet(np.ones(3), n)), "rows": np.array(numbers),
                "clip_ids": np.array(clips), "clip_tokens": np.zeros((len(clips), tokens, HIDDEN), np.float16),
                "visual_max_difference": np.array(0.0),
                "fingerprint": np.array(extract.shard_fingerprint(name, rows, numbers, spec["layers"], spec["expected_trainable_sha256"])),
                **{f"{p}_{layer}": rng.normal(size=(n, HIDDEN)).astype(np.float16)
                   for p in extract.POSITIONS for layer in ["last", *(f"L{k}" for k in spec["layers"])]},
            }  # fmt: skip
            file = extract.shard_name(name, number)
            extract.save_npz(shards / file, arrays)
            hashes[file] = extract.sha256_file(shards / file)
        sets[name] = {"questions": len(rows), "clips": len({r["history_id"] for r in rows}), "shards": len(plan)}
    extract.write_json(out / "extract.json", {
        "valid": True, "layers": spec["layers"], "hidden_size": HIDDEN, "sets": sets, "shards": hashes,
        "identity": {"trainable_sha256": spec["expected_trainable_sha256"]},
        "official_against_pilot": {"name_agreement": 1.0, "clear_class_agreement": 1.0, "success_pilot": 0.13,
                                   "success_now": 0.13, "mean_logit_difference": 0.0},
    })  # fmt: skip
    return extract, config, pilot_cfg, cfg, out, shards


def test_verification_accepts_a_complete_extraction(tmp_path, monkeypatch) -> None:
    extract, config, pilot_cfg, cfg, out, shards = _fake_extraction(tmp_path)
    assert extract.verification_errors(config, pilot_cfg, cfg, out, shards) == []
    monkeypatch.setattr(extract, "load_extract_config", lambda _path: (config, pilot_cfg, cfg))
    extract.verify(argparse.Namespace(config=CONFIG, out_dir=out, shard_dir=shards))
    assert json.loads((out / "extract_verification.json").read_text(encoding="utf-8"))["valid"] is True


def _resave(extract, shards: Path, file: str, report: Path, **changes) -> None:
    """Change a shard and give it its new hash in extract.json, so only the content check can find it."""
    arrays = extract.load_outputs(shards / file)
    extract.save_npz(shards / file, {**arrays, **changes})
    content = json.loads(report.read_text(encoding="utf-8"))
    content["shards"][file] = extract.sha256_file(shards / file)
    extract.write_json(report, content)


@pytest.mark.parametrize("damage", ["missing", "bytes", "fingerprint", "class_push", "not_finite", "shape", "other_rows",
                                   "dropped_question", "layers", "agreement", "no_report"])  # fmt: skip
def test_verification_refuses_every_damage(tmp_path, monkeypatch, damage: str) -> None:
    extract, config, pilot_cfg, cfg, out, shards = _fake_extraction(tmp_path)
    file, report = "train_0001.npz", out / "extract.json"
    arrays = extract.load_outputs(shards / file)
    if damage == "missing":
        (shards / file).unlink()
    elif damage == "bytes":
        extract.save_npz(shards / file, {**arrays, "offsets": arrays["offsets"] + 1})
    elif damage == "fingerprint":
        _resave(extract, shards, file, report, fingerprint=np.array("another state"))
    elif damage == "class_push":
        _resave(extract, shards, file, report, class_pushes=arrays["class_pushes"][::-1].copy())
    elif damage == "not_finite":
        _resave(extract, shards, file, report, motor_L24=np.full_like(arrays["motor_L24"], np.nan))
    elif damage == "shape":
        _resave(extract, shards, file, report, clip_tokens=arrays["clip_tokens"][:, :10])
    elif damage == "other_rows":
        _resave(extract, shards, file, report, rows=arrays["rows"][::-1].copy())
    elif damage == "dropped_question":
        rows = extract.read_jsonl(out / "questions_train.jsonl")
        extract.write_jsonl(out / "questions_train.jsonl", rows[:-1])
    elif damage in ("layers", "agreement", "no_report"):
        content = json.loads(report.read_text(encoding="utf-8"))
        if damage == "layers":
            content["layers"] = [16]
        elif damage == "agreement":
            content["official_against_pilot"]["clear_class_agreement"] = 0.9
        else:
            content["valid"] = False
        extract.write_json(report, content)
    assert extract.verification_errors(config, pilot_cfg, cfg, out, shards)
    monkeypatch.setattr(extract, "load_extract_config", lambda _path: (config, pilot_cfg, cfg))
    with pytest.raises(SystemExit):
        extract.verify(argparse.Namespace(config=CONFIG, out_dir=out, shard_dir=shards))
