"""B3.4-2B-R, step 3: offline motor decoders (src/embodied_rl/b3/decoders.py and scripts/b3_4_decoders.py).

The array code on small synthetic worlds, the config against the pilot and the design, and both commands on a fake
readout. The evaluation needs the registered validation labels and is skipped where the dataset is not there.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

from embodied_rl.b3 import decoders as dec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

CONFIG = ROOT / "configs/gate_b3_4_decoders.yaml"
DECODERS = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
PILOT = yaml.safe_load((ROOT / "configs/gate_b3_4_pilot.yaml").read_text(encoding="utf-8"))
EXTRACT = yaml.safe_load((ROOT / "configs/gate_b3_4_extract.yaml").read_text(encoding="utf-8"))
GRID = np.arange(-144, 145, 6, dtype=float)


def _script():
    import importlib

    return importlib.import_module("b3_4_decoders")


# --- The config ------------------------------------------------------------------------------------------------------------


def test_the_config_reads_the_registered_readout() -> None:
    assert DECODERS["expected_trainable_sha256"] == EXTRACT["extract"]["expected_trainable_sha256"]
    assert Path(DECODERS["extract_config"]).name == "gate_b3_4_extract.yaml"
    assert (ROOT / DECODERS["design"]).exists()
    names = {f"{p}_{layer}" for p in ("name", "motor") for layer in ["last", *(f"L{k}" for k in EXTRACT["extract"]["layers"])]}
    assert all(set(keys) <= names for keys in DECODERS["features"].values())
    assert set(DECODERS["features"]["D4"]) == names and DECODERS["features"]["R1"] == ["name_L16"]


def test_the_new_head_is_the_pilots() -> None:
    head, training = DECODERS["pilot_head"], PILOT["training"]
    assert head["latent_dim"] == PILOT["policy"]["motor_latent_dim"]
    assert head["offset_scale_mm"] == PILOT["policy"]["offset_scale_mm"]
    assert head["lr"] == training["lr_motor_head"] and head["weight_decay"] == training["weight_decay"]
    assert head["grad_clip"] == training["grad_clip"]
    assert head["offset_weight"] == training["loss_offset_weight"] and head["smooth_l1_beta"] == training["smooth_l1_beta"]


def test_the_penalties_are_those_of_the_design() -> None:
    core, full = dec.lambda_grid(DECODERS["ridge"])
    assert core == pytest.approx([10.0**x for x in np.arange(-3, 1.01, 0.5)])
    assert full == pytest.approx([10.0**x for x in np.arange(-4, 2.01, 0.5)])
    assert DECODERS["decision"]["thresholds"] == [0.25, 0.40, 0.60]
    assert DECODERS["cv"]["folds"] == 5 and DECODERS["seed"] == 101 and DECODERS["cv"]["primary_margin"] == 0.01


# --- Folds, grid and summaries -----------------------------------------------------------------------------------------


def test_folds_keep_every_scene_whole_and_are_balanced() -> None:
    scenes = np.repeat([f"s{i:03d}" for i in range(100)], 6)
    folds = dec.scene_folds(scenes, 5, 101)
    assert all(len(set(folds[scenes == s])) == 1 for s in set(scenes))
    assert np.bincount(folds).tolist() == [120] * 5
    assert np.array_equal(folds, dec.scene_folds(scenes, 5, 101))


def test_snapping_follows_the_rule_of_b2() -> None:
    from embodied_rl.b2.evaluate import snap_offset_mm_to_grid

    pushes = np.r_[np.random.default_rng(0).uniform(-200, 200, 500), [3.0, -3.0, 9.0, -147.0, 0.0]]
    expected = [snap_offset_mm_to_grid(p, GRID)[0] for p in pushes]
    assert dec.snap_to_grid(pushes, GRID).tolist() == expected


def test_the_visual_summary_keeps_the_rows() -> None:
    script = _script()
    spec = DECODERS["visual"]
    t, r, c = np.meshgrid(np.arange(4), np.arange(12), np.arange(12), indexing="ij")
    value = (100 * t + r + 0.01 * c).reshape(576)
    tokens = np.stack([value, -value], axis=-1)[None].astype(np.float32)  # one clip, hidden size 2
    summary = script.visual_summary(tokens, spec).reshape(1, 2, 12, 2)
    column_mean = 0.01 * 5.5
    assert summary[0, 0, :, 0] == pytest.approx(300 + np.arange(12) + column_mean, abs=0.1)
    assert summary[0, 1, :, 0] == pytest.approx(np.full(12, 300.0), abs=0.1)
    assert summary[0, 0, :, 1] == pytest.approx(-(300 + np.arange(12) + column_mean), abs=0.1)


# --- Ridge and PCA ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n, d", [(80, 10), (10, 80)])
def test_ridge_gives_the_closed_form_in_primal_and_dual(n: int, d: int) -> None:
    rng = np.random.default_rng(1)
    X = dec.standardize(rng.normal(size=(n, d)))[0]
    Y = rng.normal(size=(n, 3))
    new = rng.normal(size=(5, d)).astype(np.float32)
    model = dec.Ridge(X, Y, [0.1, 3.0])
    for lam in (0.1, 3.0):
        x, y = X.astype(float), Y - Y.mean(axis=0)
        weights = np.linalg.solve(x.T @ x + lam * np.trace(x.T @ x) / n * np.eye(d), x.T @ y)
        assert model.predict(new, lam) == pytest.approx(new @ weights + Y.mean(axis=0), rel=1e-5, abs=1e-8)


def test_pca_is_fitted_on_the_training_part_and_is_repeatable() -> None:
    rng = np.random.default_rng(2)
    train, other = rng.normal(size=(60, 40)), rng.normal(size=(7, 40))
    first = dec.pca(train, [other], 5, 101)
    again = dec.pca(train, [other], 5, 101)
    assert first[0].shape == (60, 5) and first[1].shape == (7, 5)
    assert np.array_equal(first[1], again[1])
    assert first[0].mean(axis=0) == pytest.approx(np.zeros(5), abs=1e-4)


def test_pca_keeps_no_axis_without_variance() -> None:
    rng = np.random.default_rng(2)
    train, other = rng.normal(size=(10, 40)), rng.normal(size=(7, 40))
    fitted, projected = dec.pca(train, [other], 20, 101)
    assert fitted.shape == (10, 9) and projected.shape == (7, 9)
    assert fitted.std(axis=0).min() > 0.1


# --- The decoders on a small world ---------------------------------------------------------------------------------------


def _world(n: int = 600, d: int = 12, seed: int = 0) -> tuple[np.ndarray, dec.Labels]:
    """Features that hold the motion and the push linearly; the winning pushes lie around the target."""
    rng = np.random.default_rng(seed)
    up = rng.random(n) < 0.5
    answer = rng.integers(0, 3, n)
    target = np.where(up, 1, -1) * (30 + 35 * answer) + rng.normal(0, 3, n)
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[:, 0] += 3 * np.where(up, 1, -1)
    X[:, 1] = target / 50 + rng.normal(0, 0.05, n)
    X[:, 2] = answer + rng.normal(0, 0.05, n)
    wins = np.abs(GRID[None, :] - target[:, None]) <= 9
    return X, dec.Labels(wins=wins, target_mm=target, up=up, answer=answer)


def test_the_ridge_decoders_find_a_linear_world() -> None:
    X, labels = _world()
    train, test = np.arange(400), np.arange(400, 600)
    out = dec.conditional_ridge(X[train], labels.take(train), X[test], [0.01], [0.001])
    assert (out.up[0.01] == labels.up[test]).mean() > 0.95
    assert dec.success_of(labels.wins[test], dec.snap_to_grid(out.pushes(0.01, 0.001), GRID)).mean() > 0.8
    classes = dec.class_ridge(X[train], labels.take(train), X[test], [0.001])[0.001]
    assert dec.success_of(labels.wins[test], classes).mean() > 0.3


def test_the_fixed_pushes_follow_zone_and_motion() -> None:
    _, labels = _world()
    table = dec.fixed_pushes(labels)
    assert table.shape == (3, 2)
    assert all(GRID[table[answer, 1]] > 0 > GRID[table[answer, 0]] for answer in range(3))


def test_the_new_head_and_the_mlp_learn_the_world() -> None:
    X, labels = _world(n=900)
    train, test = np.arange(700), np.arange(700, 900)
    head = {**DECODERS["pilot_head"], "epochs": 30, "lr": 3e-3}
    classes = dec.train_pilot_head(X[train], labels.take(train), X[test], GRID, head, 101)
    assert dec.success_of(labels.wins[test], classes).mean() > 0.3
    mlp = {**DECODERS["mlp"], "pca_components": 8, "hidden": 32, "epochs": 40}
    up, pushes = dec.train_mlp(X[train], labels.take(train), X[test], mlp, 1e-4, 101)
    assert (up == labels.up[test]).mean() > 0.9
    assert dec.success_of(labels.wins[test], dec.snap_to_grid(pushes, GRID)).mean() > 0.3


# --- Choosing and deciding ---------------------------------------------------------------------------------------------------


CORE, FULL = dec.lambda_grid(DECODERS["ridge"])


def _scores(peak: float) -> dict[float, float]:
    return {lam: -abs(np.log10(lam) - peak) for lam in FULL}


@pytest.mark.parametrize(
    "peak, chosen, extended, at_edge",
    [(-1.0, 0.1, False, False), (-3.5, 10**-3.5, True, False), (-6.0, 1e-4, True, True), (1.5, 10**1.5, True, False), (5.0, 100.0, True, True)],
)
def test_the_penalty_grid_grows_once_on_the_side_of_its_edge(peak: float, chosen: float, extended: bool, at_edge: bool) -> None:
    found = dec.choose_lambda(_scores(peak), CORE, FULL, 2)
    assert found["lambda"] == pytest.approx(chosen)
    assert (found["extended"], found["still_at_edge"]) == (extended, at_edge)


def test_a_tie_goes_to_the_larger_penalty() -> None:
    assert dec.choose_lambda({lam: 0.5 for lam in FULL}, CORE, FULL, 2)["lambda"] == CORE[-1] * 10 ** 1.0


def test_the_simpler_decoder_wins_within_one_point() -> None:
    cv = {"D1": 0.20, "D3": 0.371, "D2": 0.30, "D4": 0.380, "D5": 0.385, "D6": 0.37}
    assert dec.choose_primary(cv, 0.01) == "D4"  # D3 is 1.4 points below the best, D4 0.5.
    assert dec.choose_primary({**cv, "D3": 0.376}, 0.01) == "D3"
    assert dec.choose_primary({**cv, "D3": 0.375}, 0.01) == "D4"  # Exactly one point is not less than one point.


def _success(mean: float, low: float, high: float) -> dict:
    return {"mean": mean, "interval_95": [low, high]}


@pytest.mark.parametrize(
    "success, quartets, motion, band, borderline",
    [
        (_success(0.20, 0.17, 0.23), True, True, "visual_tokens", False),
        (_success(0.33, 0.30, 0.36), True, True, "conditional", False),
        (_success(0.27, 0.24, 0.30), True, True, "visual_tokens", True),
        (_success(0.45, 0.42, 0.48), True, True, "integration", False),
        (_success(0.42, 0.39, 0.45), True, True, "conditional", True),
        (_success(0.45, 0.42, 0.48), True, False, "conditional", False),
        (_success(0.70, 0.66, 0.74), True, True, "abc", False),
        (_success(0.70, 0.66, 0.74), False, True, "integration", False),
        (_success(0.70, 0.66, 0.74), False, False, "conditional", False),
        (_success(0.40, 0.40, 0.43), True, True, "integration", False),  # Half open: 40% lies in [40%; 60%).
    ],
)
def test_the_decision_rule(success: dict, quartets: bool, motion: bool, band: str, borderline: bool) -> None:
    found = dec.decide(success, quartets, motion, DECODERS["decision"]["thresholds"])
    assert (found["band"], found["borderline"]) == (band, borderline)


# --- Both commands on a fake readout -----------------------------------------------------------------------------------------

HIDDEN = 8
FEATURES = ("motor_last", "name_last", "motor_L16", "name_L16", "motor_L24", "name_L24")


def _train_rows(rng: np.random.Generator) -> list[dict]:
    rows = []
    for scene in [f"train_relation_{i:05d}" for i in range(24)] + [f"train_distractor_{i:05d}" for i in range(6)]:
        for motion in ("down", "up"):
            for kind, answer in (("relation", 0), ("relation", 2), ("color", 1), ("place", int(rng.integers(3)))):
                target = (1 if motion == "up" else -1) * (30 + 35 * answer)
                wins = (np.abs(GRID - target) <= 9).tolist()
                rows.append({"history_id": f"{scene}_a0_{motion}", "text": f"{kind} {answer}", "scene_id": scene, "motion": motion,
                             "kind": kind, "answer": answer, "wins": wins, "target_mm": float(target)})  # fmt: skip
    return rows


def _official_rows(items: list) -> list[dict]:
    from embodied_rl.b3.dataset import winning_actions
    from embodied_rl.b3.scores import regression_target_mm
    from embodied_rl.b3.train import load_run_config

    _, cfg = load_run_config(ROOT / "configs/gate_b3_4_pilot.yaml")
    return [
        {"history_id": item.history_id, "text": "", "scene_id": item.scene["scene_id"], "motion": item.motion,
         "kind": "relation", "answer": item.question["answer"], "color": item.question.get("color"),
         "direction": item.question.get("direction"), "held_out": item.question.get("held_out"),
         "wins": winning_actions(cfg, item.scene, item.motion, item.question["answer"]).tolist(),
         "target_mm": regression_target_mm(cfg, item.scene, item.motion, item.question["answer"])}
        for item in items
    ]  # fmt: skip


def _write_set(extract, run: Path, shards: Path, name: str, rows: list[dict], n_shards: int, rng) -> dict[str, str]:
    extract.write_jsonl(run / f"questions_{name}.jsonl", rows)
    up = np.array([r["motion"] == "up" for r in rows])
    target = np.array([r["target_mm"] for r in rows])
    clips = list(dict.fromkeys(r["history_id"] for r in rows))
    hashes = {}
    for number, part in enumerate(np.array_split(np.arange(len(clips)), n_shards)):
        own = {clips[i] for i in part}
        numbers = [k for k, r in enumerate(rows) if r["history_id"] in own]
        features = {key: rng.normal(size=(len(numbers), HIDDEN)).astype(np.float16) for key in FEATURES}
        features["motor_last"][:, 0] += np.where(up[numbers], 2, -2).astype(np.float16)
        features["motor_last"][:, 1] = (target[numbers] / 50).astype(np.float16)
        arrays = {
            **features, "rows": np.array(numbers), "class_pushes": rng.choice(GRID, len(numbers)),
            "clip_ids": np.array([clips[i] for i in part]),
            "clip_tokens": rng.normal(size=(len(part), 576, HIDDEN)).astype(np.float16),
        }  # fmt: skip
        file = f"{name}_{number:04d}.npz"
        extract.save_npz(shards / file, arrays)
        hashes[file] = extract.sha256_file(shards / file)
    return hashes


@pytest.fixture
def readout(tmp_path, monkeypatch):
    """A fake readout, a config that reads it, and a pilot config with fewer bootstrap draws."""
    from embodied_rl.b3.train import load_labels

    extract, script = __import__("b3_4_extract"), _script()
    monkeypatch.chdir(ROOT)
    _, pilot_cfg, cfg = extract.load_extract_config(ROOT / "configs/gate_b3_4_extract.yaml")
    pilot_cfg = {**pilot_cfg, "evaluation": {**pilot_cfg["evaluation"], "n_bootstrap": 200}}
    try:
        scenes = {split: load_labels(pilot_cfg, cfg, split) for split in ("train", "val")}
    except FileNotFoundError:
        pytest.skip("The B3 dataset is not here.")
    items = __import__("b3_4_pilot").evaluation_sets(pilot_cfg, scenes)["official"]
    rng = np.random.default_rng(3)
    run, shards = tmp_path / "readout", tmp_path / "readout_shards"
    run.mkdir()
    shards.mkdir()
    hashes = {
        **_write_set(extract, run, shards, "train", _train_rows(rng), 2, rng),
        **_write_set(extract, run, shards, "official", _official_rows(items), 2, rng),
    }
    extract.write_json(run / "extract.json", {"valid": True, "hidden_size": HIDDEN, "shards": hashes,
                                               "identity": {"trainable_sha256": DECODERS["expected_trainable_sha256"]}})  # fmt: skip
    extract.write_json(run / "extract_verification.json", {"valid": True, "errors": []})
    config = {
        **DECODERS, "extract_run": str(run),
        "pilot_head": {**DECODERS["pilot_head"], "epochs": 2}, "mlp": {**DECODERS["mlp"], "epochs": 2},
    }  # fmt: skip
    config_path = tmp_path / "decoders.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(script, "load_extract_config", lambda _path: ({}, pilot_cfg, cfg))
    args = argparse.Namespace(config=config_path, out_dir=tmp_path / "out", threads=1, rehearsal_shards=None, only=None)
    return script, args


def test_select_then_evaluate_once(readout) -> None:
    script, args = readout
    script.select(args)
    selection = json.loads((args.out_dir / "selection.json").read_text(encoding="utf-8"))
    assert selection["primary"] in dec.SIMPLICITY and not selection["rehearsal"]
    assert selection["questions"] == {"train": 240, "scored": 96, "scenes": 30}
    assert set(selection["decoders"]) == {"D0", *dec.SIMPLICITY, "R1", "O0"}
    assert selection["decoders"]["D3"]["cv_motion_accuracy"]["mean"] > 0.9

    script.evaluate(args)
    report = json.loads((args.out_dir / "decoders.json").read_text(encoding="utf-8"))
    assert report["primary"] == selection["primary"] and report["decision"]["band"] in dec.BANDS
    assert set(report["summary"]) == {"D0", *dec.SIMPLICITY, "R1", "D3_true_motion", "O0_predicted_motion", "O0_true_motion"}
    assert report["decoders"]["D3"]["success"]["n"] == 4800
    with pytest.raises(SystemExit, match="measured once"):
        script.evaluate(args)


def test_evaluate_refuses_a_changed_config_or_a_rehearsal(readout) -> None:
    script, args = readout
    script.select(args)
    args.config.write_text(args.config.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="changed since the selection"):
        script.evaluate(args)

    rehearsal = argparse.Namespace(**{**vars(args), "out_dir": args.out_dir.parent / "rehearsal", "rehearsal_shards": 1, "only": "D1,D3"})
    script.select(rehearsal)
    found = json.loads((rehearsal.out_dir / "selection_rehearsal.json").read_text(encoding="utf-8"))
    assert found["rehearsal"] and found["primary"] is None and set(found["decoders"]) == {"D0", "D1", "D3", "O0"}
    with pytest.raises(SystemExit, match="no selection.json"):
        script.evaluate(rehearsal)
