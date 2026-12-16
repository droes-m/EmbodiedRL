"""Gate B3 training and evaluation with a tiny language model, on a small real dataset."""

from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from test_b2_policy import _WhitespaceTokenizer  # noqa: E402

from embodied_rl.b1.model import build_visual_projector  # noqa: E402
from embodied_rl.b3 import features as features_module  # noqa: E402
from embodied_rl.b3.checkpoints import find_checkpoint, mirror_run, write_checkpoint  # noqa: E402
from embodied_rl.b3.control import ControlStream, control_scenes, run_control  # noqa: E402
from embodied_rl.b3.dataset import collect_split, dataset_dir, quartets, read_jsonl, winning_actions  # noqa: E402
from embodied_rl.b3.determinism import measure_determinism  # noqa: E402
from embodied_rl.b3.evaluate import (  # noqa: E402
    NO_INSTRUCTION,
    evaluate_final,
    make_predictor,
    video_of_other_motion,
)
from embodied_rl.b3.features import encode_split, load_features  # noqa: E402
from embodied_rl.b3.projector import build_strip_projector  # noqa: E402
from embodied_rl.b3.questions import format_instruction  # noqa: E402
from embodied_rl.b3.scenes import action_offsets_mm, dataset_hash  # noqa: E402
from embodied_rl.b3.scores import (  # noqa: E402
    GROUPS,
    GROUPS_PER_SCENE,
    direction_habits,
    first_scenes,
    group_rows,
    make_items,
    mean_with_interval,
    order_only_offsets,
    paired_difference,
    regression_target_mm,
    score_items,
    summarize,
)
from embodied_rl.b3.train import QuestionStream, build_policy, load_labels, load_run_config, train_b3_policy  # noqa: E402
from embodied_rl.b3.verify import verify_run  # noqa: E402

RUN_CFG, CFG = load_run_config("configs/gate_b3_pilot.yaml")
D_VIS = 16
NEEDS_PILOT_DATA = pytest.mark.skipif(
    not dataset_dir(CFG).exists(), reason="The pilot dataset is not on this machine"
)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("b3")
    collect_split(CFG, "train", out_dir=out_dir, relation_scenes=8, distractor_scenes=4, workers=1)
    collect_split(CFG, "val", out_dir=out_dir, relation_scenes=3, distractor_scenes=2, workers=1)
    return out_dir


@pytest.fixture(scope="module")
def train_scenes(dataset: Path) -> list[dict]:
    return read_jsonl(dataset / "splits" / "train" / "labels.jsonl")


@pytest.fixture(scope="module")
def val_scenes(dataset: Path) -> list[dict]:
    return read_jsonl(dataset / "splits" / "val" / "labels.jsonl")


def _random_features(scenes: list[dict], seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    ids = [h for s in scenes for a in s["arrangements"] for h in a["history_ids"].values()]
    return {h: rng.standard_normal((180, D_VIS)).astype(np.float16) for h in ids}


def _tiny_run_cfg() -> dict:
    run_cfg = copy.deepcopy(RUN_CFG)
    run_cfg["model"].update(hidden_size=32, projector_mid_dim=16, motor_latent_dim=16)
    run_cfg["model"]["motor_lora"].update(layers=[0, 1], r=4, alpha=8)
    run_cfg["training"].update(total_updates=4, checkpoint_every_updates=2, log_every_updates=1)
    run_cfg["evaluation"].update(
        primary_relation_scenes=2,
        curve_updates=[2],
        curve_change_from=2,
        curve_val_scenes=2,
        curve_train_scenes=2,
        curve_control_scenes=2,
        diagnostic_relation_scenes=2,
        diagnostic_distractor_scenes=2,
        contrast_relation_scenes=1,
        n_bootstrap=20,
    )
    return run_cfg


def _tiny_policy(run_cfg: dict):
    torch.manual_seed(7)
    llm = transformers.Qwen3ForCausalLM(
        transformers.Qwen3Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=512,
        )
    )
    return build_policy(
        run_cfg, CFG, d_vis=D_VIS, device="cpu", llm_override=llm, tokenizer_override=_WhitespaceTokenizer()
    )


# --- Config -------------------------------------------------------------------------------------------------------


def test_pilot_keeps_the_model_and_learning_rates_of_the_scale_run() -> None:
    scale = yaml.safe_load(Path("configs/gate_b2_2_scale.yaml").read_text())
    for key, value in RUN_CFG["model"].items():
        assert scale["model"][key] == value, key
    same = ("lr_projector", "lr_motor_head", "lr_motor_lora", "weight_decay", "warmup_ratio", "grad_clip")
    for key in (*same, "loss_offset_weight", "smooth_l1_beta", "total_updates"):
        assert scale["training"][key] == RUN_CFG["training"][key], key
    old_size, new_size = (c["training"]["micro_batch"] * c["training"]["grad_accum"] for c in (scale, RUN_CFG))
    assert old_size == new_size


def test_labels_must_be_the_registered_ones(dataset: Path) -> None:
    with pytest.raises(ValueError, match="registered"):
        load_labels(RUN_CFG, CFG, "train", out_dir=dataset)


@NEEDS_PILOT_DATA
def test_the_pilot_dataset_on_disk_is_the_registered_one() -> None:
    assert len(load_labels(RUN_CFG, CFG, "train")) == 1500
    assert len(load_labels(RUN_CFG, CFG, "val")) == 600


# --- Features and projector -----------------------------------------------------------------------------------------


class _FakeEncoder:
    """Gives every patch its number, so a token tells which patches it comes from."""

    calls = 0

    def __call__(self, video):
        self.calls += 1
        patches = torch.arange(4 * 24 * 24, dtype=torch.float32)
        return patches[None, :, None].expand(len(video), -1, 1024)


@pytest.fixture
def encoded(dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the dataset with features of the val split."""
    out_dir = Path(shutil.copytree(dataset, tmp_path / "data"))
    encoder = _FakeEncoder()
    monkeypatch.setattr(features_module, "load_encoder", lambda cfg, device: encoder)
    for _ in range(2):
        index = encode_split(CFG, "val", device="cpu", out_dir=out_dir, batch_size=3)
    assert encoder.calls == 8 and index["shape"] == [22, 180, 1024]  # 3 x 6 + 2 x 2 clips, encoded once
    return out_dir


def test_features_belong_to_the_clips_of_the_manifest(encoded: Path) -> None:
    features, _ = load_features(CFG, "val", out_dir=encoded)
    assert list(features) == [r["history_id"] for r in read_jsonl(encoded / "splits" / "val" / "manifest.jsonl")]
    # Token 147 is row 1, column 18 of the strip: the mean of 2 x 1 patches of the last time step.
    assert features["val_relation_00000_a0_down"][147, 0] == np.float16(3 * 576 + 2.5 * 24 + 18)


@pytest.mark.parametrize("damage", ["swapped_ids", "double_id", "other_encoder", "other_values"])
def test_damaged_features_are_refused(encoded: Path, damage: str) -> None:
    folder = encoded / "features" / "val_plus_strip_12x3"
    index = json.loads((folder / "index.json").read_text())
    ids = index["clip_ids"]
    if damage == "swapped_ids":
        ids[0], ids[1] = ids[1], ids[0]
    elif damage == "double_id":
        ids[1] = ids[0]
    elif damage == "other_encoder":
        index["encoder"] = "another checkpoint"
    else:
        array = np.load(folder / "features.npy")
        array[0, 0, 0] += 1
        np.save(folder / "features.npy", array)
    (folder / "index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="The feature"):
        load_features(CFG, "val", out_dir=encoded)


def test_encoding_refuses_other_frames(dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_dir = Path(shutil.copytree(dataset, tmp_path / "data"))
    monkeypatch.setattr(features_module, "load_encoder", lambda cfg, device: _FakeEncoder())
    clips = out_dir / "splits" / "val" / "clips"
    shutil.copyfile(clips / "val_relation_00000_a0_up.npz", clips / "val_relation_00000_a0_down.npz")
    with pytest.raises(ValueError, match="do not match the manifest"):
        encode_split(CFG, "val", device="cpu", out_dir=out_dir)


def test_strip_projector_keeps_the_old_grid_and_gives_every_strip_token_its_own_place() -> None:
    sizes = {"mid_dim": 8, "n_time": 4, "pool_grid": 6, "target_rms": 0.02}
    torch.manual_seed(3)
    old = build_visual_projector(D_VIS, 32, **sizes)
    torch.manual_seed(3)
    new = build_strip_projector(D_VIS, 32, **sizes)
    tokens = torch.randn(2, 180, D_VIS)
    assert torch.equal(new(tokens)[:, :144], old(tokens[:, :144].reshape(2, 4, 6, 6, D_VIS)))
    same_content = new(torch.ones(1, 180, D_VIS))[0]
    assert len(torch.unique(same_content, dim=0)) == 180
    with pytest.raises(ValueError, match="144 tokens"):
        new(tokens[:, :144])


# --- Training questions ---------------------------------------------------------------------------------------------


def test_stream_asks_two_different_answers_and_never_a_held_out_relation(train_scenes: list[dict]) -> None:
    stream = QuestionStream(train_scenes, CFG, RUN_CFG["training"])
    scenes = {s["scene_id"]: s for s in train_scenes}
    clips = Counter()
    for number in range(1, 13):
        plan = stream.update(number)
        assert [len(m) for m in plan.microbatches] == [8, 8] and plan.n_valid_decisions == 16
        for microbatch in plan.microbatches:
            for first, second in zip(microbatch[::2], microbatch[1::2], strict=True):
                assert first.history_id == second.history_id and first.goal_idx != second.goal_idx
                clips[first.history_id] += 1
            for d in microbatch:
                assert "above the purple" not in d.instruction and "below the green" not in d.instruction
                wins = winning_actions(CFG, scenes[d.root_id], d.variant_dir, d.goal_idx)
                assert any(d.action_success) and list(d.action_success) == wins.tolist()
    assert set(clips.values()) == {4} and len(clips) == 24  # 12 updates x 8 clips = 4 full epochs


def test_both_languages_get_the_same_clips_and_the_same_questions(train_scenes: list[dict]) -> None:
    natural = QuestionStream(train_scenes, CFG, RUN_CFG["training"])
    swapped = QuestionStream(train_scenes, CFG, {**RUN_CFG["training"], "language": "swapped"})
    for number in (5, 1):  # The order of asking must not matter.
        for a, b in zip(natural.update(number).microbatches, swapped.update(number).microbatches, strict=True):
            for x, y in zip(a, b, strict=True):
                assert x.instruction != y.instruction
                assert {**vars(x), "instruction": ""} == {**vars(y), "instruction": ""}


def test_question_kinds_follow_the_mix(train_scenes: list[dict]) -> None:
    relation_scenes = [s for s in train_scenes if s["kind"] == "relation"]
    stream = QuestionStream(relation_scenes, CFG, RUN_CFG["training"])
    words = Counter()
    for number in range(1, 151):
        for microbatch in stream.update(number).microbatches:
            for d in microbatch:
                relation = any(word in d.instruction for word in ("above", "below"))
                place = any(f"{word} zone" in d.instruction for word in ("bottom", "middle", "top"))
                words["relation" if relation else "place" if place else "color"] += 1
    shares = {kind: count / words.total() for kind, count in words.items()}
    assert shares == pytest.approx(RUN_CFG["training"]["question_mix"], abs=0.04)


def test_stream_refuses_a_held_out_relation(val_scenes: list[dict]) -> None:
    with pytest.raises(ValueError, match="held-out"):
        QuestionStream(val_scenes, CFG, RUN_CFG["training"])


@NEEDS_PILOT_DATA
def test_regression_targets_always_win_also_when_the_winning_pushes_have_a_gap() -> None:
    val = {s["scene_id"]: s for s in load_labels(RUN_CFG, CFG, "val")}
    grid = np.array(action_offsets_mm(CFG))
    scene = val["val_relation_00054"]
    place = next(p for p in range(3) if grid[winning_actions(CFG, scene, "down", p)].tolist() == [-120, -114, -102, -96])
    assert regression_target_mm(CFG, scene, "down", place) == -102  # The mean, -108 mm, is a miss.
    moved = 0
    for item in make_items(first_scenes(list(val.values()), "relation", 200), kinds=("relation",)):
        wins = winning_actions(CFG, item.scene, item.motion, item.question["answer"])
        target = regression_target_mm(CFG, item.scene, item.motion, item.question["answer"])
        assert score_items(CFG, [item], np.array([target]))[0]["success"]
        moved += target != grid[wins].mean()
    assert moved == 21


# --- Scores -----------------------------------------------------------------------------------------------------------


def _pushes(items: list, choose_place) -> np.ndarray:
    """A policy with perfect aim. `choose_place(item, colors)` gives `(place, motion)`."""
    grid = np.array(action_offsets_mm(CFG))
    offsets = []
    for item in items:
        place, motion = choose_place(item, item.scene["arrangements"][item.arrangement]["colors"])
        wins = grid[winning_actions(CFG, item.scene, motion, place)]
        offsets.append(float(wins[len(wins) // 2]))
    return np.array(offsets)


def _next_to(colors: list[str], color: str, direction: str) -> int:
    return min(2, max(0, colors.index(color) + (1 if direction == "above" else -1)))


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        ("perfect", {"quartets_known": 1.0, "quartets_new": 1.0, "color_and_motion": 1.0, "same_clip": 1.0}),
        # This one completes every known quartet, so that score alone does not prove that the colour word is used.
        ("always_the_third_colour", {"quartets_known": 1.0, "quartets_new": 0.0, "color_and_motion": 0.0, "same_clip": 0.0}),
        ("always_green", {"quartets_known": 0.0, "quartets_new": 0.5, "color_and_motion": 0.0, "same_clip": 0.0}),
        ("ignores_direction", {"quartets_known": 0.0, "quartets_new": 0.0, "same_clip": 0.0}),
        ("ignores_motion", {"quartets_known": 0.5, "quartets_new": 0.5, "color_and_motion": 0.0, "both_motions": 0.0}),
    ],
)
def test_no_shortcut_passes_every_group_score(val_scenes: list[dict], policy: str, expected: dict[str, float]) -> None:
    def choose(item, colors: list[str]) -> tuple[int, str]:
        question = item.question
        if policy == "always_the_third_colour":
            return _next_to(colors, next(c for c in colors if c not in ("green", "purple")), question["direction"]), item.motion
        if policy == "always_green":
            return _next_to(colors, "green", question["direction"]), item.motion
        if policy == "ignores_direction":
            return _next_to(colors, question["color"], "above"), item.motion
        return question["answer"], "down" if policy == "ignores_motion" else item.motion

    items = make_items([s for s in val_scenes if s["kind"] == "relation"], kinds=("relation",))
    groups = group_rows(CFG, score_items(CFG, items, _pushes(items, choose)))
    assert {name: len(rows) for name, rows in groups.items()} == {name: 3 * n for name, n in GROUPS_PER_SCENE.items()}
    for name, value in expected.items():
        assert np.mean([row["success"] for row in groups[name]]) == value, name


def test_direction_habit_is_visible_for_the_held_out_relations_only(val_scenes: list[dict]) -> None:
    def habit(item, colors: list[str]) -> tuple[int, str]:
        trained = {"green": "above", "purple": "below"}.get(item.question["color"], item.question["direction"])
        return _next_to(colors, item.question["color"], trained), item.motion

    items = make_items([s for s in val_scenes if s["kind"] == "relation"], kinds=("relation",))
    for name, score in direction_habits(CFG, score_items(CFG, items, _pushes(items, habit))).items():
        assert score["held_out"] == (name in ("above_purple", "below_green"))
        assert (score["opposite_zone"], score["success"]) == ((1.0, 0.0) if score["held_out"] else (0.0, 1.0)), name


def test_a_question_that_is_scored_twice_is_refused(val_scenes: list[dict]) -> None:
    items = make_items(val_scenes[-1:], kinds=("relation",))
    records = score_items(CFG, items, np.zeros(len(items)))
    records[1] = {**records[0]}
    with pytest.raises(ValueError, match="twice"):
        group_rows(CFG, records)


def test_quartets_from_records_match_the_dataset(val_scenes: list[dict]) -> None:
    items = make_items(val_scenes)
    groups = group_rows(CFG, score_items(CFG, items, np.zeros(len(items))))
    for name, is_new in (("quartets_new", True), ("quartets_known", False)):
        expected = {(s["scene_id"], q["color"]) for s in val_scenes for q in quartets(CFG, s) if q["is_new"] == is_new}
        assert Counter((row["scene_id"], row["group"][2]) for row in groups[name]) == {key: 2 for key in expected}


def test_scores_agree_with_the_winning_actions(val_scenes: list[dict]) -> None:
    items = make_items(val_scenes)
    grid = action_offsets_mm(CFG)
    pushes = np.random.default_rng(0).integers(len(grid), size=len(items))
    records = score_items(CFG, items, np.array(grid)[pushes] + 2.0)  # 2 mm off the grid must round back.
    for item, push, record in zip(items, pushes, records, strict=True):
        wins = winning_actions(CFG, item.scene, item.motion, item.question["answer"])
        assert record["success"] == wins[push] and (record["right_zone"] or not record["success"])


def test_interval_redraws_whole_scenes() -> None:
    rows = [{"scene_id": s, "success": s < 5} for s in range(10) for _ in range(100)]
    result = mean_with_interval(rows, "success", 2000)
    assert result["mean"] == 0.5 and result["scenes"] == 10
    assert result["interval_95"][0] < 0.25 and result["interval_95"][1] > 0.75  # Not the tight interval of 1,000 rows.
    assert paired_difference(rows, rows, 20)["interval_95"] == [0.0, 0.0]
    with pytest.raises(ValueError, match="same questions"):
        paired_difference(rows, rows[::-1], 20)


@NEEDS_PILOT_DATA
def test_order_only_baseline_has_the_values_from_the_review() -> None:
    train, val = load_labels(RUN_CFG, CFG, "train"), load_labels(RUN_CFG, CFG, "val")
    items = make_items(first_scenes(val, "relation", 200), kinds=("relation",))
    summary = summarize(CFG, score_items(CFG, items, order_only_offsets(CFG, items, train)))
    assert summary["quartets_known"] == summary["quartets_new"] == 0.175 and summary["color_and_motion"] == 0.16


# --- Evaluation with policies whose answer is known ------------------------------------------------------------------


class _ScriptedPolicy:
    """Looks up the perfect push. `listens=False` ignores the instruction; otherwise it uses video and text."""

    device = "cpu"
    regression_error_mm = 0.0

    def __init__(self, scenes: list[dict], *, listens: bool = True) -> None:
        self.listens = listens
        self.pushes: dict[tuple[float, str], float] = {}
        self.fallback: dict[float, float] = {}
        self.features = {}
        texts = [None, *CFG["prompts"]["contrasts"]]
        items = make_items(scenes)
        perfect = _pushes(items, lambda item, _colors: (item.question["answer"], item.motion))
        for number, (item, push) in enumerate(zip(items, perfect.tolist(), strict=True)):
            code = self.features.setdefault(item.history_id, np.full((180, 1), number, dtype=np.float32))[0, 0]
            self.fallback.setdefault(code, push)
            for contrast in texts:
                if contrast is None or item.question["kind"] in CFG["prompts"]["contrasts"][contrast]:
                    self.pushes[code, format_instruction(CFG, item.question, contrast=contrast)] = push

    def eval_mode(self) -> None:
        pass

    def forward_motor(self, videos, instructions, *, history_index=None, adapter_enabled=True):
        codes = videos[:, 0, 0].tolist()
        index = range(len(instructions)) if history_index is None else history_index
        pushes = []
        for i, text in zip(index, instructions, strict=True):
            listens = self.listens and adapter_enabled and text != NO_INSTRUCTION
            # A question that this video cannot answer gives an arbitrary push.
            pushes.append(self.pushes.get((codes[i], text), self.fallback[codes[i]]) if listens else self.fallback[codes[i]])
        # The classes give the same push, except in a policy whose regression output is inaccurate.
        classes = torch.tensor([(round(push) + 144) // 6 for push in pushes])
        return SimpleNamespace(
            offset_norm_pred=torch.tensor(pushes) / 144.0 + self.regression_error_mm / 144.0,
            logits=torch.nn.functional.one_hot(classes, 49).float(),
        )


def _evaluate(policy: _ScriptedPolicy, scenes: dict[str, list[dict]], run_dir: Path) -> dict:
    return evaluate_final(policy, _tiny_run_cfg(), CFG, scenes, policy.features, run_dir=run_dir)


def test_a_perfect_policy_gets_everything_and_the_controls_notice_a_missing_input(
    train_scenes: list[dict], val_scenes: list[dict], tmp_path: Path
) -> None:
    report = _evaluate(_ScriptedPolicy(val_scenes), {"train": train_scenes, "val": val_scenes}, tmp_path)
    for name in GROUPS:
        assert report["official"][name]["success"]["mean"] == report["official"][name]["right_zone"]["mean"] == 1.0
        assert report["official"][name]["success"]["n"] == 2 * GROUPS_PER_SCENE[name]
        assert report["official"][name]["above_order_only"]["mean"] == 1.0 - report["official"]["order_only"][name]
    assert report["diagnostics"]["success"] == 1.0
    shared = report["shared_video"]
    assert shared["n"] == 48 and shared["max_gap_mm"] == shared["other_success"] == 0.0
    controls = report["controls"]
    for name in ("no_instruction", "lora_off"):
        assert controls[name]["quartets_new"] == controls[name]["same_clip"] == 0.0
        assert controls[name]["loss_of_success"]["mean"] > 0.4
    assert controls["video_of_other_motion"]["success"] == 0.0
    assert controls["video_of_another_scene"]["loss_of_success"]["mean"] > 0.2
    parts = [controls["video_of_another_scene"][k]["n"] for k in ("question_still_fits", "question_no_longer_fits")]
    assert min(parts) > 0 and sum(parts) == report["diagnostics"]["questions"]
    assert controls["instruction_of_another_question"]["loss_of_success"]["mean"] > 0.8
    assert all(c["changed_sentence"]["success"] == 1.0 for c in report["contrasts"].values())
    assert report["pilot"]["passed"]
    assert len(read_jsonl(tmp_path / "predictions_official.jsonl")) == 48


def test_the_classes_show_that_only_the_regression_output_is_wrong(
    train_scenes: list[dict], val_scenes: list[dict], tmp_path: Path
) -> None:
    policy = _ScriptedPolicy(val_scenes)
    policy.regression_error_mm = 60.0
    report = _evaluate(policy, {"train": train_scenes, "val": val_scenes}, tmp_path)
    assert report["official"]["summary"]["success"] < 0.2
    assert report["official_classes"]["summary"]["success"] == 1.0
    assert not report["pilot"]["passed"]  # The official output stays the regression output.


def test_a_policy_that_ignores_the_instruction_does_not_pass_the_pilot(
    train_scenes: list[dict], val_scenes: list[dict], tmp_path: Path
) -> None:
    policy = _ScriptedPolicy(val_scenes, listens=False)
    report = _evaluate(policy, {"train": train_scenes, "val": val_scenes}, tmp_path)
    for name in ("quartets_new", "quartets_known", "color_and_motion", "same_clip"):
        assert report["official"][name]["success"]["mean"] == report["official"][name]["right_zone"]["mean"] == 0.0
    assert report["controls"]["instruction_of_another_question"]["loss_of_success"]["mean"] == 0.0
    failed = {name for name, criterion in report["pilot"]["criteria"].items() if not criterion["passed"]}
    assert failed == {"quartets_known", "color_and_motion", "uses_instruction"}


# --- Checkpoints --------------------------------------------------------------------------------------------------------


def test_a_checkpoint_is_complete_or_not_there(tmp_path: Path) -> None:
    root = tmp_path / "run" / "checkpoints"

    def save(text: str, *, stop: bool = False):
        def save_files(folder: Path) -> None:
            (folder / "a.pt").write_text(text)
            if stop:
                raise KeyboardInterrupt
            (folder / "b.pt").write_text(text)

        return save_files

    assert find_checkpoint(root) is None
    for update in (1, 2, 3):
        write_checkpoint(root, update, save(f"update {update}"))
    assert sorted(p.name for p in root.iterdir()) == ["gen_00002", "gen_00003", "latest.json"]
    with pytest.raises(KeyboardInterrupt):
        write_checkpoint(root, 4, save("update 4", stop=True))
    folder, latest = find_checkpoint(root)
    assert latest["update"] == 3 and (folder / "a.pt").read_text() == "update 3"
    write_checkpoint(root, 4, save("update 4 again"))  # The half checkpoint is replaced.

    (root.parent / "metrics.jsonl").write_text("{}\n")
    mirror_run(root.parent, tmp_path / "mirror")
    assert find_checkpoint(tmp_path / "mirror" / "checkpoints")[1]["update"] == 4
    assert (tmp_path / "mirror" / "metrics.jsonl").exists()
    (root / "gen_00004" / "b.pt").write_text("damaged")
    with pytest.raises(ValueError, match="damaged"):
        find_checkpoint(root)


# --- The whole run with a tiny language model --------------------------------------------------------------------------


def _train(run_dir: Path, run_cfg: dict, scenes: dict[str, list[dict]], policy=None, **options):
    policy = _tiny_policy(run_cfg) if policy is None else policy
    report = train_b3_policy(
        run_cfg,
        CFG,
        run_dir=run_dir,
        policy=policy,
        scenes=scenes,
        features={split: _random_features(rows, seed) for seed, (split, rows) in enumerate(scenes.items(), start=1)},
        feature_hashes={"train_features": "test"},
        **options,
    )
    return policy, report


def _without_seconds(report: dict) -> dict:
    return {k: v for k, v in report.items() if "seconds" not in k}


def _trained_weights(policy) -> tuple:
    return policy.compute_trainable_weight_digest(), policy.compute_motor_lora_weight_digest()


def test_a_stopped_run_continues_exactly_and_passes_the_check_from_disk(
    train_scenes: list[dict], val_scenes: list[dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenes, run_cfg = {"train": train_scenes, "val": val_scenes}, _tiny_run_cfg()
    policy, report = _train(tmp_path / "whole", run_cfg, scenes)
    assert report["valid"] and report["language_model"] == {"weights_unchanged": True, "max_text_logit_change": 0.0}
    assert report["shared_video"]["max_gap_mm"] < 1e-2  # FP32: sharing the video changes nothing.
    assert report["curve_change"]["val"]["success"]["n"] > 0

    # Stop update 4 halfway its checkpoint: the new weights are written, the optimizer state is not.
    parts, mirror = tmp_path / "parts", tmp_path / "mirror"
    real_save = torch.save

    def stop_at_update_4(state, path) -> None:
        if Path(path).name == "trainer_state.pt" and state["update"] == 4:
            raise KeyboardInterrupt
        real_save(state, path)

    monkeypatch.setattr(torch, "save", stop_at_update_4)
    with pytest.raises(KeyboardInterrupt):
        _train(parts, run_cfg, scenes, on_checkpoint_saved=lambda: mirror_run(parts, mirror))
    monkeypatch.setattr(torch, "save", real_save)

    for run_dir in (parts, mirror):  # The copy must be just as good.
        continued, again = _train(run_dir, run_cfg, scenes)
        assert _trained_weights(continued) == _trained_weights(policy)
        assert _without_seconds(again) == _without_seconds(report)
        events = [(r["event"], r["update"]) for r in read_jsonl(run_dir / "metrics.jsonl")]
        assert events == [("train", 1), ("train", 2), ("curve", 2), ("train", 3), ("train", 4), ("curve", 4)]
        assert verify_run(run_cfg, CFG, run_dir=run_dir, scenes=scenes) == {"valid": True, "errors": []}
    assert json.loads((parts / "run_meta.json").read_text())["dataset_hash"] == dataset_hash(CFG)

    other = copy.deepcopy(run_cfg)
    other["training"]["language"] = "swapped"
    with pytest.raises(ValueError, match="another config"):
        _train(parts, other, scenes)

    saved = read_jsonl(parts / "predictions_official.jsonl")
    saved[0]["offset_mm"] += 60
    (parts / "predictions_official.jsonl").write_text("".join(json.dumps(r) + "\n" for r in saved))
    assert not verify_run(run_cfg, CFG, run_dir=parts, scenes=scenes)["valid"]


def test_a_changed_language_model_makes_the_run_invalid(
    train_scenes: list[dict], val_scenes: list[dict], tmp_path: Path
) -> None:
    run_cfg = _tiny_run_cfg()
    policy = _tiny_policy(run_cfg)

    def change_a_frozen_weight() -> None:
        with torch.no_grad():
            policy.llm.model.norm.weight[0] += 0.5

    run_cfg["training"]["checkpoint_every_updates"] = 4  # Only one checkpoint; the change comes right after it.
    scenes = {"train": train_scenes, "val": val_scenes}
    _, report = _train(tmp_path, run_cfg, scenes, policy, on_checkpoint_saved=change_a_frozen_weight)
    assert not report["valid"] and len(report["invalid_reasons"]) == 2
    assert not verify_run(run_cfg, CFG, run_dir=tmp_path, scenes=scenes)["valid"]


def test_the_strip_reaches_the_push_and_is_trained(val_scenes: list[dict]) -> None:
    policy = _tiny_policy(_tiny_run_cfg())
    video = torch.from_numpy(np.stack([_random_features(val_scenes, seed)["val_relation_00000_a0_down"] for seed in (3, 4)]))
    video[1, :144] = video[0, :144]  # Only the strip differs.
    pushes = policy.forward_motor(video, ["Push the block"] * 2).offset_norm_pred
    assert pushes[0] != pushes[1]
    pushes.sum().backward()
    assert policy.projector.strip_row.grad.abs().sum() > 0 and policy.projector.strip_col.grad.abs().sum() > 0


def test_training_learns_to_follow_the_instruction(train_scenes: list[dict], tmp_path: Path) -> None:
    """Learn two scenes by heart. This fails when a video, an instruction and a push do not belong together (~20 s)."""
    scenes = [s for s in train_scenes if s["kind"] == "relation"][:2]
    run_cfg = _tiny_run_cfg()
    run_cfg["training"].update(total_updates=2000, log_every_updates=1000, checkpoint_every_updates=10_000)
    run_cfg["training"].update(lr_projector=3e-3, lr_motor_head=3e-3, lr_motor_lora=3e-3)
    run_cfg["evaluation"]["curve_updates"] = []
    data = {"train": scenes, "val": []}
    policy, _ = _train(tmp_path, run_cfg, data, stop_at_update=1999)  # Stop before the final evaluation.
    items = make_items(scenes)
    predict = make_predictor(policy, run_cfg, CFG, _random_features(scenes, 1))

    def success(**change) -> float:
        return summarize(CFG, score_items(CFG, items, predict(items, **change)))["success"]

    assert success() > 0.9
    assert success(instruction=NO_INSTRUCTION) < 0.5
    assert success(videos=video_of_other_motion(scenes)) < 0.5


# --- Control 1 and determinism --------------------------------------------------------------------------------------------


@NEEDS_PILOT_DATA
def test_control_questions_are_balanced_and_asked_equally_often() -> None:
    scenes = control_scenes(RUN_CFG, load_labels(RUN_CFG, CFG, "train"))
    colors = [scene["arrangements"][0]["colors"] for scene in scenes]
    assert [sorted(place) for place in zip(*colors, strict=True)] == [["black", "brown", "gray", "red"]] * 3
    items = make_items(scenes, kinds=("relation",))
    assert len(items) == 32
    stream = ControlStream(items, RUN_CFG, CFG)
    asked, pairs = Counter(), set()
    for number in range(1, 5):
        for microbatch in stream.update(number).microbatches:
            assert len(microbatch) == 8
            for a, b in zip(microbatch[::2], microbatch[1::2], strict=True):
                assert a.history_id == b.history_id and a.goal_idx != b.goal_idx
                pairs.add((a.instruction, b.instruction))
                asked.update([(d.history_id, d.instruction) for d in (a, b)])
    assert len(asked) == 32 and set(asked.values()) == {2}


@NEEDS_PILOT_DATA
@pytest.mark.parametrize("can_learn", [True, False])
def test_control_passes_only_when_the_questions_are_learned(tmp_path: Path, can_learn: bool) -> None:
    scenes = load_labels(RUN_CFG, CFG, "train")
    run_cfg = _tiny_run_cfg()
    run_cfg["control"].update(max_updates=3000 if can_learn else 30, first_evaluation=20, evaluate_every=10)
    if can_learn:
        run_cfg["training"].update(lr_projector=3e-3, lr_motor_head=3e-3, lr_motor_lora=3e-3)
        run_cfg["control"].update(first_evaluation=500, evaluate_every=100)
    few = control_scenes(run_cfg, scenes)
    report = run_control(
        run_cfg, CFG, run_dir=tmp_path, policy=_tiny_policy(run_cfg), train_scenes=scenes, features=_random_features(few, 1)
    )
    assert report["passed"] == can_learn
    assert report["failed_checks"] == ([] if can_learn else ["learned_by_heart"])
    assert json.loads((tmp_path / "smoke_report.json").read_text())["passed"] == can_learn


def test_determinism_is_measured_from_the_same_start(train_scenes: list[dict], tmp_path: Path) -> None:
    run_cfg = _tiny_run_cfg()
    run_cfg["determinism"]["updates"] = 3
    report = measure_determinism(
        run_cfg, CFG, run_dir=tmp_path, policy=_tiny_policy(run_cfg), train_scenes=train_scenes,
        features=_random_features(train_scenes, 1),
    )  # fmt: skip
    assert report["default"]["identical"] and report["deterministic"]["identical"]  # On the CPU both are exact.
    assert not torch.are_deterministic_algorithms_enabled()
