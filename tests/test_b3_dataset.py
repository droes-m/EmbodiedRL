"""Gate B3 dataset: questions, both languages, scenes, files on disk, and whether the audit notices mistakes."""

from __future__ import annotations

from collections import Counter
import copy
import itertools
import json
from pathlib import Path
import re
import shutil

import numpy as np
import pytest

from embodied_rl.b3.dataset import (
    audit_dataset,
    audit_split,
    collect_split,
    dataset_dir,
    encoder_config,
    quartets,
    read_jsonl,
    winning_actions,
)
from embodied_rl.b3.questions import PLACES, format_instruction, questions_for_clip
from embodied_rl.b3.scenes import MOTIONS, load_b3_config, make_simulator, sample_scene, zone_pixel

CFG = load_b3_config("configs/gate_b3.yaml")
COLORS = ["green", "purple", "black"]  # bottom, middle, top
CONTRASTS = list(CFG["prompts"]["contrasts"])


def _all_questions() -> list[dict]:
    """Every different question that exists."""
    unique = {}
    for colors in itertools.permutations(CFG["colors"], 3):
        for question in questions_for_clip(CFG, list(colors), [True] * 3, include_held_out=True):
            unique[json.dumps({k: v for k, v in question.items() if k != "answer"}, sort_keys=True)] = question
    return list(unique.values())


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


# --- Questions ----------------------------------------------------------------------------------------------------


def test_questions_point_at_the_right_zone() -> None:
    questions = questions_for_clip(CFG, COLORS, [True] * 3, include_held_out=True)
    answers = {format_instruction(CFG, q): PLACES[q["answer"]] for q in questions}
    assert len(answers) == 10
    assert answers["Push the orange block into the purple zone."] == "middle"
    assert answers["Push the orange block into the top zone."] == "top"
    assert answers["Push the orange block into the zone directly above the purple one."] == "top"
    assert answers["Push the orange block into the zone directly below the purple one."] == "bottom"
    assert answers["Push the orange block into the zone directly above the green one."] == "middle"
    assert answers["Push the orange block into the zone directly below the black one."] == "middle"


def test_train_questions_leave_out_exactly_the_held_out_relations() -> None:
    everything = questions_for_clip(CFG, COLORS, [True] * 3, include_held_out=True)
    train = questions_for_clip(CFG, COLORS, [True] * 3, include_held_out=False)
    left_out = [q for q in everything if q not in train]
    assert [(q["direction"], q["color"]) for q in left_out] == [("above", "purple")]


def test_unreachable_zones_are_not_asked_and_give_no_relation_questions() -> None:
    questions = questions_for_clip(CFG, COLORS, [False, True, True], include_held_out=True)
    assert {q["answer"] for q in questions} == {1, 2}
    assert {q["kind"] for q in questions} == {"color", "place"}


# --- Language -----------------------------------------------------------------------------------------------------


def test_swapped_language_changes_every_key_word_and_stays_unambiguous() -> None:
    for swap in CFG["prompts"]["swapped_words"].values():
        assert set(swap) == set(swap.values())
        assert all(word != other for word, other in swap.items())
    questions = _all_questions()
    for contrast in [None, "word_order"]:
        natural = [format_instruction(CFG, q, contrast=contrast) for q in questions]
        swapped = [format_instruction(CFG, q, contrast=contrast, language="swapped") for q in questions]
        assert len(set(natural)) == len(questions)
        assert set(natural) == set(swapped)  # the same sentences, with another meaning
        assert all(a != b for a, b in zip(natural, swapped, strict=True))


def test_both_languages_miss_the_same_phrases_in_train() -> None:
    held_out = [q for q in _all_questions() if q.get("held_out")]
    assert len(held_out) == 2
    natural = {format_instruction(CFG, q) for q in held_out}
    assert natural == {format_instruction(CFG, q, language="swapped") for q in held_out}


def test_synonyms_follow_the_swap() -> None:
    above = {"kind": "relation", "direction": "above", "color": "red", "answer": 2}
    assert "over the red" in format_instruction(CFG, above, contrast="synonym")
    assert "under the gray" in format_instruction(CFG, above, contrast="synonym", language="swapped")


def test_key_words_occur_only_where_the_question_puts_them() -> None:
    prompts = CFG["prompts"]
    key_words = {w for swap in prompts["swapped_words"].values() for w in swap}
    key_words |= {w for synonyms in prompts["synonyms"].values() for w in synonyms.values()}
    sentences = [s for group in prompts["train"].values() for s in group]
    sentences += [s for c in prompts["contrasts"].values() for k, s in c.items() if k != "use_synonyms"]
    for sentence in sentences:
        assert not key_words & set(_words(re.sub(r"\{\w+\}", "", sentence))), sentence


def test_contrasts_are_unseen_and_change_one_thing() -> None:
    questions = _all_questions()
    train_texts = {
        format_instruction(CFG, q, template_idx=i)
        for q in questions
        for i in range(len(CFG["prompts"]["train"][q["kind"]]))
    }
    train_words = {w for text in train_texts for w in _words(text)}
    for contrast, kinds in CFG["prompts"]["contrasts"].items():
        for question in (q for q in questions if q["kind"] in kinds):
            base, changed = format_instruction(CFG, question), format_instruction(CFG, question, contrast=contrast)
            assert changed not in train_texts
            new_words = Counter(_words(changed)) - Counter(_words(base))
            expected = {"synonym": 1, "verb": 1, "object_name": 1, "word_order": 0}.get(contrast)
            if expected is not None:
                assert new_words.total() == expected, (contrast, changed)
            assert not set(new_words) & train_words, (contrast, changed)


def test_both_languages_have_the_same_token_count() -> None:
    tokenizers = pytest.importorskip("tokenizers")
    cached = sorted(Path.home().glob(".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/*/tokenizer.json"))
    if not cached:
        pytest.skip("The Qwen3-4B tokenizer is not in the local cache.")
    tokenizer = tokenizers.Tokenizer.from_file(str(cached[0]))

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    for question in _all_questions():
        kind = question["kind"]
        variants = [{"template_idx": i} for i in range(len(CFG["prompts"]["train"][kind]))]
        variants += [{"contrast": c} for c in CONTRASTS if kind in CFG["prompts"]["contrasts"][c]]
        for variant in variants:
            natural = format_instruction(CFG, question, **variant)
            assert count(natural) == count(format_instruction(CFG, question, language="swapped", **variant)), natural


# --- Scenes -------------------------------------------------------------------------------------------------------


def test_a_scene_does_not_depend_on_the_scenes_before_it() -> None:
    with make_simulator(CFG, enable_renderer=False) as sim:
        for index in range(3):
            last = sample_scene(sim, CFG, "val", "relation", index)
    with make_simulator(CFG, enable_renderer=False) as sim:
        alone = sample_scene(sim, CFG, "val", "relation", 2)
    assert alone.states == last.states and alone.color_arrangements == last.color_arrangements
    np.testing.assert_array_equal(alone.crossings_mm, last.crossings_mm)
    np.testing.assert_array_equal(alone.zone_centers_mm, last.zone_centers_mm)
    assert alone.states[0].vy == -alone.states[1].vy < 0


# --- Files on disk ------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small real dataset. Tests that damage it must work on a copy."""
    out_dir = tmp_path_factory.mktemp("b3")
    for split in ("train", "val"):
        collect_split(CFG, split, out_dir=out_dir, relation_scenes=8, distractor_scenes=4, workers=1)
    return out_dir


@pytest.fixture
def damaged(dataset: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(dataset, tmp_path / "copy"))


def _labels(out_dir: Path, split: str) -> list[dict]:
    return read_jsonl(out_dir / "splits" / split / "labels.jsonl")


def _save_labels(out_dir: Path, split: str, rows: list[dict]) -> None:
    (out_dir / "splits" / split / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _last_frame(out_dir: Path, split: str, history_id: str) -> np.ndarray:
    return np.load(out_dir / "splits" / split / "clips" / f"{history_id}.npz")["frames"][-1].astype(int)


def test_generated_dataset_passes_the_audit(dataset: Path) -> None:
    report = audit_dataset(CFG, ["train", "val"], out_dir=dataset)
    assert report["passed"], [r["errors"] for r in report["splits"].values()]
    val = report["splits"]["val"]
    assert val["clips"] == 8 * 3 * 2 + 4 * 2
    assert val["quartets_per_motion"] == {"new": 16, "known": 8}
    assert val["shortcut_success"]["ignores_motion"] == 0.5
    assert "above purple" not in report["splits"]["train"]["relation_questions"]
    assert "below green" not in report["splits"]["train"]["relation_questions"]


def test_manifest_holds_no_labels(dataset: Path) -> None:
    for row in read_jsonl(dataset / "splits" / "val" / "manifest.jsonl"):
        assert set(row) == {"history_id", "scene_id", "split", "clip_file", "clip_hash", "physics_hash"}


def test_more_workers_and_more_scenes_keep_the_first_scenes_identical(dataset: Path, tmp_path: Path) -> None:
    collect_split(CFG, "train", out_dir=tmp_path, relation_scenes=3, distractor_scenes=2, workers=2)
    for name in ("manifest.jsonl", "labels.jsonl"):
        large = {r["scene_id"]: [] for r in read_jsonl(dataset / "splits" / "train" / name)}
        small = {scene_id: [] for scene_id in large}
        for out_dir, groups in ((dataset, large), (tmp_path, small)):
            for row in read_jsonl(out_dir / "splits" / "train" / name):
                groups[row["scene_id"]].append(row)
        kept = {k: v for k, v in small.items() if v}
        assert len(kept) == 5
        assert all(large[k] == v for k, v in kept.items())


def test_images_show_the_labelled_colour_at_the_labelled_place(dataset: Path) -> None:
    """Independent of the audit: the rendered colour must also look like its name."""
    looks_like = {
        "green": lambda r, g, b: g > r + 60 and g > b + 60,
        "purple": lambda r, g, b: b > r + 30 > g + 60,
        "black": lambda r, g, b: max(r, g, b) < 70,
        "red": lambda r, g, b: r > g + 150 and r > b + 150,
        "brown": lambda r, g, b: 180 > r > g + 30 > b + 50,
        "gray": lambda r, g, b: max(r, g, b) - min(r, g, b) < 10 and 110 < r < 200,
    }
    checked = set()
    for split in ("train", "val"):
        for scene in _labels(dataset, split):
            for arrangement in scene["arrangements"]:
                frame = _last_frame(dataset, split, arrangement["history_ids"]["up"])
                for center, color in zip(scene["zone_centers_mm"], arrangement["colors"], strict=True):
                    assert looks_like[color](*frame[zone_pixel(CFG, center)].tolist()), (scene["scene_id"], color)
                    checked.add(color)
    assert checked == set(CFG["colors"])


def test_arrangements_change_only_the_zones(dataset: Path) -> None:
    scene = next(s for s in _labels(dataset, "val") if s["kind"] == "relation")
    frames = [_last_frame(dataset, "val", a["history_ids"]["down"]) for a in scene["arrangements"]]
    rows, columns = np.nonzero((frames[0] != frames[1]).any(axis=-1))
    center_rows = np.array([zone_pixel(CFG, c)[0] for c in scene["zone_centers_mm"]])
    zone_column = zone_pixel(CFG, 0.0)[1]
    assert len(rows) > 1000
    assert np.abs(columns - zone_column).max() <= 16
    assert np.abs(rows[:, None] - center_rows).min(axis=1).max() <= 16


def test_only_understanding_the_whole_question_solves_a_quartet(dataset: Path) -> None:
    """Score shortcut policies on the files themselves. Each policy knows the physics and picks a zone to push to."""
    order = {"bottom": 0, "middle": 1, "top": 2}
    policies = {
        "understands": lambda q, colors: q["answer"],
        "ignores_direction": lambda q, colors: 1 if colors.index(q["color"]) != 1 else 2,
        "ignores_color": lambda q, colors: order["top"] if q["direction"] == "above" else order["bottom"],
        "ignores_question": lambda q, colors: 1,
    }
    solved: dict[str, list[bool]] = {name: [] for name in policies}
    for scene in _labels(dataset, "val"):
        colors_of = {a["history_ids"]["up"]: a["colors"] for a in scene["arrangements"]}
        for quartet, motion in itertools.product(quartets(CFG, scene), MOTIONS):
            for name, choose in policies.items():
                hits = []
                for item in quartet["items"]:
                    question = item["question"]
                    zone = choose(question, colors_of[item["history_ids"]["up"]])
                    push = winning_actions(CFG, scene, motion, zone).argmax()
                    hits.append(winning_actions(CFG, scene, motion, question["answer"])[push])
                solved[name].append(all(hits))
    assert len(solved["understands"]) == 8 * 3 * 2
    assert all(solved["understands"])
    for shortcut in ("ignores_direction", "ignores_color", "ignores_question"):
        assert not any(solved[shortcut])


def test_vision_encoder_reads_the_dataset(damaged: Path) -> None:
    """The Gate B1 encoder must accept these files. A stand-in replaces V-JEPA, so this checks the format only."""
    torch = pytest.importorskip("torch")
    from embodied_rl.b1.vision import (
        encode_split_vision_cache,
        get_dataset_dir,
        load_vision_cache,
        resolve_vision_cache_dir,
    )

    class MeanBrightness(torch.nn.Module):
        def forward(self, video: torch.Tensor) -> torch.Tensor:
            return video.mean(dim=(1, 2, 3, 4))[:, None, None].expand(-1, 4 * 24 * 24, 16)

    cfg = encoder_config(CFG)
    assert get_dataset_dir(cfg) == dataset_dir(CFG)
    index = encode_split_vision_cache(cfg, "val", out_dir=damaged, device="cpu", encoder_override=MeanBrightness())
    expected = {h for s in _labels(damaged, "val") for a in s["arrangements"] for h in a["history_ids"].values()}
    cache_dir = resolve_vision_cache_dir(cfg, "val", out_dir=damaged)
    assert cache_dir.name == index["cache_key"]
    features, _ = load_vision_cache(cache_dir, verify_checksums=True, expected_history_ids=expected)
    assert set(features) == expected
    assert next(iter(features.values())).shape == (4, 6, 6, 16)


def test_blind_split_needs_explicit_permission(tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="blind"):
        collect_split(CFG, "test", out_dir=tmp_path, relation_scenes=1, distractor_scenes=0, workers=1)
    assert not any(tmp_path.iterdir())


# --- The audit must notice mistakes -------------------------------------------------------------------------------


def test_audit_notices_swapped_colour_labels(damaged: Path) -> None:
    rows = _labels(damaged, "val")
    rows[-1]["arrangements"][0]["colors"].reverse()
    _save_labels(damaged, "val", rows)
    assert any("same colour" in e for e in audit_split(CFG, "val", out_dir=damaged)["errors"])


def test_audit_notices_a_held_out_relation_in_train(damaged: Path) -> None:
    rows = _labels(damaged, "train")
    scene = next(r for r in rows if r["kind"] == "relation")
    scene["arrangements"][0]["questions"].append(
        {"kind": "relation", "direction": "above", "color": "purple", "answer": 1, "held_out": True}
    )
    _save_labels(damaged, "train", rows)
    assert any("held-out" in e for e in audit_split(CFG, "train", out_dir=damaged)["errors"])


def test_audit_notices_changed_frames(damaged: Path) -> None:
    clip = next((damaged / "splits" / "val" / "clips").glob("*_up.npz"))
    frames = np.load(clip)["frames"]
    frames[-1, 0, 0] = 0
    np.savez_compressed(clip, frames=frames)
    errors = audit_split(CFG, "val", out_dir=damaged)["errors"]
    assert any("hash" in e for e in errors) and any("last frames" in e for e in errors)


def test_audit_notices_an_unsolvable_question(damaged: Path) -> None:
    rows = _labels(damaged, "val")
    rows[0]["crossings_mm"]["up"] = [None] * 49
    _save_labels(damaged, "val", rows)
    assert any("no push can answer" in e for e in audit_split(CFG, "val", out_dir=damaged)["errors"])


def test_audit_notices_a_scene_in_two_splits(tmp_path: Path) -> None:
    same_seed = copy.deepcopy(CFG)
    same_seed["splits"]["val"]["seed"] = same_seed["splits"]["train"]["seed"]
    for split in ("train", "val"):
        collect_split(same_seed, split, out_dir=tmp_path, relation_scenes=1, distractor_scenes=0, workers=1)
    report = audit_dataset(same_seed, ["train", "val"], out_dir=tmp_path)
    assert report["shared_between_splits"] and not report["passed"]
