"""Gate B3 questions: what can be asked about a scene, and how it is said in natural or swapped language."""

from __future__ import annotations

from typing import Any

PLACES = ("bottom", "middle", "top")
BOTTOM, MIDDLE, TOP = range(3)

# The four relation questions of a scene: (place of the named zone, direction, place of the answer). Asked with one
# colour in every place they form a quartet. Whoever ignores the direction or the named colour fails the quartet.
QUARTET = ((MIDDLE, "above", TOP), (MIDDLE, "below", BOTTOM), (BOTTOM, "above", MIDDLE), (TOP, "below", MIDDLE))

LANGUAGES = ("natural", "swapped")


def is_held_out(cfg: dict[str, Any], direction: str, color: str) -> bool:
    return {"direction": direction, "color": color} in cfg["held_out_relations"]


def questions_for_clip(
    cfg: dict[str, Any], colors: list[str], reachable: list[bool], *, include_held_out: bool
) -> list[dict[str, Any]]:
    """All questions about one clip. `colors` and `reachable` are ordered from the bottom zone to the top zone.

    Relation questions are asked only when all three zones are reachable. In other scenes the direction word is almost
    never needed (docs/GATE_B3_ONTWERP.md, section 4.2).
    """
    questions: list[dict[str, Any]] = []
    for place, name in enumerate(PLACES):
        if reachable[place]:
            questions.append({"kind": "color", "color": colors[place], "answer": place})
            questions.append({"kind": "place", "place": name, "answer": place})
    if all(reachable):
        for named, direction, answer in QUARTET:
            held_out = is_held_out(cfg, direction, colors[named])
            if include_held_out or not held_out:
                questions.append(
                    {
                        "kind": "relation",
                        "direction": direction,
                        "color": colors[named],
                        "answer": answer,
                        "held_out": held_out,
                    }
                )
    return questions


def format_instruction(
    cfg: dict[str, Any],
    question: dict[str, Any],
    *,
    language: str = "natural",
    contrast: str | None = None,
    template_idx: int = 0,
) -> str:
    """Say a question with a training sentence, or with the one sentence of an evaluation `contrast`.

    The swapped language changes only the key words. Synonyms follow: "over" means "below" there, because "above" does.
    """
    if language not in LANGUAGES:
        raise ValueError(f"Unknown language {language!r}; expected one of {LANGUAGES}.")
    prompts = cfg["prompts"]
    if contrast is None:
        sentence, use_synonyms = prompts["train"][question["kind"]][template_idx], False
    else:
        spec = prompts["contrasts"][contrast]
        sentence, use_synonyms = spec[question["kind"]], spec.get("use_synonyms", False)

    words = {}
    for slot in ("color", "place", "direction"):
        if slot in question:
            word = question[slot]
            if language == "swapped":
                word = prompts["swapped_words"][slot][word]
            if use_synonyms:
                word = prompts["synonyms"].get(slot, {}).get(word, word)
            words[slot] = word
    return sentence.format(**words)
