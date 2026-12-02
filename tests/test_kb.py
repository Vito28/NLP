"""Tests for the Knowledge Base builder (kb_build.py) and the data files."""
import json
from collections import defaultdict
from pathlib import Path

import pytest

from chatbot import Chatbot, Config
from kb_build import build_kb, expand_family, validate_kb

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "data/core_intents.json"
FAMILIES = ROOT / "data/families.json"
NORM = json.loads((ROOT / "data/normalization.json").read_text(encoding="utf-8"))


def pattern_collisions(kb: dict) -> list[str]:
    """Pattern dari Intent berbeda yang identik setelah pipeline NLP penuh → pasti seri saat retrieval."""
    bot = Chatbot(kb, NORM, Config(matcher="ir"))
    owners = defaultdict(set)
    for intent in kb["intents"]:
        for lang in ("en", "id"):
            for pattern in intent["patterns"][lang]:
                stems = tuple(bot.preprocess(pattern, lang)["stems"])
                owners[(lang, stems)].add((intent["intent"], intent.get("context_required")))
    problems = []
    for (lang, stems), group in owners.items():
        contexts = [ctx for _, ctx in group]
        # sah bila setiap pemilik menunggu Context yang berbeda (mis. "yes" untuk yes/no vs. lelucon)
        if len(group) > 1 and not (None not in contexts and len(set(contexts)) == len(contexts)):
            problems.append(f"{lang} {' '.join(stems)!r}: {sorted(name for name, _ in group)}")
    return problems


# ---------------------------------------------------------------- Task 5: core intents + validation

def test_validate_catches_problems():
    bad = {"fallback": {"en": ["?"], "id": ["?"]}, "intents": [
        {"id": "A", "intent": "x", "patterns": {"en": ["hi"]}, "responses": {"en": ["Hi!"], "id": ["Hai!"]}},
        {"id": "A", "intent": "y", "patterns": {"en": ["Hi!"], "id": ["yo"]}, "responses": {"en": ["Yo"], "id": ["Yo"]},
         "context_required": "nowhere"}]}
    errors = validate_kb(bad)
    assert any("duplicate id" in e for e in errors)
    assert any("missing patterns.id" in e for e in errors)
    assert any("shared pattern" in e for e in errors)
    assert any("unknown context" in e for e in errors)


def test_core_kb_valid():
    assert validate_kb(build_kb(CORE, None)) == []


def test_core_has_200_intents_with_rich_patterns():
    kb = build_kb(CORE, None)
    assert len(kb["intents"]) >= 200
    for intent in kb["intents"]:
        for lang in ("en", "id"):
            assert len(intent["patterns"][lang]) >= 5, (intent["intent"], lang)
            assert intent["responses"][lang], (intent["intent"], lang)


def test_example_from_spec_is_in_core():
    kb = build_kb(CORE, None)
    condition = next(i for i in kb["intents"] if i["intent"] == "asking_condition")
    assert condition["responses"]["en"][0] == "I'm doing well!"
    assert condition["acknowledgments"]["en"][0] == "Thanks for asking! 😊"
    assert condition["follow_up"]["en"][0] == "How are you doing today?"


def test_core_patterns_do_not_collide_after_preprocessing():
    assert pattern_collisions(build_kb(CORE, None)) == []


# ---------------------------------------------------------------- Task 6: intent families

FAMILY = {
    "family": "likes_food", "id_prefix": "F_FOOD", "context_set": "awaiting_yes_no",
    "entity_fields": ["en", "id", "fact_en", "fact_id"],
    "patterns": {"en": ["do you like {en}", "is {en} tasty"], "id": ["kamu suka {id}", "{id} enak tidak"]},
    "responses": {"en": ["{En}? Yes! {fact_en} 😋"], "id": ["{Id}? Suka! {fact_id} 😋"]},
    "follow_up": {"en": ["Do you like {en} too?"], "id": ["Kamu suka {id} juga?"]},
    "entities": [["pizza", "pizza", "Cheesy and warm.", "Kejunya meleleh."],
                 ["fried rice", "nasi goreng", "A classic.", "Menu sejuta umat."]],
}


def test_expand_family_substitutes_every_field():
    intents = expand_family(FAMILY)
    assert [i["intent"] for i in intents] == ["likes_food_pizza", "likes_food_fried_rice"]
    assert [i["id"] for i in intents] == ["F_FOOD_PIZZA", "F_FOOD_FRIED_RICE"]
    rice = intents[1]
    assert rice["patterns"]["en"] == ["do you like fried rice", "is fried rice tasty"]
    assert rice["patterns"]["id"][1] == "nasi goreng enak tidak"
    assert rice["responses"]["en"] == ["Fried rice? Yes! A classic. 😋"]
    assert rice["responses"]["id"] == ["Nasi goreng? Suka! Menu sejuta umat. 😋"]
    assert rice["follow_up"]["id"] == ["Kamu suka nasi goreng juga?"]
    assert rice["acknowledgments"] == {"en": [], "id": []}
    assert rice["family"] == "likes_food" and rice["context_set"] == "awaiting_yes_no"


def test_full_kb_valid():
    kb = build_kb(CORE, FAMILIES)
    assert validate_kb(kb) == []
    # 200 core + 224 "what_is"; remaining families (food, hobby, places, ...) are deferred
    assert len(kb["intents"]) >= 420


def test_full_kb_patterns_do_not_collide_after_preprocessing():
    assert pattern_collisions(build_kb(CORE, FAMILIES)) == []


# ---------------------------------------------------------------- Task 7: test set + dialog test set

def _load(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


def test_test_set_composition():
    items = _load("test_set.json")
    assert len(items) >= 180
    for lang in ("en", "id"):
        assert sum(1 for i in items if i["lang"] == lang and i["intent"] is None) >= 15
        for split in ("dev", "test"):
            assert any(i["lang"] == lang and i["split"] == split for i in items)
    assert all(i["reference"] for i in items)


def test_test_set_intents_exist_and_are_disjoint_from_kb():
    kb = build_kb(CORE, FAMILIES)
    names = {i["intent"] for i in kb["intents"]}
    bot = Chatbot(kb, NORM, Config(matcher="ir"))
    pattern_stems = {(lang, tuple(bot.preprocess(p, lang)["stems"]))
                     for i in kb["intents"] for lang in ("en", "id") for p in i["patterns"][lang]}
    for item in _load("test_set.json"):
        assert item["intent"] is None or item["intent"] in names, item
        stems = tuple(bot.preprocess(item["query"], item["lang"])["stems"])
        assert (item["lang"], stems) not in pattern_stems, f"test query copies a KB pattern: {item['query']!r}"


def test_dialog_set():
    kb_names = {i["intent"] for i in build_kb(CORE, FAMILIES)["intents"]}
    dialogs = _load("dialog_test_set.json")
    for lang in ("en", "id"):
        assert sum(1 for d in dialogs if d["lang"] == lang) >= 15
    assert {d["split"] for d in dialogs} == {"dev", "test"}
    for d in dialogs:
        assert 2 <= len(d["turns"]) <= 4
        assert all(t["intent"] in kb_names for t in d["turns"])
