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
