"""Tests for the chatbot engine (chatbot.py), exercised through its public interface."""
import json
import random
from pathlib import Path

import pytest

from chatbot import Chatbot, Config, Session, detect_language, levenshtein

ROOT = Path(__file__).resolve().parent.parent
MINI_KB = json.loads((ROOT / "tests/fixtures/mini_kb.json").read_text(encoding="utf-8"))
NORM = json.loads((ROOT / "data/normalization.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def mini_kb():
    return MINI_KB


@pytest.fixture(scope="module")
def norm():
    return NORM


@pytest.fixture(scope="module")
def bot():
    return Chatbot(MINI_KB, NORM, Config())


@pytest.fixture(scope="module")
def bot_ir():
    return Chatbot(MINI_KB, NORM, Config(matcher="ir"))


# ---------------------------------------------------------------- Task 1: preprocessing

def test_preprocess_squashes_elongation_and_case(bot):
    # "HIIIII" -> "hii" -> not in vocab -> "hi" -> synonym -> "hello"
    assert bot.preprocess("HIIIII!!!", "en")["normalized"] == ["hello"]


def test_preprocess_expands_slang_en(bot):
    assert bot.preprocess("how r u")["normalized"] == ["how", "are", "you"]


def test_preprocess_expands_slang_and_synonym_id(bot):
    # gmn -> bagaimana (slang), "bagaimana kabarnya" -> "apa kabar" (synonym)
    assert bot.preprocess("gmn kabarnya?")["normalized"] == ["apa", "kabar"]


def test_synonym_phrase_mapping_longest_first(bot):
    assert bot.preprocess("how's it going")["normalized"] == ["how", "are", "you"]
    assert bot.preprocess("thank you so much")["normalized"] == ["thank", "you"]


def test_preprocess_maps_greeting_emoji(bot):
    assert "emo_wave" in bot.preprocess("👋 hello")["tokens"]


def test_stopwords_do_not_empty_how_are_you(bot):
    assert bot.preprocess("How are you?")["filtered"] == ["how", "are", "you"]


def test_typo_corrected_with_char_ngrams_and_levenshtein(bot):
    assert bot.preprocess("piza", "en")["normalized"] == ["pizza"]          # 1 edit, short word
    assert bot.preprocess("tahnk you", "en")["normalized"] == ["thank", "you"]  # swapped letters
    assert bot.preprocess("pizzzaa", "en")["normalized"] == ["pizza"]       # elongation + typo
    assert bot.preprocess("xqzv", "en")["normalized"] == ["xqzv"]           # nothing close: untouched


def test_known_words_are_not_typo_corrected(bot):
    assert bot.preprocess("good", "en")["normalized"] == ["good"]


def test_stems_are_produced_per_language(bot):
    assert bot.preprocess("i am doing great", "en")["stems"][-1] == "great"
    assert bot.preprocess("makanan", "id")["stems"] == ["makan"]


def test_levenshtein():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein("same", "same") == 0
    assert levenshtein("tahnk", "thank") == 1


def test_detect_language():
    m = {"en": {"how", "are", "you"}, "id": {"apa", "kabar", "kamu"}}
    assert detect_language(["apa", "kabar"], m) == "id"
    assert detect_language(["how", "are", "you"], m) == "en"
    assert detect_language([], m) == "en"
