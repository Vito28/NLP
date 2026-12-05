"""Tests for Lexical Query parsing and answers (lexical.py)."""
import json
from pathlib import Path

import pytest

from lexical import answer_lexical, parse_lexical_query
from lexicon import LexiconGraph

ROOT = Path(__file__).resolve().parent.parent
SEED = json.loads((ROOT / "data/lexicon_seed.json").read_text(encoding="utf-8"))
FULL_DB = ROOT / "data/lexicon.db"


@pytest.fixture(scope="module")
def seed_lex():
    return LexiconGraph.from_seed(SEED)


@pytest.fixture(scope="module")
def full_lex():
    if not FULL_DB.exists():
        pytest.skip("run lexicon_build.py first")
    return LexiconGraph.load(FULL_DB)


@pytest.mark.parametrize("text,lang,expected", [
    ("btw artinya apa?", "id", ("meaning", "btw")),
    ("apa arti gabut", "id", ("meaning", "gabut")),
    ("what does lowkey mean", "en", ("meaning", "lowkey")),
    ("sinonim capek apa?", "id", ("synonym", "capek")),
    ("lawan kata panas?", "id", ("antonym", "panas")),
    ("contoh jenis buah?", "id", ("hyponym", "buah")),
    ("bagian dari mobil apa?", "id", ("meronym", "mobil")),
    ("kucing termasuk apa?", "id", ("hypernym", "kucing")),
    ("opposite of hot", "en", ("antonym", "hot")),
    ("synonyms for happy", "en", ("synonym", "happy")),
    ("siapa presiden pertama indonesia", "id", None),
    ("apa kabar", "id", None),
    ("gabut itu apa sih", "id", ("what_is", "gabut")),
    ("apa itu btw", "id", ("what_is", "btw")),
])
def test_parse(text, lang, expected):
    assert parse_lexical_query(text, lang) == expected


def test_follow_up_reuses_relation():
    assert parse_lexical_query("kalau gabut?", "id", last_relation="meaning") == ("meaning", "gabut")
    assert parse_lexical_query("what about tbh?", "en", last_relation="meaning") == ("meaning", "tbh")
    assert parse_lexical_query("kalau gabut?", "id") is None


def test_slang_meaning_answer(seed_lex):
    text, source = answer_lexical(seed_lex, "meaning", "btw", "id")
    assert text.startswith('"Btw" itu singkatan dari "by the way"') and 'Contoh: "' in text and source == "seed"


def test_relation_answer(full_lex):
    text, source = answer_lexical(full_lex, "antonym", "panas", "id")
    assert text == 'Lawan kata "panas" adalah dingin.' and source == "wordnet"


def test_unknown_word_gives_none(seed_lex):
    assert answer_lexical(seed_lex, "meaning", "qwzx", "id") is None


def test_every_slang_form_has_example_and_meaning_when_needed():
    missing = [f["text"] for f in SEED["forms"] if f["register"] in ("slang", "singkatan")
               and not (f["example"] and (f["expansion"] or (f["meaning_en"] and f["meaning_id"])))]
    assert missing == []


def test_what_is_only_answers_slang(full_lex):
    assert answer_lexical(full_lex, "what_is", "gabut", "id")[1] == "seed"
    assert answer_lexical(full_lex, "what_is", "kucing", "id") is None
