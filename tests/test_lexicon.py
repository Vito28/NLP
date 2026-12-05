"""Tests for the Lexicon Graph (lexicon.py, lexicon_build.py)."""
import json
from pathlib import Path

import pytest

from lexicon import LexiconGraph
from lexicon_build import build_lexicon

ROOT = Path(__file__).resolve().parent.parent
SEED = json.loads((ROOT / "data/lexicon_seed.json").read_text(encoding="utf-8"))
OLD_SLANG_EN_SIZE, OLD_SLANG_ID_SIZE = 216, 253


@pytest.fixture(scope="module")
def seed_lex():
    return LexiconGraph.from_seed(SEED)


def test_seed_tables_reproduce_old_normalization(seed_lex):
    assert len(seed_lex.slang_table("en")) == OLD_SLANG_EN_SIZE
    assert len(seed_lex.slang_table("id")) == OLD_SLANG_ID_SIZE
    assert seed_lex.slang_table("id")["gmn"] == "bagaimana"
    assert "how is it going" in seed_lex.synonym_table("en")["how are you"]
    assert "hai" in seed_lex.synonym_table("id")["halo"]


def test_build_writes_sqlite(tmp_path):
    counts = build_lexicon(SEED, tmp_path / "lex.db")
    assert counts["form"] >= 469
    assert LexiconGraph.load(tmp_path / "lex.db").slang_table("en")["u"] == "you"
