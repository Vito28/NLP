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
    # migrasi tidak boleh kehilangan entri; slang baru boleh ditambahkan
    assert len(seed_lex.slang_table("en")) >= OLD_SLANG_EN_SIZE
    assert len(seed_lex.slang_table("id")) >= OLD_SLANG_ID_SIZE
    assert seed_lex.slang_table("id")["gmn"] == "bagaimana"
    assert "how is it going" in seed_lex.synonym_table("en")["how are you"]
    assert "hai" in seed_lex.synonym_table("id")["halo"]


def test_build_writes_sqlite(tmp_path):
    counts = build_lexicon(SEED, tmp_path / "lex.db")
    assert counts["form"] >= 469
    assert LexiconGraph.load(tmp_path / "lex.db").slang_table("en")["u"] == "you"


# ---------------------------------------------------------------- Task 2: WordNet, relations, KBBI

FULL_DB = ROOT / "data/lexicon.db"
needs_full = pytest.mark.skipif(not FULL_DB.exists(), reason="run lexicon_build.py first")


@pytest.fixture(scope="module")
def full_lex():
    return LexiconGraph.load(FULL_DB)


@needs_full
def test_capek_and_tired_share_a_concept(full_lex):
    assert set(full_lex.concepts("capek", "id")) & set(full_lex.concepts("tired", "en"))


@needs_full
def test_relations(full_lex):
    assert "dingin" in full_lex.related_words("panas", "id", "antonym")
    meronyms = full_lex.related_words("car", "en", "meronym", limit=20)
    assert any(w in meronyms for w in ("wheel", "engine", "car door", "bumper", "accelerator"))
    assert "lelah" in full_lex.related_words("capek", "id", "synonym")


@needs_full
def test_lesk_picks_context_sense(full_lex):
    assert full_lex.concepts("bank", "en", ["river", "water", "shore"]) != full_lex.concepts("bank", "en", ["money", "deposit"])


@needs_full
def test_expand_weights(full_lex):
    concept = full_lex.concepts("cat", "en")[0]
    expanded = full_lex.expand({concept: 1.0})
    assert expanded[concept] == 1.0
    assert any(0 < w <= 0.5 for k, w in expanded.items() if k != concept)


@needs_full
def test_translate(full_lex):
    assert full_lex.translate("kucing", "id", "en") == "cat"


def test_kbbi_sql_loaded(tmp_path):
    build_lexicon(SEED, tmp_path / "l.db", kbbi_path=ROOT / "tests/fixtures/mini_kbbi.sql")
    assert LexiconGraph.load(tmp_path / "l.db").definition("laptop", "id") == (
        "komputer jinjing yang mudah dibawa ke mana-mana", "kbbi")


# ---------------------------------------------------------------- Task 5: Opener, Register

def test_split_opener(seed_lex):
    assert seed_lex.split_opener(["hi", "saya", "capek"], "id") == ("GREETING", ["saya", "capek"])
    assert seed_lex.split_opener(["halo"], "id") == (None, ["halo"])
    assert seed_lex.split_opener(["hai", "kak", "aku", "lapar"], "id") == ("GREETING", ["aku", "lapar"])
    assert seed_lex.split_opener(["btw", "kamu", "suka", "apa"], "id") == ("BY_THE_WAY", ["kamu", "suka", "apa"])
    assert seed_lex.split_opener(["hi", "hello"], "en") == (None, ["hi", "hello"])


def test_opener_reply(seed_lex):
    assert seed_lex.opener_reply("GREETING", "id")[0] == "Hai! 👋"
    assert seed_lex.opener_reply("BY_THE_WAY", "id") == []


def test_register(seed_lex):
    assert seed_lex.register(["gw", "cape", "bgt"], "id") == "santai"
    assert seed_lex.register(["saya", "lelah"], "id") == "formal"


def test_has_word(seed_lex):
    assert seed_lex.has_word("aja", "id") and seed_lex.has_word("btw", "en")
    assert not seed_lex.has_word("aja", "en") and not seed_lex.has_word("xqzvw", "id")


def test_definition_uses_only_the_top_sense():
    """No Indonesian gloss on the main sense → no definition, rather than a gloss from an unrelated sense."""
    lex = LexiconGraph.from_seed(SEED)
    db = lex._db
    db.execute("INSERT INTO concept(id, gloss_en, gloss_id, source) VALUES ('wn:eat', 'take in food', NULL, 'wordnet')")
    db.execute("INSERT INTO concept(id, gloss_en, gloss_id, source) VALUES ('wn:film', 'make a film', "
               "'membuat film', 'wordnet')")
    db.execute("INSERT INTO form(text, lang, concept, rank, source) VALUES ('mangan', 'id', 'wn:eat', 1, 'wordnet')")
    db.execute("INSERT INTO form(text, lang, concept, rank, source) VALUES ('mangan', 'id', 'wn:film', 2, 'wordnet')")
    assert lex.definition("mangan", "id") is None


def test_wordnet_bahasa_is_read_from_zip_when_not_extracted(tmp_path):
    """On Windows NLTK leaves omw-2.0 as a zip; the builder must read the .tab from inside it."""
    import zipfile

    from lexicon_build import read_omw_ind

    corpora = tmp_path / "corpora"
    corpora.mkdir()
    with zipfile.ZipFile(corpora / "omw-2.0.zip", "w") as archive:
        archive.writestr("omw-2.0/msa/wn-data-ind.tab", "# header\n02084071-n\tind:lemma\tanjing\n")
    assert "anjing" in read_omw_ind(tmp_path)
    (corpora / "omw-2.0" / "msa").mkdir(parents=True)
    (corpora / "omw-2.0" / "msa" / "wn-data-ind.tab").write_text("extracted\n", encoding="utf-8")
    assert read_omw_ind(tmp_path) == "extracted\n"


def test_load_works_with_spaces_and_percent_in_path(tmp_path):
    """The read-only SQLite URI must be a proper file URI (Windows drive letters, spaces, '%')."""
    from lexicon_build import build_lexicon

    folder = tmp_path / "my 100% project"
    folder.mkdir()
    build_lexicon(SEED, folder / "lexicon.db")
    assert LexiconGraph.load(folder / "lexicon.db").has_word("btw", "en")
