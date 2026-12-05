"""Tests for the offline corpus build (corpus_build.py) and corpus search (corpus.py). No network."""
import sqlite3

import pytest

from corpus import Passage, analyze
from corpus_build import fetch_intros, select_titles, write_artifacts

SOEKARNO = ("Ir. Soekarno adalah negarawan dan revolusioner Indonesia yang menjabat sebagai Presiden Indonesia "
            "pertama dari tahun 1945 hingga 1967.\nSoekarno lahir di Surabaya pada 6 Juni 1901. Ia adalah tokoh "
            "perjuangan kemerdekaan Indonesia dari penjajahan Belanda.")
PASSAGES = [
    Passage(0, "Soekarno", "https://id.wikipedia.org/wiki/Soekarno", "id", "wikipedia", SOEKARNO.split("\n")[0]),
    Passage(0, "Soekarno", "https://id.wikipedia.org/wiki/Soekarno", "id", "wikipedia", SOEKARNO.split("\n")[1]),
    Passage(0, "Albert Einstein", "https://en.wikipedia.org/wiki/Albert_Einstein", "en", "wikipedia",
            "Albert Einstein was a German-born theoretical physicist who developed the theory of relativity."),
    Passage(0, "Cat", "https://en.wikipedia.org/wiki/Cat", "en", "wikipedia",
            "The cat is a small domesticated carnivorous mammal. It is the only domesticated species of the family Felidae."),
]


def fake_api(url, params):
    if params.get("prop") == "extracts":
        titles = params["titles"].split("|")
        return {"query": {"pages": [{"title": t, "extract": SOEKARNO if t == "Soekarno" else "x"} for t in titles]}}
    if params.get("list") == "allpages":
        return {"query": {"allpages": [{"title": "Wikipedia:Vital articles/Level/4/People"},
                                       {"title": "Wikipedia:Vital articles/Level/4/Article alerts"}]}}
    if params.get("prop") == "links":
        return {"query": {"pages": [{"title": params["titles"], "links": [
            {"ns": 0, "title": "Albert Einstein"}, {"ns": 0, "title": "Cat"}, {"ns": 4, "title": "Wikipedia:X"}]}]}}
    if params.get("prop") == "langlinks":
        return {"query": {"pages": [{"title": "Cat", "langlinks": [{"lang": "id", "title": "Kucing"}]}]}}
    if "pageviews/top" in url:
        return {"items": [{"articles": [{"article": "Main_Page", "views": 10}, {"article": "Special:Search", "views": 9},
                                        {"article": "Jakarta", "views": 8}, {"article": "Bali", "views": 7}]}]}
    raise AssertionError(f"unexpected request {url} {params}")


def test_analyze_stems_and_bigrams():
    features = analyze("Presiden pertama Indonesia", "id")
    assert "presiden" in features and "presiden pertama" in features and "apa" not in analyze("apa itu kucing", "id")


def test_fetch_intros_splits_paragraphs():
    passages = fetch_intros(["Soekarno"], "id", get_json=fake_api)
    assert [p.title for p in passages] == ["Soekarno", "Soekarno"]
    assert passages[0].url == "https://id.wikipedia.org/wiki/Soekarno" and passages[0].source == "wikipedia"


def test_select_titles_filters_and_caps():
    titles = select_titles("en", 3, get_json=fake_api)
    assert titles == ["Albert Einstein", "Cat", "Jakarta"]
    assert select_titles("id", 10, get_json=fake_api) == ["Kucing", "Jakarta", "Bali"]


def test_write_artifacts_and_refresh(tmp_path):
    counts = write_artifacts(PASSAGES, tmp_path)
    assert counts == {"en": 2, "id": 2}
    for name in ("passages.sqlite", "vectorizer_id.joblib", "matrix_id.npz", "rows_id.npy", "matrix_en.npz"):
        assert (tmp_path / name).exists()
    with sqlite3.connect(tmp_path / "passages.sqlite") as db:
        db.execute("INSERT INTO cache VALUES (NULL, 'Bali', 'https://id.wikipedia.org/wiki/Bali', 'id', 'web', "
                   "'Bali adalah sebuah pulau dan provinsi di Indonesia.')")
    from corpus_build import refresh
    assert refresh(tmp_path) == {"en": 2, "id": 3}
    with sqlite3.connect(tmp_path / "passages.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM cache").fetchone()[0] == 0


# ---------------------------------------------------------------- Task 8: search and sentences

from corpus import Corpus, best_sentences  # noqa: E402

P_SOEKARNO = Passage(1, "Soekarno", "https://id.wikipedia.org/wiki/Soekarno", "id", "wikipedia",
                     SOEKARNO.replace("\n", " "))


@pytest.fixture
def built_corpus(tmp_path):
    kbbi = Passage(0, "laptop", "https://kbbi.kemdikbud.go.id/entri/laptop", "id", "kbbi",
                   "Laptop adalah komputer jinjing yang mudah dibawa")
    write_artifacts(PASSAGES + [kbbi], tmp_path)
    return Corpus.load(tmp_path)


def test_search_ranks_topic_first(built_corpus):
    (top, score), *_ = built_corpus.search("siapa presiden pertama indonesia", "id")
    assert top.title == "Soekarno" and 0 < score <= 1
    assert built_corpus.search("what is a cat", "en")[0][0].title == "Cat"


def test_missing_artifacts_give_empty_corpus(tmp_path):
    empty = Corpus.load(tmp_path / "nothing")
    assert empty.search("apa itu kucing", "id") == [] and empty.kbbi("laptop") is None


def test_kbbi_lookup(built_corpus):
    assert built_corpus.kbbi("laptop").source == "kbbi" and built_corpus.kbbi("Laptop") is not None
    assert built_corpus.kbbi("soekarno") is None


def test_best_sentences_max_two_in_order():
    sentences, score = best_sentences(P_SOEKARNO, "kapan soekarno lahir")
    assert 1 <= len(sentences) <= 2 and "lahir" in " ".join(sentences).lower() and score > 0
    assert sentences[0].startswith("Ir. Soekarno adalah")       # "Ir." bukan akhir kalimat


def test_best_sentences_skip_gives_new_sentences():
    first, _ = best_sentences(P_SOEKARNO, "soekarno", n=1)
    second, _ = best_sentences(P_SOEKARNO, "soekarno", n=1, skip=1)
    assert first != second


def test_add_cache_and_reload(tmp_path):
    write_artifacts(PASSAGES, tmp_path)
    corpus = Corpus.load(tmp_path)
    assert corpus.reload_if_changed() is False
    corpus.add_cache([Passage(-1, "Bali", "https://id.wikipedia.org/wiki/Bali", "id", "web", "Bali adalah pulau.")])
    import time
    time.sleep(0.01)
    from corpus_build import refresh
    refresh(tmp_path)
    assert corpus.reload_if_changed() is True
    assert corpus.search("pulau bali", "id")[0][0].title == "Bali"
