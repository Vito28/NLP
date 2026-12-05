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
        assert params["apprefix"] == "Vital_articles/Level_4/" and params["apfilterredir"] == "nonredirects"
        return {"query": {"allpages": [{"title": "Wikipedia:Vital articles/Level 4/People"},
                                       {"title": "Wikipedia:Vital articles/Level 4/Article alerts"}]}}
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


def test_fetch_intros_checkpoint_resumes_without_network(tmp_path):
    checkpoint = tmp_path / "id.jsonl"
    first = fetch_intros(["Soekarno"], "id", get_json=fake_api, checkpoint=checkpoint)

    def offline(url, params):
        raise AssertionError("network used although checkpoint has the title")
    again = fetch_intros(["Soekarno"], "id", get_json=offline, checkpoint=checkpoint)
    assert [p.text for p in again] == [p.text for p in first]


def test_get_json_backs_off_on_429(monkeypatch):
    import corpus_build

    class Response:
        def __init__(self, status):
            self.status_code, self.headers = status, {"Retry-After": "1"}

        def raise_for_status(self):
            pass

        def json(self):
            return {"ok": True}

    replies = iter([Response(429)] * 8 + [Response(200)])
    sleeps = []
    monkeypatch.setattr(corpus_build._session, "get", lambda *a, **k: next(replies))
    monkeypatch.setattr(corpus_build.time, "sleep", sleeps.append)
    assert corpus_build.get_json("https://x", {}) == {"ok": True}      # 8 × 429 is not fatal
    assert corpus_build._pace["pause"] > corpus_build.PAUSE             # pacing slowed down


def test_search_prefers_passage_whose_title_is_the_topic(tmp_path):
    """'what is a cat' → the 'Cat' article, not an article that merely repeats the word more often."""
    passages = [
        Passage(0, "Felidae", "u1", "en", "wikipedia",
                "Felidae is the family of cats. Every cat in the cat family, from the domestic cat to the lion, "
                "is a carnivore; a cat hunts."),
        Passage(0, "Cat", "u2", "en", "wikipedia",
                "The cat is a small domesticated carnivorous mammal kept as a pet in many homes around the world."),
        Passage(0, "Dog", "u3", "en", "wikipedia",
                "The dog is a domesticated descendant of the wolf, kept as a pet and for work."),
    ]
    write_artifacts(passages, tmp_path)
    corpus = Corpus.load(tmp_path)
    hits = corpus.search("what is a cat", "en")
    assert hits[0][0].title == "Cat"
    assert 0 < hits[0][1] <= 1
    assert corpus.search("tell me about cats", "en")[0][0].title == "Cat"     # plural still matches the title
    assert corpus.search("who invented the catapult", "en") == []             # a title that only looks alike is no hit
