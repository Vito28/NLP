"""Tests for evaluate.py (metrics, tuning) and Chatbot.with_params."""
import json
from collections import Counter
from pathlib import Path

import pytest

from chatbot import Chatbot, Config
from evaluate import dialog_metrics, retrieval_metrics, similarity_metrics, tune

ROOT = Path(__file__).resolve().parent.parent
MINI_KB = json.loads((ROOT / "tests/fixtures/mini_kb.json").read_text(encoding="utf-8"))
NORM = json.loads((ROOT / "data/normalization.json").read_text(encoding="utf-8"))

ITEMS = [
    {"lang": "en", "query": "hello", "intent": "greeting", "reference": "Hi!"},
    {"lang": "id", "query": "makasih ya", "intent": "thanks", "reference": "Sama-sama!"},
    {"lang": "en", "query": "explain quantum chromodynamics", "intent": None, "reference": "x"},
]
DIALOGS = [{"lang": "en", "turns": [{"query": "how are you", "intent": "asking_condition"},
                                    {"query": "good too", "intent": "user_condition_good"}]}]


@pytest.fixture(scope="module")
def bot():
    return Chatbot(MINI_KB, NORM, Config())


def test_retrieval_metrics_perfect_and_ood(bot):
    m = retrieval_metrics(bot, ITEMS)
    assert m["top1"] == 1.0 and m["top3"] == 1.0 and m["mrr"] == 1.0
    assert m["ood_precision"] == 1.0 and m["ood_recall"] == 1.0 and m["ood_f1"] == 1.0
    assert m["n"] == 3 and m["confusions"] == []


def test_retrieval_metrics_counts_mistakes(bot):
    wrong = [{"lang": "en", "query": "hello", "intent": "thanks", "reference": "x"}]
    m = retrieval_metrics(bot, wrong)
    assert m["top1"] == 0.0 and m["confusions"] == [["thanks", "greeting", 1]]


def test_similarity_identical_is_one(bot):
    text = bot.reply("hello").text
    m = similarity_metrics(bot, [{"lang": "en", "query": "hello", "intent": "greeting", "reference": text}])
    for key in ("cosine_bow", "cosine_tfidf", "jaccard", "rouge1", "rougeL", "bleu", "chrf"):
        assert m[key] == pytest.approx(1.0, abs=1e-6), key


def test_similarity_unrelated_is_low(bot):
    m = similarity_metrics(bot, [{"lang": "en", "query": "hello", "intent": "greeting",
                                  "reference": "Quantum chromodynamics describes quarks and gluons."}])
    assert m["cosine_bow"] < 0.2 and m["rougeL"] < 0.2


def test_dialog_metrics(bot):
    assert dialog_metrics(bot, DIALOGS) == {"context_accuracy": 1.0, "n_turns": 1}


def test_with_params_shares_training_and_changes_scoring(bot):
    strict = bot.with_params(threshold=0.99)
    assert strict.reply("hello").intent is None
    assert bot.reply("hello").intent == "greeting"
    with pytest.raises(ValueError):
        bot.with_params(representation="tfidf")      # would need retraining


def test_tune_returns_cosine_config():
    config = tune(MINI_KB, NORM, ITEMS, DIALOGS)
    assert config.matcher in ("ir", "hybrid")
    best = Chatbot(MINI_KB, NORM, config)
    assert retrieval_metrics(best, ITEMS)["top1"] == 1.0


# ---------------------------------------------------------------- Revisi 2 Task 13: routing & factual

from corpus import CORPUS_DIR  # noqa: E402
from test_vito import FakeWiki, make  # noqa: E402

SOURCES = {"kb", "lexicon", "kbbi", "corpus", "web", "fallback"}


@pytest.fixture(scope="module")
def vito(tmp_path_factory):
    from test_vito import parts as build
    return make(build.__wrapped__(tmp_path_factory), FakeWiki())


def test_routing_metrics_perfect(vito):
    from evaluate import routing_metrics
    items = [{"query": "hello", "expected_source": "kb"},
             {"query": "btw artinya apa?", "expected_source": "lexicon"},
             {"query": "asdfgh qwerty zxcvb", "expected_source": "fallback"},
             {"query": "siapa presiden pertama indonesia?", "expected_source": "web"}]
    result = routing_metrics(vito, items)
    assert result["accuracy"] == 1.0 and result["n"] == 4 and result["confusions"] == []


def test_routing_metrics_counts_confusions(vito):
    from evaluate import routing_metrics
    result = routing_metrics(vito, [{"query": "hello", "expected_source": "lexicon"}])
    assert result["accuracy"] == 0.0 and result["confusions"] == [["lexicon", "kb", 1]]


def test_factual_metrics(vito):
    from evaluate import factual_metrics
    items = [{"lang": "id", "query": "siapa presiden pertama indonesia?", "expected_source": "corpus", "gold_title": "Soekarno"},
             {"lang": "en", "query": "what is a cat", "expected_source": "corpus", "gold_title": "Cat"},
             {"lang": "id", "query": "sinonim senang", "expected_source": "lexicon", "gold_title": None}]
    assert factual_metrics(vito, items) == {"top1": 1.0, "mrr5": 1.0, "n": 2, "source_accuracy": 1.0}


def test_source_accuracy_penalises_corpus_answer_for_web_item(vito):
    from evaluate import factual_metrics
    items = [{"lang": "en", "query": "what is a cat", "expected_source": "web", "gold_title": None}]
    assert factual_metrics(vito, items)["source_accuracy"] == 0.0


def test_tune_router_picks_threshold_from_grid(vito):
    from evaluate import ROUTER_THRESHOLDS, tune_router
    items = [{"lang": "id", "query": "siapa presiden pertama indonesia?", "expected_source": "corpus", "gold_title": "Soekarno"},
             {"lang": "en", "query": "who invented the mechanical calculator?", "expected_source": "web", "gold_title": None}]
    router = tune_router(vito, [], items)
    assert router.corpus_threshold in ROUTER_THRESHOLDS and vito.router.corpus_threshold == router.corpus_threshold


def test_corpus_char_ablation_rows(vito):
    from evaluate import corpus_ablation
    items = [{"lang": "en", "query": "what is a cat", "expected_source": "corpus", "gold_title": "Cat"}]
    rows = corpus_ablation(vito.corpus, items)
    assert [r["variant"] for r in rows] == ["teks saja: word 1–2", "teks saja: word 1–2 + char 3–5"]
    assert all(0 <= r["top1"] <= 1 for r in rows)


def test_corpus_char_ablation_matches_stacked_cosine():
    """Skor word + char yang dijumlah memilih Passage yang sama dengan cosine vektor gabungan (hstack + normalize)."""
    import functools

    import scipy.sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    from corpus import Corpus, Passage, analyze
    from evaluate import corpus_ablation

    rows = [("Cat", "The cat is a small domesticated carnivorous mammal kept as a pet."),
            ("Dog", "The dog is a domesticated descendant of the wolf, kept as a pet."),
            ("Catalysis", "Catalysis is the increase in rate of a chemical reaction due to a catalyst."),
            ("Python", "Python is a high-level programming language with dynamic typing."),
            ("Mammal", "Mammals are vertebrate animals with mammary glands and hair or fur."),
            ("Catamaran", "A catamaran is a watercraft with two parallel hulls of equal size.")]
    passages = [Passage(i, t, "", "en", "wikipedia", x) for i, (t, x) in enumerate(rows)]
    corpus = Corpus.__new__(Corpus)
    corpus.passages = lambda lang: passages if lang == "en" else []
    queries = ["what is a cat", "catalyst reaction", "two hulls boat", "programming language", "furry animals"]

    texts = [p.text for p in passages]
    word = TfidfVectorizer(analyzer=functools.partial(analyze, lang="en"), sublinear_tf=True).fit(texts)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(texts)
    both = lambda xs: normalize(scipy.sparse.hstack([word.transform(xs), char.transform(xs)]).tocsr())
    matrix = both(texts)
    expected = [passages[int((matrix @ both([q]).T).toarray().ravel().argmax())].title for q in queries]

    items = [{"lang": "en", "query": q, "expected_source": "corpus", "gold_title": g}
             for q, g in zip(queries, expected)]
    assert corpus_ablation(corpus, items)[1]["top1"] == 1.0


def test_test_set_has_expected_source():
    items = json.loads((ROOT / "data/test_set.json").read_text(encoding="utf-8"))
    assert all(item.get("expected_source") in SOURCES for item in items)
    assert all(item["expected_source"] == "kb" for item in items if item["intent"] is not None)
    factual = {"who won the 2018 world cup", "siapa juara piala dunia 2018", "what is the capital of australia"}
    assert all(item["expected_source"] != "fallback" for item in items if item["query"] in factual)


def test_factual_test_set_shape():
    items = json.loads((ROOT / "data/factual_test_set.json").read_text(encoding="utf-8"))
    for lang in ("en", "id"):
        mine = [i for i in items if i["lang"] == lang]
        kinds = Counter(i["expected_source"] for i in mine)
        assert len(mine) == 100 and kinds["corpus"] == 80 and kinds["lexicon"] == 15 and kinds["web"] == 5
        assert Counter(i["split"] for i in mine) == {"dev": 50, "test": 50}
    assert len({i["id"] for i in items}) == len(items)


@pytest.mark.skipif(not (CORPUS_DIR / "passages.sqlite").exists(), reason="Corpus belum dibangun")
def test_factual_gold_titles_exist_in_corpus():
    import sqlite3
    items = json.loads((ROOT / "data/factual_test_set.json").read_text(encoding="utf-8"))
    with sqlite3.connect(CORPUS_DIR / "passages.sqlite") as db:
        titles = {(lang, title) for lang, title in db.execute("SELECT DISTINCT lang, title FROM passage")}
    missing = [(i["lang"], i["gold_title"]) for i in items if i["expected_source"] == "corpus"
               and (i["lang"], i["gold_title"]) not in titles]
    assert missing == []
