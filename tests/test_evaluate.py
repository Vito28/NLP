"""Tests for evaluate.py (metrics, tuning) and Chatbot.with_params."""
import json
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
