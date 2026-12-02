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


# ---------------------------------------------------------------- Task 2: BoW + cosine retrieval, Reply

def test_example_from_spec(bot_ir):
    turn = bot_ir.reply("Hello how are you?")
    assert turn.intent == "asking_condition"
    assert turn.text == "I'm doing well! Thanks for asking! 😊 How are you doing today?"


def test_reply_in_query_language(bot_ir):
    turn = bot_ir.reply("apa kabar kamu?")
    assert turn.intent == "asking_condition" and turn.lang == "id"
    assert turn.text.startswith("Aku baik-baik saja!")


def test_mixed_language_uses_best_index(bot_ir):
    turn = bot_ir.reply("hai bro, how are you?")
    assert turn.intent == "asking_condition" and turn.lang == "en"


@pytest.mark.parametrize("query", ["", "   ", "!!!", "🍕🍕"])
def test_empty_like_queries_fallback(bot_ir, query):
    turn = bot_ir.reply(query)
    assert turn.intent is None and turn.lang == "en" and turn.text in MINI_KB["fallback"]["en"]


def test_out_of_domain_fallback(bot_ir):
    turn = bot_ir.reply("explain quantum chromodynamics")
    assert turn.intent is None and turn.score < bot_ir.config.threshold


def test_ranking_is_sorted_top5(bot_ir):
    ranking = bot_ir.reply("thank you").ranking
    assert ranking[0][0] == "thanks" and len(ranking) == 5
    assert [s for _, s in ranking] == sorted((s for _, s in ranking), reverse=True)


@pytest.mark.parametrize("representation", ["binary", "count", "tfidf"])
@pytest.mark.parametrize("ngram_max", [1, 2])
def test_all_representations_work(mini_kb, norm, representation, ngram_max):
    bot = Chatbot(mini_kb, norm, Config(matcher="ir", representation=representation, ngram_max=ngram_max))
    assert bot.reply("hello").intent == "greeting"


def test_bigrams_reward_word_order(mini_kb, norm):
    # pattern "good too": unigrams ignore order, bigrams ("good too") reward it
    uni = Chatbot(mini_kb, norm, Config(matcher="ir", ngram_max=1))
    bi = Chatbot(mini_kb, norm, Config(matcher="ir", ngram_max=2))
    assert uni.reply("too good").score == pytest.approx(uni.reply("good too").score)
    assert bi.reply("too good").score < bi.reply("good too").score


def test_rng_picks_variant(bot_ir):
    texts = {bot_ir.reply("how are you", rng=random.Random(seed)).text for seed in range(20)}
    assert len(texts) > 1


# ---------------------------------------------------------------- Task 3: self-trained classifiers + hybrid

@pytest.mark.parametrize("matcher", ["lr", "nb", "hybrid"])
def test_matchers_find_greeting(mini_kb, norm, matcher):
    assert Chatbot(mini_kb, norm, Config(matcher=matcher)).reply("hello there").intent == "greeting"


@pytest.mark.parametrize("classifier", ["lr", "nb"])
def test_hybrid_alpha_one_equals_cosine(mini_kb, norm, classifier):
    ir = Chatbot(mini_kb, norm, Config(matcher="ir")).reply("hello").score
    hybrid = Chatbot(mini_kb, norm, Config(matcher="hybrid", classifier=classifier, alpha=1.0)).reply("hello").score
    assert hybrid == pytest.approx(ir)


def test_hybrid_blends_classifier(mini_kb, norm):
    ir = Chatbot(mini_kb, norm, Config(matcher="ir")).reply("hello").score
    lr = Chatbot(mini_kb, norm, Config(matcher="lr")).reply("hello").score
    hybrid = Chatbot(mini_kb, norm, Config(matcher="hybrid", alpha=0.5)).reply("hello").score
    assert lr != pytest.approx(ir)                      # classifier is a genuinely different signal
    assert hybrid == pytest.approx(0.5 * ir + 0.5 * lr)


@pytest.mark.parametrize("bad", [{"matcher": "magic"}, {"representation": "word2vec"}, {"classifier": "bert"}])
def test_invalid_config_rejected(bad):
    with pytest.raises(ValueError):
        Config(**bad)


def test_classifier_gives_zero_for_unknown_words(mini_kb, norm):
    assert Chatbot(mini_kb, norm, Config(matcher="lr")).reply("xqzv").intent is None


# ---------------------------------------------------------------- Task 4: Session + Context

def test_follow_up_answer_resolved_by_context(bot):
    session = Session()
    bot.reply("how are you?", session)
    assert session.contexts == {"awaiting_user_condition": 2}
    assert bot.reply("good too", session).intent == "user_condition_good"


def test_answer_without_context_still_works(bot):
    assert bot.reply("I'm good", Session()).intent == "user_condition_good"


def test_context_consumed_when_answered(bot):
    session = Session()
    bot.reply("how are you?", session)
    bot.reply("i am good", session)
    assert "awaiting_user_condition" not in session.contexts


def test_context_expires_after_lifespan(bot):
    session = Session()
    bot.reply("how are you?", session)
    bot.reply("hello", session)
    assert "awaiting_user_condition" in session.contexts
    bot.reply("thank you", session)
    assert "awaiting_user_condition" not in session.contexts


def test_boost_raises_score(mini_kb, norm):
    on = Chatbot(mini_kb, norm, Config())
    off = Chatbot(mini_kb, norm, Config(use_context=False))
    s_on, s_off = Session(), Session()
    on.reply("how are you", s_on)
    off.reply("how are you", s_off)
    assert on.reply("good too", s_on).score == pytest.approx(off.reply("good too", s_off).score + 0.15)


def test_short_answer_needs_context(bot):
    # "yes" alone is ambiguous; after "do you like pizza?" the yes/no context resolves it
    session = Session()
    bot.reply("do you like pizza?", session)
    assert bot.reply("yes", session).intent == "affirm_yes"


def test_no_session_means_no_context(bot):
    bot.reply("how are you")                       # must not crash or keep hidden state
    assert bot.reply("good too").intent == "user_condition_good"


def test_session_roundtrip():
    session = Session({"x": 2})
    assert Session.from_dict(session.to_dict()) == session
    assert Session.from_dict(None) == Session()


# ---------------------------------------------------------------- Task 10: Flask app

@pytest.fixture(scope="module")
def client():
    from app import create_app
    return create_app(Chatbot(MINI_KB, NORM, Config())).test_client()


def test_index_page_renders(client):
    page = client.get("/")
    assert page.status_code == 200 and b"<form" in page.data


def test_chat_endpoint_keeps_context(client):
    client.post("/reset")
    first = client.post("/chat", json={"message": "how are you?"}).get_json()
    assert first["intent"] == "asking_condition" and first["lang"] == "en"
    assert first["reply"].startswith("I'm doing well!")
    second = client.post("/chat", json={"message": "good too"}).get_json()
    assert second["intent"] == "user_condition_good"
    assert {"score", "ranking", "contexts"} <= set(second)


def test_chat_empty_message_fallback(client):
    reply = client.post("/chat", json={"message": ""}).get_json()
    assert reply["intent"] is None and reply["reply"]


def test_reset_clears_context(client):
    client.post("/chat", json={"message": "how are you?"})
    client.post("/reset")
    assert client.post("/chat", json={"message": "hello"}).get_json()["contexts"] == {}
