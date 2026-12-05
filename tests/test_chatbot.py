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


FULL_DB = ROOT / "data/lexicon.db"


@pytest.fixture(scope="module")
def bot_full():
    if not FULL_DB.exists():
        pytest.skip("run lexicon_build.py first")
    from lexicon import LexiconGraph
    kb = json.loads((ROOT / "data/knowledge_base.json").read_text(encoding="utf-8"))
    return Chatbot(kb, NORM, Config(), lexicon=LexiconGraph.load(FULL_DB))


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


def test_dictionary_words_are_not_typo_corrected():
    """A real word (Lexicon form or Corpus title word) is kept, also in plural; only non-words get corrected."""
    from lexicon import LexiconGraph

    seed = json.loads((ROOT / "data/lexicon_seed.json").read_text(encoding="utf-8"))
    fresh = Chatbot(MINI_KB, NORM, Config(), lexicon=LexiconGraph.from_seed(seed))
    assert fresh.preprocess("plaza", "en")["normalized"] == ["pizza"]
    fresh.add_known_words({"plaza"})
    assert fresh.preprocess("plaza", "en")["normalized"] == ["plaza"]
    assert fresh.preprocess("plazas", "en")["normalized"] == ["plazas"]
    assert fresh.preprocess("piza", "en")["normalized"] == ["pizza"]
    fresh.lexicon.has_word = lambda word, lang: word == "thane" and lang == "en"
    assert fresh.preprocess("thane", "en")["normalized"] == ["thane"]
    assert fresh.is_word("plaza", "en") and not fresh.is_word("piza", "en")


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


# ---------------------------------------------------------------- Revisi 2 Task 3: TF-IDF word+char, Concept score

def test_concepts_cross_language_and_slang(bot_full):
    id_concepts = bot_full.preprocess("gw cpk bgt", "id")["concepts"]
    en_concepts = bot_full.preprocess("I'm exhausted", "en")["concepts"]
    assert set(id_concepts) & set(en_concepts)


def test_negated_adjective_becomes_antonym(bot_full):
    happy = bot_full.preprocess("aku senang", "id")["concepts"]
    not_happy = bot_full.preprocess("aku gak senang", "id")["concepts"]
    assert set(happy) != set(not_happy)
    assert set(not_happy) & set(bot_full.preprocess("aku sedih", "id")["concepts"])


def test_turn_has_breakdown(bot):
    turn = bot.reply("hello")
    assert set(turn.breakdown) == {"lexical", "semantic", "classifier"}
    assert all(0 <= v <= 1 for v in turn.breakdown.values())


def test_ir_score_is_weighted_lexical_plus_semantic(bot_ir):
    turn = bot_ir.with_params(semantic_weight=0.25).reply("hello")
    assert turn.score == pytest.approx(0.75 * turn.breakdown["lexical"] + 0.25 * turn.breakdown["semantic"])


def test_default_representation_is_tfidf():
    assert Config().representation == "tfidf"


# ---------------------------------------------------------------- Revisi 2 Task 5: register & slots

def test_casual_variant_used_for_santai_register(bot):
    assert bot.reply("aku capek", register="santai").text.startswith("Wah capek bgt ya 😅")
    assert bot.reply("aku capek").text.startswith("Kedengarannya kamu capek sekali")


def test_response_slots(bot):
    assert bot.reply("siapa namaku", slots={"user_name": "Delvin"}).text.startswith("Tentu! Nama kamu Delvin")
    unknown = bot.reply("siapa namaku").text
    assert "{user_name}" not in unknown and unknown.startswith("Kamu belum kasih tahu namamu")


def test_signal_cache_is_bounded():
    fresh = Chatbot(MINI_KB, NORM, Config())
    fresh.signal_cache_limit = 3
    for i in range(10):
        fresh.reply(f"hello number {i}", Session())
    assert len(fresh._signal_cache) <= 3


def test_lexicon_word_cache_is_bounded():
    from lexicon import LexiconGraph

    lex = LexiconGraph.from_seed(json.loads((ROOT / "data/lexicon_seed.json").read_text(encoding="utf-8")))
    lex.cache_limit = 5
    for i in range(20):
        lex.has_word(f"zz{i}", "en")
    assert len(lex._has_word_cache) <= 5
