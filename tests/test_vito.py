"""Tests for the Answer Source router (vito.py). No network: Wikipedia is always a fake."""
import json
from pathlib import Path

import pytest

from chatbot import Chatbot, Config
from corpus import Corpus, Passage
from corpus_build import write_artifacts
from dialogue import ConversationState
from lexicon import LexiconGraph
from vito import Answer, RouterConfig, Vito, is_factual

ROOT = Path(__file__).resolve().parent.parent
MINI_KB = json.loads((ROOT / "tests/fixtures/mini_kb.json").read_text(encoding="utf-8"))
NORM = json.loads((ROOT / "data/normalization.json").read_text(encoding="utf-8"))
SEED = json.loads((ROOT / "data/lexicon_seed.json").read_text(encoding="utf-8"))

CORPUS_PASSAGES = [
    Passage(0, "Soekarno", "https://id.wikipedia.org/wiki/Soekarno", "id", "wikipedia",
            "Ir. Soekarno adalah negarawan Indonesia yang menjabat sebagai Presiden Indonesia pertama dari tahun "
            "1945 hingga 1967. Soekarno lahir di Surabaya pada 6 Juni 1901. Ia memproklamasikan kemerdekaan "
            "Indonesia bersama Mohammad Hatta."),
    Passage(0, "Kelelahan", "https://id.wikipedia.org/wiki/Kelelahan", "id", "wikipedia",
            "Kelelahan adalah perasaan lelah dan kekurangan energi. Kelelahan dapat dikurangi dengan tidur cukup "
            "tujuh sampai sembilan jam dan minum air yang cukup."),
    Passage(0, "Cat", "https://en.wikipedia.org/wiki/Cat", "en", "wikipedia",
            "The cat is a small domesticated carnivorous mammal. It is the only domesticated species of the family Felidae."),
    Passage(0, "laptop", "https://kbbi.kemdikbud.go.id/entri/laptop", "id", "kbbi",
            "Laptop adalah komputer jinjing yang mudah dibawa ke mana-mana"),
]


class FakeWiki:
    def __init__(self, results=None, alive=True):
        self.results, self.alive, self.calls = results or {}, alive, 0

    def search(self, query, lang, limit=3):
        self.calls += 1
        return list(self.results.get(lang, [])) if self.alive else []


PASCAL = Passage(-1, "Pascaline", "https://en.wikipedia.org/wiki/Pascaline", "en", "web",
                 "The pascaline is a mechanical calculator invented by Blaise Pascal in 1642. It could add and subtract.")


@pytest.fixture(scope="module")
def parts(tmp_path_factory):
    directory = tmp_path_factory.mktemp("corpus")
    write_artifacts(CORPUS_PASSAGES, directory)
    lexicon = LexiconGraph.from_seed(SEED)
    return Chatbot(MINI_KB, NORM, Config(), lexicon=lexicon), lexicon, Corpus.load(directory)


def make(parts, wiki):
    bot, lexicon, corpus = parts
    vito = Vito(bot, lexicon, corpus, wiki, RouterConfig(corpus_threshold=0.1))
    vito.fake_wiki = wiki
    return vito


@pytest.fixture
def vito(parts):
    return make(parts, FakeWiki({"en": [PASCAL], "id": []}))


@pytest.fixture
def state():
    return ConversationState()


def test_opener_and_tired(vito, state):
    answer = vito.reply("Hi saya capek", state)
    assert isinstance(answer, Answer)
    assert answer.text.startswith("Hai! 👋") and answer.intent == "user_condition_tired" and answer.source.kind == "kb"
    assert answer.candidates[0][0] == "user_condition_tired"


def test_offer_then_yes_searches(vito, state):
    vito.reply("aku capek", state)
    answer = vito.reply("boleh", state)
    assert answer.source.kind in ("corpus", "web") and answer.source.title == "Kelelahan"
    assert "Menurut" not in answer.text and 1 <= len(answer.source.used) <= 2


def test_offer_cleared_when_user_says_something_else(vito, state):
    vito.reply("aku capek", state)
    vito.reply("terima kasih", state)
    assert state.pending is None


def test_name_memory(vito, state):
    vito.reply("Nama saya adalah Delvin", state)
    assert state.user_name == "Delvin"
    assert "Delvin" in vito.reply("siapa nama saya?", state).text
    assert vito.reply("hi saya capek", state).text.startswith("Hai, Delvin! 👋")


def test_lexical_route(vito, state):
    answer = vito.reply("btw artinya apa?", state)
    assert answer.source.kind == "lexicon" and answer.text.startswith('"Btw" itu singkatan')
    assert vito.reply("kalau gabut?", state).text.startswith('"Gabut"')


def test_kbbi_route(vito, state):
    answer = vito.reply("apa itu laptop?", state)
    assert answer.source.kind == "kbbi" and "komputer jinjing" in answer.text


def test_factual_corpus_then_pronoun_and_more(vito, state):
    answer = vito.reply("siapa presiden pertama indonesia?", state)
    assert answer.source.kind == "corpus" and answer.source.title == "Soekarno" and len(answer.source.used) <= 2
    assert answer.source.url == "https://id.wikipedia.org/wiki/Soekarno" and 0 < answer.score <= 1
    assert state.last_topic == "Soekarno"
    assert vito.route("kapan dia lahir?", state) == "corpus"
    more = vito.reply("mau", state)
    assert more.source.title == "Soekarno" and set(more.source.used).isdisjoint(answer.source.used)


def test_web_when_corpus_misses(vito, state):
    answer = vito.reply("who invented the mechanical calculator?", state)
    assert answer.source.kind == "web" and answer.source.title == "Pascaline"


def test_web_down_gives_fallback(parts, state):
    vito = make(parts, FakeWiki(alive=False))
    answer = vito.reply("siapa penemu kalkulator mekanik pascal?", state)
    assert answer.source.kind == "fallback" and answer.text


def test_no_wiki_client_gives_fallback(parts, state):
    vito = make(parts, None)
    assert vito.reply("siapa penemu kalkulator mekanik?", state).source.kind == "fallback"


def test_chitchat_never_goes_to_web(vito, state):
    vito.reply("asdfgh qwerty", state)
    vito.reply("kamu jelek", state)
    assert vito.fake_wiki.calls == 0


def test_language_mismatch_note(parts, state):
    vito = make(parts, FakeWiki({"en": [PASCAL], "id": []}))
    answer = vito.reply("siapa penemu pascaline?", state)
    assert answer.source.kind == "web" and answer.text.startswith("Aku cuma nemu info dalam bahasa Inggris:")


@pytest.mark.parametrize("query", ["", "   ", "🙂🙂", "a" * 600])
def test_empty_and_odd_queries(vito, state, query):
    answer = vito.reply(query, state)
    assert answer.source.kind in ("kb", "fallback") and answer.text


def test_route_does_not_touch_state_or_network(vito, state):
    assert vito.route("who invented the mechanical calculator?", state) == "web"
    assert vito.fake_wiki.calls == 0 and state.history == []


def test_history_records_both_sides(vito, state):
    vito.reply("hello", state)
    assert [m["role"] for m in state.history] == ["user", "bot"]


def test_is_factual():
    assert is_factual(["siapa", "presiden", "pertama", "indonesia"], "id", ["presiden"])
    assert not is_factual(["asdfgh", "qwerty"], "id", ["asdfgh", "qwerty"])
    assert not is_factual(["siapa", "namamu"], "id", [])
    assert is_factual(["who", "invented", "the", "calculator"], "en", ["invent", "calculator"])


def test_kb_question_with_filler_word_stays_in_kb(vito, state):
    assert vito.route("apa kabar sebenarnya?", state) == "kb"


def test_corpus_title_words_are_known_to_the_bot(vito):
    assert vito.bot.is_word("soekarno", "id") and vito.bot.is_word("kelelahan", "en")


@pytest.fixture(scope="module")
def topic_vito(tmp_path_factory):
    """KB with a definition Intent and a chit-chat Intent whose patterns share words with factual questions."""
    import copy

    kb = copy.deepcopy(MINI_KB)
    kb["intents"] += [
        {**kb["intents"][0], "intent": "what_is_volcano",
         "patterns": {"en": ["what is a volcano", "define volcano", "what's a volcano"],
                      "id": ["apa itu gunung berapi", "gunung berapi itu apa"]},
         "responses": {"en": ["A volcano is a mountain that can erupt."], "id": ["Gunung berapi bisa meletus."]}},
        {**kb["intents"][0], "intent": "bot_location",
         "patterns": {"en": ["where do you live", "where are you from", "where do you live now",
                             "do you live in the mountains"],
                      "id": ["kamu tinggal di mana", "kamu dari mana"]},
         "responses": {"en": ["I live on a server."], "id": ["Aku tinggal di server."]}},
        {**kb["intents"][0], "intent": "user_headache",
         "patterns": {"en": ["my brain hurts", "my head hurts"], "id": ["kepalaku sakit", "otakku sakit"]},
         "responses": {"en": ["Take a rest."], "id": ["Istirahat dulu ya."]}},
        {**kb["intents"][0], "intent": "meaning_of_life",
         "patterns": {"en": ["what is the meaning of life", "meaning of life", "the meaning of life",
                             "what is the meaning of life really"],
                      "id": ["apa arti hidup", "makna hidup", "arti hidup itu apa", "apa sih arti hidup"]},
         "responses": {"en": ["42, some say."], "id": ["Kata orang, 42."]}},
        {**kb["intents"][0], "intent": "user_tells_name",
         "patterns": {"en": ["my name is delvin"], "id": ["nama saya delvin"]},
         "responses": {"en": ["Hi {user_name}!"], "id": ["Hai {user_name}!"]}},
    ]
    for intent in kb["intents"][-5:]:
        intent.update(context_set=None, context_required=None, follow_up={}, acknowledgments={}, responses_casual={})
    kb["intents"][-5]["context_set"] = "awaiting_yes_no"   # what_is_volcano: makes a leaked Context visible
    directory = tmp_path_factory.mktemp("topic_corpus")
    write_artifacts([
        Passage(0, "Volcano", "u1", "en", "wikipedia",
                "A volcano is a rupture in the crust of a planet. Volcanoes erupt when magma and gases escape "
                "from the magma chamber below the surface."),
        Passage(0, "Tiger", "u2", "en", "wikipedia",
                "The tiger is the largest living cat species. Tigers live in forests and grasslands of Asia."),
        Passage(0, "Pizza", "u3", "en", "wikipedia", "Pizza is an Italian dish of flattened dough with tomato."),
        Passage(0, "Mountain", "u4", "en", "wikipedia",
                "A mountain is an elevated portion of the crust, generally with steep sides; a volcano is one kind."),
        Passage(0, "Brain", "u5", "en", "wikipedia",
                "The brain is the organ that controls the nervous system and processes what the senses report."),
    ], directory)
    lexicon = LexiconGraph.from_seed(SEED)
    bot = Chatbot(kb, NORM, Config(), lexicon=lexicon)
    return Vito(bot, lexicon, Corpus.load(directory), FakeWiki(), RouterConfig(corpus_threshold=0.1))


def test_entity_named_in_query_beats_unrelated_intent(topic_vito):
    assert topic_vito.route("where do tigers live", ConversationState()) == "corpus"
    assert topic_vito.route("where do you live", ConversationState()) == "kb"


def test_how_question_about_defined_topic_goes_to_corpus(topic_vito):
    assert topic_vito.route("why is a volcano dangerous", ConversationState()) == "corpus"
    assert topic_vito.route("how big is a volcano", ConversationState()) == "corpus"
    assert topic_vito.route("what is a volcano", ConversationState()) == "kb"
    assert topic_vito.route("do you like pizza", ConversationState()) == "kb"   # chit-chat about a Corpus topic


def test_generic_title_word_does_not_steal_a_definition_question(topic_vito):
    """'Mountain' names only a generic word next to the Intent's own topic (volcano): the definition Intent stays."""
    assert topic_vito.route("what kind of mountain is a volcano", ConversationState()) == "kb"


def test_question_without_kb_match_uses_corpus_title_over_fallback(topic_vito):
    assert topic_vito.route("what does the brain do", ConversationState()) == "corpus"


def test_pronoun_topic_does_not_pull_chit_chat_to_corpus(topic_vito):
    """After a factual answer about tigers, 'how is it going' is small talk, not 'how is tiger going'."""
    state = ConversationState()
    assert topic_vito.reply("where do tigers live", state).source.kind == "corpus"
    assert topic_vito.route("how is it going", state) == "kb"


def test_question_about_the_user_or_bot_stays_in_kb(topic_vito):
    assert topic_vito.route("where do your tigers live", ConversationState()) == "kb"


def test_unused_kb_turn_does_not_leak_contexts(topic_vito):
    state = ConversationState()
    assert topic_vito.reply("how big is a volcano", state).source.kind == "corpus"
    assert not state.session.contexts


def test_bare_name_rejects_ordinary_words(topic_vito):
    for reply in ("kenapa?", "hello", "thanks", "Delvin"):
        state = ConversationState()
        state.session.contexts["awaiting_user_name"] = 2
        topic_vito.reply(reply, state)
        assert state.user_name == ("Delvin" if reply == "Delvin" else None), reply


def test_strong_kb_match_beats_lexical_query(topic_vito, monkeypatch):
    monkeypatch.setattr(topic_vito.lexicon, "definition", lambda word, lang: ("a gloss", "wordnet"))
    monkeypatch.setattr(topic_vito.lexicon, "related_words", lambda word, lang, relation, limit=4: ["x"])
    assert topic_vito.route("what is the meaning of life", ConversationState()) == "kb"


def test_web_search_has_one_time_budget(parts, monkeypatch):
    import vito as vito_module

    clock = {"now": 0.0}
    monkeypatch.setattr(vito_module.time, "monotonic", lambda: clock["now"])

    class SlowWiki(FakeWiki):
        def search(self, query, lang, limit=3):
            clock["now"] += vito_module.WEB_BUDGET   # a slow first language uses up the whole budget
            return super().search(query, lang, limit)

    wiki = SlowWiki()
    answer = make(parts, wiki).reply("who invented the mechanical calculator?", ConversationState())
    assert wiki.calls == 1 and answer.source.kind == "fallback"


def test_offered_topic_needs_exact_title_in_corpus(parts, tmp_path):
    """'Fatigue (material)' is not the 'Fatigue' the bot offered: fetch the offered article from the web instead."""
    bot, lexicon, _ = parts
    write_artifacts([Passage(0, "Fatigue (material)", "u", "en", "wikipedia",
                             "In materials science, fatigue is the initiation and propagation of cracks in a material "
                             "due to cyclic loading.")], tmp_path)
    human = Passage(-1, "Fatigue", "https://en.wikipedia.org/wiki/Fatigue", "en", "web",
                    "Fatigue is a state of tiredness that does not resolve with rest or sleep.")
    vito = Vito(bot, lexicon, Corpus.load(tmp_path), FakeWiki({"en": [human]}), RouterConfig(corpus_threshold=0.1))
    state = ConversationState()
    state.pending = {"kind": "search", "query": {"en": "Fatigue", "id": "Kelelahan"}}
    answer = vito.reply("yes", state)
    assert answer.source.kind == "web" and answer.source.title == "Fatigue"
