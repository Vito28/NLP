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
