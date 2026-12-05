"""Vito: memilih Answer Source untuk setiap Query dan menyusun Reply-nya.

Urutan (spec Revisi 2, ADR 0003):
    penawaran tertunda ("boleh") → Lexical Query → Knowledge Base → "apa itu X" slang → Factual Query:
    KBBI → Corpus → Wikipedia live → Fallback Response.

    vito = Vito.load()
    answer = vito.reply("Hi saya capek", state)      # state: dialogue.ConversationState, diperbarui di tempat
    answer.text, answer.source.kind, answer.score
"""
from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

from chatbot import LANGS, Chatbot
from corpus import Corpus, Passage, best_sentences
from dialogue import ConversationState, extract_name, resolve_pronouns
from lexical import answer_lexical, parse_lexical_query
from lexicon import LexiconGraph
from wiki import WikipediaClient

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MAX_QUERY = 500
QUESTION_WORDS = {
    "id": {"apa", "apakah", "siapa", "siapakah", "kapan", "dimana", "mana", "mengapa", "kenapa", "bagaimana",
           "berapa", "jelaskan", "ceritakan", "sebutkan", "rangkum", "rangkumkan"},
    "en": {"what", "who", "whom", "whose", "when", "where", "why", "how", "which", "explain", "tell", "describe", "summarize", "summarise"},
}
# Kata tanya yang meminta lebih dari definisi; Intent what_is_* hanya menjawab "apa itu X".
DEEP_QUESTION = {"id": {"siapa", "siapakah", "kapan", "dimana", "mana", "mengapa", "kenapa", "bagaimana", "berapa"},
                 "en": {"who", "whom", "when", "where", "why", "how"}}
# Query tentang pengguna/bot sendiri ("how is your family", "bagaimana keluargamu") tetap urusan KB.
PERSONAL = {"id": {"aku", "saya", "gue", "gw", "gua"},
            "en": {"your", "yours", "yourself", "my", "mine", "myself", "i", "me", "im", "i'm"}}
NAME_INTENTS = {"user_tells_name", "do_you_know_me"}
STRONG_KB = 0.7      # Intent sekuat ini menang atas Lexical Query ("apa arti hidup"); Lexical Query asli di Dev ≤ 0.66
WEB_BUDGET = 8.0     # detik untuk seluruh pencarian Wikipedia live dalam satu Reply
FILLER = {"id": {"itu", "adalah", "ialah", "yang", "dong", "sih", "ya", "kah", "tentang", "dari", "di", "ke", "si", "sang"},
          "en": {"is", "are", "was", "were", "the", "a", "an", "of", "about", "me", "did", "does", "do", "to", "in"}}
NO_BREAKDOWN = {"lexical": 0.0, "semantic": 0.0, "classifier": 0.0}
COPY = {
    "id": {"other_lang": "Aku cuma nemu info dalam bahasa Inggris: ", "more": "Mau tahu lebih banyak tentang {title}?",
           "no_more": "Itu saja yang aku tahu tentang {title} 😊 Ada lagi yang ingin kamu tanyakan?"},
    "en": {"other_lang": "I only found this in Indonesian: ", "more": "Want to know more about {title}?",
           "no_more": "That's all I know about {title} 😊 Anything else you'd like to ask?"},
}


@dataclass
class Source:
    kind: str                         # kb | lexicon | kbbi | corpus | web | fallback
    title: str | None = None
    url: str | None = None
    passage: str | None = None
    used: list[str] = field(default_factory=list)


@dataclass
class Answer:
    text: str
    source: Source
    lang: str
    score: float
    breakdown: dict[str, float]
    intent: str | None = None
    candidates: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class RouterConfig:
    corpus_threshold: float = 0.15
    kb_trust: float = 0.4          # Intent KB dengan skor ≥ ini hanya dikalahkan Factual Query bila > ½ kata isinya asing


def is_factual(tokens: list[str], lang: str, unknown: list[str]) -> bool:
    """Factual Query: ada kata tanya dan ≥ 1 kata isi yang tidak dikenal Knowledge Base (`Chatbot.unknown_words`)."""
    questions = QUESTION_WORDS["id"] | QUESTION_WORDS["en"]
    return any(t in questions for t in tokens) and bool(unknown)


def _topic(tokens: list[str]) -> list[str]:
    skip = QUESTION_WORDS["id"] | QUESTION_WORDS["en"] | FILLER["id"] | FILLER["en"]
    return [t for t in tokens if t not in skip]


def _with_name(opener: str, name: str | None) -> str:
    return opener.replace("!", f", {name}!", 1) if name and "!" in opener else opener


class Vito:
    def __init__(self, bot: Chatbot, lexicon: LexiconGraph, corpus: Corpus, wiki: WikipediaClient | None,
                 router: RouterConfig = RouterConfig()):
        self.bot, self.lexicon, self.corpus, self.wiki, self.router = bot, lexicon, corpus, wiki, router
        bot.add_known_words(corpus.title_words())

    @classmethod
    def load(cls, data_dir: Path = DATA, wiki: WikipediaClient | None = None) -> "Vito":
        data_dir = Path(data_dir)
        bot = Chatbot.load(data_dir)
        params_path = data_dir / "params.json"
        params = json.loads(params_path.read_text(encoding="utf-8")) if params_path.exists() else {}
        router = RouterConfig(**params.get("router", {})) if isinstance(params.get("router"), dict) else RouterConfig()
        return cls(bot, bot.lexicon, Corpus.load(data_dir / "corpus"), wiki or WikipediaClient(), router)

    # ------------------------------------------------------------------- public

    def reply(self, query: str, state: ConversationState, rng: random.Random | None = None) -> Answer:
        query = str(query)[:MAX_QUERY]
        answer = self._answer(query, state, rng, dry_run=False)
        state.remember("user", query)
        state.remember("bot", answer.text)
        return answer

    def route(self, query: str, state: ConversationState) -> str:
        """Answer Source yang akan dipakai, tanpa jaringan dan tanpa mengubah `state` ("web" = akan dicari live)."""
        return self._answer(str(query)[:MAX_QUERY], copy.deepcopy(state), None, dry_run=True).source.kind

    # ------------------------------------------------------------------- routing

    def _answer(self, query: str, state: ConversationState, rng, dry_run: bool) -> Answer:
        tokens = self.bot.tokens(query)
        lang = self.bot.preprocess(query)["lang"] if tokens else "en"
        if not tokens:
            return self._fallback(query, state, rng)

        pending, state.pending = state.pending, None
        if pending and self._is_yes(tokens, lang):
            answer = self._resume(pending, lang, state, dry_run)
            if answer:
                return answer

        name = extract_name(query, self.lexicon.seed_forms(), is_word=self._is_ordinary_word)
        if not name and state.user_name is None and "awaiting_user_name" in state.session.contexts:
            name = self._bare_name(query, tokens, state)
            if name:
                state.user_name = name
                state.session.contexts.pop("awaiting_user_name", None)
                text = self.bot.respond("user_tells_name", lang, rng, state.register, {"user_name": name})
                return Answer(text, Source("kb", "user_tells_name"), lang, 1.0, dict(NO_BREAKDOWN), "user_tells_name")
        if name:
            state.user_name = name

        lexical = self._lexical(query, lang, state, before_kb=True)
        if lexical and not self._kb_is_strong(query, state):
            return lexical

        opener, rest = self.lexicon.split_opener(tokens, lang)
        state.register = self.lexicon.register(tokens, lang)
        slots = {"user_name": state.user_name} if state.user_name else {}
        # Salinan Session: bila jawaban KB tidak dipakai, Context dari Intent itu tidak boleh ikut aktif.
        untouched = copy.deepcopy(state.session)
        turn = self.bot.reply(" ".join(rest) if opener else query, state.session, rng,
                              register=state.register, slots=slots)
        prefix = ""
        if opener and not (turn.intent or "").startswith("greeting"):
            replies = self.lexicon.opener_reply(opener, turn.lang)
            prefix = _with_name(self.bot._pick(replies, rng), state.user_name) + " " if replies else ""
        # Kata ganti → topik terakhir hanya untuk Query yang sudah faktual ("kapan dia lahir"); keputusan
        # "apakah KB dilewati" memakai Query apa adanya, supaya "how is it going" tetap obrolan.
        plain = self.bot.expand_slang(tokens, lang)
        resolved = resolve_pronouns(plain, state.last_topic)
        unknown = self._unknown(resolved, lang)
        plain_unknown, plain_content = self._unknown(plain, lang), self._content(plain, lang)
        kb_is_weak = turn.intent is None or turn.score < self.router.kb_trust
        mostly_unknown = len(plain_unknown) > len(plain_content) / 2
        if is_factual(resolved, lang, unknown) and (kb_is_weak or mostly_unknown):
            # Kecocokan KB pada Query faktual hanya bertumpu pada kata tanya ("siapa …" → bot_name): jangan dipakai.
            state.session = untouched
            factual = self._factual(resolved, lang, state, dry_run)
            if not factual:
                return self._fallback(query, state, rng, turn)
            factual.text = prefix + factual.text
            factual.candidates = turn.ranking
            return factual

        if self._topic_overrides(turn, plain, lang):
            factual = self._factual(plain, lang, state, dry_run)
            if factual:
                state.session = untouched
                factual.text = prefix + factual.text
                factual.candidates = turn.ranking
                return factual

        if turn.intent:
            intent = self.bot.intent(turn.intent)
            if intent.get("search_query"):
                state.pending = {"kind": "search", "query": intent["search_query"]}
            state.last_relation = None
            return Answer(prefix + turn.text, Source("kb", turn.intent), turn.lang, min(max(turn.score, 0.0), 1.0),
                          turn.breakdown, turn.intent, turn.ranking)

        lexical = self._lexical(query, lang, state, before_kb=False)
        if lexical:
            return lexical
        return self._fallback(query, state, rng, turn)

    def _topic_overrides(self, turn, tokens: list[str], lang: str) -> bool:
        """Pertanyaan yang menyebut judul Passage Corpus secara utuh dijawab dari Corpus bila:
        tidak ada Intent yang cocok (lebih baik dari Fallback); Intent yang cocok tidak membahas judul itu
        (A: "where do tigers live" → bot_location) — untuk Intent definisi what_is_* judul harus mencakup lebih
        banyak kata Query daripada Intent-nya; atau pertanyaan siapa/kapan/mengapa/bagaimana tentang topik
        Intent what_is_* (B). Hanya bila Corpus punya Passage di atas `corpus_threshold`."""
        questions = QUESTION_WORDS["id"] | QUESTION_WORDS["en"]
        if not any(t in questions for t in tokens) or self._is_personal(tokens):
            return False
        hits = self.corpus.search(" ".join(tokens), lang, k=1)
        if not hits or hits[0][1] < self.router.corpus_threshold:
            return False
        title = set(self.bot.preprocess(hits[0][0].title, lang)["stems"])
        content = set(self.bot.preprocess(" ".join(_topic(tokens)), lang)["stems"])
        if not title or not title <= content:
            return False
        if turn.intent is None:
            return True
        covered = self.bot.intent_terms(turn.intent, turn.lang) & content
        definition = turn.intent.startswith("what_is_")
        if not title <= covered and (not definition or len(title) > len(covered)):
            return True
        deep = DEEP_QUESTION["id"] | DEEP_QUESTION["en"]
        return definition and any(t in deep for t in tokens)

    def _fallback(self, query: str, state: ConversationState, rng, turn=None) -> Answer:
        turn = turn or self.bot.reply(query, state.session, rng)
        text = turn.text if turn.intent is None else self.bot.fallback_text(turn.lang, rng)
        return Answer(text, Source("fallback"), turn.lang, min(max(turn.score, 0.0), 1.0), turn.breakdown,
                      None, turn.ranking)

    def _is_yes(self, tokens: list[str], lang: str) -> bool:
        words = self.lexicon.yes_words("id") | self.lexicon.yes_words("en")
        return len(tokens) <= 4 and (" ".join(tokens) in words or all(t in words for t in tokens))

    def _bare_name(self, query: str, tokens: list[str], state: ConversationState) -> str | None:
        """Jawaban satu-dua kata atas "siapa namamu?": bukan kata tanya/seed/ya/tidak, dan KB tidak yakin
        bahwa itu Intent lain ("haha", "good morning", "apa kabar")."""
        if not 1 <= len(tokens) <= 2 or not all(t.isalpha() for t in tokens):
            return None
        forms = (self.lexicon.seed_forms() | self.lexicon.yes_words("id") | self.lexicon.yes_words("en")
                 | self.lexicon.negations("id") | self.lexicon.negations("en")
                 | QUESTION_WORDS["id"] | QUESTION_WORDS["en"])
        if any(t in forms for t in tokens):
            return None
        probe = self.bot.reply(query, copy.deepcopy(state.session), None)
        if probe.intent and probe.intent not in NAME_INTENTS and probe.score >= self.router.kb_trust:
            return None
        return " ".join(t.capitalize() for t in tokens)

    def _is_ordinary_word(self, word: str) -> bool:
        word = word.lower()
        return any(word in self.bot.vocabulary(lang) or self.lexicon.has_word(word, lang) for lang in LANGS)

    def _is_personal(self, tokens: list[str]) -> bool:
        """Menyebut pengguna/bot: "your", "my", "aku", atau akhiran -mu/-ku pada kata yang dikenal ("keluargamu")."""
        if any(t in PERSONAL["id"] | PERSONAL["en"] for t in tokens):
            return True
        return any(len(t) > 4 and t[-2:] in ("mu", "ku") and self.lexicon.has_word(t[:-2], "id") for t in tokens)

    def _kb_is_strong(self, query: str, state: ConversationState) -> bool:
        probe = self.bot.reply(query, copy.deepcopy(state.session), None)
        return bool(probe.intent) and probe.score >= STRONG_KB

    def _unknown(self, tokens: list[str], lang: str) -> list[str]:
        text = " ".join(_topic(tokens))           # tanpa kata tanya/filler: "does" → "doe" bukan kata isi
        return self.bot.unknown_words(text, lang) if text else []

    def _content(self, tokens: list[str], lang: str) -> list[str]:
        text = " ".join(_topic(tokens))
        return self.bot.preprocess(text, lang)["stems"] if text else []

    def _lexical(self, query: str, lang: str, state: ConversationState, before_kb: bool) -> Answer | None:
        for query_lang in (lang, "en" if lang == "id" else "id"):
            parsed = parse_lexical_query(query, query_lang, state.last_relation)
            if not parsed or (parsed[0] == "what_is") == before_kb:
                continue
            found = answer_lexical(self.lexicon, parsed[0], parsed[1], query_lang)
            if found:
                text, origin = found
                state.last_relation = "meaning" if parsed[0] == "what_is" else parsed[0]
                kind = "kbbi" if origin == "kbbi" else "lexicon"
                return Answer(text, Source(kind, parsed[1]), query_lang, 1.0,
                              {"lexical": 1.0, "semantic": 0.0, "classifier": 0.0})
        return None

    # ------------------------------------------------------------------- factual

    def _factual(self, tokens: list[str], lang: str, state: ConversationState, dry_run: bool,
                 exact_title: str | None = None) -> Answer | None:
        """KBBI → Corpus → web. `exact_title` (topik yang ditawarkan KB): Corpus hanya dipakai bila ada Passage
        berjudul persis itu; "Fatigue (material)" bukan "Fatigue" yang ditawarkan."""
        topic = _topic(tokens)
        query = " ".join(tokens)
        if len(topic) == 1 and (entry := self.corpus.kbbi(topic[0])):
            return self._extractive(entry, query, lang, state, kind="kbbi", score=1.0)
        hits = self.corpus.search(query, lang)
        if exact_title:
            hits = [hit for hit in hits if hit[0].title.lower() == exact_title.lower()]
        if hits and hits[0][1] >= self.router.corpus_threshold:
            return self._extractive(hits[0][0], query, lang, state, kind="corpus", score=hits[0][1])
        if dry_run:
            return Answer("", Source("web"), lang, 0.0, dict(NO_BREAKDOWN))
        return self._web(" ".join(topic) or query, query, lang, state)

    def _web(self, topic: str, query: str, lang: str, state: ConversationState) -> Answer | None:
        if self.wiki is None:
            return None
        other = "en" if lang == "id" else "id"
        translated = " ".join(self.lexicon.translate(w, lang, other) or w for w in topic.split())
        start = time.monotonic()
        for search_lang, search_text in ((lang, topic), (other, translated)):
            if time.monotonic() - start >= WEB_BUDGET:    # Wikipedia lambat: jangan tunggu bahasa kedua
                break
            passages = self.wiki.search(search_text, search_lang)
            ranked = sorted(((best_sentences(p, f"{search_text} {query}")[1], i, p) for i, p in enumerate(passages)),
                            key=lambda item: (-item[0], item[1]))
            if ranked and ranked[0][0] > 0:
                self.corpus.add_cache(passages)
                passage = ranked[0][2]
                return self._extractive(passage, f"{search_text} {query}", lang, state, kind="web")
        return None

    def _extractive(self, passage: Passage, query: str, lang: str, state: ConversationState, kind: str,
                    score: float | None = None, skip: int = 0) -> Answer:
        sentences, sentence_score = best_sentences(passage, query, skip=skip)
        note = COPY[lang]["other_lang"] if passage.lang != lang else ""
        follow_up = COPY[lang]["more"].format(title=passage.title)
        state.pending = {"kind": "more", "passage": passage.__dict__, "used": skip + len(sentences),
                         "query": query, "source": kind}
        state.last_topic = passage.title
        state.last_relation = None
        match = score if score is not None else sentence_score
        return Answer(f"{note}{' '.join(sentences)} {follow_up}", Source(kind, passage.title, passage.url,
                      passage.text, sentences), lang, min(max(match, 0.0), 1.0),
                      {"lexical": min(max(match, 0.0), 1.0), "semantic": 0.0, "classifier": 0.0})

    def _resume(self, pending: dict, lang: str, state: ConversationState, dry_run: bool) -> Answer | None:
        if pending.get("kind") == "search":
            query = pending["query"].get(lang) or next(iter(pending["query"].values()))
            return self._factual(query.lower().split(), lang, state, dry_run, exact_title=query)
        if pending.get("kind") == "more":
            passage = Passage(**pending["passage"])
            used = int(pending.get("used", 0))
            answer = self._extractive(passage, pending.get("query", passage.title), lang, state,
                                      kind=pending.get("source", "corpus"), skip=used)
            if not answer.source.used:
                state.pending = None
                answer.text = COPY[lang]["no_more"].format(title=passage.title)
            return answer
        return None
