"""Lexicon Graph: Concept ↔ Surface Form beserta relasinya, dibaca dari SQLite hasil lexicon_build.py.

Satu-satunya sumber pemetaan kata: tabel slang & synonym untuk normalisasi, Concept untuk skor semantik,
relasi WordNet untuk Lexical Query, Opener, Register, kata negasi dan kata persetujuan.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from functools import lru_cache
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
# Bobot Query Expansion per relasi (spec Q22); antonim hanya dipakai untuk negasi.
RELATION_WEIGHTS = {"synonym": 1.0, "hypernym": 0.5, "hyponym": 0.5, "meronym": 0.3, "related_to": 0.5}
EXPANSION_CAP = 20          # tetangga maksimum per relasi, supaya "animal" tidak membawa ratusan hiponim
WORD_RELATIONS = ("synonym", "antonym", "hyponym", "hypernym", "meronym")


class LexiconGraph:
    cache_limit = 100_000         # entri per cache kata; cache dikosongkan saat penuh (server jangka panjang)
    def __init__(self, connection: sqlite3.Connection):
        self._db = connection
        self._lock = threading.Lock()
        self._meta = {key: json.loads(value) for key, value in self._query("SELECT key, value FROM meta")}
        self._senses: dict[tuple[str, str], list[tuple[str, int, str]]] = {}
        self._signatures: dict[str, set[str]] = {}
        self._neighbours: dict[tuple[str, str], list[str]] = {}
        self._links: dict[tuple[str, str], tuple[list[str], list[str]]] = {}
        self._canonical: dict[str, dict[str, list[str]]] = {"en": {}, "id": {}}
        self._opener_replies: dict[str, dict[str, list[str]]] = {}
        self._opener_phrases: dict[tuple[str, ...], str] = {}
        for cid, en, id_, opener in self._query("SELECT id, canonical_en, canonical_id, opener_json FROM concept "
                                                "WHERE source='seed'"):
            for lang, text in (("en", en), ("id", id_)):
                if text:
                    self._canonical[lang].setdefault(text, []).append(cid)
            if opener is not None:
                self._opener_replies[cid] = json.loads(opener)
                for text in (en, id_):
                    if text:
                        self._opener_phrases[tuple(text.split())] = cid
        for text, cid in self._query("SELECT text, concept FROM form WHERE source='seed' AND concept IS NOT NULL"):
            if cid in self._opener_replies:
                self._opener_phrases.setdefault(tuple(text.split()), cid)
        self._casual: dict[str, set[str]] = {"en": set(), "id": set()}
        for text, lang in self._query("SELECT text, lang FROM form WHERE source='seed' "
                                      "AND register IN ('slang', 'singkatan', 'santai')"):
            self._casual[lang].add(text)

    # ------------------------------------------------------------------- construction

    @classmethod
    def load(cls, path) -> "LexiconGraph":
        uri = Path(path).resolve().as_uri() + "?mode=ro"   # file:///D:/... di Windows; spasi/% di-escape
        return cls(sqlite3.connect(uri, uri=True, check_same_thread=False))

    @classmethod
    def from_seed(cls, seed: dict) -> "LexiconGraph":
        from lexicon_build import build_lexicon

        return cls(build_lexicon(seed, ":memory:")["_connection"])

    @classmethod
    def default(cls) -> "LexiconGraph":
        """data/lexicon.db bila sudah dibangun, selain itu seed saja (tanpa WordNet)."""
        return _default_lexicon()

    def _query(self, sql: str, params: tuple = ()) -> list[tuple]:
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    # ------------------------------------------------------------------- normalisation tables

    def slang_table(self, lang: str) -> dict[str, str]:
        rows = self._query("SELECT text, expansion FROM form WHERE lang=? AND expansion IS NOT NULL "
                           "AND source='seed' ORDER BY rowid", (lang,))
        return dict(rows)

    def synonym_table(self, lang: str) -> dict[str, list[str]]:
        """Bentuk kanonik Concept → variasinya (form seed tanpa expansion), urutan seperti di seed."""
        column = "canonical_en" if lang == "en" else "canonical_id"
        rows = self._query(f"SELECT c.{column}, f.text FROM form f JOIN concept c ON c.id = f.concept "
                           f"WHERE f.lang=? AND f.source='seed' AND f.expansion IS NULL AND c.{column} IS NOT NULL "
                           f"ORDER BY f.rowid", (lang,))
        table: dict[str, list[str]] = {}
        for canonical, text in rows:
            if text != canonical:
                table.setdefault(canonical, []).append(text)
        return table

    # ------------------------------------------------------------------- concepts

    def _sense_rows(self, word: str, lang: str) -> list[tuple[str, int, str]]:
        """(concept, rank, source) untuk `word`, Concept seed dulu, lalu sense WordNet terurut frekuensi."""
        key = (word, lang)
        if key not in self._senses:
            rows = self._query("SELECT concept, MIN(rank), MIN(source) FROM form WHERE text=? AND lang=? "
                               "AND concept IS NOT NULL GROUP BY concept ORDER BY MIN(source)='wordnet', "
                               "MIN(rank), MIN(rowid)", (word, lang))
            _make_room(self._senses, self.cache_limit)
            self._senses[key] = rows
        return self._senses[key]

    def _signature(self, concept: str) -> set[str]:
        """Kata-kata gloss + semua lema Concept (untuk Lesk)."""
        if concept not in self._signatures:
            words = set()
            for gloss_en, gloss_id in self._query("SELECT gloss_en, gloss_id FROM concept WHERE id=?", (concept,)):
                words.update(re.findall(r"[a-z]+", f"{gloss_en or ''} {gloss_id or ''}".lower()))
            for (text,) in self._query("SELECT text FROM form WHERE concept=?", (concept,)):
                words.update(text.split())
            _make_room(self._signatures, self.cache_limit)
            self._signatures[concept] = words
        return self._signatures[concept]

    def _lemmas(self, concept: str, lang: str) -> list[str]:
        """Lema Concept dalam `lang`: yang makna utamanya Concept ini dan yang paling umum lebih dulu."""
        texts = [t for (t,) in self._query("SELECT text FROM form WHERE concept=? AND lang=? ORDER BY rank, rowid",
                                           (concept, lang))]

        def centrality(text: str) -> tuple[int, int]:
            senses = [c for c, _, source in self._sense_rows(text, lang) if source == "wordnet"]
            position = senses.index(concept) if concept in senses else len(senses)
            return (position > 0, -len(senses))      # makna utama dulu, lalu kata yang lebih umum

        return sorted(texts, key=centrality)

    def _seed_links(self, word: str, lang: str) -> tuple[list[str], list[str]]:
        """(Concept seed yang memuat `word` sebagai form/kanonik, synset WordNet yang ditautkan Concept itu)."""
        key = (word, lang)
        if key not in self._links:
            seed = [c for c, _, source in self._sense_rows(word, lang) if source == "seed"]
            seed += [c for c in self._canonical[lang].get(word, []) if c not in seed]
            linked = [d for c in seed for d in self._neighbours_of(c, "synonym") if d.startswith("wn:")]
            _make_room(self._links, self.cache_limit)
            self._links[key] = (seed, linked)
        return self._links[key]

    def _ordered_senses(self, word: str, lang: str) -> list[str]:
        """Sense WordNet `word`: tautan seed dulu, lalu urutan frekuensi."""
        _, linked = self._seed_links(word, lang)
        rest = [c for c, _, source in self._sense_rows(word, lang) if source == "wordnet" and c not in linked]
        return linked + rest

    def concepts(self, word: str, lang: str, context: Sequence[str] = (),
                 vocabulary: set[str] | None = None) -> list[str]:
        """Concept untuk `word`: semua Concept seed, ditambah satu sense WordNet terpilih.

        Sense disaring ke yang punya lema lain di `vocabulary` (bila tersisa ≥ 1), lalu dipilih dengan Lesk
        sederhana: irisan `context` dengan gloss + lema terbesar; seri → sense paling sering.
        """
        rows = self._sense_rows(word, lang)
        seed, linked = self._seed_links(word, lang)
        if linked:
            return seed + linked[:1]
        senses = [(c, rank) for c, rank, source in rows if source == "wordnet"]
        if not senses:
            return seed
        if vocabulary:
            kept = [(c, r) for c, r in senses if any(l != word and l in vocabulary for l in self._lemmas(c, lang))]
            senses = kept or senses
        context_words = {w for w in context if w != word}
        if not context_words or len(senses) == 1:
            return seed + [senses[0][0]]
        best = max(enumerate(senses), key=lambda item: (len(context_words & self._signature(item[1][0])), -item[0]))
        return seed + [best[1][0]]

    def _neighbours_of(self, concept: str, relation: str) -> list[str]:
        key = (concept, relation)
        if key not in self._neighbours:
            self._neighbours[key] = [d for (d,) in self._query(
                "SELECT dst FROM relation WHERE src=? AND rel=? LIMIT ?", (concept, relation, EXPANSION_CAP))]
        return self._neighbours[key]

    def expand(self, weights: dict[str, float]) -> dict[str, float]:
        """Tambahkan tetangga 1 lompatan dengan bobot RELATION_WEIGHTS × bobot asal (maksimum bila bentrok)."""
        out = dict(weights)
        for concept, weight in weights.items():
            for relation, factor in RELATION_WEIGHTS.items():
                for neighbour in self._neighbours_of(concept, relation):
                    out[neighbour] = max(out.get(neighbour, 0.0), weight * factor)
        return out

    def antonym(self, concept: str) -> str | None:
        """Antonim Concept; satelit adjektiva memakai antonim kepala (similar_to)."""
        direct = self._neighbours_of(concept, "antonym")
        if direct:
            return direct[0]
        for head in self._neighbours_of(concept, "related_to"):
            found = self._neighbours_of(head, "antonym")
            if found:
                return found[0]
        return None

    # ------------------------------------------------------------------- word lookups (Lexical Query)

    def form(self, text: str, lang: str) -> dict | None:
        rows = self._query("SELECT text, lang, concept, register, expansion, meaning_en, meaning_id, example "
                           "FROM form WHERE text=? AND lang=? AND source='seed' ORDER BY rowid LIMIT 1", (text, lang))
        if not rows:
            return None
        keys = ("text", "lang", "concept", "register", "expansion", "meaning_en", "meaning_id", "example")
        return dict(zip(keys, rows[0]))

    def related_words(self, word: str, lang: str, relation: str, limit: int = 4) -> list[str]:
        """Kata dalam `lang` yang berelasi `relation` dengan `word`, menelusuri sense dari yang paling sering."""
        if relation not in WORD_RELATIONS:
            raise ValueError(f"relation must be one of {WORD_RELATIONS}")
        found: list[str] = []

        def add(words):
            for w in words:
                if w != word and w not in found and len(found) < limit:
                    found.append(w)

        if relation == "synonym":
            for canonical, variants in self.synonym_table(lang).items():
                if word == canonical or word in variants:
                    add([canonical, *variants])
        # Hanya sense pertama yang menghasilkan jawaban, supaya makna yang jarang tidak tercampur.
        for concept in self._ordered_senses(word, lang):
            before = len(found)
            if relation == "synonym":
                add(self._lemmas(concept, lang))
            elif relation == "antonym":
                target = self.antonym(concept)
                add(self._lemmas(target, lang)[:1] if target else [])
            elif relation == "hypernym":
                frontier = [concept]
                for _ in range(3):          # naik sampai ada lema dalam bahasa ini
                    frontier = [h for c in frontier for h in self._neighbours_of(c, "hypernym")]
                    words = [w for h in frontier for w in self._lemmas(h, lang)[:1]]
                    if words:
                        add(words)
                        break
            else:
                for target in self._neighbours_of(concept, relation):
                    add(self._lemmas(target, lang)[:1])
            if len(found) > before and relation != "synonym":
                break
        return found

    def definition(self, word: str, lang: str) -> tuple[str, str] | None:
        """Arti kata: seed → KBBI (id) → gloss WordNet; elemen kedua menyebut sumbernya."""
        entry = self.form(word, lang)
        if entry and entry.get(f"meaning_{lang}"):
            return entry[f"meaning_{lang}"], "seed"
        if lang == "id":
            rows = self._query("SELECT definition FROM kbbi WHERE lemma=?", (word,))
            if rows:
                return rows[0][0], "kbbi"
        # Hanya makna utama: gloss dari makna lain ("makan" → "membuat film") lebih menyesatkan daripada tidak ada.
        column = "gloss_en" if lang == "en" else "gloss_id"
        senses = self._ordered_senses(word, lang)
        rows = self._query(f"SELECT {column} FROM concept WHERE id=?", (senses[0],)) if senses else []
        return (rows[0][0], "wordnet") if rows and rows[0][0] else None

    def translate(self, word: str, src: str, dst: str) -> str | None:
        for concept in self.concepts(word, src):
            lemmas = self._lemmas(concept, dst)
            if lemmas:
                return lemmas[0]
        return None

    # ------------------------------------------------------------------- Opener & Register

    def _opener_at(self, tokens: list[str], start: int) -> tuple[str | None, int]:
        longest = max((len(p) for p in self._opener_phrases), default=0)
        for size in range(min(longest, len(tokens) - start), 0, -1):
            concept = self._opener_phrases.get(tuple(tokens[start:start + size]))
            if concept:
                return concept, size
        return None, 0

    def split_opener(self, tokens: list[str], lang: str) -> tuple[str | None, list[str]]:
        """Lepas Opener di awal Query ("hi saya capek" → GREETING, ["saya", "capek"]).

        Opener hanya dilepas bila masih tersisa token yang bukan Opener; "halo" saja tetap sapaan biasa.
        """
        first, position = None, 0
        while position < len(tokens):
            concept, size = self._opener_at(tokens, position)
            if not concept:
                break
            first = first or concept
            position += size
        if first is None or position >= len(tokens):
            return None, tokens
        return first, tokens[position:]

    def opener_reply(self, concept: str, lang: str) -> list[str]:
        return list(self._opener_replies.get(concept, {}).get(lang, []))

    def register(self, tokens: list[str], lang: str) -> str:
        """"santai" bila ada token ber-register slang/singkatan/santai, selain itu "formal"."""
        return "santai" if any(t in self._casual[lang] for t in tokens) else "formal"

    def has_word(self, text: str, lang: str) -> bool:
        """Apakah `text` adalah form yang dikenal (seed, WordNet, Wordnet Bahasa, KBBI) dalam bahasa `lang`."""
        cache = self.__dict__.setdefault("_has_word_cache", {})
        if (text, lang) not in cache:
            _make_room(cache, self.cache_limit)
            cache[text, lang] = bool(self._query("SELECT 1 FROM form WHERE text=? AND lang=? LIMIT 1", (text, lang)))
        return cache[text, lang]

    def seed_forms(self) -> set[str]:
        """Semua teks form seed (slang, singkatan, sinonim) — kata yang pasti bukan nama orang."""
        if not hasattr(self, "_seed_form_set"):
            self._seed_form_set = {t for (t,) in self._query("SELECT text FROM form WHERE source='seed'")}
        return self._seed_form_set

    def negations(self, lang: str) -> set[str]:
        return set(self._meta.get(f"negations_{lang}", []))

    def yes_words(self, lang: str) -> set[str]:
        return set(self._meta.get(f"yes_words_{lang}", []))



def _make_room(cache: dict, limit: int) -> None:
    if len(cache) >= limit:
        cache.clear()


@lru_cache(maxsize=1)
def _default_lexicon() -> LexiconGraph:
    db = DATA / "lexicon.db"
    if db.exists():
        return LexiconGraph.load(db)
    return LexiconGraph.from_seed(json.loads((DATA / "lexicon_seed.json").read_text(encoding="utf-8")))
