"""Lexicon Graph: Concept ↔ Surface Form beserta relasinya, dibaca dari SQLite hasil lexicon_build.py.

Satu-satunya sumber pemetaan kata: tabel slang & synonym untuk normalisasi, Concept untuk skor semantik,
relasi WordNet untuk Lexical Query, Opener, Register, kata negasi dan kata persetujuan.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


class LexiconGraph:
    def __init__(self, connection: sqlite3.Connection):
        self._db = connection
        self._lock = threading.Lock()
        self._meta = {key: json.loads(value) for key, value in self._query("SELECT key, value FROM meta")}

    # ------------------------------------------------------------------- construction

    @classmethod
    def load(cls, path) -> "LexiconGraph":
        uri = f"file:{Path(path)}?mode=ro"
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

    def negations(self, lang: str) -> set[str]:
        return set(self._meta.get(f"negations_{lang}", []))

    def yes_words(self, lang: str) -> set[str]:
        return set(self._meta.get(f"yes_words_{lang}", []))


@lru_cache(maxsize=1)
def _default_lexicon() -> LexiconGraph:
    db = DATA / "lexicon.db"
    if db.exists():
        return LexiconGraph.load(db)
    return LexiconGraph.from_seed(json.loads((DATA / "lexicon_seed.json").read_text(encoding="utf-8")))
