"""Conversation State: Context, nama pengguna, topik terakhir, Register, penawaran tertunda, riwayat singkat.

    state = store.load(conversation_id)      # ID tak dikenal → state baru
    ... vito.reply(query, state) ...
    store.save(conversation_id, state)

Disimpan di SQLite server (bukan cookie Flask yang dibatasi 4 KB), dihapus setelah 30 hari (spec Q21/Q34).
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Collection

from chatbot import Session

HISTORY_LIMIT = 20                       # 10 giliran = 20 pesan

_NAME = r"([A-Za-z][A-Za-z'\-]*(?: [A-Za-z][A-Za-z'\-]*){0,2})"
# (pola, ambigu?) — pola ambigu ("call me later") juga dipakai di luar perkenalan, jadi kata yang dikenal
# hanya dianggap nama bila ditulis berhuruf kapital.
NAME_PATTERNS = [
    (rf"\bnama(?:ku| (?:saya|aku|gw|gue|gua))(?: (?:adalah|ialah))? {_NAME}", False),
    (rf"\bpanggil (?:aku|saya|gw|gue) {_NAME}", True),
    (rf"\bmy name(?: is|'s) {_NAME}", False),
    (rf"\bcall me {_NAME}", True),
]
# Kata pertama yang berarti "ini bukan nama".
NOT_A_NAME = {"bukan", "tidak", "gak", "nggak", "not", "rahasia", "secret", "apa", "what", "siapa", "who", "kamu",
              "you", "itu", "is", "adalah", "a", "the",
              # waktu dan derajat: "panggil aku nanti", "my name is very long", "nama saya susah dieja"
              "maybe", "later", "tomorrow", "today", "tonight", "now", "nanti", "besok", "kemarin", "sekarang",
              "very", "so", "too", "really", "quite", "sangat", "banget", "agak", "susah", "sulit", "long",
              "panjang", "aneh", "weird", "hard", "difficult"}
# Kata yang mengakhiri nama ("Delvin dari Medan", "Vin ya").
NAME_STOP = {"dari", "from", "and", "dan", "yang", "ya", "yah", "nih", "sih", "kak", "deh", "dong", "umur", "and",
             "i", "aku", "saya", "but", "tapi", "please", "pls"}
PRONOUNS = {"dia", "ia", "beliau", "he", "she", "it", "him", "her", "they", "them"}


def extract_name(text: str, known_forms: Collection[str] = (),
                 is_word: Callable[[str], bool] | None = None) -> str | None:
    """Nama dari kalimat perkenalan ("Nama saya adalah Delvin" → "Delvin"), atau None. `is_word` menandai kata
    biasa; pada pola ambigu kata biasa berhuruf kecil bukan nama ("call me maybe")."""
    for pattern, ambiguous in NAME_PATTERNS:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        words = []
        for word in match.group(1).split():
            if word.lower() in NAME_STOP:
                break
            words.append(word)
        if not words or words[0].lower() in NOT_A_NAME or any(w.lower() in known_forms for w in words):
            return None
        if ambiguous and is_word and any(w == w.lower() and is_word(w) for w in words):
            return None
        return " ".join(w[:1].upper() + w[1:].lower() for w in words)
    return None


def resolve_pronouns(tokens: list[str], last_topic: str | None) -> list[str]:
    """Ganti kata ganti orang/benda dengan topik terakhir ("kapan dia lahir" → "kapan soekarno lahir")."""
    if not last_topic:
        return list(tokens)
    topic = last_topic.lower().split()
    out = []
    for token in tokens:
        out.extend(topic if token in PRONOUNS else [token])
    return out


@dataclass
class ConversationState:
    session: Session = field(default_factory=Session)
    user_name: str | None = None
    last_topic: str | None = None
    register: str = "formal"
    last_relation: str | None = None
    pending: dict | None = None
    history: list[dict] = field(default_factory=list)

    def remember(self, role: str, text: str) -> None:
        self.history.append({"role": role, "text": text})
        del self.history[:-HISTORY_LIMIT]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["session"] = self.session.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict | None) -> "ConversationState":
        if not isinstance(data, dict):
            return cls()
        try:
            return cls(session=Session.from_dict(data.get("session")),
                       user_name=data.get("user_name"), last_topic=data.get("last_topic"),
                       register=data.get("register") or "formal", last_relation=data.get("last_relation"),
                       pending=data.get("pending"), history=list(data.get("history") or [])[-HISTORY_LIMIT:])
        except (TypeError, ValueError, AttributeError):
            return cls()


class ConversationStore:
    """Obrolan per ID acak: state JSON + pesan. Aman dipakai beberapa thread Flask."""

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS conversation(id TEXT PRIMARY KEY, state_json TEXT, updated_at REAL);
                CREATE TABLE IF NOT EXISTS message(cid TEXT, seq INTEGER, role TEXT, text TEXT, meta_json TEXT,
                                                   created_at REAL);
                CREATE INDEX IF NOT EXISTS message_cid ON message(cid, seq);
            """)
            self._db.commit()

    def _run(self, sql: str, params: tuple = ()) -> list[tuple]:
        with self._lock:
            rows = self._db.execute(sql, params).fetchall()
            self._db.commit()
            return rows

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex

    def load(self, cid: str) -> ConversationState:
        rows = self._run("SELECT state_json FROM conversation WHERE id=?", (str(cid),))
        if not rows:
            return ConversationState()
        try:
            return ConversationState.from_dict(json.loads(rows[0][0]))
        except (TypeError, ValueError):
            return ConversationState()

    def save(self, cid: str, state: ConversationState) -> None:
        self._run("INSERT INTO conversation VALUES (?,?,?) ON CONFLICT(id) DO UPDATE SET "
                  "state_json=excluded.state_json, updated_at=excluded.updated_at",
                  (str(cid), json.dumps(state.to_dict(), ensure_ascii=False), time.time()))

    def append(self, cid: str, role: str, text: str, meta: dict | None = None) -> None:
        self._run("INSERT INTO message VALUES (?, (SELECT COUNT(*) FROM message WHERE cid=?), ?, ?, ?, ?)",
                  (str(cid), str(cid), role, text, json.dumps(meta or {}, ensure_ascii=False), time.time()))

    def turns(self, cid: str) -> list[dict]:
        rows = self._run("SELECT role, text, meta_json FROM message WHERE cid=? ORDER BY seq", (str(cid),))
        return [{"role": role, "text": text, "meta": json.loads(meta or "{}")} for role, text, meta in rows]

    def delete(self, cid: str) -> None:
        self._run("DELETE FROM message WHERE cid=?", (str(cid),))
        self._run("DELETE FROM conversation WHERE id=?", (str(cid),))

    def purge(self, days: int = 30) -> int:
        cutoff = time.time() - days * 86400
        old = [cid for (cid,) in self._run("SELECT id FROM conversation WHERE updated_at < ?", (cutoff,))]
        for cid in old:
            self.delete(cid)
        return len(old)
