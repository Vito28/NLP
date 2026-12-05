"""Tests for conversation state, name extraction, pronouns and the SQLite store (dialogue.py)."""
import sqlite3
import time

import pytest

from chatbot import Session
from dialogue import ConversationState, ConversationStore, extract_name, resolve_pronouns


@pytest.mark.parametrize("text,name", [
    ("Nama saya adalah Delvin", "Delvin"), ("namaku delvin", "Delvin"), ("nama aku Delvin dari Medan", "Delvin"),
    ("my name is Austin Lee", "Austin Lee"), ("call me drew", "Drew"), ("panggil aku Vin ya", "Vin"),
    ("nama saya bukan urusanmu", None), ("my name is not important", None), ("aku capek", None),
    ("I'm tired", None), ("nama saya capek", None), ("siapa nama saya?", None)])
def test_extract_name(text, name):
    assert extract_name(text, known_forms={"capek"}) == name


def test_resolve_pronouns():
    assert resolve_pronouns(["kapan", "dia", "lahir"], "Soekarno") == ["kapan", "soekarno", "lahir"]
    assert resolve_pronouns(["when", "was", "he", "born"], "Albert Einstein") == ["when", "was", "albert", "einstein", "born"]
    assert resolve_pronouns(["kapan", "dia", "lahir"], None) == ["kapan", "dia", "lahir"]


def test_state_roundtrip_and_session():
    state = ConversationState(user_name="Delvin", last_topic="Soekarno", register="santai")
    state.session.contexts["awaiting_name"] = 2
    state.pending = {"kind": "search", "query": {"en": "x", "id": "y"}}
    restored = ConversationState.from_dict(state.to_dict())
    assert restored == state and isinstance(restored.session, Session)
    assert ConversationState.from_dict(None) == ConversationState()
    assert ConversationState.from_dict({"garbage": 1}) == ConversationState()


def test_history_capped():
    state = ConversationState()
    for i in range(30):
        state.remember("user", str(i))
    assert len(state.history) == 20 and state.history[-1]["text"] == "29"


def test_store_roundtrip_and_unknown_id(tmp_path):
    store = ConversationStore(tmp_path / "s.db")
    cid = store.new_id()
    state = store.load(cid)
    state.user_name = "Delvin"
    store.save(cid, state)
    store.append(cid, "user", "hi", {"source": "kb"})
    assert store.load(cid).user_name == "Delvin"
    assert store.turns(cid) == [{"role": "user", "text": "hi", "meta": {"source": "kb"}}]
    assert store.load("forged-id").user_name is None and store.turns("forged-id") == []
    store.delete(cid)
    assert store.turns(cid) == [] and store.load(cid).user_name is None


def test_purge(tmp_path):
    store = ConversationStore(tmp_path / "s.db")
    old, fresh = store.new_id(), store.new_id()
    for cid in (old, fresh):
        store.save(cid, ConversationState(user_name=cid))
        store.append(cid, "user", "hello")
    with sqlite3.connect(tmp_path / "s.db") as db:
        db.execute("UPDATE conversation SET updated_at=? WHERE id=?", (time.time() - 31 * 86400, old))
    assert store.purge(30) == 1
    assert store.turns(old) == [] and store.load(fresh).user_name == fresh


def test_extract_name_rejects_everyday_phrases():
    words = {"maybe", "later", "tomorrow", "nanti", "very", "long", "susah"}.__contains__
    for text in ("call me maybe", "call me later", "can you call me tomorrow", "i like the song call me maybe",
                 "panggil aku nanti ya", "nama saya susah dieja", "my name is very long"):
        assert extract_name(text, is_word=words) is None, text
    assert extract_name("call me hope", is_word={"hope"}.__contains__) is None
    assert extract_name("call me Hope", is_word={"hope"}.__contains__) == "Hope"   # capitalised: the user means it
    assert extract_name("my name is delvin", is_word=words) == "Delvin"
    assert extract_name("Nama saya Delvin", is_word=words) == "Delvin"
