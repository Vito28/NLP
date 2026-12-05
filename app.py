"""Vito di web: halaman chat + API JSON.

    python app.py          → buka http://127.0.0.1:5000
    passenger_wsgi.py      → entry cPanel (Setup Python App)

API:
    POST   /api/chat                    {"conversation_id": str | null, "message": str}
    GET    /api/conversations/<id>      {"messages": [{"role", "text", "meta"}]}
    DELETE /api/conversations/<id>      {"ok": true}

Conversation State disimpan di SQLite (data/runtime/vito.sqlite), bukan cookie; obrolan > 30 hari dihapus.
"""
from __future__ import annotations

import os
import random
import re
import threading
import time
from dataclasses import asdict
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from dialogue import ConversationStore
from vito import MAX_QUERY, Vito

ROOT = Path(__file__).resolve().parent
STORE_PATH = ROOT / "data" / "runtime" / "vito.sqlite"
PURGE_EVERY = 3600              # detik
RETENTION_DAYS = 30
_ID = re.compile(r"[0-9a-f]{32}")


def _payload(answer, cid: str) -> dict:
    return {
        "conversation_id": cid,
        "reply": answer.text,
        "lang": answer.lang,
        "source": asdict(answer.source),
        "score": round(float(answer.score), 3),
        "breakdown": {k: round(float(v), 3) for k, v in answer.breakdown.items()},
        "intent": answer.intent,
        "candidates": [[name, round(float(score), 3)] for name, score in answer.candidates[:3]],
    }


def create_app(vito: Vito | None = None, store: ConversationStore | None = None) -> Flask:
    app = Flask(__name__)
    vito = vito or Vito.load()
    store = store or ConversationStore(STORE_PATH)
    rng = random.Random()
    lock = threading.Lock()                 # satu Reply sekaligus: Vito & state tidak thread-safe
    last_purge = [0.0]

    def housekeeping() -> None:
        vito.corpus.reload_if_changed()
        if time.time() - last_purge[0] > PURGE_EVERY:
            last_purge[0] = time.time()
            store.purge(RETENTION_DAYS)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/api/chat")
    def chat():
        body = request.get_json(silent=True)
        body = body if isinstance(body, dict) else {}
        message = body.get("message")
        message = (message if isinstance(message, str) else "")[:MAX_QUERY]
        cid = body.get("conversation_id")
        cid = cid if isinstance(cid, str) and _ID.fullmatch(cid) else store.new_id()
        with lock:
            housekeeping()
            state = store.load(cid)
            answer = vito.reply(message, state, rng)
            store.save(cid, state)
            payload = _payload(answer, cid)
            store.append(cid, "user", message)
            store.append(cid, "bot", answer.text, {k: payload[k] for k in ("source", "score", "breakdown", "intent",
                                                                          "candidates", "lang")})
        return jsonify(payload)

    @app.get("/api/conversations/<cid>")
    def conversation(cid: str):
        return jsonify({"messages": store.turns(cid)})

    @app.delete("/api/conversations/<cid>")
    def delete(cid: str):
        store.delete(cid)
        return jsonify({"ok": True})

    return app


if __name__ == "__main__":
    print("Memuat Knowledge Base, Lexicon Graph dan Corpus...")
    create_app().run(debug=False, port=int(os.environ.get("PORT", 5000)))
