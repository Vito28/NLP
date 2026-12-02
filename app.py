"""UI chatbot berbasis Flask.

    python app.py          → buka http://127.0.0.1:5000
"""
from __future__ import annotations

import os
import random

from flask import Flask, jsonify, render_template, request, session

from chatbot import Chatbot, Session


def create_app(bot: Chatbot | None = None) -> Flask:
    app = Flask(__name__)
    app.secret_key = os.environ.get("CHATBOT_SECRET", "dev-only-secret")
    app.config["BOT"] = bot or Chatbot.load()
    rng = random.Random()

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/chat")
    def chat():
        message = str((request.get_json(silent=True) or {}).get("message", ""))[:500]
        state = Session.from_dict(session.get("chat"))
        turn = app.config["BOT"].reply(message, state, rng)
        session["chat"] = state.to_dict()
        return jsonify({
            "reply": turn.text, "intent": turn.intent, "lang": turn.lang,
            "score": round(turn.score, 3),
            "ranking": [[name, round(score, 3)] for name, score in turn.ranking],
            "contexts": state.contexts,
        })

    @app.post("/reset")
    def reset():
        session.pop("chat", None)
        return jsonify({"ok": True})

    return app


if __name__ == "__main__":
    print("Loading knowledge base and training the index...")
    create_app().run(debug=False, port=int(os.environ.get("PORT", 5000)))
