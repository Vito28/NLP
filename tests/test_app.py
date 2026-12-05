"""Tests for the Flask JSON API (app.py) over a test Vito (no network) and a temporary conversation store."""
import pytest

from app import create_app
from dialogue import ConversationStore
from test_vito import FakeWiki, PASCAL, make


@pytest.fixture
def client(parts, tmp_path):
    vito = make(parts, FakeWiki({"en": [PASCAL], "id": []}))
    return create_app(vito, ConversationStore(tmp_path / "vito.sqlite")).test_client()


@pytest.fixture(scope="module")
def parts(tmp_path_factory):
    from test_vito import parts as build
    return build.__wrapped__(tmp_path_factory)


def test_chat_creates_conversation_and_persists(client):
    first = client.post("/api/chat", json={"conversation_id": None, "message": "Nama saya Delvin"}).get_json()
    cid = first["conversation_id"]
    assert cid and len(cid) == 32
    second = client.post("/api/chat", json={"conversation_id": cid, "message": "siapa nama saya?"}).get_json()
    assert "Delvin" in second["reply"] and second["conversation_id"] == cid
    messages = client.get(f"/api/conversations/{cid}").get_json()["messages"]
    assert len(messages) == 4 and [m["role"] for m in messages] == ["user", "bot", "user", "bot"]
    assert messages[1]["meta"]["source"]["kind"] == "kb"


def test_chat_response_shape(client):
    body = client.post("/api/chat", json={"message": "siapa presiden pertama indonesia?"}).get_json()
    assert {"conversation_id", "reply", "lang", "source", "score", "breakdown", "intent", "candidates"} <= set(body)
    assert set(body["source"]) == {"kind", "title", "url", "passage", "used"}
    assert body["source"]["kind"] == "corpus" and 0 <= body["score"] <= 1
    assert all(len(pair) == 2 for pair in body["candidates"])


@pytest.mark.parametrize("message", ["", "🙂", "a" * 5000, "<img src=x onerror=alert(1)>", None, 42])
def test_forged_id_empty_and_odd_messages(client, message):
    response = client.post("/api/chat", json={"conversation_id": "zzz", "message": message})
    assert response.status_code == 200 and "reply" in response.get_json()


def test_bad_bodies(client):
    assert client.post("/api/chat", data="not json", content_type="text/plain").status_code == 200
    assert client.post("/api/chat", json=["list"]).status_code == 200
    assert client.post("/api/chat", json={"conversation_id": {"x": 1}, "message": "hi"}).status_code == 200


def test_delete(client):
    cid = client.post("/api/chat", json={"message": "hello"}).get_json()["conversation_id"]
    assert client.delete(f"/api/conversations/{cid}").get_json() == {"ok": True}
    assert client.get(f"/api/conversations/{cid}").get_json()["messages"] == []


def test_unknown_conversation_is_empty(client):
    assert client.get("/api/conversations/nope").get_json() == {"messages": []}


def test_old_routes_removed(client):
    assert client.post("/chat", json={"message": "hi"}).status_code in (404, 405)
    assert client.post("/reset").status_code in (404, 405)


def test_passenger_entry_exposes_application(monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "create_app", lambda *a, **k: "APP")
    import importlib
    import passenger_wsgi
    assert importlib.reload(passenger_wsgi).application == "APP"


# ---------------------------------------------------------------- Task 12: chat page

def test_index_page(client):
    page = client.get("/")
    html = page.get_data(as_text=True)
    assert page.status_code == 200
    assert "static/css/app.css" in html and "static/js/app.js" in html
    assert "Mau ngobrol apa hari ini?" in html and "Obrolan baru" in html
    for suggestion in ("Aku lagi capek 😴", "Btw artinya apa?", "Siapa Soekarno?", "Sinonim senang"):
        assert suggestion in html


def test_static_assets_served(client):
    css = client.get("/static/css/app.css")
    js = client.get("/static/js/app.js")
    assert css.status_code == 200 and len(css.data) > 1000
    assert js.status_code == 200 and b"renderMarkdown" in js.data and b"/api/chat" in js.data
