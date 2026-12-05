"""Tests for the live Wikipedia client (wiki.py). No network."""
import requests

from wiki import WikipediaClient


def fake_api(url, params):
    if params.get("list") == "search":
        return {"query": {"search": [{"pageid": 7, "title": "Blaise Pascal"}, {"pageid": 9, "title": "Pascaline"}]}}
    if params.get("prop") == "extracts":
        return {"query": {"pages": [
            {"pageid": 9, "title": "Pascaline", "extract": "The pascaline is a mechanical calculator invented by Blaise Pascal in 1642."},
            {"pageid": 7, "title": "Blaise Pascal", "extract": "Blaise Pascal was a French mathematician and physicist.\nHe invented an early calculator."}]}}
    raise AssertionError(params)


def test_search_returns_passages_in_search_order():
    passages = WikipediaClient(get_json=fake_api).search("who invented the mechanical calculator", "en")
    assert [p.title for p in passages] == ["Blaise Pascal", "Pascaline"]
    assert passages[0].url == "https://en.wikipedia.org/wiki/Blaise_Pascal" and passages[0].source == "web"
    assert passages[0].id < 0 and "He invented" in passages[0].text


def test_network_errors_give_empty_list():
    def dead(url, params):
        raise requests.Timeout("slow")
    assert WikipediaClient(get_json=dead).search("anything", "id") == []


def test_no_results():
    assert WikipediaClient(get_json=lambda u, p: {"query": {"search": []}}).search("zzzz", "id") == []
