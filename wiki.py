"""Pencarian Wikipedia live untuk Factual Query yang tidak ditemukan di Corpus (ADR 0003).

Hanya teks yang diambil; peringkat kalimat tetap dihitung oleh TF-IDF + cosine milik proyek (corpus.best_sentences).
Kegagalan jaringan apa pun menghasilkan daftar kosong, sehingga Vito jatuh ke Fallback Response.
"""
from __future__ import annotations

from typing import Callable

import requests

from corpus import Passage
from corpus_build import USER_AGENT, page_url

GetJson = Callable[[str, dict], dict]


class WikipediaClient:
    def __init__(self, get_json: GetJson | None = None, timeout: float = 6.0):
        self.timeout = timeout
        self._get_json = get_json or self._http_get

    def _http_get(self, url: str, params: dict) -> dict:
        response = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def search(self, query: str, lang: str, limit: int = 3) -> list[Passage]:
        """Intro artikel teratas hasil pencarian Wikipedia `lang`, urut seperti hasil pencarian."""
        api = f"https://{lang}.wikipedia.org/w/api.php"
        try:
            hits = self._get_json(api, {"action": "query", "list": "search", "srsearch": query, "srlimit": limit,
                                        "format": "json", "formatversion": 2})["query"]["search"]
            if not hits:
                return []
            ids = [hit["pageid"] for hit in hits]
            pages = self._get_json(api, {"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                                         "pageids": "|".join(map(str, ids)), "exlimit": limit,
                                         "format": "json", "formatversion": 2})["query"]["pages"]
        except (requests.RequestException, KeyError, TypeError, ValueError):
            return []
        by_id = {page["pageid"]: page for page in pages if (page.get("extract") or "").strip()}
        return [Passage(-(rank + 1), by_id[pid]["title"], page_url(by_id[pid]["title"], lang), lang, "web",
                        by_id[pid]["extract"].strip().replace("\n", " "))
                for rank, pid in enumerate(ids) if pid in by_id]
