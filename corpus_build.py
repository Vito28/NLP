"""Bangun Corpus offline: paragraf pembuka Wikipedia (ID & EN) + KBBI → data/corpus/.

    python corpus_build.py                         unduh ±10.000 artikel/bahasa, vektorkan
    python corpus_build.py --max-articles 2000     Corpus lebih kecil
    python corpus_build.py --kbbi data/raw/kbbi.sql
    python corpus_build.py --refresh               tanpa unduh: gabungkan cache web, fit ulang (untuk Cron)

Artefak: passages.sqlite, vectorizer_{lang}.joblib, matrix_{lang}.npz, rows_{lang}.npy.
Semua ditulis ke file .tmp lalu di-rename (atomik), sehingga server yang sedang jalan tidak membaca file setengah jadi.
"""
from __future__ import annotations

import argparse
import datetime
import functools
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from urllib.parse import quote

import joblib
import numpy as np
import requests
import scipy.sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from corpus import CORPUS_DIR, DATA, LANGS, Passage, analyze

USER_AGENT = "VitoChatbot/0.2 (educational project)"
VITAL_PREFIX = "Vital_articles/Level_4/"        # dipindah dari "Level/4/" (kini hanya redirect)
VITAL_SKIP = ("alerts", "Archive", "Draft", "Removed", "Candidates")
TITLE_SKIP = ("Main_Page", "Halaman_Utama", "-")
NAMESPACE_MARK = ":"           # Special:, Istimewa:, Wikipedia:, Berkas: …
BATCH = 20                     # batas exlimit untuk extracts intro
MIN_PARAGRAPH = 40
PAUSE = 0.5                    # detik antar-request; Wikipedia membalas 429 bila lebih rapat
_session = requests.Session()


_pace = {"pause": PAUSE}
MAX_PAUSE = 10.0
GIVE_UP_AFTER = 3600            # detik total menunggu 429 untuk satu request


def get_json(url: str, params: dict) -> dict:
    """GET JSON dengan User-Agent proyek dan jeda adaptif.

    429/5xx: tunggu Retry-After dan perlambat semua request berikutnya (jeda ×2, maks 10 s); sukses mempercepat
    lagi pelan-pelan. Rate limit bukan kegagalan; hanya galat jaringan (6×) atau menunggu > 1 jam yang menyerah.
    """
    waited, failures = 0.0, 0
    while True:
        try:
            response = _session.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=30)
        except (requests.ConnectionError, requests.Timeout):
            failures += 1
            if failures >= 6:
                raise
            time.sleep(5 * 2 ** failures)
            continue
        if response.status_code == 429 or response.status_code >= 500:
            _pace["pause"] = min(_pace["pause"] * 2, MAX_PAUSE)
            wait = min(float(response.headers.get("Retry-After") or 30), 120)
            waited += wait
            if waited > GIVE_UP_AFTER:
                raise requests.HTTPError(f"rate limited for over {GIVE_UP_AFTER}s: {url}")
            time.sleep(wait)
            continue
        response.raise_for_status()
        time.sleep(_pace["pause"])
        _pace["pause"] = max(PAUSE, _pace["pause"] * 0.95)
        return response.json()


def _api(lang: str) -> str:
    return f"https://{lang}.wikipedia.org/w/api.php"


def page_url(title: str, lang: str) -> str:
    return f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"


# ======================================================================= title selection

def _vital_titles(get_json) -> list[str]:
    pages = get_json(_api("en"), {"action": "query", "list": "allpages", "apprefix": VITAL_PREFIX, "apnamespace": 4,
                                  "aplimit": "max", "apfilterredir": "nonredirects", "format": "json",
                                  "formatversion": 2})["query"]["allpages"]
    titles: list[str] = []
    for page in pages:
        name = page["title"]
        if any(word in name for word in VITAL_SKIP):
            continue
        params = {"action": "query", "prop": "links", "titles": name, "plnamespace": 0, "pllimit": "max",
                  "redirects": 1, "format": "json", "formatversion": 2}
        while True:
            data = get_json(_api("en"), params)
            for result in data["query"]["pages"]:
                titles += [link["title"] for link in result.get("links", []) if link.get("ns", 0) == 0]
            if "continue" not in data:
                break
            params = {**params, **data["continue"]}
    return list(dict.fromkeys(titles))


def _langlinks(titles: list[str], lang: str, get_json) -> list[str]:
    found: dict[str, str] = {}
    for start in range(0, len(titles), 50):
        chunk = titles[start:start + 50]
        params = {"action": "query", "prop": "langlinks", "lllang": lang, "titles": "|".join(chunk),
                  "lllimit": "max", "format": "json", "formatversion": 2, "redirects": 1}
        while True:
            data = get_json(_api("en"), params)
            for page in data["query"]["pages"]:
                for link in page.get("langlinks", []):
                    found.setdefault(page["title"], link["title"])
            if "continue" not in data:
                break
            params = {**params, **data["continue"]}
    return [found[t] for t in titles if t in found] + [v for t, v in found.items() if t not in titles]


def _top_viewed(lang: str, get_json, months: int = 12) -> list[str]:
    views: dict[str, int] = {}
    today = datetime.date.today().replace(day=1)
    for back in range(1, months + 1):
        month = (today.month - back - 1) % 12 + 1
        year = today.year + (today.month - back - 1) // 12
        url = (f"https://wikimedia.org/api/rest_v1/metrics/pageviews/top/{lang}.wikipedia/all-access/"
               f"{year}/{month:02d}/all-days")
        try:
            items = get_json(url, {})["items"]
        except (requests.RequestException, KeyError, ValueError):
            continue
        for article in items[0]["articles"]:
            name = article["article"]
            if name in TITLE_SKIP or NAMESPACE_MARK in name:
                continue
            views[name] = views.get(name, 0) + article["views"]
    return [name.replace("_", " ") for name, _ in sorted(views.items(), key=lambda kv: -kv[1])]


def select_titles(lang: str, max_articles: int, get_json=get_json) -> list[str]:
    """Vital Articles level 4 (EN; ID lewat langlink) lalu artikel terpopuler 12 bulan, dipotong `max_articles`."""
    vital = _vital_titles(get_json)
    if lang != "en":
        vital = _langlinks(vital, lang, get_json)
    titles = list(dict.fromkeys(vital + _top_viewed(lang, get_json)))
    return titles[:max_articles]


# ======================================================================= download

def _passage_from_json(row: dict) -> Passage:
    return Passage(0, row["title"], row["url"], row["lang"], row["source"], row["text"])


def fetch_intros(titles: list[str], lang: str, get_json=get_json, checkpoint: Path | None = None) -> list[Passage]:
    """Satu Passage per paragraf intro (≥ 40 karakter).

    `checkpoint` (JSONL): setiap batch yang selesai ditambahkan ke file ini, dan judul yang sudah ada di sana
    tidak diunduh ulang — build yang terputus bisa dilanjutkan.
    """
    done: dict[str, list[Passage]] = {}
    if checkpoint and Path(checkpoint).exists():
        for line in Path(checkpoint).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.setdefault(row["requested"], [])
            if row.get("text"):
                done[row["requested"]].append(_passage_from_json(row))
    todo = [t for t in titles if t not in done]
    for start in range(0, len(todo), BATCH):
        chunk = todo[start:start + BATCH]
        data = get_json(_api(lang), {"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                                     "redirects": 1, "titles": "|".join(chunk), "exlimit": BATCH,
                                     "format": "json", "formatversion": 2})
        query = data.get("query", {})
        renamed = {r["from"]: r["to"] for key in ("normalized", "redirects") for r in query.get(key, [])}
        pages = {page["title"]: page for page in query.get("pages", [])}
        rows = []
        for requested in chunk:
            title = requested
            while title in renamed:
                title = renamed[title]
            page = pages.get(title, {})
            found = []
            for paragraph in (page.get("extract") or "").split("\n"):
                paragraph = paragraph.strip()
                if len(paragraph) >= MIN_PARAGRAPH:
                    found.append(Passage(0, page["title"], page_url(page["title"], lang), lang, "wikipedia",
                                         paragraph))
            done[requested] = found
            rows += [{"requested": requested, **p.__dict__} for p in found] or [{"requested": requested}]
        if checkpoint:
            Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
            with open(checkpoint, "a", encoding="utf-8") as handle:
                handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        print(f"  {lang}: {min(start + BATCH, len(todo))}/{len(todo)} judul baru", flush=True)
    # Satu judul akhir bisa diminta lewat beberapa redirect: simpan sekali saja.
    seen, passages = set(), []
    for title in titles:
        for p in done.get(title, []):
            if (p.title, p.text) not in seen:
                seen.add((p.title, p.text))
                passages.append(p)
    return passages


def kbbi_passages(path: Path, **columns) -> list[Passage]:
    from lexicon_build import load_kbbi

    return [Passage(0, lemma, f"https://kbbi.kemdikbud.go.id/entri/{quote(lemma)}", "id", "kbbi",
                    f"{lemma[:1].upper()}{lemma[1:]} adalah {definition}")
            for lemma, definition in load_kbbi(path, **columns)]


# ======================================================================= artifacts

SCHEMA = "(id INTEGER PRIMARY KEY, title TEXT, url TEXT, lang TEXT, source TEXT, text TEXT)"


def _replace(tmp: Path, final: Path) -> None:
    os.replace(tmp, final)


def write_artifacts(passages: list[Passage], out_dir: Path) -> dict[str, int]:
    """Tulis passages.sqlite + vectorizer/matrix/rows per bahasa secara atomik. Mengembalikan jumlah per bahasa."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_tmp = out_dir / "passages.sqlite.tmp"
    db_tmp.unlink(missing_ok=True)
    with sqlite3.connect(db_tmp) as db:
        db.execute(f"CREATE TABLE passage {SCHEMA}")
        db.execute(f"CREATE TABLE cache {SCHEMA}")
        db.execute("CREATE INDEX passage_kbbi ON passage(source, title)")
        for number, p in enumerate(passages, start=1):
            p.id = number
            db.execute("INSERT INTO passage VALUES (?,?,?,?,?,?)", (p.id, p.title, p.url, p.lang, p.source, p.text))
    counts = {}
    staged = []
    for lang in LANGS:
        rows = [p for p in passages if p.lang == lang]
        counts[lang] = len(rows)
        if not rows:
            continue
        vectorizer = TfidfVectorizer(analyzer=functools.partial(analyze, lang=lang), sublinear_tf=True, min_df=1)
        matrix = vectorizer.fit_transform([p.text for p in rows]).astype(np.float32)
        for name, writer in ((f"vectorizer_{lang}.joblib", lambda f: joblib.dump(vectorizer, f)),
                             (f"matrix_{lang}.npz", lambda f: scipy.sparse.save_npz(f, matrix)),
                             (f"rows_{lang}.npy", lambda f: np.save(f, np.array([p.id for p in rows], dtype=np.int64)))):
            tmp = out_dir / f"{name}.tmp"
            with open(tmp, "wb") as handle:
                writer(handle)
            staged.append((tmp, out_dir / name))
    # Matriks paling akhir: Corpus.reload_if_changed memantau mtime matrix_*.npz.
    _replace(db_tmp, out_dir / "passages.sqlite")
    for tmp, final in sorted(staged, key=lambda pair: pair[1].name.startswith("matrix")):
        _replace(tmp, final)
    return counts


def read_passages(out_dir: Path, include_cache: bool = True) -> list[Passage]:
    with sqlite3.connect(Path(out_dir) / "passages.sqlite") as db:
        tables = ("passage", "cache") if include_cache else ("passage",)
        rows = [row for table in tables for row in db.execute(f"SELECT * FROM {table} ORDER BY id")]
    seen, passages = set(), []
    for _, title, url, lang, source, text in rows:
        if (lang, text) not in seen:
            seen.add((lang, text))
            passages.append(Passage(0, title, url, lang, source, text))
    return passages


def refresh(out_dir: Path = CORPUS_DIR) -> dict[str, int]:
    """Gabungkan cache web ke Corpus dan fit ulang semua artefak (dijalankan Cron tiap malam)."""
    return write_artifacts(read_passages(out_dir), out_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-articles", type=int, default=10_000)
    parser.add_argument("--langs", nargs="+", default=list(LANGS))
    parser.add_argument("--kbbi", type=Path, default=DATA / "raw" / "kbbi.sql")
    parser.add_argument("--kbbi-table", default="kbbi")
    parser.add_argument("--kbbi-lemma", default="lemma")
    parser.add_argument("--kbbi-def", default="definisi")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--out", type=Path, default=CORPUS_DIR)
    parser.add_argument("--cache", type=Path, default=DATA / "raw" / "corpus_cache",
                        help="checkpoint unduhan (judul + intro); hapus untuk mengunduh ulang dari nol")
    args = parser.parse_args(argv)
    started = time.time()
    if args.refresh:
        counts = refresh(args.out)
    else:
        passages: list[Passage] = []
        for lang in args.langs:
            titles_file = args.cache / f"titles_{lang}_{args.max_articles}.json"
            if titles_file.exists():
                titles = json.loads(titles_file.read_text(encoding="utf-8"))
            else:
                titles = select_titles(lang, args.max_articles)
                titles_file.parent.mkdir(parents=True, exist_ok=True)
                titles_file.write_text(json.dumps(titles, ensure_ascii=False), encoding="utf-8")
            print(f"{lang}: {len(titles)} judul", flush=True)
            passages += fetch_intros(titles, lang, checkpoint=args.cache / f"intros_{lang}.jsonl")
            print(f"{lang}: {sum(p.lang == lang for p in passages)} Passage", flush=True)
        if args.kbbi.exists():
            passages += kbbi_passages(args.kbbi, table=args.kbbi_table, lemma_col=args.kbbi_lemma,
                                      definition_col=args.kbbi_def)
        else:
            print(f"KBBI tidak ditemukan di {args.kbbi}; dilewati")
        counts = write_artifacts(passages, args.out)
    print(f"{args.out}: {counts} dalam {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
