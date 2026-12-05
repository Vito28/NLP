"""Corpus: Passage Wikipedia + KBBI (+ cache web) yang dicari dengan TF-IDF word 1–2 + cosine similarity.

Artefak dibangun offline oleh corpus_build.py di data/corpus/; modul ini hanya memuat dan mencari.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CORPUS_DIR = DATA / "corpus"
LANGS = ("en", "id")


@dataclass
class Passage:
    id: int
    title: str
    url: str
    lang: str
    source: str          # "wikipedia" | "kbbi" | "web"
    text: str


@lru_cache(maxsize=1)
def _skip_words() -> dict[str, frozenset[str]]:
    norm = json.loads((DATA / "normalization.json").read_text(encoding="utf-8"))
    return {lang: frozenset(norm["stopwords"][lang]) | frozenset(norm.get("function_words", {}).get(lang, []))
            for lang in LANGS}


@lru_cache(maxsize=1)
def _stemmer():
    from chatbot import _make_stemmers

    return _make_stemmers()


def analyze(text: str, lang: str) -> list[str]:
    """Fitur Passage/Query: token kata isi yang di-stem, unigram + bigram."""
    skip, stem = _skip_words()[lang], _stemmer()
    stems = [stem(lang, t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in skip]
    return stems + [f"{a} {b}" for a, b in zip(stems, stems[1:])]


# ======================================================================= search

import functools  # noqa: E402
import os  # noqa: E402
import sqlite3  # noqa: E402
import threading  # noqa: E402

import numpy as np  # noqa: E402

ABBREVIATIONS = {"ir", "dr", "prof", "drs", "hj", "h", "st", "mr", "mrs", "ms", "jr", "sr", "no", "dll", "dsb", "bpk",
                 "kol", "jend", "lt", "vs", "ca", "mt", "ft", "u.s", "e.g", "i.e", "a.n", "s.h", "s.e"}
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")
MIN_SENTENCE = 20          # potongan lebih pendek digabung ke kalimat berikutnya


def split_sentences(text: str) -> list[str]:
    merged: list[str] = []
    for part in (p.strip() for p in _SENTENCE_END.split(text)):
        if not part:
            continue
        last_word = merged[-1].rsplit(" ", 1)[-1].rstrip(".").lower() if merged else ""
        if merged and (len(merged[-1]) < MIN_SENTENCE or last_word in ABBREVIATIONS or len(last_word) == 1):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def best_sentences(passage: Passage, query: str, n: int = 2, skip: int = 0) -> tuple[list[str], float]:
    """`n` kalimat Passage yang paling mirip Query (TF-IDF word 1–2 di-fit lokal), urut seperti aslinya.

    `skip` melewati sekian kalimat terbaik (untuk "mau tahu lebih banyak?"). Skor seri → kalimat awal menang,
    karena definisi biasanya di kalimat pertama.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    sentences = split_sentences(passage.text)
    if not sentences:
        return [], 0.0
    analyzer = functools.partial(analyze, lang=passage.lang)
    try:
        vectorizer = TfidfVectorizer(analyzer=analyzer, sublinear_tf=True).fit(sentences + [query])
    except ValueError:                       # tidak ada kata isi sama sekali
        return sentences[skip:skip + n], 0.0
    matrix, query_vector = vectorizer.transform(sentences), vectorizer.transform([query])
    scores = (matrix @ query_vector.T).toarray().ravel()
    order = sorted(range(len(sentences)), key=lambda i: (-round(float(scores[i]), 6), i))
    chosen = sorted(order[skip:skip + n])
    return [sentences[i] for i in chosen], float(max((scores[i] for i in chosen), default=0.0))


TITLE_WEIGHT = 1.0   # bobot kecocokan topik Query dengan judul Passage (char_wb 3–5), dipilih di Dev Set


def _title_index(connection: sqlite3.Connection, lang: str, rows: np.ndarray) -> tuple:
    """TF-IDF char_wb 3–5 atas judul unik satu bahasa + peta baris matriks → judul (-1 = tanpa judul)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    title_of = dict(connection.execute("SELECT id, title FROM passage WHERE lang=?", (lang,)).fetchall())
    titles = sorted(set(title_of.values()))
    if not titles:
        return ()
    position = {title: i for i, title in enumerate(titles)}
    row_title = np.array([position.get(title_of.get(int(r)), -1) for r in rows], dtype=np.int64)
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, dtype=np.float32)
    return vectorizer, vectorizer.fit_transform(titles), row_title


class Corpus:
    """Artefak corpus_build.py yang dimuat ke memori; Corpus kosong bila artefak belum ada."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self._lock = threading.Lock()
        self._db: sqlite3.Connection | None = None
        self._index: dict[str, tuple] = {}
        self._mtimes: dict[str, float] = {}
        self._load()

    @classmethod
    def load(cls, directory: Path = CORPUS_DIR) -> "Corpus":
        return cls(directory)

    def _matrix_mtimes(self) -> dict[str, float]:
        return {lang: os.path.getmtime(path) for lang in LANGS
                if (path := self.directory / f"matrix_{lang}.npz").exists()}

    def _load(self) -> None:
        import joblib
        import scipy.sparse

        index = {}
        for lang in LANGS:
            files = [self.directory / f"{name}_{lang}.{ext}" for name, ext in
                     (("vectorizer", "joblib"), ("matrix", "npz"), ("rows", "npy"))]
            if all(f.exists() for f in files):
                index[lang] = (joblib.load(files[0]), scipy.sparse.load_npz(files[1]).tocsr(), np.load(files[2]))
        database = self.directory / "passages.sqlite"
        connection = sqlite3.connect(database, check_same_thread=False) if database.exists() else None
        if connection is not None:
            for lang, (vectorizer, matrix, rows) in index.items():
                index[lang] = (vectorizer, matrix, rows, *_title_index(connection, lang, rows))
        with self._lock:
            if self._db is not None:
                self._db.close()
            self._db, self._index, self._mtimes = connection, index, self._matrix_mtimes()

    def reload_if_changed(self) -> bool:
        if self._matrix_mtimes() == self._mtimes:
            return False
        self._load()
        return True

    def _passages(self, ids: list[int]) -> dict[int, Passage]:
        if not ids or self._db is None:
            return {}
        marks = ",".join("?" * len(ids))
        with self._lock:
            rows = self._db.execute(f"SELECT * FROM passage WHERE id IN ({marks})", ids).fetchall()
        return {row[0]: Passage(*row) for row in rows}

    def search(self, query: str, lang: str, k: int = 5) -> list[tuple[Passage, float]]:
        if lang not in self._index:
            return []
        vectorizer, matrix, rows, *titles = self._index[lang]
        scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
        if titles:
            title_vectorizer, title_matrix, row_title = titles
            topic = " ".join(w for w in re.findall(r"[^\W\d_]+", query.lower()) if w not in _skip_words()[lang])
            if topic:
                title_scores = np.append((title_matrix @ title_vectorizer.transform([topic]).T).toarray().ravel(), 0.0)
                # Judul hanya menguatkan Passage yang teksnya sudah cocok: kemiripan huruf judul saja bukan bukti topik.
                scores = np.where(scores > 0, (scores + TITLE_WEIGHT * title_scores[row_title]) / (1 + TITLE_WEIGHT), 0.0)
        top = [i for i in np.argsort(-scores, kind="stable")[:k] if scores[i] > 0]
        passages = self._passages([int(rows[i]) for i in top])
        return [(passages[int(rows[i])], float(min(scores[i], 1.0))) for i in top if int(rows[i]) in passages]

    def passages(self, lang: str) -> list[Passage]:
        """Semua Passage satu bahasa (untuk evaluasi/ablation)."""
        if self._db is None:
            return []
        with self._lock:
            rows = self._db.execute("SELECT * FROM passage WHERE lang=? ORDER BY id", (lang,)).fetchall()
        return [Passage(*row) for row in rows]

    def title_words(self) -> set[str]:
        """Kata (huruf kecil) dari semua judul Passage, untuk melindungi nama dari koreksi typo."""
        if self._db is None:
            return set()
        with self._lock:
            titles = self._db.execute("SELECT DISTINCT title FROM passage").fetchall()
        return {word for (title,) in titles for word in re.findall(r"[^\W\d_]+", title.lower())}

    def kbbi(self, lemma: str) -> Passage | None:
        if self._db is None:
            return None
        with self._lock:
            row = self._db.execute("SELECT * FROM passage WHERE source='kbbi' AND lower(title)=? LIMIT 1",
                                   (lemma.lower(),)).fetchone()
        return Passage(*row) if row else None

    def add_cache(self, passages: list[Passage]) -> None:
        """Simpan Passage hasil web; masuk ke matriks saat `corpus_build.py --refresh` berikutnya."""
        if self._db is None or not passages:
            return
        with self._lock:
            self._db.executemany("INSERT INTO cache VALUES (NULL,?,?,?,?,?)",
                                 [(p.title, p.url, p.lang, p.source, p.text) for p in passages])
            self._db.commit()
