"""Bangun Lexicon Graph: data/lexicon_seed.json (+ WordNet/Wordnet Bahasa, + KBBI) → data/lexicon.db.

    python lexicon_build.py                 seed + WordNet (unduh sekali ke ~/nltk_data) + KBBI bila ada
    python lexicon_build.py --no-wordnet    seed saja
    python lexicon_build.py --kbbi data/raw/kbbi.sql --kbbi-table entri --kbbi-lemma kata --kbbi-def arti

Server tidak pernah menjalankan file ini; ia hanya membaca data/lexicon.db lewat lexicon.LexiconGraph.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
NLTK_DIR = Path.home() / "nltk_data"   # NLTK menolak folder yang bisa ditulis grup
OMW_IND = Path("corpora") / "omw-2.0" / "msa" / "wn-data-ind.tab"

SCHEMA = """
CREATE TABLE concept(id TEXT PRIMARY KEY, canonical_en TEXT, canonical_id TEXT, opener_json TEXT,
                     gloss_en TEXT, gloss_id TEXT, source TEXT);
CREATE TABLE form(text TEXT, lang TEXT, concept TEXT, register TEXT, expansion TEXT,
                  meaning_en TEXT, meaning_id TEXT, example TEXT, rank INTEGER, source TEXT);
CREATE TABLE relation(src TEXT, rel TEXT, dst TEXT);
CREATE TABLE kbbi(lemma TEXT PRIMARY KEY, definition TEXT);
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
"""
INDEXES = """
CREATE INDEX form_text ON form(text, lang);
CREATE INDEX form_concept ON form(concept, lang);
CREATE INDEX relation_src ON relation(src, rel);
"""


def _insert_seed(db: sqlite3.Connection, seed: dict) -> None:
    for cid, c in seed["concepts"].items():
        canonical = c.get("canonical") or {}
        opener = c.get("opener")
        db.execute("INSERT INTO concept VALUES (?,?,?,?,?,?,?)",
                   (cid, canonical.get("en"), canonical.get("id"),
                    json.dumps(opener, ensure_ascii=False) if opener is not None else None, None, None, "seed"))
        for target in c.get("related_to", []):
            db.execute("INSERT INTO relation VALUES (?,?,?)", (cid, "related_to", target))
        if c.get("antonym"):
            db.execute("INSERT INTO relation VALUES (?,?,?)", (cid, "antonym", c["antonym"]))
        if c.get("wordnet"):
            db.execute("INSERT INTO relation VALUES (?,?,?)", (cid, "synonym", wordnet_id(c["wordnet"])))
    for f in seed["forms"]:
        db.execute("INSERT INTO form VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (f["text"], f["lang"], f.get("concept"), f["register"], f.get("expansion"),
                    f.get("meaning_en"), f.get("meaning_id"), f.get("example"), 0, "seed"))
    for key in ("negations", "yes_words"):
        for lang, words in seed.get(key, {}).items():
            db.execute("INSERT INTO meta VALUES (?,?)", (f"{key}_{lang}", json.dumps(words, ensure_ascii=False)))


def wordnet_id(offset_pos: str) -> str:
    """"00926141-s" / "00926141-a" → "wn:00926141-a" (satelit adjektiva ditulis sebagai a)."""
    offset, pos = offset_pos.split("-")
    return f"wn:{int(offset):08d}-{'a' if pos == 's' else pos}"


def build_lexicon(seed: dict, out_path, wordnet_dir: Path | None = None, kbbi_path: Path | None = None,
                  **kbbi_columns) -> dict[str, int]:
    """Tulis Lexicon Graph ke `out_path` (boleh ":memory:"). Mengembalikan jumlah baris per tabel.

    Untuk ":memory:" koneksi yang terbuka disimpan di hasil dengan kunci "_connection".
    """
    if out_path != ":memory:":
        out_path = Path(out_path)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.unlink(missing_ok=True)
        db = sqlite3.connect(tmp)
    else:
        db = sqlite3.connect(":memory:", check_same_thread=False)
    db.executescript(SCHEMA)
    _insert_seed(db, seed)
    if wordnet_dir is not None:
        _insert_wordnet(db, Path(wordnet_dir))
        _insert_hints(db, seed.get("wordnet_hints", {}))
    if kbbi_path is not None and Path(kbbi_path).exists():
        db.executemany("INSERT OR IGNORE INTO kbbi VALUES (?,?)", load_kbbi(Path(kbbi_path), **kbbi_columns))
    db.executescript(INDEXES)
    db.commit()
    counts = {t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("concept", "form", "relation", "kbbi")}
    if out_path == ":memory:":
        counts["_connection"] = db
        return counts
    db.close()
    tmp.replace(out_path)
    return counts


# ======================================================================= WordNet + Wordnet Bahasa

def read_omw_ind(nltk_dir: Path) -> str:
    """Isi wn-data-ind.tab (Wordnet Bahasa) dari folder omw-2.0, atau langsung dari omw-2.0.zip bila NLTK tidak
    mengekstraknya (perilaku nltk.download di Windows)."""
    tab = Path(nltk_dir) / OMW_IND
    if tab.exists():
        return tab.read_text(encoding="utf-8")
    archive = Path(nltk_dir) / "corpora" / "omw-2.0.zip"
    if not archive.exists():
        raise FileNotFoundError(f"Wordnet Bahasa tidak ditemukan: {tab} atau {archive}")
    import zipfile

    with zipfile.ZipFile(archive) as zipped:
        return zipped.read(OMW_IND.relative_to("corpora").as_posix()).decode("utf-8")


def _insert_wordnet(db: sqlite3.Connection, nltk_dir: Path) -> None:
    import nltk

    if str(nltk_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(nltk_dir))
    from nltk.corpus import wordnet as wn

    def sid(synset) -> str:
        return wordnet_id(f"{synset.offset()}-{synset.pos()}")

    concepts, forms, relations = [], [], set()
    for synset in wn.all_synsets():
        cid = sid(synset)
        concepts.append((cid, None, None, None, synset.definition(), None, "wordnet"))
        for rank, lemma in enumerate(synset.lemmas()):
            forms.append((lemma.name().replace("_", " ").lower(), "en", cid, "formal", None, None, None,
                          (synset.examples() or [None])[0], _sense_rank(lemma), "wordnet"))
            for antonym in lemma.antonyms():
                relations.add((cid, "antonym", sid(antonym.synset())))
        for hyper in synset.hypernyms() + synset.instance_hypernyms():
            relations.add((cid, "hypernym", sid(hyper)))
            relations.add((sid(hyper), "hyponym", cid))
        for part in synset.part_meronyms() + synset.member_meronyms() + synset.substance_meronyms():
            relations.add((cid, "meronym", sid(part)))
        for similar in synset.similar_tos():
            relations.add((cid, "related_to", sid(similar)))
    db.executemany("INSERT OR IGNORE INTO concept VALUES (?,?,?,?,?,?,?)", concepts)
    db.executemany("INSERT INTO form VALUES (?,?,?,?,?,?,?,?,?,?)", forms)
    db.executemany("INSERT INTO relation VALUES (?,?,?)", sorted(relations))

    glosses = []
    ind_forms = []
    # Wordnet Bahasa tidak punya urutan sense; pakai frekuensi korpus SemCor synset Inggrisnya (negatif = sering dulu).
    rank_of = {sid(synset): -sum(lemma.count() for lemma in synset.lemmas()) for synset in wn.all_synsets()}
    for line in read_omw_ind(nltk_dir).splitlines():
        if line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        cid = wordnet_id(parts[0])
        if parts[1] == "ind:lemma":
            ind_forms.append((parts[2].replace("_", " ").lower(), "id", cid, "formal", None, None, None, None,
                              rank_of.get(cid, 0), "wordnet"))
        elif parts[1] == "ind:def" and len(parts) >= 4:
            glosses.append((parts[3], cid))
    db.executemany("INSERT INTO form VALUES (?,?,?,?,?,?,?,?,?,?)", ind_forms)
    db.executemany("UPDATE concept SET gloss_id = ? WHERE id = ? AND gloss_id IS NULL", glosses)


def _insert_hints(db: sqlite3.Connection, hints: dict[str, dict[str, str]]) -> None:
    """Petunjuk sense tulisan tangan: kata → synset yang harus jadi makna utama (rank sangat kecil)."""
    from nltk.corpus import wordnet as wn

    for lang, table in hints.items():
        for word, synset_name in table.items():
            synset = wn.synset(synset_name)
            cid = wordnet_id(f"{synset.offset()}-{synset.pos()}")
            db.execute("INSERT INTO form VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (word, lang, cid, "formal", None, None, None, None, -10**6, "wordnet"))


def _sense_rank(lemma) -> int:
    """Peringkat sense lema ini di antara semua sense kata yang sama (0 = paling sering)."""
    from nltk.corpus import wordnet as wn

    senses = wn.synsets(lemma.name())
    return senses.index(lemma.synset()) if lemma.synset() in senses else len(senses)


def ensure_wordnet(nltk_dir: Path = NLTK_DIR) -> Path:
    import nltk

    nltk_dir.mkdir(parents=True, exist_ok=True)
    for package in ("wordnet", "omw-2.0"):
        nltk.download(package, download_dir=str(nltk_dir), quiet=True)
    return nltk_dir


# ======================================================================= KBBI

def load_kbbi(path: Path, table: str = "kbbi", lemma_col: str = "lemma",
              definition_col: str = "definisi") -> list[tuple[str, str]]:
    """Baca (lema, definisi) dari file SQLite (.db/.sqlite) atau dump .sql yang kompatibel SQLite."""
    path = Path(path)
    if path.suffix == ".sql":
        db = sqlite3.connect(":memory:")
        db.executescript(path.read_text(encoding="utf-8", errors="replace"))
    else:
        db = sqlite3.connect(path)
    rows = db.execute(f'SELECT "{lemma_col}", "{definition_col}" FROM "{table}"').fetchall()
    db.close()
    seen, out = set(), []
    for lemma, definition in rows:
        if not lemma or not definition:
            continue
        key = str(lemma).strip().lower()
        if key not in seen:
            seen.add(key)
            out.append((key, str(definition).strip()))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-wordnet", action="store_true")
    parser.add_argument("--kbbi", type=Path, default=DATA / "raw" / "kbbi.sql")
    parser.add_argument("--kbbi-table", default="kbbi")
    parser.add_argument("--kbbi-lemma", default="lemma")
    parser.add_argument("--kbbi-def", default="definisi")
    parser.add_argument("--out", type=Path, default=DATA / "lexicon.db")
    args = parser.parse_args(argv)
    seed = json.loads((DATA / "lexicon_seed.json").read_text(encoding="utf-8"))
    wordnet_dir = None if args.no_wordnet else ensure_wordnet()
    kbbi = args.kbbi if args.kbbi.exists() else None
    if kbbi is None:
        print(f"KBBI tidak ditemukan di {args.kbbi}; dilewati")
    counts = build_lexicon(seed, args.out, wordnet_dir, kbbi, table=args.kbbi_table,
                           lemma_col=args.kbbi_lemma, definition_col=args.kbbi_def)
    print(f"{args.out}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
