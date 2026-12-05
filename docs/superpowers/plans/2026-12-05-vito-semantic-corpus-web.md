# Vito Revisi 2 — Lexicon Graph, Semantic, Corpus, Web, UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Vito menjawab obrolan dari Knowledge Base dengan skor leksikal + semantik (Lexicon Graph/WordNet), menjawab Lexical Query dari graf, menjawab Factual Query dari Corpus Wikipedia/KBBI lalu Wikipedia live, mengingat nama & topik, dan tampil di UI chat Tailwind dengan Answer Source + Match Score + panel Sumber.

**Architecture:** `chatbot.py` tetap mesin pencocok Intent KB (sekarang TF-IDF word+char + cosine Concept). Modul baru yang masing-masing satu tanggung jawab: `lexicon.py` (baca Lexicon Graph SQLite), `lexical.py` (Lexical Query), `corpus.py` (pencarian Passage + kalimat), `wiki.py` (Wikipedia live), `dialogue.py` (Conversation State + penyimpanan), `vito.py` (routing Answer Source + komposisi Reply). Skrip build offline `lexicon_build.py` dan `corpus_build.py` menghasilkan artefak yang hanya *dibaca* oleh server Flask (`app.py`, `passenger_wsgi.py`).

**Tech Stack:** Python 3.12 (`.venv`), scikit-learn, NLTK (Snowball; WordNet + OMW 2.0 hanya saat build), Sastrawi, joblib, scipy sparse `.npz`, SQLite (`sqlite3`), requests, Flask, Tailwind CSS v4 standalone CLI, pytest.

**Spec:** [docs/spec.md](../../spec.md) bagian "Revisi 2" (Q1–Q41) · istilah: [GLOSSARY.md](../../../GLOSSARY.md) · ADR 0001–0004 di `docs/adr/`.

## Global Constraints

- Tanpa model/embedding pretrained dan tanpa API LLM (ADR 0002). WordNet/OMW/KBBI adalah data leksikal, bukan model.
- Server hanya *memuat* artefak (`data/lexicon.db`, `data/corpus/*`); fit/unduh hanya di `lexicon_build.py` / `corpus_build.py`. `nltk.download` hanya di `lexicon_build.py`, ke `data/raw/nltk_data`.
- Bahasa `"en"` dan `"id"`; Reply mengikuti bahasa Query.
- Evaluasi deterministik: `rng=None` → varian pertama; web tidak pernah dipanggil di tes maupun evaluasi (klien Wikipedia selalu disuntikkan).
- KB: TF-IDF word 1–2 + `char_wb` 3–5. Corpus: TF-IDF word 1–2.
- Bobot ekspansi Concept awal: synonym 1.0, hypernym 0.5, hyponym 0.5, meronym 0.3, related_to 0.5; antonym hanya untuk negasi.
- Jawaban ekstraktif maks. 2 kalimat, tanpa "Menurut Wikipedia"; sumber hanya di panel Sumber.
- Riwayat: 10 giliran (20 pesan) per obrolan; data server dihapus setelah 30 hari.
- User-Agent HTTP: `VitoChatbot/0.2 (educational project)` — tanpa email/nama pemilik.
- Label UI berbahasa Indonesia; tidak memakai nama, logo, atau warna khas produk lain.
- Artefak besar di-`.gitignore`: `data/raw/`, `data/lexicon.db`, `data/corpus/`, `data/runtime/`, `tools/`.
- Setiap commit ke `main` (tanpa push), diakhiri `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Semua tes dijalankan dengan `.venv/bin/python -m pytest`.

## Keputusan implementasi yang memperjelas spec

- **Lexical Query bukan Intent Family.** `word_meaning`/`word_relation` (Q18/Q25) dijawab oleh parser templat di `lexical.py` atas Lexicon Graph. Alasannya: relasi WordNet mencakup puluhan ribu lema, dan satu Intent per lema akan membengkakkan index KB. Perilaku yang terlihat pengguna sama dengan spec.
- **Pemilihan makna (Q22):** sense disaring ke yang punya lema lain di kosakata KB (bila penyaringan menyisakan ≥1), lalu dipilih dengan Lesk sederhana (irisan konteks dengan gloss + lema). Seri → peringkat frekuensi WordNet.
- **`params.json` menjadi bertingkat:** `{"kb": {...Config}, "router": {"corpus_threshold": ...}}`; `Chatbot.load` tetap menerima format datar lama.

## File Structure

| File | Tanggung jawab |
|---|---|
| `data/lexicon_seed.json` | Sumber leksikon tulisan tangan: Concept, Surface Form, Opener, YES, negasi |
| `lexicon_build.py` | seed + WordNet/OMW (+ KBBI) → `data/lexicon.db` |
| `lexicon.py` | `LexiconGraph`: baca SQLite / seed; tabel slang & synonym; Concept; relasi; Opener; Register |
| `chatbot.py` | Mesin Intent KB: pipeline NLP, TF-IDF word+char, cosine Concept, classifier, Context, komposisi Response |
| `lexical.py` | Parsing & jawaban Lexical Query |
| `corpus_build.py` | Unduh intro Wikipedia, muat KBBI, vektorkan, `--refresh` |
| `corpus.py` | `Corpus`: muat artefak, cari Passage, kalimat terbaik, cache web |
| `wiki.py` | `WikipediaClient`: pencarian live |
| `dialogue.py` | `ConversationState`, ekstraksi nama, kata ganti, `ConversationStore` SQLite |
| `vito.py` | `Vito`: routing Answer Source, Opener, penawaran pencarian, `Answer` |
| `app.py`, `passenger_wsgi.py` | Flask API + entry cPanel |
| `templates/index.html`, `static/js/app.js`, `static/src/app.css` → `static/css/app.css` | UI |
| `evaluate.py` | + Routing Accuracy, metrik Factual, tuning bobot baru |
| `data/factual_test_set.json` | Factual & Lexical Query uji |

## Review Focus

1. **Wikipedia lambat/mati/tanpa jaringan** → Reply tetap datang (Fallback Response) dalam ≤ timeout klien; tidak ada exception ke pengguna. Tes di Task 10.
2. **Ekstraksi nama salah tangkap** ("nama saya bukan urusanmu", "my name is not important", "aku capek") → nama tidak tersimpan. Tes di Task 6.
3. **Artefak Corpus belum dibangun** (deploy baru) → aplikasi tetap start; Factual Query langsung ke web. Tes di Task 8 dan Task 10.
4. **ID obrolan palsu/tidak dikenal atau Query kosong/emoji saja/>500 karakter** → state baru, Fallback Response, tanpa error 500. Tes di Task 11.
5. **Reply berisi HTML** (`<img onerror=...>` dari Query yang dipantulkan atau teks web) → tampil sebagai teks. Renderer JS meng-escape dulu; tes API memastikan teks dikirim apa adanya dan cek manual di Task 12.

---

### Task 1: Lexicon seed, `LexiconGraph`, migrasi slang/synonym

**Files:**
- Create: `data/lexicon_seed.json`, `lexicon.py`, `lexicon_build.py`, `tests/test_lexicon.py`
- Modify: `data/normalization.json` (hapus `slang`, `synonyms`), `chatbot.py` (`Chatbot.__init__`, `Chatbot.load`), `tests/test_chatbot.py`, `tests/test_kb.py`, `tests/test_evaluate.py` (fixture), `.gitignore`, `requirements.txt` (+`requests`, `joblib`)

**Interfaces:**
- Produces:
  - Seed schema: `{"concepts": {ID: {"canonical": {"en": str|None, "id": str|None}, "opener": {"en": [str], "id": [str]}|null, "related_to": [ID], "wordnet": "00926141-a"|null}}, "forms": [{"text", "lang", "register": "formal"|"santai"|"slang"|"singkatan", "concept": ID|null, "expansion": str|null, "meaning_en": str|null, "meaning_id": str|null, "example": str|null}], "negations": {"en": [...], "id": [...]}}`. Concept `YES` wajib ada.
  - SQLite schema (`lexicon.db`): `concept(id PK, canonical_en, canonical_id, opener_json, gloss_en, gloss_id, source)`, `form(text, lang, concept, register, expansion, meaning_en, meaning_id, example, rank, source)` (index `text,lang`), `relation(src, rel, dst)` (index `src,rel`), `kbbi(lemma PK, definition)`, `meta(key PK, value)` (`negations_en`, `negations_id` sebagai JSON).
  - `lexicon_build.build_lexicon(seed: dict, out_path: Path, wordnet_dir: Path | None = None, kbbi_path: Path | None = None) -> dict[str, int]` (hitungan baris per tabel)
  - `LexiconGraph.load(path) -> LexiconGraph`, `LexiconGraph.from_seed(seed: dict) -> LexiconGraph` (SQLite `:memory:` lewat `build_lexicon`), `LexiconGraph.default() -> LexiconGraph` (`data/lexicon.db` bila ada, selain itu `from_seed(data/lexicon_seed.json)`)
  - `slang_table(lang) -> dict[str, str]` (form dengan `expansion`), `synonym_table(lang) -> dict[str, list[str]]` (canonical Concept → form tanpa expansion, kecuali canonical itu sendiri)
- `Chatbot(kb, normalization, config=Config(), lexicon: LexiconGraph | None = None)`; `None` → `LexiconGraph.default()`.

- [ ] **Step 1: Siapkan lingkungan** — `.venv` sudah ada; tambahkan `requests`, `joblib` ke `requirements.txt`, `.venv/bin/pip install -r requirements.txt`; tambahkan baris `.gitignore` dari Global Constraints.
- [ ] **Step 2: Migrasi data** dengan skrip sekali pakai di scratchpad (tidak di-commit): setiap `slang[lang][k] = v` → form `{text:k, lang, expansion:v, register: "santai" bila k mengandung apostrof atau v adalah bentuk panjang kontraksi, selain itu "singkatan" bila v ≥ 2 kata, selain itu "slang"}`; setiap `synonyms[lang][canonical]` → Concept `SYN_<lang>_<slug>` dengan `canonical[lang]=canonical` dan setiap variasi → form `{concept, register:"formal"}`. Tambahkan Concept Opener `GREETING`, `THANKS`, `BY_THE_WAY`, `OH` (dengan `opener` reply, mis. `GREETING.opener.id = ["Hai! 👋", "Halo! 👋"]`), Concept `YES` (form: ya, iya, iyaa, boleh, mau, oke, ok, sip, yes, yeah, yep, sure, okay, please), dan `negations` (`en`: not, no, never, dont, don't, isnt, isn't; `id`: tidak, gak, ga, nggak, enggak, bukan, belum, tak).
- [ ] **Step 3: Tes gagal** di `tests/test_lexicon.py`:

```python
SEED = json.loads((ROOT / "data/lexicon_seed.json").read_text(encoding="utf-8"))
OLD_SLANG_EN_SIZE, OLD_SLANG_ID_SIZE = 216, 253

def test_seed_tables_reproduce_old_normalization():
    lex = LexiconGraph.from_seed(SEED)
    assert len(lex.slang_table("en")) == OLD_SLANG_EN_SIZE and len(lex.slang_table("id")) == OLD_SLANG_ID_SIZE
    assert lex.slang_table("id")["gmn"] == "bagaimana"
    assert "how is it going" in lex.synonym_table("en")["how are you"]

def test_build_writes_sqlite(tmp_path):
    counts = build_lexicon(SEED, tmp_path / "lex.db")
    assert counts["form"] >= 469 and LexiconGraph.load(tmp_path / "lex.db").slang_table("en")["u"] == "you"
```

- [ ] **Step 4:** `.venv/bin/python -m pytest tests/test_lexicon.py -v` → FAIL (`ModuleNotFoundError: lexicon`).
- [ ] **Step 5: Implementasi** `build_lexicon` (tanpa WordNet/KBBI dulu) dan `LexiconGraph`; `Chatbot.__init__` membaca `lexicon.slang_table/synonym_table` menggantikan `normalization["slang"/"synonyms"]`; hapus kedua kunci dari `normalization.json`; `lexicon_build.py main()` dengan argumen `--no-wordnet`, `--kbbi PATH`.
- [ ] **Step 6:** `.venv/bin/python -m pytest` → semua tes lama + baru PASS (perilaku preprocessing identik).
- [ ] **Step 7: Commit** `feat: Lexicon Graph seed as single source for slang and synonyms`.

### Task 2: WordNet + WordNet Bahasa + KBBI ke Lexicon Graph; query Concept & relasi

**Files:**
- Modify: `lexicon_build.py`, `lexicon.py`, `tests/test_lexicon.py`
- Create: `tests/fixtures/mini_kbbi.sql`

**Interfaces:**
- Consumes: Task 1 schema.
- Produces (di `LexiconGraph`):
  - `concepts(word: str, lang: str, context: Sequence[str] = (), vocabulary: set[str] | None = None) -> list[str]` — Concept seed dulu; selain itu satu sense WordNet terpilih (aturan pemilihan makna di atas). ID Concept WordNet = `"wn:<offset>-<pos>"` (pos `s` ditulis `a`).
  - `expand(weights: dict[str, float]) -> dict[str, float]` — tambah tetangga 1 lompatan dengan `RELATION_WEIGHTS = {"synonym": 1.0, "hypernym": 0.5, "hyponym": 0.5, "meronym": 0.3, "related_to": 0.5}` × bobot asal; ambil maksimum bila bentrok.
  - `antonym(concept: str) -> str | None`, `negations(lang) -> set[str]`
  - `related_words(word: str, lang: str, relation: str, limit: int = 4) -> list[str]` — relation ∈ `synonym|antonym|hyponym|hypernym|meronym`; hasil dalam `lang`, tanpa `word` sendiri.
  - `definition(word: str, lang: str) -> tuple[str, str] | None` — urutan: seed `meaning_<lang>` → KBBI (hanya `id`) → gloss WordNet `<lang>`; nilai kedua `"seed"|"kbbi"|"wordnet"`.
  - `form(text: str, lang: str) -> dict | None` (baris form seed teratas)
  - `translate(word: str, src: str, dst: str) -> str | None` — lema `dst` pertama dari Concept terpilih `word` (Q11: kata kunci lintas bahasa).
- `build_lexicon(..., wordnet_dir=...)` membaca WordNet Inggris lewat `nltk.corpus.wordnet` dan Indonesia dari `<wordnet_dir>/corpora/omw-2.0/msa/wn-data-ind.tab` (`ind:lemma`, `ind:def`). Relasi disimpan per synset: `synonym` (antar lema satu synset ditangani lewat `form.concept`), `hypernym`, `hyponym`, `meronym` (part+member+substance), `antonym` (dari antonim lema). `rank` = urutan sense WordNet Inggris (0 = paling sering).
- KBBI: `load_kbbi(path: Path, table: str = "kbbi", lemma_col: str = "lemma", definition_col: str = "definisi") -> list[tuple[str, str]]` — file `.db/.sqlite` dibuka langsung; file `.sql` dieksekusi ke SQLite `:memory:`; nama tabel/kolom bisa diatur lewat argumen CLI `--kbbi-table/--kbbi-lemma/--kbbi-def`.

- [ ] **Step 1: Tes gagal** (WordNet-dependent ditandai `pytest.mark.skipif(not (ROOT/"data/lexicon.db").exists())` dan memakai `LexiconGraph.load(ROOT/"data/lexicon.db")`):

```python
def test_capek_and_tired_share_a_concept(full_lex):
    assert set(full_lex.concepts("capek", "id")) & set(full_lex.concepts("tired", "en"))

def test_relations(full_lex):
    assert "dingin" in full_lex.related_words("panas", "id", "antonym")
    assert any(w in full_lex.related_words("car", "en", "meronym", limit=20) for w in ("wheel", "engine", "car door", "bumper"))
    assert "lelah" in full_lex.related_words("capek", "id", "synonym")

def test_lesk_picks_context_sense(full_lex):
    assert full_lex.concepts("bank", "en", ["river", "water", "shore"]) != full_lex.concepts("bank", "en", ["money", "deposit"])

def test_expand_weights(full_lex):
    c = full_lex.concepts("cat", "en")[0]
    expanded = full_lex.expand({c: 1.0})
    assert expanded[c] == 1.0 and any(0 < w <= 0.5 for k, w in expanded.items() if k != c)

def test_kbbi_sql_loaded(tmp_path):
    build_lexicon(SEED, tmp_path / "l.db", kbbi_path=ROOT / "tests/fixtures/mini_kbbi.sql")
    assert LexiconGraph.load(tmp_path / "l.db").definition("laptop", "id")[1] == "kbbi"
```
`mini_kbbi.sql`: `CREATE TABLE kbbi(lemma TEXT, definisi TEXT);` + 3 baris (laptop, rindu, gabut).
- [ ] **Step 2:** jalankan → FAIL.
- [ ] **Step 3: Implementasi** build WordNet/OMW/KBBI + metode di atas. `lexicon_build.py` default: unduh `wordnet` + `omw-2.0` ke `data/raw/nltk_data` (sekali), KBBI dari `data/raw/kbbi.sql` bila ada.
- [ ] **Step 4:** `.venv/bin/python lexicon_build.py` → mencetak hitungan (harapan: form ≥ 250.000, relation ≥ 150.000); `.venv/bin/python -m pytest tests/test_lexicon.py -v` → PASS tanpa skip.
- [ ] **Step 5: Commit** `feat: WordNet, Wordnet Bahasa and KBBI in the Lexicon Graph`.

### Task 3: Mesin KB — TF-IDF word+char, cosine Concept, negasi via antonim

**Files:**
- Modify: `chatbot.py`, `evaluate.py` (`tune`, `ABLATIONS`), `tests/test_chatbot.py`, `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `LexiconGraph.concepts/expand/antonym/negations`.
- Produces:
  - `Config`: `representation="tfidf"` (default), + `char_weight: float = 0.5`, `semantic_weight: float = 0.3`, `use_semantic: bool = True`; `SCORING_PARAMS` + `char_weight`, `semantic_weight`.
  - `preprocess(text, lang)` → + kunci `"concepts": dict[str, float]` (setelah ekspansi; kosong bila `use_semantic=False`).
  - `Turn` + `breakdown: dict[str, float]` dengan kunci `lexical`, `semantic`, `classifier` (nilai untuk Intent terpilih, 0–1; `classifier` 0.0 bila matcher `ir`).
  - Skor: `lex = (1-char_weight)·cos_word + char_weight·cos_char`; `cos = (1-semantic_weight)·lex + semantic_weight·cos_concept`; matcher `ir` → `cos`; `hybrid` → `alpha·cos + (1-alpha)·p_clf`.
  - `Chatbot.load` membaca `params.get("kb", params)`.
- Char n-gram di atas `" ".join(filtered)` (sebelum stemming), `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))`. Classifier dilatih di `hstack([word, char])`. Vektor Concept: `DictVectorizer` + normalisasi L2. Negasi: token di `negations(lang)` diikuti kata yang Concept-nya punya `antonym` → Concept antonim menggantikan Concept kata itu.

- [ ] **Step 1: Tes gagal**:

```python
def test_concepts_cross_language_and_slang(bot_full):
    assert set(bot_full.preprocess("gw cpk bgt", "id")["concepts"]) & set(bot_full.preprocess("I'm exhausted", "en")["concepts"])

def test_negated_adjective_becomes_antonym(bot_full):
    happy = bot_full.preprocess("aku senang", "id")["concepts"]
    not_happy = bot_full.preprocess("aku gak senang", "id")["concepts"]
    assert set(happy) != set(not_happy)

def test_turn_has_breakdown(bot):
    t = bot.reply("hello")
    assert set(t.breakdown) == {"lexical", "semantic", "classifier"} and all(0 <= v <= 1 for v in t.breakdown.values())

def test_ir_score_is_weighted_lexical_plus_semantic(bot_ir):
    t = bot_ir.with_params(semantic_weight=0.25).reply("hello")
    assert t.score == pytest.approx(0.75 * t.breakdown["lexical"] + 0.25 * t.breakdown["semantic"])

def test_translate(full_lex):
    assert full_lex.translate("kucing", "id", "en") == "cat"
```
(`bot_full` = `Chatbot` atas `knowledge_base.json` + `LexiconGraph.load(data/lexicon.db)`, skip bila db tidak ada.)
- [ ] **Step 2:** jalankan → FAIL.
- [ ] **Step 3: Implementasi** di `chatbot.py`; `tune()` mengunci `representation="tfidf"` dan menambah grid `semantic_weight ∈ {0.0, 0.2, 0.4}`, `char_weight ∈ {0.0, 0.3, 0.5}`; `ABLATIONS` + `"tanpa semantic (Concept)": {"use_semantic": False}`, `"tanpa char n-gram": {"char_weight": 0.0}`.
- [ ] **Step 4:** `.venv/bin/python -m pytest` → PASS; `.venv/bin/python evaluate.py --split dev` → Top-1 dev tidak turun dari laporan sebelum perubahan (catat kedua angka di pesan commit).
- [ ] **Step 5: Commit** `feat: TF-IDF word+char lexical score and Concept-based semantic score`.

### Task 4: Lexical Query (`word_meaning`, `word_relation`) + makna slang

**Files:**
- Create: `lexical.py`, `tests/test_lexical.py`
- Modify: `data/lexicon_seed.json` (isi `meaning_en`, `meaning_id`, `example` untuk **setiap** form ber-register `slang`/`singkatan`)

**Interfaces:**
- Consumes: `LexiconGraph.form/definition/related_words`.
- Produces:
  - `parse_lexical_query(text: str, lang: str, last_relation: str | None = None) -> tuple[str, str] | None` — `(relation, word)`, relation ∈ `meaning|synonym|antonym|hyponym|meronym|hypernym`. Templat ID: "X artinya apa", "apa arti(nya) X", "arti kata X", "maksud X apa", "sinonim (dari|kata) X", "persamaan kata X", "lawan kata X", "antonim X", "contoh jenis X", "jenis-jenis X", "bagian dari X", "bagian X apa saja", "X termasuk apa". EN: "what does X mean", "meaning of X", "X meaning", "synonym(s) of/for X", "antonym of X", "opposite of X", "types of X", "kinds of X", "parts of X", "what is X a type of". Bila `last_relation` ada: "kalau X?" / "what about X?" → `(last_relation, X)`. Kata yang berupa nama diri bertitik/angka → `None`.
  - `answer_lexical(lexicon: LexiconGraph, relation: str, word: str, lang: str) -> tuple[str, str] | None` — `(teks, sumber)`; `None` bila graf tidak tahu.
- Templat jawaban (copy tetap):
  - meaning slang ID: `"{Word}" itu singkatan dari "{expansion}", artinya {meaning_id} 😊 Contoh: "{example}"` (tanpa bagian singkatan bila `expansion` kosong: `"{Word}" artinya {meaning_id} 😊 Contoh: "{example}"`). EN: `"{Word}" is short for "{expansion}", meaning {meaning_en} 😊 Example: "{example}"`.
  - meaning formal: ID `"{Word}" artinya {definition}.` EN `"{Word}" means {definition}.`
  - relasi ID: synonym `Sinonim "{word}" antara lain {list} 😊`, antonym `Lawan kata "{word}" adalah {list}.`, hyponym `Beberapa jenis {word}: {list}.`, meronym `{Word} punya bagian seperti {list}.`, hypernym `{Word} termasuk {list}.` EN: `Some synonyms for "{word}": {list} 😊`, `The opposite of "{word}" is {list}.`, `Some kinds of {word}: {list}.`, `A {word} has parts like {list}.`, `A {word} is a kind of {list}.` `{list}` = "a, b, dan c" (ID) / "a, b, and c" (EN).

- [ ] **Step 1: Tes gagal**:

```python
@pytest.mark.parametrize("text,lang,expected", [
    ("btw artinya apa?", "id", ("meaning", "btw")), ("apa arti gabut", "id", ("meaning", "gabut")),
    ("what does lowkey mean", "en", ("meaning", "lowkey")), ("sinonim capek apa?", "id", ("synonym", "capek")),
    ("lawan kata panas?", "id", ("antonym", "panas")), ("contoh jenis buah?", "id", ("hyponym", "buah")),
    ("bagian dari mobil apa?", "id", ("meronym", "mobil")), ("kucing termasuk apa?", "id", ("hypernym", "kucing")),
    ("opposite of hot", "en", ("antonym", "hot")), ("siapa presiden pertama indonesia", "id", None)])
def test_parse(text, lang, expected):
    assert parse_lexical_query(text, lang) == expected

def test_follow_up_reuses_relation():
    assert parse_lexical_query("kalau gabut?", "id", last_relation="meaning") == ("meaning", "gabut")

def test_slang_meaning_answer():
    text, source = answer_lexical(SEED_LEX, "meaning", "btw", "id")
    assert text.startswith('"Btw" itu singkatan dari "by the way"') and "Contoh:" in text and source == "seed"

def test_every_slang_form_has_meaning_and_example():
    missing = [f["text"] for f in SEED["forms"] if f["register"] in ("slang", "singkatan")
               and not (f["meaning_en"] and f["meaning_id"] and f["example"])]
    assert missing == []
```
- [ ] **Step 2:** jalankan → FAIL.
- [ ] **Step 3:** Implementasi `lexical.py`; lengkapi seed (meaning + example untuk semua form `slang`/`singkatan`, termasuk slang baru yang umum dan belum ada: gabut, mager, baper, gercep, santuy, otw, gws, wkwk, lowkey, highkey, ngl, fr, tbh, smh, fyi, asap).
- [ ] **Step 4:** `.venv/bin/python lexicon_build.py && .venv/bin/python -m pytest` → PASS.
- [ ] **Step 5: Commit** `feat: Lexical Query answers for meanings and word relations`.

### Task 5: Opener, Register, varian santai

**Files:**
- Modify: `lexicon.py`, `chatbot.py` (`reply`, `_compose`), `data/core_intents.json`, `kb_build.py` (`FIELDS`), `tests/test_lexicon.py`, `tests/test_chatbot.py`

**Interfaces:**
- Produces:
  - `LexiconGraph.split_opener(tokens: list[str], lang: str) -> tuple[str | None, list[str]]` — `(concept_opener, sisa_token)`; Opener hanya dilepas bila sisa berisi ≥ 1 token yang bukan Opener; frasa Opener multi-kata dicocokkan terpanjang dulu.
  - `LexiconGraph.opener_reply(concept: str, lang: str) -> list[str]`
  - `LexiconGraph.register(tokens: list[str], lang: str) -> str` — `"santai"` bila ada token dengan form ber-register `slang|singkatan|santai`, selain itu `"formal"`.
  - `Chatbot.reply(query, session=None, rng=None, *, register: str = "formal", slots: dict[str, str] | None = None) -> Turn` — `register == "santai"` dan Intent punya `responses_casual[lang]` → pakai itu. Opsi Response yang mengandung `{slot}` hanya dipilih bila semua slot tersedia; bila ada opsi yang terpenuhi slot, opsi tanpa slot diabaikan; placeholder diisi `str.format_map`.
  - Intent field opsional `responses_casual: {en: [], id: []}`; `kb_build.FIELDS` + `"responses_casual"`.

- [ ] **Step 1: Tes gagal**:

```python
def test_split_opener(seed_lex):
    assert seed_lex.split_opener(["hi", "saya", "capek"], "id") == ("GREETING", ["saya", "capek"])
    assert seed_lex.split_opener(["halo"], "id") == (None, ["halo"])

def test_register(seed_lex):
    assert seed_lex.register(["gw", "cape", "bgt"], "id") == "santai"
    assert seed_lex.register(["saya", "lelah"], "id") == "formal"

def test_casual_variant_and_slots(bot):
    assert bot.reply("aku capek", register="santai").text.startswith("Wah capek bgt ya 😅")
    assert "Delvin" in bot.reply("siapa namaku", slots={"user_name": "Delvin"}).text
    assert "{user_name}" not in bot.reply("siapa namaku").text
```
(`mini_kb.json` mendapat Intent `user_condition_tired` bila belum ada, dengan `responses_casual.id = ["Wah capek bgt ya 😅 Rebahan dulu gih."]`, dan Intent `do_you_know_me` dengan satu opsi ber-slot + satu tanpa slot.)
- [ ] **Step 2:** jalankan → FAIL.
- [ ] **Step 3:** Implementasi; tulis `responses_casual` (EN+ID, 2 varian) untuk Intent inti yang paling sering: semua `greeting*`, `asking_condition`, semua `user_condition_*`, `thanks`, `goodbye`, `good_night`, `bot_name`, `tell_joke`, `laughing`, `user_lazy`, `user_bored` (± 30 Intent).
- [ ] **Step 4:** `.venv/bin/python kb_build.py && .venv/bin/python -m pytest` → PASS.
- [ ] **Step 5: Commit** `feat: Opener detection, Register-aware casual responses and response slots`.

### Task 6: Conversation State, nama, kata ganti, penyimpanan SQLite

**Files:**
- Create: `dialogue.py`, `tests/test_dialogue.py`
- Modify: `data/core_intents.json` (`user_tells_name`, `do_you_know_me`, `bot_name`)

**Interfaces:**
- Produces:
  - `@dataclass ConversationState`: `contexts: dict[str, int]`, `user_name: str | None`, `last_topic: str | None`, `register: str = "formal"`, `last_relation: str | None`, `pending: dict | None`, `history: list[dict]` (`{"role": "user"|"bot", "text": str}`, maks. 20); `session` (property → `chatbot.Session` yang berbagi dict `contexts`), `remember(role, text)`, `to_dict()`, `from_dict(d | None)`.
  - `extract_name(text: str) -> str | None` — pola: `nama (saya|aku|gw|gue) (adalah )?X`, `panggil (aku|saya) X`, `my name is X`, `call me X`, `namaku X`. X = 1–3 kata alfabet, dikapitalisasi. Ditolak bila kata pertama X ∈ {bukan, tidak, not, rahasia, secret, apa, what, siapa} atau X adalah form di Lexicon Graph seed.
  - `resolve_pronouns(tokens: list[str], last_topic: str | None) -> list[str]` — ganti token ∈ {dia, ia, beliau, he, she, it, him, her, they} dengan token topik; `None` → tak berubah.
  - `ConversationStore(path: Path)`: `new_id() -> str` (`uuid4().hex`), `load(cid) -> ConversationState` (tidak dikenal/format salah → state baru), `save(cid, state)`, `append(cid, role, text, meta: dict | None = None)`, `turns(cid) -> list[dict]`, `delete(cid)`, `purge(days: int = 30) -> int`. Tabel: `conversation(id PK, state_json, updated_at)`, `message(cid, seq, role, text, meta_json, created_at)`.
- Copy Intent: `user_tells_name` id `["Hai {user_name}, salam kenal! 😊 Perkenalkan, aku Vito.", ...]`; `do_you_know_me` id `["Tentu! Nama kamu {user_name} 😊", "Kamu belum kasih tahu namamu. Siapa namamu? 😊"]` (EN setara). Opsi tanpa nama di `do_you_know_me` mengaktifkan `context_set: "awaiting_name"`.

- [ ] **Step 1: Tes gagal**:

```python
@pytest.mark.parametrize("text,name", [("Nama saya adalah Delvin", "Delvin"), ("namaku delvin", "Delvin"),
    ("my name is Austin Lee", "Austin Lee"), ("call me drew", "Drew"), ("nama saya bukan urusanmu", None),
    ("my name is not important", None), ("aku capek", None), ("I'm tired", None)])
def test_extract_name(text, name):
    assert extract_name(text) == name

def test_resolve_pronouns():
    assert resolve_pronouns(["kapan", "dia", "lahir"], "soekarno") == ["kapan", "soekarno", "lahir"]

def test_store_roundtrip_and_unknown_id(tmp_path):
    store = ConversationStore(tmp_path / "s.db"); cid = store.new_id()
    state = store.load(cid); state.user_name = "Delvin"; state.remember("user", "hi"); store.save(cid, state)
    assert store.load(cid).user_name == "Delvin" and store.load("forged-id").user_name is None

def test_history_capped():
    s = ConversationState()
    for i in range(30): s.remember("user", str(i))
    assert len(s.history) == 20 and s.history[-1]["text"] == "29"

def test_purge(tmp_path):  # set updated_at satu obrolan ke 31 hari lalu lewat SQL langsung
    assert store.purge(30) == 1 and store.load(old).history == [] and store.load(fresh).history != []
```
- [ ] **Step 2:** jalankan → FAIL.  **Step 3:** implementasi + data Intent.  **Step 4:** `.venv/bin/python kb_build.py && .venv/bin/python -m pytest` → PASS.
- [ ] **Step 5: Commit** `feat: conversation state with name memory, topic pronouns and SQLite store`.

### Task 7: Corpus build (Wikipedia + KBBI) dan artefak

**Files:**
- Create: `corpus_build.py`, `corpus.py` (bagian analyzer + `Passage`), `tests/test_corpus.py`

**Interfaces:**
- Produces:
  - `corpus.Passage` dataclass: `id: int`, `title: str`, `url: str`, `lang: str`, `source: str` (`"wikipedia"|"kbbi"|"web"`), `text: str`.
  - `corpus.analyze(text: str, lang: str) -> list[str]` — lowercase, token `[a-z0-9]+`, stopword `normalization.json`, stem (Snowball/Sastrawi, cache), lalu unigram + bigram. Dipakai lewat `functools.partial(analyze, lang=...)` agar joblib bisa mem-pickle.
  - `corpus_build.get_json(url: str, params: dict) -> dict` (User-Agent di Global Constraints, retry 3× backoff, jeda 0.2 s antar-request)
  - `corpus_build.select_titles(lang: str, max_articles: int, get_json=get_json) -> list[str]` — EN: Vital Articles level 4 (subhalaman `Wikipedia:Vital articles/Level/4/*`, link namespace 0) + top pageviews enwiki 12 bulan terakhir (REST `metrics/pageviews/top`); ID: langlink idwiki dari judul Vital EN + top pageviews idwiki 12 bulan. Buang `Main_Page`, `Halaman_Utama`, `Special:`, `Istimewa:`, `-`. Urutan: Vital dulu, lalu pageviews; dipotong ke `max_articles`.
  - `corpus_build.fetch_intros(titles, lang, get_json=get_json) -> list[Passage]` — `action=query&prop=extracts&exintro=1&explaintext=1&redirects=1`, 20 judul per request; satu Passage per paragraf intro ≥ 40 karakter.
  - `corpus_build.kbbi_passages(path) -> list[Passage]` — memakai `lexicon_build.load_kbbi`; teks `"{Lemma} adalah {definisi}"`, `source="kbbi"`, `url="https://kbbi.kemdikbud.go.id/entri/{lemma}"`.
  - `corpus_build.write_artifacts(passages: list[Passage], out_dir: Path) -> dict[str, int]` — `passages.sqlite` (tabel `passage(id, title, url, lang, source, text)`; tabel `cache` skema sama), `vectorizer_{lang}.joblib` (`TfidfVectorizer(analyzer=partial(analyze, lang=lang), sublinear_tf=True, min_df=1)`), `matrix_{lang}.npz`, `rows_{lang}.npy` (id Passage per baris). Tulis ke nama `.tmp` lalu `os.replace` (atomik).
  - CLI: `python corpus_build.py [--max-articles 10000] [--langs en id] [--kbbi data/raw/kbbi.sql] [--refresh]` — `--refresh` tanpa unduh: baca `passage` + `cache` dari `passages.sqlite` yang ada, gabungkan cache ke `passage`, kosongkan `cache`, tulis ulang artefak.

- [ ] **Step 1: Tes gagal** (tanpa jaringan; `get_json` palsu mengembalikan JSON statis):

```python
def test_fetch_intros_splits_paragraphs(fake_api):
    ps = fetch_intros(["Soekarno"], "id", get_json=fake_api)
    assert ps[0].title == "Soekarno" and ps[0].url == "https://id.wikipedia.org/wiki/Soekarno" and len(ps) == 2

def test_select_titles_filters_and_caps(fake_api):
    titles = select_titles("en", 3, get_json=fake_api)
    assert len(titles) == 3 and "Main_Page" not in titles

def test_write_artifacts_and_refresh(tmp_path):
    counts = write_artifacts(PASSAGES, tmp_path)
    assert counts == {"en": 2, "id": 2} and (tmp_path / "matrix_id.npz").exists()
    # tambah baris cache lalu refresh → 3 Passage id
```
- [ ] **Step 2:** jalankan → FAIL.  **Step 3:** implementasi.  **Step 4:** tes PASS, lalu build nyata: `.venv/bin/python corpus_build.py --max-articles 10000` (jaringan; catat jumlah Passage & ukuran `data/corpus` di pesan commit).
- [ ] **Step 5: Commit** `feat: offline Wikipedia + KBBI corpus build with TF-IDF artifacts`.

### Task 8: Pencarian Corpus dan kalimat terbaik

**Files:**
- Modify: `corpus.py`, `tests/test_corpus.py`

**Interfaces:**
- Produces:
  - `Corpus.load(directory: Path) -> Corpus` — artefak tak ada → Corpus kosong (`search` mengembalikan `[]`).
  - `Corpus.search(query: str, lang: str, k: int = 5) -> list[tuple[Passage, float]]` (cosine, menurun)
  - `Corpus.kbbi(lemma: str) -> Passage | None`
  - `Corpus.add_cache(passages: list[Passage]) -> None` (ke tabel `cache`; tidak mengubah matriks)
  - `Corpus.reload_if_changed() -> bool` (bandingkan `mtime` `matrix_*.npz`)
  - `best_sentences(passage: Passage, query: str, n: int = 2, skip: int = 0) -> tuple[list[str], float]` — pecah kalimat (regex `(?<=[.!?])\s+(?=[A-Z0-9"“(])`), TF-IDF word 1–2 di-fit lokal atas kalimat Passage, pilih `n` teratas setelah melewati `skip` kalimat terbaik, kembalikan dalam urutan aslinya + skor cosine tertinggi; kalimat pertama selalu ikut bila skornya seri (definisi biasanya di kalimat pertama).

- [ ] **Step 1: Tes gagal**:

```python
def test_search_ranks_topic_first(built_corpus):
    (top, score), *_ = built_corpus.search("siapa presiden pertama indonesia", "id")
    assert top.title == "Soekarno" and 0 < score <= 1

def test_missing_artifacts_give_empty_corpus(tmp_path):
    assert Corpus.load(tmp_path).search("apa itu", "id") == []

def test_best_sentences_max_two_in_order():
    sentences, score = best_sentences(P_SOEKARNO, "kapan soekarno lahir")
    assert 1 <= len(sentences) <= 2 and "lahir" in " ".join(sentences).lower() and score > 0

def test_reload_if_changed(tmp_path): ...  # tulis ulang artefak → True, lalu False
```
- [ ] **Step 2:** FAIL.  **Step 3:** implementasi.  **Step 4:** PASS.  **Step 5: Commit** `feat: corpus passage search and extractive sentence selection`.

### Task 9: Klien Wikipedia live

**Files:**
- Create: `wiki.py`, `tests/test_wiki.py`

**Interfaces:**
- Produces: `WikipediaClient(get_json: Callable[[str, dict], dict] | None = None, timeout: float = 6.0)`; `search(query: str, lang: str, limit: int = 3) -> list[Passage]` — `list=search` lalu `prop=extracts&exintro&explaintext` untuk `pageid` hasilnya; `source="web"`, `id` negatif (belum di Corpus). Exception/timeout jaringan apa pun → `[]`.

- [ ] **Step 1: Tes gagal**: hasil palsu → 1+ Passage dengan URL `https://{lang}.wikipedia.org/wiki/...`; `get_json` yang melempar `requests.Timeout` → `[]`.
- [ ] **Step 2:** FAIL. **Step 3:** implementasi (`requests.get(..., timeout=self.timeout)`). **Step 4:** PASS. **Step 5: Commit** `feat: live Wikipedia search client`.

### Task 10: `Vito` — routing Answer Source dan komposisi Reply

**Files:**
- Create: `vito.py`, `tests/test_vito.py`
- Modify: `data/core_intents.json` (field `search_query` + Follow-up penawaran untuk: `user_condition_tired`, `user_condition_sick`, `user_condition_stressed`, `user_condition_sad`, `user_cant_sleep`, `user_headache`, `user_anxious`, `user_need_motivation`, `user_cant_focus`, `user_procrastinating`, `user_overthinking`, `user_on_diet`), `kb_build.py` (validasi `search_query` punya `en` & `id`)

**Interfaces:**
- Consumes: `Chatbot.reply/preprocess`, `LexiconGraph.split_opener/opener_reply/register/concepts`, `parse_lexical_query/answer_lexical`, `Corpus.search/kbbi/add_cache`, `best_sentences`, `WikipediaClient.search`, `ConversationState`, `extract_name`, `resolve_pronouns`.
- Produces:
  - `@dataclass Source`: `kind: str` (`kb|lexicon|kbbi|corpus|web|fallback`), `title: str | None`, `url: str | None`, `passage: str | None`, `used: list[str]` (kalimat terpakai).
  - `@dataclass Answer`: `text`, `source: Source`, `lang`, `score: float` (Match Score 0–1), `breakdown: dict[str, float]`, `intent: str | None`, `candidates: list[tuple[str, float]]`.
  - `@dataclass RouterConfig`: `corpus_threshold: float = 0.15`.
  - `Vito(bot, lexicon, corpus, wiki: WikipediaClient | None, router: RouterConfig = RouterConfig())`; `Vito.load(data_dir: Path = DATA, wiki: WikipediaClient | None = WikipediaClient()) -> Vito`.
  - `Vito.reply(query: str, state: ConversationState, rng=None) -> Answer` (memperbarui `state`, termasuk `remember` kedua giliran).
  - `Vito.route(query: str, state: ConversationState) -> str` — sumber yang *direncanakan* tanpa jaringan (`web` berarti "akan dicari live").
  - `is_factual(tokens: list[str], lang: str, kb_vocabulary: set[str]) -> bool` — ada kata tanya (`apa siapa kapan dimana mana mengapa kenapa bagaimana berapa jelaskan ceritakan what who when where why how which explain tell`) **dan** ≥ 1 token isi di luar kosakata KB, atau ≥ 2 token isi di luar kosakata KB tanpa kata tanya.
- Alur `reply` (urutan tetap):
  1. Query kosong setelah dibersihkan → Fallback.
  2. `extract_name` → simpan `state.user_name`; bila Context `awaiting_name` aktif dan Query 1–2 kata alfabet yang bukan form leksikon → itu nama.
  3. `state.pending` ada dan Concept Query ∈ `YES` → `kind=="search"`: cari `pending.query[lang]` lewat jalur Corpus/web; `kind=="more"`: `best_sentences(passage, query, skip=used)` lalu Follow-up lagi. Selain itu `pending=None`.
  4. `split_opener`; `register` → `state.register`.
  5. KB: `bot.reply(sisa, state.session, rng, register=..., slots={"user_name": ...})`; Intent ada → sumber `kb`; bila Intent punya `search_query` → `state.pending={"kind":"search","query":...}`.
  6. `parse_lexical_query(..., state.last_relation)` → `answer_lexical`; berhasil → sumber `lexicon` (atau `kbbi` bila sumber definisi KBBI), `state.last_relation` diperbarui.
  7. `is_factual` (token setelah `resolve_pronouns`) → topik satu kata dan `corpus.kbbi(topik)` ada → `kbbi`; selain itu `corpus.search(lang Query)`, skor ≥ `corpus_threshold` → `corpus`; selain itu `wiki.search` di bahasa Query lalu bahasa lain (token topik diganti `lexicon.translate` bila ada) → `web` (Passage hasil masuk `corpus.add_cache`). Jawaban = `best_sentences` (≤ 2), prefix `"Aku cuma nemu info dalam bahasa Inggris: "` / `"I only found this in Indonesian: "` bila bahasanya beda, Follow-up `"Mau tahu lebih banyak tentang {title}?"` / `"Want to know more about {title}?"`, `state.pending={"kind":"more", ...}`, `state.last_topic=title`.
  8. Selain itu → Fallback Response (`source.kind="fallback"`, skor = skor KB tertinggi).
  9. Opener dilepas di langkah 4 → `opener_reply` (dengan `", {user_name}"` sebelum tanda seru bila nama diketahui, mis. "Hai, Delvin! 👋") ditaruh di depan teks.
  - Match Score: KB → `turn.score` dibatasi ke [0, 1]; lexicon/kbbi → 1.0; corpus/web → skor `best_sentences`; breakdown corpus/web: `{"lexical": skor, "semantic": 0.0, "classifier": 0.0}`.

- [ ] **Step 1: Tes gagal** (`Vito` di atas mini KB + seed lexicon + Corpus fixture Task 8 + `FakeWiki`):

```python
def test_opener_and_tired(vito, state):
    a = vito.reply("Hi saya capek", state)
    assert a.text.startswith("Hai! 👋") and a.intent == "user_condition_tired" and a.source.kind == "kb"

def test_offer_then_yes_searches(vito, state):
    vito.reply("aku capek", state); a = vito.reply("boleh", state)
    assert a.source.kind in ("corpus", "web") and "Menurut" not in a.text

def test_name_memory(vito, state):
    vito.reply("Nama saya adalah Delvin", state)
    assert "Delvin" in vito.reply("siapa nama saya?", state).text

def test_lexical_route(vito, state):
    assert vito.reply("btw artinya apa?", state).source.kind == "lexicon"

def test_factual_corpus_then_pronoun(vito, state):
    a = vito.reply("siapa presiden pertama indonesia?", state)
    assert a.source.kind == "corpus" and a.source.title == "Soekarno" and len(a.source.used) <= 2
    assert vito.route("kapan dia lahir?", state) == "corpus"

def test_web_down_gives_fallback(vito_dead_wiki, state):
    assert vito_dead_wiki.reply("siapa penemu kalkulator mekanik pascal?", state).source.kind == "fallback"

def test_chitchat_never_goes_to_web(vito, state):
    vito.reply("asdfgh qwerty", state); assert vito.fake_wiki.calls == 0

def test_language_mismatch_note(vito_en_only_wiki, state):
    assert vito_en_only_wiki.reply("siapa itu zorblax?", state).text.startswith("Aku cuma nemu info dalam bahasa Inggris:")

def test_empty_query(vito, state):
    assert vito.reply("   🙂🙂  ", state).source.kind in ("kb", "fallback")
```
- [ ] **Step 2:** FAIL. **Step 3:** implementasi + data `search_query` (copy contoh: `user_condition_tired.search_query = {"en": "how to overcome fatigue", "id": "cara mengatasi kelelahan"}`, Follow-up `"Mau aku carikan tips mengatasi kelelahan?"` / `"Want me to look up tips for beating tiredness?"`). **Step 4:** `.venv/bin/python kb_build.py && .venv/bin/python -m pytest` → PASS.
- [ ] **Step 5: Commit** `feat: Vito router across KB, Lexicon Graph, Corpus and live Wikipedia`.

### Task 11: Flask API, penyimpanan, entry cPanel

**Files:**
- Modify: `app.py`; Create: `passenger_wsgi.py`, `tests/test_app.py`

**Interfaces:**
- Consumes: `Vito`, `ConversationStore`.
- Produces: `create_app(vito: Vito | None = None, store: ConversationStore | None = None) -> Flask`; default store `data/runtime/vito.sqlite`.
  - `POST /api/chat` body `{"conversation_id": str | null, "message": str}` (dipotong 500 karakter) → `{"conversation_id", "reply", "lang", "source": {"kind","title","url","passage","used"}, "score", "breakdown", "intent", "candidates": [[name, score], ...]}`.
  - `GET /api/conversations/<cid>` → `{"messages": [{"role","text","meta"}]}`; `DELETE /api/conversations/<cid>` → `{"ok": true}`.
  - Setiap request: `vito.corpus.reload_if_changed()`; `store.purge(30)` paling sering sekali per jam.
  - `passenger_wsgi.py`: `from app import create_app; application = create_app()`.
- Route lama `/chat`, `/reset` dihapus.

- [ ] **Step 1: Tes gagal** (Flask test client, `Vito` uji dari Task 10):

```python
def test_chat_creates_conversation_and_persists(client):
    r = client.post("/api/chat", json={"conversation_id": None, "message": "Nama saya Delvin"}).get_json()
    cid = r["conversation_id"]
    r2 = client.post("/api/chat", json={"conversation_id": cid, "message": "siapa nama saya?"}).get_json()
    assert "Delvin" in r2["reply"] and len(client.get(f"/api/conversations/{cid}").get_json()["messages"]) == 4

def test_forged_id_empty_and_long_messages(client):
    for msg in ("", "🙂", "a" * 5000, '<img src=x onerror=alert(1)>'):
        r = client.post("/api/chat", json={"conversation_id": "zzz", "message": msg})
        assert r.status_code == 200 and "reply" in r.get_json()

def test_delete(client): ...  # DELETE lalu GET → messages == []
```
- [ ] **Step 2:** FAIL. **Step 3:** implementasi. **Step 4:** PASS. **Step 5: Commit** `feat: JSON chat API with server-side conversation store and Passenger entry`.

### Task 12: UI chat Tailwind

**Files:**
- Modify: `templates/index.html`; Create: `static/src/app.css`, `static/js/app.js`, `static/css/app.css` (hasil build, di-commit), `tests/test_app.py` (tes halaman)

**Interfaces:**
- Consumes: API Task 11.
- Build CSS: unduh Tailwind v4 standalone CLI (`tailwindcss-linux-x64`, rilis GitHub `tailwindlabs/tailwindcss`) ke `tools/`; `tools/tailwindcss -i static/src/app.css -o static/css/app.css --minify`. `static/src/app.css` berisi `@import "tailwindcss";`, `@source "../../templates"; @source "../js";`, varian gelap berbasis kelas (`@custom-variant dark (&:where(.dark, .dark *));`).
- Perilaku (spec Q33–Q37):
  - Sidebar kiri bisa diciutkan (off-canvas < `md`): tombol "＋ Obrolan baru", daftar obrolan dari `localStorage["vito.conversations"]` (`[{id, title, updatedAt}]`, judul = 40 karakter pesan pertama), tombol hapus per obrolan (memanggil `DELETE`), tombol tema.
  - Kolom tengah `max-w-3xl mx-auto`: pesan pengguna gelembung abu kanan; Reply tanpa gelembung dengan avatar "V".
  - Kotak ketik melayang membulat: `textarea` auto-tinggi, Enter kirim, Shift+Enter baris baru, tombol kirim bulat (nonaktif bila kosong/menunggu).
  - Layar kosong: "Mau ngobrol apa hari ini?" + kartu saran: "Aku lagi capek 😴", "Btw artinya apa?", "Siapa Soekarno?", "Sinonim senang".
  - Indikator tiga titik selama request; Reply muncul dengan efek ketik (≈ 12 ms/karakter, dilewati bila `prefers-reduced-motion`).
  - `renderMarkdown(text)`: escape `& < > " '` dulu, lalu `**tebal**`, `*miring*`, baris `- ` → `<ul>`, baris baru → `<br>`. Tidak ada `innerHTML` untuk teks yang belum melewati escape.
  - Baris aksi per Reply: ikon + label sumber (`kb` 🗂 "Knowledge Base", `lexicon` 🔤 "Lexicon", `kbbi` 📖 "KBBI", `corpus` 📚 "Wikipedia (lokal)", `web` 🌐 "Wikipedia", `fallback` 💬 "Fallback") · "Kecocokan NN%" (tooltip: leksikal/semantik) · Salin · Sumber.
  - Panel kanan "Sumber": judul + tautan (atau nama Intent), Passage dengan kalimat `used` disorot `<mark>`, tiga bar skor (leksikal/semantik/classifier), Top-3 kandidat.
  - Tema: `dark` mengikuti `prefers-color-scheme`, tombol pengalih disimpan di `localStorage["vito.theme"]`. Font: Inter bila ada, fallback `ui-sans-serif, system-ui`.
- [ ] **Step 1: Tes gagal**: `GET /` → 200, memuat `static/css/app.css` dan `static/js/app.js`, berisi teks "Mau ngobrol apa hari ini?" dan "Obrolan baru".
- [ ] **Step 2:** FAIL. **Step 3:** implementasi + build CSS. **Step 4:** PASS; jalankan `.venv/bin/python app.py`, cek manual di browser: kirim "Hi saya capek", "boleh", "btw artinya apa?", "siapa presiden pertama indonesia?", `<img src=x onerror=alert(1)>` (tampil sebagai teks), tema gelap, panel Sumber, lebar HP (375 px).
- [ ] **Step 5: Commit** `feat: Tailwind chat UI with source badges, match score and source panel`.

### Task 13: Evaluasi — Routing Accuracy, Factual Test Set, tuning ulang

**Files:**
- Create: `data/factual_test_set.json`
- Modify: `data/test_set.json` (+`expected_source` di setiap item), `evaluate.py`, `tests/test_evaluate.py`, `data/params.json`

**Interfaces:**
- Produces:
  - `data/factual_test_set.json` item: `{"id", "lang", "query", "expected_source": "corpus"|"kbbi"|"lexicon"|"web", "gold_title": str|null, "split": "dev"|"test"}`. Isi: 100 Query per bahasa — 80 `corpus` (topik yang `gold_title`-nya ada di `data/corpus`), 15 `lexicon`, 5 `web` (topik sengaja di luar Corpus); split stratified 50/50. Gaya manusia (slang/typo sebagian).
  - `routing_metrics(vito: Vito, items: list[dict]) -> {"accuracy": float, "n": int, "confusions": [[expected, got, count]]}` memakai `Vito.route` dengan `ConversationState()` baru per item.
  - `factual_metrics(vito: Vito, items: list[dict]) -> {"top1": float, "mrr5": float, "n": int}` atas item `expected_source == "corpus"`, membandingkan `title` hasil `corpus.search` dengan `gold_title`.
  - `tune()` juga memilih `corpus_threshold ∈ {0.05, 0.10, 0.15, 0.20, 0.25}` di dev (memaksimalkan `routing.accuracy + factual.top1`); `params.json` → format bertingkat.
  - Laporan `reports/results_<split>.md` + bagian "Routing" dan "Factual (Corpus)".
  - Ablation tambahan untuk Corpus: "Corpus + char n-gram" (vectorizer word 1–2 + char 3–5 di-fit di memori atas Passage dev) dibanding "Corpus word 1–2".
- [ ] **Step 1: Tes gagal**: `routing_metrics` pada 3 item buatan (kb/lexicon/fallback) → accuracy 1.0; `factual_metrics` dengan Corpus fixture → top1 1.0; `test_set.json` setiap item punya `expected_source` ∈ himpunan yang sah dan item Out-of-Domain faktual tidak berlabel `fallback`; `factual_test_set.json` setiap `gold_title` ada di `data/corpus` (skip bila Corpus belum dibangun).
- [ ] **Step 2:** FAIL. **Step 3:** implementasi + data. **Step 4:** `.venv/bin/python -m pytest` PASS; `.venv/bin/python evaluate.py --tune`, `--split dev`, `--split test`.
- [ ] **Step 5: Commit** `feat: routing and factual evaluation, retuned params` (sertakan Top-1 KB, Routing Accuracy, Factual Top-1 held-out di pesan).

### Task 14: Dokumentasi & deploy

**Files:**
- Modify: `README.md`, `docs/spec.md` (catatan perubahan: Lexical Query sebagai parser, params bertingkat), `.claude/launch.json` (`runtimeExecutable` `.venv/bin/python`)

- [ ] **Step 1:** README: urutan build (`lexicon_build.py` → `kb_build.py` → `corpus_build.py` → `evaluate.py --tune` → `app.py`), tabel file baru, deploy cPanel (Setup Python App → entry `passenger_wsgi.py`, unggah `data/lexicon.db` + `data/corpus/`, Cron `0 2 * * * cd ~/vito && .venv/bin/python corpus_build.py --refresh`), angka evaluasi terbaru.
- [ ] **Step 2:** `.venv/bin/python -m pytest` → PASS.
- [ ] **Step 3: Commit** `docs: README for revision 2 build, evaluation and cPanel deploy`.
