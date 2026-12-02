# Everyday Chatbot (NLP + IR) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Chatbot dua bahasa (EN/ID) tanpa model pretrained yang memilih Intent lewat BoW + cosine similarity (+ classifier yang dilatih sendiri), membalas Reply bergaya LLM, bisa melanjutkan percakapan, dan dievaluasi terhadap Reference Answer bergaya LLM.

**Architecture:** Satu modul dalam (`chatbot.py`) menyembunyikan seluruh pipeline NLP, index BoW per bahasa, classifier, hybrid scoring, Context, dan komposisi Reply di balik interface kecil `Chatbot(kb, normalization, config).reply(query, session)`. Tiga skrip tipis di sekelilingnya: `kb_build.py` (membangkitkan Knowledge Base), `evaluate.py` (metrik, tuning, ablation), `app.py` (Flask UI). Semua konten ada di `data/*.json`.

**Tech Stack:** Python 3.12 (venv via `uv`), scikit-learn, NLTK (SnowballStemmer saja, tanpa `nltk.download`), Sastrawi, rouge-score, sacrebleu, Flask, pytest.

**Spec:** [docs/spec.md](../../spec.md) · istilah: [GLOSSARY.md](../../../GLOSSARY.md)

## Tambahan dari pemilik proyek (setelah plan disetujui)

Synonym Mapping, Query Normalization, Character N-Gram + Levenshtein untuk typo, dan bigram kata. Lihat baris "Tambahan 1–4" di spec. Semuanya masuk ke Task 1 (normalisasi) dan Task 2 (fitur bigram). `Config` mendapat field `ngram_max: int = 2`, dan `data/normalization.json` mendapat kunci `synonyms`.

## Global Constraints

- Tidak ada model/embedding pretrained dan tidak ada pemanggilan API LLM; tidak ada unduhan data saat runtime (`nltk.download` dilarang).
- Cosine similarity di atas representasi BoW wajib ada di setiap konfigurasi yang dipakai UI.
- Bahasa: `"en"` dan `"id"`; Reply selalu dalam bahasa Query.
- Evaluasi deterministik: `rng=None` → varian pertama Response/Acknowledgment/Follow-up.
- Context lifespan default `2` giliran; context boost default `0.15`.
- Test Set dan Pattern KB disjoint (setelah preprocessing).
- Klaim ≥ 95% hanya dari split `"test"` (Held-out); perbaikan hanya boleh berdasar split `"dev"`.
- Stopword list minimal buatan sendiri di `data/normalization.json`, bukan bawaan sklearn/Sastrawi.
- Struktur file sesuai tabel di bawah — jangan menambah modul Python baru.
- Setiap commit diakhiri baris `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## File Structure

| File | Tanggung jawab |
|---|---|
| `chatbot.py` | Modul inti: `Config`, `Session`, `Turn`, `Chatbot`, `detect_language`. Pipeline, index, classifier, hybrid, Context, Reply. |
| `kb_build.py` | `data/core_intents.json` + `data/families.json` → `data/knowledge_base.json`, beserta validasi. |
| `evaluate.py` | Metrik retrieval/similarity/dialog, `tune` → `data/params.json`, ablation, laporan `reports/results.md` + `.json`. |
| `app.py` + `templates/index.html` | Flask UI chat. |
| `data/normalization.json` | `slang.{en,id}`, `stopwords.{en,id}`, `emoji` (emoji → token), `lang_markers.{en,id}`. |
| `data/core_intents.json` | `{"fallback": {en:[],id:[]}, "intents": [...]}` — ±200 Intent inti manual. |
| `data/families.json` | Daftar Intent Family + tabel entitas. |
| `data/test_set.json`, `data/dialog_test_set.json` | Test Set & Dialog Test Set (dengan `split`). |
| `tests/test_chatbot.py`, `tests/test_kb.py`, `tests/test_evaluate.py` | Tes per modul; `tests/fixtures/mini_kb.json` KB mini untuk tes engine. |
| `notebooks/evaluation.ipynb`, `README.md`, `requirements.txt`, `.gitignore` | Presentasi & dokumentasi. |

## Review Focus

1. **Query kosong / hanya spasi / hanya emoji non-sapaan / hanya tanda baca** → Fallback Response dalam bahasa default `en`, tanpa error pembagian nol pada cosine. (Task 2)
2. **Huruf kapital & huruf berulang** (`"HIIIII!!!"`, `"halooo"`) → dinormalisasi ke Intent sapaan yang sama dengan `"hi"` / `"halo"`. (Task 1)
3. **Query campuran bahasa** (`"hai bro, how are you?"`) → Intent benar, Reply dalam bahasa dominan. (Task 2)
4. **Jawaban Follow-up tanpa Context** (pengguna langsung mengetik `"I'm good"` di awal Session) → tetap memilih `user_condition_good`, bukan Fallback. (Task 4)
5. **Context kedaluwarsa**: setelah 2 giliran tanpa Intent ber-`context_required`, jawaban pendek `"yes"` tidak lagi mendapat boost. (Task 4)

---

### Task 1: Setup + pipeline preprocessing

**Files:**
- Create: `requirements.txt`, `.gitignore`, `chatbot.py`, `data/normalization.json`, `tests/test_chatbot.py`, `tests/fixtures/mini_kb.json` (awal: Intent `greeting` & `asking_condition`, 2 bahasa; diperluas di Task 2 & 4)

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Config: representation: str = "count"` (`"binary" | "count" | "tfidf"`), `use_stemming: bool = True`, `use_stopwords: bool = True`, `use_normalization: bool = True`, `matcher: str = "hybrid"` (`"ir" | "lr" | "nb" | "hybrid"`), `alpha: float = 0.6`, `threshold: float = 0.35`, `context_boost: float = 0.15`, `use_context: bool = True`, `context_lifespan: int = 2`
  - `detect_language(tokens: list[str], markers: dict[str, set[str]]) -> str` — `"en"` bila seri/kosong.
  - `Chatbot.preprocess(text: str, lang: str | None = None) -> dict` dengan kunci `cleaned: str, tokens, normalized, filtered, stems: list[str], lang: str` (dipakai notebook untuk menampilkan tiap tahap).

- [ ] **Step 1: Setup environment**
  `requirements.txt`: `scikit-learn`, `nltk`, `Sastrawi`, `rouge-score`, `sacrebleu`, `flask`, `pytest`, `nbformat`, `nbconvert`, `ipykernel`. `.gitignore`: `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`.
  Run: `uv venv --python 3.12 ; uv pip install -r requirements.txt`
  Expected: instalasi sukses.

- [ ] **Step 2: Isi `data/normalization.json`**
  Kamus slang 150–250 entri per bahasa (EN: contraction + textese seperti `u→you, r→are, whats→what is, thx→thanks, gm→good morning`; ID: `gmn→bagaimana, gak/ga/nggak/engga→tidak, makasih/mksh→terima kasih, lg→lagi, aja→saja, udh→sudah, km→kamu, aq/aku→aku`). Stopword minimal (EN: `the, a, an, please, just, so, um, uh, oh, well`; ID: `dong, sih, deh, nih, kok, ya, yah, kah, lah`). `emoji`: `👋→emo_wave, 😊/🙂/😄→emo_smile, 😢/😭→emo_sad, ❤️/😍→emo_love, 👍→emo_ok`. `lang_markers`: ±80 kata fungsi khas per bahasa.

- [ ] **Step 3: Tulis tes yang gagal**
  Fixture `bot` membangun `Chatbot` dari `tests/fixtures/mini_kb.json` + `data/normalization.json`.
  ```python
  def test_preprocess_squashes_elongation_and_case(bot):
      assert bot.preprocess("HIIIII!!!")["normalized"] == ["hi"]
  def test_preprocess_expands_slang_en(bot):
      assert bot.preprocess("how r u")["normalized"] == ["how", "are", "you"]
  def test_preprocess_expands_slang_id(bot):
      assert bot.preprocess("gmn kabarnya?")["normalized"][0] == "bagaimana"
  def test_preprocess_maps_greeting_emoji(bot):
      assert "emo_wave" in bot.preprocess("👋 hello")["tokens"]
  def test_stopwords_do_not_empty_how_are_you(bot):
      assert bot.preprocess("How are you?")["filtered"] == ["how", "are", "you"]
  def test_typo_corrected_against_vocab(bot):
      assert bot.preprocess("helo")["normalized"] == ["hello"]
  def test_detect_language():
      m = {"en": {"how", "are", "you"}, "id": {"apa", "kabar", "kamu"}}
      assert detect_language(["apa", "kabar"], m) == "id"
      assert detect_language([], m) == "en"
  ```
  Catatan: "HIIIII" dipadatkan ke maksimal 2 huruf berulang ("hii"). Bila hasilnya tidak ada di vocabulary, coba pemadatan ke 1 huruf ("hi"). Dengan begitu "good" dan "book" tetap utuh.

- [ ] **Step 4: Jalankan — harus gagal**
  Run: `uv run pytest tests/test_chatbot.py -v` → Expected: FAIL (`ImportError`).

- [ ] **Step 5: Implement di `chatbot.py`**
  Tahap internal (fungsi privat): `_clean` (lowercase, emoji map, hapus URL/simbol, regex `(.)\1{2,}` → `\1\1`), `_tokenize` (regex `[a-z_]+`), `_normalize` (slang, lalu typo hanya untuk token ≥ 4 huruf yang tak ada di vocabulary: `difflib.get_close_matches(tok, vocab, n=1, cutoff=0.8)`), `_filter` (stopword minimal), `_stem` (Snowball EN; Sastrawi ID; dibungkus `functools.lru_cache`). Vocabulary typo = token ternormalisasi dari semua Pattern bahasa tersebut.

- [ ] **Step 6: Jalankan — harus lulus**
  Run: `uv run pytest tests/test_chatbot.py -v` → Expected: PASS.

- [ ] **Step 7: Commit** — `git add -A && git commit -m "feat: NLP preprocessing pipeline (clean, tokenize, normalize, stopword, stem)"`

---

### Task 2: Index BoW + cosine similarity + komposisi Reply

**Files:**
- Modify: `chatbot.py`, `tests/test_chatbot.py`
- Create: `tests/fixtures/mini_kb.json` (±8 Intent, 2 bahasa, termasuk `asking_condition` sesuai contoh spec dan satu Intent ber-`context_required`)

**Interfaces:**
- Consumes: `Config`, `Chatbot.preprocess` (Task 1)
- Produces:
  - `@dataclass class Turn: text: str; intent: str | None; lang: str; score: float; ranking: list[tuple[str, float]]` — `intent is None` ⇔ Fallback; `ranking` = 5 Intent teratas sebelum threshold.
  - `Chatbot.__init__(self, kb: dict, normalization: dict, config: Config = Config())` — fit (training) saat konstruksi.
  - `Chatbot.load(data_dir: str = "data", config: Config | None = None) -> Chatbot` — baca `knowledge_base.json`, `normalization.json`, dan `params.json` (jika ada dan `config` None).
  - `Chatbot.reply(self, query: str, session: Session | None = None, rng: random.Random | None = None) -> Turn`

- [ ] **Step 1: Tulis tes yang gagal** (gunakan `Config(matcher="ir")`)
  ```python
  def test_example_from_spec(bot_ir):
      t = bot_ir.reply("Hello how are you?")
      assert t.intent == "asking_condition"
      assert t.text == "I'm doing well! Thanks for asking! 😊 How are you doing today?"
  def test_reply_in_query_language(bot_ir):
      t = bot_ir.reply("apa kabar kamu?")
      assert t.intent == "asking_condition" and t.lang == "id"
  def test_mixed_language_uses_best_index(bot_ir):
      t = bot_ir.reply("hai bro, how are you?")
      assert t.intent == "asking_condition" and t.lang == "en"
  @pytest.mark.parametrize("q", ["", "   ", "!!!", "🍕🍕"])
  def test_empty_like_queries_fallback(bot_ir, q):
      t = bot_ir.reply(q)
      assert t.intent is None and t.lang == "en" and t.text in MINI_KB["fallback"]["en"]
  def test_out_of_domain_fallback(bot_ir):
      assert bot_ir.reply("explain quantum chromodynamics").intent is None
  def test_representations_all_work(mini_kb, norm):
      for rep in ("binary", "count", "tfidf"):
          assert Chatbot(mini_kb, norm, Config(matcher="ir", representation=rep)).reply("hello").intent == "greeting"
  def test_rng_picks_variant(bot_ir):
      texts = {bot_ir.reply("how are you", rng=random.Random(s)).text for s in range(20)}
      assert len(texts) > 1
  ```
  `mini_kb` `asking_condition.responses.en[0]` = `"I'm doing well!"`, `acknowledgments.en[0]` = `"Thanks for asking! 😊"`, `follow_up.en[0]` = `"How are you doing today?"`.

- [ ] **Step 2: Jalankan — harus gagal** → `uv run pytest tests/test_chatbot.py -v` → FAIL.

- [ ] **Step 3: Implement**
  Per bahasa: `CountVectorizer(analyzer=lambda toks: toks, binary=rep=="binary")` atau `TfidfVectorizer` di atas `stems` Pattern; skor Intent = **max `cosine_similarity`** antara Query dan Pattern milik Intent tersebut (vektor nol → skor 0). Bahasa: hitung di index bahasa hasil `detect_language` **dan** index bahasa lain; ambil skor tertinggi, lalu `lang` Reply = bahasa index pemenang. Untuk Query kosong, `lang = "en"`. Reply = gabungan non-kosong `responses[i] + " " + acknowledgments[j] + " " + follow_up[k]` (indeks 0 bila `rng is None`). Fallback bila skor teratas < `config.threshold`.

- [ ] **Step 4: Jalankan — harus lulus** → PASS.

- [ ] **Step 5: Commit** — `"feat: BoW index with cosine similarity retrieval and Reply composition"`

---

### Task 3: Classifier yang dilatih sendiri + Hybrid

**Files:** Modify: `chatbot.py`, `tests/test_chatbot.py`

**Interfaces:**
- Consumes: index BoW per bahasa (Task 2)
- Produces: `Config.matcher` ∈ `"lr" | "nb" | "hybrid"` berfungsi. Hybrid: `score = alpha * cosine + (1 - alpha) * p_clf` per Intent.

- [ ] **Step 1: Tulis tes yang gagal**
  ```python
  @pytest.mark.parametrize("m", ["lr", "nb", "hybrid"])
  def test_matchers_find_greeting(mini_kb, norm, m):
      assert Chatbot(mini_kb, norm, Config(matcher=m)).reply("hello there").intent == "greeting"
  def test_hybrid_score_is_blend(mini_kb, norm):
      a = Chatbot(mini_kb, norm, Config(matcher="ir")).reply("hello").score
      h = Chatbot(mini_kb, norm, Config(matcher="hybrid", alpha=1.0)).reply("hello").score
      assert h == pytest.approx(a)
  ```
- [ ] **Step 2: Jalankan — harus gagal.**
- [ ] **Step 3: Implement** — satu classifier per bahasa: `LogisticRegression(max_iter=2000, C=10)` atau `MultinomialNB(alpha=0.1)` di atas matriks BoW Pattern, dengan label = nama Intent; `predict_proba` dipetakan ke Intent. Untuk `"lr"`/`"nb"` murni, skor = probabilitas.
- [ ] **Step 4: Jalankan — harus lulus.**
- [ ] **Step 5: Commit** — `"feat: self-trained LR/NB classifiers and hybrid scoring"`

---

### Task 4: Session + Context (percakapan lanjutan)

**Files:** Modify: `chatbot.py`, `tests/test_chatbot.py`, `tests/fixtures/mini_kb.json`

**Interfaces:**
- Produces: `@dataclass class Session: contexts: dict[str, int]` (nama Context → sisa giliran), dengan `to_dict() -> dict` dan `Session.from_dict(d: dict) -> Session`. `reply()` **mengubah** `session` di tempat: kurangi lifespan semua Context, hapus yang 0, lalu bila Intent terpilih punya `context_set`, set ke `config.context_lifespan`. Boost: `+config.context_boost` untuk Intent yang `context_required` ada di `session.contexts` (hanya bila `use_context`), diterapkan sebelum threshold.

- [ ] **Step 1: Tulis tes yang gagal** (mini_kb: `asking_condition.context_set = "awaiting_user_condition"`; `user_condition_good` dengan Pattern `"i am good"`, `"i'm fine"`, `"good too"` dan `context_required = "awaiting_user_condition"`; `affirm_yes` dengan Pattern `"yes"`, `context_required = "awaiting_yes_no"`)
  ```python
  def test_follow_up_answer_resolved_by_context(bot):
      s = Session()
      bot.reply("how are you?", s)
      assert "awaiting_user_condition" in s.contexts
      assert bot.reply("good too", s).intent == "user_condition_good"
  def test_answer_without_context_still_works(bot):
      assert bot.reply("I'm good", Session()).intent == "user_condition_good"
  def test_context_expires_after_lifespan(bot):
      s = Session(); bot.reply("how are you?", s)
      bot.reply("hello", s); bot.reply("hello", s)
      assert "awaiting_user_condition" not in s.contexts
  def test_boost_raises_score(mini_kb, norm):
      on, off = Chatbot(mini_kb, norm, Config()), Chatbot(mini_kb, norm, Config(use_context=False))
      s1, s2 = Session(), Session()
      on.reply("how are you", s1); off.reply("how are you", s2)
      assert on.reply("good too", s1).score > off.reply("good too", s2).score
  def test_session_roundtrip():
      s = Session({"x": 2}); assert Session.from_dict(s.to_dict()) == s
  ```
- [ ] **Step 2: Jalankan — harus gagal.**
- [ ] **Step 3: Implement** sesuai Interfaces.
- [ ] **Step 4: Jalankan — harus lulus.**
- [ ] **Step 5: Commit** — `"feat: Session contexts for follow-up conversations"`

---

### Task 5: Knowledge Base — 200 Intent inti + `kb_build.py`

**Files:** Create: `data/core_intents.json`, `kb_build.py`, `tests/test_kb.py`; generated: `data/knowledge_base.json`

**Interfaces:**
- Produces:
  - `expand_family(family: dict) -> list[dict]`
  - `build_kb(core_path: str, families_path: str | None) -> dict` → `{"fallback": {...}, "intents": [...]}`
  - `validate_kb(kb: dict) -> list[str]` (daftar error; kosong = valid)
  - CLI: `uv run python kb_build.py` menulis `data/knowledge_base.json`, mencetak jumlah Intent/Pattern per bahasa, exit 1 jika ada error.

- [ ] **Step 1: Tulis tes yang gagal**
  ```python
  def test_core_kb_valid():
      assert validate_kb(build_kb("data/core_intents.json", None)) == []
  def test_validate_catches_problems():
      bad = {"fallback": {"en": ["?"], "id": ["?"]}, "intents": [
          {"id": "A", "intent": "x", "patterns": {"en": ["hi"]}, "responses": {"en": ["Hi!"], "id": ["Hai!"]}},
          {"id": "A", "intent": "y", "patterns": {"en": ["yo"], "id": ["yo"]}, "responses": {"en": ["Yo"], "id": ["Yo"]}}]}
      errs = validate_kb(bad)
      assert any("duplicate id" in e for e in errs) and any("missing patterns.id" in e for e in errs)
  def test_core_has_200_intents_with_rich_patterns():
      kb = build_kb("data/core_intents.json", None)
      assert len(kb["intents"]) >= 200
      assert all(len(i["patterns"][l]) >= 6 for i in kb["intents"] for l in ("en", "id"))
  def test_context_required_targets_exist():
      kb = build_kb("data/core_intents.json", None)
      sets = {i.get("context_set") for i in kb["intents"]}
      assert all(i.get("context_required") in sets for i in kb["intents"] if i.get("context_required"))
  ```
  `validate_kb` memeriksa: id & nama Intent unik; `patterns` dan `responses` wajib ada untuk `en` & `id`; `acknowledgments`/`follow_up` opsional; dua Intent tidak boleh berbagi Pattern yang identik setelah dinormalisasi; `context_required` menunjuk `context_set` yang ada.
- [ ] **Step 2: Jalankan — harus gagal.**
- [ ] **Step 3: Tulis `data/core_intents.json`** — ≥ 200 Intent, ≥ 6 Pattern per bahasa (targetkan 10+: formal, santai, slang, tanpa tanda baca, typo umum), 2–3 Response bergaya LLM (hangat, ada emoji secukupnya). Sebaran kategori:

  | Kategori | ± Intent |
  |---|---|
  | Sapaan & waktu (hi, pagi/siang/sore/malam, lama tak jumpa) | 15 |
  | Kabar & kondisi bot (`asking_condition` dan variannya) | 10 |
  | Jawaban kondisi pengguna (baik, buruk, capek, sakit, sedih, senang, bosan, stres, lapar, ngantuk) — `context_required="awaiting_user_condition"` | 20 |
  | Identitas bot (nama, umur, pembuat, manusia?, tinggal di mana, bisa apa) | 15 |
  | Sopan santun (terima kasih, maaf, sama-sama, permisi) | 12 |
  | Perpisahan (bye, good night, see you, gotta go) | 10 |
  | Jawaban pendek ber-Context (yes, no, me too, maybe, not really, same, I don't know) | 15 |
  | Small talk (weekend, plans, weather umum, hari ini, favorit secara umum) | 30 |
  | Emosi & dukungan (motivation, lonely, anxious, heartbroken, proud) | 25 |
  | Kehidupan sehari-hari (makan, tidur, olahraga, kerja, sekolah, belanja, masak) | 30 |
  | Hiburan (joke, fun fact, riddle, recommend movie/music/book) | 10 |
  | Kompliment & ejekan (you're smart, you're dumb, I love you) | 8 |

  Intent pembuka Follow-up memakai `context_set` yang sesuai, misalnya `awaiting_user_condition`, `awaiting_yes_no`, atau `awaiting_weekend_plan`.
- [ ] **Step 4: Implement `kb_build.py`** (`expand_family` boleh mengembalikan `[]` sampai Task 6), lalu jalankan `uv run python kb_build.py`.
- [ ] **Step 5: Jalankan — harus lulus** → `uv run pytest tests/test_kb.py -v`.
- [ ] **Step 6: Commit** — `"feat: 200 core bilingual intents and KB builder"`

---

### Task 6: Intent Family → ±1000 Intent

**Files:** Create: `data/families.json`; Modify: `kb_build.py`, `tests/test_kb.py`

**Interfaces:**
- Consumes: `build_kb`, `validate_kb` (Task 5)
- Format family: `{"family": "likes_food", "id_prefix": "F_FOOD", "patterns": {"en": ["do you like {en}", ...], "id": ["kamu suka {id}?", ...]}, "responses": {"en": ["{En}? {fact_en} 😋", ...], "id": [...]}, "acknowledgments": {...}, "follow_up": {"en": ["Do you like {en} too?"], ...}, "context_set": "awaiting_yes_no", "entities": [{"key": "pizza", "en": "pizza", "id": "pizza", "fact_en": "...", "fact_id": "..."}]}`. Placeholder: `{en} {id} {En} {Id} {fact_en} {fact_id}` (huruf kapital = diawali huruf besar). Intent hasil: `intent = f"{family}_{key}"`, `id = f"{id_prefix}_{key.upper()}"`, `family = <nama family>`.

- [ ] **Step 1: Tulis tes yang gagal**
  ```python
  def test_expand_family_substitutes():
      fam = {...}  # 1 family, 2 entitas
      out = expand_family(fam)
      assert [i["intent"] for i in out] == ["likes_food_pizza", "likes_food_sushi"]
      assert out[0]["patterns"]["en"][0] == "do you like pizza"
  def test_full_kb_about_1000_intents():
      kb = build_kb("data/core_intents.json", "data/families.json")
      assert validate_kb(kb) == [] and len(kb["intents"]) >= 1000
  ```
- [ ] **Step 2: Jalankan — harus gagal.**
- [ ] **Step 3: Tulis `data/families.json`** (≥ 6 template Pattern per bahasa per family; setiap entitas punya fakta singkat sendiri agar Response tidak seragam):

  | Family | Entitas |
  |---|---|
  | `what_is` (kosakata benda sehari-hari — "glossary") | 200 |
  | `likes_food` | 100 |
  | `likes_drink` | 30 |
  | `likes_hobby` | 60 |
  | `likes_animal` | 60 |
  | `likes_sport` | 40 |
  | `tip_for` (aktivitas: tidur nyenyak, hemat uang, belajar) | 80 |
  | `user_feels` (emosi) | 40 |
  | `visit_place` (kota/negara) | 60 |
  | `what_does_job_do` (profesi) | 60 |
  | `likes_color` / `likes_music_genre` / `season_weather` | 20 / 20 / 30 |
- [ ] **Step 4: Implement `expand_family`; jalankan `uv run python kb_build.py`.**
- [ ] **Step 5: Jalankan — harus lulus** → `uv run pytest -v` (semua tes).
- [ ] **Step 6: Commit** — `"feat: intent families expanding KB to ~1000 intents"`

---

### Task 7: Test Set + Dialog Test Set

**Files:** Create: `data/test_set.json`, `data/dialog_test_set.json`; Modify: `tests/test_kb.py`

**Interfaces:**
- Produces:
  - `test_set.json`: `[{"id": "T0001", "lang": "en", "query": str, "intent": str | null, "reference": str, "split": "dev" | "test"}]`. `intent: null` = Out-of-Domain; `reference` adalah jawaban LLM yang ditulis dengan kata-kata berbeda dari Response KB (untuk OOD: jawaban LLM yang sopan menolak/mengalihkan).
  - `dialog_test_set.json`: `[{"id": "D001", "lang": "id", "split": "dev", "turns": [{"query": str, "intent": str | null}, ...]}]`, 2–4 giliran.

- [ ] **Step 1: Tulis tes yang gagal**
  ```python
  def test_test_set_composition():
      items = json.load(open("data/test_set.json", encoding="utf-8"))
      assert len(items) >= 1300
      for lang in ("en", "id"):
          assert sum(1 for i in items if i["lang"] == lang and i["intent"] is None) >= 50
      assert {i["split"] for i in items} == {"dev", "test"}
  def test_test_set_intents_exist_and_disjoint_from_kb(): ...  # setiap intent ada di KB; preprocess(query)["stems"] != preprocess(pattern)["stems"] untuk semua Pattern
  def test_split_is_stratified(): ...  # per (lang, intent-or-OOD) selisih dev vs test ≤ 1
  def test_dialog_set(): ...  # ≥ 50 dialog per bahasa, setiap dialog 2–4 giliran, ada dev & test
  ```
- [ ] **Step 2: Jalankan — harus gagal.**
- [ ] **Step 3: Tulis kedua file** sesuai Q25/Q26: Intent inti 2 Query/bahasa, sampel 200 Intent Family 1 Query/bahasa, OOD 50/bahasa (teknis/matematika/berita/kode — di luar domain sehari-hari). Gaya ketikan manusia, termasuk typo, slang, dan urutan kata berbeda. Split dilakukan secara stratified.
- [ ] **Step 4: Jalankan — harus lulus.**
- [ ] **Step 5: Commit** — `"data: bilingual test set and dialog test set with dev/held-out split"`

---

### Task 8: `evaluate.py` — metrik, tuning, ablation, laporan

**Files:** Create: `evaluate.py`, `tests/test_evaluate.py`; generated: `data/params.json`, `reports/results.md`, `reports/results.json`

**Interfaces:**
- Consumes: `Chatbot`, `Config`, `Session`, `Turn` (Task 1–4)
- Produces:
  - `retrieval_metrics(bot: Chatbot, items: list[dict]) -> dict` → kunci `top1, top3, mrr, ood_precision, ood_recall, ood_f1, n, confusions` (`confusions`: 10 pasangan (benar, terpilih) terbanyak). OOD dihitung benar bila `turn.intent is None`.
  - `similarity_metrics(bot: Chatbot, items: list[dict]) -> dict` → `cosine_bow, cosine_tfidf, jaccard, rouge1, rougeL, bleu, chrf` (rata-rata 0–1; BLEU/chrF dari sacrebleu dibagi 100). Membandingkan `reply(q).text` (varian pertama) dengan `reference`; cosine/Jaccard memakai pipeline `preprocess` bot.
  - `dialog_metrics(bot: Chatbot, dialogs: list[dict]) -> dict` → `context_accuracy` (hanya giliran ke-2 dan seterusnya), `n_turns`.
  - `tune(kb, norm, dev_items, dev_dialogs) -> Config` — grid `representation × matcher × alpha∈{0.3,0.5,0.7,0.9} × threshold∈{0.2…0.5 step 0.05} × context_boost∈{0.1,0.15,0.2}`; objektif = rata-rata `top1` dev + `context_accuracy` dev. Semua konfigurasi `matcher` selain `"ir"`/`"hybrid"` hanya untuk ablation, bukan pemenang (wajib ada cosine).
  - `ablation(kb, norm, base: Config, items, dialogs) -> list[dict]` — baris: binary/count/tfidf; ±stem; ±stopword; ±normalisasi; ir/lr/nb/hybrid; ±context.
  - CLI: `uv run python evaluate.py --tune` (tuning di dev → tulis `data/params.json`); `uv run python evaluate.py --split dev|test` (tulis laporan per bahasa + keseluruhan + tabel ablation).

- [ ] **Step 1: Tulis tes yang gagal** (memakai mini_kb + item buatan tangan)
  ```python
  def test_retrieval_metrics_perfect_and_ood(bot): 
      items = [{"lang": "en", "query": "hello", "intent": "greeting", "reference": "Hi!"},
               {"lang": "en", "query": "explain quantum chromodynamics", "intent": None, "reference": "x"}]
      m = retrieval_metrics(bot, items)
      assert m["top1"] == 1.0 and m["ood_recall"] == 1.0 and m["mrr"] == 1.0
  def test_similarity_identical_is_one(bot):
      t = bot.reply("hello").text
      m = similarity_metrics(bot, [{"lang": "en", "query": "hello", "intent": "greeting", "reference": t}])
      assert m["cosine_bow"] == pytest.approx(1.0) and m["rougeL"] == pytest.approx(1.0)
  def test_dialog_metrics(bot):
      d = [{"lang": "en", "turns": [{"query": "how are you", "intent": "asking_condition"},
                                    {"query": "good too", "intent": "user_condition_good"}]}]
      assert dialog_metrics(bot, d)["context_accuracy"] == 1.0
  def test_tune_returns_cosine_config(mini_kb, norm): 
      assert tune(mini_kb, norm, ITEMS, DIALOGS).matcher in ("ir", "hybrid")
  ```
- [ ] **Step 2: Jalankan — harus gagal.**
- [ ] **Step 3: Implement**, lalu jalankan `uv run python evaluate.py --tune` dan `uv run python evaluate.py --split dev`.
- [ ] **Step 4: Jalankan tes — harus lulus.**
- [ ] **Step 5: Commit** — `"feat: evaluation metrics, tuning and ablation report"`

---

### Task 9: Iterasi perbaikan di Dev Set → laporan Held-out

**Files:** Modify: `data/core_intents.json`, `data/families.json`, `data/normalization.json`; generated: `data/knowledge_base.json`, `data/params.json`, `reports/*`

- [ ] **Step 1:** Jalankan `uv run python evaluate.py --split dev`, lalu baca `confusions` dan Query dev yang gagal.
- [ ] **Step 2:** Perbaiki dengan menambah Pattern variasi baru (bukan menyalin Query dev apa adanya), entri slang, atau Pattern pembeda untuk Intent yang tertukar. Lalu `uv run python kb_build.py` dan `uv run python evaluate.py --tune`.
- [ ] **Step 3:** Ulangi Step 1–2 sampai `top1` dev ≥ 0.95 untuk masing-masing bahasa dan `context_accuracy` dev ≥ 0.90; `uv run pytest -v` tetap PASS (termasuk tes disjoint).
- [ ] **Step 4:** Jalankan `uv run python evaluate.py --split test` **satu kali**. Catat hasilnya apa adanya di `reports/results.md`, termasuk bila kurang dari 95%, tanpa perbaikan susulan berdasar set ini.
- [ ] **Step 5: Commit** — `"eval: tune on dev set and report held-out results"`

---

### Task 10: Flask UI chatbot

**Files:** Create: `app.py`, `templates/index.html`; Modify: `tests/test_chatbot.py` (tes app ditaruh di sini agar jumlah file tetap kecil)

**Interfaces:**
- Consumes: `Chatbot.load`, `Session` (Task 2, 4)
- Produces: `GET /` → halaman chat; `POST /chat` JSON `{"message": str}` → `{"reply": str, "intent": str | null, "lang": str, "score": float, "ranking": [[str, float], ...]}`; `POST /reset` mengosongkan Session. Session Flask menyimpan `Session.to_dict()`; `rng = random.Random()` (acak).

- [ ] **Step 1: Tulis tes yang gagal**
  ```python
  def test_chat_endpoint_keeps_context():
      from app import app
      c = app.test_client()
      r1 = c.post("/chat", json={"message": "how are you?"}).get_json()
      assert r1["intent"] == "asking_condition"
      r2 = c.post("/chat", json={"message": "good too"}).get_json()
      assert r2["intent"] == "user_condition_good"
  def test_chat_empty_message_fallback():
      from app import app
      assert app.test_client().post("/chat", json={"message": ""}).get_json()["intent"] is None
  ```
- [ ] **Step 2: Jalankan — harus gagal.**
- [ ] **Step 3: Implement** `app.py` (bot dimuat sekali saat startup; `app.secret_key` dari env `CHATBOT_SECRET` dengan default dev) dan `templates/index.html` (vanilla JS: gelembung chat, Enter untuk kirim, tombol reset, baris kecil "intent · skor · bahasa" di bawah tiap Reply bot).
- [ ] **Step 4: Jalankan — harus lulus**, lalu coba manual: `uv run python app.py` → buka `http://127.0.0.1:5000`, kirim "Hello how are you?" dan "baik juga".
- [ ] **Step 5: Commit** — `"feat: Flask chat UI with session context"`

---

### Task 11: Notebook evaluasi + README

**Files:** Create: `notebooks/evaluation.ipynb`, `README.md`

- [ ] **Step 1:** Notebook berisi: (1) contoh `bot.preprocess(...)` per tahap untuk EN & ID; (2) cuplikan matriks BoW + nilai cosine similarity Query vs 5 Pattern teratas; (3) demo percakapan multi-giliran; (4) tabel metrik dev & held-out dari `reports/results.json`; (5) tabel ablation; (6) penjelasan jujur tentang arti "95%" (ADR 0001).
- [ ] **Step 2:** Verifikasi: `uv run jupyter nbconvert --to notebook --execute notebooks/evaluation.ipynb --output evaluation.ipynb` (tambahkan `nbconvert` ke requirements) → selesai tanpa error.
- [ ] **Step 3:** `README.md`: setup (`uv venv --python 3.12`, `uv pip install -r requirements.txt`), perintah `kb_build.py` / `evaluate.py --tune` / `evaluate.py --split test` / `app.py`, struktur file, dan ringkasan hasil.
- [ ] **Step 4: Commit** — `"docs: evaluation notebook and README"`
