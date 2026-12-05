# Vito: chatbot NLP + Information Retrieval, tanpa model pretrained

Vito adalah chatbot dua bahasa (English / Bahasa Indonesia) untuk obrolan sehari-hari, arti kata gaul, relasi kata, dan pertanyaan pengetahuan. Setiap jawaban **dipilih**, bukan dihasilkan oleh model bahasa. Mekanismenya: TF-IDF (word + char n-gram), cosine similarity, Lexicon Graph simbolik (WordNet + Wordnet Bahasa + KBBI), dan pencarian Passage di Corpus Wikipedia offline. Bila tidak ada jawaban lokal, Vito mencari di Wikipedia secara live.

```
Hi saya capek          →  Hai! 👋 Kedengarannya kamu capek sekali. 😴 … Mau aku carikan info soal mengatasi kelelahan?
btw artinya apa?       →  "Btw" itu singkatan dari "by the way", artinya ngomong-ngomong; …
Nama saya Delvin       →  Hai Delvin, salam kenal! 😊 Perkenalkan, aku Vito.
siapa presiden pertama indonesia?  →  Ir. Soekarno adalah … Mau tahu lebih banyak tentang Soekarno?
```

Di bawah setiap jawaban, UI menampilkan **Answer Source** (🗂 KB, 🔤 Lexicon, 📖 KBBI, 📚 Wikipedia lokal, 🌐 Wikipedia, 💬 Fallback), **Kecocokan NN%**, dan tombol **Sumber**. Tombol Sumber membuka Passage asli dengan kalimat terpakai disorot, bar skor leksikal/semantik/classifier, dan tiga kandidat Intent teratas.

## Cara menjalankan (Linux / macOS)

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
```bash
.venv/bin/python lexicon_build.py          # WordNet + Wordnet Bahasa (+ KBBI) → data/lexicon.db   (~1 menit)
```
```bash
.venv/bin/python kb_build.py               # data/core_intents.json + families → data/knowledge_base.json
```
```bash
.venv/bin/python corpus_build.py           # Wikipedia ID+EN (±10.000 artikel/bahasa) + KBBI → data/corpus/  (jam-an; bisa dilanjutkan)
```
```bash
.venv/bin/python evaluate.py --tune        # tuning di Dev Set → data/params.json
```
```bash
.venv/bin/python app.py                    # http://127.0.0.1:5000
```

Di Windows, ganti `.venv/bin/python` dengan `.venv\Scripts\python`.

**KBBI** (opsional): taruh dump SQL di `data/raw/kbbi.sql` (tabel `kbbi`, kolom `lemma`, `definisi`; nama lain bisa diatur dengan `--kbbi-table/--kbbi-lemma/--kbbi-def`). Lalu jalankan ulang `lexicon_build.py` dan `corpus_build.py`. Tanpa file ini, keduanya melewati KBBI.

**Unduhan Corpus** memakai jeda adaptif. Bila Wikipedia membalas 429 (rate limit per IP), build memperlambat diri lalu melanjutkan. Setiap batch disimpan di `data/raw/corpus_cache/`, sehingga build yang terputus tinggal dijalankan ulang. Hapus folder itu untuk mengunduh ulang dari nol.

| Perintah | Fungsi |
|---|---|
| `lexicon_build.py [--no-wordnet] [--kbbi PATH]` | Lexicon Graph SQLite: Concept, form (slang/singkatan/sinonim), relasi sinonim/antonim/hipernim/hiponim/meronim, KBBI |
| `kb_build.py` | Gabung + validasi Intent → `data/knowledge_base.json` |
| `corpus_build.py [--max-articles N] [--langs en id] [--refresh]` | Unduh + vektorkan Corpus. `--refresh` tanpa unduhan: memasukkan cache hasil web ke matriks (untuk Cron) |
| `evaluate.py --tune` / `--split dev` / `--split test` | Tuning, lalu laporan `reports/results_<split>.md` |
| `app.py` / `passenger_wsgi.py` | Server lokal / entry cPanel |
| `python -m pytest` | Seluruh tes (tanpa jaringan) |

## Alur sebuah Query

```
Query → Conversation State (nama, topik terakhir, penawaran tertunda)
      → "boleh"/"mau" menjawab penawaran?  → cari topik penawaran / lanjutkan Passage
      → Lexical Query ("artinya X", "sinonim X", "kalau X?")   → Lexicon Graph / KBBI
      → Opener ("Hi", "Halo") dilepas, Register (formal/santai) dideteksi
      → Knowledge Base: TF-IDF word 1–2 + char 3–5 + Concept (Lexicon Graph) → cosine, + Logistic Regression
      → Factual Query? (kata tanya + kata isi yang tak dikenal KB), atau pertanyaan yang menyebut judul
        Passage Corpus yang tidak dibahas Intent terpilih ("where do tigers live" ≠ bot_location)
            → KBBI (satu kata) → Corpus (teks + judul, skor ≥ corpus_threshold) → Wikipedia live
            → 2 kalimat terbaik Passage (TF-IDF kalimat) + "Mau tahu lebih banyak tentang …?"
      → Fallback Response
```

Tidak ada embedding atau model bahasa pretrained (ADR 0002). Lapisan "semantik" berasal dari graf simbolik: kata → Concept → sinonim/hipernim/hiponim/meronim dengan bobot 1.0/0.5/0.5/0.3, dan negasi membalik ke antonim.

## Deploy di cPanel

1. **Setup Python App**: Python 3.12, *Application root* = folder proyek, *Application startup file* = `passenger_wsgi.py`, *Entry point* = `application`.
2. Jalankan `pip install -r requirements.txt` di virtualenv aplikasi.
3. Unggah artefak yang dibangun di komputer sendiri, yaitu `data/lexicon.db`, `data/knowledge_base.json`, `data/params.json`, dan folder `data/corpus/`. Artefak ini di-`.gitignore` karena besar.
4. Tambahkan Cron untuk memasukkan hasil pencarian web ke Corpus tiap malam. Server memuat ulang matriks sendiri saat file-nya berubah:
   ```
   0 2 * * * cd ~/vito && .venv/bin/python corpus_build.py --refresh
   ```
5. Riwayat obrolan disimpan di `data/runtime/vito.sqlite` dan otomatis dihapus setelah 30 hari.

## File

| File | Isi |
|---|---|
| `chatbot.py` | Engine Knowledge Base: preprocessing, TF-IDF word/char, Concept, classifier, Context |
| `lexicon_build.py`, `lexicon.py` | Pembangun & pembaca Lexicon Graph (`data/lexicon_seed.json` + WordNet/OMW + KBBI) |
| `lexical.py` | Parser + jawaban Lexical Query (arti, singkatan, slang, sinonim, antonim, hipernim, hiponim, meronim) |
| `dialogue.py` | Conversation State, ekstraksi nama, kata ganti → topik, penyimpanan SQLite |
| `corpus_build.py`, `corpus.py` | Unduh + vektorkan Corpus, pencarian Passage, pemilihan kalimat |
| `wiki.py` | Pencarian Wikipedia live |
| `vito.py` | Router Answer Source + Match Score |
| `app.py`, `passenger_wsgi.py` | API JSON (`/api/chat`, `/api/conversations/<id>`) + entry cPanel |
| `templates/index.html`, `static/js/app.js`, `static/src/app.css` | UI. CSS dibangun dengan Tailwind CLI: `tools/tailwindcss -i static/src/app.css -o static/css/app.css --minify` |
| `evaluate.py` | Retrieval, Routing Accuracy, Factual Top-1, ablation, tuning |
| `data/test_set.json`, `data/dialog_test_set.json`, `data/factual_test_set.json` | Test Set dev / held-out |
| `GLOSSARY.md`, `docs/` | Istilah, spec, ADR, rencana implementasi |

## Hasil evaluasi

Angka di bawah dari `reports/results_test.md` (Held-out Test Set, tidak dipakai untuk tuning). Corpus: 34.545 Passage EN dan 27.226 Passage ID.

| Metrik (Held-out) | all | en | id |
|---|---|---|---|
| **Retrieval Accuracy Top-1** (KB, 88 Query) | **85,2%** | 86,4% | 84,1% |
| Top-3 / MRR (KB) | 92,0% / 0,898 | 93,2% / 0,909 | 90,9% / 0,886 |
| Routing Accuracy (Answer Source, 188 Query) | 89,4% | 90,4% | 88,3% |
| Factual Top-1 judul Passage (80 Query) | 95,0% | 97,5% | 92,5% |
| Factual MRR@5 | 0,969 | 0,988 | 0,950 |

Target spec, Top-1 ≥ 95% pada KB, **belum tercapai** (85,2%). Kesalahan terbanyak ada pada Query sapaan/obrolan yang mirip satu sama lain dan pada deteksi Out-of-Domain (F1 66,7%). Ablation di laporan menunjukkan sumbangan setiap komponen: tanpa bigram, tanpa char n-gram, IR saja, classifier saja. Pencarian Corpus berbasis teks saja hanya mencapai Top-1 30,0%. Pencocokan judul menaikkannya ke 95,0%. Catatan: setiap Query di Factual Test Set menyebut topiknya secara eksplisit ("who painted the mona lisa" → *Mona Lisa*), jadi angka ini mengukur kemampuan menemukan artikel yang disebut namanya, bukan menjawab pertanyaan yang topiknya tersirat. Untuk pertanyaan seperti "siapa presiden pertama indonesia" atau topik yang tidak ada di Corpus ("what is python" → *Monty Python*), Passage yang terpilih bisa meleset. Baris "sistem terpilih" di ablation (86,4%) memakai Chatbot tanpa kata judul Corpus. Selisih satu Query dari 85,2% adalah biaya melindungi nama (judul Corpus) dari koreksi typo; di Dev Set perlindungan yang sama menaikkan Top-1 dari 83,7% ke 84,8%.

Laporan lengkap ada di `reports/results_dev.md` dan `reports/results_test.md`. Angka utama tetap **Retrieval Accuracy Top-1** pada Held-out Test Set (ADR 0001). Kemiripan leksikal terhadap Reference Answer dilaporkan sebagai pembanding jujur.
