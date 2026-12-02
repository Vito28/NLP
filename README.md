# Vito — Everyday Chatbot (NLP + Information Retrieval, tanpa model pretrained)

Chatbot dua bahasa (English / Bahasa Indonesia) untuk percakapan sehari-hari. Jawabannya bergaya LLM, tetapi dipilih lewat **pipeline NLP + Bag-of-Words + cosine similarity** dari sebuah Knowledge Base, bukan dihasilkan oleh model bahasa.

```
Hello how are you?  →  I'm doing well! Thanks for asking! 😊 How are you doing today?
```

## Cara menjalankan

```powershell
uv venv --python 3.12
```
```powershell
uv pip install -r requirements.txt
```
```powershell
.venv\Scripts\python kb_build.py
```
```powershell
.venv\Scripts\python evaluate.py --tune
```
```powershell
.venv\Scripts\python app.py
```

Lalu buka <http://127.0.0.1:5000>.

| Perintah | Fungsi |
|---|---|
| `python kb_build.py` | Gabung `data/core_intents.json` + `data/families.json` → `data/knowledge_base.json`, beserta validasi |
| `python evaluate.py --tune` | Grid search representasi, matcher, α, threshold, dan context boost di **Dev Set** → `data/params.json` |
| `python evaluate.py --split dev` / `--split test` | Laporan metrik + ablation → `reports/results_<split>.md` |
| `python app.py` | UI chat Flask |
| `python -m pytest` | Seluruh tes |

## Pipeline

`clean` (lowercase, emoji sapaan → token, buang URL/simbol, "hiiii" → "hii") → `tokenize` → **Query Normalization** (slang/singkatan → huruf berulang → typo: *character trigram* + *Levenshtein/Damerau* → **Synonym Mapping** frasa terpanjang lebih dulu) → stopword (daftar minimal buatan sendiri) → stemming (Snowball EN / Sastrawi ID) → **BoW unigram + bigram** → **cosine similarity** ke setiap Pattern → skor Intent = cosine tertinggi Pattern-nya, opsional digabung dengan probabilitas classifier yang dilatih sendiri (LR/NB) → boost **Context** untuk jawaban Follow-up → Reply = Response + Acknowledgment + Follow-up (atau Fallback Response).

## File

| File | Isi |
|---|---|
| `chatbot.py` | Seluruh engine: `Chatbot`, `Config`, `Session`, `Turn` |
| `kb_build.py` | Pembangun & validator Knowledge Base, ekspansi Intent Family |
| `evaluate.py` | Metrik retrieval, kemiripan jawaban, dialog; tuning; ablation; laporan |
| `app.py`, `templates/index.html` | UI |
| `data/normalization.json` | Slang, synonym, stopword, emoji, penanda bahasa |
| `data/core_intents.json` | 200 Intent inti (EN + ID) |
| `data/families.json` | Intent Family (`what_is`: glossary 224 kata) |
| `data/test_set.json`, `data/dialog_test_set.json` | Test Set (dev / held-out) dan Dialog Test Set |
| `GLOSSARY.md`, `docs/` | Istilah, spec, ADR, rencana implementasi |

## Arti "95% mirip LLM"

Lihat [ADR 0001](docs/adr/0001-retrieval-accuracy-as-headline-metric.md). Angka utama adalah **Retrieval Accuracy Top-1** pada Held-out Test Set, yaitu persentase Query yang dijawab dengan Intent yang benar. Setiap Response ditulis bergaya LLM, jadi Intent yang benar berarti Reply-nya juga bergaya LLM. Kemiripan leksikal (cosine, ROUGE, BLEU, chrF) terhadap Reference Answer yang ditulis dengan kata-kata berbeda dilaporkan sebagai pembanding jujur. Angka ini memang jauh di bawah 95%.
