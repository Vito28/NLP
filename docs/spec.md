# Spec — Everyday Chatbot (NLP + IR, tanpa model pretrained)

Tanggal: 2026-12-02 · Hasil sesi grilling Q1–Q28. Istilah mengikuti [GLOSSARY.md](../GLOSSARY.md). Keputusan besar: [ADR 0001](adr/0001-retrieval-accuracy-as-headline-metric.md), [ADR 0002](adr/0002-no-pretrained-models-self-trained-allowed.md).

## Tujuan

Chatbot percakapan sehari-hari (non-teknis) yang Reply-nya bergaya LLM, contoh:
`Hello how are you?` → `I'm doing well! Thanks for asking! 😊 How are you doing today?`
Target: **Retrieval Accuracy Top-1 ≥ 95%** pada Held-out Test Set.

## Keputusan

| # | Keputusan |
|---|---|
| Q1/Q10 | Dua bahasa: Inggris (`en`) & Indonesia (`id`). Intent yang sama untuk kedua bahasa. |
| Q2 | Metrik utama Retrieval Accuracy; Answer Similarity hanya pembanding (ADR 0001). |
| Q3/Q19 | ±1000 Intent: ±200 Intent inti ditulis manual + ±800 dari Intent Family (tiap entitas = Intent sendiri). Pattern sebanyak mungkin per bahasa. |
| Q4 | Test Set statis ditulis Claude; tidak ada pemanggilan LLM/API. |
| Q5/Q12/Q22 | Boleh library algoritmik (NLTK Snowball, Sastrawi, scikit-learn, rouge-score, sacrebleu, Flask) dan model klasik yang dilatih sendiri. Dilarang model/embedding pretrained (ADR 0002). |
| Q6 | UI web Flask + HTML/JS, menampilkan intent & skor di bawah tiap Reply. |
| Q7 | Fallback Response bila skor < threshold. |
| Q8 | Ablation: BoW binary / count / TF-IDF, ± stemming, ± stopword, ± normalisasi. |
| Q9 | Modul Python + `notebooks/evaluation.ipynb`. |
| Q11 | Deteksi bahasa berbasis aturan; satu index per bahasa; Query campuran → skor tertinggi dari kedua index; Reply dalam bahasa Query. |
| Q13 | Kamus slang/singkatan per bahasa (150–250 entri) + koreksi typo edit-distance (`difflib`). |
| Q14 | Emoji di Query dibuang, kecuali emoji sapaan dipetakan ke token (`emo_wave`, `emo_smile`, …). Emoji di Response dipertahankan. |
| Q15 | 2–3 varian Response/Acknowledgment/Follow-up; UI memilih acak, evaluasi selalu varian pertama. |
| Q16/Q25 | Test Set ±1.300 Query: Intent inti 2/bahasa (800), sampel 200 Intent Family 1/bahasa (400), Out-of-Domain 50/bahasa (100). Ditulis gaya manusia (typo, slang), bukan dari template KB. Disjoint dari KB. |
| Q17 | Retrieval: Top-1, Top-3, MRR, P/R/F1 deteksi Out-of-Domain, Intent paling sering tertukar. Similarity: cosine BoW, cosine TF-IDF, Jaccard, ROUGE-1, ROUGE-L, BLEU, chrF. Per bahasa + keseluruhan. |
| Q18/Q21 | Multi-giliran lewat Context: Intent dengan `context_set` mengaktifkan Context selama 2 giliran; Intent dengan `context_required` yang cocok mendapat boost +0.15 (di-tuning). |
| Q20 | Skema Intent: `id, intent, patterns, responses, acknowledgments, follow_up` (masing-masing `{en:[], id:[]}`), `context_set`, `context_required`. Reply = Response + Acknowledgment + Follow-up. |
| Q23 | Test Set dibagi stratified 50/50: Dev Set (boleh dipakai memperbaiki) & Held-out Test Set (hanya laporan akhir). |
| Q24 | Kandidat pencocokan: IR (BoW + **cosine similarity**, wajib ada), classifier (LR/NB), Hybrid α·cosine + (1−α)·p_clf. Pemenang di Dev Set dipakai UI; cosine similarity selalu bagian dari sistem. |
| Q26 | Dialog Test Set: 50 percakapan/bahasa, 2–4 giliran; metrik Context Accuracy, dengan & tanpa Context; split Dev/Held-out. |
| Q27 | Answer Similarity membandingkan Reply utuh (varian pertama) dengan Reference Answer. |
| Q28 | Struktur sesedikit mungkin file; dikerjakan bertahap, commit per tahap ke `main`. |
| Tambahan 1 | **Synonym Mapping**: `data/normalization.json → synonyms.{en,id}` berformat `{"kanonik": ["variasi", ...]}` (mis. `"hello": ["hi","hey","hiya"]`, `"how are you": ["how's it going", ...]`). Frasa variasi (boleh multi-kata) diganti ke bentuk kanonik pada Query **dan** Pattern; pencocokan frasa terpanjang lebih dulu. |
| Tambahan 2 | **Query Normalization** = slang/singkatan → pemadatan huruf berulang → koreksi typo → Synonym Mapping, diterapkan sama pada Query dan Pattern. |
| Tambahan 3 | Koreksi typo memakai **Character N-Gram** (trigram, untuk mencari kandidat) + **Levenshtein Distance** (untuk memilih kandidat), menggantikan `difflib`. |
| Tambahan 4 | **Kombinasi kata berurutan**: fitur BoW = unigram + bigram kata (`ngram_max = 2`), sehingga "not good" ≠ "good". Ablation membandingkan unigram saja vs unigram+bigram. |

## Pipeline NLP

`clean` (lowercase, hapus URL/angka-simbol, peta emoji sapaan, pemadatan huruf berulang "hiiii"→"hii") → `tokenize` → `normalize` (kamus slang, contraction, koreksi typo char-trigram + Levenshtein, Synonym Mapping) → `stopword removal` → `stemming` (Snowball EN / Sastrawi ID) → **representasi BoW** (unigram + bigram) → **cosine similarity** terhadap Pattern → skor per Intent (max cosine Pattern milik Intent).

Stopword list **dibuat sendiri dan minimal** (artikel/partikel seperti `the, a, an, please, dong, sih, deh`). Stopword list bawaan scikit-learn/Sastrawi membuang `how, are, you, apa, kabar`, sehingga "How are you?" menjadi kosong. Ablation tetap membandingkan dengan/tanpa stopword.

## Catatan perubahan

- Q16 awalnya menentukan threshold dengan *leave-one-out* pada Pattern KB. Setelah Q23 memperkenalkan Dev Set yang memang boleh dilihat, **threshold, α dan boost di-tuning pada Dev Set**: tidak ada kebocoran ke Held-out, dan leave-one-out pada classifier terlalu mahal (±12.000 retrain).
