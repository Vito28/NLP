# Hasil evaluasi — split `test`

Konfigurasi: `{"representation": "tfidf", "ngram_max": 2, "use_stemming": true, "use_stopwords": true, "use_normalization": true, "matcher": "hybrid", "classifier": "lr", "alpha": 0.7, "threshold": 0.35, "context_boost": 0.1, "use_context": true, "context_lifespan": 2, "char_weight": 0.5, "semantic_weight": 0.0, "use_semantic": true}`

## Retrieval (metrik utama)

| Bahasa | n | Top-1 | Top-3 | MRR | OOD P | OOD R | OOD F1 | Context Acc. |
|---|---|---|---|---|---|---|---|---|
| all | 88 | **85.2%** | 92.0% | 0.898 | 80.0% | 57.1% | 66.7% | 93.8% |
| en | 44 | **86.4%** | 93.2% | 0.909 | 83.3% | 71.4% | 76.9% | 87.5% |
| id | 44 | **84.1%** | 90.9% | 0.886 | 75.0% | 42.9% | 54.5% | 100.0% |

## Answer Similarity vs Reference Answer (pembanding, bukan klaim 95%)

| Bahasa | cosine BoW | cosine TF-IDF | Jaccard | ROUGE-1 | ROUGE-L | BLEU | chrF |
|---|---|---|---|---|---|---|---|
| all | 0.550 | 0.517 | 0.373 | 0.468 | 0.447 | 0.215 | 0.483 |
| en | 0.505 | 0.452 | 0.327 | 0.447 | 0.428 | 0.203 | 0.441 |
| id | 0.595 | 0.574 | 0.420 | 0.489 | 0.465 | 0.227 | 0.524 |

## Ablation

| Varian | Top-1 | OOD F1 | Context Acc. |
|---|---|---|---|
| sistem terpilih | 86.4% | 69.6% | 93.8% |
| BoW binary | 85.2% | 52.6% | 93.8% |
| BoW count | 85.2% | 52.6% | 93.8% |
| TF-IDF | 86.4% | 69.6% | 93.8% |
| unigram saja (tanpa bigram) | 87.5% | 60.0% | 100.0% |
| tanpa stemming | 81.8% | 66.7% | 93.8% |
| tanpa stopword removal | 89.8% | 80.0% | 93.8% |
| tanpa normalisasi (slang/typo/synonym) | 83.0% | 72.0% | 87.5% |
| tanpa semantic (Concept) | 86.4% | 69.6% | 93.8% |
| tanpa char n-gram | 83.0% | 59.3% | 81.2% |
| IR saja (cosine) | 83.0% | 60.0% | 93.8% |
| Logistic Regression saja | 70.5% | 50.0% | 81.2% |
| Naive Bayes saja | 28.4% | 30.8% | 12.5% |
| Hybrid cosine + NB | 85.2% | 74.1% | 93.8% |
| tanpa Context | 86.4% | 69.6% | 81.2% |

## Routing (Answer Source)

Router: `{"corpus_threshold": 0.15, "kb_trust": 0.4}`. Corpus/KBBI/web dihitung satu rute "faktual".

| Bahasa | n | Routing Accuracy |
|---|---|---|
| all | 188 | **89.4%** |
| en | 94 | **90.4%** |
| id | 94 | **88.3%** |

Kesalahan rute (seharusnya → terpilih): `corpus` → `kb` ×8, `kb` → `fallback` ×2, `kb` → `corpus` ×2, `fallback` → `corpus` ×2, `fallback` → `kb` ×2, `corpus` → `fallback` ×2, `lexicon` → `kb` ×1, `lexicon` → `web` ×1

## Factual (Corpus)

| Bahasa | n | Top-1 judul | MRR@5 | Source accuracy (corpus vs web) |
|---|---|---|---|---|
| all | 80 | **95.0%** | 0.969 | 85.7% |
| en | 40 | **97.5%** | 0.988 | 90.5% |
| id | 40 | **92.5%** | 0.950 | 81.0% |

| Varian Corpus | Top-1 judul |
|---|---|
| sistem: teks word 1–2 + judul char 3–5 | 95.0% |
| teks saja: word 1–2 | 30.0% |
| teks saja: word 1–2 + char 3–5 | 45.0% |

## Kesalahan terbanyak (benar → terpilih)

- `None` → `ask_time` ×2
- `greeting_evening` → `asking_condition` ×1
- `what_are_you_doing` → `user_at_work` ×1
- `are_you_human` → `None` ×1
- `its_raining` → `what_is_plate` ×1
- `greeting_evening` → `what_are_you_doing` ×1
- `user_studying` → `user_plans_working` ×1
- `user_phone_broken` → `None` ×1
- `None` → `what_is_table` ×1
- `None` → `user_plans_working` ×1
