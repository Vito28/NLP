# Hasil evaluasi — split `dev`

Konfigurasi: `{"representation": "tfidf", "ngram_max": 2, "use_stemming": true, "use_stopwords": true, "use_normalization": true, "matcher": "hybrid", "classifier": "lr", "alpha": 0.7, "threshold": 0.35, "context_boost": 0.1, "use_context": true, "context_lifespan": 2, "char_weight": 0.5, "semantic_weight": 0.0, "use_semantic": true}`

## Retrieval (metrik utama)

| Bahasa | n | Top-1 | Top-3 | MRR | OOD P | OOD R | OOD F1 | Context Acc. |
|---|---|---|---|---|---|---|---|---|
| all | 92 | **84.8%** | 88.0% | 0.870 | 90.9% | 62.5% | 74.1% | 100.0% |
| en | 46 | **89.1%** | 91.3% | 0.913 | 83.3% | 62.5% | 71.4% | 100.0% |
| id | 46 | **80.4%** | 84.8% | 0.827 | 100.0% | 62.5% | 76.9% | 100.0% |

## Answer Similarity vs Reference Answer (pembanding, bukan klaim 95%)

| Bahasa | cosine BoW | cosine TF-IDF | Jaccard | ROUGE-1 | ROUGE-L | BLEU | chrF |
|---|---|---|---|---|---|---|---|
| all | 0.506 | 0.471 | 0.348 | 0.451 | 0.436 | 0.228 | 0.468 |
| en | 0.529 | 0.488 | 0.361 | 0.474 | 0.450 | 0.220 | 0.452 |
| id | 0.483 | 0.450 | 0.336 | 0.428 | 0.422 | 0.236 | 0.485 |

## Ablation

| Varian | Top-1 | OOD F1 | Context Acc. |
|---|---|---|---|
| sistem terpilih | 84.8% | 74.1% | 100.0% |
| BoW binary | 85.9% | 76.9% | 100.0% |
| BoW count | 85.9% | 76.9% | 100.0% |
| TF-IDF | 84.8% | 74.1% | 100.0% |
| unigram saja (tanpa bigram) | 78.3% | 60.9% | 94.4% |
| tanpa stemming | 85.9% | 76.9% | 100.0% |
| tanpa stopword removal | 84.8% | 78.6% | 100.0% |
| tanpa normalisasi (slang/typo/synonym) | 84.8% | 84.8% | 100.0% |
| tanpa semantic (Concept) | 84.8% | 74.1% | 100.0% |
| tanpa char n-gram | 80.4% | 74.1% | 94.4% |
| IR saja (cosine) | 78.3% | 54.5% | 100.0% |
| Logistic Regression saja | 59.8% | 44.1% | 77.8% |
| Naive Bayes saja | 29.3% | 33.0% | 0.0% |
| Hybrid cosine + NB | 84.8% | 75.9% | 100.0% |
| tanpa Context | 84.8% | 74.1% | 88.9% |

## Routing (Answer Source)

Router: `{"corpus_threshold": 0.15, "kb_trust": 0.4}`. Corpus/KBBI/web dihitung satu rute "faktual".

| Bahasa | n | Routing Accuracy |
|---|---|---|
| all | 192 | **88.5%** |
| en | 96 | **88.5%** |
| id | 96 | **88.5%** |

Kesalahan rute (seharusnya → terpilih): `corpus` → `kb` ×11, `fallback` → `kb` ×2, `lexicon` → `corpus` ×2, `lexicon` → `kb` ×2, `kb` → `fallback` ×1, `kb` → `lexicon` ×1, `fallback` → `corpus` ×1, `web` → `fallback` ×1, `corpus` → `fallback` ×1

## Factual (Corpus)

| Bahasa | n | Top-1 judul | MRR@5 | Source accuracy (corpus vs web) |
|---|---|---|---|---|
| all | 80 | **88.8%** | 0.935 | 79.1% |
| en | 40 | **90.0%** | 0.950 | 79.1% |
| id | 40 | **87.5%** | 0.921 | 79.1% |

| Varian Corpus | Top-1 judul |
|---|---|
| sistem: teks word 1–2 + judul char 3–5 | 88.8% |
| teks saja: word 1–2 | 33.8% |
| teks saja: word 1–2 + char 3–5 | 41.2% |

## Kesalahan terbanyak (benar → terpilih)

- `greeting_long_time` → `None` ×1
- `bot_creator` → `i_like_you` ×1
- `apology` → `what_is_taxi` ×1
- `goodbye` → `what_is_habit` ×1
- `riddle` → `tell_joke` ×1
- `its_hot` → `user_condition_great` ×1
- `user_cant_focus` → `user_cant_sleep` ×1
- `user_lost_something` → `what_is_island` ×1
- `None` → `what_is_cup` ×1
- `None` → `its_hot` ×1
