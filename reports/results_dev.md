# Hasil evaluasi — split `dev`

Konfigurasi: `{"representation": "tfidf", "ngram_max": 2, "use_stemming": true, "use_stopwords": true, "use_normalization": true, "matcher": "hybrid", "classifier": "lr", "alpha": 0.7, "threshold": 0.35, "context_boost": 0.1, "use_context": true, "context_lifespan": 2, "char_weight": 0.5, "semantic_weight": 0.0, "use_semantic": true}`

## Retrieval (metrik utama)

| Bahasa | n | Top-1 | Top-3 | MRR | OOD P | OOD R | OOD F1 | Context Acc. |
|---|---|---|---|---|---|---|---|---|
| all | 92 | **83.7%** | 89.1% | 0.875 | 84.6% | 68.8% | 75.9% | 100.0% |
| en | 46 | **87.0%** | 93.5% | 0.924 | 75.0% | 75.0% | 75.0% | 100.0% |
| id | 46 | **80.4%** | 84.8% | 0.827 | 100.0% | 62.5% | 76.9% | 100.0% |

## Answer Similarity vs Reference Answer (pembanding, bukan klaim 95%)

| Bahasa | cosine BoW | cosine TF-IDF | Jaccard | ROUGE-1 | ROUGE-L | BLEU | chrF |
|---|---|---|---|---|---|---|---|
| all | 0.490 | 0.456 | 0.338 | 0.440 | 0.425 | 0.224 | 0.457 |
| en | 0.503 | 0.466 | 0.345 | 0.452 | 0.428 | 0.211 | 0.430 |
| id | 0.476 | 0.443 | 0.332 | 0.428 | 0.422 | 0.236 | 0.485 |

## Ablation

| Varian | Top-1 | OOD F1 | Context Acc. |
|---|---|---|---|
| sistem terpilih | 83.7% | 75.9% | 100.0% |
| BoW binary | 82.6% | 60.9% | 100.0% |
| BoW count | 82.6% | 60.9% | 100.0% |
| TF-IDF | 83.7% | 75.9% | 100.0% |
| unigram saja (tanpa bigram) | 75.0% | 47.6% | 94.4% |
| tanpa stemming | 83.7% | 74.1% | 100.0% |
| tanpa stopword removal | 82.6% | 75.9% | 100.0% |
| tanpa normalisasi (slang/typo/synonym) | 84.8% | 84.8% | 100.0% |
| tanpa semantic (Concept) | 83.7% | 75.9% | 100.0% |
| tanpa char n-gram | 80.4% | 80.0% | 94.4% |
| IR saja (cosine) | 73.9% | 31.6% | 100.0% |
| Logistic Regression saja | 58.7% | 41.4% | 77.8% |
| Naive Bayes saja | 29.3% | 33.0% | 0.0% |
| Hybrid cosine + NB | 83.7% | 77.4% | 100.0% |
| tanpa Context | 83.7% | 75.9% | 88.9% |

## Routing (Answer Source)

Router: `{"corpus_threshold": 0.15, "kb_trust": 0.4}`. Corpus/KBBI/web dihitung satu rute "faktual".

| Bahasa | n | Routing Accuracy |
|---|---|---|
| all | 192 | **67.2%** |
| en | 96 | **64.6%** |
| id | 96 | **69.8%** |

Kesalahan rute (seharusnya → terpilih): `corpus` → `kb` ×39, `corpus` → `fallback` ×10, `fallback` → `kb` ×3, `lexicon` → `kb` ×3, `kb` → `fallback` ×2, `web` → `kb` ×2, `kb` → `lexicon` ×1, `web` → `fallback` ×1, `fallback` → `web` ×1, `lexicon` → `corpus` ×1

## Factual (Corpus)

| Bahasa | n | Top-1 judul | MRR@5 | Source accuracy (corpus vs web) |
|---|---|---|---|---|
| all | 80 | **33.8%** | 0.468 | 38.4% |
| en | 40 | **32.5%** | 0.482 | 32.6% |
| id | 40 | **35.0%** | 0.454 | 44.2% |

| Varian Corpus | Top-1 judul |
|---|---|
| Corpus word 1–2 | 33.8% |
| Corpus + char n-gram | 41.2% |

## Kesalahan terbanyak (benar → terpilih)

- `greeting_long_time` → `None` ×1
- `bot_creator` → `i_like_you` ×1
- `bot_capabilities` → `maybe_unsure` ×1
- `user_good_news` → `None` ×1
- `apology` → `what_is_taxi` ×1
- `goodbye` → `what_is_habit` ×1
- `riddle` → `tell_joke` ×1
- `its_hot` → `user_condition_great` ×1
- `user_cant_focus` → `user_cant_sleep` ×1
- `user_lost_something` → `what_is_island` ×1
