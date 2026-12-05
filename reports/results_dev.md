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
| all | 0.491 | 0.456 | 0.339 | 0.441 | 0.426 | 0.224 | 0.458 |
| en | 0.505 | 0.467 | 0.347 | 0.454 | 0.430 | 0.212 | 0.431 |
| id | 0.477 | 0.443 | 0.332 | 0.428 | 0.423 | 0.236 | 0.485 |

## Ablation

| Varian | Top-1 | OOD F1 | Context Acc. |
|---|---|---|---|
| sistem terpilih | 83.7% | 75.9% | 100.0% |
| BoW binary | 82.6% | 60.9% | 100.0% |
| BoW count | 82.6% | 60.9% | 100.0% |
| TF-IDF | 83.7% | 75.9% | 100.0% |
| unigram saja (tanpa bigram) | 76.1% | 47.6% | 94.4% |
| tanpa stemming | 83.7% | 74.1% | 100.0% |
| tanpa stopword removal | 82.6% | 75.9% | 100.0% |
| tanpa normalisasi (slang/typo/synonym) | 84.8% | 82.4% | 100.0% |
| tanpa semantic (Concept) | 83.7% | 75.9% | 100.0% |
| tanpa char n-gram | 80.4% | 80.0% | 94.4% |
| IR saja (cosine) | 73.9% | 31.6% | 100.0% |
| Logistic Regression saja | 57.6% | 40.7% | 77.8% |
| Naive Bayes saja | 29.3% | 33.0% | 0.0% |
| Hybrid cosine + NB | 83.7% | 77.4% | 100.0% |
| tanpa Context | 83.7% | 75.9% | 88.9% |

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
