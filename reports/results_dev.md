# Hasil evaluasi — split `dev`

Konfigurasi: `{"representation": "binary", "ngram_max": 2, "use_stemming": true, "use_stopwords": true, "use_normalization": true, "matcher": "hybrid", "classifier": "lr", "alpha": 0.7, "threshold": 0.45, "context_boost": 0.15, "use_context": true, "context_lifespan": 2}`

## Retrieval (metrik utama)

| Bahasa | n | Top-1 | Top-3 | MRR | OOD P | OOD R | OOD F1 | Context Acc. |
|---|---|---|---|---|---|---|---|---|
| all | 92 | **83.7%** | 91.3% | 0.877 | 76.5% | 81.2% | 78.8% | 100.0% |
| en | 46 | **84.8%** | 93.5% | 0.896 | 63.6% | 87.5% | 73.7% | 100.0% |
| id | 46 | **82.6%** | 89.1% | 0.859 | 100.0% | 75.0% | 85.7% | 100.0% |

## Answer Similarity vs Reference Answer (pembanding, bukan klaim 95%)

| Bahasa | cosine BoW | cosine TF-IDF | Jaccard | ROUGE-1 | ROUGE-L | BLEU | chrF |
|---|---|---|---|---|---|---|---|
| all | 0.495 | 0.459 | 0.341 | 0.438 | 0.423 | 0.224 | 0.450 |
| en | 0.493 | 0.454 | 0.338 | 0.436 | 0.412 | 0.205 | 0.420 |
| id | 0.497 | 0.462 | 0.345 | 0.439 | 0.434 | 0.243 | 0.481 |

## Ablation

| Varian | Top-1 | OOD F1 | Context Acc. |
|---|---|---|---|
| sistem terpilih | 83.7% | 78.8% | 100.0% |
| BoW binary | 83.7% | 78.8% | 100.0% |
| BoW count | 83.7% | 78.8% | 100.0% |
| TF-IDF | 73.9% | 59.1% | 100.0% |
| unigram saja (tanpa bigram) | 79.3% | 38.1% | 100.0% |
| tanpa stemming | 81.5% | 74.3% | 100.0% |
| tanpa stopword removal | 84.8% | 77.4% | 100.0% |
| tanpa normalisasi (slang/typo/synonym) | 72.8% | 68.1% | 100.0% |
| IR saja (cosine) | 71.7% | 61.5% | 88.9% |
| Logistic Regression saja | 76.1% | 52.6% | 88.9% |
| Naive Bayes saja | 76.1% | 71.1% | 72.2% |
| Hybrid cosine + NB | 79.3% | 78.8% | 100.0% |
| tanpa Context | 83.7% | 78.8% | 77.8% |

## Kesalahan terbanyak (benar → terpilih)

- `greeting_long_time` → `None` ×1
- `bot_creator` → `None` ×1
- `see_you_tomorrow` → `okay_acknowledged` ×1
- `tell_joke` → `compliment_funny` ×1
- `riddle` → `None` ×1
- `user_good_news` → `None` ×1
- `riddle` → `tell_joke` ×1
- `recommend_music` → `what_should_i_eat` ×1
- `its_hot` → `user_condition_great` ×1
- `user_anxious` → `user_condition_happy` ×1
