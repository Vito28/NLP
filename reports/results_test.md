# Hasil evaluasi — split `test`

Konfigurasi: `{"representation": "tfidf", "ngram_max": 2, "use_stemming": true, "use_stopwords": true, "use_normalization": true, "matcher": "hybrid", "classifier": "lr", "alpha": 0.7, "threshold": 0.35, "context_boost": 0.1, "use_context": true, "context_lifespan": 2, "char_weight": 0.5, "semantic_weight": 0.0, "use_semantic": true}`

## Retrieval (metrik utama)

| Bahasa | n | Top-1 | Top-3 | MRR | OOD P | OOD R | OOD F1 | Context Acc. |
|---|---|---|---|---|---|---|---|---|
| all | 88 | **87.5%** | 93.2% | 0.909 | 90.0% | 64.3% | 75.0% | 93.8% |
| en | 44 | **88.6%** | 95.5% | 0.932 | 83.3% | 71.4% | 76.9% | 87.5% |
| id | 44 | **86.4%** | 90.9% | 0.886 | 100.0% | 57.1% | 72.7% | 100.0% |

## Answer Similarity vs Reference Answer (pembanding, bukan klaim 95%)

| Bahasa | cosine BoW | cosine TF-IDF | Jaccard | ROUGE-1 | ROUGE-L | BLEU | chrF |
|---|---|---|---|---|---|---|---|
| all | 0.559 | 0.526 | 0.381 | 0.478 | 0.456 | 0.220 | 0.488 |
| en | 0.526 | 0.473 | 0.345 | 0.467 | 0.446 | 0.213 | 0.453 |
| id | 0.592 | 0.571 | 0.418 | 0.489 | 0.465 | 0.227 | 0.523 |

## Ablation

| Varian | Top-1 | OOD F1 | Context Acc. |
|---|---|---|---|
| sistem terpilih | 87.5% | 75.0% | 93.8% |
| BoW binary | 85.2% | 52.6% | 93.8% |
| BoW count | 85.2% | 52.6% | 93.8% |
| TF-IDF | 87.5% | 75.0% | 93.8% |
| unigram saja (tanpa bigram) | 89.8% | 66.7% | 100.0% |
| tanpa stemming | 83.0% | 72.0% | 93.8% |
| tanpa stopword removal | 89.8% | 80.0% | 93.8% |
| tanpa normalisasi (slang/typo/synonym) | 83.0% | 72.0% | 87.5% |
| tanpa semantic (Concept) | 87.5% | 75.0% | 93.8% |
| tanpa char n-gram | 83.0% | 59.3% | 81.2% |
| IR saja (cosine) | 80.7% | 44.4% | 93.8% |
| Logistic Regression saja | 69.3% | 46.8% | 81.2% |
| Naive Bayes saja | 28.4% | 30.8% | 12.5% |
| Hybrid cosine + NB | 84.1% | 69.2% | 93.8% |
| tanpa Context | 87.5% | 75.0% | 81.2% |

## Routing (Answer Source)

Router: `{"corpus_threshold": 0.15, "kb_trust": 0.4}`. Corpus/KBBI/web dihitung satu rute "faktual".

| Bahasa | n | Routing Accuracy |
|---|---|---|
| all | 188 | **71.8%** |
| en | 94 | **72.3%** |
| id | 94 | **71.3%** |

Kesalahan rute (seharusnya → terpilih): `corpus` → `kb` ×36, `corpus` → `fallback` ×7, `fallback` → `kb` ×4, `web` → `kb` ×2, `kb` → `fallback` ×1, `web` → `fallback` ×1, `lexicon` → `kb` ×1, `lexicon` → `web` ×1

## Factual (Corpus)

| Bahasa | n | Top-1 judul | MRR@5 | Source accuracy (corpus vs web) |
|---|---|---|---|---|
| all | 80 | **30.0%** | 0.474 | 46.4% |
| en | 40 | **27.5%** | 0.458 | 47.6% |
| id | 40 | **32.5%** | 0.490 | 45.2% |

| Varian Corpus | Top-1 judul |
|---|---|
| Corpus word 1–2 | 30.0% |
| Corpus + char n-gram | 45.0% |

## Kesalahan terbanyak (benar → terpilih)

- `greeting_evening` → `asking_condition` ×1
- `what_are_you_doing` → `user_at_work` ×1
- `are_you_human` → `None` ×1
- `greeting_evening` → `what_are_you_doing` ×1
- `user_studying` → `user_plans_working` ×1
- `user_phone_broken` → `talk_later` ×1
- `None` → `user_tells_name` ×1
- `None` → `what_is_rice` ×1
- `None` → `user_plans_working` ×1
- `None` → `ask_day_today` ×1
