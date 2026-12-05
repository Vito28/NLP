"""Evaluasi chatbot terhadap Test Set (jawaban referensi bergaya LLM).

    python evaluate.py --tune            tuning KB + corpus_threshold router di Dev Set → data/params.json
    python evaluate.py --split dev       laporan Dev Set   → reports/results_dev.{md,json}
    python evaluate.py --split test      laporan Held-out  → reports/results_test.{md,json}

Metrik utama: Retrieval Accuracy (Top-1). Answer Similarity hanya pembanding (lihat ADR 0001).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import sacrebleu
from rouge_score import rouge_scorer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from chatbot import LANGS, Chatbot, Config, Session
from vito import Vito

ROOT = Path(__file__).resolve().parent
DATA, REPORTS = ROOT / "data", ROOT / "reports"
_ROUGE = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=False)


# ======================================================================= metrics

def retrieval_metrics(bot: Chatbot, items: list[dict]) -> dict:
    """Top-1, Top-3, MRR, deteksi Out-of-Domain (positif = Query di luar domain), Intent yang tertukar."""
    top1 = top3 = reciprocal = 0.0
    ood_tp = ood_fp = ood_fn = 0
    confusions = Counter()
    for item in items:
        turn = bot.reply(item["query"])
        gold, predicted = item["intent"], turn.intent
        ranked = [name for name, _ in turn.ranking]
        if gold is None:
            hit = predicted is None
            top1 += hit; top3 += hit; reciprocal += hit
        else:
            top1 += predicted == gold
            top3 += gold in ranked[:3]
            reciprocal += 1 / (ranked.index(gold) + 1) if gold in ranked else 0
        ood_tp += gold is None and predicted is None
        ood_fp += gold is not None and predicted is None
        ood_fn += gold is None and predicted is not None
        if predicted != gold:
            confusions[(gold, predicted)] += 1
    n = len(items) or 1
    precision = ood_tp / (ood_tp + ood_fp) if ood_tp + ood_fp else 1.0
    recall = ood_tp / (ood_tp + ood_fn) if ood_tp + ood_fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"top1": top1 / n, "top3": top3 / n, "mrr": reciprocal / n,
            "ood_precision": precision, "ood_recall": recall, "ood_f1": f1, "n": len(items),
            "confusions": [[g, p, c] for (g, p), c in confusions.most_common(10)]}


def _bow_cosine(a: list[str], b: list[str]) -> float:
    ca, cb = Counter(a), Counter(b)
    dot = sum(ca[t] * cb[t] for t in ca)
    norm = math.sqrt(sum(v * v for v in ca.values())) * math.sqrt(sum(v * v for v in cb.values()))
    return dot / norm if norm else 0.0


def similarity_metrics(bot: Chatbot, items: list[dict]) -> dict:
    """Kemiripan leksikal Reply utuh (varian pertama) vs Reference Answer, rata-rata 0–1."""
    pairs = [(bot.reply(item["query"]).text, item["reference"], item["lang"]) for item in items]
    stems = [(bot.preprocess(h, lang)["stems"], bot.preprocess(r, lang)["stems"]) for h, r, lang in pairs]

    tfidf = TfidfVectorizer(analyzer=lambda tokens: tokens).fit([t for pair in stems for t in pair])
    totals = Counter()
    for (hyp, ref, _), (hyp_stems, ref_stems) in zip(pairs, stems):
        hv, rv = tfidf.transform([hyp_stems]), tfidf.transform([ref_stems])
        union = set(hyp_stems) | set(ref_stems)
        rouge = _ROUGE.score(ref, hyp)
        totals["cosine_bow"] += _bow_cosine(hyp_stems, ref_stems)
        totals["cosine_tfidf"] += float(cosine_similarity(hv, rv)[0, 0]) if hv.nnz and rv.nnz else 0.0
        totals["jaccard"] += len(set(hyp_stems) & set(ref_stems)) / len(union) if union else 0.0
        totals["rouge1"] += rouge["rouge1"].fmeasure
        totals["rougeL"] += rouge["rougeL"].fmeasure
        totals["bleu"] += sacrebleu.sentence_bleu(hyp, [ref]).score / 100
        totals["chrf"] += sacrebleu.sentence_chrf(hyp, [ref]).score / 100
    n = len(items) or 1
    keys = ("cosine_bow", "cosine_tfidf", "jaccard", "rouge1", "rougeL", "bleu", "chrf")
    return {key: totals[key] / n for key in keys}


def dialog_metrics(bot: Chatbot, dialogs: list[dict]) -> dict:
    """Context Accuracy: persentase giliran lanjutan (ke-2 dst.) yang masuk Intent yang benar."""
    correct = total = 0
    for dialog in dialogs:
        session = Session()
        for position, turn in enumerate(dialog["turns"]):
            predicted = bot.reply(turn["query"], session).intent
            if position > 0:
                correct += predicted == turn["intent"]
                total += 1
    return {"context_accuracy": correct / total if total else 0.0, "n_turns": total}


# ======================================================================= routing & factual (Revisi 2)

# Corpus, KBBI dan web sama-sama jalur Factual Query; mana yang terpakai bergantung pada isi Corpus saat itu,
# jadi Routing Accuracy menilai keputusan "faktual vs obrolan vs leksikal", bukan isi Corpus.
FACTUAL_SOURCES = {"corpus", "kbbi", "web"}


def _route_group(source: str) -> str:
    return "factual" if source in FACTUAL_SOURCES else source


def routing_metrics(vito, items: list[dict]) -> dict:
    """Routing Accuracy: `Vito.route` (tanpa jaringan) vs `expected_source`, state baru per item."""
    from dialogue import ConversationState

    correct, confusions = 0, Counter()
    for item in items:
        got = vito.route(item["query"], ConversationState())
        if _route_group(got) == _route_group(item["expected_source"]):
            correct += 1
        else:
            confusions[(item["expected_source"], got)] += 1
    return {"accuracy": correct / len(items) if items else 0.0, "n": len(items),
            "confusions": [[e, g, c] for (e, g), c in confusions.most_common(10)]}


def _corpus_query(vito, item: dict) -> str:
    return " ".join(vito.bot.expand_slang(vito.bot.tokens(item["query"]), item["lang"]))


def factual_metrics(vito, items: list[dict]) -> dict:
    """Top-1 dan MRR@5 judul Passage `corpus.search` vs `gold_title` (item `corpus`), plus `source_accuracy`:
    proporsi item `corpus`/`web` yang rutenya tepat sama (Corpus menjawab topik yang ada, web untuk yang tidak)."""
    from dialogue import ConversationState

    scored = [i for i in items if i["expected_source"] == "corpus"]
    top1 = mrr = 0.0
    for item in scored:
        hits = vito.corpus.search(_corpus_query(vito, item), item["lang"], k=10)
        titles = list(dict.fromkeys(p.title for p, _ in hits))[:5]
        if titles[:1] == [item["gold_title"]]:
            top1 += 1
        if item["gold_title"] in titles:
            mrr += 1 / (titles.index(item["gold_title"]) + 1)
    routed = [i for i in items if i["expected_source"] in ("corpus", "web")]
    exact = sum(vito.route(i["query"], ConversationState()) == i["expected_source"] for i in routed)
    n = len(scored)
    return {"top1": top1 / n if n else 0.0, "mrr5": mrr / n if n else 0.0, "n": n,
            "source_accuracy": exact / len(routed) if routed else 0.0}


ROUTER_THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.25)


def tune_router(vito, routing_items: list[dict], factual_items: list[dict]):
    """Pilih `corpus_threshold` di Dev Set: maksimalkan Routing Accuracy + Factual Top-1 + source_accuracy.
    Mengubah `vito.router` di tempat dan mengembalikannya."""
    from vito import RouterConfig

    best, best_score = None, -1.0
    for threshold in ROUTER_THRESHOLDS:
        vito.router = replace(vito.router, corpus_threshold=threshold) if vito.router else RouterConfig(threshold)
        factual = factual_metrics(vito, factual_items)
        score = routing_metrics(vito, routing_items)["accuracy"] + factual["top1"] + factual["source_accuracy"]
        if score > best_score + 1e-9:
            best, best_score = vito.router, score
    vito.router = best
    return best


def corpus_ablation(corpus, items: list[dict]) -> list[dict]:
    """Factual Top-1: TF-IDF word 1–2 (artefak Corpus) vs word 1–2 + char_wb 3–5 yang di-fit di memori.

    Varian char memakai rata-rata cosine word dan cosine char (sama dengan char_weight 0.5 di KB).
    Karena tiap bagian sudah ber-norma L2, urutannya sama dengan cosine vektor gabungan,
    tanpa menyalin matriks gabungan ke memori.
    """
    import functools

    import numpy as np

    from corpus import analyze

    scored = [i for i in items if i["expected_source"] == "corpus"]
    hits = {"word": 0, "char": 0}
    for lang in LANGS:
        mine = [i for i in scored if i["lang"] == lang]
        passages = corpus.passages(lang)
        if not mine or not passages:
            continue
        texts = [p.text for p in passages]
        word = TfidfVectorizer(analyzer=functools.partial(analyze, lang=lang), sublinear_tf=True,
                               dtype=np.float32)
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, dtype=np.float32,
                               min_df=2 if len(texts) > 100 else 1)
        word_matrix = word.fit_transform(texts)
        char_matrix = char.fit_transform(texts)
        for item in mine:
            word_scores = (word_matrix @ word.transform([item["query"]]).T).toarray().ravel()
            char_scores = (char_matrix @ char.transform([item["query"]]).T).toarray().ravel()
            for name, scores in (("word", word_scores), ("char", word_scores + char_scores)):
                hits[name] += passages[int(scores.argmax())].title == item["gold_title"]
        del word_matrix, char_matrix
    n = len(scored) or 1
    return [{"variant": "teks saja: word 1–2", "top1": hits["word"] / n},
            {"variant": "teks saja: word 1–2 + char 3–5", "top1": hits["char"] / n}]


# ======================================================================= tuning & ablation

def _objective(bot: Chatbot, items: list[dict], dialogs: list[dict]) -> float:
    return retrieval_metrics(bot, items)["top1"] + dialog_metrics(bot, dialogs)["context_accuracy"]


def tune(kb: dict, norm: dict, dev_items: list[dict], dev_dialogs: list[dict]) -> Config:
    """Grid search di Dev Set. Representasi dikunci TF-IDF (spec Q6); pemenang selalu memakai cosine."""
    best_config, best_score = Config(), -1.0
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(9)]          # 0.10 … 0.50
    for matcher in ("ir", "hybrid"):
        trained = Chatbot(kb, norm, Config(representation="tfidf", matcher=matcher))
        for alpha in ([1.0] if matcher == "ir" else [0.5, 0.7, 0.9]):
            for semantic_weight in (0.0, 0.2, 0.4):
                for char_weight in (0.0, 0.3, 0.5):
                    for threshold in thresholds:
                        for boost in (0.10, 0.15, 0.20):
                            bot = trained.with_params(alpha=alpha, threshold=threshold, context_boost=boost,
                                                      semantic_weight=semantic_weight, char_weight=char_weight)
                            score = _objective(bot, dev_items, dev_dialogs)
                            if score > best_score + 1e-9:
                                best_score, best_config = score, bot.config
    return best_config


ABLATIONS = {
    "sistem terpilih": {},
    "BoW binary": {"representation": "binary"},
    "BoW count": {"representation": "count"},
    "TF-IDF": {"representation": "tfidf"},
    "unigram saja (tanpa bigram)": {"ngram_max": 1},
    "tanpa stemming": {"use_stemming": False},
    "tanpa stopword removal": {"use_stopwords": False},
    "tanpa normalisasi (slang/typo/synonym)": {"use_normalization": False},
    "tanpa semantic (Concept)": {"use_semantic": False},
    "tanpa char n-gram": {"char_weight": 0.0},
    "IR saja (cosine)": {"matcher": "ir"},
    "Logistic Regression saja": {"matcher": "lr"},
    "Naive Bayes saja": {"matcher": "nb"},
    "Hybrid cosine + NB": {"matcher": "hybrid", "classifier": "nb"},
    "tanpa Context": {"use_context": False},
}


def ablation(kb: dict, norm: dict, base: Config, items: list[dict], dialogs: list[dict]) -> list[dict]:
    rows = []
    for name, changes in ABLATIONS.items():
        bot = Chatbot(kb, norm, replace(base, **changes))
        r, d = retrieval_metrics(bot, items), dialog_metrics(bot, dialogs)
        rows.append({"variant": name, "top1": r["top1"], "ood_f1": r["ood_f1"], "context_accuracy": d["context_accuracy"]})
    return rows


# ======================================================================= report

def _read(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _factual_items(split: str) -> list[dict]:
    path = DATA / "factual_test_set.json"
    return [i for i in _read("factual_test_set.json") if i["split"] == split] if path.exists() else []


def evaluate_split(bot: Chatbot, kb: dict, norm: dict, split: str, vito=None) -> dict:
    items = [i for i in _read("test_set.json") if i["split"] == split]
    dialogs = [d for d in _read("dialog_test_set.json") if d["split"] == split]
    result = {"split": split, "config": asdict(bot.config), "by_language": {}}
    for scope in ("all", *LANGS):
        scoped = items if scope == "all" else [i for i in items if i["lang"] == scope]
        scoped_dialogs = dialogs if scope == "all" else [d for d in dialogs if d["lang"] == scope]
        in_domain = [i for i in scoped if i["intent"] is not None]
        result["by_language"][scope] = {
            "retrieval": retrieval_metrics(bot, scoped),
            "similarity": similarity_metrics(bot, in_domain),
            "dialog": dialog_metrics(bot, scoped_dialogs),
        }
    result["ablation"] = ablation(kb, norm, bot.config, items, dialogs)
    if vito is not None:
        factual = _factual_items(split)
        result["router"] = asdict(vito.router)
        result["routing"] = {scope: routing_metrics(vito, [i for i in items + factual if scope == "all" or i["lang"] == scope])
                             for scope in ("all", *LANGS)}
        result["factual"] = {scope: factual_metrics(vito, [i for i in factual if scope == "all" or i["lang"] == scope])
                             for scope in ("all", *LANGS)}
        result["corpus_ablation"] = corpus_ablation(vito.corpus, factual)
    return result


def to_markdown(result: dict) -> str:
    pct = lambda x: f"{100 * x:.1f}%"
    lines = [f"# Hasil evaluasi — split `{result['split']}`", "",
             f"Konfigurasi: `{json.dumps(result['config'])}`", "",
             "## Retrieval (metrik utama)", "",
             "| Bahasa | n | Top-1 | Top-3 | MRR | OOD P | OOD R | OOD F1 | Context Acc. |",
             "|---|---|---|---|---|---|---|---|---|"]
    for scope, m in result["by_language"].items():
        r, d = m["retrieval"], m["dialog"]
        lines.append(f"| {scope} | {r['n']} | **{pct(r['top1'])}** | {pct(r['top3'])} | {r['mrr']:.3f} | "
                     f"{pct(r['ood_precision'])} | {pct(r['ood_recall'])} | {pct(r['ood_f1'])} | {pct(d['context_accuracy'])} |")
    lines += ["", "## Answer Similarity vs Reference Answer (pembanding, bukan klaim 95%)", "",
              "| Bahasa | cosine BoW | cosine TF-IDF | Jaccard | ROUGE-1 | ROUGE-L | BLEU | chrF |",
              "|---|---|---|---|---|---|---|---|"]
    for scope, m in result["by_language"].items():
        s = m["similarity"]
        lines.append(f"| {scope} | " + " | ".join(f"{s[k]:.3f}" for k in
                     ("cosine_bow", "cosine_tfidf", "jaccard", "rouge1", "rougeL", "bleu", "chrf")) + " |")
    lines += ["", "## Ablation", "", "| Varian | Top-1 | OOD F1 | Context Acc. |", "|---|---|---|---|"]
    lines += [f"| {row['variant']} | {pct(row['top1'])} | {pct(row['ood_f1'])} | {pct(row['context_accuracy'])} |"
              for row in result["ablation"]]
    if "routing" in result:
        lines += ["", "## Routing (Answer Source)", "",
                  f"Router: `{json.dumps(result['router'])}`. Corpus/KBBI/web dihitung satu rute \"faktual\".", "",
                  "| Bahasa | n | Routing Accuracy |", "|---|---|---|"]
        lines += [f"| {scope} | {m['n']} | **{pct(m['accuracy'])}** |" for scope, m in result["routing"].items()]
        routing_confusions = result["routing"]["all"]["confusions"]
        if routing_confusions:
            lines += ["", "Kesalahan rute (seharusnya → terpilih): " +
                      ", ".join(f"`{e}` → `{g}` ×{c}" for e, g, c in routing_confusions)]
        lines += ["", "## Factual (Corpus)", "",
                  "| Bahasa | n | Top-1 judul | MRR@5 | Source accuracy (corpus vs web) |", "|---|---|---|---|---|"]
        lines += [f"| {scope} | {m['n']} | **{pct(m['top1'])}** | {m['mrr5']:.3f} | {pct(m['source_accuracy'])} |"
                  for scope, m in result["factual"].items()]
        lines += ["", "| Varian Corpus | Top-1 judul |", "|---|---|",
                  f"| sistem: teks word 1–2 + judul char 3–5 | {pct(result['factual']['all']['top1'])} |"]
        lines += [f"| {row['variant']} | {pct(row['top1'])} |" for row in result["corpus_ablation"]]
    confusions = result["by_language"]["all"]["retrieval"]["confusions"]
    if confusions:
        lines += ["", "## Kesalahan terbanyak (benar → terpilih)", ""]
        lines += [f"- `{g}` → `{p}` ×{c}" for g, p, c in confusions]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tune", action="store_true", help="tuning di Dev Set dan simpan data/params.json")
    parser.add_argument("--tune-router", action="store_true",
                        help="hanya tuning corpus_threshold (setelah Corpus dibangun); bagian kb tidak diubah")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()

    if args.tune_router:
        params_path = DATA / "params.json"
        params = json.loads(params_path.read_text(encoding="utf-8"))
        vito = Vito.load(DATA, wiki=None)
        factual = _factual_items("dev")
        dev_items = [i for i in _read("test_set.json") if i["split"] == "dev"]
        params["router"] = asdict(tune_router(vito, dev_items + factual, factual))
        params_path.write_text(json.dumps(params, indent=1), encoding="utf-8")
        print(f"router -> data/params.json: {params['router']}")
        return

    kb, norm = _read("knowledge_base.json"), _read("normalization.json")
    if args.tune:
        started = time.time()
        dev_items = [i for i in _read("test_set.json") if i["split"] == "dev"]
        dev_dialogs = [d for d in _read("dialog_test_set.json") if d["split"] == "dev"]
        config = tune(kb, norm, dev_items, dev_dialogs)
        params_path = DATA / "params.json"
        params = json.loads(params_path.read_text(encoding="utf-8")) if params_path.exists() else {}
        params = {"kb": asdict(config), "router": params.get("router", {})}
        params_path.write_text(json.dumps(params, indent=1), encoding="utf-8")
        vito = Vito.load(DATA, wiki=None)
        factual = _factual_items("dev")
        router = tune_router(vito, dev_items + factual, factual)
        params["router"] = asdict(router)
        params_path.write_text(json.dumps(params, indent=1), encoding="utf-8")
        print(f"tuned in {time.time() - started:.0f}s -> data/params.json: {json.dumps(params)}")
        return

    vito = Vito.load(DATA, wiki=None)
    bot = vito.bot
    result = evaluate_split(bot, kb, norm, args.split, vito)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"results_{args.split}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    markdown = to_markdown(result)
    (REPORTS / f"results_{args.split}.md").write_text(markdown, encoding="utf-8")
    print(markdown.encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
