"""Everyday Chatbot — NLP + Information Retrieval, tanpa model pretrained.

Alur satu Query:

    clean → tokenize → normalize (slang, typo, synonym) → filter stopword → stem
          → TF-IDF word (unigram + bigram) + char n-gram 3–5 → cosine leksikal ke setiap Pattern
          → Concept (Lexicon Graph, + negasi via antonim, + ekspansi) → cosine semantik
          → skor per Intent (+ classifier buatan sendiri, + boost Context)
          → Reply = Response + Acknowledgment + Follow-up   (atau Fallback Response)

Interface publik:
    Chatbot(kb, normalization, config).reply(query, session) -> Turn
    Chatbot.load(data_dir)                 membaca data/*.json (+ params.json hasil tuning)
    Chatbot.preprocess(text, lang)         hasil tiap tahap pipeline, untuk notebook/debug
"""
from __future__ import annotations

import copy
import dataclasses
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from lexicon import LexiconGraph

LANGS = ("en", "id")
TOP_K = 5
# Parameter yang bisa diubah tanpa training ulang (dipakai saat tuning).
SCORING_PARAMS = {"matcher", "alpha", "threshold", "context_boost", "use_context", "context_lifespan",
                  "char_weight", "semantic_weight"}
MAX_PHRASE = 4              # frasa terpanjang yang dicari di Lexicon Graph


# ======================================================================= config & state

@dataclass(frozen=True)
class Config:
    """Semua pilihan pipeline & skoring. Hasil tuning disimpan di data/params.json."""
    representation: str = "tfidf"     # "binary" | "count" | "tfidf" (binary/count hanya untuk ablation)
    ngram_max: int = 2                # 1 = unigram, 2 = unigram + bigram kata
    use_stemming: bool = True
    use_stopwords: bool = True
    use_normalization: bool = True    # slang + typo + synonym
    matcher: str = "hybrid"           # "ir" (cosine) | "lr" | "nb" (classifier) | "hybrid"
    classifier: str = "lr"            # classifier yang dipakai matcher "hybrid": "lr" | "nb"
    alpha: float = 0.6                # bobot cosine pada hybrid
    threshold: float = 0.35           # di bawah ini → Fallback Response
    context_boost: float = 0.15
    use_context: bool = True
    context_lifespan: int = 2
    char_weight: float = 0.5          # porsi cosine char n-gram 3–5 dalam skor leksikal
    semantic_weight: float = 0.3      # porsi cosine Concept dalam skor cosine
    use_semantic: bool = True

    def __post_init__(self):
        allowed = {"representation": ("binary", "count", "tfidf"),
                   "matcher": ("ir", "lr", "nb", "hybrid"),
                   "classifier": ("lr", "nb")}
        for name, options in allowed.items():
            if getattr(self, name) not in options:
                raise ValueError(f"Config.{name} must be one of {options}, got {getattr(self, name)!r}")

    @property
    def classifier_used(self) -> str | None:
        """Classifier yang perlu dilatih untuk konfigurasi ini (None untuk IR murni)."""
        return {"ir": None, "lr": "lr", "nb": "nb", "hybrid": self.classifier}[self.matcher]


@dataclass
class Session:
    """Context aktif satu pengguna: nama Context → sisa giliran."""
    contexts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"contexts": dict(self.contexts)}

    @classmethod
    def from_dict(cls, data: dict | None) -> "Session":
        return cls(dict((data or {}).get("contexts", {})))


@dataclass
class Turn:
    """Hasil satu giliran. intent None berarti Fallback Response."""
    text: str
    intent: str | None
    lang: str
    score: float
    ranking: list[tuple[str, float]]
    breakdown: dict[str, float] = field(default_factory=lambda: {"lexical": 0.0, "semantic": 0.0, "classifier": 0.0})


# ======================================================================= text utilities

def levenshtein(a: str, b: str) -> int:
    """Levenshtein distance: jumlah minimum sisip/hapus/ganti karakter dari a ke b.

    Ditambah tukar dua huruf bersebelahan sebagai 1 langkah (varian Damerau/OSA),
    karena itu typo ketik paling umum: "tahnk" → "thank" = 1.
    """
    rows = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        rows[i][0] = i
    for j in range(len(b) + 1):
        rows[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            rows[i][j] = min(rows[i - 1][j] + 1,          # hapus
                             rows[i][j - 1] + 1,          # sisip
                             rows[i - 1][j - 1] + cost)   # ganti
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                rows[i][j] = min(rows[i][j], rows[i - 2][j - 2] + 1)  # tukar
    return rows[-1][-1]


def char_ngrams(word: str, n: int = 3) -> set[str]:
    padded = f"#{word}#"
    return {padded[i:i + n] for i in range(len(padded) - n + 1)}


def _language_votes(tokens: list[str], markers: dict[str, set[str]]) -> dict[str, int]:
    return {lang: sum(t in markers[lang] for t in tokens) for lang in LANGS}


def detect_language(tokens: list[str], markers: dict[str, set[str]]) -> str:
    """Bahasa dengan kata penanda terbanyak; seri atau kosong → "en"."""
    votes = _language_votes(tokens, markers)
    return "id" if votes["id"] > votes["en"] else "en"


class TypoCorrector:
    """Koreksi typo: kandidat dicari lewat character trigram, dipilih dengan Levenshtein."""

    def __init__(self, vocabulary: set[str]):
        self.vocabulary = vocabulary
        self._by_ngram: dict[str, set[str]] = defaultdict(set)
        for word in vocabulary:
            for gram in char_ngrams(word):
                self._by_ngram[gram].add(word)

    def correct(self, token: str) -> str:
        if token in self.vocabulary or len(token) < 4 or not token.isalpha():
            return token
        max_distance = 1 if len(token) <= 4 else 2
        grams = char_ngrams(token)
        shared = Counter(w for g in grams for w in self._by_ngram.get(g, ()))
        best, best_key = token, None
        for word, overlap in shared.items():
            if abs(len(word) - len(token)) > max_distance:
                continue
            distance = levenshtein(token, word)
            key = (distance, -overlap, word)
            if distance <= max_distance and (best_key is None or key < best_key):
                best, best_key = word, key
        return best


# ======================================================================= retrieval index

@dataclass
class _LanguageIndex:
    """Matriks BoW semua Pattern satu bahasa. Baris diurutkan per Intent."""
    intents: list[str]            # nama Intent, urutan sama dengan `starts`
    vectorizer: object            # TF-IDF word n-gram
    patterns: object              # sparse matrix (jumlah Pattern × vocabulary)
    char_vectorizer: object       # TF-IDF char_wb 3–5
    char_patterns: object
    concept_vectorizer: object    # DictVectorizer atas bobot Concept
    concept_patterns: object
    starts: np.ndarray            # baris pertama milik setiap Intent
    classifier: object | None     # model klasik yang dilatih dari Pattern (None untuk IR murni)


def _make_vectorizer(representation: str):
    identity = lambda features: features      # fitur sudah dihasilkan pipeline kita sendiri
    if representation == "tfidf":
        return TfidfVectorizer(analyzer=identity)
    return CountVectorizer(analyzer=identity, binary=representation == "binary")


def _train_classifier(kind: str, matrix, labels: list[int]):
    """Latih classifier dari Pattern KB sendiri — tidak ada bobot pretrained."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB

    model = LogisticRegression(max_iter=2000, C=10) if kind == "lr" else MultinomialNB(alpha=0.1)
    return model.fit(matrix, labels)


# ======================================================================= the chatbot

class Chatbot:
    signal_cache_limit = 5_000    # skor mentah per (bahasa, Query); dikosongkan saat penuh
    def __init__(self, kb: dict, normalization: dict, config: Config = Config(), lexicon: LexiconGraph | None = None):
        self.config = config
        self.kb = kb
        self.lexicon = lexicon if lexicon is not None else LexiconGraph.default()
        self._slang = {lang: self.lexicon.slang_table(lang) for lang in LANGS}
        synonym_tables = {lang: self.lexicon.synonym_table(lang) for lang in LANGS}
        self._stopwords = {lang: set(normalization["stopwords"][lang]) for lang in LANGS}
        self._emoji = normalization["emoji"]
        self._function_words = {lang: set(normalization.get("function_words", {}).get(lang, [])) for lang in LANGS}
        self._markers = {lang: set(normalization["lang_markers"][lang]) | set(self._slang[lang]) for lang in LANGS}
        self._stem_word = _make_stemmers()

        # Vocabulary untuk koreksi typo: semua kata Pattern + kamus normalisasi, per bahasa.
        self._synonyms: dict[str, dict[tuple, tuple]] = {lang: {} for lang in LANGS}
        self._typo: dict[str, TypoCorrector] = {}
        for lang in LANGS:
            vocab = set()
            for intent in kb["intents"]:
                for pattern in intent["patterns"].get(lang, []):
                    vocab.update(self._expand_slang(self._tokenize(self._clean(pattern)), lang))
            for canonical, variants in synonym_tables[lang].items():
                for phrase in [canonical, *variants]:
                    vocab.update(self._expand_slang(phrase.split(), lang))
            for value in self._slang[lang].values():
                vocab.update(value.split())
            self._typo[lang] = TypoCorrector(vocab)
            self._synonyms[lang] = self._build_synonyms(synonym_tables[lang], lang)
        self._negations = {lang: self.lexicon.negations(lang) for lang in LANGS}
        self._known_words: set[str] = set()   # kata nyata di luar KB (judul Corpus); tidak dikoreksi typo

        # "Training": bangun index BoW per bahasa dari Pattern Knowledge Base.
        self._intents = {intent["intent"]: intent for intent in kb["intents"]}
        self._index = {lang: self._build_index(lang) for lang in LANGS}
        self._signal_cache: dict[tuple[str, str], tuple] = {}   # (lang, query) → skor mentah

    def with_params(self, **changes) -> "Chatbot":
        """Salinan bot dengan parameter skoring lain; index & classifier hasil training dipakai bersama."""
        unknown = set(changes) - SCORING_PARAMS
        if unknown:
            raise ValueError(f"{sorted(unknown)} need retraining; build a new Chatbot instead")
        config = dataclasses.replace(self.config, **changes)
        if config.classifier_used not in (None, self.config.classifier_used):
            raise ValueError(f"classifier {config.classifier_used!r} was not trained for this bot")
        clone = copy.copy(self)
        clone.config = config
        return clone

    @classmethod
    def load(cls, data_dir: str | Path = "data", config: Config | None = None) -> "Chatbot":
        data_dir = Path(data_dir)
        read = lambda name: json.loads((data_dir / name).read_text(encoding="utf-8"))
        if config is None:
            params = data_dir / "params.json"
            config = Config(**read("params.json").get("kb", read("params.json"))) if params.exists() else Config()
        return cls(read("knowledge_base.json"), read("normalization.json"), config)

    # ------------------------------------------------------------------- reply

    def reply(self, query: str, session: Session | None = None, rng: random.Random | None = None, *,
              register: str = "formal", slots: dict[str, str] | None = None) -> Turn:
        """Jawab satu Query.

        `session` diperbarui di tempat (Context yang aktif/kedaluwarsa); tanpa session tidak ada Context.
        `rng=None` → varian pertama Response/Acknowledgment/Follow-up (deterministik, untuk evaluasi).
        `register="santai"` memakai `responses_casual` bila Intent punya; `slots` mengisi placeholder seperti
        `{user_name}` (opsi Response yang slotnya tidak tersedia dilewati).
        """
        session = session if session is not None else Session()
        active = session.contexts if self.config.use_context else {}
        lang, scored = self._rank(query, active)
        ranking = [(name, score) for name, score, _ in scored]
        best_intent, best_score, breakdown = scored[0] if scored else (None, 0.0, Turn.__dataclass_fields__["breakdown"].default_factory())

        if best_intent is None or best_score < self.config.threshold:
            self._advance_contexts(session, None)
            return Turn(self._pick(self.kb["fallback"][lang], rng), None, lang, best_score, ranking, breakdown)
        intent = self._intents[best_intent]
        self._advance_contexts(session, intent)
        text = self._compose(intent, lang, rng, register, slots or {})
        return Turn(text, best_intent, lang, best_score, ranking, breakdown)

    def tokens(self, text: str) -> list[str]:
        """Token Query setelah dibersihkan (huruf kecil, emoji sapaan → token), sebelum normalisasi."""
        return self._tokenize(self._clean(text))

    def fallback_text(self, lang: str, rng: random.Random | None = None) -> str:
        return self._pick(self.kb["fallback"][lang], rng)

    def unknown_words(self, text: str, lang: str) -> list[str]:
        """Kata isi Query (setelah normalisasi, stopword, stemming) yang tidak ada di fitur Pattern KB."""
        known = self._index[lang].vectorizer.vocabulary_
        return [stem for stem in self.preprocess(text, lang)["stems"] if stem not in known]

    def vocabulary(self, lang: str) -> set[str]:
        """Kata yang muncul di Pattern Knowledge Base (setelah ekspansi slang)."""
        return self._typo[lang].vocabulary

    def intent_terms(self, intent: str, lang: str) -> set[str]:
        """Stem (unigram) yang muncul di Pattern satu Intent: topik yang memang dijawab Intent itu."""
        cache = self.__dict__.setdefault("_intent_terms", {})
        if (intent, lang) not in cache:
            index = self._index[lang]
            i = index.intents.index(intent)
            end = index.starts[i + 1] if i + 1 < len(index.starts) else index.patterns.shape[0]
            columns = set(index.patterns[index.starts[i]:end].nonzero()[1])
            cache[intent, lang] = {term for term, column in index.vectorizer.vocabulary_.items()
                                   if column in columns and " " not in term}
        return cache[intent, lang]

    def add_known_words(self, words) -> None:
        """Tambah kata nyata (mis. kata judul Corpus) yang tidak boleh diubah oleh koreksi typo."""
        self._known_words.update(w.lower() for w in words)

    def is_word(self, token: str, lang: str) -> bool:
        """Kata nyata menurut Lexicon Graph (bahasa `lang`) atau kata yang didaftarkan (semua bahasa); bentuk jamak EN dicek lewat bentuk tunggalnya."""
        forms = [token]
        if lang == "en" and token.endswith("s") and len(token) > 3:
            forms += [token[:-3] + "y"] if token.endswith("ies") else []
            forms += [token[:-2]] if token.endswith("es") else []
            forms.append(token[:-1])
        return any(f in self._known_words or self.lexicon.has_word(f, lang) for f in forms)

    def expand_slang(self, tokens: list[str], lang: str) -> list[str]:
        return self._expand_slang(tokens, lang)

    def respond(self, intent_name: str, lang: str, rng: random.Random | None = None,
                register: str = "formal", slots: dict[str, str] | None = None) -> str:
        """Reply sebuah Intent tanpa pencocokan (dipakai saat nama ditangkap dari jawaban satu kata)."""
        return self._compose(self._intents[intent_name], lang, rng, register, slots or {})

    def intent(self, name: str) -> dict:
        return self._intents[name]

    def _advance_contexts(self, session: Session, chosen: dict | None) -> None:
        """Satu giliran berlalu: Context berkurang, yang terjawab dihapus, Follow-up baru diaktifkan."""
        session.contexts = {name: left - 1 for name, left in session.contexts.items() if left > 1}
        if chosen is None:
            return
        session.contexts.pop(chosen.get("context_required"), None)
        if chosen.get("context_set"):
            session.contexts[chosen["context_set"]] = self.config.context_lifespan

    def _rank(self, query: str, contexts: dict[str, int]) -> tuple[str, list[tuple[str, float, dict]]]:
        """Pilih bahasa & urutkan Intent berdasarkan skor. Query campuran dicari di kedua index."""
        tokens = self._tokenize(self._clean(query))
        if not tokens:
            return "en", []
        votes = _language_votes(tokens, self._markers)
        detected = "id" if votes["id"] > votes["en"] else "en"
        mixed = (votes["en"] > 0) == (votes["id"] > 0)          # keduanya ada, atau keduanya nol
        candidates = [detected] + ([l for l in LANGS if l != detected] if mixed else [])

        best_lang, best_ranking = detected, []
        for lang in candidates:
            ranking = self._rank_in(lang, query, contexts)
            if ranking and (not best_ranking or ranking[0][1] > best_ranking[0][1]):
                best_lang, best_ranking = lang, ranking
        return best_lang, best_ranking

    def _rank_in(self, lang: str, query: str, contexts: dict[str, int]) -> list[tuple[str, float, dict]]:
        index = self._index[lang]
        key = (lang, query)
        signals = self._signal_cache.get(key)
        if signals is None:
            signals = self._signal_scores(index, self._vectors(index, self.preprocess(query, lang)))
            if len(self._signal_cache) >= self.signal_cache_limit:
                self._signal_cache.clear()
            self._signal_cache[key] = signals
        scores, lexical, semantic, probabilities = self._combine(*signals)
        if contexts:
            # Intent yang menjawab Follow-up yang sedang aktif mendapat tambahan skor.
            boosted = [self._intents[name].get("context_required") in contexts for name in index.intents]
            scores = scores + self.config.context_boost * np.array(boosted)
        order = np.argsort(-scores, kind="stable")[:TOP_K]
        classifier = probabilities if probabilities is not None else np.zeros(len(index.intents))
        return [(index.intents[i], float(scores[i]),
                 {"lexical": float(lexical[i]), "semantic": float(semantic[i]), "classifier": float(classifier[i])})
                for i in order]

    def _vectors(self, index: _LanguageIndex, steps: dict) -> tuple:
        return (index.vectorizer.transform([self._features(steps["stems"])]),
                index.char_vectorizer.transform([" ".join(steps["filtered"])]),
                index.concept_vectorizer.transform([steps["concepts"]]))

    @staticmethod
    def _signal_scores(index: _LanguageIndex, vectors: tuple) -> tuple:
        """(cosine word, cosine char, cosine Concept, probabilitas classifier) per Intent; tanpa fitur → nol."""
        word, char, concept = vectors
        zeros = np.zeros(len(index.intents))

        def per_intent(query_vector, matrix) -> np.ndarray:
            # Skor IR = cosine similarity tertinggi antara Query dan Pattern milik Intent itu.
            if query_vector.nnz == 0 or matrix.shape[1] == 0:
                return zeros
            similarities = np.clip(cosine_similarity(query_vector, matrix).ravel(), 0.0, 1.0)
            return np.maximum.reduceat(similarities, index.starts)

        cos_word, cos_char, cos_concept = (per_intent(word, index.patterns), per_intent(char, index.char_patterns),
                                           per_intent(concept, index.concept_patterns))
        probabilities = None
        if index.classifier is not None:
            probabilities = zeros if word.nnz == 0 else index.classifier.predict_proba(word)[0]
        return cos_word, cos_char, cos_concept, probabilities

    def _combine(self, cos_word, cos_char, cos_concept, probabilities) -> tuple:
        """(skor akhir, skor leksikal, skor semantik, probabilitas classifier) per Intent."""
        c = self.config
        if cos_word.max(initial=0) == 0:         # tak ada kata yang dikenal: char n-gram saja tidak cukup
            cos_char = np.zeros_like(cos_char)
        lexical = (1 - c.char_weight) * cos_word + c.char_weight * cos_char
        semantic = cos_concept if c.use_semantic else np.zeros_like(cos_concept)
        cosine = (1 - c.semantic_weight) * lexical + c.semantic_weight * semantic if c.use_semantic else lexical
        if c.matcher == "ir":
            return cosine, lexical, semantic, probabilities
        if c.matcher in ("lr", "nb"):
            return probabilities, lexical, semantic, probabilities
        return c.alpha * cosine + (1 - c.alpha) * probabilities, lexical, semantic, probabilities

    def _features(self, stems: list[str]) -> list[str]:
        """Unigram + n-gram kata berurutan (mis. "not good")."""
        features = list(stems)
        for n in range(2, self.config.ngram_max + 1):
            features += [" ".join(stems[i:i + n]) for i in range(len(stems) - n + 1)]
        return features

    def _build_index(self, lang: str) -> _LanguageIndex:
        intents, starts, documents, texts, concepts, labels = [], [], [], [], [], []
        for intent in self.kb["intents"]:
            patterns = intent["patterns"].get(lang, [])
            if not patterns:
                continue
            starts.append(len(documents))
            for pattern in patterns:
                steps = self.preprocess(pattern, lang)
                documents.append(self._features(steps["stems"]))
                texts.append(" ".join(steps["filtered"]))
                concepts.append(steps["concepts"])
            labels += [len(intents)] * len(patterns)
            intents.append(intent["intent"])
        vectorizer = _make_vectorizer(self.config.representation)
        matrix = vectorizer.fit_transform(documents)
        char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        char_matrix = char_vectorizer.fit_transform(texts)
        concept_vectorizer = DictVectorizer()
        concept_matrix = concept_vectorizer.fit_transform(concepts)
        kind = self.config.classifier_used
        classifier = _train_classifier(kind, matrix, labels) if kind else None
        return _LanguageIndex(intents, vectorizer, matrix, char_vectorizer, char_matrix,
                              concept_vectorizer, concept_matrix, np.array(starts), classifier)

    # ------------------------------------------------------------------- reply composition

    @staticmethod
    def _pick(options: list[str], rng: random.Random | None) -> str:
        return rng.choice(options) if rng else options[0]

    def _compose(self, intent: dict, lang: str, rng: random.Random | None,
                 register: str = "formal", slots: dict[str, str] | None = None) -> str:
        """Reply = Response + Acknowledgment (opsional) + Follow-up (opsional)."""
        slots = slots or {}
        responses = intent["responses"][lang]
        if register == "santai" and intent.get("responses_casual", {}).get(lang):
            responses = intent["responses_casual"][lang]
        parts = [self._fill(responses, slots),
                 self._fill(intent.get("acknowledgments", {}).get(lang) or [], slots),
                 self._fill(intent.get("follow_up", {}).get(lang) or [], slots)]
        return " ".join(self._pick(options, rng) for options in parts if options)

    @staticmethod
    def _fill(options: list[str], slots: dict[str, str]) -> list[str]:
        """Opsi yang semua slotnya terisi; bila ada, opsi tanpa slot diabaikan (jawaban personal lebih dulu)."""
        def needs(option: str) -> set[str]:
            return set(re.findall(r"{(\w+)}", option))

        with_slots = [o.format_map(slots) for o in options if needs(o) and needs(o) <= set(slots)]
        return with_slots or [o for o in options if not needs(o)]

    # ------------------------------------------------------------------- preprocessing

    def preprocess(self, text: str, lang: str | None = None) -> dict:
        """Jalankan pipeline NLP dan kembalikan hasil setiap tahap."""
        cleaned = self._clean(text)
        tokens = self._tokenize(cleaned)
        lang = lang or detect_language(tokens, self._markers)
        normalized = self._normalize(tokens, lang) if self.config.use_normalization else tokens
        filtered = [t for t in normalized if t not in self._stopwords[lang]] if self.config.use_stopwords else normalized
        stems = [self._stem_word(lang, t) for t in filtered] if self.config.use_stemming else filtered
        concepts = self._concepts(normalized, lang) if self.config.use_semantic else {}
        return {"cleaned": cleaned, "tokens": tokens, "normalized": normalized,
                "filtered": filtered, "stems": stems, "concepts": concepts, "lang": lang}

    def _concepts(self, words: list[str], lang: str) -> dict[str, float]:
        """Bobot Concept untuk kata isi: frasa terpanjang dulu, negasi → antonim, lalu ekspansi 1 lompatan."""
        skip = self._function_words[lang] | self._stopwords[lang]
        context = [w for w in words if w not in skip]
        vocabulary = self._typo[lang].vocabulary
        weights: dict[str, float] = {}
        negate, i = False, 0
        while i < len(words):
            if words[i] in self._negations[lang]:
                negate, i = True, i + 1
                continue
            found, size = [], 1
            for size in range(min(MAX_PHRASE, len(words) - i), 1, -1):
                found = self.lexicon.concepts(" ".join(words[i:i + size]), lang)
                if found:
                    break
            if not found:
                size = 1
                if words[i] not in skip and not words[i].isdigit():
                    found = self.lexicon.concepts(words[i], lang, context, vocabulary)
            opposites = [self.lexicon.antonym(c) for c in found] if negate else []
            if any(opposites):
                found = [o for o in opposites if o]          # "gak senang" → antonim saja, tanpa "senang"
            for concept in found:
                weights[concept] = 1.0
            if found:
                negate = False
            i += size
        return self.lexicon.expand(weights) if weights else {}

    def _clean(self, text: str) -> str:
        text = text.lower().replace("’", "'").replace("`", "'")
        for emoji, token in self._emoji.items():
            text = text.replace(emoji, f" {token} ")
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        text = re.sub(r"(.)\1{2,}", r"\1\1", text)          # "hiiiii" → "hii"
        text = re.sub(r"[^a-z0-9_' ]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _tokenize(cleaned: str) -> list[str]:
        return re.findall(r"[a-z0-9_]+(?:'[a-z]+)?", cleaned)

    def _expand_slang(self, tokens: list[str], lang: str) -> list[str]:
        out = []
        for token in tokens:
            out.extend(self._slang[lang].get(token, token).split())
        return out

    def _normalize(self, tokens: list[str], lang: str) -> list[str]:
        """Query Normalization: slang → huruf berulang → typo → Synonym Mapping."""
        slang, typo = self._slang[lang], self._typo[lang]
        words = []
        for token in tokens:
            if token not in slang and token not in typo.vocabulary:
                squashed = re.sub(r"(.)\1+", r"\1", token)  # "hii" → "hi" (dipakai hanya jika dikenal)
                if squashed in slang or squashed in typo.vocabulary:
                    token = squashed
                elif not self.is_word(token, lang):   # nama/kata nyata ("paris", "darah") bukan typo
                    token = typo.correct(token)
            words.extend(slang.get(token, token).split())
        return self._apply_synonyms(words, lang)

    def _build_synonyms(self, table: dict[str, list[str]], lang: str) -> dict[tuple, tuple]:
        mapping = {}
        for canonical, variants in table.items():
            target = tuple(self._expand_slang(canonical.split(), lang))
            for variant in variants:
                mapping[tuple(self._expand_slang(variant.split(), lang))] = target
        return mapping

    def _apply_synonyms(self, words: list[str], lang: str) -> list[str]:
        """Ganti frasa variasi dengan bentuk kanonik; frasa terpanjang dicocokkan lebih dulu."""
        mapping = self._synonyms[lang]
        longest = max((len(k) for k in mapping), default=0)
        out, i = [], 0
        while i < len(words):
            for size in range(min(longest, len(words) - i), 0, -1):
                phrase = tuple(words[i:i + size])
                if phrase in mapping:
                    out.extend(mapping[phrase])
                    i += size
                    break
            else:
                out.append(words[i])
                i += 1
        return out


def _make_stemmers():
    from nltk.stem.snowball import SnowballStemmer
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

    english = SnowballStemmer("english")
    indonesian = StemmerFactory().create_stemmer()
    dictionary = indonesian.dictionary if hasattr(indonesian, "dictionary") else indonesian.delegatedStemmer.dictionary
    dictionary.words = set(dictionary.words)      # Sastrawi menyimpan kamus sebagai list: `in` jadi O(n)

    @lru_cache(maxsize=200_000)
    def stem(lang: str, word: str) -> str:
        if word.startswith("emo_") or not word.isalpha():
            return word
        return english.stem(word) if lang == "en" else (indonesian.stem(word) or word)

    return stem
