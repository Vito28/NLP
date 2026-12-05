"""Lexical Query: pertanyaan tentang arti atau relasi sebuah kata, dijawab dari Lexicon Graph.

    parse_lexical_query("btw artinya apa?", "id")           → ("meaning", "btw")
    answer_lexical(lexicon, "meaning", "btw", "id")          → ('"Btw" itu singkatan dari "by the way", …', "seed")

Relasi: meaning | synonym | antonym | hyponym (contoh jenis) | meronym (bagian) | hypernym (termasuk apa)
| what_is ("apa itu X": hanya dijawab bila X slang/singkatan; kata biasa diserahkan ke Corpus, spec Q29).
"""
from __future__ import annotations

import re

from lexicon import LexiconGraph

_W = r"(?P<w>[a-z0-9'\- ]+?)"
_TAIL_ID = r"(?: itu)?(?: apa(?: saja| aja| sih)?)?(?: ya)?"
PATTERNS: dict[str, list[tuple[str, str]]] = {
    "id": [
        ("meaning", rf"^(?:apa )?arti(?:nya)?(?: kata| dari)? {_W}{_TAIL_ID}$"),
        ("meaning", rf"^{_W} (?:itu )?artinya(?: apa)?(?: sih)?$"),
        ("meaning", rf"^maksud(?:nya)?(?: kata| dari)? {_W}{_TAIL_ID}$"),
        ("meaning", rf"^{_W} itu maksudnya apa$"),
        ("synonym", rf"^(?:apa )?(?:sinonim|persamaan kata)(?: dari| kata)? {_W}{_TAIL_ID}$"),
        ("antonym", rf"^(?:apa )?(?:lawan kata|antonim|kebalikan)(?: dari| kata)? {_W}{_TAIL_ID}$"),
        ("hyponym", rf"^(?:apa saja )?(?:contoh )?jenis(?: jenis|-jenis)?(?: dari)? {_W}{_TAIL_ID}$"),
        ("meronym", rf"^(?:apa saja )?bagian(?: bagian|-bagian)?(?: dari)? {_W}{_TAIL_ID}$"),
        ("hypernym", rf"^{_W} (?:termasuk|tergolong)(?: jenis| golongan)?(?: apa)?$"),
        ("what_is", rf"^{_W} itu apa(?: sih| ya)?$"),
        ("what_is", rf"^apa(?:an)? itu {_W}$"),
    ],
    "en": [
        ("meaning", rf"^what does {_W} mean$"),
        ("meaning", rf"^(?:what is )?(?:the )?meaning of {_W}$"),
        ("meaning", rf"^{_W} meaning$"),
        ("synonym", rf"^(?:what (?:are|is) )?(?:some |a |the )?(?:synonyms?|another word)(?: of| for)? {_W}$"),
        ("antonym", rf"^(?:what is )?(?:the )?(?:antonyms?|opposite)(?: of| for)? {_W}$"),
        ("hyponym", rf"^(?:what are )?(?:some )?(?:types|kinds|examples)(?: of)? {_W}$"),
        ("meronym", rf"^(?:what are )?(?:the )?parts of (?:a |an |the )?{_W}$"),
        ("hypernym", rf"^what (?:is|are) (?:a |an )?{_W} a (?:type|kind) of$"),
        ("what_is", rf"^what is {_W}$"),
    ],
}
FOLLOW_UP = {"id": rf"^(?:kalau|kalo|klo|terus|trus|lalu|kl) {_W}$",
             "en": rf"^(?:what about|how about|and) {_W}$"}
MAX_WORDS = 3


def _clean(text: str) -> str:
    text = text.lower().replace("’", "'").replace("“", "").replace("”", "").replace('"', "")
    text = re.sub(r"[^a-z0-9'\- ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _word(match: re.Match) -> str | None:
    word = re.sub(r"^(?:a|an|the|kata) ", "", match.group("w").strip(" -'"))
    return word if word and len(word.split()) <= MAX_WORDS else None


def parse_lexical_query(text: str, lang: str, last_relation: str | None = None) -> tuple[str, str] | None:
    """(relation, word) bila `text` adalah Lexical Query, selain itu None."""
    cleaned = _clean(text)
    for relation, pattern in PATTERNS.get(lang, []):
        match = re.match(pattern, cleaned)
        if match and (word := _word(match)):
            return relation, word
    if last_relation:
        match = re.match(FOLLOW_UP.get(lang, "$^"), cleaned)
        if match and (word := _word(match)):
            return last_relation, word
    return None


def _join(words: list[str], lang: str) -> str:
    if len(words) == 1:
        return words[0]
    conjunction = " dan " if lang == "id" else " and "
    return ", ".join(words[:-1]) + ("," if lang == "en" and len(words) > 2 else "") + conjunction + words[-1]


def _capitalize(word: str) -> str:
    return word[:1].upper() + word[1:]


def _slang_meaning(entry: dict, word: str, lang: str) -> str:
    W, expansion = _capitalize(word), entry.get("expansion")
    meaning, example = entry.get(f"meaning_{lang}"), entry.get("example")
    if lang == "id":
        head = (f'"{W}" itu singkatan dari "{expansion}"' if entry["register"] == "singkatan"
                else f'"{W}" itu bahasa gaul untuk "{expansion}"') if expansion else f'"{W}"'
        text = head + (f", artinya {meaning}" if meaning else "") + " 😊"
        return text + (f' Contoh: "{example}"' if example else "")
    head = (f'"{W}" is short for "{expansion}"' if entry["register"] == "singkatan"
            else f'"{W}" is slang for "{expansion}"') if expansion else f'"{W}"'
    text = head + (f", meaning {meaning}" if meaning else "") + " 😊"
    return text + (f' Example: "{example}"' if example else "")


RELATION_TEMPLATES = {
    "id": {"synonym": 'Sinonim "{word}" antara lain {list} 😊', "antonym": 'Lawan kata "{word}" adalah {list}.',
           "hyponym": "Beberapa jenis {word}: {list}.", "meronym": "{Word} punya bagian seperti {list}.",
           "hypernym": "{Word} termasuk {list}."},
    "en": {"synonym": 'Some synonyms for "{word}": {list} 😊', "antonym": 'The opposite of "{word}" is {list}.',
           "hyponym": "Some kinds of {word}: {list}.", "meronym": "A {word} has parts like {list}.",
           "hypernym": "A {word} is a kind of {list}."},
}


def answer_lexical(lexicon: LexiconGraph, relation: str, word: str, lang: str) -> tuple[str, str] | None:
    """(teks Reply, sumber "seed"|"kbbi"|"wordnet"), atau None bila Lexicon Graph tidak tahu."""
    if relation in ("meaning", "what_is"):
        for form_lang in (lang, "en" if lang == "id" else "id"):     # "lowkey artinya apa?" → form Inggris
            entry = lexicon.form(word, form_lang)
            if entry and entry["register"] in ("slang", "singkatan") and (entry["expansion"] or entry[f"meaning_{lang}"]):
                return _slang_meaning(entry, word, lang), "seed"
        if relation == "what_is":
            return None
        found = lexicon.definition(word, lang)
        if not found:
            return None
        definition, source = found
        definition = definition.rstrip(". ")
        text = f'"{_capitalize(word)}" artinya {definition}.' if lang == "id" else f'"{_capitalize(word)}" means {definition}.'
        return text, source
    words = lexicon.related_words(word, lang, relation)
    if not words:
        return None
    template = RELATION_TEMPLATES[lang][relation]
    return template.format(word=word, Word=_capitalize(word), list=_join(words, lang)), "wordnet"
