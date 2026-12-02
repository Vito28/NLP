"""Bangun Knowledge Base: Intent inti (manual) + Intent Family (template × entitas).

    python kb_build.py        → menulis data/knowledge_base.json, exit 1 jika ada error validasi
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

LANGS = ("en", "id")
FIELDS = ("patterns", "responses", "acknowledgments", "follow_up")
DATA = Path(__file__).resolve().parent / "data"


def _read(path) -> dict | list:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def expand_family(family: dict) -> list[dict]:
    """Satu Intent Family → satu Intent per entitas (Task 6)."""
    return []


def build_kb(core_path, families_path=None) -> dict:
    core = _read(core_path)
    intents = list(core["intents"])
    if families_path:
        for family in _read(families_path):
            intents += expand_family(family)
    return {"fallback": core["fallback"], "intents": intents}


def _surface(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()


def validate_kb(kb: dict) -> list[str]:
    """Daftar masalah di Knowledge Base; list kosong berarti valid."""
    errors = []
    seen_ids, seen_names = set(), set()
    context_sets = {i.get("context_set") for i in kb["intents"]} - {None}
    owners = defaultdict(list)

    for lang in LANGS:
        if not kb.get("fallback", {}).get(lang):
            errors.append(f"fallback: missing fallback.{lang}")

    for intent in kb["intents"]:
        name = intent.get("intent", "?")
        if intent.get("id") in seen_ids:
            errors.append(f"{name}: duplicate id {intent.get('id')}")
        if name in seen_names:
            errors.append(f"{name}: duplicate intent name")
        seen_ids.add(intent.get("id"))
        seen_names.add(name)

        for key in ("patterns", "responses"):
            for lang in LANGS:
                if not intent.get(key, {}).get(lang):
                    errors.append(f"{name}: missing {key}.{lang}")

        required = intent.get("context_required")
        if required and required not in context_sets:
            errors.append(f"{name}: unknown context {required!r}")

        for lang in LANGS:
            for pattern in intent.get("patterns", {}).get(lang, []):
                owners[(lang, _surface(pattern))].append((name, required))

    for (lang, pattern), group in owners.items():
        names = {n for n, _ in group}
        contexts = [c for _, c in group]
        distinct_contexts = None not in contexts and len(set(contexts)) == len(contexts)
        if len(names) > 1 and not distinct_contexts:
            errors.append(f"shared pattern {lang} {pattern!r}: {sorted(names)}")
    return errors


def main() -> int:
    kb = build_kb(DATA / "core_intents.json", DATA / "families.json" if (DATA / "families.json").exists() else None)
    errors = validate_kb(kb)
    for error in errors:
        print("ERROR", error)
    if errors:
        return 1
    (DATA / "knowledge_base.json").write_text(json.dumps(kb, ensure_ascii=False, indent=1), encoding="utf-8")
    counts = {lang: sum(len(i["patterns"][lang]) for i in kb["intents"]) for lang in LANGS}
    families = len({i.get("family") for i in kb["intents"]} - {None})
    print(f"{len(kb['intents'])} intents ({families} families) | patterns: en={counts['en']} id={counts['id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
