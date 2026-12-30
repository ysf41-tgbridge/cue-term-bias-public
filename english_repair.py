#!/usr/bin/env python3
"""A curated English-to-English repair table, validated against the lexicon, applied by exact token.

Each entry says what the engine wrote and what the lecturer said. An entry is applied only when its
target is a lexicon term (TA2 + FMA), so the table can never write English the lexicon does not hold.
Matching is case-insensitive and word-bounded; nothing else in the text is touched.
"""
from __future__ import annotations

import json
import pathlib
import re

import lexicon_gate as lg

HERE = pathlib.Path(__file__).resolve().parent


def load_lexicon_with_fma() -> dict[str, dict]:
    lex = lg.load_lexicon()
    fma = HERE / "data" / "lexicon_fma.tsv"
    if fma.exists():
        for line in fma.read_text(encoding="utf-8").splitlines()[1:]:
            t = line.split("\t")[0].strip()
            if not t:
                continue
            if t not in lex:
                lex[t] = {"term": t, "how": "fma"}
            # every content word of an FMA term is English anatomy vocabulary too (penile, from
            # "penile fascia"), which TA2's own rows do not always carry
            for w in t.split():
                if len(w) >= 3 and w not in lex:
                    lex[w] = {"term": w, "how": "fma:word"}
    return lex


def load_table(path=None) -> tuple[list[dict], list[dict]]:
    path = pathlib.Path(path) if path else HERE / "english_repairs.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    lex = load_lexicon_with_fma()
    kept, dropped = [], []
    for r in data.get("repairs", []):
        display = r.get("term", "").strip()
        target = lg.en_norm(display)
        ok, why = lg.english_in_lexicon(target, lex)
        (kept if ok else dropped).append({**r, "term": target, "display": display,
                                         "why_dropped": "" if ok else why})
    return kept, dropped


def repair(text: str, table: list[dict]) -> tuple[str, list[dict]]:
    log = []
    out = text
    for r in sorted(table, key=lambda x: -len(x["heard"])):
        pat = re.compile(r"(?<![A-Za-z])" + re.escape(r["heard"]) + r"(?![A-Za-z])", re.I)
        hits = pat.findall(out)
        if hits:
            out = pat.sub(r.get("display") or r["term"], out)
            log.append({"heard": r["heard"], "term": r["term"], "count": len(hits)})
    return out, log
