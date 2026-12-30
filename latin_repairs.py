#!/usr/bin/env python3
"""Repair garbled English phrases in place, from a data file, word for word.

The engine and the layer both leave English-looking garble that is not the canonical phrase
("ejaculate duct" for ejaculatory duct, "vas difference" for vas deferens). The Arabic side carries
no evidence that can separate them: the lecturer's "ejaculatory" came back truncated as
الإيجاكيلات, so "ejaculate" matches that more exactly than "ejaculatory" does, which is why a
phonetic rule picks the wrong word (measured: EXPERIENCE.md, canonical preference).

So the answer is lexical and explicit. The table lives in latin_repairs.json beside this file, so an
entry can be added without touching any logic. The rule is additive: a word-boundary phrase match is
rewritten to its canonical form, the first letter's case is preserved, and nothing else is touched.
"""
from __future__ import annotations

import json
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
TABLE = HERE / "latin_repairs.json"


def load(path: pathlib.Path = TABLE) -> dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in data.get("repairs", {}).items()}


def _patterns(repairs: dict[str, str]):
    return [(re.compile(r"\b" + re.escape(bad) + r"\b", re.IGNORECASE), bad, good)
            for bad, good in sorted(repairs.items(), key=lambda kv: -len(kv[0]))]


def fix_text(text: str, repairs: dict[str, str] | None = None) -> tuple[str, list[dict]]:
    repairs = load() if repairs is None else repairs
    out, log = text, []
    for pat, bad, good in _patterns(repairs):
        def repl(m, good=good):
            word = m.group()
            if word.isupper():
                fixed = good.upper()
            elif word[:1].isupper():
                fixed = good[:1].upper() + good[1:]
            else:
                fixed = good
            log.append({"from": word, "to": fixed})
            return fixed
        out = pat.sub(repl, out)
    return out, log


def fix_pairs(pairs: list[dict], repairs: dict[str, str] | None = None
              ) -> tuple[list[dict], list[dict]]:
    repairs = load() if repairs is None else repairs
    out, log = [], []
    for p in pairs:
        fixed, hits = fix_text(str(p.get("english", "")), repairs)
        if hits:
            log.extend({**h, "arabic": p.get("arabic")} for h in hits)
            out.append({**p, "english": fixed})
        else:
            out.append(p)
    return out, log
