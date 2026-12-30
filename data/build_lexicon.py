#!/usr/bin/env python3
"""Build the English anatomy lexicon from TA2 (Terminologia Anatomica 2, 2019).

Source file: data/TA2.csv, from github.com/Z-Anatomy/Models-of-human-anatomy (master), semicolon
separated, columns TA2ID;English;Latin;Francais;Espanol;Portugues;Italiano;Parsi.
Licence and provenance: data/SOURCES.md.

Rules (deterministic, no model):
  * keep the English column only;
  * drop a trailing parenthetical qualifier ("(part of muscular system)", "(muscular system)");
  * lowercase, unify hyphens to spaces, collapse whitespace, strip punctuation;
  * keep the term itself, its singular form, its plural form, and (for multiword terms of 2-3
    words) the head noun, which is how the lecturer often says it ("bladder" for "urinary bladder");
  * record every term's TA2 id and the rule that produced it.

Writes data/lexicon_ta2.tsv: term, ta2_id, how
"""
from __future__ import annotations

import csv
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
PAREN = re.compile(r"\s*\([^)]*\)")
BAD = re.compile(r"[^a-z\- ]")


def clean(en: str) -> str:
    t = PAREN.sub("", en).strip().lower()
    t = t.replace("-", " ")
    t = BAD.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def variants(term: str):
    out = [(term, "term")]
    words = term.split()
    if len(words) > 1:
        out.append((words[-1], "head"))
        for w in words:
            out.append((w, "word"))
    for form, how in list(out):
        if form.endswith("ies") and len(form) > 4:
            out.append((form[:-3] + "y", how + ":sing"))
        elif form.endswith("es") and len(form) > 4:
            out.append((form[:-2], how + ":sing"))
        elif form.endswith("s") and not form.endswith("ss") and len(form) > 3:
            out.append((form[:-1], how + ":sing"))
        else:
            out.append((form + "s", how + ":plur"))
    return out


def main() -> int:
    rows = []
    with open(HERE / "TA2.csv", encoding="utf-8-sig", newline="") as f:
        for line in f:
            line = line.strip().strip('"')
            parts = line.split(";")
            if len(parts) < 2 or not parts[0].strip().isdigit():
                continue
            en = clean(parts[1])
            if not en or len(en) < 2:
                continue
            for form, how in variants(en):
                if len(form) >= 2 and " " not in form or len(form) >= 2:
                    rows.append((form, parts[0].strip(), how))
    seen, out = set(), []
    for form, tid, how in rows:
        if (form, tid) in seen:
            continue
        seen.add((form, tid))
        out.append((form, tid, how))
    with open(HERE / "lexicon_ta2.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["term", "ta2_id", "how"])
        w.writerows(sorted(out))
    terms = {t for t, _, _ in out}
    print(f"rows={len(out)} distinct_terms={len(terms)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
