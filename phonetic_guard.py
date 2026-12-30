#!/usr/bin/env python3
"""Phonetic guard for term-layer substitutions.

A substitution may replace an Arabic-script span only when the proposed English sounds like what
was written. Additive by design: it can drop a substitution, never add or rewrite one, and it never
touches a pair whose Arabic side is already Latin (those are English-to-English repairs).

Rule, on the concatenated Arabic skeleton of each side (translit.ar_skeleton of the Arabic, and of
the English passed through translit.en_to_ar):

  exact skeletons                  accept
  either side under 4 consonants    reject  (too short to be evidence of anything)
  length ratio under 0.6            reject  (a one-word rendering cannot become three words)
  4 consonants                      accept only within one edit
  5 or more                          accept within round(0.25 * the longer side) edits

ALLOWED holds renderings the map cannot reproduce but that are right: Egyptian Arabic says قسطرة
for catheter, while the letter map gives كثتر.
"""
from __future__ import annotations

import re

import translit

WORD = re.compile(r"[A-Za-z\u0621-\u064A\-]+")
ARABIC = re.compile(r"[\u0621-\u064A]")

ALLOWED = {("القسطرة", "catheter")}


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def skeleton_ar(arabic: str) -> str:
    return "".join(translit.ar_skeleton(w) for w in WORD.findall(arabic))


def skeleton_en(english: str) -> str:
    return "".join(translit.ar_skeleton(translit.en_to_ar(w)) for w in WORD.findall(english))


def judge(arabic: str, english: str) -> tuple[bool, str]:
    if not ARABIC.search(arabic):
        return True, "latin pair"
    if (arabic.strip(), english.strip()) in ALLOWED:
        return True, "allowlist"
    a, e = skeleton_ar(arabic), skeleton_en(english)
    if not a or not e:
        return False, "empty"
    if a == e:
        return True, "exact"
    if min(len(a), len(e)) < 4:
        return False, f"short {a}|{e}"
    if min(len(a), len(e)) < 0.6 * max(len(a), len(e)):
        return False, f"length {a}|{e}"
    d = edit_distance(a, e)
    limit = 1 if max(len(a), len(e)) == 4 else max(1, round(0.25 * max(len(a), len(e))))
    return d <= limit, f"{a}|{e} d={d} lim={limit}"


def accept(arabic: str, english: str) -> bool:
    return judge(arabic, english)[0]


def filter_pairs(pairs: list[dict], exempt: set[tuple[str, str]] | None = None
                 ) -> tuple[list[dict], list[dict]]:
    """Keep the pairs that pass, and return the ones dropped with the reason."""
    exempt = exempt or set()
    kept, dropped = [], []
    for p in pairs:
        ar, en = str(p.get("arabic", "")), str(p.get("english", ""))
        if (ar.strip(), en.strip()) in exempt:
            kept.append(p)
            continue
        ok, why = judge(ar, en)
        if ok:
            kept.append(p)
        else:
            dropped.append({**p, "why": why})
    return kept, dropped
