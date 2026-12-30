#!/usr/bin/env python3
"""The dictionary arm: the canonical 155 propose the English, a skeleton matcher applies it, and
(in A3) one model call only judges the uncertain cases.

A2  exact skeleton match -> apply; one-edit skeleton match, single candidate -> apply; more than one
    candidate -> leave and record as ambiguous. No model at all.
A3  A2 plus one call that sees only the one-edit spans and the ambiguous spans, each with its
    candidate list, and may answer only with one of the candidates or "none".

Nothing here invents text: a span is replaced only by a canonical term from the list.
"""
from __future__ import annotations

import json
import re

import gemma_rerun as G
import translit

ARABIC = re.compile(r"[\u0621-\u064A]{2,}")
CANON = sorted(G.CANON_SET)
FLOOR = 3


def en_sk(term: str) -> str:
    return translit.ar_skeleton(translit.en_to_ar(term))


def index(canon=CANON) -> dict[str, list[str]]:
    idx: dict[str, list[str]] = {}
    for t in canon:
        sk = en_sk(t)
        if len(sk) >= FLOOR:
            idx.setdefault(sk, []).append(t)
    return idx


def scan(text: str, idx=None) -> list[dict]:
    """Every Arabic token with what the dictionary says about it."""
    idx = index() if idx is None else idx
    keys = list(idx)
    rows = []
    for m in ARABIC.finditer(text):
        tok = m.group()
        sk = translit.ar_skeleton(tok)
        row = {"start": m.start(), "end": m.end(), "token": tok, "skeleton": sk,
               "exact": [], "one_edit": [], "ambiguous": [], "kind": "none"}
        if len(sk) >= FLOOR:
            row["exact"] = sorted(set(idx.get(sk, [])))
            if row["exact"]:
                row["kind"] = "exact"
            else:
                near = sorted({t for k in keys if translit.edit_distance_le1(sk, k) for t in idx[k]})
                row["one_edit"] = near
                row["kind"] = "one_edit" if len(near) == 1 else ("ambiguous" if near else "none")
        rows.append(row)
    return rows


def apply_rows(text: str, rows: list[dict], decisions: dict[str, str] | None = None) -> tuple[str, list[dict]]:
    """Replace only the spans a decision covers. decisions maps token -> canonical term (or 'none')."""
    decisions = decisions or {}
    out, pos, log = [], 0, []
    for row in rows:
        term = None
        if row["token"] in decisions:
            chosen = decisions[row["token"]]
            term = None if chosen.lower() in ("none", "مفيش", "") else chosen
        elif row["kind"] == "exact" and len(row["exact"]) == 1:
            term = row["exact"][0]
        elif row["kind"] == "one_edit":
            term = row["one_edit"][0]
        if term is None:
            continue
        out.append(text[pos:row["start"]])
        out.append(term)
        pos = row["end"]
        log.append({"arabic": row["token"], "term": term, "how": row["kind"],
                    "skeleton": row["skeleton"], "candidates": row["exact"] or row["one_edit"]})
    out.append(text[pos:])
    return "".join(out), log


def review_payload(rows: list[dict]) -> list[dict]:
    """The spans A3 lets the model judge: every one-edit span, and every ambiguous span."""
    seen, payload = set(), []
    for row in rows:
        if row["kind"] == "one_edit" and row["token"] not in seen:
            seen.add(row["token"])
            payload.append({"span": row["token"], "skeleton": row["skeleton"],
                            "candidates": row["one_edit"]})
        elif row["kind"] == "ambiguous":
            key = (row["token"], tuple(row["one_edit"]))
            if key not in seen:
                seen.add(key)
                payload.append({"span": row["token"], "skeleton": row["skeleton"],
                                "candidates": row["one_edit"]})
    return payload


def judge_prompt(payload: list[dict]) -> str:
    return (
        "This is an Egyptian-Arabic medical lecture about the male urethra. Each item below is an "
        "Arabic-script word from the transcript with the English medical terms it might be a "
        "transliteration of. Decide, for each item, whether the word really is that English term "
        "spoken and written in Arabic letters.\n"
        "You may answer only with one of the listed candidates, or with \"none\" when the Arabic "
        "word is ordinary Arabic, a name, or something else entirely. Never propose a term that is "
        "not in the item's candidate list.\n"
        "Answer with JSON only: {\"answers\":[{\"span\":\"...\",\"term\":\"...\"}]}\n\n"
        + json.dumps({"items": payload}, ensure_ascii=False, indent=1)
    )
