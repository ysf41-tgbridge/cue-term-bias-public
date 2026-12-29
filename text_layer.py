#!/usr/bin/env python3
"""Text layer: repair Arabic-script renderings of English medical terms, never guess.

Input:  a transcript, and a per-lecture glossary of English terms that came from the model's
        own passes over that same audio (no hand list, no reference transcript).
Rule:   an Arabic-script token is replaced only when exactly one glossary term's Arabic
        skeleton matches it within one edit. Two or more candidates, or a near match that is
        not unique, leaves the span untouched and records it as needs_review. Nothing else in
        the text is touched: no insertion, no reordering, no replacement of Arabic prose.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import translit  # noqa: E402

ARABIC = re.compile(r"[\u0621-\u064A]{2,}")
LATIN = re.compile(r"[A-Za-z][A-Za-z\-]{2,}")


def glossary_from_texts(texts: list[str]) -> list[str]:
    """The model's own vocabulary: every Latin term it produced in its own passes over the clip."""
    seen, out = set(), []
    for t in texts:
        for m in LATIN.finditer(t):
            w = m.group().lower().strip("-")
            if len(w) >= 3 and w not in seen:
                seen.add(w)
                out.append(w)
    return sorted(out)


def index_glossary(glossary: list[str]) -> dict[str, str]:
    """Arabic skeleton of each term's transliteration -> the English term."""
    idx = {}
    for term in glossary:
        sk = translit.ar_skeleton(translit.en_to_ar(term))
        if len(sk) >= 4:
            idx.setdefault(sk, term)
    return idx


def repair(text: str, glossary: list[str]) -> tuple[str, list[dict], list[dict]]:
    idx = index_glossary(glossary)
    keys = list(idx)
    replaced, review = [], []
    out = []
    pos = 0
    for m in ARABIC.finditer(text):
        tok = m.group()
        core = tok
        sk = translit.ar_skeleton(core)
        if len(sk) < 4:
            continue
        exact = idx.get(sk)
        near = [k for k in keys if translit.edit_distance_le1(sk, k)] if not exact else [sk]
        if exact:
            cands = [exact]
        else:
            cands = sorted({idx[k] for k in near})
        if len(cands) == 1:
            out.append(text[pos:m.start()])
            prefix = "و" if tok.startswith("و") and len(tok) > len(cands[0]) else ""
            out.append((prefix + " " if prefix else "") + cands[0])
            pos = m.end()
            replaced.append({"arabic": tok, "term": cands[0], "how": "exact" if exact else "one_edit"})
        elif len(cands) > 1:
            review.append({"arabic": tok, "candidates": cands, "why": "more than one candidate"})
    out.append(text[pos:])
    return "".join(out), replaced, review


def main() -> int:
    base = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "in/qwen.txt")
    sources = [pathlib.Path(p) for p in sys.argv[2:]] or [base]
    glossary = glossary_from_texts([p.read_text(encoding="utf-8") for p in sources])
    text = base.read_text(encoding="utf-8")
    fixed, replaced, review = repair(text, glossary)
    outdir = base.parent / "textlayer"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "textlayer_out.txt").write_text(fixed, encoding="utf-8")
    report = {"glossary_size": len(glossary), "glossary": glossary, "replaced": replaced, "needs_review": review}
    (outdir / "textlayer_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("GLOSSARY_SIZE", len(glossary), flush=True)
    print("GLOSSARY", json.dumps(glossary), flush=True)
    print("REPLACED", len(replaced), json.dumps(replaced, ensure_ascii=False), flush=True)
    print("NEEDS_REVIEW", len(review), json.dumps(review, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
