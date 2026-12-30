#!/usr/bin/env python3
"""Text layer: repair Arabic-script renderings of English medical terms, never guess.

Input:  a transcript, and a per-lecture glossary of English terms that came from the model's
        own passes over that same audio (no hand list, no reference transcript).
Rule:   an Arabic-script token is replaced only when exactly one glossary term's Arabic
        skeleton matches it within one edit. Two or more candidates, or a near match that is
        not unique, leaves the span untouched and records it as needs_review. Nothing else in
        the text is touched: no insertion, no reordering, no replacement of Arabic prose.

Short terms: a glossary term whose Arabic skeleton is under 4 consonants (anus نس, vagina فجن,
        vein فن) can never match under the skeleton rule above, and one edit on a 2-3 consonant
        skeleton would let ordinary Arabic words match. Those terms are reachable only through
        CURATED_SHORT, an exact-surface-form table: the token must be the listed Arabic form
        itself, after normalisation and no other change. No skeleton match, no edit distance,
        no clitic stripping beyond a leading و.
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

# Terms whose Arabic skeleton is shorter than the 4-consonant floor, with the exact Arabic
# forms they were spoken as in Renal_8d. Exact surface match only; see module docstring.
CURATED_SHORT = {
    "anus": ("الانس",),
    "clitoris": ("الكليترس", "كليترس"),
    "vagina": ("الفاجينا",),
    "veins": ("الفينز",),
    "viscera": ("الفيسرا",),
}


def ar_surface(token: str) -> str:
    """Shape of a token for exact curated matching: no diacritics, no tatweel, letter variants folded."""
    s = translit.unicodedata.normalize("NFKC", token)
    s = translit.AR_DIACRITICS.sub("", s).replace("\u0640", "")
    return s.translate(translit.AR_NORM)


def curated_index() -> dict[str, str]:
    idx = {}
    for term, forms in CURATED_SHORT.items():
        for form in forms:
            idx[ar_surface(form)] = term
    return idx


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


def index_glossary(glossary: list[str], floor: int = 4) -> dict[str, str]:
    """Arabic skeleton of each term's transliteration -> the English term."""
    idx = {}
    for term in glossary:
        sk = translit.ar_skeleton(translit.en_to_ar(term))
        if len(sk) >= floor:
            idx.setdefault(sk, term)
    return idx


def repair(text: str, glossary: list[str], floor: int = 4, curated: bool = True
           ) -> tuple[str, list[dict], list[dict]]:
    """floor=4, curated=False is exactly the pre-fix behaviour."""
    idx = index_glossary(glossary, floor)
    short = curated_index() if curated else {}
    keys = list(idx)
    replaced, review = [], []
    out = []
    pos = 0
    for m in ARABIC.finditer(text):
        tok = m.group()
        if short:
            surf = ar_surface(tok)
            term = short.get(surf)
            prefix = ""
            if term is None and surf.startswith("و"):
                term = short.get(surf[1:])
                prefix = "و" if term else ""
            if term is not None:
                out.append(text[pos:m.start()])
                out.append((prefix + " " if prefix else "") + term)
                pos = m.end()
                replaced.append({"arabic": tok, "term": term, "how": "curated_exact"})
                continue
        core = tok
        sk = translit.ar_skeleton(core)
        if len(sk) < floor:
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
