#!/usr/bin/env python3
"""One automatic reference rule, so two lectures can be scored identically.

The 155-term list in the research repo was hand-curated from Flow's 8d transcript: it measures 8d and
nothing else. Scoring another lecture against it is noise (8e came back 29/155 with 202 "inventions").
This script builds the same kind of reference from any lecture's Flow transcript with one rule, and
scores any transcript against it.

The rule:
  reference = every English token of 3+ letters that appears in the lecture's Flow transcript AND in
              the project's MeSH/TA2 termlex (termlex.tsv, plus the FMA word list when given),
              minus a fixed English function-word stoplist.

Both lectures get the same treatment, so 8d and 8e become comparable with each other, even though
neither number is the hand-curated 155.

Usage:
  python auto_reference.py build --flow flow8e.txt --lex termlex.tsv [--fma termlex_fma_words.txt] --out ref8e.txt
  python auto_reference.py score --ref ref8e.txt --transcript lecture.transcript.txt [--json]

score uses the same tokenizer and the same invention rule as gemma_rerun.canon_score: an invention is
an English token of 3+ letters that is not in the reference and is not a function word.
"""
import argparse
import json
import pathlib
import re
import sys

TOKEN = re.compile(r"[A-Za-z][A-Za-z\-]{1,}")
FUNCTION = set("""
a an the and or but if then than so not no yes is are was were be been being am do does did
we you they he she it i his her their our your my me us them this that these those
in on at by for from with without into onto over under about after before between during
of to as also can could may might must should would will shall have has had there here
which who whom what when where why how all any both each few more most other some such
only own same very just too much many every either neither one two three first second third
say said says like well get got make made take taken put give given see seen know known
now then again still even back down up out off once twice along across around
""".split())


def tokens(text):
    return [w.strip("-").lower() for w in TOKEN.findall(text)]


def build(flow_text, lex_terms, fma_words):
    lex = {t.strip().lower() for t in lex_terms if t.strip()}
    if fma_words:
        lex |= {w.strip().lower() for w in fma_words.split() if w.strip()}
    ref = sorted({t for t in tokens(flow_text) if len(t) >= 3 and t not in FUNCTION and t in lex})
    return ref


def score(ref, transcript):
    ref = set(ref)
    toks = tokens(transcript)
    matched = sorted(set(toks) & ref)
    missing = sorted(ref - set(toks))
    invented = sorted({t for t in toks if t not in ref and t not in FUNCTION and len(t) >= 3})
    return {
        "ref": len(ref),
        "matched": len(matched),
        "coverage": "%d/%d" % (len(matched), len(ref)),
        "inventions": len(invented),
        "invented_sample": invented[:25],
        "missing_sample": missing[:25],
        "words": len(transcript.split()),
    }


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--flow", required=True)
    b.add_argument("--lex", required=True)
    b.add_argument("--fma")
    b.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--ref", required=True)
    s.add_argument("--transcript", required=True)
    s.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.cmd == "build":
        flow = pathlib.Path(a.flow).read_text(encoding="utf-8", errors="replace")
        lex = []
        for line in pathlib.Path(a.lex).read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
            lex.append(line.split("\t")[0])
        fma = ""
        if a.fma and pathlib.Path(a.fma).exists():
            fma = pathlib.Path(a.fma).read_text(encoding="utf-8", errors="replace")
        ref = build(flow, lex, fma)
        pathlib.Path(a.out).write_text(" ".join(ref), encoding="utf-8")
        print("reference terms: %d -> %s" % (len(ref), a.out))
        return 0

    ref = pathlib.Path(a.ref).read_text(encoding="utf-8").split()
    text = pathlib.Path(a.transcript).read_text(encoding="utf-8", errors="replace")
    res = score(ref, text)
    if a.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print("coverage %s  inventions %d  words %d" % (res["coverage"], res["inventions"], res["words"]))
        print("invented sample:", ", ".join(res["invented_sample"]))
        print("missing sample:", ", ".join(res["missing_sample"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
