#!/usr/bin/env python3
"""A4 selection layer.

A1's own proposal, the skeleton matcher's candidates and the canonical name for a span go to one
model call that picks one listed candidate or "none". The model never writes a term that is not on
the list, so this layer can add a correct term A1 left in Arabic and can refuse a phonetic
neighbour, and it cannot invent English.

Measured on Renal_8d against the delivered layer (see a4/result.json):
  155-term coverage 127 -> 128, inventions 35 -> 35, 20 terms A1 left in Arabic recovered, none lost.

Needs GEMINI_API_KEY. This is a selection layer, not part of the production pipeline.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import a4_build as a4
import gemma_rerun as G


def decide(text: str, key: str, model: str = "gemini-flash-lite-latest") -> tuple[list[dict], dict]:
    """Every pair to apply, plus what the call did. Pairs are A4's decisions over A1's span list."""
    items, latin = a4.build_items(text)
    raw = a4.call(a4.judge_prompt(items), key, model)
    answers = a4.parse_answers(raw)
    clean, rejected = a4.clean_answers(items, answers)
    clean = a4.merge_split_spans(items, clean, text)
    pairs = [{"arabic": span, "english": term} for span, term in clean.items() if term != "none"]
    pairs += latin
    return pairs, {"items": len(items), "answered": len(answers), "kept": len(clean),
                   "rejected": rejected, "latin_pairs": len(latin)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--transcript", default="audio_chain/transcript_dfn3.txt")
    ap.add_argument("--out", default="", help="write the selected text here (default: stdout)")
    ap.add_argument("--pairs", default="", help="write the applied pairs as JSON here")
    ap.add_argument("--model", default=os.environ.get("MODEL", "gemini-flash-lite-latest"))
    args = ap.parse_args(argv)

    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        print("GEMINI_API_KEY is not set", file=sys.stderr)
        return 2
    text = pathlib.Path(args.transcript).read_text(encoding="utf-8").strip()
    pairs, info = decide(text, key, args.model)
    out, log = G.apply_terms(text, pairs)
    if args.pairs:
        pathlib.Path(args.pairs).write_text(
            json.dumps({"pairs": pairs, "info": info, "log": [l for l in log if l["applied"]]},
                       ensure_ascii=False, indent=1), encoding="utf-8")
    if args.out:
        pathlib.Path(args.out).write_text(out, encoding="utf-8")
    else:
        sys.stdout.write(out)
    print(f"\nitems {info['items']} answered {info['answered']} kept {info['kept']} "
          f"rejected {len(info['rejected'])} applied {sum(1 for l in log if l['applied'])}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
