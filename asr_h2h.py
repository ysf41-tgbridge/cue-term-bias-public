#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ASR head-to-head on the Renal_8d lecture: Drone Transcripter 4 vs Cohere Transcribe 2.0.

Same audio, same canonical 155-term measure. The measure is imported from gemma_rerun.py rather
than copied, so it cannot drift from the one every earlier number was scored with.

Per engine:
  terms matched /155, the missing list
  inventions (Latin tokens that are neither canonical, an alias, nor a function word)
  canonical terms kept in Latin script vs found only as an Arabic-letter rendering
    (translit.py consonant-skeleton match, strict, min skeleton 4 - the same rule the layer uses)
  wall-clock seconds for the whole lecture

Usage:
  python3 asr_h2h.py --arm drone  --txt work/drone/transcript.txt  --seconds 412
  python3 asr_h2h.py --arm cohere --txt work/cohere/transcript_full.txt --json work/cohere/full_lecture.json
  python3 asr_h2h.py --report          # merge whatever arms landed and print the table
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys

os.environ.setdefault("GEMINI_API_KEY", "unused")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import gemma_rerun as G          # CANON_SET, ALIAS, FUNCTION, canon_score
import translit as T             # ar_skeleton, en_skeleton

AR_TOKEN = re.compile(r"[\u0621-\u064A]{2,}")
LATIN_TOKEN = re.compile(r"[A-Za-z][A-Za-z'\-]*")
RESULTS = pathlib.Path("asr_h2h")


def canon_arabic_index() -> dict:
    """canonical term -> its consonant skeleton in Arabic script (translit.en_skeleton)."""
    idx: dict[str, list[str]] = {}
    for term in sorted(G.CANON_SET):
        sk = T.en_skeleton(term)
        if len(sk) >= 4:
            idx.setdefault(sk, []).append(term)
    return idx


def arabic_rendered(text: str, idx: dict) -> dict:
    """canonical terms that appear in the transcript in Arabic letters, with the Arabic tokens found."""
    hits: dict[str, set] = {}
    for tok in AR_TOKEN.findall(text):
        sk = T.ar_skeleton(tok)
        if len(sk) < 4:
            continue
        for term in idx.get(sk, []):
            hits.setdefault(term, set()).add(tok)
    return {k: sorted(v) for k, v in sorted(hits.items())}


def script_counts(text: str) -> dict:
    ar = len(AR_TOKEN.findall(text))
    la = len(LATIN_TOKEN.findall(text))
    ar_letters = len(re.findall(r"[\u0621-\u064A]", text))
    la_letters = len(re.findall(r"[A-Za-z]", text))
    return {"arabic_tokens": ar, "latin_tokens": la, "tokens": ar + la,
            "arabic_letters": ar_letters, "latin_letters": la_letters,
            "latin_letter_share": round(la_letters / max(1, ar_letters + la_letters), 4)}


def score(engine: str, text: str, seconds: float | None, extra: dict | None = None) -> dict:
    canon = G.canon_score(text)
    idx = canon_arabic_index()
    ar_hits = arabic_rendered(text, idx)
    matched = sorted(G.CANON_SET - set(canon["missing"]))
    missing = list(canon["missing"])
    arabic_only = [t for t in missing if t in ar_hits]
    absent = [t for t in missing if t not in ar_hits]
    row = {
        "engine": engine,
        "seconds": seconds,
        "chars": len(text),
        **script_counts(text),
        "canon_of": canon["of"],
        "canon_matched": canon["matched"],
        "canon_coverage": canon["coverage"],
        "inventions": canon["invention_count"],
        "invented": canon["invented"],
        "kept_latin": len(matched),
        "matched": matched,
        "missing": missing,
        "arabic_letters_only": len(arabic_only),
        "arabic_letters_examples": {t: ar_hits[t][:3] for t in arabic_only},
        "absent_from_audio": len(absent),
        "absent": absent,
    }
    if extra:
        row.update(extra)
    return row


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm")
    ap.add_argument("--txt")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--json", dest="json_path")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv[1:])
    RESULTS.mkdir(parents=True, exist_ok=True)

    if a.arm and a.txt:
        text = pathlib.Path(a.txt).read_text(encoding="utf-8")
        extra = {}
        if a.json_path and pathlib.Path(a.json_path).exists():
            meta = json.loads(pathlib.Path(a.json_path).read_text(encoding="utf-8"))
            extra = {"harness_elapsed_s": meta.get("elapsed_s"),
                     "segments": meta.get("segments")}
            if a.seconds is None:
                a.seconds = meta.get("elapsed_s")
        row = score(a.arm, text, a.seconds, extra)
        (RESULTS / f"{a.arm}.json").write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({k: row[k] for k in ("engine", "seconds", "canon_coverage", "inventions",
                                             "kept_latin", "arabic_letters_only", "absent_from_audio")},
                         ensure_ascii=False), flush=True)

    if a.report or a.arm:
        rows = []
        for p in sorted(RESULTS.glob("*.json")):
            if p.name == "summary.json":
                continue
            rows.append(json.loads(p.read_text(encoding="utf-8")))
        if rows:
            (RESULTS / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
            hdr = f"{'engine':28} {'terms':>8} {'invent':>6} {'latin':>5} {'ar-only':>7} {'absent':>6} {'secs':>7}"
            lines = [hdr, "-" * len(hdr)]
            for r in rows:
                lines.append(f"{r['engine'][:28]:28} {r['canon_coverage']:>8} {r['inventions']:>6} "
                             f"{r['kept_latin']:>5} {r['arabic_letters_only']:>7} {r['absent_from_audio']:>6} "
                             f"{str(r['seconds']):>7}")
            table = "\n".join(lines)
            print(table, flush=True)
            (RESULTS / "summary.md").write_text(table + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
