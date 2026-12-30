#!/usr/bin/env python3
"""Measure the lexicon gate and the phonetic matcher against the delivered layer on Renal_8d.

Baseline (from term_ab/result.json, reproduced here from the stored model answers): the locked
term layer plus the curated short-term table, 131/155 canonical terms with 35 inventions.

Arms, every one measured with the same canonical 155-term score (gemma_rerun.canon_score):
  base            the delivered layer, reproduced from term_ab/chunk*.raw
  base_chunk3     the same with chunk 3 parsed tolerantly (its stored answer was cut off)
  gate_L          base pairs filtered by the lexicon gate only
  gate_LA         plus the common-Arabic gate
  matcher         the phonetic matcher alone on the raw transcript
  full            base + both gates + the matcher on whatever Arabic is left
  full_topic      the same with the matcher restricted to the per-lecture active set

Writes gate/result.json and prints one line per arm.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import sys

os.environ.setdefault("GEMINI_API_KEY", "unused")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gemma_rerun as G  # noqa: E402
import lexicon_gate as lg  # noqa: E402
import term_ab  # noqa: E402

TRANSCRIPT = pathlib.Path(os.environ.get("TRANSCRIPT", "audio_chain/transcript_dfn3.txt"))
OUTDIR = pathlib.Path(os.environ.get("OUTDIR", "gate"))
CHUNKS = 6
PAIR_RE = re.compile(r'"arabic"\s*:\s*"([^"]*)"\s*,\s*"english"\s*:\s*"([^"]*)"')
SEEDS = ["urethra", "urinary bladder", "prostate", "penis", "sphincter", "ejaculatory"]


def chunk_texts(text: str) -> list[str]:
    lines = [l for l in text.splitlines() if l.strip()]
    per = max(1, (len(lines) + CHUNKS - 1) // CHUNKS)
    return ["\n".join(lines[i:i + per]) for i in range(0, len(lines), per)]


def stored_pairs(tolerant: bool = False) -> list[list[dict]]:
    """Per-chunk pairs from the stored model answers; tolerant=True also recovers a cut-off answer."""
    out = []
    for f in sorted(pathlib.Path("term_ab").glob("chunk*.raw")):
        raw = f.read_text(encoding="utf-8")
        pairs = G.parse_terms(raw)
        if not pairs and tolerant:
            pairs = [{"arabic": a, "english": e} for a, e in PAIR_RE.findall(raw)]
        out.append(pairs)
    return out


def apply_chunks(text: str, per_chunk_pairs: list[list[dict]], extra: list[dict]) -> tuple[str, list[dict]]:
    chunks = chunk_texts(text)
    pieces, log = [], []
    for chunk, pairs in zip(chunks, per_chunk_pairs):
        out, lg_ = G.apply_terms(chunk, pairs + extra)
        pieces.append(out)
        log.extend([{**l, "chunk": i} for i, l in enumerate([lg_]) for l in l])
    return "\n".join(pieces), [x for l in log for x in l]


def score(text: str) -> dict:
    s = G.canon_score(text)
    return {"coverage": s["coverage"], "matched": s["matched"], "inventions": s["invention_count"],
            "invented": s["invented"], "missing": s["missing"]}


def filter_pairs(pairs: list[dict], lex, common, gate_l: bool, gate_a: bool,
                 general=None) -> tuple[list[dict], dict]:
    kept, dropped_l, dropped_a = [], [], []
    for p in pairs:
        ar, en = str(p.get("arabic", "")).strip(), str(p.get("english", "")).strip()
        if gate_l:
            ok, why = lg.english_in_lexicon(en, lex, general)
            if not ok:
                dropped_l.append({"arabic": ar, "english": en, "why": why})
                continue
        if gate_a and ar and lg.is_common_arabic(ar.split()[0], common):
            dropped_a.append({"arabic": ar, "english": en})
            continue
        kept.append(p)
    return kept, {"dropped_lexicon": dropped_l, "dropped_common": dropped_a}


def distinct_subs(log: list[dict], key_ar="arabic", key_en="term") -> list[dict]:
    seen: dict[tuple, dict] = {}
    for l in log:
        en = l.get(key_en, "")
        if not en:
            continue
        k = (l.get(key_ar, ""), en)
        seen.setdefault(k, {"arabic": k[0], "english": en, "count": 0,
                            "how": l.get("how", "")})
        seen[k]["count"] += 1
    return sorted(seen.values(), key=lambda r: (-r["count"], r["arabic"]))


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    text = TRANSCRIPT.read_text(encoding="utf-8").strip()
    lex = lg.load_lexicon()
    common = lg.load_common()
    curated = term_ab.curated_pairs()
    arms, detail = {}, {}

    base_pairs = stored_pairs()
    base_text, base_log = apply_chunks(text, base_pairs, curated)
    arms["base"] = score(base_text)

    tol_pairs = stored_pairs(tolerant=True)
    tol_text, tol_log = apply_chunks(text, tol_pairs, curated)
    arms["base_chunk3"] = score(tol_text)

    # per-chunk filtering keeps the chunk alignment
    per_chunk_L, per_chunk_LA = [], []
    dropped = {"lexicon": [], "common": []}
    for pairs in base_pairs:
        k1, d1 = filter_pairs(pairs, lex, common, gate_l=True, gate_a=False)
        per_chunk_L.append(k1)
        dropped["lexicon"].extend(d1["dropped_lexicon"])
        k2, d2 = filter_pairs(pairs, lex, common, gate_l=True, gate_a=True)
        per_chunk_LA.append(k2)
        dropped["common"].extend(d2["dropped_common"])
    L_text, _ = apply_chunks(text, per_chunk_L, curated)
    LA_text, _ = apply_chunks(text, per_chunk_LA, curated)
    arms["gate_L"] = score(L_text)
    arms["gate_LA"] = score(LA_text)

    m_text, m_log = lg.match_text(text, lex, common)
    arms["matcher"] = score(m_text)

    full_text, full_log = lg.match_text(LA_text, lex, common)
    arms["full"] = score(full_text)

    active = lg.active_set(SEEDS, radius=250, cap=300)
    topic_lex = {t: lex[t] for t in active if t in lex}
    t_text, t_log = lg.match_text(LA_text, topic_lex, common)
    arms["full_topic"] = score(t_text)

    detail["pairs"] = {
        "proposed": sum(len(p) for p in base_pairs),
        "kept_gate_L": sum(len(p) for p in per_chunk_L),
        "kept_gate_LA": sum(len(p) for p in per_chunk_LA),
        "dropped_lexicon": dropped["lexicon"],
        "dropped_common": dropped["common"],
    }
    detail["matcher_subs"] = distinct_subs(m_log)
    detail["full_subs"] = distinct_subs(full_log)
    detail["topic_subs"] = distinct_subs(t_log)
    detail["active_set_size"] = len(active)
    detail["active_set"] = active
    detail["lexicon_size"] = len(lex)

    result = {"transcript": str(TRANSCRIPT), "baseline_claim": "131/155, 35 inventions",
              "arms": arms, "detail": detail}
    (OUTDIR / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, a in arms.items():
        print(f"{name:14s} {a['coverage']:>9s}  inventions={a['inventions']:>3d}  missing={len(a['missing'])}")
    print(json.dumps({k: (v if not isinstance(v, list) else len(v))
                      for k, v in detail["pairs"].items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
