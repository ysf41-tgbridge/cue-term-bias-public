#!/usr/bin/env python3
"""A/B on Renal_8d (audio_chain/transcript_dfn3.txt), every number beside the delivered run.

Arm 1 "delivered": the locked term layer as delivered: 6 chunks, restore wording, every pair the
        model proposes applied, no filter, no review (gemma_rerun.py, untouched).
Arm 2 "curated":   the same single model pass and the same pairs, plus the curated short-term
        glossary in text_layer.CURATED_SHORT. Only the glossary differs, so the two arms see
        identical model output.
Arm 3 "tl_before": the deterministic text layer with its pre-fix behaviour (floor 4, no curated
        table).
Arm 4 "tl_after":  the same text layer with the fix (floor 4 above, exact curated surface forms
        below it).

Measure for every arm: canonical terms found of 155, inventions, substitutions applied, spans
flagged. Writes term_ab/result.json.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import text_layer as tl  # noqa: E402

TRANSCRIPT = pathlib.Path(os.environ.get("TRANSCRIPT", "audio_chain/transcript_dfn3.txt"))
OUTDIR = pathlib.Path(os.environ.get("OUTDIR", "term_ab"))
CHUNKS = int(os.environ.get("CHUNKS", "6"))
HAVE_KEY = bool(os.environ.get("GEMINI_API_KEY", "").strip())
os.environ.setdefault("MODEL", "gemini-flash-lite-latest")
if not HAVE_KEY:
    os.environ["GEMINI_API_KEY"] = "unused"  # the measure below needs no key; calls check HAVE_KEY
import gemma_rerun as G  # noqa: E402


def curated_pairs() -> list[dict]:
    out = []
    for term, forms in tl.CURATED_SHORT.items():
        for form in forms:
            out.append({"arabic": form, "english": term})
    return out


def chunks_of(text: str) -> list[str]:
    lines = [l for l in text.splitlines() if l.strip()]
    per = max(1, (len(lines) + CHUNKS - 1) // CHUNKS)
    return ["\n".join(lines[i:i + per]) for i in range(0, len(lines), per)]


def llm_arms(text: str) -> dict:
    if not HAVE_KEY:
        return {"skipped": "no GEMINI_API_KEY in the environment"}
    chunks = chunks_of(text)
    print(f"model={G.MODEL} chunks={len(chunks)} sizes={[len(c) for c in chunks]}", flush=True)
    rows, delivered, curated = [], [], []
    for i, chunk in enumerate(chunks):
        raw = G.call_until(G.term_prompt(chunk), f"CHUNK{i}")
        if raw is None:
            return {"skipped": f"budget exhausted at chunk {i}"}
        pairs = G.parse_terms(raw)
        a, log_a = G.apply_terms(chunk, pairs)
        b, log_b = G.apply_terms(chunk, pairs + curated_pairs())
        delivered.append(a)
        curated.append(b)
        rows.append({"chunk": i, "chars": len(chunk), "proposed": len(pairs),
                     "applied_delivered": sum(1 for l in log_a if l["applied"]),
                     "applied_curated": sum(1 for l in log_b if l["applied"]),
                     "pairs": pairs})
        print(f"CHUNK{i} proposed={len(pairs)} applied={rows[-1]['applied_delivered']}"
              f" applied_curated={rows[-1]['applied_curated']}", flush=True)
        (OUTDIR / f"chunk{i}.raw").write_text(raw, encoding="utf-8")
    text_a, text_b = "\n".join(delivered), "\n".join(curated)
    (OUTDIR / "delivered.txt").write_text(text_a + "\n", encoding="utf-8")
    (OUTDIR / "curated.txt").write_text(text_b + "\n", encoding="utf-8")
    score_a, score_b = G.canon_score(text_a), G.canon_score(text_b)
    flags_a, flags_b = G.flag_counts(text_a, rows), G.flag_counts(text_b, rows)
    return {
        "model": G.MODEL, "chunks": len(chunks),
        "pairs_proposed": sum(r["proposed"] for r in rows),
        "delivered": {"coverage": score_a["coverage"], "matched": score_a["matched"],
                      "inventions": score_a["invention_count"], "invented": score_a["invented"],
                      "missing": score_a["missing"],
                      "substitutions_applied": sum(r["applied_delivered"] for r in rows),
                      "spans_flagged": flags_a["spans_flagged"], "flags": flags_a},
        "curated": {"coverage": score_b["coverage"], "matched": score_b["matched"],
                    "inventions": score_b["invention_count"], "invented": score_b["invented"],
                    "missing": score_b["missing"],
                    "substitutions_applied": sum(r["applied_curated"] for r in rows),
                    "spans_flagged": flags_b["spans_flagged"], "flags": flags_b},
        "gained": sorted(set(score_a["missing"]) - set(score_b["missing"])),
        "lost": sorted(set(score_b["missing"]) - set(score_a["missing"])),
        "rows": [{k: r[k] for k in ("chunk", "proposed", "applied_delivered", "applied_curated")}
                 for r in rows],
    }


def text_layer_arms(text: str) -> dict:
    glossary = tl.glossary_from_texts([text])
    before, rep_b, rev_b = tl.repair(text, glossary, floor=4, curated=False)
    after, rep_a, rev_a = tl.repair(text, glossary, floor=4, curated=True)
    sb, sa = G.canon_score(before), G.canon_score(after)
    # a small floor demo: does an exact short term match below the floor at all?
    demo_text = "ده الانس وقاعدة الفاجينا وفوق الكليترس والفينز"
    demo_gloss = ["anus", "vagina", "clitoris", "vein"]
    _, demo_before, _ = tl.repair(demo_text, demo_gloss, floor=4, curated=False)
    demo_fixed, demo_after, _ = tl.repair(demo_text, demo_gloss, floor=4, curated=True)
    _, near_rep, _ = tl.repair("فنج", ["vein"], floor=4, curated=True)
    return {
        "glossary_size": len(glossary),
        "before": {"coverage": sb["coverage"], "matched": sb["matched"],
                   "inventions": sb["invention_count"], "missing": sb["missing"],
                   "substitutions": len(rep_b), "spans_flagged": len(rev_b)},
        "after": {"coverage": sa["coverage"], "matched": sa["matched"],
                  "inventions": sa["invention_count"], "missing": sa["missing"],
                  "substitutions": len(rep_a), "spans_flagged": len(rev_a),
                  "curated_applied": [r for r in rep_a if r["how"] == "curated_exact"]},
        "gained": sorted(set(sb["missing"]) - set(sa["missing"])),
        "lost": sorted(set(sa["missing"]) - set(sb["missing"])),
        "floor_demo": {"glossary": demo_gloss, "before_matches": len(demo_before),
                       "after_matches": len(demo_after), "text": demo_fixed},
        "short_near_miss_rejected": {"token": "فنج", "applied": len(near_rep)},
    }


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    text = TRANSCRIPT.read_text(encoding="utf-8").strip()
    base = G.canon_score(text)
    result = {
        "transcript": str(TRANSCRIPT),
        "base": {"coverage": base["coverage"], "inventions": base["invention_count"],
                 "missing": base["missing"]},
        "llm": llm_arms(text),
        "text_layer": text_layer_arms(text),
    }
    (OUTDIR / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("RESULT " + json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
