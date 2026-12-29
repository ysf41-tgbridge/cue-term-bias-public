#!/usr/bin/env python3
"""Apply the text layer to the Qwen base transcript and score before/after with the frozen scorer."""
import json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
CANDIDATES = [HERE / "work", HERE.parent / "work"]
WORK = next((c for c in CANDIDATES if (c / "engine_pilot_20261229" / "renal_reference.txt").exists()), CANDIDATES[0])
print("TEXTLAYER_WORK", str(WORK), "exists", WORK.exists(), flush=True)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WORK / "eval_set_20261229"))

import score_frozen  # noqa: E402
import text_layer as tl  # noqa: E402

REFERENCE = WORK / "engine_pilot_20261229" / "renal_reference.txt"
BASE = WORK / "out" / "bias_clip_key15_d3.txt"
SOURCES = [BASE] + sorted((WORK / "extra_arms" / "out").glob("extra_*.txt")) + sorted((WORK / "out").glob("bias_clip_plain_api.txt"))

def main() -> int:
    reference = REFERENCE.read_text(encoding="utf-8")
    base_text = BASE.read_text(encoding="utf-8")
    own = tl.glossary_from_texts([p.read_text(encoding="utf-8") for p in SOURCES if p.exists()])
    mapping_file = HERE / "glossary_text_model.json"
    mapped = []
    if mapping_file.exists():
        mapped = [p["english"].lower() for p in json.loads(mapping_file.read_text(encoding="utf-8"))["pairs"]]
        print("TEXTLAYER_TEXT_MODEL_PAIRS", json.dumps(mapped), flush=True)
    glossary = sorted(set(own) | set(mapped))
    fixed, replaced, review = tl.repair(base_text, glossary)
    outdir = WORK / "textlayer"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "textlayer_out.txt").write_text(fixed, encoding="utf-8")
    before = score_frozen.score(base_text, reference)
    after = score_frozen.score(fixed, reference)
    report = {
        "glossary_size": len(glossary),
        "glossary": glossary,
        "replaced": replaced,
        "replaced_count": len(replaced),
        "needs_review": review,
        "needs_review_count": len(review),
        "before": {"recall": before["terms"]["recall"], "similarity": before["coverage"]["similarity_ratio"], "false_additions": before["terms"]["false_addition_count"]},
        "after": {"recall": after["terms"]["recall"], "similarity": after["coverage"]["similarity_ratio"], "false_additions": after["terms"]["false_addition_count"]},
    }
    (outdir / "textlayer_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("TEXTLAYER_GLOSSARY", len(glossary), flush=True)
    print("TEXTLAYER_GLOSSARY_TERMS", json.dumps(glossary), flush=True)
    print("TEXTLAYER_REPLACED", len(replaced), json.dumps(replaced, ensure_ascii=False), flush=True)
    print("TEXTLAYER_NEEDS_REVIEW", len(review), json.dumps(review, ensure_ascii=False), flush=True)
    print("TEXTLAYER_BEFORE", json.dumps(report["before"]), flush=True)
    print("TEXTLAYER_AFTER", json.dumps(report["after"]), flush=True)
    print("TEXTLAYER_DONE", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
