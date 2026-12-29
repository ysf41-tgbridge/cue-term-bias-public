#!/usr/bin/env python3
"""Lay out work/ for llm_terms.py, then run one model of the ladder."""
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE / "work"
for d in ("eval_set_20261229", "engine_pilot_20261229", "open_pipeline", "llm_out"):
    (WORK / d).mkdir(parents=True, exist_ok=True)

for f, dst in (("score_frozen.py", "eval_set_20261229/score_frozen.py"),
               ("renal_reference.txt", "engine_pilot_20261229/renal_reference.txt"),
               ("open_pipeline.py", "open_pipeline/open_pipeline.py"),
               ("llm_terms.py", "llm_terms.py"),
               ("cohere_clip1.txt", "cohere_clip1.txt"),
               ("cohere_clip2.txt", "cohere_clip2.txt"),
               ("clip2_flow_reference.txt", "clip2_flow_reference.txt")):
    src = HERE / f
    if not src.exists():
        print("LAYOUT_MISSING", f, flush=True)
        continue
    shutil.copy2(src, WORK / dst)

model = sys.argv[1] if len(sys.argv) > 1 else ""
print("LAYOUT_WORK", str(WORK), "model", model, flush=True)
sys.path.insert(0, str(WORK))
import llm_terms  # noqa: E402

raise SystemExit(llm_terms.main(["llm_terms.py", model, str(WORK / "llm_out")]))
