#!/usr/bin/env python3
"""Lay out work/ for open_pipeline.py, then run the whole Cohere + open-text-model pipeline."""
import pathlib, shutil, sys

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE / "work"
for d in ("eval_set_20261229", "engine_pilot_20261229", "open_pipeline"):
    (WORK / d).mkdir(parents=True, exist_ok=True)
for f, dst in (("score_frozen.py", "eval_set_20261229/score_frozen.py"),
               ("renal_reference.txt", "engine_pilot_20261229/renal_reference.txt"),
               ("open_pipeline.py", "open_pipeline/open_pipeline.py"),
               ("renal_30s.canonical16k.wav", "renal_30s.canonical16k.wav"),
               ("clip2_renal_30s.wav", "clip2_renal_30s.wav"),
               ("clip2_flow_reference.txt", "clip2_flow_reference.txt")):
    src = HERE / f
    if not src.exists():
        print("LAYOUT_MISSING", f, flush=True)
        continue
    shutil.copy2(src, WORK / dst)
print("LAYOUT_WORK", str(WORK), flush=True)
sys.path.insert(0, str(WORK / "open_pipeline"))
import open_pipeline  # noqa: E402
raise SystemExit(open_pipeline.main())
