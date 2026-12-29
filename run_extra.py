#!/usr/bin/env python3
"""Lay out work/ for extra_arms.py, then run the Whisper and ar/en arms."""
import pathlib, shutil, sys

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE / "work"
for d in ("eval_set_20261229", "engine_pilot_20261229", "term_bias_20261229", "extra_arms", "out"):
    (WORK / d).mkdir(parents=True, exist_ok=True)

shutil.copy2(HERE / "score_frozen.py", WORK / "eval_set_20261229" / "score_frozen.py")
shutil.copy2(HERE / "renal_reference.txt", WORK / "engine_pilot_20261229" / "renal_reference.txt")
shutil.copy2(HERE / "key15.txt", WORK / "term_bias_20261229" / "key15.txt")
shutil.copy2(HERE / "extra_arms.py", WORK / "extra_arms" / "extra_arms.py")
shutil.copy2(HERE / "translit.py", WORK / "extra_arms" / "translit.py")
shutil.copy2(HERE / "renal_30s.canonical16k.wav", WORK / "renal_30s.canonical16k.wav")

sys.path.insert(0, str(WORK / "extra_arms"))
import extra_arms  # noqa: E402

raise SystemExit(extra_arms.main())
