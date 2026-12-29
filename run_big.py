#!/usr/bin/env python3
"""Lay out work/ for big_models.py, then run the ready-made model arms."""
import pathlib, shutil, sys

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE.parent / "work"
for d in ("eval_set_20261229", "engine_pilot_20261229", "big_models", "out"):
    (WORK / d).mkdir(parents=True, exist_ok=True)
shutil.copy2(HERE / "score_frozen.py", WORK / "eval_set_20261229" / "score_frozen.py")
shutil.copy2(HERE / "renal_reference.txt", WORK / "engine_pilot_20261229" / "renal_reference.txt")
shutil.copy2(HERE / "big_models.py", WORK / "big_models" / "big_models.py")
shutil.copy2(HERE / "renal_30s.canonical16k.wav", WORK / "renal_30s.canonical16k.wav")
sys.path.insert(0, str(WORK / "big_models"))
import big_models  # noqa: E402
raise SystemExit(big_models.main())
