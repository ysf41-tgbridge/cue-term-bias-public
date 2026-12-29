#!/usr/bin/env python3
"""Ready-made open ASR models on the same 30 s clip, scored by the frozen scorer.

Arms
  cohere_2_0     CohereLabs/cohere-transcribe-2.0, 2.15B, transformers, CPU
  voxtral_mini   mistralai/Voxtral-Mini-4B-Realtime-2602, transformers, CPU

No keys, no gated repos. If a model cannot load, the exact error is printed and the
other arm still runs. Nothing here touches the six frozen arms or the scorer.
"""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "eval_set_20261229"))

import score_frozen  # noqa: E402

REFERENCE = str(ROOT / "engine_pilot_20261229" / "renal_reference.txt")
WAV = str(ROOT / "renal_30s.canonical16k.wav")
OUT = HERE / "out"

MODELS = [
    ("cohere_2_0", "CohereLabs/cohere-transcribe-2.0"),
    ("voxtral_mini", "mistralai/Voxtral-Mini-4B-Realtime-2602"),
]


def run_pipeline(model_id: str) -> str:
    from transformers import pipeline

    asr = pipeline("automatic-speech-recognition", model=model_id, device=-1)
    out = asr(WAV)
    return out["text"] if isinstance(out, dict) else str(out)


def main() -> int:
    reference = pathlib.Path(REFERENCE).read_text(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for tag, model_id in MODELS:
        try:
            text = run_pipeline(model_id)
        except Exception as e:
            print(f"{tag.upper()}_FAILED", model_id, repr(e)[:400], flush=True)
            continue
        (OUT / f"big_{tag}.txt").write_text(text + "\n", encoding="utf-8")
        s = score_frozen.score(text, reference)
        rec = {
            "tag": tag,
            "model_id": model_id,
            "recall": s["terms"]["recall"],
            "similarity": s["coverage"]["similarity_ratio"],
            "false_additions": s["terms"]["false_additions"],
            "false_addition_count": s["terms"]["false_addition_count"],
            "missing": s["terms"]["missing"],
        }
        results.append(rec)
        print(f"{tag.upper()}_DONE", json.dumps(rec, ensure_ascii=False), flush=True)
    (OUT / "big_models.json").write_text(json.dumps({"reference": REFERENCE, "arms": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("BIG_MODELS_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
