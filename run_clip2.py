#!/usr/bin/env python3
"""Second window: Cohere Transcribe 2.0 on a different 30 s of Renal_8d, scored against the
Flow transcript for that window. Same model, same scorer, different audio."""
import json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "eval_set_20261229"))

import score_frozen  # noqa: E402

WAV = HERE / "clip2_renal_30s.wav"
REF = HERE / "clip2_flow_reference.txt"
OUT = HERE / "clip2_out"

def main() -> int:
    from transformers import pipeline
    reference = REF.read_text(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    asr = pipeline("automatic-speech-recognition", model="CohereLabs/cohere-transcribe-2.0", device=-1)
    out = asr(str(WAV))
    text = out["text"] if isinstance(out, dict) else str(out)
    (OUT / "clip2_cohere.txt").write_text(text + "\n", encoding="utf-8")
    s = score_frozen.score(text, reference)
    rec = {"recall": s["terms"]["recall"], "similarity": s["coverage"]["similarity_ratio"],
           "false_additions": s["terms"]["false_additions"], "missing": s["terms"]["missing"],
           "shared": s["terms"]["shared_list"]}
    (OUT / "clip2_score.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("CLIP2_TEXT", text, flush=True)
    print("CLIP2_SCORE", json.dumps(rec, ensure_ascii=False), flush=True)
    print("CLIP2_DONE", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
