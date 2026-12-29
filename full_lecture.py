#!/usr/bin/env python3
"""Whole lecture through Cohere: cut the audio into windows, transcribe each, join.

Cohere is the transcription stage and stays local. The term layer is a separate, single Gemini
request over the joined transcript, run where the key lives.

Usage: python full_lecture.py <audio> <outdir> [segment_seconds]
"""
import json
import pathlib
import subprocess
import sys
import time

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

ASR_MODEL = "CohereLabs/cohere-transcribe-2.0"
SAMPLE_RATE = 16000


def cut(audio: pathlib.Path, outdir: pathlib.Path, seconds: int) -> list[pathlib.Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(audio),
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "segment", "-segment_time", str(seconds),
         str(outdir / "seg_%03d.wav")],
        check=True,
    )
    return sorted(outdir.glob("seg_*.wav"))


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print("usage: full_lecture.py <audio> <outdir> [segment_seconds]", flush=True)
        return 2
    audio, outdir = pathlib.Path(argv[1]), pathlib.Path(argv[2])
    seconds = int(argv[3]) if len(argv) > 3 else 30
    segs = cut(audio, outdir / "segs", seconds)
    print("SEGMENTS", len(segs), flush=True)

    processor = AutoProcessor.from_pretrained(ASR_MODEL)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(ASR_MODEL)
    model.eval()
    print("COHERE_READY", str(model.dtype), flush=True)

    rows, texts = [], []
    started = time.time()
    for i, seg in enumerate(segs):
        t0 = time.time()
        inputs = processor.apply_transcription_request(str(seg), language=None)
        with torch.inference_mode():
            outputs = model.generate(**inputs.to(model.device, dtype=model.dtype))
        text = processor.decode(outputs, skip_special_tokens=True,
                                audio_chunk_index=inputs.get("audio_chunk_index"))[0].strip()
        texts.append(text)
        rows.append({"index": i, "file": seg.name, "seconds": round(time.time() - t0, 2), "chars": len(text)})
        print("SEG", i, round(time.time() - t0, 2), len(text), flush=True)
    elapsed = time.time() - started

    (outdir / "transcript_full.txt").write_text("\n".join(texts) + "\n", encoding="utf-8")
    summary = {"audio": str(audio), "segments": len(segs), "segment_seconds": seconds,
               "elapsed_s": round(elapsed, 1), "chars": sum(len(t) for t in texts), "rows": rows}
    (outdir / "full_lecture.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("FULL_DONE", json.dumps({k: summary[k] for k in ("segments", "elapsed_s", "chars")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
