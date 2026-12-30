#!/usr/bin/env python3
"""Cohere open weights on one lecture, cut at silence boundaries into ~600 s chunks.

No API key: this is CohereLabs/cohere-transcribe-2.0 (2.15B, Apache) run locally, which is the engine
the project approved. Cuts come from ffmpeg silencedetect (the same VAD the bot uses) so no boundary
falls inside speech. Usage: python cohere600.py AUDIO OUTDIR [target_seconds]
"""
import pathlib
import re
import subprocess
import sys
import time

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

ASR = "CohereLabs/cohere-transcribe-2.0"
SR = 16000


def spans(path):
    out = subprocess.run(["ffmpeg", "-v", "info", "-i", str(path), "-af", "silencedetect=noise=-35dB:d=0.35", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out)
    dur = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    sil, st = [], None
    for mm in re.finditer(r"silence_(start|end): (-?[\d.]+)", out):
        v = float(mm[2])
        if mm[1] == "start": st = max(v, 0.0)
        elif st is not None: sil.append((st, v)); st = None
    if st is not None: sil.append((st, dur))
    out_spans, cur = [], 0.0
    for a, b in sil:
        if a - cur > 0.3: out_spans.append((cur, a))
        cur = max(cur, b)
    if dur - cur > 0.3: out_spans.append((cur, dur))
    return out_spans, dur


def plan(sp, target, cap):
    chunks, cur = [], None
    for a, b in sp:
        while b - a > cap:
            if cur: chunks.append(cur); cur = None
            chunks.append({"start": a, "end": a + target}); a += target
        if cur is None: cur = {"start": a, "end": b}; continue
        if b - cur["start"] <= target or (b - cur["start"] <= cap and cur["end"] - cur["start"] < target * 0.6):
            cur["end"] = b
        else:
            chunks.append(cur); cur = {"start": a, "end": b}
    if cur: chunks.append(cur)
    return chunks


def main():
    src = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2])
    target = float(sys.argv[3]) if len(sys.argv) > 3 else 600.0
    out.mkdir(parents=True, exist_ok=True)
    sp, dur = spans(src)
    chunks = plan(sp, target, target * 1.2)
    print(f"spans={len(sp)} chunks={len(chunks)} target={target}s audio={dur:.0f}s", flush=True)
    t0 = time.time()
    model = AutoModelForSpeechSeq2Seq.from_pretrained(ASR, torch_dtype=torch.float32)
    proc = AutoProcessor.from_pretrained(ASR)
    print(f"model loaded {time.time()-t0:.1f}s", flush=True)
    parts = []
    for i, c in enumerate(chunks):
        p = out / f"c{i:03d}.wav"
        if not p.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(c["start"]), "-t", str(c["end"] - c["start"]),
                            "-i", str(src), "-ac", "1", "-ar", str(SR), str(p)], check=True)
        t1 = time.time()
        inp = proc(audio=str(p), sampling_rate=SR, return_tensors="pt")
        with torch.no_grad():
            ids = model.generate(**inp, max_new_tokens=2000)
        txt = proc.batch_decode(ids, skip_special_tokens=True)[0]
        parts.append(txt)
        print(f"chunk {i+1}/{len(chunks)} {c['end']-c['start']:.0f}s audio in {time.time()-t1:.0f}s", flush=True)
    text = "\n".join(parts)
    (out / "transcript.txt").write_text(text, encoding="utf-8")
    print(f"RESULT chunks={len(chunks)} total={time.time()-t0:.0f}s words={len(text.split())}", flush=True)


if __name__ == "__main__":
    main()
