#!/usr/bin/env python3
"""Drone Transcripter 4 on a Kaggle GPU: real wall-clock for the whole Renal_8d lecture,
then the canonical 155-term measure via asr_h2h.py (same scorer, same list)."""
import glob, os, subprocess, sys, time

W = "/kaggle/working"
AUDIO = "https://raw.githubusercontent.com/ysf41-tgbridge/cue-term-bias-public/main/renal8d_full.m4a"

def sh(cmd, **kw):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print("FAILED:", cmd[:120], r.stderr[-400:], flush=True)
    return r

sh("apt-get -qq update > /dev/null 2>&1; apt-get -qq install -y ffmpeg > /dev/null 2>&1")
sh(f"curl -sL -o {W}/lecture.m4a {AUDIO}")
sh(f"ffmpeg -hide_banner -loglevel error -y -i {W}/lecture.m4a -ac 1 -ar 16000 {W}/lecture16k.wav")
sh(f"mkdir -p {W}/segs && ffmpeg -hide_banner -loglevel error -y -i {W}/lecture16k.wav -f segment -segment_time 30 {W}/segs/seg_%03d.wav")

import torch
from transformers import pipeline
print("TORCH", torch.__version__, "CUDA", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)

t_load = time.time()
asr = pipeline("automatic-speech-recognition", model="AbdelrhmanX2/drone-transcripter-4",
               device=0 if torch.cuda.is_available() else -1, torch_dtype=torch.float16)
print("LOAD_SECONDS", round(time.time() - t_load, 1), flush=True)

segs = sorted(glob.glob(f"{W}/segs/seg_*.wav"))
t0 = time.time()
out = []
for i, s in enumerate(segs):
    out.append(asr(s, generate_kwargs={"language": "ar", "task": "transcribe"})["text"].strip())
    if i % 8 == 0:
        print("SEG", i, round(time.time() - t0, 1), flush=True)
dt = time.time() - t0
open(f"{W}/drone_gpu.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("SEGMENTS", len(segs), "SECONDS", round(dt, 1), flush=True)
print("HEAD", "\n".join(out)[:600], flush=True)

here = os.path.dirname(os.path.abspath(__file__))
subprocess.run([sys.executable, os.path.join(here, "asr_h2h.py"), "--arm", "drone-kaggle-t4",
                "--txt", f"{W}/drone_gpu.txt", "--seconds", str(round(dt, 1))], cwd=here)
