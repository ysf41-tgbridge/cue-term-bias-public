#!/usr/bin/env python3
"""Third arm: NAMAA's Cohere-Speech-Tashkeel-3-Nano on the same lecture, scored with the same rule.

One question, asked by the user after the video: does this model keep English medical terms in Latin
script where our Cohere 2.15B run writes them in Arabic letters, and does it stick Arabic diacritics
on English words? Both counts are printed next to the 155-term measure so the arm is comparable with
the 116/155 baseline.

Modes (from the model card): "locked" is Letter-Locked Tashkeel, the default: Cohere Transcribe 2 Nano
writes the letters and Tashkeel-3-Nano only adds diacritics, so the letters are the Nano base's.
"direct" lets the model write letters and diacritics together, which the card says can worsen
dialectal transcription. Run both to see it.

Usage:
  python tashkeel_arm.py AUDIO OUTDIR [--mode locked|direct|both] [--chunk 600]

Writes OUTDIR/tashkeel_<mode>.txt and prints one TASHKEEL_RESULT line per mode.
"""
import argparse
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import time

REPO = "NAMAA-Space/Cohere-Speech-Tashkeel-3-Nano"
DIACRITICS = "\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0670"
LATIN = re.compile(r"[A-Za-z][A-Za-z\-]{1,}")
DIACRITIZED_LATIN = re.compile(r"[A-Za-z][A-Za-z\-]*[" + DIACRITICS + r"]+")
ARABIC = re.compile(r"[\u0600-\u06ff]")


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def load_infer():
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(REPO, "tashkeel3_infer.py")
    spec = importlib.util.spec_from_file_location("tashkeel3_infer", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def chunks(audio, outdir, seconds):
    """Fixed-length chunks; the card says long recordings use a per-chunk pipeline anyway."""
    d = sh("ffprobe -v error -show_entries format=duration -of csv=p=0 %s" % audio).stdout.strip()
    total = float(d or 0)
    paths = []
    i = 0
    t = 0.0
    while t < total:
        p = os.path.join(outdir, "chunk_%02d.wav" % i)
        sh("ffmpeg -y -loglevel error -ss %.2f -t %.2f -i %s -ar 16000 -ac 1 %s" % (t, seconds, audio, p))
        if os.path.exists(p) and os.path.getsize(p) > 1000:
            paths.append(p)
        i += 1
        t += seconds
    return paths, total


def score(text):
    res = {}
    try:
        sys.path.insert(0, "/tmp/res")
        import gemma_rerun as gr
        s = gr.canon_score(text)
        res.update({"terms": s["coverage"], "inventions": s["invention_count"],
                    "invented_sample": s["invented"][:20], "missing_sample": s["missing"][:20]})
    except Exception as e:
        res["score_error"] = str(e)[:160]
    latin = LATIN.findall(text)
    diac = DIACRITIZED_LATIN.findall(text)
    arabic_chars = len(ARABIC.findall(text))
    latin_chars = sum(len(w) for w in latin)
    res.update({
        "words": len(text.split()),
        "latin_tokens": len(latin),
        "diacritized_latin": len(diac),
        "diacritized_latin_sample": diac[:20],
        "arabic_script_share": round(arabic_chars / max(1, arabic_chars + latin_chars), 3),
    })
    return res


def run_mode(asr, audio, outdir, mode, chunk):
    paths, total = chunks(audio, outdir, chunk)
    print("chunks %d of %ss audio" % (len(paths), total), flush=True)
    parts = []
    t0 = time.time()
    for i, p in enumerate(paths):
        try:
            out = asr(p, mode=mode)
            if isinstance(out, (list, tuple)):
                out = out[0] if out else ""
            parts.append((out or "").strip())
            print("chunk %d/%d ok %ds" % (i + 1, len(paths), len((out or "").split())), flush=True)
        except Exception as e:
            print("chunk %d/%d FAILED %s" % (i + 1, len(paths), str(e)[:200]), flush=True)
    text = "\n".join(x for x in parts if x)
    pathlib.Path(os.path.join(outdir, "tashkeel_%s.txt" % mode)).write_text(text, encoding="utf-8")
    res = score(text)
    res.update({"mode": mode, "seconds": round(time.time() - t0, 1), "audio_seconds": total,
                "chunks": len(paths), "transcript": os.path.join(outdir, "tashkeel_%s.txt" % mode)})
    print("TASHKEEL_RESULT " + json.dumps(res, ensure_ascii=False), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("outdir")
    ap.add_argument("--mode", default="both")
    ap.add_argument("--chunk", type=int, default=600)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    if a.audio.startswith("http"):
        local = os.path.join(a.outdir, "lecture.m4a")
        sh("curl -sL -o %s %s" % (local, a.audio))
        a.audio = local
    mod = load_infer()
    asr = mod.Tashkeel3(REPO)
    modes = ["locked", "direct"] if a.mode == "both" else [a.mode]
    for m in modes:
        run_mode(asr, a.audio, a.outdir, m, a.chunk)
    return 0


if __name__ == "__main__":
    sys.exit(main())
