#!/usr/bin/env python3
"""Full lecture through the real pipeline on a Colab GPU, with a wall clock on every stage.

Engine: Cohere open weights (CohereLabs/cohere-transcribe-2.0), silence-aligned 600 s chunks.
Then the pipeline's own stages: termfix -> lexicon gate -> sectioned library -> repair table ->
unknown-terms report -> notes -> questions -> vision (Gemini, key rotation).

Everything is printed with an elapsed-seconds prefix so the per-stage wall clock is readable
straight from the stream.
"""
import json
import os
import subprocess
import sys
import time

T0 = time.time()
AUDIO_URL = "https://raw.githubusercontent.com/ysf41-tgbridge/cue-term-bias-public/main/renal8d_full.m4a"
BOT_REPO = "https://github.com/ysf41-tgbridge/tg-drive-bridge.git"
RES_REPO = "https://github.com/ysf41-tgbridge/cue-term-bias-public.git"
OUT = "/tmp/out"


def log(msg):
    print("[[%7.1f]] %s" % (time.time() - T0, msg), flush=True)


def sh(cmd, check=False):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode and check:
        log("FAILED rc=%d: %s\n%s" % (r.returncode, cmd[:140], (r.stdout + r.stderr)[-600:]))
    return r


def stream(cmd, cwd=None, env=None):
    """Run a command and stamp every output line with the elapsed seconds."""
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print("[[%7.1f]] %s" % (time.time() - T0, line.rstrip()), flush=True)
    p.wait()
    return p.returncode


# ---------------- stage 0: host ----------------
log("host: " + sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader").stdout.strip())
log("python " + sys.version.split()[0])

# ---------------- stage 1: system packages ----------------
t = time.time()
sh("apt-get -qq update", check=True)
sh("apt-get -qq install -y --no-install-recommends ffmpeg poppler-utils fonts-dejavu-core fonts-noto-core", check=True)
# chrome headless renders the PDFs; Colab ships without it
sh("curl -sL -o /tmp/chrome.deb https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb")
sh("apt-get -qq install -y /tmp/chrome.deb", check=True)
log("STAGE apt %.1fs chrome=%s" % (time.time() - t, bool(sh("which google-chrome").stdout.strip())))

# ---------------- stage 2: python deps ----------------
t = time.time()
r = sh("pip install -q -U 'transformers[torch,audio]>=5.27.0' pillow requests", check=True)
log("STAGE pip %.1fs" % (time.time() - t))
log("transformers " + sh("python -c 'import transformers,torch;print(transformers.__version__,torch.__version__,torch.cuda.is_available())'").stdout.strip())

# ---------------- stage 3: code + audio ----------------
t = time.time()
sh("rm -rf /tmp/bot /tmp/res", check=True)
sh("git clone -q %s /tmp/bot" % BOT_REPO, check=True)
sh("git clone -q %s /tmp/res" % RES_REPO, check=True)
sh("curl -sL -o /tmp/lecture.m4a %s" % AUDIO_URL, check=True)
dur = sh("ffprobe -v error -show_entries format=duration -of csv=p=0 /tmp/lecture.m4a").stdout.strip()
log("STAGE setup %.1fs audio=%ss %s" % (time.time() - t, dur, sh("ls -la /tmp/lecture.m4a").stdout.strip()))

# ---------------- patch the engine call to the model's real processor API ----------------
PATCH = r'''
import pathlib, re
p = pathlib.Path("/tmp/bot/lecture.py")
src = p.read_text()
new = """def cohere_local(path):
    \"\"\"Cohere open weights, local, on the model's own transcription API.\"\"\"
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    if not _COHERE:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if dev == "cuda" else torch.float32
        _COHERE["proc"] = AutoProcessor.from_pretrained(COHERE_LOCAL_MODEL)
        _COHERE["model"] = AutoModelForSpeechSeq2Seq.from_pretrained(COHERE_LOCAL_MODEL, torch_dtype=dtype).to(dev)
        _COHERE["torch"] = torch
        _COHERE["dev"] = dev
        print(f"cohere local on {dev} ({dtype})", flush=True)
    torch, proc, model = _COHERE["torch"], _COHERE["proc"], _COHERE["model"]
    inp = proc.apply_transcription_request(audio=str(path), language="ar", transcript_mode="verbatim")
    inp = inp.to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        out = model.generate(**inp, return_alignment_logits=True)
    text = proc.decode(out.sequences, skip_special_tokens=True, audio_chunk_index=inp["audio_chunk_index"])
    if isinstance(text, (list, tuple)):
        text = text[0] if text else ""
    text = (text or "").strip()
    if not text:
        raise RuntimeError("cohere local: empty transcription")
    segs = [{"start": 0.0, "end": 0.0, "text": text}]
    try:
        ts = proc.align_word_timestamps(text, out.alignment_logits, inp["attention_mask"],
                                        language="ar", audio_chunk_index=inp["audio_chunk_index"])
        if isinstance(ts, (list, tuple)):
            ts = ts[0]
        words = ts["chunks"]
        lines, cur, t0w = [], [], None
        for w in words:
            st = float(w["timestamp"][0])
            if t0w is None:
                t0w = st
            cur.append(w["text"])
            if st - t0w >= 12:
                lines.append({"start": t0w, "end": st, "text": " ".join(cur)})
                cur, t0w = [], None
        if cur:
            lines.append({"start": t0w or 0.0, "end": float(words[-1]["timestamp"][1]), "text": " ".join(cur)})
        if lines:
            segs = lines
    except Exception as e:
        print("align skipped: %s" % str(e)[:150], flush=True)
    return {"segments": segs, "language": "ar", "engine": "cohere-local"}
"""
start = src.index("def cohere_local(path):")
end = src.index("def cohere_transcribe(path):")
src = src[:start] + new + "\n\n" + src[end:]
p.write_text(src)
print("patched cohere_local", flush=True)
'''
open("/tmp/patch_engine.py", "w").write(PATCH)
r = sh("python /tmp/patch_engine.py", check=True)
log("engine patch: " + (r.stdout + r.stderr).strip()[-200:])

# ---------------- env ----------------
K1 = sys.argv[1] if len(sys.argv) > 1 else ""
K2 = sys.argv[2] if len(sys.argv) > 2 else ""
os.environ.update({
    "GEMINI_API_KEY": K1,
    "GEMINI_KEYS": ",".join([k for k in (K1, K2) if k]),
    "COHERE_LOCAL": "1",
    "ASR_T1": "1",
    "T1_TOPIC": "Renal Anatomy",
    "T1_CHUNK": "600",
    "ASR_WORKERS": "1",
    "IMAGES": "1",
    "TERMGATE": "1",
    "WIN_WORKERS": "4",
    "PYTHONUNBUFFERED": "1",
})
env = dict(os.environ)
os.makedirs(OUT, exist_ok=True)

STAGES = {}
for mode in ("verbatim", "notes", "questions"):
    t = time.time()
    rc = stream([sys.executable, "-u", "lecture.py", "/tmp/lecture.m4a", OUT, "--mode", mode,
                 "--title", "Renal 8d"], cwd="/tmp/bot", env=env)
    STAGES[mode] = round(time.time() - t, 1)
    log("STAGE %s %.1fs rc=%d" % (mode, STAGES[mode], rc))

# ---------------- score ----------------
t = time.time()
sys.path.insert(0, "/tmp/res")
sys.path.insert(0, "/tmp/bot")
res = {}
try:
    import gemma_rerun as gr
    import termgate as tg
    cands = sorted([f for f in sh("find %s -name '*.txt' -size +2k" % OUT).stdout.split()])
    text, best = "", "none"
    for c in cands:
        d = open(c, encoding="utf-8", errors="replace").read()
        if len(d.split()) > len(text.split()):
            text, best = d, c
    raw = gr.canon_score(text)
    gated_text, glog = tg.repair(text, tg.load_table())
    gated = gr.canon_score(gated_text)
    unk = tg.unknown_english(gated_text, tg.sections_for("Renal Anatomy"))
    open(os.path.join(OUT, "gated.txt"), "w", encoding="utf-8").write(gated_text)
    res = {
        "transcript_file": best,
        "words": len(text.split()),
        "raw": raw["coverage"], "raw_inventions": raw["invention_count"],
        "gated": gated["coverage"], "gated_inventions": gated["invention_count"],
        "repairs": len(glog), "unknown_terms": len(unk),
        "unknown_sample": unk[:25],
        "raw_invented_sample": raw["invented"][:20],
        "missing_sample": raw["missing"][:20],
    }
    log("SCORE raw %s inv %d | gated %s inv %d | repairs %d | unknown %d"
        % (raw["coverage"], raw["invention_count"], gated["coverage"], gated["invention_count"], len(glog), len(unk)))
except Exception as e:
    log("SCORE failed: %s" % str(e)[:300])
log("STAGE score %.1fs" % (time.time() - t))

files = []
for f in sorted(sh("find %s -type f" % OUT).stdout.split()):
    files.append({"path": f, "kb": round(os.path.getsize(f) / 1024.0, 1)})

summary = {
    "total_seconds": round(time.time() - T0, 1),
    "stages": STAGES,
    "audio_seconds": dur,
    "scores": res,
    "files": files,
}
open(os.path.join(OUT, "run_summary.json"), "w").write(json.dumps(summary, indent=1, ensure_ascii=False))
print("RESULT " + json.dumps(summary, ensure_ascii=False), flush=True)
log("DONE")
