#!/usr/bin/env python3
"""Full lecture through the real pipeline on a Colab GPU, with a wall clock on every stage.

v2 of the runner: the term layer is cut down to the parent's three asks —
 1. the skeptic/verdict pass is batched (80 proposals per call, compact {"drop":[ids]} output)
    instead of 20 per call with a full verdict object each,
 2. the truncation retries are gone: the verdict output is a few integers, so nothing is cut off,
 3. the glossary is built from the topic alone, in a background process that overlaps the ASR,
and the three proposers run side by side instead of one after another.
Notes and questions reuse the verbatim transcript (lecture.py --transcript), so the ASR and the
term layer run once per lecture, not three times.
"""
import json
import os
import re
import subprocess
import sys
import time

T0 = time.time()
AUDIO_URL = os.environ.get("AUDIO_URL") or "https://raw.githubusercontent.com/ysf41-tgbridge/cue-term-bias-public/main/renal8d_full.m4a"
BOT_REPO = "https://github.com/ysf41-tgbridge/cue-term-bias-public.git".replace("cue-term-bias-public", "tg-drive-bridge")
RES_REPO = "https://github.com/ysf41-tgbridge/cue-term-bias-public.git"
OUT = "/tmp/out"
GLOSS = "/tmp/glossary.json"

MARKS = {}
MARK_RE = [
    ("asr_start", re.compile(r"STAGE 2 transcribe 0/")),
    ("asr_end", re.compile(r"STAGE 2 transcribe \d+/\d+\s*$")),
    ("model_ready", re.compile(r"cohere local on")),
    ("glossary", re.compile(r"v3: (course|glossary from prebuilt)")),
    ("restore", re.compile(r"v3: restoration applied")),
    ("consensus", re.compile(r"v3: consensus edits")),
    ("organise", re.compile(r"STAGE 3 organise")),
    ("build", re.compile(r"STAGE 4 build")),
]


def log(msg):
    print("[[%7.1f]] %s" % (time.time() - T0, msg), flush=True)


def sh(cmd, check=False):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode and check:
        log("FAILED rc=%d: %s\n%s" % (r.returncode, cmd[:140], (r.stdout + r.stderr)[-600:]))
    return r


def stream(cmd, cwd=None, env=None, tag=""):
    """Run a command and stamp every output line with the elapsed seconds."""
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        el = time.time() - T0
        print("[[%7.1f]] %s" % (el, line.rstrip()), flush=True)
        for name, rx in MARK_RE:
            if rx.search(line):
                MARKS.setdefault(tag + name, round(el, 1))
    p.wait()
    return p.returncode


# ---------------- stage 0: host ----------------
log("host: " + sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader").stdout.strip())
log("python " + sys.version.split()[0])

# ---------------- stage 1: system packages ----------------
t = time.time()
sh("apt-get -qq update")
sh("apt-get -qq install -y --no-install-recommends ffmpeg poppler-utils fonts-dejavu-core fonts-noto-core")
sh("curl -sL -o /tmp/chrome.deb https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb")
sh("apt-get -qq install -y /tmp/chrome.deb")
log("STAGE apt %.1fs chrome=%s" % (time.time() - t, bool(sh("which google-chrome").stdout.strip())))

# ---------------- stage 2: python deps ----------------
t = time.time()
sh("pip install -q -U 'transformers[torch,audio]>=5.27.0' pillow requests")
log("STAGE pip %.1fs" % (time.time() - t))
log("transformers " + sh("python -c 'import transformers,torch;print(transformers.__version__,torch.__version__,torch.cuda.is_available())'").stdout.strip())

# ---------------- stage 3: code + audio ----------------
t = time.time()
sh("rm -rf /tmp/bot /tmp/res /tmp/out /tmp/glossary.json")
sh("git clone -q %s /tmp/bot" % BOT_REPO)
sh("git clone -q %s /tmp/res" % RES_REPO)
sh("curl -sL -o /tmp/lecture.m4a %s" % AUDIO_URL)
dur = sh("ffprobe -v error -show_entries format=duration -of csv=p=0 /tmp/lecture.m4a").stdout.strip()
log("STAGE setup %.1fs audio=%ss" % (time.time() - t, dur))

# ---------------- patch 1: the engine call uses the model's own transcription API ----------------
PATCH_ENGINE = r'''
import pathlib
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

# ---------------- patch 2: the term layer ----------------
V3_TAIL = r'''

# ---------------- fast term layer (added for the GPU run) ----------------
import threading
from concurrent.futures import ThreadPoolExecutor

# The free Gemini tier punishes bursts: every call goes through this gate so at most two are in
# flight, and thinking is set to low so the output budget is spent on the answer, not on reasoning
# (a medium-thinking call on a 12k budget was being cut off mid-JSON, which is what forced the
# truncation retries in the first place).
_GEM_SEM = threading.Semaphore(2)

def gem(prompt, body, mo=30000, think="low", tries=2):
    """Same retry rule as v3.groq: a failed call is re-sent once rather than silently deleting the
    proposer's contribution. This function is what the GPU run actually uses, so the retry has to
    live here too, not only in v3.py."""
    last = ""
    for a in range(tries):
        with _GEM_SEM:
            try:
                return lecture.gemini_json(prompt, body, max_out=mo, think=think)
            except Exception as e:
                last = str(e)[:120]
                print("v3 gemini call failed (try %d/%d):" % (a + 1, tries), last, flush=True)
        if a + 1 < tries: time.sleep(2)
    return {}

def _par2(fns):
    """Two independent proposers side by side; a failed step yields {}."""
    out = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(f) for f in fns]
        for f in futs:
            try:
                out.append(f.result())
            except Exception as e:
                print("v3 parallel step failed:", str(e)[:120], flush=True)
                out.append({})
    return out

def build_glossary_topic(topic_hint):
    """The glossary needs the TOPIC, not the transcript: build it from the topic alone, two calls at a time."""
    def one(f):
        r = groq("List up to 110 exact English medical terms in standard textbook spelling (lowercase unless proper noun) that a medical lecture on %r could use. Focus: %s. Only terms you are sure exist in standard textbooks; no explanations. Return JSON {\"terms\":[str]}." % (topic_hint, f))
        return [x.strip().lower() for x in (r.get("terms") or []) if isinstance(x, str) and 3 <= len(x) <= 45]
    terms = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        for lst in ex.map(lambda f: one(f), FOC):
            terms += lst
    terms = list(dict.fromkeys(terms))
    r = groq("These English terms were already listed for a lecture on %r: %s. List up to 150 MORE exact textbook terms a lecturer on this topic could say that are NOT in that list. Return JSON {\"terms\":[str]}." % (topic_hint, "; ".join(terms[:300])))
    terms += [x.strip().lower() for x in (r.get("terms") or []) if isinstance(x, str) and 3 <= len(x) <= 45]
    return list(dict.fromkeys(terms))

def _full_spans(n, size=120, cap=6):
    """Part boundaries for the whole-transcript proposer: ~120 lines a part, at most 6 parts."""
    parts = min(max(1, (n + size - 1) // size), cap)
    size = (n + parts - 1) // parts
    return [(i, min(n, i + size)) for i in range(0, n, size)]

def fullctx(text, hint):
    """One call for a short lecture, several for a long one. A single call on a 50-minute transcript
    collapsed to a handful of proposals (7 on Renal 8e against 117 on 8d), so the transcript is split
    and each part is tagged: the per-proposer counts then show full1, full2, ... instead of one full."""
    lines = text.split("\n"); spans = _full_spans(len(lines)); props = []
    for k, (a, b) in enumerate(spans):
        body = "\n".join("%d|%s" % (i, TS.sub("", lines[i])) for i in range(a, b))
        part = "" if len(spans) == 1 else " This is part %d of %d of the transcript and line numbers are global; only propose fixes for lines in this part." % (k + 1, len(spans))
        r = gem("This is a noisy ASR transcript (Egyptian Arabic with English medical terms) of ONE medical lecture." + part + " Use your understanding of the lecture to find English medical terms that the ASR wrote in Arabic letters or garbled, and give the exact standard English term. Rules: span copied EXACTLY from the line, 1-3 consecutive words; only genuine English medical terms that the lecturer evidently said; never translate ordinary Arabic words; never add content that was not said; skip when unsure. Possible terms (hint only): " + "; ".join(hint[:250]) + ". Return JSON {\"edits\":[{\"line\":int,\"span\":str,\"english\":str}]}.", body, 30000, think="medium")
        tag = "full" if len(spans) == 1 else "full%d" % (k + 1)
        props += [(tag, str(e["span"]).strip(), str(e["english"]).strip().lower()) for e in (r.get("edits") or []) if isinstance(e, dict) and "span" in e and "english" in e]
    print("v3: full-context parts", [b - a for a, b in spans], flush=True)
    return props

_orig_build_glossary = build_glossary

def build_glossary(text, topic_hint, prior):
    f = os.environ.get("V3_GLOSSARY_FILE")
    if f and os.path.exists(f):
        try:
            d = json.loads(open(f, encoding="utf-8").read())
            terms = list(d.get("terms") or [])
            if terms:
                print("v3: glossary from prebuilt file", len(terms), flush=True)
                return d.get("topic") or {"course": "anatomy", "topic": topic_hint}, terms, terms
        except Exception as e:
            print("v3 glossary file failed:", str(e)[:100], flush=True)
    return _orig_build_glossary(text, topic_hint, prior)

UNVETTED = [0]   # proposals kept without a skeptic verdict: never count these as vetted

def _verdicts(items):
    """Skeptic pass: 80 proposals per call, a few integers back, one call at a time. A batch that
    cannot be reviewed is kept (dropping it would silently lose the proposer's work), so every kept
    proposal is counted here and the count goes into the RESULT line."""
    if not items:
        return set()
    drops = set()
    for i in range(0, len(items), 80):
        batch = items[i:i + 80]
        payload = [{"id": it["id"], "span": it["span"], "english": it["english"], "ctx": (it["context"] or "")[:150]} for it in batch]
        r = gem("Reject any proposal where the span is not really a rendering of that English term in its line, or that invents words the lecturer did not say. Be strict. Return JSON {\"drop\":[id,...]} listing ONLY the ids to reject. Proposals:\n" + json.dumps(payload, ensure_ascii=False), "(medical lecture)", 5000)
        if not r:
            UNVETTED[0] += len(batch)
            print("verdict batch failed, keeping its", len(batch), "proposals UNVETTED (total", UNVETTED[0], ")", flush=True)
            continue
        drops |= {int(x) for x in (r.get("drop") or []) if str(x).lstrip("-").isdigit()}
    return {it["id"] for it in items} - drops

def debate(text, topic):
    lines = text.split("\n"); n = len(lines); seg = (n + 2) // 3
    expert = str(topic.get("expert") or "medical educator")
    tp = gem("Read this ASR transcript of a medical lecture. Return JSON {\"topic\":str,\"expert\":str} where expert is the specific specialist who would teach it (e.g. 'renal physiologist').", "\n".join(lines[:60]), 1500)
    expert = str(tp.get("expert") or expert)[:60]
    eds = []
    for a in range(0, n, seg):
        sb = "\n".join("%d|%s" % (i, TS.sub("", lines[i])) for i in range(a, min(n, a + seg)))
        r = gem("You are a " + expert + ". Propose fixes: English medical terms the ASR wrote in Arabic letters or garbled, in these lines (line numbers are global). Span copied EXACTLY from the line (1-3 words), exact standard English term, never add unsaid content. Return JSON {\"edits\":[{\"line\":int,\"span\":str,\"english\":str}]}.", sb, 24000, think="medium")
        eds += [e for e in (r.get("edits") or []) if isinstance(e, dict) and "span" in e and "english" in e and "line" in e]
    items = []
    for k, e in enumerate(eds):
        try:
            i = int(e["line"])
            items.append({"id": k, "span": str(e["span"]), "english": str(e["english"]), "context": lines[i] if 0 <= i < n else ""})
        except Exception:
            pass
    keep = _verdicts(items)
    return [("deb", it["span"].strip(), it["english"].strip().lower()) for it in items if it["id"] in keep]
'''

PATCH_V3 = (
    "import pathlib, py_compile\n"
    "p = pathlib.Path('/tmp/bot/v3.py')\n"
    "src = p.read_text()\n"
    "old = '        props = detector(t1) + fullctx(t1, gl) + debate(t1, topic)'\n"
    "new = '        props = sum(_par2([lambda: detector(t1), lambda: fullctx(t1, gl), lambda: debate(t1, topic)]), [])'\n"
    "assert old in src, 'proposer line not found'\n"
    "src = src.replace(old, new)\n"
    "src += r'''" + V3_TAIL + "'''\n"
    "p.write_text(src)\n"
    "py_compile.compile(str(p), doraise=True)\n"
    "print('patched v3 term layer', flush=True)\n"
)

MKGLOSS = r'''
import json, os, sys
sys.path.insert(0, "/tmp/bot")
import lecture, v3
topic = os.environ.get("T1_TOPIC", "")
terms = v3.build_glossary_topic(topic)
json.dump({"topic": {"course": "anatomy", "topic": topic}, "terms": terms}, open("/tmp/glossary.json", "w"))
print("glossary ready", len(terms), flush=True)
'''

open("/tmp/patch_engine.py", "w").write(PATCH_ENGINE)
r = sh("python /tmp/patch_engine.py", check=True)
log("engine patch: " + (r.stdout + r.stderr).strip()[-200:])

# Cohere only: the Whisper path is removed from the pipeline itself, not just left unused
sh("wget -qO /tmp/patch_nowhisper.py https://raw.githubusercontent.com/ysf41-tgbridge/cue-term-bias-public/main/colab/patch_nowhisper.py")
r = sh("python /tmp/patch_nowhisper.py", check=True)
log("whisper removal: " + (r.stdout + r.stderr).strip()[-200:])

open("/tmp/patch_v3.py", "w").write(PATCH_V3)
r = sh("python /tmp/patch_v3.py", check=True)
log("v3 patch: " + (r.stdout + r.stderr).strip()[-300:])
open("/tmp/mkgloss.py", "w").write(MKGLOSS)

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
    "IMAGES": "0",
    "TERMGATE": "1",
    "WIN_WORKERS": "4",
    "V3_GLOSSARY_FILE": GLOSS,
    "PYTHONUNBUFFERED": "1",
})
env = dict(os.environ)
os.makedirs(OUT, exist_ok=True)

# ---------------- stage 4: the glossary is built while the ASR runs ----------------
gl = subprocess.Popen([sys.executable, "-u", "/tmp/mkgloss.py"], cwd="/tmp/bot", env=env,
                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
log("glossary prebuild started (overlaps the ASR)")

STAGES = {}
t = time.time()
rc = stream([sys.executable, "-u", "lecture.py", "/tmp/lecture.m4a", OUT, "--mode", "verbatim",
             "--title", "Renal 8d", "--nofigs"], cwd="/tmp/bot", env=env, tag="v:")
STAGES["verbatim"] = round(time.time() - t, 1)
log("STAGE verbatim %.1fs rc=%d" % (STAGES["verbatim"], rc))
try:
    gout, _ = gl.communicate(timeout=180)
    log("glossary prebuild: " + (gout or "").strip()[-200:])
except Exception as e:
    log("glossary prebuild still running: %s" % str(e)[:80])

# notes and questions reuse the verbatim transcript: no second ASR, no second term layer
transcript = os.path.join(OUT, "lecture.transcript.txt")
have_t = os.path.exists(transcript) and os.path.getsize(transcript) > 2000
log("reusing transcript for notes/questions: %s" % have_t)

_stages = [x.strip() for x in (os.environ.get("STAGES") or "verbatim,notes,questions").split(",") if x.strip()]
for mode in [m for m in ("notes", "questions") if m in _stages]:
    t = time.time()
    cmd = [sys.executable, "-u", "lecture.py", "/tmp/lecture.m4a", OUT, "--mode", mode, "--title", "Renal 8d", "--nofigs"]
    if have_t:
        cmd += ["--transcript", transcript]
    rc = stream(cmd, cwd="/tmp/bot", env=env, tag=mode + ":")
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
    # score the FINAL transcript (after the term layer and the gate), never the raw first pass
    final = os.path.join(OUT, "lecture.transcript.txt")
    cands = [final] if os.path.exists(final) else sorted(sh("find %s -name '*.txt' -size +2k" % OUT).stdout.split())
    text, best = "", "none"
    for c in cands:
        d = open(c, encoding="utf-8", errors="replace").read()
        if len(d.split()) > len(text.split()):
            text, best = d, c
    raw = gr.canon_score(text)
    gated_text, glog2 = tg.repair(text, tg.load_table())
    gated = gr.canon_score(gated_text)
    unk = tg.unknown_english(gated_text, tg.sections_for("Renal Anatomy"))
    open(os.path.join(OUT, "gated.txt"), "w", encoding="utf-8").write(gated_text)
    res = {
        "transcript_file": best, "words": len(text.split()),
        "raw": raw["coverage"], "raw_inventions": raw["invention_count"],
        "gated": gated["coverage"], "gated_inventions": gated["invention_count"],
        "repairs": len(glog2), "unknown_terms": len(unk), "unknown_sample": unk[:20],
        "raw_invented_sample": raw["invented"][:20], "missing_sample": raw["missing"][:20],
    }
    try:
        _v3 = json.loads(open(os.path.join(OUT, "lecture.v3_log.json"), encoding="utf-8").read())
        res["unvetted_proposals"] = _v3.get("unvetted")
    except Exception as e:
        res["unvetted_proposals"] = None
        log("v3 log unreadable: %s" % str(e)[:120])
    log("UNVETTED proposals kept without a skeptic verdict: %s" % res.get("unvetted_proposals"))
    log("SCORE raw %s inv %d | gated %s inv %d | repairs %d | unknown %d"
        % (raw["coverage"], raw["invention_count"], gated["coverage"], gated["invention_count"], len(glog2), len(unk)))
except Exception as e:
    log("SCORE failed: %s" % str(e)[:300])
log("STAGE score %.1fs" % (time.time() - t))

# ---------------- stage marks ----------------
marks = dict(MARKS)
def span(a, b):
    if a in marks and b in marks:
        return round(marks[b] - marks[a], 1)
    return None
files = [{"path": f, "kb": round(os.path.getsize(f) / 1024.0, 1)}
         for f in sorted(sh("find %s -type f" % OUT).stdout.split())]
summary = {
    "total_seconds": round(time.time() - T0, 1),
    "stages": STAGES,
    "asr_block_seconds": span("v:asr_start", "v:asr_end"),
    "term_layer_seconds": span("v:glossary", "v:consensus"),
    "marks": marks,
    "audio_seconds": dur,
    "scores": res,
    "unvetted_proposals": res.get("unvetted_proposals"),
    "files": files,
}
open(os.path.join(OUT, "run_summary.json"), "w").write(json.dumps(summary, indent=1, ensure_ascii=False))
print("RESULT " + json.dumps(summary, ensure_ascii=False), flush=True)
log("DONE")
