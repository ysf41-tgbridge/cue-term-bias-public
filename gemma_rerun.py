#!/usr/bin/env python3
"""The locked term layer (6 chunks, restore wording, every pair applied, no filter, no review) plus
the canonical 155-term measure and the constrained reviewer's flag counts, self-contained."""
from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

KEY = os.environ["GEMINI_API_KEY"].strip()
MODEL = os.environ.get("MODEL", "gemma-4-31b-it")
CHUNKS = int(os.environ.get("CHUNKS", "6"))
MAX_OUT = int(os.environ.get("MAX_OUT", "4096"))
BUDGET = float(os.environ.get("BUDGET_SECONDS", "2400"))
CALL_TIMEOUT = float(os.environ.get("CALL_TIMEOUT", "300"))
TRANSCRIPT = pathlib.Path(os.environ.get("TRANSCRIPT", "audio_chain/transcript_dfn3.txt"))
OUTDIR = pathlib.Path(os.environ.get("OUTDIR", "out"))
START = time.time()

CLITICS = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ل", "ب", "ف")
EDGE = "\u060c\u061f.,:;!()[]{}\"'\u00ab\u00bb\u2026-\u2014"


def term_prompt(transcript: str) -> str:
    return (
        "This is an Egyptian-Arabic medical lecture transcript. Some English medical terms are written in Arabic letters, "
        "for example اليوريا is urea and الكرياتينين is creatinine.\n"
        "List every Arabic-script word or phrase in the transcript that is such a loanword, with its standard English form.\n"
        "Ordinary Arabic words are not loanwords and must be left out. Never guess: if you are not sure, leave it out.\n"
        "Answer with JSON only: {\"terms\":[{\"arabic\":\"...\",\"english\":\"...\"}]}\n\n"
        "Transcript:\n" + transcript
    )


def parse_terms(raw: str) -> list:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group())
    except Exception:
        return []
    out = []
    for item in data.get("terms", []):
        ar = str(item.get("arabic", "")).strip()
        en = str(item.get("english", "")).strip()
        if ar and en:
            out.append({"arabic": ar, "english": en})
    return out


def _split_edges(tok: str):
    core = tok.strip(EDGE)
    if not core:
        return tok, "", ""
    i = tok.index(core)
    return tok[:i], core, tok[i + len(core):]


AR_VARIANTS = str.maketrans({"\u0623": "\u0627", "\u0625": "\u0627", "\u0622": "\u0627",
                             "\u0649": "\u064A", "\u0629": "\u0647", "\u0671": "\u0627",
                             "\u0640": None})
DIACRITICS = re.compile(r"[\u064B-\u0652\u0670]")


def _norm(word: str) -> str:
    w = DIACRITICS.sub("", word).translate(AR_VARIANTS)
    w = re.sub(r"(\u064A)\1+", "\u064A", w)
    w = re.sub(r"(\u0648)\1+", "\u0648", w)
    return w


def match_token(core: str, ar: str):
    core, ar = _norm(core), _norm(ar)
    if core == ar:
        return ""
    for c in CLITICS:
        if core == c + ar:
            return c
    if ar.startswith("ال"):
        stem = ar[2:]
        for c in ("وال", "بال", "كال", "فال", "لل"):
            if core == c + stem:
                return c
        if core == "ل" + ar[1:]:
            return "ل"
        if core == stem:
            return ""
    return None


def match_words(window, ar):
    words = [_norm(w) for w in ar.split()]
    window = [_norm(w) for w in window]
    if len(window) != len(words):
        return None
    if len(words) == 1:
        return match_token(window[0], words[0])
    first = window[0]
    pre = None
    if first == words[0]:
        pre = ""
    else:
        for c in CLITICS:
            if first == c + words[0]:
                pre = c
                break
        if pre is None and words[0].startswith("ال"):
            stem = words[0][2:]
            for c in ("وال", "بال", "كال", "فال", "لل"):
                if first == c + stem:
                    pre = c
                    break
            if pre is None and first == "ل" + words[0][1:]:
                pre = "ل"
            if pre is None and first == stem:
                pre = ""
    if pre is None:
        return None
    for k in range(1, len(words)):
        if window[k] != words[k]:
            return None
    return pre


def apply_terms(text: str, pairs):
    tokens = text.split(" ")
    log = []
    for p in sorted(pairs, key=lambda x: len(str(x["arabic"]).split()), reverse=True):
        ar, en = p["arabic"], p["english"]
        n = max(1, len(ar.split()))
        hits = 0
        i = 0
        while i < len(tokens):
            lead, core, _t = _split_edges(tokens[i])
            if core and i + n <= len(tokens):
                window = [core] + [_split_edges(t)[1] for t in tokens[i + 1:i + n]]
                pre = match_words(window, ar)
                if pre is not None:
                    last_trail = _split_edges(tokens[i + n - 1])[2]
                    tokens[i:i + n] = [lead + pre + en + last_trail]
                    hits += 1
                    i += 1
                    continue
            i += 1
        log.append({**p, "applied": bool(hits), "count": hits})
    return " ".join(tokens), log


def call(prompt: str) -> str:
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}],
                       "generationConfig": {"temperature": 0, "maxOutputTokens": MAX_OUT}}).encode()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={KEY}"
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=CALL_TIMEOUT) as resp:
        data = json.loads(resp.read().decode())
    parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts).strip()


def call_until(prompt: str, label: str):
    attempt = 0
    while time.time() - START < BUDGET:
        attempt += 1
        t0 = time.time()
        try:
            raw = call(prompt)
            print(f"{label} OK attempt={attempt} secs={round(time.time() - t0, 1)} chars={len(raw)}", flush=True)
            return raw
        except urllib.error.HTTPError as e:
            print(f"{label} attempt={attempt} HTTP {e.code} secs={round(time.time() - t0, 1)}", flush=True)
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except Exception as e:
            print(f"{label} attempt={attempt} {type(e).__name__} secs={round(time.time() - t0, 1)}", flush=True)
        time.sleep(15)
    print(f"{label} BUDGET_EXHAUSTED", flush=True)
    return None


LATIN = re.compile(r"[A-Za-z][A-Za-z\-]{1,}")
FUNCTION = set("""
a an the and or but if then than so not no yes is are was were be been being am do does did
we you they he she it i his her their our your my me us them this that these those
in on at by for from with without into onto over under about after before between during
of to as also can could may might must should would will shall have has had there here
which who whom what when where why how all any both each few more most other some such
only own same very just too much many every either neither one two three first second third
say said says like well get got make made take taken put give given see seen know known
now then again still even back down up out off again once twice
""".split())
CANON = """
anatomy urethra urethral urinary bladder neck internal external sphincter prostatic membranous
penile penis male female meatus orifice opening passage tube hollow thin muscular muscle muscles
smooth skeletal skeleton straight narrow narrowest floor pelvic pelvis perineal diaphragm membrane
iliac inguinal obturator saphenous pudendal vesical vesicle venous vein veins arterial artery arteries
lymph lymphatic drainage node nodes supply blood nerve nerves nervous sympathetic parasympathetic
somatic voluntary involuntary ejaculatory ejaculation ejaculate duct ducts deferens vas seminal semen
prostate erection micturition catheterization infection cystic alkaline fluid urine viscera uterus
uterine clitoris anus head body wall position expansion dilatation congested embedded attracted
susceptible longest deep superficial lateral oblique forward outside control mechanics range
difference connect connected implants reductive bulbous navicular fossa glans corpus spongiosum
vestibule vagina vaginal pre-prostatic anatomy anatomical microbiology pathology gland glands
infection inflammation septum fascia ligament tendon catheter stricture rupture trauma
part parts branch branches inferior function dilated openings bacteria mucosa epididymis perineum
corpora plexus pouch bulb analogue cavernosum
""".split()
ALIAS = {
    "podendral": "pudendal", "podental": "pudendal", "podontal": "pudendal",
    "physical": "vesical", "infero-physic": "vesical", "infravysical": "vesical",
    "veicular": "vesical", "infero-vesicle": "vesicle",
    "seconding": "sphincter", "sphingy": "sphincter", "sickening": "sphincter",
    "micturation": "micturition", "prostata": "prostate", "ventriculum": "ventricle",
    "arterias": "arteries", "narwist": "narrowest", "nerv": "nerve", "venous": "venous",
    "l-urinary": "urinary", "re-prostatic": "prostatic",
}
CANON_SET = set(CANON)
CANON_ALIAS = set(ALIAS) | CANON_SET


def canon_form(tok):
    return ALIAS.get(tok, tok)


def canon_score(text):
    toks = [w.strip("-").lower() for w in LATIN.findall(text)]
    hits = sorted({canon_form(t) for t in toks} & CANON_SET)
    missing = sorted(CANON_SET - {canon_form(t) for t in toks})
    invented = sorted({t for t in toks if t not in CANON_ALIAS and t not in FUNCTION and len(t) >= 3})
    return {"coverage": f"{len(hits)}/{len(CANON_SET)}", "matched": len(hits), "of": len(CANON_SET),
            "invention_count": len(invented), "invented": invented, "missing": missing}


def english_words():
    for p in ("/usr/share/hunspell/en_US.dic", "/usr/share/myspell/en_US.dic"):
        path = pathlib.Path(p)
        if path.exists():
            words = set()
            for line in path.read_text(encoding="latin-1").splitlines():
                w = line.split("/")[0].strip().lower()
                if w and w.isalpha():
                    words.add(w)
            return words, p
    return set(), None


def edit_distance(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def flag_counts(text, rows):
    en, dic = english_words()
    canon_forms = CANON_SET | set(ALIAS) | set(ALIAS.values())
    proposed = set()
    for row in rows:
        for p in row["pairs"]:
            e = (p.get("english") or "").strip().lower()
            if e:
                proposed.add(e)
    transcript_forms = {w.lower() for w in LATIN.findall(text)}
    candidates = sorted(canon_forms | proposed | transcript_forms)
    flag_a = [p for row in rows for p in row["pairs"] if (p.get("arabic") or "").strip() in text]
    seen = {}
    for w in re.findall(r"[A-Za-z][A-Za-z'\-]{2,}", text):
        seen[w.lower()] = seen.get(w.lower(), 0) + 1
    flag_b_applied, flag_b_marked = [], []
    for tok in sorted(seen):
        if tok in canon_forms or tok in en or tok in proposed or len(tok) < 5:
            continue
        tol = 2 if len(tok) >= 9 else 1
        near = [c for c in candidates if c != tok and edit_distance(tok, c) <= tol and c not in en]
        (flag_b_applied if len(near) == 1 else flag_b_marked).append(tok)
    return {"english_lexicon": dic, "flag_a_spans": len(flag_a),
            "flag_b_applied": len(flag_b_applied), "flag_b_marked": len(flag_b_marked),
            "spans_flagged": len(flag_a) + len(flag_b_marked), "flag_b_marked_tokens": flag_b_marked}


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    text = TRANSCRIPT.read_text(encoding="utf-8").strip()
    lines = [l for l in text.splitlines() if l.strip()]
    per = max(1, (len(lines) + CHUNKS - 1) // CHUNKS)
    chunks = ["\n".join(lines[i:i + per]) for i in range(0, len(lines), per)]
    print(f"model={MODEL} chunks={len(chunks)} sizes={[len(c) for c in chunks]} budget={BUDGET}s", flush=True)
    rows, fixed = [], []
    for i, chunk in enumerate(chunks):
        raw = call_until(term_prompt(chunk), f"CHUNK{i}")
        if raw is None:
            print("ABORT budget exhausted before all chunks", flush=True)
            break
        pairs = parse_terms(raw)
        out, log = apply_terms(chunk, pairs)
        fixed.append(out)
        rows.append({"chunk": i, "chars": len(chunk), "raw_chars": len(raw), "proposed": len(pairs),
                     "applied": sum(1 for l in log if l["applied"]), "json_ok": bool(pairs), "pairs": pairs})
        print(f"CHUNK{i} proposed={len(pairs)} applied={rows[-1]['applied']}", flush=True)
        (OUTDIR / f"chunk{i}.raw").write_text(raw, encoding="utf-8")
    if len(fixed) != len(chunks):
        print("INCOMPLETE " + json.dumps({"chunks_done": len(fixed), "of": len(chunks)}), flush=True)
        return 1
    joined = "\n".join(fixed)
    (OUTDIR / "transcript_final.txt").write_text(joined + "\n", encoding="utf-8")
    layer_summary = {"model": MODEL, "chunks": len(chunks), "prompt": "restore", "filter": "none",
                     "review": "off", "pairs_proposed": sum(r["proposed"] for r in rows),
                     "pairs_applied": sum(r["applied"] for r in rows),
                     "chars_in": len(text), "chars_out": len(joined),
                     "seconds": round(time.time() - START, 1)}
    (OUTDIR / "layer_final.json").write_text(json.dumps({"summary": layer_summary, "rows": rows},
                                                        ensure_ascii=False, indent=1), encoding="utf-8")
    score = canon_score(joined)
    base = canon_score(text)
    flags = flag_counts(joined, rows)
    result = {"layer": layer_summary, "baseline": {k: base[k] for k in ("coverage", "invention_count")},
              "after": score, "flags": flags,
              "chunk_rows": [{k: r[k] for k in ("chunk", "proposed", "applied", "json_ok")} for r in rows]}
    (OUTDIR / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("RESULT_JSON " + json.dumps({k: result[k] for k in ("layer", "baseline", "after", "flags")},
                                      ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
