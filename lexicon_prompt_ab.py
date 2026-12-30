#!/usr/bin/env python3
"""A/B: the term task with the per-lecture active lexicon inside the prompt.

Two models, same six chunks, same prompt: the model may only answer with a term from the active set.
Resumable: every finished (model, chunk) is written to gate/prompt_ab/<model>-chunk<i>.json, and the
script exits when the wall clock reaches BUDGET_SECONDS so a killed call loses nothing.

Models: gemini-flash-lite-latest (the current production choice) and gemma-4-31b-it (the closest
reachable Gemma; gemma-3-27b-it is not on this API's model list).
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
os.environ.setdefault("GEMINI_API_KEY", "unused")
import gemma_rerun as G  # noqa: E402
import lexicon_gate as lg  # noqa: E402

KEY = pathlib.Path("/workspace/.secrets/gemini42.key").read_text().strip()
OUT = pathlib.Path("gate/prompt_ab")
CHUNKS = 6
SEEDS = ["urethra", "urinary bladder", "prostate", "penis", "sphincter", "ejaculatory"]
MODELS = os.environ.get("MODELS", "gemini-flash-lite-latest,gemma-4-31b-it").split(",")
PROMPT_MODE = os.environ.get("PROMPT_MODE", "lexicon")
BUDGET = float(os.environ.get("BUDGET_SECONDS", "100"))
START = time.time()


def chunks_of(text: str) -> list[str]:
    lines = [l for l in text.splitlines() if l.strip()]
    per = max(1, (len(lines) + CHUNKS - 1) // CHUNKS)
    return ["\n".join(lines[i:i + per]) for i in range(0, len(lines), per)]


def prompt(chunk: str, allowed: list[str]) -> str:
    if PROMPT_MODE == "plain":
        return G.term_prompt(chunk)
    return (
        "This is an Egyptian-Arabic medical lecture transcript. The lecturer says English medical "
        "terms aloud and the transcriber writes them in Arabic letters (بلادر = bladder).\n"
        "Allowed English terms: the only English you may answer with is a term from this list.\n"
        + "\n".join(allowed) + "\n\n"
        "List every Arabic-script word or phrase in the transcript below that is one of these English "
        "terms. If a word is not one of them, leave it out. Never guess.\n"
        'Answer with JSON only: {"terms":[{"arabic":"...","english":"..."}]}\n\n'
        "Transcript:\n" + chunk
    )


def call(model: str, text: str) -> str:
    body = json.dumps({"contents": [{"parts": [{"text": text}]}],
                       "generationConfig": {"temperature": 0, "maxOutputTokens": 8192}}).encode()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={KEY}"
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode())
    parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts).strip()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    text = pathlib.Path("audio_chain/transcript_dfn3.txt").read_text(encoding="utf-8").strip()
    chunks = chunks_of(text)
    active = lg.active_set(SEEDS, radius=250, cap=300)
    (OUT / f"active_set.json").write_text(json.dumps(active, ensure_ascii=False, indent=1), encoding="utf-8")
    for model in MODELS:
        for i, chunk in enumerate(chunks):
            f = OUT / f"{model}-{PROMPT_MODE}-chunk{i}.json"
            if f.exists():
                continue
            if time.time() - START > BUDGET:
                print("BUDGET_STOP", model, i, flush=True)
                return 0
            t0 = time.time()
            try:
                raw = call(model, prompt(chunk, active))
                pairs = G.parse_terms(raw)
                status = "ok"
            except Exception as e:
                raw, pairs, status = "", [], f"{type(e).__name__}: {str(e)[:120]}"
            f.write_text(json.dumps({"model": model, "chunk": i, "status": status,
                                     "seconds": round(time.time() - t0, 1),
                                     "proposed": len(pairs), "pairs": pairs, "raw": raw},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{model} chunk{i} {status} secs={round(time.time()-t0,1)} pairs={len(pairs)}", flush=True)
    print("ALL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
