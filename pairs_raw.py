#!/usr/bin/env python3
"""The raw pair lists from the two models, on the same six chunks of the locked transcript.

flash-lite goes through the same prompt and parser as the delivered layer (gemma_rerun). qwen goes
through Groq's OpenAI-compatible endpoint with the same prompt. Nothing is applied and nothing is
judged here: the output is only what each model proposed, one JSON per model, so a later step can
put the union in front of a judge and measure it.

  pairs_flash.json   {"model":..., "prompt":"gemma_rerun.term_prompt", "chunks":[{chunk, chars, pairs}]}
  pairs_qwen.json    same shape, plus "model" as Groq reported it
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

TRANSCRIPT = pathlib.Path(os.environ.get("TRANSCRIPT", "audio_chain/transcript_dfn3.txt"))
CHUNKS = int(os.environ.get("CHUNKS", "6"))
OUTDIR = pathlib.Path(os.environ.get("OUTDIR", "pairs"))
GROQ_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_URL = "https://api.groq.com/openai/v1"
MODEL_QWEN = os.environ.get("QWEN_MODEL", "").strip()


def chunks_of(text: str, n: int) -> list[str]:
    lines = [l for l in text.splitlines() if l.strip()]
    per = max(1, (len(lines) + n - 1) // n)
    return ["\n".join(lines[i:i + per]) for i in range(0, len(lines), per)]


def post(url: str, body: dict, key: str, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def gemini_call(prompt: str, key: str, model: str = "gemini-flash-lite-latest") -> str:
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 8192}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode())
    return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])


def groq_call(prompt: str, key: str, model: str) -> str:
    data = post(f"{GROQ_URL}/chat/completions",
                {"model": model, "temperature": 0, "max_tokens": 8000,
                 "messages": [{"role": "user", "content": prompt}]}, key)
    return (data.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""


def list_models(key: str) -> list[str]:
    req = urllib.request.Request(f"{GROQ_URL}/models", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        models = json.loads(r.read().decode()).get("data", [])
    return sorted(m.get("id", "") for m in models)


def pick_qwen(ids: list[str]) -> str:
    if MODEL_QWEN:
        return MODEL_QWEN
    qwen = [i for i in ids if "qwen" in i.lower()]
    if not qwen:
        raise RuntimeError("no qwen model offered by Groq")
    return qwen[0]


def run(name: str, call, model: str, chunks: list[str], key: str) -> dict:
    rows, failed = [], 0
    for i, ch in enumerate(chunks):
        raw = None
        for attempt in range(4):
            try:
                raw = call(G.term_prompt(ch), key)
                break
            except urllib.error.HTTPError as e:
                print(f"{name} chunk{i} HTTP {e.code} attempt {attempt + 1}", flush=True)
                time.sleep(8 if e.code in (429, 500, 502, 503, 504) else 2)
            except Exception as e:  # noqa: BLE001
                print(f"{name} chunk{i} error {type(e).__name__}: {e}", flush=True)
                time.sleep(3)
        pairs = G.parse_terms(raw) if raw else []
        if not pairs:
            failed += 1
        rows.append({"chunk": i, "chars": len(ch), "pairs": pairs, "raw_chars": len(raw or "")})
        print(f"{name} chunk{i} pairs={len(pairs)}", flush=True)
    return {"model": model, "prompt": "gemma_rerun.term_prompt", "failed_chunks": failed,
            "chunks": rows, "pairs_total": sum(len(r["pairs"]) for r in rows)}


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    text = TRANSCRIPT.read_text(encoding="utf-8").strip()
    chunks = chunks_of(text, CHUNKS)
    print(f"chunks={len(chunks)} sizes={[len(c) for c in chunks]}", flush=True)
    gkey = os.environ.get("GEMINI_API_KEY", "").strip()
    flash = run("flash", lambda p, k: gemini_call(p, k), "gemini-flash-lite-latest", chunks, gkey)
    (OUTDIR / "pairs_flash.json").write_text(json.dumps(flash, ensure_ascii=False, indent=1), encoding="utf-8")
    qwen = None
    if not GROQ_KEY:
        (OUTDIR / "qwen_error.json").write_text(json.dumps({"error": "no GROQ_API_KEY in the job"},
                                                           indent=1), encoding="utf-8")
    else:
        try:
            ids = list_models(GROQ_KEY)
            (OUTDIR / "groq_models.json").write_text(json.dumps(ids, indent=1), encoding="utf-8")
            print("GROQ MODELS " + json.dumps(ids), flush=True)
            model = pick_qwen(ids)
            print(f"qwen model {model}", flush=True)
            qwen = run("qwen", lambda p, k: groq_call(p, k, model), model, chunks, GROQ_KEY)
            (OUTDIR / "pairs_qwen.json").write_text(json.dumps(qwen, ensure_ascii=False, indent=1),
                                                    encoding="utf-8")
        except Exception as e:  # noqa: BLE001 - the reason has to land in the repo, not only the log
            print(f"QWEN FAILED {type(e).__name__}: {e}", flush=True)
            (OUTDIR / "qwen_error.json").write_text(
                json.dumps({"error": f"{type(e).__name__}: {e}"}, ensure_ascii=False, indent=1),
                encoding="utf-8")
    summary = {"flash": {"model": flash["model"], "pairs_total": flash["pairs_total"],
                         "failed_chunks": flash["failed_chunks"]},
               "qwen": ({"model": qwen["model"], "pairs_total": qwen["pairs_total"],
                         "failed_chunks": qwen["failed_chunks"]} if qwen else "failed, see qwen_error.json"),
               "chunks": len(chunks)}
    (OUTDIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SUMMARY " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
