#!/usr/bin/env python3
"""Ask one local instruct model, through Ollama, for the Arabic-rendered English terms in a
Cohere transcript, put them in with the same layer code, and score with the frozen scorer.

One model per invocation, so the memory footprint is one model at a time. The transcripts are
the ones Cohere produced in run 52563735517, committed next to this script, so every model in
the ladder sees exactly the same input.

Usage: python llm_terms.py <ollama-model-tag> <outdir>
"""
import json
import pathlib
import re
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "open_pipeline"))
sys.path.insert(0, str(HERE / "eval_set_20261229"))

import open_pipeline as layer  # noqa: E402  (apply_terms, parse_terms, score_frozen)

ENDPOINT = "http://127.0.0.1:11434/api/chat"


def prompt_for(transcript: str) -> str:
    """The same prompt the 4B baseline has been using, plus an explicit 'unsure' list."""
    return (
        "This is an Egyptian-Arabic medical lecture transcript. Some English medical terms are written in Arabic letters, "
        "for example اليوريا is urea and الكرياتينين is creatinine.\n"
        "List every Arabic-script word or phrase in the transcript that is such a loanword, with its standard English form.\n"
        "Ordinary Arabic words are not loanwords and must be left out. Never guess: if you are not sure, leave it out.\n"
        "Also list in \"unsure\" any word you suspect is a loanword but are not sure about.\n"
        "Answer with JSON only: {\"terms\":[{\"arabic\":\"...\",\"english\":\"...\"}],\"unsure\":[\"...\"]}\n\n"
        "Transcript:\n" + transcript
    )


def ask(model: str, prompt: str) -> tuple[dict, float]:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0, "seed": 42, "num_ctx": 8192},
    }).encode()
    req = urllib.request.Request(ENDPOINT, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as resp:
        data = json.loads(resp.read().decode())
    return data, time.time() - t0


def unsure_of(content: str) -> list[str]:
    m = re.search(r'"unsure"\s*:\s*\[(.*?)\]', content, re.S)
    if not m:
        return []
    return [s.strip().strip('"') for s in m.group(1).split(",") if s.strip().strip('"')]


def pack(s: dict) -> dict:
    return {"recall": s["terms"]["recall"], "similarity": s["coverage"]["similarity_ratio"],
            "false_additions": s["terms"]["false_additions"],
            "false_addition_count": s["terms"]["false_addition_count"],
            "missing": s["terms"]["missing"]}


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print("usage: llm_terms.py <model-tag> <outdir>", flush=True)
        return 2
    model, outdir = argv[1], pathlib.Path(argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    clips = [
        ("clip1", HERE / "cohere_clip1.txt", HERE / "engine_pilot_20261229" / "renal_reference.txt"),
        ("clip2", HERE / "cohere_clip2.txt", HERE / "clip2_flow_reference.txt"),
    ]
    results = []
    for tag, txt, ref in clips:
        if not txt.exists() or not ref.exists():
            print("SKIP", tag, txt.exists(), ref.exists(), flush=True)
            continue
        base = txt.read_text(encoding="utf-8").strip()
        reference = ref.read_text(encoding="utf-8")
        raw, secs = ask(model, prompt_for(base))
        content = (raw.get("message") or {}).get("content", "")
        pairs = layer.parse_terms(content)
        with_terms, log = layer.apply_terms(base, pairs)
        (outdir / f"{model.replace(':','_')}_{tag}_terms.txt").write_text(with_terms + "\n", encoding="utf-8")
        s0, s1 = layer.score_frozen.score(base, reference), layer.score_frozen.score(with_terms, reference)
        eval_counts = {
            "eval_count": raw.get("eval_count"),
            "prompt_eval_count": raw.get("prompt_eval_count"),
            "eval_duration_s": round((raw.get("eval_duration") or 0) / 1e9, 2),
            "load_duration_s": round((raw.get("load_duration") or 0) / 1e9, 2),
            "total_duration_s": round((raw.get("total_duration") or 0) / 1e9, 2),
        }
        if eval_counts["eval_count"] and eval_counts["eval_duration_s"]:
            eval_counts["tokens_per_s"] = round(eval_counts["eval_count"] / eval_counts["eval_duration_s"], 2)
        rec = {
            "model": model, "clip": tag, "seconds": round(secs, 2),
            "before": pack(s0), "after": pack(s1),
            "terms_proposed": pairs, "proposed_count": len(pairs),
            "applied_count": sum(1 for l in log if l.get("applied")),
            "substitutions": log,
            "unsure": unsure_of(content),
            "eval": eval_counts,
            "raw_response": content[:3000],
        }
        results.append(rec)
        print("LLM", model, tag, json.dumps({"seconds": rec["seconds"], "before": rec["before"]["recall"],
                                             "after": rec["after"]["recall"],
                                             "false": rec["after"]["false_addition_count"],
                                             "sim": rec["after"]["similarity"],
                                             "proposed": rec["proposed_count"],
                                             "applied": rec["applied_count"],
                                             "unsure": rec["unsure"]}, ensure_ascii=False), flush=True)
    (outdir / f"{model.replace(':','_')}_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("LLM_DONE", model, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
