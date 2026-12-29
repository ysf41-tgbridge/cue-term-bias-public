#!/usr/bin/env python3
"""The pipeline he asked for, all open, all on the runner:

    Cohere transcribes  ->  an open text model lists the Arabic-rendered English terms and the
    layer fits them in  ->  the same open text model reviews the whole transcript and fixes it.

Nothing here uses an API key. Text model: Qwen/Qwen3-4B-Instruct-2507 (4.0B params, bf16 on CPU,
about 8 GB of the runner's 16 GB, which leaves room for Cohere's own weights loaded separately).

Every stage is scored with the frozen scorer, and every edit is printed so a change can be
accepted or rejected by eye.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "eval_set_20261229"))

import score_frozen  # noqa: E402

TEXT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
CLITICS = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ل", "ب", "ف")
ARABIC_WORD = re.compile(r"[\u0621-\u064A]{3,}")


def load_text_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
    model = AutoModelForCausalLM.from_pretrained(TEXT_MODEL, dtype=torch.bfloat16)
    model.eval()
    return tok, model


def ask(tok, model, prompt: str, max_new_tokens: int = 512) -> str:
    import torch

    msgs = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def term_prompt(transcript: str) -> str:
    return (
        "This is an Egyptian-Arabic medical lecture transcript. Some English medical terms are written in Arabic letters, "
        "for example اليوريا is urea and الكرياتينين is creatinine.\n"
        "List every Arabic-script word or phrase in the transcript that is such a loanword, with its standard English form.\n"
        "Ordinary Arabic words are not loanwords and must be left out. Never guess: if you are not sure, leave it out.\n"
        "Answer with JSON only: {\"terms\":[{\"arabic\":\"...\",\"english\":\"...\"}]}\n\n"
        "Transcript:\n" + transcript
    )


def review_prompt(transcript: str) -> str:
    return (
        "You are reviewing an automatic transcript of an Egyptian-Arabic medical lecture.\n"
        "Fix only clear errors: Arabic spelling, dropped words, and words the speech engine heard wrong.\n"
        "Keep every English medical term exactly as it is written. Do not rewrite, shorten, summarise or reorder anything.\n"
        "If a sentence is already correct, leave it untouched.\n"
        "Return only the corrected transcript, with no commentary.\n\n"
        "Transcript:\n" + transcript
    )


def parse_terms(raw: str) -> list[dict]:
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
        if ar and en and ar in "".join(str(x) for x in [ar]):
            out.append({"arabic": ar, "english": en})
    return out


def apply_terms(text: str, pairs: list[dict]) -> tuple[str, list[dict]]:
    log = []
    for p in pairs:
        ar, en = p["arabic"], p["english"]
        if ar not in text:
            log.append({**p, "applied": False, "why": "not found verbatim"})
            continue
        pre = ""
        for c in sorted(CLITICS, key=len, reverse=True):
            if ar.startswith(c) and len(ar) > len(c) + 2:
                pre = c
                break
        repl = (pre + en) if pre else en
        text = text.replace(ar, repl)
        log.append({**p, "applied": True, "replacement": repl})
    return text, log


def run_clip(tok, model, wav: pathlib.Path, reference: str, tag: str, outdir: pathlib.Path) -> dict:
    from transformers import pipeline

    asr = pipeline("automatic-speech-recognition", model="CohereLabs/cohere-transcribe-2.0", device=-1)
    base = asr(str(wav))["text"].strip()
    (outdir / f"{tag}_1_cohere.txt").write_text(base + "\n", encoding="utf-8")
    s0 = score_frozen.score(base, reference)

    raw_terms = ask(tok, model, term_prompt(base), 512)
    pairs = parse_terms(raw_terms)
    with_terms, log = apply_terms(base, pairs)
    (outdir / f"{tag}_2_terms.txt").write_text(with_terms + "\n", encoding="utf-8")
    s1 = score_frozen.score(with_terms, reference)

    reviewed = ask(tok, model, review_prompt(with_terms), 1024).strip()
    (outdir / f"{tag}_3_review.txt").write_text(reviewed + "\n", encoding="utf-8")
    s2 = score_frozen.score(reviewed, reference)

    def pack(s):
        return {"recall": s["terms"]["recall"], "similarity": s["coverage"]["similarity_ratio"],
                "false_additions": s["terms"]["false_addition_count"], "missing": s["terms"]["missing"]}

    rec = {
        "clip": tag,
        "cohere_alone": pack(s0),
        "plus_terms": pack(s1),
        "plus_review": pack(s2),
        "term_pairs_raw": raw_terms[:800],
        "term_pairs": pairs,
        "substitutions": log,
        "review_changed": reviewed != with_terms,
        "review_len_before": len(with_terms),
        "review_len_after": len(reviewed),
    }
    print("PIPE", tag, json.dumps({k: rec[k] for k in ("cohere_alone", "plus_terms", "plus_review")}, ensure_ascii=False), flush=True)
    print("PIPE_TERMS", tag, json.dumps(pairs, ensure_ascii=False), flush=True)
    print("PIPE_SUBS", tag, json.dumps(log, ensure_ascii=False), flush=True)
    print("PIPE_REVIEW_CHANGED", tag, rec["review_changed"], rec["review_len_before"], rec["review_len_after"], flush=True)
    print("PIPE_REVIEW_TEXT", tag, reviewed[:1500], flush=True)
    return rec


def main() -> int:
    outdir = HERE / "pipe_out"
    outdir.mkdir(parents=True, exist_ok=True)
    tok, model = load_text_model()
    print("TEXT_MODEL_READY", TEXT_MODEL, flush=True)
    recs = []
    clips = [
        ("clip1", HERE / "renal_30s.canonical16k.wav", HERE / "engine_pilot_20261229" / "renal_reference.txt"),
        ("clip2", HERE / "clip2_renal_30s.wav", HERE / "clip2_flow_reference.txt"),
    ]
    for tag, wav, ref in clips:
        if not wav.exists() or not ref.exists():
            print("PIPE_SKIP", tag, wav.exists(), ref.exists(), flush=True)
            continue
        recs.append(run_clip(tok, model, wav, ref.read_text(encoding="utf-8"), tag, outdir))
    (outdir / "pipeline.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8")
    print("PIPE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
