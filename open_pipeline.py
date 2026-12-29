#!/usr/bin/env python3
"""The pipeline he asked for, all open, all on the runner:

    Cohere transcribes  ->  an open text model lists the Arabic-rendered English terms and the
    layer fits them in  ->  the same open text model reviews the whole transcript and fixes it.

Nothing here uses an API key. Text model: Qwen/Qwen3-4B-Instruct-2507 (4.0B params, bf16 on CPU,
about 8 GB of the runner's 16 GB).

The two models are never in memory at the same time: Cohere (4.3 GB) transcribes both clips and
is freed before the text model (8 GB) loads. That keeps the peak footprint at one model, which is
what the runner can hold.

Every stage is scored with the frozen scorer, and every edit is printed so a change can be
accepted or rejected by eye.
"""
from __future__ import annotations

import gc
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
# The same file is run from two layouts: term_bias_20261229/open_pipeline/ in the build tree and
# work/open_pipeline/ on the runner. The data and the scorer sit at the work root in both, so the
# root is whichever candidate actually holds them.
CANDIDATES = [HERE, HERE.parent, HERE.parent.parent]


def find(*relpaths: str):
    for base in CANDIDATES:
        for rel in relpaths:
            p = base / rel
            if p.exists():
                return p
    return None


for base in CANDIDATES:
    for d in ("eval_set_20261229", "engine_pilot_20261229"):
        if (base / d).is_dir():
            sys.path.insert(0, str(base / d))
sys.path.insert(0, str(HERE))

import score_frozen  # noqa: E402

TEXT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
ASR_MODEL = "CohereLabs/cohere-transcribe-2.0"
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
        if ar and en:
            out.append({"arabic": ar, "english": en})
    return out


CLITICS = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ل", "ب", "ف")
EDGE = "\u060c\u061f.,:;!()[]{}\"'\u00ab\u00bb\u2026-\u2014"


def _split_edges(tok: str) -> tuple[str, str, str]:
    """Peel punctuation off a token so only the Arabic/Latin core is matched."""
    core = tok.strip(EDGE)
    if not core:
        return tok, "", ""
    i = tok.index(core)
    return tok[:i], core, tok[i + len(core):]


def match_token(core: str, ar: str):
    """Return the clitic prefix this token carries on top of the term, or None.

    The term is matched as a whole token, so a clitic cannot be found inside another word.
    Arabic elides the alif of the article after li- (ل + اليوريا -> لليوريا), so that form is
    built explicitly instead of by plain concatenation.
    """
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


def apply_terms(text: str, pairs: list[dict]) -> tuple[str, list[dict]]:
    """Put the English term in place of the Arabic one, keeping any clitic prefix.

    Matching is per token, with the clitic prefixes stripped for the comparison and kept in
    the output: لليوريا becomes لurea, والكرياتينين becomes والcreatinine.
    """
    tokens = text.split(" ")
    log = []
    for p in pairs:
        ar, en = p["arabic"], p["english"]
        hits = 0
        for i, tok in enumerate(tokens):
            lead, core, trail = _split_edges(tok)
            pre = match_token(core, ar) if core else None
            if pre is not None:
                tokens[i] = lead + pre + en + trail
                hits += 1
        if hits:
            log.append({**p, "applied": True, "count": hits})
        else:
            log.append({**p, "applied": False, "why": "not found as a token, with or without a clitic"})
    return " ".join(tokens), log


def transcribe_all(clips, outdir) -> dict:
    """Stage 1: Cohere alone, on every clip, then free the 4.3 GB of weights.

    The generic ASR pipeline cannot drive this model: it needs the decoder prompt that carries the
    language and transcript mode, which only the processor's apply_transcription_request adds. So
    the model is called the way its own card documents. language=None (detect) keeps this arm on
    the same footing as the earlier pipeline-based Cohere runs.
    """
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(ASR_MODEL)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(ASR_MODEL)
    model.eval()
    print("COHERE_READY", ASR_MODEL, str(model.dtype), flush=True)
    texts = {}
    for tag, wav, _ref in clips:
        inputs = processor.apply_transcription_request(str(wav), language=None)
        with torch.inference_mode():
            outputs = model.generate(**inputs.to(model.device, dtype=model.dtype))
        idx = inputs.get("audio_chunk_index")
        text = processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=idx)[0].strip()
        (outdir / f"{tag}_1_cohere.txt").write_text(text + "\n", encoding="utf-8")
        texts[tag] = text
        print("COHERE", tag, "chars", len(text), flush=True)
    del model, processor
    gc.collect()
    print("COHERE_FREED", flush=True)
    return texts


def pack(s: dict) -> dict:
    return {"recall": s["terms"]["recall"], "similarity": s["coverage"]["similarity_ratio"],
            "false_additions": s["terms"]["false_addition_count"], "missing": s["terms"]["missing"]}


def text_stages(tok, model, tag, base, reference, outdir) -> dict:
    """Stages 2 and 3: the open text model lists the terms and then reviews the transcript."""
    s0 = score_frozen.score(base, reference)

    raw_terms = ask(tok, model, term_prompt(base), 512)
    pairs = parse_terms(raw_terms)
    with_terms, log = apply_terms(base, pairs)
    (outdir / f"{tag}_2_terms.txt").write_text(with_terms + "\n", encoding="utf-8")
    s1 = score_frozen.score(with_terms, reference)

    reviewed = ask(tok, model, review_prompt(with_terms), 1024).strip()
    (outdir / f"{tag}_3_review.txt").write_text(reviewed + "\n", encoding="utf-8")
    s2 = score_frozen.score(reviewed, reference)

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
    clips = [
        ("clip1", find("renal_30s.canonical16k.wav"),
         find("engine_pilot_20261229/renal_reference.txt", "renal_reference.txt")),
        ("clip2", find("clip2_renal_30s.wav"), find("clip2_flow_reference.txt")),
    ]
    for tag, wav, ref in clips:
        print("PIPE_RESOLVED", tag, str(wav), str(ref), flush=True)
    live = [(t, w, r) for (t, w, r) in clips if w and r and w.exists() and r.exists()]
    for tag, wav, ref in clips:
        if (tag, wav, ref) not in live:
            print("PIPE_SKIP", tag, wav, ref, flush=True)
    if not live:
        print("PIPE_NOTHING", flush=True)
        return 1

    texts = transcribe_all(live, outdir)

    tok, model = load_text_model()
    print("TEXT_MODEL_READY", TEXT_MODEL, flush=True)

    recs = []
    for tag, _wav, ref in live:
        recs.append(text_stages(tok, model, tag, texts[tag], ref.read_text(encoding="utf-8"), outdir))
    (outdir / "pipeline.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8")
    print("PIPE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
