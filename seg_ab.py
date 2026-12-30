#!/usr/bin/env python3
"""Two levers measured alone and together on Renal_8d, every arm scored with the canonical measure.

Segmentation: fixed 30 s cuts vs cuts snapped to silence with a 2 s overlap and duplicate words
removed at the join. Same locked audio, same engine, same call.
Guard: the phonetic guard on the term layer's Arabic-to-English pairs.

Arms
  base            audio_chain/transcript_dfn3.txt as it stands (no layer)
  current         term_ab/curated.txt, the adopted layer output (curated, no guard)
  guard_fixed     the same fixed-window transcript, same model pairs, guard on   (lever 2 alone)
  vad_raw         the silence-cut transcript, no layer
  vad_noguard     the silence-cut transcript, same layer, curated, no guard      (lever 1 alone)
  vad_guard       the silence-cut transcript, same layer, curated, guard on      (both)
Every arm also gets the six-item checklist from the Flow comparison.

Nothing here changes the engine, the audio chain, the prompts, the layout or the default.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import audio_chain  # noqa: E402
import gemma_rerun as G  # noqa: E402
import phonetic_guard as guard  # noqa: E402
import silence_cut as sc  # noqa: E402
import text_layer as tl  # noqa: E402

OUTDIR = pathlib.Path(os.environ.get("OUTDIR", "seg_ab"))
CHUNKS = int(os.environ.get("CHUNKS", "6"))
AUDIO = pathlib.Path(os.environ.get("AUDIO", "renal8d_full.m4a"))
FIXED = pathlib.Path(os.environ.get("FIXED_TRANSCRIPT", "audio_chain/transcript_dfn3.txt"))
SKIP_AUDIO = os.environ.get("SKIP_AUDIO", "") == "1"

CHECKLIST = [
    ("urethral length 20 cm [01:00]", re.compile(r"(?:\b20\b|\u0662\u0660)\s*(?:سم|cm|centimet)")),
    ("neck [05:30 and 10:00]", re.compile(r"\bneck\b")),
    ("meatus [07:00]", re.compile(r"\bmeatus\b")),
    ("sphincter [17:00]", re.compile(r"\bsphincter\b")),
    ("semen [15:30]", re.compile(r"\bsemen\b")),
    ("smooth muscle [12:00]", re.compile(r"smooth\s+muscles?")),
]


def curated_pairs() -> list[dict]:
    return [{"arabic": f, "english": t} for t, forms in tl.CURATED_SHORT.items() for f in forms]


def curated_exempt() -> set[tuple[str, str]]:
    return {(p["arabic"], p["english"]) for p in curated_pairs()}


def chunks_of(text: str) -> list[str]:
    lines = [l for l in text.splitlines() if l.strip()]
    per = max(1, (len(lines) + CHUNKS - 1) // CHUNKS)
    return ["\n".join(lines[i:i + per]) for i in range(0, len(lines), per)]


def checklist(text: str) -> dict:
    out = {}
    for name, pat in CHECKLIST:
        hits = [m for m in pat.finditer(text)]
        ctx = ""
        if hits:
            m = hits[0]
            ctx = text[max(0, m.start() - 60):m.end() + 60].replace("\n", " | ")
        out[name] = {"count": len(hits), "present": bool(hits), "context": ctx}
    return out


def transcribe_windows(files: list[pathlib.Path], tag: str) -> list[str]:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(audio_chain.ASR)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(audio_chain.ASR)
    model.eval()
    print("COHERE_READY", tag, str(model.dtype), flush=True)
    texts, started = [], time.time()
    for i, f in enumerate(files):
        t0 = time.time()
        inputs = processor.apply_transcription_request(str(f), language=None)
        with torch.inference_mode():
            out = model.generate(**inputs.to(model.device, dtype=model.dtype))
        texts.append(processor.decode(out, skip_special_tokens=True,
                                      audio_chunk_index=inputs.get("audio_chunk_index"))[0].strip())
        print("SEG", tag, i, round(time.time() - t0, 1), len(texts[-1]), flush=True)
    print("TRANSCRIBED", tag, len(texts), round(time.time() - started, 1), flush=True)
    return texts


def locked_audio() -> pathlib.Path:
    """The locked arm: loudnorm + highpass, then DeepFilterNet3. Same code, same build."""
    out = OUTDIR / "audio"
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    den = out / "dfn3_16k.wav"
    if SKIP_AUDIO and den.exists():
        return den
    lev = out / "levels_16k.wav"
    print("LEVELS", json.dumps(audio_chain.levels(AUDIO, lev)), flush=True)
    print("DFN3", json.dumps(audio_chain.dfn3(lev, den, work)), flush=True)
    return den


def layer_arms(text: str, label: str) -> dict:
    """One model pass over the transcript, applied with and without the guard."""
    pairs_all, per_chunk = [], []
    for i, chunk in enumerate(chunks_of(text)):
        raw = G.call_until(G.term_prompt(chunk), f"{label}_CHUNK{i}")
        if raw is None:
            return {"error": f"budget exhausted at chunk {i}"}
        pairs = G.parse_terms(raw)
        pairs_all.append((chunk, pairs))
        per_chunk.append({"chunk": i, "proposed": len(pairs)})
        (OUTDIR / f"{label}_chunk{i}.raw").write_text(raw, encoding="utf-8")
    cur = curated_pairs()
    arms = {}
    for name, use_guard in (("noguard", False), ("guard", True)):
        texts, dropped_all, applied = [], [], 0
        for chunk, pairs in pairs_all:
            if use_guard:
                kept, dropped = guard.filter_pairs(pairs, exempt=curated_exempt())
                dropped_all.extend(dropped)
            else:
                kept = pairs
            out, log = G.apply_terms(chunk, kept + cur)
            applied += sum(1 for l in log if l["applied"])
            texts.append(out)
        joined = "\n".join(texts)
        (OUTDIR / f"{label}_{name}.txt").write_text(joined + "\n", encoding="utf-8")
        score = G.canon_score(joined)
        arms[name] = {"coverage": score["coverage"], "matched": score["matched"],
                      "inventions": score["invention_count"], "invented": score["invented"],
                      "missing": score["missing"], "substitutions_applied": applied,
                      "pairs_dropped": len(dropped_all),
                      "dropped": [{"arabic": d["arabic"], "english": d["english"], "why": d["why"]}
                                  for d in dropped_all],
                      "checklist": checklist(joined)}
    arms["pairs_proposed"] = sum(c["proposed"] for c in per_chunk)
    arms["chunks"] = per_chunk
    return arms


def _duration_levels(wav: pathlib.Path):
    frames, rate, nframes = sc.read_wav(wav)
    return nframes / rate, sc.frame_levels(frames, rate)


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    result = {"model": G.MODEL, "chunks": CHUNKS}
    fixed_text = FIXED.read_text(encoding="utf-8").strip()
    result["base"] = {k: G.canon_score(fixed_text)[k] for k in ("coverage", "invention_count")}
    result["base"]["checklist"] = checklist(fixed_text)

    current = pathlib.Path("term_ab/curated.txt")
    if current.exists():
        cur_text = current.read_text(encoding="utf-8").strip()
        s = G.canon_score(cur_text)
        result["current"] = {"coverage": s["coverage"], "inventions": s["invention_count"],
                             "checklist": checklist(cur_text)}

    # lever 2 alone: the same fixed-window transcript, same pairs, guard on
    if os.environ.get("GUARD_ONLY", "1") == "1":
        rows = []
        for i, f in enumerate(sorted(pathlib.Path("term_ab").glob("chunk*.raw"))):
            raw = f.read_text(encoding="utf-8")
            m = re.search(r"\{.*\}", raw, re.S)
            terms = []
            if m:
                try:
                    terms = json.loads(m.group()).get("terms", [])
                except Exception:
                    terms = []
            rows.append(terms)
        chunks = chunks_of(fixed_text)
        texts, dropped_all, applied = [], [], 0
        for chunk, pairs in zip(chunks, rows):
            kept, dropped = guard.filter_pairs(pairs, exempt=curated_exempt())
            dropped_all.extend(dropped)
            out, log = G.apply_terms(chunk, kept + curated_pairs())
            applied += sum(1 for l in log if l["applied"])
            texts.append(out)
        joined = "\n".join(texts)
        (OUTDIR / "guard_fixed.txt").write_text(joined + "\n", encoding="utf-8")
        s = G.canon_score(joined)
        result["guard_fixed"] = {"coverage": s["coverage"], "inventions": s["invention_count"],
                                 "missing": s["missing"], "substitutions_applied": applied,
                                 "pairs_dropped": len(dropped_all),
                                 "dropped": [{"arabic": d["arabic"], "english": d["english"],
                                              "why": d["why"]} for d in dropped_all],
                                 "checklist": checklist(joined)}

    # lever 1: silence-cut segmentation, same audio, same engine, 2 s overlap, dedupe
    wav = locked_audio()
    decisions = sc.choose_cuts(*_duration_levels(wav))
    windows, spans = sc.write_windows(wav, OUTDIR / "windows", decisions)
    seg_report = sc.report(decisions, spans, [])
    print("SEGMENTATION " + json.dumps({k: seg_report[k] for k in
                                        ("cuts", "cuts_at_silence", "cuts_at_nominal",
                                         "windows", "median_abs_move_s", "max_abs_move_s")}), flush=True)
    texts = transcribe_windows(windows, "vad")
    joined, log = sc.dedupe_join(texts)
    (OUTDIR / "vad_raw.txt").write_text(joined + "\n", encoding="utf-8")
    seg_report = sc.report(decisions, spans, log)
    result["segmentation"] = {k: seg_report[k] for k in
                              ("cuts", "cuts_at_silence", "cuts_at_nominal", "cuts_skipped",
                               "median_abs_move_s", "max_abs_move_s", "windows",
                               "overlap_seconds")}
    result["segmentation"]["dedupe"] = {k: seg_report["dedupe"][k] for k in
                                        ("boundaries_with_overlap", "boundaries_without",
                                         "words_dropped")}
    result["segmentation"]["decisions"] = decisions
    result["segmentation"]["window_seconds"] = seg_report["window_seconds"]
    result["segmentation"]["dedupe_log"] = log
    s = G.canon_score(joined)
    result["vad_raw"] = {"coverage": s["coverage"], "inventions": s["invention_count"],
                         "missing": s["missing"], "checklist": checklist(joined),
                         "chars": len(joined), "lines": len(joined.splitlines())}

    arms = layer_arms(joined, "vad")
    if "error" in arms:
        result["vad_layer"] = arms
    else:
        result["vad_noguard"] = arms["noguard"]
        result["vad_guard"] = arms["guard"]
        result["vad_pairs_proposed"] = arms["pairs_proposed"]

    (OUTDIR / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {k: (v.get("coverage"), v.get("inventions")) for k, v in result.items()
               if isinstance(v, dict) and "coverage" in v}
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
