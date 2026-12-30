#!/usr/bin/env python3
"""Cut the lecture at pauses instead of on a fixed clock, with a 2 s overlap, then drop the words
the overlap duplicates.

Segmentation only. The audio chain and the engine are untouched: this takes the same locked 16 kHz
wave file and hands the engine the same kind of window it already gets.

  cuts      one per TARGET_S seconds, moved to the quietest 20 ms frame within SEARCH_S of the
            nominal point, and only taken when that frame is genuinely quiet (below QUIET_RATIO of
            the clip's median frame level). Otherwise the nominal point is kept and logged.
  windows   every window runs OVERLAP_S past its cut and the next starts OVERLAP_S before it, so
            neighbours share 2 * OVERLAP_S of audio.
  join      consecutive transcripts are joined by removing the longest word suffix/prefix they
            share (at least MIN_OVERLAP_WORDS words), so the shared audio is not written twice.
"""
from __future__ import annotations

import array
import audioop
import json
import pathlib
import re
import unicodedata
import wave

FRAME_MS = 20
TARGET_S = 30.0
SEARCH_S = 6.0
OVERLAP_S = 1.0
MIN_SEG_S = 8.0
QUIET_RATIO = 0.35
MIN_OVERLAP_WORDS = 3
MAX_OVERLAP_WORDS = 60

AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
PUNCT = re.compile(r"[^\w\s\u0621-\u064A]", re.UNICODE)


def read_wav(path: pathlib.Path) -> tuple[bytes, int, int]:
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 1, "expected mono"
        assert w.getsampwidth() == 2, "expected 16-bit"
        return w.readframes(w.getnframes()), w.getframerate(), w.getnframes()


def frame_levels(frames: bytes, rate: int, frame_ms: int = FRAME_MS) -> list[int]:
    step = max(1, int(rate * frame_ms / 1000)) * 2
    return [audioop.rms(frames[i:i + step], 2) for i in range(0, len(frames) - step + 1, step)]


def choose_cuts(duration: float, levels: list[int], frame_ms: int = FRAME_MS,
                target: float = TARGET_S, search: float = SEARCH_S,
                quiet_ratio: float = QUIET_RATIO, min_seg: float = MIN_SEG_S) -> list[dict]:
    if not levels:
        return []
    ordered = sorted(levels)
    median = ordered[len(ordered) // 2] or 1
    per_frame = frame_ms / 1000.0
    cuts, decisions = [], []
    nominal = target
    while nominal < duration - min_seg:
        lo = max(0, int((nominal - search) / per_frame))
        hi = min(len(levels) - 1, int((nominal + search) / per_frame))
        window = levels[lo:hi + 1]
        best_i = min(range(len(window)), key=lambda i: window[i])
        best_t = (lo + best_i) * per_frame
        floor = cuts[-1] + min_seg if cuts else min_seg
        quiet = window[best_i] <= quiet_ratio * median
        if quiet and best_t >= floor and best_t <= duration - min_seg:
            cuts.append(best_t)
            decisions.append({"nominal": round(nominal, 2), "cut": round(best_t, 2),
                              "moved_s": round(best_t - nominal, 2), "level": window[best_i],
                              "median": median, "how": "silence"})
        else:
            if nominal >= floor:
                cuts.append(nominal)
                decisions.append({"nominal": round(nominal, 2), "cut": round(nominal, 2),
                                  "moved_s": 0.0, "level": window[best_i], "median": median,
                                  "how": "nominal", "why": "quiet" if not quiet else "too close"})
            else:
                decisions.append({"nominal": round(nominal, 2), "cut": None, "how": "skipped",
                                  "why": "min segment"})
        nominal += target
    return decisions


def write_windows(wav_in: pathlib.Path, outdir: pathlib.Path, decisions: list[dict],
                  overlap: float = OVERLAP_S) -> tuple[list[pathlib.Path], list[dict]]:
    frames, rate, nframes = read_wav(wav_in)
    duration = nframes / rate
    cuts = [d["cut"] for d in decisions if d.get("cut") is not None]
    edges = [0.0] + cuts + [duration]
    outdir.mkdir(parents=True, exist_ok=True)
    for stale in outdir.glob("win_*.wav"):
        stale.unlink()
    paths, spans = [], []
    for i in range(len(edges) - 1):
        start = max(0.0, edges[i] - (overlap if i > 0 else 0.0))
        end = min(duration, edges[i + 1] + (overlap if i < len(edges) - 2 else 0.0))
        a, b = int(round(start * rate)) * 2, int(round(end * rate)) * 2
        p = outdir / f"win_{i:03d}.wav"
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(frames[a:b])
        paths.append(p)
        spans.append({"index": i, "start": round(start, 2), "end": round(end, 2),
                      "seconds": round(end - start, 2)})
    return paths, spans


def words(text: str) -> list[str]:
    t = unicodedata.normalize("NFKC", text)
    t = AR_DIACRITICS.sub("", t).replace("\u0640", "")
    t = PUNCT.sub(" ", t)
    return [w.lower() for w in t.split() if w]


def dedupe_join(texts: list[str], min_words: int = MIN_OVERLAP_WORDS,
                max_words: int = MAX_OVERLAP_WORDS) -> tuple[str, list[dict]]:
    if not texts:
        return "", []
    kept = [texts[0]]
    log = []
    for i in range(1, len(texts)):
        prev, cur = words(kept[-1]), words(texts[i])
        best = 0
        for k in range(min(max_words, len(prev), len(cur)), min_words - 1, -1):
            if prev[-k:] == cur[:k]:
                best = k
                break
        if best:
            dropped = cur[:best]
            raw = texts[i].split()
            cut = 0
            for w in raw:
                if cut >= best:
                    break
                cut += 1 if words(w) else 0
            kept.append(" ".join(raw[cut:]))
            log.append({"boundary": i, "shared_words": best, "dropped": " ".join(dropped)})
        else:
            kept.append(texts[i])
            log.append({"boundary": i, "shared_words": 0, "dropped": ""})
    return "\n".join(kept), log


def report(decisions: list[dict], spans: list[dict], log: list[dict]) -> dict:
    silence = [d for d in decisions if d["how"] == "silence"]
    moved = [abs(d["moved_s"]) for d in silence]
    return {
        "cuts": len(spans) - 1,
        "cuts_at_silence": len(silence),
        "cuts_at_nominal": len([d for d in decisions if d["how"] == "nominal"]),
        "cuts_skipped": len([d for d in decisions if d["how"] == "skipped"]),
        "median_abs_move_s": round(sum(moved) / len(moved), 2) if moved else 0.0,
        "max_abs_move_s": round(max(moved), 2) if moved else 0.0,
        "windows": len(spans),
        "window_seconds": [s["seconds"] for s in spans],
        "overlap_seconds": 2 * OVERLAP_S,
        "dedupe": {"boundaries_with_overlap": len([l for l in log if l["shared_words"]]),
                   "boundaries_without": len([l for l in log if not l["shared_words"]]),
                   "words_dropped": sum(l["shared_words"] for l in log),
                   "log": log},
    }
