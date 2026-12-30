#!/usr/bin/env python3
"""Whisper large-v3 through faster-whisper, with and without a decode-time term prompt.

Pass 1 transcribes with no prompt. Pass 2 builds a prompt from the lecture's own repeated English
terms (tokens of pass 1 that the section lexicon holds) and transcribes again. No answer key is
used to build the prompt, so a gain is a gain.
"""
import pathlib
import re
import sys
from collections import Counter

from faster_whisper import WhisperModel

LEXDIR = pathlib.Path("sections")
WORD = re.compile(r"[A-Za-z][A-Za-z\-]{2,}")


def lexicon(sections):
    out = set()
    for name in sections:
        f = LEXDIR / f"{name}.txt"
        if f.exists():
            out |= {l.strip().lower() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()}
    return out


def run(model, audio, prompt=None):
    segs, _ = model.transcribe(str(audio), language="ar", beam_size=5, vad_filter=True,
                               initial_prompt=prompt, condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segs)


def build_prompt(text, lex, limit=170):
    words = [w.lower() for w in WORD.findall(text)]
    counts = Counter(w for w in words if w in lex)
    picked, seen = [], set()
    for w, _ in counts.most_common():
        if w in seen:
            continue
        seen.add(w)
        picked.append(w)
        if len(" ".join(picked).split()) >= limit:
            break
    return " ".join(picked)


def main():
    audio = pathlib.Path(sys.argv[1])
    sections = sys.argv[2].split(",")
    outdir = pathlib.Path(sys.argv[3])
    outdir.mkdir(parents=True, exist_ok=True)
    lex = lexicon(sections)
    model = WhisperModel("large-v3", device="cpu", compute_type="int8", cpu_threads=4)
    base = run(model, audio)
    (outdir / "t0_noprompt.txt").write_text(base, encoding="utf-8")
    prompt = build_prompt(base, lex)
    (outdir / "prompt.txt").write_text(prompt, encoding="utf-8")
    print("PROMPT", len(prompt.split()), prompt[:400], flush=True)
    biased = run(model, audio, prompt=prompt)
    (outdir / "t1_prompted.txt").write_text(biased, encoding="utf-8")
    print("DONE words0=%d words1=%d" % (len(base.split()), len(biased.split())), flush=True)


if __name__ == "__main__":
    main()
