#!/usr/bin/env python3
"""Whisper large-v3 and the ar/en dual pass on the same 30 s clip, scored by the frozen scorer.

Arms
  whisper_plain    faster-whisper large-v3, CPU int8, no prompt
  whisper_prompt   the same, with initial_prompt = the English terms the model itself produced
                   in whisper_plain, printed to the log so the list is visible and auditable
  dual_ar          Qwen transcribe(..., language="Arabic")
  dual_en          Qwen transcribe(..., language="English")
  dual_merge       Arabic stays the base; a dictionary term is swapped in from the en pass only
                   where the en pass has it right, the ar pass does not, and the ar pass has a
                   token whose Arabic skeleton matches that term. Arabic prose is never replaced
                   by Latin transliteration.

Nothing here edits the six frozen arms or the scorer.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "eval_set_20261229"))

import score_frozen  # noqa: E402
import translit  # noqa: E402

LATIN = re.compile(r"[A-Za-z][A-Za-z\-]{2,}")
REFERENCE = str(ROOT / "engine_pilot_20261229" / "renal_reference.txt")
WAV = str(ROOT / "renal_30s.canonical16k.wav")
OUT = HERE / "out"


def terms_in(text: str) -> list[str]:
    seen, out = set(), []
    for m in LATIN.finditer(text):
        t = m.group().lower().strip("-")
        if len(t) >= 3 and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def score(tag, text, reference):
    s = score_frozen.score(text, reference)
    return {
        "tag": tag,
        "text_file": f"extra_{tag}.txt",
        "recall": s["terms"]["recall"],
        "similarity": s["coverage"]["similarity_ratio"],
        "false_additions": s["terms"]["false_additions"],
        "false_addition_count": s["terms"]["false_addition_count"],
        "missing": s["terms"]["missing"],
        "shared": s["terms"]["shared_list"],
    }


def merge_terms(ar_text: str, en_text: str, dictionary: list[str]) -> tuple[str, list[dict]]:
    """Per-term merge: Arabic is the base, an English form replaces a mangled span only on a match."""
    en_latin = set(terms_in(en_text))
    ar_latin = set(terms_in(ar_text))
    tokens = ar_text.split(" ")
    index = {t: translit.ar_skeleton(translit.en_to_ar(t)) for t in dictionary}
    applied = []
    for term in dictionary:
        if term not in en_latin or term in ar_latin:
            continue
        target = index[term]
        for i, tok in enumerate(tokens):
            core = re.sub(r"^[^\w]+|[^\w]+$", "", tok, flags=re.U)
            if not core or not re.fullmatch(r"[\u0621-\u064A]+", core):
                continue
            sk = translit.ar_skeleton(core)
            if len(sk) < 4:
                continue
            if sk == target or translit.edit_distance_le1(sk, target):
                tail = tok[len(core):] if tok.endswith(core) else ""
                tokens[i] = term + tail
                applied.append({"term": term, "replaced": core})
                break
    return " ".join(tokens), applied


def main() -> int:
    reference = pathlib.Path(REFERENCE).read_text(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    dictionary = [t.strip() for t in (ROOT / "term_bias_20261229" / "key15.txt").read_text(encoding="utf-8").splitlines() if t.strip()]
    print("DICTIONARY", json.dumps(dictionary), flush=True)
    results = []

    # --- Whisper large-v3, CPU ---
    whisper_plain = ""
    try:
        from faster_whisper import WhisperModel

        model = WhisperModel("large-v3", device="cpu", compute_type="int8")
        segs, _info = model.transcribe(WAV, language="ar", beam_size=5)
        whisper_plain = " ".join(s.text.strip() for s in segs).strip()
        (OUT / "extra_whisper_plain.txt").write_text(whisper_plain + "\n", encoding="utf-8")
        results.append(score("whisper_plain", whisper_plain, reference))
        print("WHISPER_PLAIN_DONE", flush=True)
    except Exception as e:
        print("WHISPER_PLAIN_FAILED", repr(e), flush=True)

    try:
        from faster_whisper import WhisperModel

        prompt_terms = terms_in(whisper_plain)
        prompt = ", ".join(prompt_terms)
        print("WHISPER_PROMPT_TERMS", json.dumps(prompt_terms), flush=True)
        model = WhisperModel("large-v3", device="cpu", compute_type="int8")
        segs, _info = model.transcribe(WAV, language="ar", beam_size=5, initial_prompt=prompt or None)
        text = " ".join(s.text.strip() for s in segs).strip()
        (OUT / "extra_whisper_prompt.txt").write_text(text + "\n", encoding="utf-8")
        r = score("whisper_prompt", text, reference)
        r["prompt_terms"] = prompt_terms
        results.append(r)
        print("WHISPER_PROMPT_DONE", flush=True)
    except Exception as e:
        print("WHISPER_PROMPT_FAILED", repr(e), flush=True)

    # --- Qwen ar/en dual pass ---
    ar_text = en_text = ""
    try:
        from qwen_asr import Qwen3ASRModel

        import torch

        model = Qwen3ASRModel.from_pretrained(
            "mohammedaly22/QwenCleo-ASR", dtype=torch.bfloat16, device_map="cpu"
        )
        for tag, lang in (("dual_ar", "Arabic"), ("dual_en", "English")):
            try:
                out = model.transcribe(WAV, language=lang)
                text = out[0].text if hasattr(out[0], "text") else str(out[0])
                (OUT / f"extra_{tag}.txt").write_text(text + "\n", encoding="utf-8")
                results.append(score(tag, text, reference))
                if tag == "dual_ar":
                    ar_text = text
                else:
                    en_text = text
                print(f"{tag.upper()}_DONE", flush=True)
            except Exception as e:
                print(f"{tag.upper()}_FAILED", repr(e), flush=True)
    except Exception as e:
        print("QWEN_LOAD_FAILED", repr(e), flush=True)

    if ar_text:
        merged, applied = merge_terms(ar_text, en_text, dictionary)
        (OUT / "extra_dual_merge.txt").write_text(merged + "\n", encoding="utf-8")
        r = score("dual_merge", merged, reference)
        r["merge_applied"] = applied
        r["merge_fixed"] = len(applied)
        results.append(r)
        print("DUAL_MERGE_DONE", len(applied), flush=True)

    (OUT / "extra_runs.json").write_text(
        json.dumps({"reference": REFERENCE, "arms": results}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    for r in results:
        print("ARM", json.dumps({k: r[k] for k in ("tag", "recall", "similarity", "false_addition_count")}, ensure_ascii=False), flush=True)
    print("EXTRA_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
