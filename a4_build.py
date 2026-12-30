#!/usr/bin/env python3
"""A4: A1 proposes, the judge chooses from A1's proposal plus the skeleton candidates plus the
canonical name, and may answer "none".

The judge sees the Arabic word in its context and a closed list. It cannot invent a term: the answer
must be one of the listed candidates or "none". English-to-English repair pairs from A1 are left
exactly as A1 had them.
"""
from __future__ import annotations

import json
import os
import re

import canonical_arm as ca
import gemma_rerun as G

ARABIC = re.compile(r"[\u0621-\u064A]")
CONTEXT_WORDS = 12


def a1_pairs() -> list[dict]:
    """Every pair A1's model proposed, from the stored per-chunk answers."""
    pairs = []
    for f in sorted(__import__("pathlib").Path(os.environ.get("A1_CHUNKS", "term_ab")).glob("chunk*.raw")):
        raw = f.read_text(encoding="utf-8")
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            continue
        try:
            pairs.extend(json.loads(m.group()).get("terms", []))
        except Exception:
            continue
    return pairs


def context_of(text: str, span: str) -> str:
    i = text.find(span)
    if i < 0:
        return ""
    words = text[:i].split()
    after = text[i + len(span):].split()
    return " ".join(words[-CONTEXT_WORDS:] + ["[[" + span + "]]"] + after[:CONTEXT_WORDS])


def build_items(text: str) -> tuple[list[dict], list[dict]]:
    ca.FLOOR = 4
    rows = ca.scan(text)
    skeleton = {}
    for r in rows:
        if r["kind"] in ("exact", "one_edit", "ambiguous"):
            cands = r["exact"] or r["one_edit"]
            skeleton.setdefault(r["token"], set()).update(cands)
    a1 = {}
    latin_pairs = []
    for p in a1_pairs():
        ar, en = str(p.get("arabic", "")).strip(), str(p.get("english", "")).strip()
        if not ar or not en:
            continue
        if not ARABIC.search(ar):
            latin_pairs.append(p)
            continue
        a1.setdefault(ar, set()).add(en.lower())
    items = []
    for span in sorted(set(a1) | set(skeleton)):
        cands = set(a1.get(span, set())) | set(skeleton.get(span, set()))
        cands = {c for c in cands if c and c != span}
        if not cands:
            continue
        items.append({"span": span, "context": context_of(text, span),
                      "from_a1": sorted(a1.get(span, [])), "from_skeleton": sorted(skeleton.get(span, [])),
                      "candidates": sorted(cands)})
    return items, latin_pairs


def merge_split_spans(items, answers, text):
    """The tokeniser splits one Arabic word in two (الميم + برينوس). A span that is the tail of a
    longer single-token span takes that token's decision, because it is the same word."""
    spans = {it["span"] for it in items}
    out = dict(answers)
    for span in sorted(spans, key=len):
        for longer in spans:
            if longer == span or not longer.endswith(span) or len(longer) <= len(span):
                continue
            if " " in longer or text.find(longer) < 0:
                continue
            dec = out.get(longer)
            if dec and dec != "none":
                out[span] = dec
                break
    return out


def parse_answers(raw: str) -> dict[str, str]:
    """span -> term from the judge's JSON, tolerant of code fences or a sentence around it."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return {}
    try:
        data = json.loads(m.group())
    except Exception:
        return {}
    out = {}
    for a in data.get("answers", []) or []:
        span = str(a.get("span", "")).strip()
        term = str(a.get("term", "")).strip()
        if span:
            out[span] = term
    return out


def clean_answers(items: list[dict], answers: dict[str, str]) -> tuple[dict[str, str], list[dict]]:
    """Keep only answers that are a listed candidate of their own span, or "none". Everything else
    is rejected and reported, never applied."""
    allowed = {it["span"]: {c.lower() for c in it["candidates"]} for it in items}
    clean, rejected = {}, []
    for span, term in answers.items():
        if span not in allowed:
            rejected.append({"span": span, "term": term, "why": "span not in items"})
            continue
        if term.lower() in ("none", "مفيش", ""):
            clean[span] = "none"
        elif term.lower() in allowed[span]:
            clean[span] = term
        else:
            rejected.append({"span": span, "term": term, "why": "not a listed candidate"})
    return clean, rejected


def judge_prompt(items: list[dict]) -> str:
    payload = [{"span": it["span"], "context": it["context"], "candidates": it["candidates"]}
               for it in items]
    return (
        "This is an Egyptian-Arabic medical lecture about the male urethra, transcribed by speech "
        "recognition, so English medical terms come out written in Arabic letters. For each item you "
        "get one Arabic word, a window of the transcript around it, and the English terms that could "
        "stand for it.\n"
        "Decide, using the context and the anatomy, which candidate the Arabic word actually is. "
        "Read the whole window before deciding: the words that follow the span often name the "
        "structure it belongs to or the branch it takes from, and that is usually the deciding "
        "evidence. Answer only with a candidate from that item's list, or \"none\" when the Arabic "
        "word is ordinary Arabic, a name, or something else entirely, and also when none of the "
        "candidates fits the context. A wrong English term is worse than leaving the Arabic word. "
        "Never answer with anything that is not in the list.\n"
        "Two traps to avoid: a candidate can be a phonetic neighbour that is wrong for this "
        "context (سفنجي sounds like saphenous but here means spongiosum), and a word followed by "
        "the name of a structure or a branch usually IS that structure (الجزء من برينوس بياخد من "
        "بلبو يوريثرا means the membranous part, not the perineal one). When the only candidate is "
        "a weak phonetic neighbour and the context does not support it, answer none.\n"
        "Answer with JSON only: {\"answers\":[{\"span\":\"...\",\"term\":\"...\"}]}\n\n"
        + json.dumps({"items": payload}, ensure_ascii=False, indent=1)
    )


def call(prompt: str, key: str, model: str, timeout: int = 240) -> str:
    import urllib.request
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}],
                       "generationConfig": {"temperature": 0, "maxOutputTokens": 8192}}).encode()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode())
    return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
