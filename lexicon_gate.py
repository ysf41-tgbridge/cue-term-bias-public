#!/usr/bin/env python3
"""The lexicon gate and the phonetic matcher (Helium design, 2026-12-30).

Two deterministic gates before any English reaches the text:
  gate L  the English term must exist in the lecture lexicon (data/lexicon_ta2.tsv by default);
  gate A  the Arabic token must not be an ordinary Arabic word (data/ar_50k.txt top N plus
          data/stoplist_ar.txt, after normalisation and clitic stripping).

Then the phonetic matcher: an Arabic token, or a 1-3 token window, is compared with the lexicon by
Arabic consonant skeleton (translit.ar_skeleton of translit.en_to_ar(term)). A window may be
replaced only when one term family is strictly closer than every other family by more than one
edit ("tie rejection": two best candidates within one edit -> answer none, leave the Arabic).

Nothing here writes English that is not in the lexicon, and nothing is inserted or reordered.
"""
from __future__ import annotations

import pathlib
import re
import unicodedata

import translit

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"

ARABIC = re.compile(r"[\u0621-\u064A]")
ARABIC_RUN = re.compile(r"[\u0621-\u064A]{2,}")
LATIN = re.compile(r"[A-Za-z][A-Za-z\-]{1,}")
CLITICS = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ل", "ب", "ف", "ك")
EDGE = "\u060c\u061f.,:;!()[]{}\"'«»…-\u2014"
EN_FUNCTION = set("""
a an the and or but if then than so not no yes is are was were be been being am do does did
we you they he she it i his her their our your my me us them this that these those
in on at by for from with without into onto over under about after before between during
of to as also can could may might must should would will shall have has had there here
which who whom what when where why how all any both each few more most other some such
only own same very just too much many every either neither one two three first second third
""".split())


# ---------------------------------------------------------------- normalisation

def norm_ar(token: str) -> str:
    s = unicodedata.normalize("NFKC", token)
    s = translit.AR_DIACRITICS.sub("", s).replace("\u0640", "")
    return s.translate(translit.AR_NORM)


def strip_clitics(surface: str) -> str:
    s = surface
    changed = True
    while changed:
        changed = False
        for c in CLITICS:
            if s.startswith(c) and len(s) - len(c) >= 3:
                s = s[len(c):]
                changed = True
                break
    return s


# ---------------------------------------------------------------- lexicon

def load_lexicon(path=None) -> dict[str, dict]:
    path = pathlib.Path(path) if path else DATA / "lexicon_ta2.tsv"
    lex: dict[str, dict] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for line in lines[1:]:
        parts = line.split("\t")
        if not parts or not parts[0]:
            continue
        term = parts[0].strip().lower()
        lex.setdefault(term, {"term": term, "ta2_id": parts[1] if len(parts) > 1 else "",
                              "how": parts[2] if len(parts) > 2 else ""})
    return lex


def load_common(n_top: int = 4000, path=None) -> set[str]:
    """Ordinary Arabic words: the top n of an Arabic frequency list, plus the hand stoplist."""
    path = pathlib.Path(path) if path else DATA / "ar_50k.txt"
    common: set[str] = set()
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if i >= n_top:
            break
        w = line.split(" ")[0].strip()
        if w:
            common.add(norm_ar(w))
    stop = DATA / "stoplist_ar.txt"
    if stop.exists():
        for line in stop.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                common.add(norm_ar(line))
    return common


def is_common_arabic(token: str, common: set[str]) -> bool:
    s = norm_ar(token)
    if not s:
        return True
    if s in common:
        return True
    core = strip_clitics(s)
    return core in common or ("ال" + core) in common


def en_norm(term: str) -> str:
    t = term.strip().lower().replace("-", " ").replace("_", " ")
    t = re.sub(r"[^a-z ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def load_general_english() -> set[str]:
    """A general English word list (hunspell en_US), used only to keep ordinary English words that
    a medical lexicon does not carry (function, passage, narrow). Never used to admit a word the
    medical lexicon rejects on its own; it widens the gate, and the arms measure what that costs."""
    for path in ("/usr/share/hunspell/en_US.dic", "/usr/share/myspell/en_US.dic"):
        p = pathlib.Path(path)
        if p.exists():
            words = set()
            for line in p.read_text(encoding="latin-1").splitlines():
                w = line.split("/")[0].strip().lower()
                if w and w.isalpha():
                    words.add(w)
            return words
    return set()


def english_in_lexicon(english: str, lex: dict[str, dict], general: set[str] | None = None) -> tuple[bool, str]:
    """Gate L. A phrase passes when the phrase is in the lexicon, or every content word is."""
    e = en_norm(english)
    if not e:
        return False, "empty"
    if e in lex:
        return True, "phrase"
    words = [w for w in e.split() if w not in EN_FUNCTION]
    if not words:
        return False, "function-only"
    for w in words:
        if w in lex:
            continue
        if general and w in general:
            continue
        return False, w
    return True, "words"


# ---------------------------------------------------------------- matcher

def term_family(term: str) -> str:
    t = en_norm(term)
    for suf in ("ies", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3 and not t.endswith("ss"):
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


def build_index(terms, floor: int = 3) -> dict[str, list[str]]:
    idx: dict[str, list[str]] = {}
    for t in terms:
        sk = translit.ar_skeleton(translit.en_to_ar(t))
        if len(sk) >= floor:
            idx.setdefault(sk, []).append(t)
    return idx


def _skel_variants(window: list[str]) -> set[str]:
    out = set()
    first = window[0]
    cands = [first]
    for c in CLITICS:
        if first.startswith(c) and len(first) - len(c) >= 3:
            cands.append(first[len(c):])
    for head in cands:
        sk = translit.ar_skeleton(head) + "".join(translit.ar_skeleton(t) for t in window[1:])
        if sk:
            out.add(sk)
    return out


def _by_length(keys) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for k in keys:
        out.setdefault(len(k), []).append(k)
    return out


def match_text(text: str, lex: dict[str, dict], common: set[str], max_window: int = 3,
               tie_rule: bool = True, gate_lexicon: bool = True, gate_arabic: bool = True,
               one_edit: bool = True, min_exact: int = 4, min_edit: int = 5,
               gate_every_token: bool = True) -> tuple[str, list[dict]]:
    idx = build_index(lex.keys(), floor=min_exact)
    lens = _by_length(idx.keys())
    tokens = text.split(" ")
    out, i, log = [], 0, []
    while i < len(tokens):
        taken = 0
        for n in range(min(max_window, len(tokens) - i), 0, -1):
            window = tokens[i:i + n]
            cores = []
            ok = True
            for w in window:
                core = w.strip(EDGE)
                if not core or not ARABIC.search(core):
                    ok = False
                    break
                cores.append(core)
            if not ok:
                continue
            if gate_arabic:
                if n == 1 or gate_every_token:
                    if any(is_common_arabic(c, common) for c in cores):
                        continue
            variants = _skel_variants(cores)
            found: dict[str, int] = {}
            for sk in variants:
                if len(sk) >= min_exact:
                    for t in idx.get(sk, []):
                        found[t] = min(found.get(t, 9), 0)
                if one_edit and n == 1 and not found and len(sk) >= min_edit:
                    for L in (len(sk) - 1, len(sk), len(sk) + 1):
                        for k in lens.get(L, []):
                            if translit.edit_distance_le1(sk, k):
                                for t in idx[k]:
                                    found[t] = min(found.get(t, 9), 1)
            if not found:
                continue
            fams: dict[str, tuple[int, str]] = {}
            for t, d in found.items():
                f = term_family(t)
                if f not in fams or d < fams[f][0]:
                    fams[f] = (d, t)
            ranked = sorted(fams.values())
            best_d, best_t = ranked[0]
            tie = False
            if tie_rule and len(ranked) > 1:
                second_d = ranked[1][0]
                if second_d - best_d <= 1:
                    tie = True
            if gate_lexicon and not english_in_lexicon(best_t, lex)[0]:
                tie = True
            if tie:
                log.append({"arabic": " ".join(cores), "term": "", "how": "none",
                            "best": best_t, "candidates": sorted({t for _, t in ranked})[:6]})
                continue
            lead = window[0][: window[0].index(cores[0])] if cores[0] in window[0] else ""
            trail = window[-1][window[-1].index(cores[-1]) + len(cores[-1]):]
            out.append(lead + best_t + trail)
            log.append({"arabic": " ".join(cores), "term": best_t,
                        "how": "exact" if best_d == 0 else "one_edit",
                        "candidates": sorted({t for _, t in ranked})[:6]})
            taken = n
            break
        if taken:
            i += taken
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out), log


# ---------------------------------------------------------------- active set

def ta2_order(path=None) -> list[tuple[int, str]]:
    path = pathlib.Path(path) if path else DATA / "TA2.csv"
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip().strip('"')
        parts = line.split(";")
        if len(parts) < 2 or not parts[0].strip().isdigit():
            continue
        rows.append((int(parts[0]), parts[1]))
    return rows


def active_set(seeds: list[str], radius: int = 250, cap: int = 300, path=None,
               max_words: int = 3) -> list[str]:
    """Per-lecture candidate vocabulary, seeded from the lecture topic and the TA2 order.

    TA2 is laid out by system, so the rows within `radius` of a seed row are the seed's anatomical
    neighbourhood. Independent of the transcript: no token of the lecture chooses its own
    candidates.
    """
    rows = ta2_order(path)
    idx_of = [i for i, (_, en) in enumerate(rows)
              if any(s.lower() in en.lower() for s in seeds)]
    if not idx_of:
        return []
    dist: dict[str, int] = {}
    for i in idx_of:
        for j in range(max(0, i - radius), min(len(rows), i + radius + 1)):
            d = abs(j - i)
            t = en_norm(rows[j][1])
            if t and (t not in dist or d < dist[t]):
                dist[t] = d
    ordered = [t for t, _ in sorted(dist.items(), key=lambda kv: (kv[1], kv[0]))]
    # A lecture says single words and short phrases, not TA2's long descriptive names: keep the
    # head noun and each content word of every neighbourhood term, then the short phrases.
    words: dict[str, int] = {}
    phrases: list[str] = []
    for t in ordered:
        parts = t.split()
        if len(parts) <= max_words:
            phrases.append(t)
        for w in parts:
            words.setdefault(w, dist[t])
    word_list = [w for w, _ in sorted(words.items(), key=lambda kv: (kv[1], kv[0]))]
    out: list[str] = []
    seen = set()
    for t in word_list + phrases:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out[:cap] if cap else out


# ---------------------------------------------------------------- English-side repair

def repair_english(text: str, lex: dict[str, dict], general: set[str] | None = None,
                   only_unknown: bool = True, one_edit: bool = True) -> tuple[str, list[dict]]:
    """Repair an English word the engine misheard, using the same skeleton index over the lexicon.

    A token is replaced only when its consonant skeleton matches exactly one lexicon family (or is
    one edit from exactly one), and only when it is not already a lexicon term. With only_unknown
    the token must also be absent from the general English dictionary, so a real word is never
    rewritten into an anatomy term. Nothing is inserted; only a token that is already there changes.
    """
    idx = build_index(lex.keys(), floor=4)
    lens = _by_length(idx.keys())
    tokens = text.split(" ")
    out, log = [], []
    for tok in tokens:
        m = re.match(r"^([^A-Za-z]*)([A-Za-z][A-Za-z\-]*)([^A-Za-z]*)$", tok)
        if not m:
            out.append(tok)
            continue
        lead, word, trail = m.groups()
        low = word.lower()
        if low in lex or (general and low in general and only_unknown):
            out.append(tok)
            continue
        sk = translit.ar_skeleton(translit.en_to_ar(low))
        found: dict[str, int] = {}
        if len(sk) >= 4:
            for t in idx.get(sk, []):
                found[t] = 0
            if one_edit and not found:
                for L in (len(sk) - 1, len(sk), len(sk) + 1):
                    for k in lens.get(L, []):
                        if translit.edit_distance_le1(sk, k):
                            for t in idx[k]:
                                found[t] = min(found.get(t, 9), 1)
        fams: dict[str, tuple[int, str]] = {}
        for t, d in found.items():
            f = term_family(t)
            if f not in fams or d < fams[f][0]:
                fams[f] = (d, t)
        if len(fams) != 1:
            if fams:
                log.append({"word": word, "term": "", "how": "none",
                            "candidates": sorted({t for _, t in fams.values()})[:6]})
            out.append(tok)
            continue
        (d, term), = fams.values()
        out.append(lead + term + trail)
        log.append({"word": word, "term": term, "how": "exact" if d == 0 else "one_edit"})
    return " ".join(out), log
