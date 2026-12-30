#!/usr/bin/env python3
"""Build an English term list from FMA (Foundational Model of Anatomy), CC BY 3.0.

Source file: data/FMA.csv, from github.com/mhalle/fma-sqlite (csv/FMA-2017-04-01.csv), the FMA
CSV export. Columns used: Preferred Label, Synonyms, Obsolete.
Writes data/lexicon_fma.tsv: term, fma_id, how
"""
import csv, pathlib, re, sys
HERE = pathlib.Path(__file__).resolve().parent
BAD = re.compile(r"[^a-z\- ]")
PAREN = re.compile(r"\s*\([^)]*\)")


def clean(t):
    t = PAREN.sub("", t).strip().lower().replace("-", " ")
    t = BAD.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def variants(term):
    out = [(term, "term")]
    words = term.split()
    if len(words) > 1:
        out.append((words[-1], "head"))
    for form, how in list(out):
        if form.endswith("ies") and len(form) > 4:
            out.append((form[:-3] + "y", how + ":sing"))
        elif form.endswith("es") and len(form) > 4:
            out.append((form[:-2], how + ":sing"))
        elif form.endswith("s") and not form.endswith("ss") and len(form) > 3:
            out.append((form[:-1], how + ":sing"))
        else:
            out.append((form + "s", how + ":plur"))
    return out


def main():
    rows = []
    with open(HERE / "FMA.csv", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for rec in r:
            if (rec.get("Obsolete") or "").strip().lower() == "true":
                continue
            fid = (rec.get("FMAID") or "").strip()
            labels = [rec.get("Preferred Label") or ""]
            labels += (rec.get("Synonyms") or "").split("|")
            for lab in labels:
                t = clean(lab)
                if not t or len(t) < 2:
                    continue
                for form, how in variants(t):
                    if len(form) >= 2:
                        rows.append((form, fid, how))
    with open(HERE / "lexicon_fma.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["term", "fma_id", "how"])
        w.writerows(sorted(set(rows)))
    print("rows", len(set(rows)), "distinct", len({r[0] for r in rows}))


if __name__ == "__main__":
    raise SystemExit(main())
