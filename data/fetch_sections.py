#!/usr/bin/env python3
"""Build the sectioned term library from MeSH category trees (public SPARQL endpoint, no key).

Each section is one file: sections/<name>.txt, one English term per line, lowercased, with the words of
multiword terms also written as their own line (a lecture says "bladder", not "urinary bladder").
Anatomy additionally takes TA2 and FMA downstream; this script only writes the MeSH part.
"""
import json, pathlib, sys, time, urllib.parse, urllib.request

EP = "https://id.nlm.nih.gov/mesh/sparql"
Q = """PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?label WHERE {{
  ?d meshv:treeNumber ?tnode .
  ?tnode rdfs:label ?tn .
  FILTER(STRSTARTS(STR(?tn), "{root}"))
  ?d rdfs:label ?label .
}} LIMIT {limit} OFFSET {offset}"""
SECTIONS = {
    "anatomy": ["A"],
    "embryology": ["A16"],
    "physiology": ["G07", "G08"],
}
OUT = pathlib.Path(__file__).resolve().parent.parent / "sections"


def fetch(root, page=1000):
    out, offset = [], 0
    while True:
        url = EP + "?" + urllib.parse.urlencode({"query": Q.format(root=root, limit=page, offset=offset),
                                                 "format": "JSON", "inference": "false"})
        for a in range(3):
            try:
                with urllib.request.urlopen(url, timeout=90) as r:
                    d = json.loads(r.read())
                break
            except Exception as e:
                print("retry", root, offset, type(e).__name__, file=sys.stderr); time.sleep(4)
        else:
            raise SystemExit("failed at %s %d" % (root, offset))
        rows = [b["label"]["value"] for b in d["results"]["bindings"]]
        out.extend(rows)
        print(root, offset, len(rows), flush=True)
        if len(rows) < page:
            break
        offset += page
    return out


def main():
    OUT.mkdir(exist_ok=True)
    manifest = {}
    for name, roots in SECTIONS.items():
        terms = []
        for r in roots:
            terms.extend(fetch(r))
        words = set()
        for t in terms:
            t = t.strip().lower()
            if not t:
                continue
            words.add(t)
            for w in t.replace("-", " ").split():
                if len(w) >= 3:
                    words.add(w)
        p = OUT / f"{name}.txt"
        p.write_text("\n".join(sorted(words)) + "\n", encoding="utf-8")
        manifest[name] = {"roots": roots, "terms": len(words), "bytes": p.stat().st_size}
        print(name, manifest[name], flush=True)
    (OUT / "mesh_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
