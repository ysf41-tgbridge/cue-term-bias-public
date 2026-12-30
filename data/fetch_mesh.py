#!/usr/bin/env python3
"""Fetch an English anatomy lexicon from MeSH Category A (and C for a pathology variant).

Source: the NLM MeSH SPARQL endpoint, public, no key. Tree numbers and preferred labels only;
no entry terms (the descriptor->concept link is not resolvable in the endpoint's default graph,
so synonyms are derived instead: see derive.py).

Writes mesh_A.tsv and mesh_C.tsv: mesh_id, label, tree_number
"""
import csv, io, json, sys, time, urllib.parse, urllib.request

EP = "https://id.nlm.nih.gov/mesh/sparql"
Q = """PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?d ?label ?tn WHERE {{
  ?d meshv:treeNumber ?tnode .
  ?tnode rdfs:label ?tn .
  FILTER(STRSTARTS(STR(?tn), "{root}"))
  ?d rdfs:label ?label .
}} LIMIT {limit} OFFSET {offset}"""

def run(root, out, page=1000):
    rows, offset = [], 0
    while True:
        q = Q.format(root=root, limit=page, offset=offset)
        url = EP + "?" + urllib.parse.urlencode({"query": q, "format": "JSON", "inference": "false"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=180) as r:
                    data = json.loads(r.read().decode())
                break
            except Exception as e:
                print("retry", root, offset, type(e).__name__, e, file=sys.stderr)
                time.sleep(5)
        else:
            raise SystemExit("failed")
        b = data["results"]["bindings"]
        if not b:
            break
        for x in b:
            rows.append((x["d"]["value"].rsplit("/", 1)[-1], x["label"]["value"], x["tn"]["value"]))
        print(root, offset, len(b), flush=True)
        if len(b) < page:
            break
        offset += page
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["mesh_id", "label", "tree_number"])
        w.writerows(sorted(set(rows)))
    print("wrote", out, len(set(rows)), flush=True)

if __name__ == "__main__":
    run("A", "mesh_A.tsv")
    run("C", "mesh_C.tsv")
