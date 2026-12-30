#!/usr/bin/env python3
"""Every MeSH topical descriptor's preferred English label, from the public NLM SPARQL endpoint.
No tree filter: the point is a broad English medical vocabulary beside TA2's anatomy terms."""
import csv, json, sys, time, urllib.parse, urllib.request
EP = "https://id.nlm.nih.gov/mesh/sparql"
Q = """PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?d ?label WHERE {{ ?d a meshv:TopicalDescriptor ; rdfs:label ?label . }} LIMIT {limit} OFFSET {offset}"""
rows, offset, page = [], 0, 1000
while True:
    url = EP + "?" + urllib.parse.urlencode({"query": Q.format(limit=page, offset=offset),
                                             "format": "JSON", "inference": "false"})
    for a in range(4):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                data = json.loads(r.read().decode())
            break
        except Exception as e:
            print("retry", offset, type(e).__name__, e, flush=True); time.sleep(5)
    else:
        sys.exit("failed at offset %d" % offset)
    b = data["results"]["bindings"]
    if not b:
        break
    rows.extend((x["d"]["value"].rsplit("/", 1)[-1], x["label"]["value"]) for x in b)
    print("offset", offset, "n", len(b), flush=True)
    if len(b) < page:
        break
    offset += page
with open("mesh_all.tsv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter="\t"); w.writerow(["mesh_id", "label"])
    w.writerows(sorted(set(rows)))
print("wrote", len(set(rows)), flush=True)
