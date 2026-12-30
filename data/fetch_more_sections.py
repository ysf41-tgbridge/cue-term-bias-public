#!/usr/bin/env python3
"""Fetch the remaining sections from MeSH trees and merge them into sections/<name>.txt."""
import json, pathlib, sys, time, urllib.parse, urllib.request
EP="https://id.nlm.nih.gov/mesh/sparql"
Q="""PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?label WHERE {{
  ?d meshv:treeNumber ?tnode . ?tnode rdfs:label ?tn .
  FILTER(STRSTARTS(STR(?tn), "{root}"))
  ?d rdfs:label ?label .
}} LIMIT {limit} OFFSET {offset}"""
SECTIONS={"pharmacology":["D"],"biochemistry":["D"]}
OUT=pathlib.Path(__file__).resolve().parent.parent/"sections"
def fetch(root,page=1000,cap_pages=40):
    out,offset,pages=[],0,0
    while pages<cap_pages:
        url=EP+"?"+urllib.parse.urlencode({"query":Q.format(root=root,limit=page,offset=offset),"format":"JSON","inference":"false"})
        for a in range(3):
            try:
                with urllib.request.urlopen(url,timeout=90) as r: d=json.loads(r.read())
                break
            except Exception as e:
                print("retry",root,offset,type(e).__name__,file=sys.stderr); time.sleep(4)
        else: break
        rows=[b["label"]["value"] for b in d["results"]["bindings"]]
        out.extend(rows); pages+=1
        if len(rows)<page: break
        offset+=page
    return out
man=json.loads((OUT/"mesh_manifest.json").read_text()) if (OUT/"mesh_manifest.json").exists() else {}
for name,roots in SECTIONS.items():
    terms=[]
    for r in roots: terms.extend(fetch(r))
    p=OUT/f"{name}.txt"
    old={l.strip() for l in p.read_text(encoding='utf-8').splitlines()} if p.exists() else set()
    words=set(old)
    for t in terms:
        t=t.strip().lower()
        if not t: continue
        words.add(t)
        for w in t.replace("-"," ").split():
            if len(w)>=3: words.add(w)
    p.write_text("\n".join(sorted(words))+"\n",encoding="utf-8")
    man[name]={"roots":roots,"terms":len(words),"bytes":p.stat().st_size}
    print(name,man[name],flush=True)
(OUT/"mesh_manifest.json").write_text(json.dumps(man,indent=1),encoding="utf-8")
