import json,urllib.parse,urllib.request
EP="https://id.nlm.nih.gov/mesh/sparql"
Q="""PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?tn (COUNT(DISTINCT ?d) AS ?n) WHERE {{
  ?d meshv:treeNumber ?tnode . ?tnode rdfs:label ?tn .
  FILTER(STRSTARTS(STR(?tn), "{root}"))
}} GROUP BY ?tn ORDER BY ?tn LIMIT 40"""
for root in ["A16","G07","G08","A10","B3","C","D27","G02","H1"]:
    url=EP+"?"+urllib.parse.urlencode({"query":Q.format(root=root),"format":"JSON","inference":"false"})
    try:
        with urllib.request.urlopen(url,timeout=60) as r: d=json.loads(r.read())
        rows=[(b["tn"]["value"], b["n"]["value"]) for b in d["results"]["bindings"]]
        print(root, rows[:12])
    except Exception as e:
        print(root,"ERR",type(e).__name__,str(e)[:80])
