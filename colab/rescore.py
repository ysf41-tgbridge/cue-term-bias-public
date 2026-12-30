"""Re-score the finished run properly: the final transcript (post term layer and gate), not the raw
first pass, with the gate's repair table loaded from the bot repo so the gate actually fires."""
import json, os, sys

os.chdir("/tmp/bot")
sys.path.insert(0, "/tmp/res")
sys.path.insert(0, "/tmp/bot")
import gemma_rerun as gr
import termgate as tg

tbl = tg.load_table()
print("repair table entries:", len(tbl), flush=True)
out = {}
for name in ("lecture.transcript.txt", "lecture.transcript.raw.txt"):
    p = os.path.join("/tmp/out", name)
    if not os.path.exists(p):
        continue
    text = open(p, encoding="utf-8", errors="replace").read()
    raw = gr.canon_score(text)
    gated_text, log = tg.repair(text, tbl)
    gated = gr.canon_score(gated_text)
    unk = tg.unknown_english(gated_text, tg.sections_for("Renal Anatomy"))
    out[name] = {"words": len(text.split()), "raw": raw["coverage"], "raw_inv": raw["invention_count"],
                 "gated": gated["coverage"], "gated_inv": gated["invention_count"],
                 "repairs": len(log), "unknown": len(unk)}
    print(name, json.dumps(out[name]), flush=True)
    if name == "lecture.transcript.txt":
        open("/tmp/out/rescored_gated.txt", "w", encoding="utf-8").write(gated_text)
print("RESCORE " + json.dumps(out), flush=True)
