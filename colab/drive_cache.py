"""Cache the Cohere open weights on Google Drive once, then measure loading from Drive against
downloading from Hugging Face. Prints the numbers; nothing is deleted from the HF cache."""
import json, os, shutil, subprocess, time
import torch

T0 = time.time()
def log(m): print("[[%7.1f]] %s" % (time.time() - T0, m), flush=True)

HUB = os.path.expanduser("~/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0")
DST = "/content/drive/MyDrive/cohere-weights/cohere-transcribe-2.0"

def du(p):
    r = subprocess.run(["du", "-sm", p], capture_output=True, text=True)
    return r.stdout.split()[0] + " MB" if r.returncode == 0 and r.stdout.strip() else "?"

log("HF cache: " + du(HUB))

from google.colab import drive
drive.mount("/content/drive")
log("drive mounted, free space: " + subprocess.run(["df", "-h", "/content/drive/MyDrive"], capture_output=True, text=True).stdout.strip().splitlines()[-1])

# copy the snapshot (the folder with the real weights) once
src_snap = None
snaps = os.path.join(HUB, "snapshots")
if os.path.isdir(snaps):
    for d in sorted(os.listdir(snaps)):
        cand = os.path.join(snaps, d)
        if os.path.exists(os.path.join(cand, "config.json")):
            src_snap = cand
log("snapshot: %s (%s)" % (src_snap, du(src_snap) if src_snap else "?"))

need = ["config.json", "model.safetensors", "tokenizer_config.json"]
have = [f for f in need if os.path.exists(os.path.join(DST, f))]
if src_snap and len(have) < 2:
    os.makedirs(DST, exist_ok=True)
    t = time.time()
    # copy real files (follow the snapshot symlinks), skip nothing else
    subprocess.run(["cp", "-rL", src_snap + "/.", DST + "/"], check=False)
    log("COPY to Drive %.1fs -> %s" % (time.time() - t, du(DST)))
else:
    log("Drive copy already present: %s" % du(DST))

# measure: load straight from Drive
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
t = time.time()
proc = AutoProcessor.from_pretrained(DST)
m = AutoModelForSpeechSeq2Seq.from_pretrained(DST, dtype=torch.float16).to("cuda")
drive_load = round(time.time() - t, 1)
log("LOAD FROM DRIVE %.1fs" % drive_load)

# measure: load from the local HF cache (what a fresh download is followed by)
t = time.time()
proc2 = AutoProcessor.from_pretrained("CohereLabs/cohere-transcribe-2.0")
m2 = AutoModelForSpeechSeq2Seq.from_pretrained("CohereLabs/cohere-transcribe-2.0", dtype=torch.float16).to("cuda")
local_load = round(time.time() - t, 1)
log("LOAD FROM LOCAL CACHE %.1fs" % local_load)

print("DRIVE_RESULT " + json.dumps({"hf_cache": du(HUB), "drive_copy": du(DST),
                                    "drive_load_seconds": drive_load, "local_cache_load_seconds": local_load,
                                    "drive_account": subprocess.run(["bash","-lc","ls /content/drive/MyDrive | head -5"],capture_output=True,text=True).stdout.strip().splitlines()}), flush=True)
log("DONE")
