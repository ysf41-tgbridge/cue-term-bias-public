"""Cache the Cohere open weights on Drive once, then compare loading from Drive with a fresh
Hugging Face download. Measures all three numbers it needs: download, copy to Drive, load from Drive.
Runs in a fresh VM: it downloads first, so the download time is measured, not assumed."""
import json, os, shutil, subprocess, time
import torch

T0 = time.time()
def log(m): print("[[%7.1f]] %s" % (time.time() - T0, m), flush=True)

MODEL = "CohereLabs/cohere-transcribe-2.0"
DST = "/content/drive/MyDrive/cohere-weights/cohere-transcribe-2.0"
HUB = os.path.expanduser("~/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0")

def du(p):
    r = subprocess.run(["du", "-sm", p], capture_output=True, text=True)
    return (r.stdout.split()[0] + " MB") if r.returncode == 0 and r.stdout.strip() else "?"

# ---- 1. fresh download from Hugging Face (measured) ----
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.float16 if DEV == "cuda" else torch.float32
log("device %s (%s)" % (DEV, DT))
t = time.time()
proc = AutoProcessor.from_pretrained(MODEL)
m = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL, dtype=DT).to(DEV)
download_and_load = round(time.time() - t, 1)
log("HF download + load %.1fs (cache %s)" % (download_and_load, du(HUB)))

# ---- 2. mount Drive as the signed-in account and copy the weights once ----
if not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")
else:
    log("drive already mounted by the notebook")
who = subprocess.run(["bash", "-lc", "ls /content/drive/MyDrive 2>/dev/null | head -5"], capture_output=True, text=True).stdout.strip().splitlines()
log("drive mounted: %s | free: %s" % (who, subprocess.run(["df", "-h", "/content/drive/MyDrive"], capture_output=True, text=True).stdout.strip().splitlines()[-1]))

src_snap = None
snaps = os.path.join(HUB, "snapshots")
if os.path.isdir(snaps):
    for d in sorted(os.listdir(snaps)):
        cand = os.path.join(snaps, d)
        if os.path.exists(os.path.join(cand, "config.json")):
            src_snap = cand
need = ["config.json", "model.safetensors"]
have = [f for f in need if os.path.exists(os.path.join(DST, f))]
if src_snap and len(have) < len(need):
    os.makedirs(DST, exist_ok=True)
    t = time.time()
    subprocess.run(["cp", "-rL", src_snap + "/.", DST + "/"], check=False)
    copy_s = round(time.time() - t, 1)
else:
    copy_s = 0.0
log("COPY to Drive %.1fs -> %s" % (copy_s, du(DST)))

# ---- 3. load straight from Drive (measured, on a warm Python but cold page cache for Drive) ----
del m
torch.cuda.empty_cache()
t = time.time()
proc2 = AutoProcessor.from_pretrained(DST)
m2 = AutoModelForSpeechSeq2Seq.from_pretrained(DST, dtype=DT).to(DEV)
drive_load = round(time.time() - t, 1)
log("LOAD FROM DRIVE %.1fs" % drive_load)

print("DRIVE_RESULT " + json.dumps({
    "device": DEV,
    "hf_download_and_load_seconds": download_and_load,
    "copy_to_drive_seconds": copy_s,
    "drive_load_seconds": drive_load,
    "hf_cache": du(HUB),
    "drive_copy": du(DST),
    "drive_folder": DST,
    "drive_listing": who,
}, ensure_ascii=False), flush=True)
log("DONE")
