#!/usr/bin/env python3
"""Audio chain before Cohere, measured arm by arm on the whole lecture.

Arms:
  levels   ffmpeg loudnorm (EBU R128) + highpass 80 Hz, then 16 kHz mono
  dfn3     the same, then DeepFilterNet3 (the v0.5.6 build and ONNX model from the Dec 28 trial),
           run at 48 kHz with delay compensation and brought back to 16 kHz

Each arm is cut into the same 30 s windows and transcribed by Cohere, so the only thing that changes
between arms is the audio. Nothing here decides whether the audio is better; the scores do.

Usage: python audio_chain.py <audio> <outdir> [levels|dfn3|both]
"""
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

DF_BIN_URL = "https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-x86_64-unknown-linux-musl"
DF_MODEL_URL = "https://raw.githubusercontent.com/Rikorose/DeepFilterNet/v0.5.6/models/DeepFilterNet3_onnx.tar.gz"
DF_BIN_SHA = "70775e251eee44c0f2451a1e833326cf8bcbbe304d3e7cd12851e6fce72ef7da"
DF_MODEL_SHA = "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616"
ASR = "CohereLabs/cohere-transcribe-2.0"


def sha(p: pathlib.Path) -> str:
    return hashlib.file_digest(p.open("rb"), "sha256").hexdigest()


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def levels(src: pathlib.Path, dst: pathlib.Path) -> dict:
    """Loudness to EBU R128 -16 LUFS with -1.5 dBTP, highpass at 80 Hz, 16 kHz mono."""
    t0 = time.time()
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src),
         "-af", "loudnorm=I=-16:TP=-1.5:LRA=11,highpass=f=80",
         "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)])
    return {"arm": "levels", "seconds": round(time.time() - t0, 2), "sha256": sha(dst),
            "bytes": dst.stat().st_size, "filter": "loudnorm=I=-16:TP=-1.5:LRA=11,highpass=f=80"}


def dfn3(src: pathlib.Path, dst: pathlib.Path, work: pathlib.Path) -> dict:
    """DeepFilterNet3 on the levelled audio: 48 kHz in, delay compensated, 16 kHz out."""
    binp, model = work / "deep-filter", work / "DeepFilterNet3_onnx.tar.gz"
    if not binp.exists():
        urllib.request.urlretrieve(DF_BIN_URL, binp)
        binp.chmod(0o755)
    if not model.exists():
        urllib.request.urlretrieve(DF_MODEL_URL, model)
    assert sha(binp) == DF_BIN_SHA, "deep-filter binary is not the Dec 28 build"
    assert sha(model) == DF_MODEL_SHA, "DeepFilterNet3 model is not the Dec 28 model"
    up = work / "in_48k.wav"
    # deep-filter keeps the input's basename and writes it into its output directory (default "out"),
    # so give it an empty directory of its own instead of guessing at a suffix.
    odir = work / "dfout"
    odir.mkdir(exist_ok=True)
    for stale in odir.glob("*"):
        stale.unlink()
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-ac", "1", "-ar", "48000",
         "-c:a", "pcm_s16le", str(up)])
    t0 = time.time()
    r = run([str(binp), "-D", "-m", str(model), "-o", str(odir), str(up)],
            env={**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"})
    secs = round(time.time() - t0, 2)
    made = sorted([w for w in odir.glob("*.wav") if w.resolve() != up.resolve()])
    assert made, f"deep-filter produced nothing in {odir}: {r.stdout[-400:]} {r.stderr[-400:]}"
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(made[0]), "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(dst)])
    return {"arm": "dfn3", "filter_seconds": secs, "sha256": sha(dst), "bytes": dst.stat().st_size,
            "binary_sha256": DF_BIN_SHA, "model_sha256": DF_MODEL_SHA, "delay_compensation": True}


def peak_normalise(src: pathlib.Path, dst: pathlib.Path, target_db: float = -1.0) -> dict:
    """Peak-normalise to a fixed ceiling: one pass to read max_volume, one to apply the gain.

    loudnorm targets loudness (EBU R128) and leaves peaks wherever they fall; this targets the peak
    itself, which is what the "raise the gain" arm is about.
    """
    t0 = time.time()
    r = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(src), "-af", "volumedetect",
                        "-f", "null", "-"], check=True, capture_output=True, text=True)
    max_db = None
    for line in (r.stderr or "").splitlines():
        if "max_volume:" in line:
            max_db = float(line.split("max_volume:")[1].split("dB")[0].strip())
    assert max_db is not None, "volumedetect gave no max_volume"
    gain = round(target_db - max_db, 2)
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-af", f"volume={gain}dB",
         "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)])
    return {"arm": "peak", "measured_max_db": max_db, "gain_db": gain, "target_db": target_db,
            "seconds": round(time.time() - t0, 2), "sha256": sha(dst), "bytes": dst.stat().st_size}


def transcribe(wav: pathlib.Path, outdir: pathlib.Path, tag: str) -> dict:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    segs = outdir / f"{tag}_segs"
    segs.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(wav), "-ac", "1", "-ar", "16000",
         "-f", "segment", "-segment_time", "30", str(segs / "seg_%03d.wav")])
    files = sorted(segs.glob("seg_*.wav"))
    processor = AutoProcessor.from_pretrained(ASR)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(ASR)
    model.eval()
    texts, started = [], time.time()
    for i, f in enumerate(files):
        inputs = processor.apply_transcription_request(str(f), language=None)
        with torch.inference_mode():
            out = model.generate(**inputs.to(model.device, dtype=model.dtype))
        texts.append(processor.decode(out, skip_special_tokens=True,
                                      audio_chunk_index=inputs.get("audio_chunk_index"))[0].strip())
        print("SEG", tag, i, len(texts[-1]), flush=True)
    (outdir / f"transcript_{tag}.txt").write_text("\n".join(texts) + "\n", encoding="utf-8")
    return {"arm": tag, "windows": len(files), "seconds": round(time.time() - started, 1),
            "chars": sum(len(t) for t in texts)}


def main(argv: list[str]) -> int:
    audio, outdir = pathlib.Path(argv[1]), pathlib.Path(argv[2])
    which = argv[3] if len(argv) > 3 else "both"
    outdir.mkdir(parents=True, exist_ok=True)
    work = outdir / "work"
    work.mkdir(exist_ok=True)
    meta = {"source": str(audio), "source_sha256": sha(audio), "arms": {}}

    lev = outdir / "levels_16k.wav"
    meta["arms"]["levels"] = levels(audio, lev)
    print("LEVELS", json.dumps(meta["arms"]["levels"]), flush=True)

    arms = []
    if which in ("levels", "both"):
        arms.append(("levels", lev))
    if which in ("dfn3", "both", "dfn3peak"):
        den = outdir / "dfn3_16k.wav"
        meta["arms"]["dfn3"] = dfn3(lev, den, work)
        print("DFN3", json.dumps(meta["arms"]["dfn3"]), flush=True)
        arms.append(("dfn3", den))
    if which in ("dfn3peak", "both"):
        pk = outdir / "dfn3peak_16k.wav"
        meta["arms"]["dfn3peak"] = peak_normalise(den, pk)
        print("PEAK", json.dumps(meta["arms"]["dfn3peak"]), flush=True)
        arms = [a for a in arms if a[0] != "dfn3"] + [("dfn3peak", pk)]

    for tag, wav in arms:
        meta["arms"][tag].update(transcribe(wav, outdir, tag))
        print("TRANSCRIBED", tag, json.dumps(meta["arms"][tag]), flush=True)

    (outdir / "audio_chain.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("CHAIN_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
