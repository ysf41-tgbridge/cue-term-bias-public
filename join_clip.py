#!/usr/bin/env python3
"""Rebuild the 30 s clip from the base64 chunks committed to this repo, then verify it."""
import base64, hashlib, pathlib

HERE = pathlib.Path(__file__).resolve().parent
SINGLE = HERE / "clip_b64.txt"
CHUNKS = [SINGLE] if SINGLE.exists() else sorted((HERE / "clip_chunks").glob("part*.b64"))
EXPECTED_MD5 = "072499d2366df0c2c0a58c806294312c"
EXPECTED_BYTES = 960078

data = base64.b64decode("".join(p.read_text(encoding="ascii") for p in CHUNKS))
out = HERE / "renal_30s.canonical16k.wav"
out.write_bytes(data)
ok = len(data) == EXPECTED_BYTES and hashlib.md5(data).hexdigest() == EXPECTED_MD5
print("CLIP", len(CHUNKS), "chunks ->", len(data), "bytes", hashlib.md5(data).hexdigest(), "OK" if ok else "MISMATCH")
raise SystemExit(0 if ok else 1)
