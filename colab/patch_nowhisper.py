"""Remove every Whisper transcription path from lecture.py. Cohere open weights is the only ASR
engine: if it is not configured the run stops loudly instead of switching engines.

What this rewrites:
  _transcribe_chunk_impl  the old Gemini-then-Groq-whisper chunk transcriber -> raises
  transcribe_chunk        its wrapper -> raises
  t1_call                 the per-chunk call -> Cohere only, raises if COHERE_LOCAL is unset
  groq                    the helper that posted audio to Groq whisper -> raises
  the manifest label, the engine list and the module docstring -> cohere-local
"""
import pathlib
import py_compile

import sys
p = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/bot/lecture.py")
src = p.read_text()
if "the Whisper transcription path is removed" in src:
    print("whisper removal already applied", flush=True)
    raise SystemExit(0)


def cut(start_marker, end_marker, replacement):
    global src
    a = src.index(start_marker)
    b = src.index(end_marker, a)
    src = src[:a] + replacement + src[b:]


cut(
    "def _transcribe_chunk_impl(",
    "def transcribe_chunk(",
    '''def _transcribe_chunk_impl(state, path, tag, prev_tail="", first="gemini"):
    """Removed: this was the Gemini-then-Groq-whisper chunk transcriber. The pipeline has one ASR
    engine now, so any call here is a configuration error and stops the run."""
    raise RuntimeError("the ASR engine is Cohere open weights only; the Whisper transcription path is removed")

''',
)

cut(
    'def transcribe_chunk(state, path, tag, prev_tail=""):',
    "def clean(t):",
    '''def transcribe_chunk(state, path, tag, prev_tail=""):
    """Removed with _transcribe_chunk_impl: one ASR engine only."""
    raise RuntimeError("the ASR engine is Cohere open weights only; the Whisper transcription path is removed")

''',
)

cut(
    "def t1_call(path, prompt, tries=4):",
    "def build_transcript_t1(",
    '''def t1_call(path, prompt, tries=4):
    """One transcription request per chunk, Cohere open weights only. There is no second engine:
    if Cohere is not configured the run stops here instead of switching to Whisper."""
    if os.environ.get("COHERE_LOCAL") != "1":
        raise RuntimeError("ASR engine is Cohere open weights only: COHERE_LOCAL=1 is required, no fallback engine exists")
    return cohere_local(path)

''',
)

cut(
    'def groq(path, model="whisper-large-v3", tries=2):',
    "def gemini_ts(",
    '''def groq(path, model="", tries=2):
    """Removed: this posted audio to Groq's whisper endpoints. No ASR request leaves the pipeline
    for any engine other than Cohere."""
    raise RuntimeError("the ASR engine is Cohere open weights only; the Whisper request path is removed")

''',
)

src = src.replace('print(f"chunk {i+1}/{len(chunks)} ok (whisper-large-v3/t1)", flush=True)',
                  'print(f"chunk {i+1}/{len(chunks)} ok (cohere-local)", flush=True)')
src = src.replace('return text, total, ["whisper-large-v3/t1"]', 'return text, total, ["cohere-local"]')
src = src.replace('{"model": "whisper-large-v3", "language": None, "style": "colloq", "glossary": "per-lecture"}',
                  '{"model": "cohere-transcribe-2.0", "language": None, "style": "colloq", "glossary": "per-lecture"}')
src = src.replace(
    'Engines (all free tier): audio is transcribed ONLY by dedicated transcription models - Gemini 3.5 Transcribe (primary), Groq whisper-large-v3 / whisper-large-v3-turbo (overflow) - never general chat/flash models',
    'Engine: audio is transcribed by ONE engine, Cohere open weights (CohereLabs/cohere-transcribe-2.0), locally on a GPU. There is no Whisper path and no fallback engine: if Cohere is unavailable the run stops',
)
src = src.replace(
    'GROQ_WHISPER = ["whisper-large-v3", "whisper-large-v3-turbo"]',
    'GROQ_WHISPER = []   # retired: no Whisper model is ever requested',
)
src = src.replace(
    'local VAD chunks of ~27 s cut in silences, zero overlap, whisper-large-v3 with language unset and a colloquial style line plus a',
    'silence-aligned chunks (T1_CHUNK seconds, cut only in a detected silence, zero overlap), Cohere open weights on the GPU, plus a',
)

p.write_text(src)
py_compile.compile(str(p), doraise=True)
print("whisper path removed", flush=True)
