"""Remove the Whisper transcription path from lecture.py. Cohere open weights is the only ASR engine:
if it is not configured the run stops loudly instead of switching engines."""
import pathlib
import py_compile

p = pathlib.Path("/tmp/bot/lecture.py")
src = p.read_text()

NEW_T1 = '''def t1_call(path, prompt, tries=4):
    """One transcription request per chunk, Cohere open weights only. There is no second engine:
    if Cohere is not configured the run stops here instead of switching to Whisper."""
    if os.environ.get("COHERE_LOCAL") != "1":
        raise RuntimeError("ASR engine is Cohere open weights only: COHERE_LOCAL=1 is required, no fallback engine exists")
    return cohere_local(path)

'''
start = src.index("def t1_call(path, prompt, tries=4):")
end = src.index("def build_transcript_t1(")
src = src[:start] + NEW_T1 + "\n" + src[end:]

NEW_CHUNK = '''def transcribe_chunk(state, path, tag, prev_tail=""):
    """Removed: the pipeline has one ASR engine. A call here means the run was configured for a
    different engine, so it fails loudly instead of falling back to Whisper."""
    raise RuntimeError("the ASR engine is Cohere open weights only; the Whisper transcription path is removed")

'''
s0 = src.index('def transcribe_chunk(state, path, tag, prev_tail=""):')
s1 = src.index("def clean(t):")
src = src[:s0] + NEW_CHUNK + src[s1:]

src = src.replace('print(f"chunk {i+1}/{len(chunks)} ok (whisper-large-v3/t1)", flush=True)',
                  'print(f"chunk {i+1}/{len(chunks)} ok (cohere-local)", flush=True)')
src = src.replace('return text, total, ["whisper-large-v3/t1"]', 'return text, total, ["cohere-local"]')

p.write_text(src)
py_compile.compile(str(p), doraise=True)
print("whisper path removed", flush=True)
