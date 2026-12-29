# EXPERIENCE — runner surfaces, mechanics, and measured results

Numbers and mechanisms only. Every entry states what was observed, where, and whether it is proven.

## 1. Runner surfaces

| surface | observed | status |
| --- | --- | --- |
| Colab (3 notebooks, 2 browser configs) | kernel never attaches: Connect button stays "Reconnect", Files pane reads "Connecting to a runtime to enable file browsing", no `/content/mods`, no cell execution counter. Notebook cells never ran. | proven |
| Colab output frames | `*.colab.googleusercontent.com/outputframe.html` fails with `ERR_TUNNEL_CONNECTION_FAILED`; cell output is unreadable from this browser. Only the Files pane is readable. | proven |
| GitHub Codespaces | codespace created on ysf41-tgbridge (2-core offered, free). Editor host `<name>.github.dev` fails with `ERR_TUNNEL_CONNECTION_FAILED` twice; github.com loads on the same lease. No terminal reachable. | proven |
| GitHub web editor commit | works. `payload.py`, 21,787 B, committed to `main` of the private repo `ysf41-tgbridge/cue-term-bias-run`. | proven |
| GitHub file-upload form | hangs at "Uploading 1 of 1 files"; commit then refuses with "add some files to include in this commit". Binary files cannot enter this way. | proven |
| GitHub Actions | runs server-side, so only HTTPS reads of logs and artifacts are needed. Not yet run from here. | unproven |
| Local workspace box | 1 CPU core, 1 GB RAM, no torch. Cannot host a 1.7B ASR model. | proven |
| Kaggle / HF | need an API token or a card. Excluded by the free-only rule. | proven |

## 2. Colab mechanics that cost time

- "Too many sessions" clears only through Manage sessions > Terminate other sessions > Close.
- Connect must be pressed before any run; the toolbar Run all does nothing until then.
- Runtime > Restart session and run all > Yes is the only reliable start.
- The Files pane (refresh, then look for `/content/mods`, then the output file) is the only progress signal available from this browser.

## 3. Package installs

- Colab's image already ships torch. A plain `pip install qwen-asr` re-resolves and rebuilds torch; two attempts (pinned, unpinned) sat past 10 and 13 minutes.
- `pip install --no-deps qwen-asr` is the intended fix.
- That fix was never tested: the kernel never attached, so the install cell never executed. Unverified, not proven.

## 4. Lease policy

- Colab writes output into the open page, so the lease has to span the whole run, and monitors lose passes while it is held.
- Correct pattern: the run writes its results to a file, the lease covers only reading that file, analysis happens outside the browser.

## 5. Wake reliability

- Task-agent self-wakes failed to deliver twice on 2026-12-29 (15:26 and 15:52, the second still unfired at 15:57). Supervision has to come from the main agent's wakes.

## 6. Measured results

Engine comparison on the 30 s clip, no hotwords, no initial prompt, no correction (`engine_pilot_20261229/RESULTS_ar.md`):

| engine | words | difflib similarity | shared terms | reference terms missed |
| --- | --- | --- | --- | --- |
| QwenCleo (current) | 56 | 0.6496 | 12/15 | creatinine, function, uric |
| A: Seif-Eldeen whisper-medium-arabic-codeswitched-ct2 | 61 | 0.5574 | 6/15 | acid, acids, base, blood, creatinine, function, metabolism, urea, uric |
| B: FUTO turbo_egy_acft q5_0 | 30 | 0.0440 | 0/15 | all |

Engine A false additions: `acid-base`, `functional`, `functions`. Engine B entered a repetition loop ("ويبقى الـElectricity") and produced no usable text.

Full lecture, QwenCleo on Colab 42: 48/48 segments, 3,393-token transcript (`stage6_flow_comparison_20261229/transcript_segmented_42.txt`).

Against the real Flow verbatim (3,664 words / 23:53), after normalisation (36 timestamps stripped, 1,498 fragments merged): our 3,393 tokens vs reference 3,700, ratio 0.917; unique English terms ours 163, reference 152, shared 109 (`comparison_vs_real_flow_v2.json`).

Prompt-text decode context: PLAIN 12/15, similarity 0.6496; CTX 12/15, similarity 0.6325. Term movement zero.

Constrained decode (clip): PLAIN 12/15, similarity 0.6496; constrained 12/15, similarity 0.6325. Term movement zero.

plain_api baseline on the clip, frozen scorer `eval-20261229-1`: 12/15 term recall, similarity 0.6496.

Other tool's transcript of the same clip, no correction layer, frozen scorer: 3/15, 2 false additions (`environment`, `functional`), similarity 0.2727. Per term: only "blood analysis" is correct English; "renal functional impairment" came back as "renal functional environment"; the other nine (renal functions, excretion, urea, uric acid, creatinine, acid base balance, acids, metabolism, electrolyte balance) are Arabic or Arabic-Latin transliteration.

Earlier pipeline, from memory records (not re-measured here): Whisper large-v3 alone caught 72/143 English terms against Flow's transcript; dictionary correction 0.73 to 0.81; per-lecture auto dictionary applied by voting 0.73 to 0.79.

## 7. Unproven

- `--no-deps` as the install fix (never executed).
- GitHub Actions as a working surface from this browser.
- Whether any decode-side lever moves term recall at all: two levers tested, both zero.
- Whether Codespaces would work from a different network route.
- Engine B's true quality: it ran with pywhispercpp defaults, not FUTO's own recipe (VAD and no-fallback).
- Anything about other clips: every number above comes from one 30 s clip, or one 24-minute lecture for the Flow comparison.

## 2026-12-29 late: the open pipeline on the runner (run 52559468497)

- A GitHub job that is green is not a job that ran. The earlier full run (52554244219) reported success
  while three steps had died, because each carried `continue-on-error: true`. Both workflows now let a
  failed step fail the job, and the artifact uploads only when the steps pass.
- The runner image has no ffmpeg. Every transformers audio loader that takes a file path decodes through
  it, so `ValueError('ffmpeg was not found but is required to load audio files from filename')` killed
  Cohere, Voxtral and the clip-2 step in the same run. Install ffmpeg in the workflow.
- Cohere Transcribe 2.0 cannot be driven by the generic ASR pipeline: `generate` needs the decoder prompt
  that carries language and transcript mode, and only `AutoProcessor.apply_transcription_request` adds it.
  Use the model card's own call, not `pipeline(...)`.
- A runner layout helper that writes to `Path(__file__).parent.parent / "work"` writes outside the
  checkout, so the artifact path finds nothing. Lay out work inside the repo.
- Load one large model at a time: Cohere is 4.3 GB and the Qwen3-4B text model about 8 GB; transcribe both
  clips first, free Cohere, then load the text model, or a 16 GB runner is close to the edge.

### Measured, clip 1 (15 terms) and clip 2 (held out, 17 terms), scorer eval-20261229-1
- clip 1: Cohere alone 10/15, sim 0.7317, 2 false additions; + terms 12/15, 0.7642, 2; + review 12/15,
  0.7642, 2 (review returned the text unchanged).
- clip 2: Cohere alone 11/17, 0.5085, 6 false additions; + terms 11/17, 0.5085, 5 (seconding -> sphincter
  removed a false addition, recall unchanged); + review 11/17, 0.5085, 5 ("inferior physical" ->
  "inferior pubic").
- The layer recovers a term only when the model's Arabic form matches the transcript verbatim; a clitic
  prefix (لليوريا for اليوريا) makes it miss. That is the next thing to fix in the layer, not in the engine.

## 2026-12-29 later: the clitic-prefix fix in the layer (run 52563735517)

The layer missed a term whenever the transcript carried an Arabic clitic on it: the model listed
اليوريا, the transcript had لليوريا, and a plain substring test found nothing. Matching is now per
token, with the clitic prefixes (ال، لل، وال، بال، كال، فال and the single letters و ل ب ف) stripped
for the comparison and kept on the replacement. Arabic elides the article's alif after li-, so
لليوريا is built explicitly: ل + اليوريا -> لليوريا, which is why plain concatenation misses it.

Clip 1, frozen scorer: Cohere alone 10/15 at 0.7317 with 2 false additions; + terms 13/15 at 0.7317
with 2; + review 13/15 at 0.7317 (review returned the text unchanged). Three terms recovered: urea,
uric, creatinine. Missing now only function and metabolism. Keeping the clitic in the output holds
similarity at exactly Cohere's own 0.7317; dropping the clitic instead would give the same 13/15 at
0.748. The instruction is to keep it.

Clip 2: 11/17 at 0.5085, 6 false additions before the layer and 5 after, unchanged by this fix
(nothing in that clip's term list sits behind a clitic). Review changed one word there,
"inferior physical" -> "inferior pubic".

## 2026-12-29 evening: model size was not the lever, the matcher was

Ran the same term-extraction stage on the same Cohere transcripts, same layer code, same frozen
scorer, one model per runner, all quantized to fit 16 GB:

| model | clip 1 after | false additions | similarity | seconds | clip 2 |
|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 q4_K_M | 13/15 | 2 | 0.7317 | 30.3 | 11/17 |
| Gemma 3 12B q4_K_M | 13/15 | 2 | 0.7317 | 80.8 | 11/17 |
| Qwen3-14B q4_K_M | did not finish in 20 min on 4 cores | | | | |
| gpt-oss-20b | did not finish in 20 min on 4 cores | | | | |

Both models that finished reached the same recall with the same false additions. Gemma bought
different coverage (metabolism instead of uric), not more of it. What actually moved the number was
the layer's matching, not the model: phrase matching plus Arabic spelling normalisation took clip 1
from 13/15 to 14/15, and the last missing term ("function") is a singular/plural disagreement in the
reference, not something a layer may fix by rewriting what was spoken.

Also measured:
- The review stage is harmful. On clip 1 it cost similarity for no gain; on clip 2 it turned
  "seconding" into "thickening". It is off by default in gemini_pipeline.py, behind --review.
- Gemini text layer, one request per clip: flash-lite 14/15 at 0.7642 on clip 1, and on clip 2 it
  scores worse than Cohere alone because it corrects real anatomy ("inferior physical" ->
  "inferior vesical") that Flow's own reference has wrong. The scorer measures agreement with Flow.
- The Gemini app's default model ("المُتكيّف" / Adaptive, no picker offered on that account) scored
  the same as the API models: 14/15 at 0.7559 on clip 1, no movement on clip 2.
- Free-tier ceilings, read from AI Studio: flash-lite 15 RPM / 250K TPM / 500 RPD; flash-class
  (3.8, 3.6, 4 Hydrogen, Helium) 5 RPM / 250K TPM / 20 RPD; Gemma 4 31B and 26B 30 RPM / 16K TPM /
  14,400 RPD; the 4-series names not on the free tier at all report limit 0.
- Because a whole lecture is ~6k tokens and the window is 1M, the term stage is ONE request per
  lecture, not one per segment. That turns a 20-request-a-day ceiling into 20 lectures a day.

## 2026-12-29 night: the whole lecture, end to end (run 52580383352)

Cohere on 23:53 of audio, cut into 48 windows of 30 s, 4 CPU cores: 382.6 s total, 6.4 minutes,
about 3.7x faster than realtime; 6.3-8.9 s per window. Output 20,006 characters, 3,430 words
against Flow's 3,506, so the transcription half scales fine.

Against Flow's full transcript (timestamps stripped first), frozen scorer:
- Cohere alone: 108/188 terms, 57.4%, similarity 0.5153, 29 false additions.
- Plus the term layer as one request over the whole transcript (2.85 s): 109/188, 0.5156, 27.

The layer fails at length, and not quietly: given 20,000 characters the model returned 79 pairs of
which 53 were English-to-English no-ops ("neck of the urinary bladder", "ejaculatory duct"), i.e. it
listed the terms that were already Latin instead of the Arabic-rendered ones. On a 30 s clip the
same prompt finds the Arabic terms; on a lecture it does not. Next attempt at this stage should ask
for Arabic-script words only, or run over a few large chunks rather than the whole transcript.

Colab is not an option from the cloud browser: a brand-new notebook created on Drive 41 and opened
from Drive on T4 answers Connect with "Sorry, we were unable to connect to your backend. This may be
due to a restriction in your location." The public repo runner is the path that works.

Future option the owner floated and deferred: keep the lecture audio in the cloud only until the
transcript exists, then delete the audio and keep the transcript.

### Chunking and the Arabic-side ask, measured on the whole lecture

| variant | terms of 188 | similarity | false additions |
|---|---|---|---|
| Cohere alone | 108 | 0.5153 | 29 |
| one request, "restore" wording | 109 | 0.5156 | 27 |
| 6 chunks, Arabic-side-only wording | 116 | 0.5303 | 39 |
| 6 chunks, "restore" wording | 125 | 0.5363 | 41 |

Chunking is the change that moves recall (+17 with the old wording). The Arabic-side-only wording is
worse than the old wording on recall (116 against 125) for two fewer false additions. Every variant
raises false additions against Cohere alone, so none of them is a free win, and the chunks do not
agree with each other: in the restore run 39 pairs appeared in two or more chunks and 251 in exactly
one, and one chunk in each run returned nothing at all. The layer works on a 30 s clip and does not
yet work on a lecture.

### The conservative filter (two chunks must agree, or the Arabic must not be an ordinary word)

Of 290 distinct pairs the six chunks proposed, 176 passed the filter and 114 were dropped; 137 of the
kept ones matched a token and were applied.

| | terms of 188 | similarity | false additions |
|---|---|---|---|
| Cohere alone | 108 | 0.5153 | 29 |
| 6 chunks, restore wording | 125 | 0.5363 | 41 |
| + conservative filter | 124 | 0.5345 | 47 |

The filter holds recall but makes false additions worse, not better. The pairs that survive are the
transliterated Arabic words that really are English terms, and the English we put in is often right
but is not the word Flow wrote ("neck" for نيك, "site" for سايت, "bladder" for بلادر, "blood supply"
for البلاد سبلاي). The frozen scorer counts each as something we added. With this scorer we cannot
separate "we added a term Flow missed" from "we added a wrong word", and that is a measurement limit
rather than a tuning problem.

### A second measure, beside the frozen scorer: coverage of a canonical term list, and inventions

The frozen scorer compares against Flow's text, so a correct term Flow spelled differently counts as an
addition. The second measure uses a curated list of the 155 English medical terms this lecture should
contain (built from Flow's Latin tokens plus the anatomy, spelled correctly, Flow's misspellings folded
into the right form) and reports two numbers: how many of those terms appear, and how many English
words in the output are not on the list.

| variant | canonical found | inventions | old scorer terms | old false additions |
|---|---|---|---|---|
| Cohere alone | 102/155 (65.8%) | 27 | 108/188 | 29 |
| 6 chunks, restore wording | 127/155 (81.9%) | 29 | 125/188 | 41 |
| + conservative filter | 127/155 (81.9%) | 36 | 124/188 | 47 |

The layer restores 25 more target terms and adds only 2 new English words. Most of the old scorer's 41
"false additions" were terms Flow spelled differently or left in Arabic. The conservative two-chunk
filter is therefore retired: same coverage, seven more inventions.

Residue inventions in the best variant are mostly Cohere's mishearings (mail for ميل, pinal, pinus,
ingual, venal, obterior, melioristhra, castration, semester, tutorial) rather than layer additions.
Still missing after the layer, 28 terms, mostly words Cohere did not hear at all: anus,
catheterization, cavernosum, clitoris, fascia, gland(s), implants, inflammation, lateral, ligament,
oblique, reductive, rupture, saphenous, septum, skeleton, stricture, tendon, trauma, uterus, vagina,
vein(s), viscera.

## Audio chain before the engine (Dec 29, run 52607867822)

Flow has audio prep and cleaning stages before its transcriber, so we built and measured the same two
on the full Renal_8d lecture, everything else held: same engine (Cohere), same 30 s windows, same
canonical-term measure (155 terms).

| arm | what it is | terms | inventions | missing |
|---|---|---|---|---|
| raw | the m4a as delivered, straight to the engine | 102/155 | 27 | 53 |
| levels | ffmpeg loudnorm I=-16 TP=-1.5 LRA=11 + highpass 80 Hz, 16 kHz mono | 105/155 | 29 | 50 |
| dfn3 | levels, then DeepFilterNet3 (v0.5.6 binary, DeepFilterNet3_onnx model, -D delay compensation, 48 kHz in / 16 kHz out) | 111/155 | 32 | 44 |

Of the 53 terms raw missed, levels brings back 6 (branches, bulb, dilated, function, inflammation,
uterine) and loses 3 (bulbous, meatus, seminal). dfn3 brings back 13 (branches, bulb, difference,
dilated, ducts, function, head, inflammation, mucosa, narrowest, penis, uterus, viscera) and loses 4
(deferens, meatus, nerves, seminal). Transcript length is unchanged within 0.3% (32,018 / 32,013 /
31,926 characters), so no arm truncates or pads the lecture.

The denoiser does not invent speech, but it does mishear differently. Every one of the 5 extra
inventions dfn3 shows over raw is a re-spelling of a word that is in the raw audio: benight/benial =
penile, botanical/bonyndal = pudendal, mitochondria/mucosis/metas = meatus, deranged = drainage,
branous/membranes = membranous, ymph = lymph, narwhal = navicular. Nothing new is claimed about the
anatomy. The one to watch is "external urethral mitochondria": a mis-spelling of meatus that the
canonical measure counts as an invention, and the sort of artifact a denoiser can cause. It costs
nothing on coverage, but it is the reason not to read the invention count as a pure win either way.

Verdict so far: denoising buys 6 terms over levelling alone and 9 over raw, and costs 5 more
invention-shaped tokens. The levelling step alone buys 3 and costs 2. Both arms are cheap (13 s and
100 s of CPU for a 24-minute lecture). What this does not show is whether the engine likes the audio
or whether the terms come back because the signal is cleaner; that needs the same comparison on a
second lecture.
