# Lexicon gate + phonetic matcher, measured on Renal_8d (2026-12-30)

Transcript: `audio_chain/transcript_dfn3.txt` (Cohere on dfn3 audio, 24 min).
Measure: `gemma_rerun.canon_score` (155 canonical terms, inventions = English words outside the list).
Baseline: the delivered layer + curated short table, reproduced exactly from `term_ab/chunk*.raw`.

| arm | coverage | inventions |
| --- | --- | --- |
| base (delivered layer, reproduced) | 131/155 | 35 |
| base + chunk 3 recovered (tolerant parse) | 130/155 | 36 |
| gate L only (TA2 lexicon) | 123/155 | 28 |
| gate L + gate A (common Arabic) | 123/155 | 28 |
| matcher alone (TA2 lexicon, gates, tie rule) | 117/155 | 42 |
| base + both gates + matcher | 125/155 | 36 |
| base + both gates + matcher on the active set (300 terms) | 123/155 | 28 |
| gate L with TA2 + general English dictionary | 130/155 | 33 |
| gate L with TA2 + FMA + general English | 130/155 | 33 |

## What the numbers say

1. **The TA2 lexicon is too narrow to gate with.** It drops 109 of the 307 model pairs. Nine canonical
   terms go with them: analogue, bacteria, catheter, catheterization, cystic, deferens, narrow,
   pathology, seminal. Coverage 131 -> 123 while inventions only fall 35 -> 28.
2. **A general English dictionary widens the gate enough to keep coverage** (130/155) and still drops
   the twelve pairs whose English is not a word at all. The single canonical term it still loses is
   `catheterization` (not in hunspell en_US; it is a MeSH descriptor).
3. **Gate A (common Arabic) changes nothing on this lecture.** It drops 8 pairs, all of them already
   covered by gate L or by a duplicate span; coverage and inventions are identical.
4. **The matcher alone finds real terms** (111 -> 117: anatomical, cystic, deferens, glans, meatus,
   nerves, perineum, position, seminal, skeleton, vagina, vein, veins) **but adds ten inventions.**
5. **On top of the delivered layer the matcher adds nothing** (131 -> 131) and costs 1-3 inventions:
   after A1's pass the Arabic terms it could still reach are already resolved or are ordinary Arabic.
6. **The remaining 24 missing terms are mostly not in the transcript at all.** For 18 of them no
   Arabic token is within one edit of the term's skeleton (cavernosum, ligament, septum, skeleton,
   glands, implants, inflammation, difference, stricture, corpora...). The ceiling is the engine's
   hearing, not the layer. A lexicon layer cannot recover a word the transcriber never wrote.

## Where the headroom actually is (next arms)

The 35 inventions split into two kinds:

* engine mishearings that are in the raw transcript and only a repair pass can fix: benial, benight,
  bonyndal, branous, mucosis, ymph, pinal, venal, botanical, deranged, meliorithra;
* English the layer itself adds: site, organs, entry, shape, connects, tract, visceral, vulva, bulbar,
  benign, semester, tutorial, lecture, written, mcq, swelling, thickening, mucus, membranes,
  sphincters, castration, pre-prosthetic, reduct, reliable.

An English-side skeleton repair, gated by the lexicon and applied only when exactly one term matches,
turns several of the first kind into canonical terms: benial->penile, branous->membranous,
venal->venous, bonyndal->pudendal (one edit), deranged->drainage, meliorithra->male urethra. That is
the arm with real headroom on this lecture and it has not been measured yet.

## Limits of this measurement

* One lecture. The 155-term list is itself derived from Flow's Latin tokens, so it gives credit for
  words Flow wrote wrongly (saphenous, reductive, rupture, tendon) and counts a correct word Flow did
  not write as an invention.
* Flow's full verbatim is not in this repo, so the alignment against Flow is by way of the canonical
  list and the known Flow mishearings, not a fresh diff.
* The chunk-3 answer stored in `term_ab/chunk3.raw` was cut off by maxOutputTokens; recovering it
  (130/155, 36) does not beat the baseline, so the truncation is not where the gain is.

## 2026-12-30 10:19: the per-lecture active set in the prompt (flash-lite)

Same six chunks, same measure, the term task asked with a 300-term allowed list in the prompt.

| variant | coverage | inventions | pairs | seconds |
| --- | --- | --- | --- | --- |
| flash-lite, unconstrained prompt (delivered) | 127/155 (+curated 131) | 35 | 307 | ~2400 budget |
| flash-lite, active list in the prompt (TA2 long names) | 113/155 (+curated 117) | 32 | 31 | 21 |
| flash-lite, active list in the prompt (single words + short phrases) | 112/155 (+curated 116) | 32 | 188 | 38 |

The active set built from the TA2 neighbourhood holds 71 of the 155 canonical terms when it is reduced
to single words and short phrases, and only 5 when TA2's long descriptive names are used as they are.
The model obeys the list, so the list becomes the ceiling: coverage falls by 15 and inventions by 3.
Putting the lexicon in the prompt is the wrong place for it. The gate belongs after the model, on what
it proposes, with the full lexicon behind it.

gemma-3-27b-it is not on this API key's model list (only gemma-4-26b-a4b-it and gemma-4-31b-it are);
gemma-4-31b-it answered 503 Service Unavailable on every attempt (chunk 0 and chunk 1), so the Gemma
comparison is not measured yet.

## 2026-12-30 10:22: the curated English repair table (first arm that beats the baseline)

`english_repairs.json` holds eight entries seen in this lecture's engine output, each with the term
the lecturer actually said. Every target is validated against TA2 + FMA at load time; an entry whose
target is not in the lexicon is dropped, so the table cannot write English the lexicon does not hold.
Matching is case-insensitive and word-bounded; nothing else changes.

| arm | coverage | inventions |
| --- | --- | --- |
| base (delivered layer + curated short table) | 131/155 | 35 |
| + English repair table (8 entries, all validated) | 131/155 | **29** |

Six inventions become real words: benight->penile, bonyndal->pudendal, mucosis->meatus,
meliorithra->male urethra, reduct->duct, veicular->navicular, seconding->sphincter,
pre-prosthetic->pre-prostatic. Coverage does not move because those terms were already in the text
elsewhere; what moves is the invention count.

What did not work: the same repair driven by the skeleton matcher instead of a table (130/155, 38).
At 17k-18k lexicon terms a four-consonant skeleton has too many neighbours (benial collides with
penile, pineal, penal; bonyndal with bundle), so "exactly one candidate" is not a safe rule and the
topic active set as a disambiguator is not enough either.

## 2026-12-30 10:40: the audio gain arm (run 52711699858)

Same lecture, same engine, same 30 s windows, one arm: levels -> DeepFilterNet3 -> peak normalise to
-1 dBFS (measured peak, then the gain applied).

| arm | coverage | inventions |
| --- | --- | --- |
| raw | 102/155 | 27 |
| loudnorm + highpass | 105/155 | 29 |
| DeepFilterNet3 | 111/155 | 32 |
| DeepFilterNet3 + peak to -1 dBFS | 111/155 | 32 |

The arm is a no-op, and the metadata says why: the dfn3 output's measured maximum is **-0.9 dBFS**, so
the gain applied was **-0.1 dB**. The raw m4a itself peaks at **-0.4 dBFS** (`ffmpeg volumedetect`), and
loudnorm's TP=-1.5 already pins the true peak. There is no headroom to raise in this lecture: peak
normalisation can only attenuate it.

Answer to the question: when the audio is already clean, a peak-normalise step changes nothing, because
there is no gain left to add. Testing "does gain matter" would need an arm that starts from a quiet
source, which this lecture is not.

## 2026-12-30 10:44: the production path (tg-drive-bridge) and what transfers

The production bot has its own term stages: `restore.py` (glossary + phonetic skeleton + Arabic and
English stop lists + 1-3 token spans) and an LLM `termfix` pass. Nothing from this repository was
wired into it.

On the production transcript of the same lecture (`lab_v3final.txt`, Whisper/Groq):

| text | coverage | inventions |
| --- | --- | --- |
| production v3final | 130/155 | 34 |
| + this repo's Cohere table (8 entries) | 130/155 | 34 (0 entries fire) |
| + a 4-entry Whisper table (bulindal, castorization, semestatic, baro-semestatic) | 132/155 | 30 |

So the mechanism transfers but the table does not: the entries are per engine. The production engine's
mishearings are a different set (bulindal, button, bundle, castorization, semestatic, baro-semestatic,
asthmatic, analog, preprostatic, hulomuscular, dornal, infinite).

Wired on branch `termgate` in tg-drive-bridge: `termgate.py` runs after `termfix`, guarded by
`pipeline.json {"gate": false}`, so production behaviour is unchanged until it is switched on. The one
thing left before calling it production-ready is one real bot run with the flag on against the same
lecture with it off, and then a second lecture.

## 2026-12-30 10:50: the gate is live in the bot, and the held-out lectures

tg-drive-bridge main now runs `termfix` -> `termgate` (repair table + unknown-English report).
`pipeline.json {"gate": true}`; `false` reverts to the old path exactly.

| text | coverage | inventions |
| --- | --- | --- |
| Renal_8d production transcript, old path | 130/155 | 34 |
| Renal_8d production transcript, new path | 132/155 | 30 |

Held-out check, two other real production transcripts from Drive (not Renal_8d):

| lecture | distinct English terms | unknown before | unknown after | repairs |
| --- | --- | --- | --- | --- |
| Renal Anatomy (102 min) | 554 | 89 | 89 | 0 |
| Renal Embryology (43 min) | 291 | 59 | 59 | 0 |

The table is engine-and-lecture specific: it fires zero times on a lecture it was not built from. The
gate's value on a fresh lecture is the report (every English term that is in neither the lexicon nor a
general dictionary), not a repair. The lexicon also needed a 33-word reviewed supplement, because TA2
does not carry catheterization (a MeSH descriptor), which had silently dropped one table entry.

## 2026-12-30 10:53: what a lecture's own unknown-list actually contains

The gate's log on two held-out lectures, after the stem fix (hunspell holds stems, not plurals):

| lecture | unknown before stem fix | after | of those, real terms FMA already holds |
| --- | --- | --- | --- |
| Renal Anatomy (102 min) | 89 | 53 | 23 |
| Renal Embryology (43 min) | 59 | 45 | 18 |

Reading the list by hand on Renal Anatomy: one true mishearing (tri-cone -> trigone) and a handful of
spelling variants (preprostatic -> pre-prostatic), against ~30 real anatomical terms the lexicon does
not carry (Gerota, Denonvilliers, navicularis, verumontanum, pelviureteric, iliocolic, uterovesical,
rectovesical, suprapubic, bulbourethral, ilioinguinal, intrabulbar). Renal Embryology is the same shape
(pronephric, mesonephric, metanephric, urachal, oligohydramnios, epispadias).

So the automatic part of the loop is the report, not the table: a table built from a lecture's own log
would fix about one item per lecture. The table only earns its keep when the lexicon already covers the
lecture's real vocabulary, which is a lexicon-widening job (FMA words), not a repair job.

## 2026-12-30 10:53: FMA words in the production lexicon (data only)

10,069 words from FMA's labels and synonyms joined the TA2 lexicon in tg-drive-bridge
(`termlex_fma_words.txt`, 100 KB, data only; gate logic and table unchanged). Lexicon 17,841 -> 24,624.

| lecture | unknown before | after FMA |
| --- | --- | --- |
| Renal Anatomy (102 min) | 53 | 30 |
| Renal Embryology (43 min) | 45 | 27 |
| Renal_8d production text | 23 | 22 |

Renal_8d repairs still fire: 130/34 -> 132/30. What is left per lecture is ~30 lines of ordinary English
words and word fragments (otomy, cysto, epi, s-) plus one or two real mishearings (tri-cone -> trigone),
so a hand review of 5-10 minutes per lecture is realistic.

## 2026-12-30 10:58: the sectioned term library, eight sections

Built from MeSH trees (public SPARQL endpoint), FMA and TA2; one file per section under `sections/` in
tg-drive-bridge, every term and synonym kept, words of multiword terms written as their own lines.

| section | source | terms |
| --- | --- | --- |
| anatomy | TA2 + FMA words + MeSH A + reviewed supplement | 26,232 |
| embryology | MeSH A16 + FMA embryo vocabulary | 3,472 |
| physiology | MeSH G07 + G08 | 1,356 |
| pathology | MeSH C | 8,512 |
| histology | MeSH A10 | 433 |
| microbiology | MeSH B03 + B04 | 2,232 |
| pharmacology | MeSH D27 | 1,363 |
| biochemistry | MeSH G02 | 881 |

The gate picks sections from the lecture title (`T1_TOPIC`) and a section brings its base with it.
Measured on the three lectures, unknown English before (flat 24,624-term lexicon) and after (sectioned):

| lecture | sections used | before | after |
| --- | --- | --- | --- |
| Renal_8d | anatomy | 22 | 22 |
| Renal Anatomy (102 min) | anatomy | 30 | 30 |
| Renal Embryology (43 min) | embryology + anatomy + pathology | 27 | 20 |

Sectioning on its own made the embryology lecture worse (55 unknown with embryonic structures alone):
a lecture on renal embryology still says kidney, ureter, bladder, and its congenital terms
(epispadias, hypospadias, oligohydramnios, polycystic) live in MeSH C, not A. The base chain fixed both.

## 2026-12-30 11:00: the review loop, run once end to end on Renal_8d

The gate's own log on the production transcript listed: podental, podontal, podendral, venile,
micturation, dornal, re-prostatic, pre-prostatic. Each was read against the transcript, mapped to the
term the lecturer said, and kept only if the target is a lexicon term. Two entries were dropped by that
check (re-prostatic until the lexicon carried pre-prostatic; infero-vesicle, because infero-vesical is
not a lexicon term).

| Renal_8d production text | canonical | inventions | unknown English |
| --- | --- | --- | --- |
| before the table | 130/155 | 34 | 21 |
| after the review loop | 132/155 | 29 | 10 |

The loop took a few minutes and needs a human eye on each entry: of the eight candidates, six were
mishearings, one was a lexicon gap and one was a fragment of a longer word.

## 2026-12-30 11:02: the five unmeasured sections, measured on real transcripts

Transcripts came from the bot's own Drive output (Flow's recovered verbatim PDFs, mixed Arabic + English),
not from notes: Renal_P1 Histology, Renal_P2a Physiology, Renal_P3 Pharmacology, Renal_P5a and P5b
Biochemistry. Pathology and microbiology have no Arabic verbatim in Drive (only English notes), so they
are still unmeasured.

| lecture | sections used | flat lexicon | sectioned |
| --- | --- | --- | --- |
| Renal_8d | anatomy | 21 | 21 |
| Renal Anatomy | anatomy | 30 | 30 |
| Renal Embryology | embryology + anatomy + pathology | 27 | 20 |
| Renal_P1 Histology | histology + anatomy | 18 | 18 |
| Renal_P2a Physiology | physiology + anatomy | 116 | 113 |
| Renal_P3 Pharmacology | pharmacology + anatomy | 110 | 88 |
| Renal_P5a Biochemistry | biochemistry + anatomy | 48 | 40 |
| Renal_P5b Biochemistry | biochemistry + anatomy | 43 | 39 |

Section sizes after the fix: anatomy 26,233; physiology 14,028; biochemistry 13,369; pharmacology 12,961;
pathology 8,513; embryology 3,473; microbiology 2,233; histology 434.

The pharmacology gap was the section's fault, not the lecture's: MeSH D27 holds chemical *actions*, and
the drug names the lecture says (praziquantel, prednisolone, cyclophosphamide, oxamniquine) live in D.
Adding D to pharmacology, biochemistry and physiology is what moved those numbers.

## Flow's own vocabulary as the answer key (30/12)

Flow keeps two verbatim transcripts in the Drive: Renal Anatomy (102m48s) and Renal Embryology
(43m56s). Counted their distinct English tokens (function words excluded): **541** and **288**.

Where those tokens live, measured with the gate's own functions rather than a hand list:

| lecture | in term lexicon | in a general English list | in neither | covered by the gate's allowlist |
| --- | --- | --- | --- | --- |
| Renal Anatomy | 301 | 213 | 27 | 514/541 = 95% |
| Renal Embryology | 136 | 136 | 16 | 272/288 = 94% |

The 27 and 16 that were in neither are the real lexicon gap, and they are what went into
`termlex_supplement.txt` in the production repo (commit 328994f, then 9369363 for the rest).

The English side was the bigger hole: the image's hunspell dictionary has kidney and ureter but not
after, only, per, distended, palpable or prolonged, so a large part of every unknown list was plain
English, not jargon. `english_words.txt` (370,105 words, dwyl `words_alpha`) is now the fallback the
gate unions with hunspell, and `_stems` also tries the -ed/-ing forms that need the final e
(elevated -> elevate). Neither change can hide a real term: they only widen what counts as known.

Unknown-English per lecture, before -> after (Flow's own transcripts, sectioned as production does):

| lecture | before | after |
| --- | --- | --- |
| Flow Anatomy | 30 | 8 |
| Flow Embryology | 20 | 4 |
| Flow Histology | 18 | 5 |
| Flow Physiology | 113 | 74 |
| Flow Pharmacology | 88 | 7 |
| Flow Biochem I | 40 | 3 |
| Flow Biochem II | 39 | 2 |

What is left in Physiology is mostly not English at all (Flow's transcript carries Portuguese tokens
such as motosserra, pinheiro, trator), so that list is a ceiling, not a to-do.

No regression: Renal_8d on our own audio transcript is still **132/155 with 29 inventions**, the same
11 repairs fire, and its unknown list went 10 -> 9 (ventriculum, fmal, infero-vesicle, veno, ous,
hulomuscular, mcq, sublight, subli - all genuine inventions).

**Still open:** the before/after on a lecture Flow also transcribed, measured on that lecture's own
audio. The audio for both Flow-verbatim lectures is not in the Drive; it sits in his @flowaubot chat
as his own uploads (Renal_8e. Embryogenesis I.m4a 9.3 MB 52:36, Renal_8f 4.5 MB 25:22, Renal_8a
8.8 MB 49:57, 8b 4.5 MB, 8c 5.8 MB, 8d 4.2 MB, plus the 102:48 video behind the Anatomy transcript).
Downloading it from the Telegram web session does not hand the bytes over, and a forwarded message
did not go through, so this waits on the file being forwarded to the bridge bot by hand.
