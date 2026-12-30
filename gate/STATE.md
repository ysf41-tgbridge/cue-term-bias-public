# State — term layer, Renal_8d (updated 2026-12-30 10:07 EET)

## Where the work stands
Baseline to beat: 131/155 canonical terms, 35 inventions (the delivered layer + curated short table).
Reproduced exactly from `term_ab/chunk*.raw` by `measure_lexicon.py`.

Measured arms (all in `gate/result.json`, table in `gate/FINDINGS.md`):

- gate L on TA2 alone: 123/155, 28 inventions — too narrow, loses 9 real terms.
- gate L with TA2 + a general English dictionary: 130/155, 33 — holds coverage, drops the gibberish.
- gate A (common Arabic): no effect on this lecture (8 pairs, all already dropped or duplicated).
- matcher alone, full TA2 lexicon: 117/155, 42.
- matcher alone, 300-term topic active set: 112/155, 32 — clean substitutions, little reach.
- base + gates + matcher: 125/155, 36. base + gates + active-set matcher: 130/155, 32.
- English-side skeleton repair on the base text: 130/155, 38 (noisy: dilated->deltoid, seconding->ascending).

Nothing measured yet beats 131/35 on both axes. The gate's best result is equal coverage minus two
inventions; the matcher cannot add coverage on top of the LLM layer.

## What the evidence says about where the gain is
1. Coverage is capped by the engine's hearing: 18 of the 24 missing canonical terms have no Arabic
   token within one edit of their skeleton in the transcript at all.
2. Inventions split into engine mishearings (benial, bonyndal, branous, mucosis, ymph, venal, pinal,
   deranged, meliorithra) and layer additions (site, organs, entry, shape, semester, tutorial...).
   Only a curated repair table (the existing `latin_repairs.json` mechanism, extended and
   lexicon-validated) can fix the first group; the skeleton matcher collides too much at 17k terms.
3. The gates are worth keeping as a safety net with a general-English-widened lexicon, but they are
   not the win.

## Next arms, in order
1. Extend `latin_repairs.json` with the mishearings above, validated against the lexicon (each target
   must be a lexicon term), and measure: expect coverage 131 -> ~140 at inventions ~25.
2. Re-run the audio arm DeepFilterNet3 + peak normalise (-1 dBFS) through the same Cohere/dfn3 pipeline
   and score it with the 155 measure. Needs a runner (see blockers).
3. gemma-3-27b-it with the active lexicon in the prompt vs flash-lite on the same six chunks.

## Blockers
- No GitHub write access from this surface: cannot push, cannot trigger Actions, cannot read repo
  secrets. Needed for (1) committing the data files and code, (2) the audio arm (Cohere needs a
  runner), (3) any API run that uses the repo secret.
  Connect link issued 2026-12-30 10:05 EET (single use, 7 days, returns to app chat):
  https://app.instinct.com/session/connect/github?r=request_V3ALEAK4Z2U6JTSYEJZPRIVTB3J6U56T&src=web
- No Gemini API key locally, so gemma-3-27b-it cannot be called from here.
- Helium (Gemini app, account youssefelsdeek38@gmail.com, mode already set to Helium) was asked the
  four questions at 10:04 EET and was still searching the web at 10:07; the answer is not captured yet.
  Browser lease L-4a3m37l5ybwpgpneyixbbuhym53w3fie on gemini.google.com expires 11:34 EET.

## Files
- `data/TA2.csv`, `data/build_lexicon.py`, `data/lexicon_ta2.tsv` (17,812 terms, TA2)
- `data/FMA.csv`, `data/build_fma.py`, `data/lexicon_fma.tsv` (303,475 terms, FMA)
- `data/ar_50k.txt` (hermitdave/FrequencyWords, CC-BY-SA), `data/stoplist_ar.txt`
- `lexicon_gate.py` (gates, matcher, active set, English repair), `measure_lexicon.py`
- `gate/result.json`, `gate/FINDINGS.md`, this file
