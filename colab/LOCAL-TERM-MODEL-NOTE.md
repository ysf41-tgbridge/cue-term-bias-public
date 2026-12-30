# Note: run the term-consensus model locally on the same GPU (not built yet)

Idea from the user (30 Dec): stop calling the Gemini API for the term layer and run an open
text model on the same T4 as the ASR, with its weights cached on Drive like the Cohere weights.
The point is no quota, no 503s, no truncated JSON from a remote call.

## Where the term layer stands today (measured, Cohere engine, 24-minute lecture)
- whole verbatim stage: 349.0 s
- term layer inside it: 237.7 s
  - glossary: 20 s
  - restoration pass (98 edits): 29 s
  - proposers and verdicts: 209 s, from 397 proposals and 45 applied consensus edits
- ASR and model load together: about 75 s of the stage, so the term layer is now the bulk of it
- Cohere's own transcript score for that run: 116/155 terms with 17 inventions

The remaining 209 s is four proposer calls at medium thinking plus five verdict batches, two
calls in flight at a time against Gemini's free tier. That is the thing a local model would
replace.

## Constraint: the T4 is shared with the ASR model
Cohere Transcribe 2.0 is 2B parameters in float16, about 4.5 GB of the T4's 15 GB. That leaves
roughly 10 GB. A 7-8B model at 4-bit is about 4.5-5.5 GB and fits next to it; the same model in
float16 does not.

## Candidates to measure (not yet tested here)
- Qwen3-8B-Instruct, 4-bit (strong on both Arabic and English, which is what this task needs)
- Qwen2.5-7B-Instruct, 4-bit
- Gemma-3-12B-it, 4-bit (tight on a 15 GB card next to the ASR model; measure before trusting)
- Llama-3.1-8B-Instruct, 4-bit

The task is narrow: given a span, its English candidate and the line it came from, say keep or
drop; and for the proposer pass, list span -> English fixes. The consensus rule (two independent
proposers must agree) already filters most damage, which is what makes a small model viable here.

## What the evaluation has to show
1. Term layer wall clock, local vs the 237.7 s measured on the API for the same lecture.
   A 7-8B 4-bit model on a T4 decodes at roughly 20-40 tokens/s, and one GPU cannot run the
   calls in parallel, so this is a real measurement, not an assumption.
2. Term accuracy on the same lecture: canonical coverage out of 155 and the invention count,
   against Cohere's own numbers for the API run (116/155 with 17 inventions).
3. Load time from the Drive copy, against a fresh Hugging Face download of the same weights.

## Acceptance
Keep the local model only if the term layer stays at or under its API wall clock and the
transcript does not lose terms (coverage at least equal, inventions no higher). Otherwise keep
the API path and use the local model only as the fallback when the API returns 503s.
