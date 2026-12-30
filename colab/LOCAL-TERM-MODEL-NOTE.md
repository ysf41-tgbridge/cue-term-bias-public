# Note: run the term-consensus model locally on the same GPU (not built yet)

Idea from the user (30 Dec): stop calling the Gemini API for the term layer and run an open
text model on the same T4 as the ASR, with its weights cached on Drive like the Cohere weights.
The point is no quota, no 503s, no truncated JSON from a remote call.

## Do not build this until the verbatim stage is stable
The API path has to be fixed first (batched verdicts, compact schema, no truncation retries).
This note only records the option and the test it would have to pass.

## Constraint: the T4 is shared with the ASR model
Cohere Transcribe 2.0 is 2B parameters, loaded in float16, so about 4.5 GB of the T4's 15 GB.
That leaves roughly 10 GB, minus activations for a 600 s chunk (small) and the CUDA context
(~1 GB). A 7-8B model at 4-bit quantization is about 4.5-5.5 GB and fits next to it; a 7-8B
model in float16 does not.

## Candidates to measure (not yet tested here)
- Qwen3-8B-Instruct, 4-bit (strong on both Arabic and English, which is what this task needs)
- Qwen2.5-7B-Instruct, 4-bit
- Gemma-3-12B-it, 4-bit (tight on a 15 GB card next to the ASR model; measure before trusting)
- Llama-3.1-8B-Instruct, 4-bit

The task is narrow: given a span, its English candidate and the line it came from, say keep or
drop, and for the proposer pass list span -> English fixes. That is a good fit for a small
quantized model, and the consensus rule (2+ independent proposers) already filters most damage.

## What the evaluation has to show
1. Wall clock for the term layer, local vs the API number measured on the same lecture.
   A 7-8B 4-bit model on a T4 decodes at roughly 20-40 tokens/s, so a verdict batch of 80 short
   items is on the order of 30-60 s and does not parallelise on one GPU. That may be slower than
   the API even with the API's 503s, so this is a real measurement, not an assumption.
2. Term accuracy on the same lecture: canonical coverage out of 155 and the invention count,
   against the API numbers for that run.
3. Load time from the Drive copy, against a fresh Hugging Face download of the same weights.

## Acceptance
Keep the local model only if the term layer stays at or under its API wall clock and the
transcript does not lose terms (coverage at least equal, inventions no higher). Otherwise keep
the API path and use the local model only as the fallback when the API returns 503s.
