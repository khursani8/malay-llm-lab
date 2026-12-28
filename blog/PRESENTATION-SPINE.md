# PRESENTATION-SPINE.md — the shareable story, in order

Public-facing structure. (blog/NOTES.md stays the FULL private ledger — everything,
including stories we choose not to publish, lives there.)

Pitch: *"I trained a Bahasa Malaysia language model from scratch — tokenizer,
pretraining, the works — on a single RTX 3090, and measured everything."*

---

## BEAT 1 — The corpus: AI built from Malaysia's own words
12B-token curated corpus: 12.5M Malay mC4 documents + Malaysian court judgments
(359MB of OCR'd mahkamah records), parliamentary Hansard, healthcare portals,
education textbooks, ~60 more domains. Language-mix analysis, parquet schema
validation, provenance discipline (every doc carries url/org/license).
- Recruiter: corpus engineering + data quality — the unglamorous 80% of ML.
- Malaysians: the model learns from the nation's own records, not scraped leftovers.
- Evidence: corpus_stats.json (per-domain table — good screenshot).

## BEAT 2 — Sizing the run on paper (scaling laws)
Chinchilla: 20 tok/param → 1.3B tokens minimum for 65M params; chose 2.5B
(overtrained-small-model regime — TinyLlama ~2700 t/p, MaLLaM ~82 t/p, us ~40 t/p).
- Recruiter: capacity planning with citations before spending GPU-hours.
- Malaysians: good small model = one overnight + ~RM15 electricity on a gaming GPU.
- Evidence: NOTES Stage 1.

## BEAT 3 — The 44-token sentence (tokenizer) ← best visual
"Perdana Menteri Malaysia berkata ekonomi negara dijangka berkembang pada tahun ini."
→ 44 tokens (zh/en tokenizer) vs 13 (ours). Measured: 1.82 vs 3.50 chars/token
= 1.92× more model per GPU-hour. Vocab 8192 chosen via fertility curve +
embedding-budget tradeoff. Same recipe/specials as minimind — drop-in.
- Recruiter: tokenizer engineering (rare, hired-for niche), benchmarked not vibes.
- Malaysians: THE language-equity number — global models pay a 1.92× tax on Malay.
- Evidence: fertility table + token-split demo, NOTES Stage 2.

## BEAT 4 — Read the code you run (two bugs that never burned a GPU-night)
(a) hardcoded tokenizer path + vocab_size 6400 → would crash on first Malay token ≥6400;
patched with --tokenizer_path + vocab=len(tokenizer).
(b) default truncation silently discarding 74% of the corpus → chunked to
650k paragraph-boundary pieces (99.8% kept).
- Recruiter: the interview answer to "caught a bug before it shipped."
- Malaysians: baca kod, jangan percaya README.
- Evidence: NOTES Stage 4 + the patch diff.

## BEAT 5 — The model knows nothing, provably (preflight)
Fresh model's loss must equal ln(vocab). Measured 9.14 vs ln(8192)=9.011 →
embeddings, labels, shift all wired right, in 30 seconds, before training.
- Recruiter: correctness discipline — knowing WHEN the pipeline is right.
- Malaysians: loss = kejutan (surprise); the 9.1 → 3.2 curve is the model becoming
  less and less surprised by Malay. It starts from zero, like a newborn.
- Evidence: preflight output, NOTES Stage 4.

## BEAT 6 — The traffic jam inside the GPU (live debugging)
User spotted gaps → sampled GPU every 1s → stall exactly at step 6000 (6000%500==0)
→ synchronous ~900MB checkpoint save → 9% throughput tax, measured. MFU: 36%
nominal / 21% real (padding!) — and the deliberate choice NOT to chase it:
19h final run is acceptable; complexity budget goes to SFT/DPO/GRPO instead.
- Recruiter: ML observability + documented judgment call. Senior signal.
- Malaysians: AI training has traffic jams; knowing which jam to fix is the skill.
- Evidence: artifacts/gpu_stall_checkpoint.txt, NOTES 4b/4c.

## META-BEAT — Science in public
Every idea → queue with prediction registered BEFORE measuring (Q1-Q6), against a
frozen vanilla baseline. Plus the folklore audit: minimind's hyperparams nobody
chose (PyTorch defaults β₂=0.999/wd=0.01) vs community consensus (β₂=0.95, wd=0.1,
warmup, 6e-4) — defaults are inherited until you ablate them.

---

## Recruiter role-mapping
| Role | Lead with |
|---|---|
| LLM/ML engineer | beats 3-5 (tokenizer, bugs, preflight) |
| Data/ML platform | beats 1-2 (corpus, scaling budget) |
| Senior/staff | beat 6 + meta (debugging, MFU judgment, ablations) |
| SEA/govtech/MDEC | the whole thing — Malay-first from scratch is rare |

## Malaysian-audience anchors
- Human moment: model's first-ever text = Malaysian auntie's 2012 Blogspot post
  about Camellia flowers. Ordinary Malaysians' writing IS the foundation.
- Rojak pride: kept English code-switching in corpus on purpose.
- One jargon word per episode, Malay-framed (loss = kejutan, tokenizer = pemampat teks).
- Numbers they'll remember: RM15 · one gaming GPU · 13 vs 44 tokens · 65M params.
- Close every video: "everything I used is free — you can start tonight."

## Closing line
*"I didn't fine-tune someone else's model — I built a Malaysian one, and I can
show you every number."*

## FUTURE BEATS (append when stages complete)
- ✅ **THE FINALE (done 2026-11-30)**: 2.5B tokens → train 2.69 (beat 2.85 projection) · holdout ppl 16 / BPB 1.14 · "16 MB of Malaysia" · embedding telescope (mahkamah→hakim/peguam; Malaysia→Sabah/Kelantan) · induction-head partial · tariff-scheduled overnight run with proven Δ0.0005 resume
- SFT before/after chat demo (the "ajar adab" moment) — NEXT
- DPO preference shift, GRPO reasoning
- Q-ablation results (predictions vs outcomes)
