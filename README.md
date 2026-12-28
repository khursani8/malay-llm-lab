# malay-llm-lab

A from-scratch Bahasa Malaysia LLM trained, measured, and reversed on a single
RTX 3090 — built on the excellent [minimind](https://github.com/jingyaogong/minimind)
(Apache-2.0) as the blueprint, then taken somewhere tutorials don't go.

## What this repo demonstrates

**A research-engineering loop with receipts.** Every experiment is
pre-registered as a GitHub issue (hypothesis, numeric prediction, close-gate)
before it runs, executes on its own branch, and closes with a verdict — hits
AND misses. The methodology template lives at
[khursani8/exp-lab](https://github.com/khursani8/exp-lab); this lab runs on it.

**Headline findings (each links to its closed issue):**

- **The robust objective inverts every leaderboard.** Scoring models by mean
  loss under 10 weight perturbations (not clean loss) flipped the optimizer
  rankings: the clean-loss champion was the most fragile checkpoint on the
  card. [issues: robust-rescore, basin-card]
- **Muon beats AdamW at swept lr — but only with a schedule.** At matched
  training budget, Muon@2x-AdamW's-lr set the best clean loss (1.8541 vs
  1.9185); remove the cosine and its entire margin evaporates. The
  schedule x optimizer interaction is measured, not assumed.
- **Hotter Muon is wider.** Sharpness tax fell monotonically as Muon's lr
  rose (2.59 -> 0.86 -> 0.24 nats) — opposite of the naive expectation, and
  still unbracketed at 8x.
- **Defaults are inherited folklore until ablated.** The inherited AdamW 5e-4
  was never optimal (1e-3 beat it); weight decay was inert for robustness;
  minimind never set beta2 or wd at all — the framework chose.

**Also reproduced end-to-end:** tokenizer (8192, 1.92x fertility win),
pretraining (2.5B tok, holdout ppl 16.0), SFT/LoRA/DPO/GRPO, memorization
laws (inverted-U; width stores, depth compresses; routed width is not
effective width), YaRN post-hoc (buys almost nothing at 65M).

## How experiments run here

- one family (`exp/NNN-slug`) = one branch + worktree (`tools/new-exp.sh`)
- one run = one config commit (`exp/NNN/configs/MMM.yaml`) + one issue
- breaking change = fork a new family from the current one
- family closes via PR with the summary table; weights/corpora are gitignored
  shared artifacts, symlinked into worktrees

See `JOURNEY.md` for the full narrative ledger (35+ experiments, including
every retraction), `blog/` for the writing in progress.

## Status

Campaign through late 2026 complete; active line: robust-objective levers and
the digit-split tokenizer (the oldest registered prediction still open).
