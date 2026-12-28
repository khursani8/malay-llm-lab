# DRAFT (series position: Part 3 — after the reproduction story) — working title options (pick/rewrite; playbook wants a number or a named cost)
- "I Trained a Malay LLM From Scratch to Find Out What Each Stage Actually Buys"
- "Pretraining, Midtraining, SFT, RL: I Measured What Each One Does to a 65M-Parameter Model"
- "65M Parameters, 2.5B Tokens, RM5 of Electricity: Auditing Every Stage of LLM Training"

> Evidence: JOURNEY-POST-EVIDENCE.md (numbers are FINAL there — don't retype from
> memory). Voice rules: WRITING-PLAYBOOK.md §4/§6. Status: ⏳ voice drafting.

---

## [opening — the question]

What to hit (not how to say it):
- The confession: pretrain/SFT/RLHF are words I'd used for years without being
  able to say what each one DOES to the weights
- Why from-scratch is the only honest instrument for that question (inherited
  handoffs hide the seams)
- Why Malay as the vehicle (1.92× tax, no English-prior shortcut, every token
  a choice I made)
- Optional cold visual: twin_reel.txt — same question, three models, three
  failures (ramble / garbage / press-release nonsense)

Evidence: S0. Draft ugly, in your register. One paragraph could be enough.

## [the build — compressed]

- Corpus (12B tokens found locally, 68 domains) + sizing on paper (2.5B tokens
  for 65M params, Chinchilla + overtrain regime)
- Tokenizer: 1.82 → 3.50 chars/token (hero number/table, 13-vs-44 demo)
- Preflight: 9.140 vs ln(8192)=9.011 — knowing WHEN the pipeline is right
- The 2.5B run: 21h, train 2.6945, holdout 2.7709
- Cost math shown, not rounded (RM decision pending — S2)

Evidence: S2–S5. Keep tight; the tokenizer post (01) carries the deep version.

## [door 1 — what pretraining bought]

- Language machinery: twin gap 6.65 vs 1.90; embedding telescope; partial induction
- And what it did NOT buy: 0–2/40 single-exposure fact retrieval; the 16MB
  warehouse frame; exposure counts
- The memorization law one-liner (inverted-U, ratio-governed, width-stored)

Evidence: S0b door 1.

## [door 2 — what midtraining bought]

- 13.3% → 26.7% MCQ, then the leakage challenge halved it — with n=15 said
  out loud
- The three format transitions; midtrain bridges #1

Evidence: S0b door 2, S8 bank.

## [door 3 — what SFT bought]

- Manners + extraction interface: facts 1/20 → 6/20, and the Tunku retraction
  (1,103-row grep — re-runnable command in the pack)
- The crossing: exam format 6.33% → 1.07%, containment 1.27% → 3.33%
- The format cliff: generic SFT 40% → 0% MCQ; exam SFT → 46.7% (same model,
  same method, only the data format differs)

Evidence: S0b door 3, S6, S7.

## [door 4 — what post-training bought]

- DPO +0.27pp containment on 609 pairs — borderline, reported as borderline
- ⚠️ style-alignment label travels with the number

Evidence: S0b door 4, S7.

## [the answer — format ladder, not knowledge ladder]

- Thesis synthesis in your voice (one-liner options in pack S0b)
- The report card table (two metrics, ⚠️ labeled)

Evidence: S0b thesis, S7.

## [the ledger + what's next]

- What it cost (nights, RM math, tariff windows, one Colab rescue mid-run)
- Path B slot: ⏳ v2 numbers land ~18:00 — holdout vs the 2.7709 bar, own
  paragraph for the dropout=0.1 comparison
- Queued: Q14 ladder, width-vs-depth law, tokenizer ablations
- Closing: the next concrete step (not a moral)

Evidence: S8, S9.

---

### Pre-publish gates (playbook §7)
- [ ] RM cost decision made (S2 flag)
- [ ] n=15 stated wherever midtrain numbers appear
- [ ] Tunku retraction in body, command copy-pasteable
- [ ] sft_dpo ⚠️ label present
- [ ] Slop pass (Claude flags, sani arbitrates)
- [ ] Reproduce-the-headline commands section
