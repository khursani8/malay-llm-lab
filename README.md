# 🇲🇾 Malay LLM Lab

> **I trained a language model for Bahasa Malaysia from scratch — then measured everything most tutorials skip.**

[![Experiments](https://img.shields.io/badge/experiments-35%2B_closed_issues-blue)](https://github.com/khursani8/malay-llm-lab/issues?q=is%3Aissue+is%3Aclosed)
[![Model](https://img.shields.io/badge/model-65M%20params-green)]()
[![Training](https://img.shields.io/badge/training-2.5B%20tokens-orange)]()
[![Hardware](https://img.shields.io/badge/hardware-1%C3%97RTX_3090-red)]()

Built on [minimind](https://github.com/jingyaogong/minimind) (Apache-2.0) as the starting blueprint — then taken somewhere tutorials don't go.

---

## What I built

A **65M-parameter Malay language model**, trained end-to-end on a single gaming GPU:

| | |
|---|---|
| **Tokenizer** | custom 8192-vocab BPE, **1.92× more efficient** than the stock one |
| **Pretraining** | 2.5 billion tokens, ~21 hours, **~RM5 electricity** |
| **Full pipeline** | pretrain → midtrain → SFT → LoRA → DPO → GRPO (RL) |
| **Evaluation** | custom test suites incl. a **shuffle-audit** that caught bias in my own benchmarks |

The model isn't the point. **The methodology is.**

---

## What makes this different

Every experiment was **pre-registered as a GitHub issue** — hypothesis and numeric prediction written *before* the code ran. When the result came in, the issue closed with a verdict: prediction hit or missed. Both count.

**Example — [issue #22](https://github.com/khursani8/malay-llm-lab/issues/22):**

> **Hypothesis:** digit-splitting numbers in the tokenizer gives uniform number coverage at a fertility cost.
> **Prediction (registered):** fertility 3.30–3.45 c/t, coverage >95%.
> **Result:** 3.158 c/t — **coverage 100%, but the cost was 46% worse than predicted.**
> **Verdict:** partial hit; direction right, magnitude wrong.

This discipline produced findings that surprised me. Three highlights:

### 1. The "best" optimizer was the most fragile one
Muon beat AdamW on validation loss — until I perturbed the weights 10× and re-scored. The clean-loss champion **collapsed**; the boring default won. *(I redefined the objective after this.)* → [issue #20](https://github.com/khursani8/malay-llm-lab/issues/20)

### 2. Nobody chose the defaults
minimind never sets β₂ or weight decay — it inherits PyTorch's. When I actually swept the learning rate, the "default" was measurably suboptimal. **Defaults are inherited folklore until you ablate them.** → [issue #21](https://github.com/khursani8/malay-llm-lab/issues/21)

### 3. Four silent bugs caught before they cost GPU-hours
All four trainers had the same hardcoded vocab-size bug. My first YaRN eval was a no-op. A review loop caught a "constant lr" arm that wasn't constant. Each one is a closed issue with the tell that exposed it.

---

## Skills demonstrated

| area | evidence |
|---|---|
| **Pretraining from scratch** | tokenizer → packed corpus → 2.5B-token run, holdout ppl 16.0 |
| **Experiment design** | 35+ pre-registered A/B tests, one factor each, numeric gates |
| **Evaluation engineering** | shuffle audits, perturbation batteries, memorization probes, leakage detection |
| **Optimizer analysis** | custom Δθ (angular-update) instrument; fair cross-optimizer comparison protocol |
| **Production ML ops** | systemd transient services, checkpoint/resume, OOM protection, driver-incident recovery |
| **Full-stack pipeline** | data engineering → training → evaluation → deployment planning |

---

## How the repo works

```
exp/NNN-slug/configs/MMM.yaml   one experiment family, one branch, one worktree
results/evals/                   committed metrics (JSON) — the receipts
tools/                           eval scripts, instruments, workflow automation
JOURNEY.md                       the full narrative ledger (35+ experiments)
blog/                            evidence packs for the writing in progress
```

**The workflow:**
1. Open an issue (hypothesis + numeric prediction + close-gate) — *before* running
2. `tools/new-exp.sh NNN-slug` — scaffold branch, worktree, config stub
3. Run the experiment; close the issue with a verdict comment
4. Merge the family via PR with the summary table

This structure is generalized in [khursani8/exp-lab](https://github.com/khursani8/exp-lab) — a reusable template for any experiment-driven project.

---

## Start here

- **[Closed issues](https://github.com/khursani8/malay-llm-lab/issues?q=is%3Aissue+is%3Aclosed)** — every experiment, pre-registered and verdict-closed
- **[JOURNEY.md](JOURNEY.md)** — the full narrative (start at Stage 1, skim the table)
- **[Pull requests](https://github.com/khursani8/malay-llm-lab/pulls)** — family summaries with reproduce commands

## License & credits

The upstream pipeline is [minimind](https://github.com/jingyaogong/minimind) by jingyaogong (Apache-2.0). The experiments, instruments, and findings are my own. This repo carries the same license.
