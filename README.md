# Malay LLM Lab

[![Experiments](https://img.shields.io/badge/experiments-35%2B_closed_issues-blue)](https://github.com/khursani8/malay-llm-lab/issues?q=is%3Aissue+is%3Aclosed)
[![Model](https://img.shields.io/badge/model-65M%20params-green)]()
[![Training](https://img.shields.io/badge/training-2.5B%20tokens-orange)]()
[![Hardware](https://img.shields.io/badge/hardware-1%C3%97RTX_3090-red)]()

I trained a Malay language model from scratch on my own GPU, then ran 35+
controlled experiments on the pipeline to find out what actually matters.
Every experiment has a GitHub issue with the hypothesis and prediction
written before the code ran, and a verdict after.

Based on [minimind](https://github.com/jingyaogong/minimind) (Apache-2.0).

---

## What I built

A 65M-parameter Malay language model on a single RTX 3090.

| component | result |
|---|---|
| Tokenizer | 8192-vocab BPE, 1.92x more efficient than stock |
| Pretraining | 2.5B tokens, ~21 hours, ~RM5 electricity |
| Pipeline | pretrain, midtrain, SFT, LoRA, DPO, GRPO |
| Evaluation | shuffle audits, perturbation tests, memorization probes |

---

## What the experiments found

Three findings worth reading:

**The best optimizer on paper was the most fragile in practice.**
Muon beat AdamW on validation loss. Then I perturbed the weights and
re-scored. The clean-loss champion fell to 6th of 8. The boring default won.
[issue #20](https://github.com/khursani8/malay-llm-lab/issues/20)

**Nobody chose the defaults.**
minimind never sets beta2 or weight decay. It inherits whatever PyTorch
ships with. When I actually swept the learning rate, the "default" was
measurably suboptimal. [issue #21](https://github.com/khursani8/malay-llm-lab/issues/21)

**Four silent bugs, all caught before they cost GPU-hours.**
All four trainers had the same hardcoded vocab-size bug. My first YaRN
evaluation was a no-op. A "constant lr" arm wasn't constant. Each one is a
closed issue with the evidence.

See all of them: [closed issues](https://github.com/khursani8/malay-llm-lab/issues?q=is%3Aissue+is%3Aclosed).

---

## How the experiments work here

Each experiment is pre-registered as a GitHub issue before it runs:

```
hypothesis -> numeric prediction -> run -> verdict (hit or miss)
```

Then it closes with the actual numbers. A prediction that was wrong is still
a finding. [Here's an example.](https://github.com/khursani8/malay-llm-lab/issues/22)

```
exp/NNN-slug/configs/MMM.yaml   one experiment family, one branch
results/evals/                   committed metrics (JSON)
tools/                           eval scripts and instruments
JOURNEY.md                       full experiment ledger
```

The workflow tooling is separate:
[khursani8/exp-lab](https://github.com/khursani8/exp-lab) is a reusable
template for any experiment-driven project.

---

## Skills

| area | evidence |
|---|---|
| Pretraining from scratch | tokenizer, packed corpus, 2.5B-token run, holdout ppl 16.0 |
| Experiment design | 35+ pre-registered A/B tests, one factor each |
| Evaluation engineering | shuffle audits, perturbation batteries, leakage detection |
| Optimizer analysis | angular-update instrument, cross-optimizer protocol |
| ML ops | systemd services, checkpoint/resume, OOM recovery |

---

## License

Upstream pipeline: [minimind](https://github.com/jingyaogong/minimind)
by jingyaogong (Apache-2.0). Experiments and findings are my own.
