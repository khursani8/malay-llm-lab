# exp/004_scaleup — the parameter ladder at fixed data

Same pinned corpus (pretraining@v3 + packed cache), same recipe (lr 5e-4 cosine, b32×8,
packed varlen, seed 42) — ONLY the architecture scales. This measures the params lever
directly: the answer to "why not 5B tokens?" made empirical.

Registered predictions (2026-12-01, BEFORE running — per discipline):
- 001_h512 (~29M): holdout **+0.10 to +0.20 WORSE** than 768's 2.771
- 002_h1024 (~110M): holdout **−0.08 to −0.15 BETTER**
- 003_h1536 (~240M): deferred until 002 lands; extrapolate then

Reference point: 768×8 = 65M → holdout 2.7709 / train 2.6945 (exp/001, config 003).

Breaking change vs exp/001: model architecture → new exp folder (per policy).
