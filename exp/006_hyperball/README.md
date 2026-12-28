# exp/006_hyperball — norm-pinned optimizer vs vanilla (QUEUED behind exp/005)

Gated on exp/005's verdict: only graduate from "interesting" to "indicated" if the
instrumented runs show the invisible scheduler (norm-growth lr decay) cost real loss.

## Prerequisite (implementation pending)
Port/adapt a Hyperball-style wrapper (weight-norm + update-norm pinning, per the
"Fantastic Pretraining Optimizers and Where to Find Them" line) onto our packed
trainer → trainer/train_pretrain_packed_hb.py. Consider MuonGS-style RELAXED control
as a fallback config if strict pinning destabilizes.

## Design
- Pilot scale (pretraining@v2, 163M tokens, ~1h) — same as exp/005 arms
- MATCHED ANGULAR LR protocol: pick vanilla's measured mean effective lr (from exp/005
  logs) and set Hyperball's nominal lr to that value — compare like with like,
  not label vs label (the Q8 lesson)
- Log the same NORMLOG instrument in both runs

## Registered predictions (2026-12-01, before implementation)
- 001_hyperball_pilot: final loss within ±0.05 of vanilla at matched angular lr;
  effective-lr trace FLAT where vanilla's decays; ‖W‖ constant by construction
- If it beats vanilla by >0.1 nats: the invisible scheduler was hurting → headline finding
- If it destabilizes: evidence for relaxed control (MuonGS direction)

## Why queued, not run
Baseline discipline: scale ladder (004) and lr-norm chapter (005) own the GPU first;
optimizer swap rewrites the baseline and waits its turn.
