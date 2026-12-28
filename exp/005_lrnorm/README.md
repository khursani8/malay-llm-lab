# exp/005_lrnorm — effective learning rate (lr/‖W‖) chapter

Question: how much of our "learning rate schedule" was actually weight-norm growth?
Trainer: trainer/train_pretrain_packed_instr.py (instrumented copy — per-layer ‖W‖,
true Δθ via cosine before/after step, lr/‖W‖ — logged every N steps).
Data: pretraining@v2 (163M-token pilot corpus — trajectories at 1/15th finale cost).

Registered predictions (2026-12-01, before running):
- 001_instr_vanilla (wd=0.01, minimind default): ‖W‖ grows ~pilot trajectory; effective
  lr ends materially below nominal schedule (Beat-1 says ~2× at 15× tokens)
- 002_instr_wd0 (wd=0): norms grow MOST, effective lr decays MOST
- 003_instr_wd01 (wd=0.1): norms equilibrate smaller, effective lr sustained HIGHER;
  final loss within ±0.05 of vanilla — curve shape differs — or it destabilizes (either = finding)

Breaking change vs exp/001: instrumented trainer → new exp folder.

## Addition: 004_instr_constant_lr (2026-12-01 ~21:15, user question)
User asked: "since lr already decays due to weight norm, we don't need lr decay?"
- Tests whether norm-growth decay ALONE suffices (no cosine schedule)
- lr constant at 5e-4, wd=0.01 (same as vanilla) — only the schedule changes
- REGISTERED PREDICTION: final loss 0.05-0.15 nats WORSE than 001_instr_vanilla.
  ‖W‖ trajectory identical (wd sets equilibrium). Gap = missing endgame decay.
- Connects to: Hyperball/μP thesis — control parametrization → simplify schedule
