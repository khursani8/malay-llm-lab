# exp/007_dropout_multiepoch — can regularization make multi-epoch fact learning work?

## Hypothesis
Single-epoch LLM training dropped regularization because 1 epoch makes overfitting
impossible. But for fact-dense multi-epoch training (the data-constrained regime),
classical regularization (dropout) is needed to prevent memorization and enable
generalizable knowledge storage.

## Design
- Corpus: small fact-dense slice (~15M tokens from pretraining@v2)
- Same corpus across all configs — ONLY dropout and epochs vary
- After pretraining: SFT on 2k diverse conversations, then fact-retrieval test
  (the proven methodology from exp/005/006 era: novel-format questions)

## Breaking changes vs exp/001
- Trainer code: MLP dropout patch (2 lines in FeedForward)
- Training regime: multi-epoch (20-50 vs 1)
- Model config: dropout > 0.0

## Registered predictions (2026-12-02, before implementation)
- 001_no_dropout_20ep: overfits after ~5 epochs; memorizes exact text;
  novel-format retrieval ~0-2/40 (same as our single-epoch result)
- 002_dropout01_20ep: holdout loss stable; less memorization;
  novel-format retrieval 5-15/40 (dropout forces distributed representations)
- 003_dropout01_50ep: continued improvement with dropout;
  retrieval 10-25/40 (more exposures + regularization = knowledge)
- The gap between 001 and 002 isolates dropout's contribution
- The gap between 002 and 003 isolates the epochs lever

## Prerequisite patches
1. FeedForward: add self.dropout wrapper on down_proj output (2 lines)
2. Config: already supports dropout parameter (just set > 0)
3. Trainer: no changes needed (dropout is in the model, not the trainer)
