# exp/008 — Find the model size where 100-epoch training memorizes exact text

## Question
At what parameter count does a model trained for 100 epochs on a 15M-token
corpus start reproducing training text verbatim?

## Theory
- Corpus: 52M chars ≈ 416M bits
- At 2 bits/param: ~208M params for lossless storage
- Sentence-level memorization: maybe 50-100M params
- hidden=768 (65M) is the suspected threshold

## Design
Same corpus (pretraining_small@v1), same epochs (100), same lr — ONLY model size varies.
Test with BOTH dropout=0.0 and dropout=0.1 at each size (the user's comparison).
Measure: verbatim reproduction (greedy + sampled), word overlap, MCQ.

## Registered predictions (2026-12-03, before running)
- hidden=768 (65M), nodrop, 100ep: will START memorizing (partial exact text, >20% overlap)
- hidden=768 (65M), drop=0.1, 100ep: will memorize LESS (<50% of nodrop's overlap)
- hidden=1024 (114M), nodrop, 100ep: will memorize MORE (>50% overlap)
- The dropout effect will be LARGER at 768 than at 384 (where it was moot)

## Breaking change vs exp/007
Model architecture (hidden size) changes → new exp folder
