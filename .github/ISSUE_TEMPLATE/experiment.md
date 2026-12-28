---
name: Experiment
about: Pre-register one experiment run (one config = one issue)
labels: experiment
title: "[exp/NNN-family] short name — config MMM"
---

## Hypothesis
One falsifiable sentence. If this is wrong, the experiment should be able to show it.

## Prediction (registered BEFORE running)
Numeric, with a gate. e.g. "metric X improves by >= 0.05; within +-0.02 counts as parity."
> Rule: fill this in before you launch. A prediction written after the result is a summary, not a prediction.

## Action
The one factor being changed (one at a time). Code diff and/or config file path.

## Validate
The instrument: which script/metric/benchmark measures it, and any calibration or sanity check the instrument needs first.

## Expected result to close
The exact numeric outcome that closes this ticket (and what outcome would refute the hypothesis).

---
<!-- After the run, post a verdict comment: actual numbers, prediction HIT or MISS (misses are findings), artifact paths, PR link. Then close. -->
