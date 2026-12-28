# exp-lab — a GitHub-native experiment workflow template

A minimal, tooling-light structure for running research/engineering experiments
the way production ML teams do: **every run is pre-registered as a GitHub
issue, every experiment family lives on its own branch (and worktree), every
result closes its ticket with a verdict.**

Use the green **"Use this template"** button, or:
```bash
gh repo create my-lab --template khursani8/exp-lab
```

## The model

| concept | artifact |
|---|---|
| one experiment family (`exp/NNN-slug`) | one git branch, one worktree |
| one run (a config, a hyperparameter arm) | one commit: `exp/NNN/configs/MMM.yaml` |
| the pre-registration (hypothesis, numeric prediction, gate) | one GitHub issue, opened BEFORE the run |
| the verdict | a closing comment (numbers + prediction HIT/MISS), then close |
| family completion | one PR to main; description = the family summary table |

## The decision rule (when to fork a new family)

- changed only numbers (lr, wd, an eval arm)? -> new `configs/MMM.yaml` + issue, same branch
- changed the method (trainer, model, data pipeline, instrument)? -> new family branch forked from the current one + issue

## Repo layout
```
exp/NNN-slug/configs/MMM.yaml   experiment families and their config versions
results/                        small committed metrics (JSON/CSV)
tools/new-exp.sh                scaffold: branch + worktree + symlinks + config stub
data/ out/ checkpoints/ logs/   GITIGNORED shared artifacts; worktrees symlink them
worktrees/                      per-family worktrees (gitignored)
```

## Big artifacts
Weights, corpora, caches never ride git. Keep them in the shared repo root
(gitignored); `tools/new-exp.sh NNN-slug` symlinks them into each worktree so
every experiment sees the full data and all past checkpoints. Give each run a
unique output name so parallel worktrees never collide.

## Why issues instead of a lab notebook
Issues are queryable, linkable, closeable, and rendered by GitHub — your
experiment history becomes the repo's own timeline, and "prediction written
before the result" is enforced by timestamps. A prediction edited after the
run is a summary, not a prediction.

## LICENSE
MIT
