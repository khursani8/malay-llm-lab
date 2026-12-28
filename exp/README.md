# Experiment structure — versioning policy

```
exp/NNN_stage/           MAJOR version: new folder per BREAKING change
  configs/NNN_name.yaml  MINOR version: hyperparam tunes within the same lineage
  README.md              what defines this experiment + breaking-change log
results/NNN_stage/
  config_name/           every artifact of that run: log, metrics, evals, weights pointer
data/
  stage.vN.jsonl         pinned datasets, versioned; configs reference data@vN
  stage.vN.meta.yaml     sha256, rows, chars, provenance, filters applied
```

## Rules
1. **New `exp/` folder** when any of these break compatibility: dataset version change,
   trainer-code change, model architecture change, training-stage change.
2. **New `configs/NNN.yaml`** for hyperparameter tunes within the same lineage
   (lr sweep, epoch change, batch change — same code, same data version).
3. **Data is pinned**: configs name `data: <stage>@vN`; the meta.yaml carries sha256 +
   provenance. A run must record the data hash it consumed.
4. **Results are append-only**: one directory per (exp, config); logs and metrics live
   there; weights stay in `out/` (large) with a `weights.json` pointer recorded per run.
5. Every config records: trainer file + md5, git-less code snapshot via md5, seed,
   and `lineage` (which weights it started from).

## Backfilled history (2026-12-01)
All runs executed before this structure existed are retroactively recorded with their
ACTUAL hyperparameters (from logs/NOTES), so the history is reproducible even though
those runs predate the structure. Retro configs are marked `retroactive: true`.

## Colab execution protocol (2026-12-01)

The Colab VM is an EPHEMERAL worker; the local repo is the source of truth.
- **PUSH** = run inputs only: `tools/colab_push.sh <exp> <config>` — code (py files;
  never blanket-exclude a package dir — dataset/ holds both code and data), the pinned
  data file + manifest, and the lineage weight.
- **RUN** on VM: nohup-detached, log to /content, checkpoints every 2000 steps.
- **PULL** = `tools/colab_pull.sh <exp> <config>`: mirrors `<config>_768_resume.pth` to
  `checkpoints_colab/` FIRST (survival!), then outputs + final weights + execution.json
  (records host GPU + date in the results dir).
- **Resume on session death**: `colabo up` (or new session) → push → copy mirrored ckpt
  back to VM checkpoints/ → relaunch with --from_resume 1. Proven: 0 epochs lost.
- Executor choice: Colab = free/day-safe; local 3090 = night tariff. Record which in
  results/<exp>/<config>/execution.json.
- Manual rsync over the `colab-<session>` SSH host is the proven transport on this
  machine (mutagen agent bundle is broken); colabo up/down still manage the session.
