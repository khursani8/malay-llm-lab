#!/usr/bin/env bash
# Q18: shuffle-robustness for Path B + Q17 model. GPU freed after chain done.
set -u
R=/home/sani/work/minimind
LOG=$R/logs/shuffle_eval.log
PY=$R/.venv/bin/python
log() { echo "[q18 $(date '+%F %T')] $*" >> "$LOG"; }
cd "$R"
log "Path B (malay_model) letter, 3 seeds x 500"
"$PY" tools/mmlu_shuffle_eval.py --weight malay_model --seeds 3 --items 500 >> "$LOG" 2>&1 || log "pathb letter FAILED"
log "Path B containment under shuffle (consistency check)"
"$PY" tools/mmlu_shuffle_eval.py --weight malay_model --seeds 1 --items 500 --containment >> "$LOG" 2>&1 || log "pathb containment FAILED"
log "sft_exam_mmlu letter, 3 seeds x 500"
"$PY" tools/mmlu_shuffle_eval.py --weight sft_exam_mmlu --seeds 3 --items 500 >> "$LOG" 2>&1 || log "examfmt letter FAILED"
log "VERDICT vs registered: examfmt collapse to <=25%? pathb letter 20-27%? pathb containment >=6%?"
grep -E 'mean over|always-A|predicted-letter' "$LOG" | tail -9 >> "$LOG"
log "done"
