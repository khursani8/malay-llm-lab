#!/usr/bin/env bash
set -u
R=/home/sani/work/minimind
LOG=$R/logs/h1024_eval2.log
PY=$R/.venv/bin/python
log() { echo "[h1024 $(date '+%F %T')] $*" >> "$LOG"; }
cd "$R"
log "holdout suite (1024-config)"
"$PY" tools/h1024_pathb_eval.py --weight malay_h1024 >> "$LOG" 2>&1 || log "suite FAILED"
log "MMLU letter"; "$PY" tools/h1024_malaymmlu_eval.py --weight malay_h1024 --tag h1024_letter >> "$LOG" 2>&1 || log "letter FAILED"
log "MMLU containment"; "$PY" tools/h1024_malaymmlu_eval.py --weight malay_h1024 --tag h1024_containment --containment >> "$LOG" 2>&1 || log "containment FAILED"
log "shuffle 3 seeds"; "$PY" tools/h1024_mmlu_shuffle_eval.py --weight malay_h1024 --seeds 3 --items 500 >> "$LOG" 2>&1 || log "shuffle FAILED"
log "VERDICT vs gates (holdout 2.65-2.75 | containment >12% scales | shuffled letter):"
grep -E 'holdout:|accuracy|mean over|always-A' "$R/logs/h1024_eval_v2.txt" "$LOG" 2>/dev/null | tail -6 >> "$LOG"
log "done"
