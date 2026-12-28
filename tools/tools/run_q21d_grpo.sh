#!/usr/bin/env bash
# Q21: GRPO (shuffled-verifiable MCQ reward) full run + eval chain.
set -u
R=/home/sani/work/minimind
LOG=$R/logs/q21d_grpo.log
PY=$R/.venv/bin/python
log() { echo "[q21d $(date '+%F %T')] $*" >> "$LOG"; }
cd "$R/trainer"
log "GRPO full run: 2ep b8 G8 lr1e-6 from sft_exam_pathb (5844 shuffled-option prompts)"
"$PY" train_grpo_mcq.py --batch_size 8 --num_generations 8 --epochs 2 \
  --learning_rate 2e-5 --save_weight grpo_mcq_d --log_interval 25 --save_interval 200 \
  >> "$LOG" 2>&1 || { log "ABORT: training failed"; exit 1; }
log "training complete; final training lines:"; grep 'Epoch' "$LOG" | tail -3 >> "$LOG"
cd "$R"
log "eval: fixed letter"; "$PY" tools/malaymmlu_eval.py --weight grpo_mcq_d --tag q21d_letter >> "$LOG" 2>&1 || log "letter FAILED"
log "eval: shuffled letter 3 seeds"; "$PY" tools/mmlu_shuffle_eval.py --weight grpo_mcq_d --seeds 3 --items 500 >> "$LOG" 2>&1 || log "shuffle FAILED"
log "eval: containment"; "$PY" tools/malaymmlu_eval.py --weight grpo_mcq_d --tag q21d_containment --containment >> "$LOG" 2>&1 || log "containment FAILED"
log "VERDICT vs registered (start 42.4% shuffled | gate >50% honest beat | 45-50 partial | <=43 fail):"
grep -E 'accuracy|mean over|always-A' "$LOG" | tail -5 >> "$LOG"
log "done"
