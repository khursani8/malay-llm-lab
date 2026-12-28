#!/usr/bin/env bash
# Q21c: long-completion GRPO (explanation+letter), chained behind q21d.
set -u
R=/home/sani/malay-llm-lab
LOG=$R/logs/q21c_grpo.log
PY=$R/.venv/bin/python
V2SUFFIX=$'\nJelaskan dalam satu ayat, kemudian tulis huruf jawapan sahaja pada baris akhir.'
log() { echo "[q21c $(date '+%F %T')] $*" >> "$LOG"; }
while [ "$(systemctl --user is-active q21d-grpo.service 2>/dev/null)" = "active" ]; do sleep 60; done
sleep 20
cd "$R/trainer"
log "GRPO long-completion run: 2ep b8 G8 lr5e-6 max_gen64, v2 explanation prompts"
"$PY" train_grpo_mcq.py --batch_size 8 --num_generations 8 --epochs 2 \
  --learning_rate 5e-6 --max_gen_len 64 --data_path ../data/rl_mcq.v2.jsonl \
  --save_weight grpo_mcq_c --log_interval 25 --save_interval 200 >> "$LOG" 2>&1 \
  || { log "ABORT: training failed"; exit 1; }
log "training complete; trajectory tail:"; grep 'Epoch' "$LOG" | tail -3 >> "$LOG"
cd "$R"
log "eval: MATCHED-suffix shuffled letter 3 seeds (primary readout)"
"$PY" tools/mmlu_shuffle_eval.py --weight grpo_mcq_c --seeds 3 --items 400 \
  --prompt_suffix "$V2SUFFIX" --max_new_tokens 64 >> "$LOG" 2>&1 || log "matched shuffle FAILED"
log "eval: standard-suffix shuffled letter (habit-mismatch watch)"
"$PY" tools/mmlu_shuffle_eval.py --weight grpo_mcq_c --seeds 3 --items 400 >> "$LOG" 2>&1 || log "std shuffle FAILED"
log "VERDICT vs registered (train reward climbs >=0.15 = gradient-surface hypothesis TRUE; matched shuffled 46-56 = real gain):"
grep -E 'mean over|always-A|Epoch' "$LOG" | tail -6 >> "$LOG"
log "done"
