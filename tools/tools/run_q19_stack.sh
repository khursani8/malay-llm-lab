#!/usr/bin/env bash
# Q19: exam-format SFT on Path B base + fixed/shuffled evals + verdict.
set -u
R=/home/sani/work/minimind
LOG=$R/logs/q19_stack.log
PY=$R/.venv/bin/python
log() { echo "[q19 $(date '+%F %T')] $*" >> "$LOG"; }
log "SFT: exam rows on Path B base (identical hyperparams to Q17)"
cd "$R/trainer"
"$PY" train_full_sft.py --data_path ../data/sft_exam_mmlu.v1.jsonl \
  --tokenizer_path ../model_ms --from_weight malay_model \
  --save_weight sft_exam_pathb --epochs 4 --batch_size 16 \
  --learning_rate 1e-5 --max_seq_len 768 --save_interval 500 >> "$LOG" 2>&1 \
  || { log "ABORT: SFT failed"; exit 1; }
log "first logged SFT loss: $(grep -o 'loss: [0-9.]*' "$LOG" | head -1 | cut -d' ' -f2) (expect low: base loaded)"
cd "$R"
log "eval: fixed letter"; "$PY" tools/malaymmlu_eval.py --weight sft_exam_pathb --tag q19_letter >> "$LOG" 2>&1 || log "letter FAILED"
log "eval: fixed containment"; "$PY" tools/malaymmlu_eval.py --weight sft_exam_pathb --tag q19_containment --containment >> "$LOG" 2>&1 || log "containment FAILED"
log "eval: shuffled letter, 3 seeds"; "$PY" tools/mmlu_shuffle_eval.py --weight sft_exam_pathb --seeds 3 --items 500 >> "$LOG" 2>&1 || log "shuffle FAILED"
log "VERDICT vs registered (fixed 45-55 | shuffled 44-52, gate >45 | A-share 40-55):"
grep -E 'accuracy|mean over|always-A|predicted-letter' "$LOG" | tail -6 >> "$LOG"
log "done"
