#!/usr/bin/env bash
# Q31: constant-vs-cosine pretrain -> identical SFT -> transfer evals.
set -u
R=/home/sani/work/minimind
PY=$R/.venv/bin/python
log() { echo "[q31 $(date '+%F %T')] $*" >> "$R/logs/q31.log"; }
while [ "$(systemctl --user is-active q30-card.service 2>/dev/null)" = "active" ]; do sleep 120; done
sleep 30
COMMON="--tokenizer_path ../model_ms --data_path ../data/q26_corpus.jsonl --hidden_size 768 --num_hidden_layers 8 --epochs 1 --max_seq_len 340 --batch_size 32 --accumulation_steps 8 --learning_rate 5e-4 --log_interval 500 --norm_log_interval 100"
cd "$R/trainer"
log "arm A: constant-lr pretrain (checkpoints kept every 4000)"
"$PY" train_pretrain_packed_constlr.py $COMMON --constant_lr 1 --save_keep 1 --save_interval 4000 --save_weight q31_const > "$R/logs/q31_const.log" 2>&1 || { log "ABORT arm A"; exit 1; }
log "SFT both arms (sft.v1, 3ep, lr 1e-5)"
"$PY" train_full_sft.py --data_path ../data/sft.v1.jsonl --tokenizer_path ../model_ms --from_weight q31_const --save_weight q31_const_sft --epochs 3 --batch_size 16 --learning_rate 1e-5 --max_seq_len 768 --save_interval 5000 > "$R/logs/q31_const_sft.log" 2>&1 || log "const SFT exit"
"$PY" train_full_sft.py --data_path ../data/sft.v1.jsonl --tokenizer_path ../model_ms --from_weight q26_adamw --save_weight q31_cos_sft --epochs 3 --batch_size 16 --learning_rate 1e-5 --max_seq_len 768 --save_interval 5000 > "$R/logs/q31_cos_sft.log" 2>&1 || log "cos SFT exit"
log "evals: solution density (pre-SFT) + post-SFT transfer battery"
cd "$R" && "$PY" tools/q31_eval.py > "$R/logs/q31_eval.log" 2>&1 || log "eval FAILED"
log "done — verdicts in logs/q31_eval.log"
