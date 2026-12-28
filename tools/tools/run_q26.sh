#!/usr/bin/env bash
# Q26: Muon vs AdamW, matched angular lr, both arms fresh on q26_corpus.
set -u
R=/home/sani/malay-llm-lab
PY=$R/.venv/bin/python
log() { echo "[q26 $(date '+%F %T')] $*" >> "$R/logs/q26.log"; }
COMMON="--tokenizer_path ../model_ms --data_path ../data/q26_corpus.jsonl --hidden_size 768 --num_hidden_layers 8 --epochs 1 --max_seq_len 340 --batch_size 32 --accumulation_steps 8 --learning_rate 5e-4 --log_interval 500 --save_interval 999999 --norm_log_interval 100"
cd "$R/trainer"
log "arm A: AdamW control"
"$PY" train_pretrain_packed_instr.py $COMMON --save_weight q26_adamw > "$R/logs/q26_adamw.log" 2>&1 || { log "ABORT arm A"; exit 1; }
log "arm B: Muon at matched lr 0.0013"
"$PY" train_pretrain_packed_muon.py $COMMON --muon_lr 0.0013 --save_weight q26_muon > "$R/logs/q26_muon.log" 2>&1 || { log "ABORT arm B"; exit 1; }
log "VERDICT: matched-window final losses (last 10% of Epoch lines):"
for f in q26_adamw q26_muon; do
  tail -40 "$R/logs/$f.log" | grep -oE 'loss: [0-9.]+' | awk -v n=$f '{s+=$2; c++} END {printf "  %s mean(last10%%): %.4f over %d lines\n", n, s/c, c}' >> "$R/logs/q26.log"
done
grep -E 'NORMLOG' "$R/logs/q26_muon.log" | tail -3 >> "$R/logs/q26.log"
log "done"
