#!/usr/bin/env bash
set -u
R=/home/sani/work/minimind
log() { echo "[q28a2 $(date '+%F %T')] $*" >> "$R/logs/q28.log"; }
cd "$R/trainer"
log "arm 2 solo rerun: adam_first"
"$R/.venv/bin/python" train_pretrain_packed_swap.py --tokenizer_path ../model_ms --data_path ../data/q26_corpus.jsonl --hidden_size 768 --num_hidden_layers 8 --epochs 1 --max_seq_len 340 --batch_size 32 --accumulation_steps 8 --learning_rate 5e-4 --muon_lr 0.0013 --log_interval 500 --save_interval 999999 --norm_log_interval 100 --swap_at 14909 --swap_order adam_first --save_weight q28_adam_first > "$R/logs/q28_adam_first.log" 2>&1 || log "arm2 nonzero exit (check epilogue vs training)"
"$R/.venv/bin/python" - <<'PYEOF' >> "$R/logs/q28.log" 2>&1
import re
lines = [l for l in open('/home/sani/work/minimind/logs/q28_adam_first.log') if 'Epoch:' in l]
losses = [float(re.search(r'loss: ([\d.]+)', l).group(1)) for l in lines]
n = max(1, int(len(losses) * 0.1))
print(f"adam_first RERUN: mean(last-10%) {sum(losses[-n:])/n:.4f} over {len(losses)} logs | delta vs 1.9480: {sum(losses[-n:])/n - 1.9480:+.4f}")
swaps = [l.strip() for l in open('/home/sani/work/minimind/logs/q28_adam_first.log') if 'SWAP' in l]
print(f"SWAP lines: {len(swaps)}", swaps[:1])
PYEOF
log "arm2 done"
