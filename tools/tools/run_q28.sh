#!/usr/bin/env bash
# Q28: both optimizer-swap arms, sequential. muon->adam then adam->muon.
set -u
R=/home/sani/work/minimind
PY=$R/.venv/bin/python
log() { echo "[q28 $(date '+%F %T')] $*" >> "$R/logs/q28.log"; }
COMMON="--tokenizer_path ../model_ms --data_path ../data/q26_corpus.jsonl --hidden_size 768 --num_hidden_layers 8 --epochs 1 --max_seq_len 340 --batch_size 32 --accumulation_steps 8 --learning_rate 5e-4 --muon_lr 0.0013 --log_interval 500 --save_interval 999999 --norm_log_interval 100 --swap_at 14909"
cd "$R/trainer"
log "arm 1: muon_first"
"$PY" train_pretrain_packed_swap.py $COMMON --swap_order muon_first --save_weight q28_muon_first > "$R/logs/q28_muon_first.log" 2>&1 || log "ABORT arm1"
log "arm 2: adam_first"
"$PY" train_pretrain_packed_swap.py $COMMON --swap_order adam_first --save_weight q28_adam_first > "$R/logs/q28_adam_first.log" 2>&1 || log "ABORT arm2"
log "VERDICT (control AdamW 1.9480; muon-then-adam gate: <1.90 win / 1.90-1.96 at-par / >2.05 transition cost; adam-then-muon pred 2.00-2.15):"
"$PY" - <<'PYEOF' >> "$R/logs/q28.log" 2>&1
import re
for arm in ['muon_first', 'adam_first']:
    try:
        lines = [l for l in open(f'/home/sani/work/minimind/logs/q28_{arm}.log') if 'Epoch:' in l]
        losses = [float(re.search(r'loss: ([\d.]+)', l).group(1)) for l in lines]
        n = max(1, int(len(losses) * 0.1))
        print(f'{arm}: mean(last-10%) {sum(losses[-n:])/n:.4f} over {len(losses)} logs | delta vs 1.9480: {sum(losses[-n:])/n - 1.9480:+.4f}')
        swaps = [l.strip() for l in open(f'/home/sani/work/minimind/logs/q28_{arm}.log') if 'SWAP' in l]
        print(' ', swaps[:1])
    except Exception as e:
        print(arm, 'PARSE FAIL', e)
PYEOF
log "done"
