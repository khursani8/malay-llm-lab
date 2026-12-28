#!/usr/bin/env bash
# Q32: constant-lr arms at the winners' peaks, chained behind Q31.
set -u
R=/home/sani/malay-llm-lab
PY=$R/.venv/bin/python
log() { echo "[q32 $(date '+%F %T')] $*" >> "$R/logs/q32.log"; }
while [ "$(systemctl --user is-active q31-transfer.service 2>/dev/null)" = "active" ]; do sleep 120; done
sleep 30
COMMON="--tokenizer_path ../model_ms --data_path ../data/q26_corpus.jsonl --hidden_size 768 --num_hidden_layers 8 --epochs 1 --max_seq_len 340 --batch_size 32 --accumulation_steps 8 --log_interval 500 --save_interval 999999 --norm_log_interval 100"
cd "$R/trainer"
log "arm 1 RESTART (no-op caught: muon trainer lacked constant_lr; 43 min lost)"
"$PY" train_pretrain_packed_muon.py $COMMON --learning_rate 5e-4 --muon_lr 0.0052 --constant_lr 1 --save_weight q32_muon_const >> "$R/logs/q32_muon_const.log" 2>&1
log "arm 1 exit; arm 2: constant AdamW 1e-3"
"$PY" train_pretrain_packed_constlr.py $COMMON --learning_rate 1e-3 --constant_lr 1 --save_weight q32_adam_const >> "$R/logs/q32_adam_const.log" 2>&1
log "arm 2 exit; verdicts (cosine refs: Muon 1.8541, AdamW 1.9185):"
"$PY" - <<'PYEOF' >> "$R/logs/q32.log" 2>&1
import re
for name, f, ref in [('const Muon 0.0052', 'q32_muon_const.log', 1.8541),
                     ('const AdamW 1e-3', 'q32_adam_const.log', 1.9185)]:
    lines = [l for l in open(f'/home/sani/malay-llm-lab/logs/{f}') if 'Epoch:' in l]
    ls = [float(re.search(r'loss: ([\d.]+)', l).group(1)) for l in lines]
    n = max(1, int(len(ls)*0.1))
    print(f'{name}: {sum(ls[-n:])/n:.4f} ({len(ls)} logs) | vs cosine ref {ref}: {sum(ls[-n:])/n-ref:+.4f}')
PYEOF
log "grid closed"
