#!/usr/bin/env bash
# Q34 basin-lever card: wd sweep + dropout sweep on constant-AdamW@1e-3, then merge + robust re-score.
set -u
R=/home/sani/malay-llm-lab
PY=$R/.venv/bin/python
log() { echo "[q34 $(date '+%F %T')] $*" >> "$R/logs/q34.log"; }
C="--tokenizer_path ../model_ms --data_path ../data/q26_corpus.jsonl --hidden_size 768 --num_hidden_layers 8 --epochs 1 --max_seq_len 340 --batch_size 32 --accumulation_steps 8 --learning_rate 1e-3 --constant_lr 1 --log_interval 500 --save_interval 999999 --norm_log_interval 100"
cd "$R/trainer"
log "arm 1/5 wd 0.0";  "$PY" train_pretrain_packed_constlr.py $C --weight_decay 0.0  --save_weight q34_wd0 >> "$R/logs/q34_wd0.log" 2>&1
log "arm 2/5 wd 0.05"; "$PY" train_pretrain_packed_constlr.py $C --weight_decay 0.05 --save_weight q34_wd05 >> "$R/logs/q34_wd05.log" 2>&1
log "arm 3/5 wd 0.1";  "$PY" train_pretrain_packed_constlr.py $C --weight_decay 0.1  --save_weight q34_wd1 >> "$R/logs/q34_wd1.log" 2>&1
log "arm 4/5 dropout 0.1"; "$PY" train_pretrain_packed_constlr.py $C --weight_decay 0.01 --dropout 0.1 --save_weight q34_do1 >> "$R/logs/q34_do1.log" 2>&1
log "arm 5/5 dropout 0.2"; "$PY" train_pretrain_packed_constlr.py $C --weight_decay 0.01 --dropout 0.2 --save_weight q34_do2 >> "$R/logs/q34_do2.log" 2>&1
log "merge arm: weighted-avg q31_const checkpoints"
cd "$R" && "$PY" - <<'PYEOF' > "$R/logs/q34_merge.log" 2>&1
import torch, glob
ckpts = sorted(glob.glob('/home/sani/malay-llm-lab/out/q31_const_768_*.pth'), key=lambda p: int(p.rsplit('_', 1)[1].split('.')[0]))
n = len(ckpts)
w = [(i + 1) / (n * (n + 1) / 2) for i in range(n)]  # newer = heavier (paper's scheme)
acc = None
for c, wi in zip(ckpts, w):
    sd = torch.load(c, map_location='cpu')
    if acc is None: acc = {k: v.float() * wi for k, v in sd.items()}
    else:
        for k in acc: acc[k] += sd[k].float() * wi
torch.save({k: v.half() for k, v in acc.items()}, '/home/sani/malay-llm-lab/out/q34_merge_768.pth')
print(f'merged {n} checkpoints (weights {w[0]:.3f}..{w[-1]:.3f}) -> out/q34_merge_768.pth')
PYEOF
log "robust re-score of all new arms + refs"
"$PY" tools/q34_rescore.py > "$R/logs/q34_rescore.log" 2>&1
log "card complete — table in logs/q34_rescore.log"
