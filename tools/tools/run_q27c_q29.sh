#!/usr/bin/env bash
# Q27c (real Hyperball) then Q29 (4-arm lr sweep), sequential overnight.
set -u
R=/home/sani/work/minimind
PY=$R/.venv/bin/python
log() { echo "[chain $(date '+%F %T')] $*" >> "$R/logs/q27c_q29.log"; }
COMMON="--tokenizer_path ../model_ms --data_path ../data/q26_corpus.jsonl --hidden_size 768 --num_hidden_layers 8 --epochs 1 --max_seq_len 340 --batch_size 32 --accumulation_steps 8 --log_interval 500 --save_interval 999999 --norm_log_interval 100"
cd "$R/trainer"
log "Q27c: real Hyperball at hb_lr 9.5e-4 (angular-exact)"
"$PY" train_pretrain_packed_hbreal.py $COMMON --learning_rate 5e-4 --hb_lr 9.5e-4 --save_weight q27c_hbreal > "$R/logs/q27c_hbreal.log" 2>&1 || log "Q27c nonzero exit (check epilogue)"
log "Q29 sweep arm 1/4: AdamW 2.5e-4"
"$PY" train_pretrain_packed_instr.py $COMMON --learning_rate 2.5e-4 --save_weight q29_adam_lo > "$R/logs/q29_adam_lo.log" 2>&1 || log "arm1 exit"
log "Q29 arm 2/4: AdamW 1e-3"
"$PY" train_pretrain_packed_instr.py $COMMON --learning_rate 1e-3 --save_weight q29_adam_hi > "$R/logs/q29_adam_hi.log" 2>&1 || log "arm2 exit"
log "Q29 arm 3/4: Muon 0.00065"
"$PY" train_pretrain_packed_muon.py $COMMON --learning_rate 5e-4 --muon_lr 0.00065 --save_weight q29_muon_lo > "$R/logs/q29_muon_lo.log" 2>&1 || log "arm3 exit"
log "Q29 arm 4/4: Muon 0.0026"
"$PY" train_pretrain_packed_muon.py $COMMON --learning_rate 5e-4 --muon_lr 0.0026 --save_weight q29_muon_hi > "$R/logs/q29_muon_hi.log" 2>&1 || log "arm4 exit"
log "VERDICTS:"
"$PY" - <<'PYEOF' >> "$R/logs/q27c_q29.log" 2>&1
import re
def w(path):
    lines = [l for l in open(path) if 'Epoch:' in l]
    ls = [float(re.search(r'loss: ([\d.]+)', l).group(1)) for l in lines]
    n = max(1, int(len(ls)*0.1))
    return sum(ls[-n:])/n, len(ls)
rows = [('q27c_hbreal (REAL Hyperball)', f'{R}/logs/q27c_hbreal.log'),
        ('adam 2.5e-4', f'{R}/logs/q29_adam_lo.log'),
        ('adam 1e-3', f'{R}/logs/q29_adam_hi.log'),
        ('muon 0.00065', f'{R}/logs/q29_muon_lo.log'),
        ('muon 0.0026', f'{R}/logs/q29_muon_hi.log')]
R = '/home/sani/work/minimind'
for name, p in rows:
    try:
        m, n = w(p)
        print(f'{name}: {m:.4f} ({n} logs) | vs 1.9480: {m-1.9480:+.4f}')
    except Exception as e:
        print(name, 'FAIL', e)
# port validation: measured dtheta vs theory 9.5e-4*57.3*12.5? no: 100 micro-steps = 12.5 opt steps; theory per opt step = hb_lr rad
d = [float(re.search(r'Δθ=(-?[\d.]+)', l).group(1)) for l in open('/home/sani/work/minimind/logs/q27c_hbreal.log') if 'NORMLOG' in l and 'error' not in l]
d = [x for x in d if x >= 0]
if d:
    print(f'port check: measured dtheta/100micro late-4 = {sum(d[-4:])/4:.3f} deg; theory = {9.5e-4*57.3*12.5*1:.3f} deg (lr-scaled by schedule at read time)')
PYEOF
log "chain complete"
