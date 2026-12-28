#!/usr/bin/env bash
set -u
R=/home/sani/work/minimind
log() { echo "[q27c $(date '+%F %T')] $*" >> "$R/logs/q27c_q29.log"; }
while [ "$(systemctl --user is-active q27c-q29.service 2>/dev/null)" = "active" ]; do sleep 120; done
log "Q27c retry (import fixed): real Hyperball at hb_lr 9.5e-4"
cd "$R/trainer"
"$R/.venv/bin/python" train_pretrain_packed_hbreal.py --tokenizer_path ../model_ms --data_path ../data/q26_corpus.jsonl --hidden_size 768 --num_hidden_layers 8 --epochs 1 --max_seq_len 340 --batch_size 32 --accumulation_steps 8 --learning_rate 5e-4 --hb_lr 9.5e-4 --log_interval 500 --save_interval 999999 --norm_log_interval 100 --save_weight q27c_hbreal > "$R/logs/q27c_hbreal.log" 2>&1 || log "Q27c nonzero exit (check log)"
"$R/.venv/bin/python" - <<'PYEOF' >> "$R/logs/q27c_q29.log" 2>&1
import re
lines = [l for l in open('/home/sani/work/minimind/logs/q27c_hbreal.log') if 'Epoch:' in l]
losses = [float(re.search(r'loss: ([\d.]+)', l).group(1)) for l in lines]
n = max(1, int(len(losses)*0.1))
print(f"Q27c REAL Hyperball: {sum(losses[-n:])/n:.4f} over {len(losses)} logs | vs 1.9480: {sum(losses[-n:])/n-1.9480:+.4f}")
d = [float(re.search(r'Δθ=(-?[\d.]+)', l).group(1)) for l in open('/home/sani/work/minimind/logs/q27c_hbreal.log') if 'NORMLOG' in l and 'error' not in l]
d = [x for x in d if x >= 0]
ws = [float(re.search(r'‖W‖=([\d.]+)', l).group(1)) for l in open('/home/sani/work/minimind/logs/q27c_hbreal.log') if 'NORMLOG' in l and 'error' not in l]
if d: print(f"port check: dtheta late-4 {sum(d[-4:])/4:.3f} deg | ‖W‖ {ws[-1]/ws[0]:.4f}x")
PYEOF
log "Q27c retry done"
