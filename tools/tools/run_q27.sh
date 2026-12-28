#!/usr/bin/env bash
# Q27: Hyperball — iterate calibration until Δθ in gate (0.58-0.78), then full arm.
set -u
R=/home/sani/malay-llm-lab
PY=$R/.venv/bin/python
log() { echo "[q27 $(date '+%F %T')] $*" >> "$R/logs/q27.log"; }
COMMON="--tokenizer_path ../model_ms --data_path ../data/q26_corpus.jsonl --hidden_size 768 --num_hidden_layers 8 --epochs 1 --max_seq_len 340 --batch_size 32 --accumulation_steps 8 --log_interval 500 --save_interval 999999 --norm_log_interval 100"
cd "$R/trainer"
LR=9e-5   # third point: from (5e-4, 2.42) (1.4e-4, 0.96), power-law 0.73 -> 9e-5
for try in 1 2 3; do
  log "calibration try $try at lr $LR"
  "$PY" train_pretrain_packed_hyperball.py $COMMON --learning_rate $LR --save_weight q27_calib --max_steps 700 > "$R/logs/q27_calib.log" 2>&1
  DT=$("$PY" -c "
import re
d = [float(re.search(r'Δθ=(-?[\d.]+)', l).group(1)) for l in open('$R/logs/q27_calib.log') if 'NORMLOG' in l and 'error' not in l]
d = [x for x in d if x >= 0]
print(round(sum(d[-4:]) / max(len(d[-4:]), 1), 3))" 2>/dev/null)
  log "calibration Δθ = $DT (gate 0.58-0.78)"
  OK=$("$PY" -c "print(1 if 0.58 <= $DT <= 0.78 else 0)" 2>/dev/null)
  [ "$OK" = "1" ] && break
  NEWLR=$("$PY" -c "
dt = $DT
lr = $LR
target = 0.68
# power-law local correction: exponent ~0.73 from prior two points
scale = (target / dt) ** (1 / 0.73)
print(f'{lr * scale:.2e}')" 2>/dev/null)
  log "recalibrating: lr $LR -> $NEWLR"
  LR=$NEWLR
done
[ "$OK" = "1" ] || { log "ABORT: 3 calibration tries without gate pass"; exit 1; }
log "full arm at lr $LR"
"$PY" train_pretrain_packed_hyperball.py $COMMON --learning_rate $LR --save_weight q27_hyperball > "$R/logs/q27_hyperball.log" 2>&1 || { log "ABORT full arm"; exit 1; }
log "VERDICT vs control 1.9480:"
"$PY" - <<'PYEOF'
import re
lines = [l for l in open('/home/sani/malay-llm-lab/logs/q27_hyperball.log') if 'Epoch:' in l]
losses = [float(re.search(r'loss: ([\d.]+)', l).group(1)) for l in lines]
n = max(1, int(len(losses) * 0.1))
m = sum(losses[-n:]) / n
print(f"Hyperball mean(last-10%): {m:.4f} over {len(losses)} logs | delta vs AdamW 1.9480: {m - 1.9480:+.4f}")
ws = [float(re.search(r'‖W‖=([\d.]+)', l).group(1)) for l in open('/home/sani/malay-llm-lab/logs/q27_hyperball.log') if 'NORMLOG' in l and 'error' not in l]
print(f"‖W‖: {ws[0]:.1f} -> {ws[-1]:.1f} ({ws[-1]/ws[0]:.3f}x — flat by construction?)")
PYEOF
log "done"
