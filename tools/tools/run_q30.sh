#!/usr/bin/env bash
# Q30: Hyperball lr sweep + winner bracketing, 4 sequential arms.
set -u
R=/home/sani/malay-llm-lab
PY=$R/.venv/bin/python
log() { echo "[q30 $(date '+%F %T')] $*" >> "$R/logs/q30.log"; }
COMMON="--tokenizer_path ../model_ms --data_path ../data/q26_corpus.jsonl --hidden_size 768 --num_hidden_layers 8 --epochs 1 --max_seq_len 340 --batch_size 32 --accumulation_steps 8 --learning_rate 5e-4 --log_interval 500 --save_interval 999999 --norm_log_interval 100"
cd "$R/trainer"
log "arm 1/4: Hyperball 1.9e-3"
"$PY" train_pretrain_packed_hbreal.py $COMMON --hb_lr 1.9e-3 --save_weight q30_hb2x > "$R/logs/q30_hb2x.log" 2>&1 || log "arm1 exit"
log "arm 2/4: Hyperball 3.8e-3"
"$PY" train_pretrain_packed_hbreal.py $COMMON --hb_lr 3.8e-3 --save_weight q30_hb4x > "$R/logs/q30_hb4x.log" 2>&1 || log "arm2 exit"
log "arm 3/4: Muon 0.0052"
"$PY" train_pretrain_packed_muon.py $COMMON --muon_lr 0.0052 --save_weight q30_muon4x > "$R/logs/q30_muon4x.log" 2>&1 || log "arm3 exit"
log "arm 4/4: AdamW 2e-3"
"$PY" train_pretrain_packed_instr.py --tokenizer_path ../model_ms --data_path ../data/q26_corpus.jsonl --hidden_size 768 --num_hidden_layers 8 --epochs 1 --max_seq_len 340 --batch_size 32 --accumulation_steps 8 --learning_rate 2e-3 --log_interval 500 --save_interval 999999 --norm_log_interval 100 --save_weight q30_adam4x > "$R/logs/q30_adam4x.log" 2>&1 || log "arm4 exit"
log "VERDICTS (vs Muon-best 1.9139 / AdamW-best 1.9185 / HB-matched 2.3053):"
"$PY" - <<'PYEOF' >> "$R/logs/q30.log" 2>&1
import re
for name, f in [('HB 1.9e-3', 'q30_hb2x.log'), ('HB 3.8e-3', 'q30_hb4x.log'),
                ('Muon 0.0052', 'q30_muon4x.log'), ('AdamW 2e-3', 'q30_adam4x.log')]:
    try:
        lines = [l for l in open(f'/home/sani/malay-llm-lab/logs/{f}') if 'Epoch:' in l]
        ls = [float(re.search(r'loss: ([\d.]+)', l).group(1)) for l in lines]
        n = max(1, int(len(ls)*0.1))
        print(f'{name}: {sum(ls[-n:])/n:.4f} ({len(ls)} logs) | vs 1.9139: {sum(ls[-n:])/n-1.9139:+.4f} | vs 1.9480: {sum(ls[-n:])/n-1.9480:+.4f}')
    except Exception as e:
        print(name, 'FAIL', e)
PYEOF
log "card complete"
