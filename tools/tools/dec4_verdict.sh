#!/bin/bash
# DEC 4: h1024 eval + ladder table assembly + Q14 verdict vs predictions
set -u
R=/home/sani/work/minimind
cd $R && .venv/bin/python tools/model_eval.py --weight 002_h1024 --tag h1024 --hidden 1024 >> $R/logs/dec4_verdict.log 2>&1
.venv/bin/python - >> $R/logs/dec4_verdict.log 2>&1 <<'PY'
import json
pts = []
for tag in ['h512', 'h1024']:
    try: pts.append(json.load(open(f'/home/sani/work/minimind/results/evals/scale_{tag}.json')))
    except: pass
print("LADDER (holdout-proxy loss, 64-batch):")
print(f"  h512  (31M):  {pts[0]['holdout_proxy']:.4f}" if pts else "  h512 missing")
print(f"  768   (65M):  2.7709 (full-set reference, exp/001)")
print(f"  h1024 (114M): {pts[-1]['holdout_proxy']:.4f}" if len(pts)>1 else "  h1024 missing")
print("PREDICTIONS were: h512 +0.10..+0.20 worse; h1024 -0.08..-0.15 better (vs 2.771 full-set)")
print("NOTE: 64-batch proxy != full-set holdout; compare deltas directionally")
PY
echo "DEC4 VERDICT ASSEMBLED $(date)" >> $R/logs/dec4_verdict.log
