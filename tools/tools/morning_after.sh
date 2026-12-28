#!/bin/bash
# Morning-after orchestrator: verify finale done -> restart social loop -> run eval suite -> bank artifacts.
set -u
R=/home/sani/malay-llm-lab
LOG=$R/logs/final_pretrain.log

# 1. verify completion
DONE=$(grep -c "255035/255035" $LOG 2>/dev/null || echo 0)
if [ "$DONE" -eq 0 ]; then echo "NOT COMPLETE YET: $(tail -1 $LOG)"; exit 1; fi
echo "== finale complete =="

# 2. restart social loop per RAM policy
systemctl --user start social@site.service && echo "social@site restarted: $(systemctl --user is-active social@site.service)"

# 3. bank artifacts
cp $LOG $R/blog/artifacts/final_pretrain_full.log
grep "Epoch" $LOG | tail -100 | awk -F'loss: ' '{print $2}' | awk -F',' '{s+=$1;n++} END {printf "final smoothed (last 100 lines): %.4f nats\n", s/n}' > $R/blog/artifacts/final_loss.txt
tail -3 $LOG >> $R/blog/artifacts/final_loss.txt

# 4. run the Physics-of-LLM live lab + holdout BPB
cd $R/trainer && ../.venv/bin/python $R/tools/finale_eval.py 2>&1 | grep -vE "Warning|Generating"

echo "== morning-after DONE — review logs/finale_eval.txt + blog/artifacts/final_loss.txt =="
