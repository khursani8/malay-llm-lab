#!/bin/bash
# Q15 verdict orchestrator — LOCAL mode (resumed run finishes locally after Colab session died)
set -u
R=/home/sani/malay-llm-lab
LOG=$R/logs/sft_big_local.log

DONE=$(grep -c "7795/7795" $LOG 2>/dev/null || echo 0)
# local log holds only the resumed epochs (4-6): 3 finals = done
if [ "$DONE" -lt 3 ]; then echo "SFT-big NOT complete (epochs done: $DONE/6): $(tail -1 $LOG)"; exit 1; fi
echo "== SFT-big complete (local resume) =="

cd $R && .venv/bin/python tools/facts_probe.py 2>&1 | grep -vE "Warning|Generating" | tail -30
echo "== Q15 VERDICT DATA READY: logs/facts_probe.txt =="
