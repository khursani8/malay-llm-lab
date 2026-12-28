#!/bin/bash
# DEC 2 MORNING CHAIN: h512 eval -> lrnorm x3 -> format-rescue. Self-gating on h512 completion.
set -u
R=/home/sani/work/minimind
LOG=$R/logs/scaleup_h512.log
PY=$R/.venv/bin/python

# gate: wait (max 3h) for h512 completion — 3 epoch-final lines expected... 1 epoch = 1 final line
for i in $(seq 1 36); do
  DONE=$(grep -c "255035/255035" $LOG 2>/dev/null || echo 0)
  [ "$DONE" -ge 1 ] && break
  sleep 300
done
if [ "$DONE" -lt 1 ]; then echo "h512 not complete after 3h wait — aborting chain" >> $R/logs/dec2_chain.log; exit 1; fi
echo "== h512 complete, evaluating ==" >> $R/logs/dec2_chain.log
cd $R && $PY tools/model_eval.py --weight 001_h512 --tag h512 >> $R/logs/dec2_chain.log 2>&1

echo "== exp/005 lrnorm x3 ==" >> $R/logs/dec2_chain.log
for CFG in 001_instr_vanilla 002_instr_wd0 003_instr_wd01 004_instr_constant_lr; do
  $PY exp/run.py --exp 005_lrnorm --config $CFG >> $R/logs/lrnorm_$CFG.log 2>&1
  echo "$CFG done" >> $R/logs/dec2_chain.log
done

echo "== format-rescue mini (lora_exam-style) ==" >> $R/logs/dec2_chain.log
$PY tools/format_rescue.py >> $R/logs/format_rescue.log 2>&1
echo "DEC2 CHAIN DONE $(date)" >> $R/logs/dec2_chain.log
