#!/usr/bin/env bash
set -u
R=/home/sani/work/minimind
cd "$R"
PY=$R/.venv/bin/python
"$PY" tools/malaymmlu_eval.py --weight q31_const_sft --tag q31_const_letter >> "$R/logs/q31_contain.log" 2>&1
"$PY" tools/malaymmlu_eval.py --weight q31_cos_sft --tag q31_cos_letter >> "$R/logs/q31_contain.log" 2>&1
"$PY" tools/malaymmlu_eval.py --weight q31_const_sft --tag q31_const_cont --containment >> "$R/logs/q31_contain.log" 2>&1
"$PY" tools/malaymmlu_eval.py --weight q31_cos_sft --tag q31_cos_cont --containment >> "$R/logs/q31_contain.log" 2>&1
echo DONE >> "$R/logs/q31_contain.log"
