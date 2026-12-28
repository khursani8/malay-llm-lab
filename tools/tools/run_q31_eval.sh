#!/usr/bin/env bash
set -u
R=/home/sani/work/minimind
cd "$R"
"$R/.venv/bin/python" "$R/tools/q31_eval.py" > "$R/logs/q31_eval2.log" 2>&1
