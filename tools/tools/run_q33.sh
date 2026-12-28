#!/usr/bin/env bash
set -u
R=/home/sani/work/minimind
cd "$R"
"$R/.venv/bin/python" "$R/tools/robust_rescore.py" > "$R/logs/q33_rescore.log" 2>&1
