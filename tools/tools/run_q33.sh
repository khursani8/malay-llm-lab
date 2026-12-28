#!/usr/bin/env bash
set -u
R=/home/sani/malay-llm-lab
cd "$R"
"$R/.venv/bin/python" "$R/tools/robust_rescore.py" > "$R/logs/q33_rescore.log" 2>&1
