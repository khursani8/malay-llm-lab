#!/bin/bash
# Dropout multi-epoch experiment chain — 3 configs sequential
set -u
R=/home/sani/malay-llm-lab
cd "$R"

"$R/.venv/bin/python" "$R/exp/run.py" --exp 007_dropout_multiepoch --config 001_no_dropout_20ep > "$R/logs/dropout_001.log" 2>&1
echo "001 done: $(date)" >> "$R/logs/dropout_chain.log"

"$R/.venv/bin/python" "$R/exp/run.py" --exp 007_dropout_multiepoch --config 002_dropout01_20ep > "$R/logs/dropout_002.log" 2>&1
echo "002 done: $(date)" >> "$R/logs/dropout_chain.log"

"$R/.venv/bin/python" "$R/exp/run.py" --exp 007_dropout_multiepoch --config 003_dropout01_50ep > "$R/logs/dropout_003.log" 2>&1
echo "003 done: $(date)" >> "$R/logs/dropout_chain.log"
echo "ALL_DROPOUT_DONE $(date)" >> "$R/logs/dropout_chain.log"
