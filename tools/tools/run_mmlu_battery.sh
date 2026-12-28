#!/bin/bash
# MalayMMLU eval battery — absolute paths everywhere (systemd-safe)
set -u
R=/home/sani/malay-llm-lab
cd "$R"
LOG="$R/logs/mmlu_run2.log"
for W in sft_dpo sft_big pretrain_ms_final; do
  TAG=$W
  [ "$W" = "pretrain_ms_final" ] && TAG=base
  "$R/.venv/bin/python" "$R/tools/malaymmlu_eval.py" --weight "$W" --tag "$TAG" --containment >> "$LOG" 2>&1
done
echo ALL_EVALS_DONE >> "$LOG"
