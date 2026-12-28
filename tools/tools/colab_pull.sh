#!/bin/bash
# PULL a run's outputs from the Colab VM + mirror the resume checkpoint (survival).
# Usage: colab_pull.sh <exp> <config> [--ckpt-only]
set -euo pipefail
R=/home/sani/malay-llm-lab
HOST=colab-minimind
EXP=$1; CFG=$2
MODE=${3:-full}

echo "== mirror resume checkpoint (VM is ephemeral — this is the survival mechanism) =="
mkdir -p "$R/checkpoints_colab"
rsync -az --timeout=120 "$HOST:/content/minimind/checkpoints/${CFG}_768_resume.pth" \
      "$R/checkpoints_colab/${CFG}_768_resume.pth" && \
  echo "ckpt mirrored: $(ls -la "$R/checkpoints_colab/${CFG}_768_resume.pth" | awk '{print $5/1e6" MB"}')" || \
  echo "no checkpoint yet (or session dead)"

if [ "$MODE" = "--ckpt-only" ]; then exit 0; fi

echo "== pull run outputs =="
rsync -az --timeout=120 "$HOST:/content/sft_dpo.log" "$HOST:/content/sft_big.log" \
      "$HOST:/content/"*_train.log "$R/results/$EXP/$CFG/" 2>/dev/null || true
rsync -az --timeout=120 "$HOST:/content/minimind/results/$EXP/$CFG/" "$R/results/$EXP/$CFG/" 2>/dev/null || true
rsync -az --timeout=300 "$HOST:/content/minimind/out/${CFG}_768.pth" "$R/out/" 2>/dev/null && \
  echo "final weights pulled: out/${CFG}_768.pth" || echo "final weights not ready yet"

# execution provenance
HOSTGPU=$(ssh -o ConnectTimeout=15 "$HOST" 'nvidia-smi --query-gpu=name --format=csv,noheader' 2>/dev/null || echo "session-dead")
echo "{\"exp\": \"$EXP\", \"config\": \"$CFG\", \"executor\": \"colab\", \"gpu\": \"$HOSTGPU\", \"date\": \"$(date -Iseconds)\"}" \
  > "$R/results/$EXP/$CFG/execution.json"
echo "PULL DONE"
