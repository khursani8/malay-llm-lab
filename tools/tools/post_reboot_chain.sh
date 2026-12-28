#!/usr/bin/env bash
# post_reboot_chain.sh — self-heal after the driver-fix reboot (2026-12-05).
# Context: kernel module 580.178.04 vs userspace 580.196.07 mismatch broke CUDA
# init for new processes (error 804); reboot loads the staged 196.07 DKMS module.
# This unit: (1) waits for CUDA health, (2) re-runs the Path B eval that died,
# (3) runs the Q17 exam-format chain. Logs to logs/post_reboot_chain.log.
set -u
R=/home/sani/malay-llm-lab
LOG=$R/logs/post_reboot_chain.log

log() { echo "[recover $(date '+%F %T')] $*" >> "$LOG"; }

log "unit started; waiting for GPU health (nvidia-smi), up to 30 min"
deadline=$(( $(date +%s) + 1800 ))
until nvidia-smi &>/dev/null; do
  if [ "$(date +%s)" -ge "$deadline" ]; then log "GPU STILL UNHEALTHY after 30 min, standing down"; exit 1; fi
  sleep 30
done
log "GPU healthy: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"

# CUDA tensor smoke before trusting the lane with real work
if ! "$R/.venv/bin/python" -c "import torch; a=torch.randn(8,8).cuda()@torch.randn(8,8).cuda(); assert a.isfinite().all()" 2>>"$LOG"; then
  log "CUDA tensor smoke FAILED (driver ok, runtime not) — standing down"; exit 1
fi
log "CUDA tensor smoke OK"

# ---- 1. re-run the Path B eval that died on error 804 ----
log "re-running Path B eval (eval_pathb.sh; wait-loop passes, services gone)"
bash "$R/tools/eval_pathb.sh"
log "Path B eval pass complete — verdict lines:"
grep -E 'VERDICT|holdout:|bars:' "$R/logs/pathb_eval.log" | tail -6 >> "$LOG" 2>/dev/null

# ---- 2. Q17 exam-format chain (SFT data already rebuilt + CPU-validated) ----
log "starting Q17 chain (run_examfmt_transfer.sh)"
bash "$R/tools/run_examfmt_transfer.sh"
log "Q17 chain complete — verdict:"
grep -E 'VERDICT|first logged' "$R/logs/examfmt_transfer.log" | tail -4 >> "$LOG" 2>/dev/null
log "ALL DONE — Path B numbers + Q17 verdict ready; blog/02 ledger can be filled"
