#!/usr/bin/env bash
# Q23 (YaRN) + Q22 (MoE pilot) chained behind Q21c.
set -u
R=/home/sani/malay-llm-lab
PY=$R/.venv/bin/python
log() { echo "[chain $(date '+%F %T')] $*" >> "$R/logs/queue_chain.log"; }
while [ "$(systemctl --user is-active q21c-grpo.service 2>/dev/null)" = "active" ]; do sleep 60; done
sleep 20
cd "$R"
log "Q23: YaRN curve"
"$PY" tools/yarn_eval.py > "$R/logs/q23_yarn.log" 2>&1 && log "Q23 done" || log "Q23 FAILED"
log "Q22: MoE pilot"
"$PY" tools/moe_pilot.py > "$R/logs/q22_moe.log" 2>&1 && log "Q22 done" || log "Q22 FAILED"
log "chain complete"
