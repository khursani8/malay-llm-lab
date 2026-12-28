#!/usr/bin/env bash
# eval_pathb.sh — wait for h1024-resume4.service to finish, then grade Path C h1024.
# Holdout suite (pathb_eval.py) + MalayMMLU two-metric card (letter + containment).
# Self-logs to logs/h1024_eval.log. Launched as transient unit h1024-eval.service.
set -u
R=/home/sani/work/minimind
LOG=$R/logs/h1024_eval.log
PY=$R/.venv/bin/python

log() { echo "[watch $(date '+%F %T')] $*" >> "$LOG"; }

log "armed; waiting for h1024-resume4.service to leave active state (24h timeout)"
deadline=$(( $(date +%s) + 86400 ))
while true; do
  st=$(systemctl --user is-active h1024-resume4.service 2>/dev/null || true)
  [ "$st" != "active" ] && break
  if [ "$(date +%s)" -ge "$deadline" ]; then log "TIMEOUT after 24h, standing down"; exit 1; fi
  sleep 60
done

log "service state: ${st:-gone}; waiting 60s for the final torch.save flush"
sleep 60
log "last trainer lines:"; tail -5 "$R/logs/malay_h1024.log" >> "$LOG"
log "checkpoint: $(ls -l "$R/out/malay_h1024_768.pth" 2>/dev/null || echo MISSING)"

cd "$R"
log "running holdout suite (pathb_eval.py)"
"$PY" tools/pathb_eval.py --weight malay_h1024 >> "$LOG" 2>&1 || log "pathb_eval.py FAILED (see above)"

log "running MalayMMLU letter-compliance"
"$PY" tools/malaymmlu_eval.py --weight malay_h1024 --tag pathb >> "$LOG" 2>&1 || log "mmlu letter FAILED"

log "running MalayMMLU knowledge-containment"
"$PY" tools/malaymmlu_eval.py --weight malay_h1024 --tag pathb_containment --containment >> "$LOG" 2>&1 || log "mmlu containment FAILED"

log "VERDICT LINES:"
grep -E '^holdout:' "$R/logs/h1024_eval.txt" >> "$LOG" 2>/dev/null || true
for f in mmlu_h1024.json mmlu_h1024_containment.json; do
  [ -f "$R/logs/$f" ] && { echo "  $f:" >> "$LOG"; tail -c 400 "$R/logs/$f" >> "$LOG"; echo >> "$LOG"; }
done
log "bars: v1 holdout 2.7709 | ppl 16.0 | BPB 1.142 | base MMLU 6.33% letter / 1.27% containment"
log "done — draft ledger section (blog/02) can be filled from these numbers"
