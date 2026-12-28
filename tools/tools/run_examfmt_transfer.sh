#!/usr/bin/env bash
# run_examfmt_transfer.sh — Q17: exam-format SFT on v1 base, eval on frozen split.
# Chained: waits for BOTH malay-model.service and pathb-eval.service to finish
# (GPU contention guard), then trains, then evals, then writes the verdict.
# Self-logs to logs/examfmt_transfer.log. Launched as transient unit examfmt-sft.service.
set -u
R=/home/sani/malay-llm-lab
LOG=$R/logs/examfmt_transfer.log
PY=$R/.venv/bin/python

log() { echo "[q17 $(date '+%F %T')] $*" >> "$LOG"; }

log "armed; waiting for malay-model AND pathb-eval to leave active state (24h timeout)"
deadline=$(( $(date +%s) + 86400 ))
while true; do
  a=$(systemctl --user is-active malay-model.service 2>/dev/null || true)
  b=$(systemctl --user is-active pathb-eval.service 2>/dev/null || true)
  [ "$a" != "active" ] && [ "$b" != "active" ] && break
  if [ "$(date +%s)" -ge "$deadline" ]; then log "TIMEOUT after 24h, standing down"; exit 1; fi
  sleep 60
done
log "GPU lane free (malay-model: ${a:-gone}, pathb-eval: ${b:-gone}); starting in 30s"
sleep 30

# ---- preflight ----
rows=$(wc -l < "$R/data/sft_exam_mmlu.v1.jsonl")
[ "$rows" = "3011" ] || { log "ABORT: data rows $rows != 3011"; exit 1; }
[ -f "$R/out/pretrain_ms_final_768.pth" ] || { log "ABORT: base weights missing"; exit 1; }
log "preflight OK: 3011 rows, base weights present"

# ---- train (4 epochs, ~753 steps) ----
cd "$R/trainer"
log "SFT starting (4ep b16 lr1e-5 seq768 from pretrain_ms_final)"
"$PY" train_full_sft.py --data_path ../data/sft_exam_mmlu.v1.jsonl \
  --tokenizer_path ../model_ms --from_weight pretrain_ms_final \
  --save_weight sft_exam_mmlu --epochs 4 --batch_size 16 \
  --learning_rate 1e-5 --max_seq_len 768 --save_interval 500 >> "$LOG" 2>&1
rc=$?
log "SFT exit code: $rc"
[ $rc -ne 0 ] && { log "ABORT: SFT failed"; exit 1; }
[ -f "$R/out/sft_exam_mmlu_768.pth" ] || { log "ABORT: no output weights"; exit 1; }

# sanity: first logged epoch loss must be LOW (base loaded), not ~9 (random init)
first_loss=$(grep -o 'loss: [0-9.]*' "$LOG" | head -1 | cut -d' ' -f2)
log "first logged SFT loss: ${first_loss:-?} (expect ~2.5-5 if base weights loaded; ~9 = ABORT-class anomaly)"

# ---- eval ----
cd "$R"
log "eval: letter-compliance"
"$PY" tools/malaymmlu_eval.py --weight sft_exam_mmlu --tag examfmt_letter >> "$LOG" 2>&1 || log "letter eval FAILED"
log "eval: knowledge-containment"
"$PY" tools/malaymmlu_eval.py --weight sft_exam_mmlu --tag examfmt_containment --containment >> "$LOG" 2>&1 || log "containment eval FAILED"
log "eval: letter histogram (prior-mimicry check)"
"$PY" tools/examfmt_letter_hist.py --weight sft_exam_mmlu >> "$LOG" 2>&1 || log "histogram FAILED"

# ---- verdict ----
letter=$(jq -r '.accuracy' "$R/logs/mmlu_examfmt_letter.json" 2>/dev/null)
cont=$(jq -r '.accuracy' "$R/logs/mmlu_examfmt_containment.json" 2>/dev/null)
log "VERDICT: letter=${letter:-?} containment=${cont:-?}"
log "registered predictions: letter 18-32% (amended: prior-mimic band 42.5-52.5), containment 1.5-4%"
log "gates: >=3.2% transfer CONFIRMED | >52% knowledge beyond prior | 42.5-52.5% letter-prior MIMIC | <5% rescue does NOT transfer"
log "controls: sft_big 1.07%/3.33% | base 6.33%/1.27% | always-A prior 47.5%"
mkdir -p "$R/results/009_examfmt_transfer"
cp "$R/logs/mmlu_examfmt_letter.json" "$R/logs/mmlu_examfmt_containment.json" \
   "$R/logs/examfmt_letter_hist.json" "$R/results/009_examfmt_transfer/" 2>/dev/null
log "done — artifacts in results/009_examfmt_transfer/ + logs/examfmt_transfer.log"
