#!/usr/bin/env bash
# Q20: LoRA on Path B base with the SAME exam data as Q19 (full SFT) — the
# adapter-vs-full pair. Chained behind q19-stack (waits for GPU lane).
# Flow: train_lora -> merge adapters into a full checkpoint -> reuse the
# standard eval scripts (fixed letter + 3-seed shuffle).
set -u
R=/home/sani/malay-llm-lab
LOG=$R/logs/q20_lora.log
PY=$R/.venv/bin/python
log() { echo "[q20 $(date '+%F %T')] $*" >> "$LOG"; }

log "waiting for q19-stack to leave active state"
deadline=$(( $(date +%s) + 14400 ))
while [ "$(systemctl --user is-active q19-stack.service 2>/dev/null)" = "active" ]; do
  [ "$(date +%s)" -ge "$deadline" ] && { log "TIMEOUT"; exit 1; }; sleep 60
done
sleep 30

log "LoRA training: rank 16, from malay_model, exam rows, 4ep lr1e-4 b32"
cd "$R/trainer"
"$PY" train_lora.py --data_path ../data/sft_exam_mmlu.v1.jsonl \
  --tokenizer_path ../model_ms --from_weight malay_model \
  --lora_rank 16 --lora_name q20_exam_pathb --epochs 4 --batch_size 32 \
  --learning_rate 1e-4 --max_seq_len 768 --save_interval 500 >> "$LOG" 2>&1 \
  || { log "ABORT: LoRA training failed"; exit 1; }

log "merging adapters into a full checkpoint"
cd "$R" && "$PY" - <<'EOF'
import sys, torch
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora

tok = AutoTokenizer.from_pretrained('/home/sani/malay-llm-lab/model_ms')
m = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok)))
m.load_state_dict(torch.load('/home/sani/malay-llm-lab/out/malay_model_768.pth', map_location='cpu'))
apply_lora(m, rank=16)
sd = torch.load('/home/sani/malay-llm-lab/out/q20_exam_pathb_768.pth', map_location='cpu')
lora_keys = {k: v for k, v in sd.items() if '.lora.' in k}
print('adapter tensors:', len(lora_keys))
missing, unexpected = m.load_state_dict(sd, strict=False)
assert not [k for k in missing if '.lora.' in k], f'adapters not consumed: {missing[:5]}'
# fold: W += B @ A * scaling (alpha defaults to rank -> scaling 1)
import torch.nn as nn
folded = 0
for name, mod in m.named_modules():
    if isinstance(mod, nn.Linear) and hasattr(mod, 'lora') and mod.lora is not None:
        with torch.no_grad():
            mod.weight += (mod.lora.B.weight @ mod.lora.A.weight).float().to(mod.weight.dtype)
        folded += 1
print('folded layers:', folded)
torch.save({k: v.half().cpu() for k, v in m.state_dict().items()
            if '.lora.' not in k and 'lora' not in k.split('.')[-1][:4]},
           '/home/sani/malay-llm-lab/out/sft_exam_pathb_lora_768.pth')
print('merged saved -> out/sft_exam_pathb_lora_768.pth')
EOF
[ $? -ne 0 ] && { log "ABORT: merge failed"; exit 1; }

log "eval: fixed letter"; "$PY" tools/malaymmlu_eval.py --weight sft_exam_pathb_lora --tag q20_letter >> "$LOG" 2>&1 || log "letter FAILED"
log "eval: shuffled letter 3 seeds"; "$PY" tools/mmlu_shuffle_eval.py --weight sft_exam_pathb_lora --seeds 3 --items 500 >> "$LOG" 2>&1 || log "shuffle FAILED"
log "VERDICT vs Q19 full-SFT arm (registered: within ~2pp of full SFT):"
grep -E 'accuracy|mean over|always-A' "$LOG" | tail -4 >> "$LOG"
log "done"
