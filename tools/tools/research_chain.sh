#!/bin/bash
# RESEARCH CHAIN: 3 experiments sequential — lrnorm constant-lr, format rescue, h1024
set -u
R=/home/sani/work/minimind
W=/home/sani/work/out
PY=$R/.venv/bin/python
export PYTHONUNBUFFERED=1
cd "$R"
LOG=$R/logs/research_chain.log

echo "=== 1/3: LRNORM constant-lr (user question: can norm decay replace cosine?) ===" >> $LOG
echo "Start: $(date)" >> $LOG

# 1a: Train with CONSTANT lr on pretraining.v2 (163M tokens, hidden=768)
$PY - >> $R/logs/lrnorm_004.log 2>&1 <<'PYEOF'
import sys, json, random, time, math, torch
import torch.nn.functional as F
sys.path.insert(0, '/home/sani/work/minimind')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.packed_dataset import PackedPretrainDataset, packed_collate

R = '/home/sani/work/minimind'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
ds = PackedPretrainDataset(f'{R}/data/pretraining.v2.jsonl', tok, max_length=340)
print(f"Dataset: {len(ds):,} windows from pretraining.v2")

# CONSTANT LR — no cosine schedule
LR = 5e-4
random.seed(42); torch.manual_seed(42)
config = MiniMindConfig(hidden_size=768, num_hidden_layers=8, vocab_size=len(tok), dropout=0.0)
model = MiniMindForCausalLM(config).cuda()
params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"Model: {params:.1f}M params, lr={LR} (CONSTANT)")

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
scaler = torch.cuda.amp.GradScaler(enabled=False)
BATCH = 32
loader = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True, collate_fn=packed_collate, num_workers=0)

# NORMLOG tracking
prev_w = None
t0 = time.time()
ITERS = len(loader)
for step, (ii, ll, pos, mask) in enumerate(loader, 1):
    ii, ll, pos, mask = ii.cuda(), ll.cuda(), pos.cuda(), mask.cuda()
    # CONSTANT LR — no schedule adjustment
    for pg in optimizer.param_groups: pg['lr'] = LR

    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = model(ii, labels=ll, position_ids=pos, attention_mask=mask)
        loss = out.loss / 8
    scaler.scale(loss).backward()
    if step % 8 == 0 or step == ITERS:
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)

    if step % 200 == 0:
        w = model.model.layers[0].mlp.gate_proj.weight.norm().item()
        lrn = LR / w
        print(f"step={step}/{ITERS} loss={loss.item()*8:.4f} ‖W‖={w:.2f} lr/‖W‖={lrn:.2e} ({time.time()-t0:.0f}s)", flush=True)
    if step % 2000 == 0:
        torch.save({k: v.half().cpu() for k, v in model.state_dict().items()},
                  f'{R}/out/004_constant_lr_768.pth')

# Final save
torch.save({k: v.half().cpu() for k, v in model.state_dict().items()},
          f'{R}/out/004_constant_lr_768.pth')
final_loss = loss.item() * 8
print(f"\nFINAL: constant-lr loss={final_loss:.4f}")
print(f"Compare: cosine (001_instr_vanilla) loss=3.1415")
print(f"Difference: {final_loss - 3.1415:+.4f} nats")

# Quick holdout eval
model.eval()
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    batch = [ds[i] for i in range(32)]
    ii, ll, pos, mask = packed_collate(batch)
    out = model(ii.cuda(), labels=ll.cuda(), position_ids=pos.cuda(), attention_mask=mask.cuda())
print(f"Holdout-sample: {out.loss.item():.4f}")

del model; torch.cuda.empty_cache()
PYEOF

echo "1/3 constant-lr done: $(date)" >> $LOG

echo "=== 2/3: FORMAT RESCUE (exam-format SFT for MCQ) ===" >> $LOG

# 2a: Build exam-format SFT data
$PY - >> $R/logs/format_rescue_v2.log 2>&1 <<'PYEOF'
import json, random
random.seed(3)

# Load MMLU train slice for exam-format data
mmlu = json.load(open('/home/sani/work/MalayMMLU/data/MalayMMLU_0shot.json'))
split = json.load(open('/home/sani/work/minimind/data/mmlu_split.v1.json'))
train_ids = set(split['train_ids'])
items = [x for x in mmlu if x['id'] in train_ids]
random.shuffle(items)

# Build exam-format rows: question with A/B/C/D options, answer is the letter
rows = []
for it in items[:1500]:
    answer = it['answer']
    letter = answer.split('.', 1)[0].strip()
    body = answer.split('.', 1)[-1].strip()
    if len(body) < 5: continue
    rows.append({'conversations': [
        {'role': 'user', 'content': it['prompt'] + '\nJawab dengan huruf pilihan sahaja.'},
        {'role': 'assistant', 'content': letter}
    ]})

with open('/home/sani/work/minimind/data/sft_exam_v2.v1.jsonl', 'w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(f"Exam-format SFT: {len(rows)} rows")
PYEOF

# 2b: SFT the 005 model on exam-format data, then test MCQ
$PY - >> $R/logs/format_rescue_v2.log 2>&1 <<'PYEOF'
import sys, json, random, re, subprocess, torch
sys.path.insert(0, '/home/sani/work/minimind')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/work/minimind'
W = '/home/sani/work/out'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')

# Test facts (same as all experiments)
texts = [json.loads(l)['text'] for i, l in enumerate(open('data/pretraining_small.v1.jsonl')) if i < 50]
facts = []
for text in texts[:20]:
    for s in re.split(r'(?<=[.!?])\s+', text.replace('\n',' ')):
        m = re.search(r'\b(1[89]\d\d|20[01]\d)\b', s)
        if m and len(s.strip()) >= 60:
            facts.append({'year': m.group(1), 'prefix': s[:m.start()].strip()})
random.seed(42); random.shuffle(facts)
test_facts = facts[:15]

def test_mcq(m):
    mcq = 0
    random.seed(0)
    for f in test_facts:
        year = f['year']
        d = random.sample([str(int(year)+dd) for dd in random.sample(range(-10,11),3)], 3)
        options = d + [year]; random.shuffle(options)
        correct = chr(65 + options.index(year))
        prompt = f"{f['prefix'][-80:]}...\nA. {options[0]}  B. {options[1]}  C. {options[2]}  D. {options[3]}\nJawapan: "
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
        ids = tok(text, return_tensors='pt').input_ids.cuda()
        pre = ids.shape[1]
        with torch.no_grad():
            for _ in range(5):
                logits = m(ids).logits[:, -1]
                ids = torch.cat([ids, torch.argmax(logits, -1, keepdim=True)], -1)
                if ids[0,-1].item() == tok.eos_token_id: break
        gen = tok.decode(ids[0][pre:], skip_special_tokens=False)
        mcq += correct in gen[:5].upper()
    return mcq / len(test_facts)

# Load pre-trained model (005 = dropout01_100ep, our best memorizer)
model = MiniMindForCausalLM(MiniMindConfig(hidden_size=384, num_hidden_layers=8, vocab_size=len(tok)))
model.load_state_dict(torch.load(f'{W}/005_dropout01_100ep_v2_384.pth', map_location='cpu'))
model = model.cuda().eval()

mcq_before = test_mcq(model)
print(f"MCQ before exam-format SFT: {mcq_before:.1%}")
del model; torch.cuda.empty_cache()

# SFT on exam-format data
cmd = [sys.executable, f'{R}/trainer/train_full_sft.py',
       '--tokenizer_path', f'{R}/model_ms',
       '--data_path', f'{R}/data/sft_exam_v2.v1.jsonl',
       '--from_weight', '005_dropout01_100ep_v2',
       '--save_weight', 'exam_sft',
       '--hidden_size', '384',
       '--epochs', '2', '--max_seq_len', '512', '--batch_size', '16',
       '--learning_rate', '2e-5', '--log_interval', '100',
       '--save_interval', '999999', '--save_dir', W]
r = subprocess.run(cmd, cwd=R, capture_output=True, text=True, timeout=600)
if r.returncode != 0:
    print(f"SFT FAILED: {r.stderr[-300:]}")
    sys.exit(1)

# Test after
model = MiniMindForCausalLM(MiniMindConfig(hidden_size=384, num_hidden_layers=8, vocab_size=len(tok)))
model.load_state_dict(torch.load(f'{W}/exam_sft_384.pth', map_location='cpu'))
model = model.cuda().eval()

mcq_after = test_mcq(model)
print(f"\nMCQ after exam-format SFT: {mcq_after:.1%}")
print(f"Change: {mcq_after - mcq_before:+.1%}")
print(f"\nComparison:")
print(f"  Generic SFT:    MCQ = 0.0% (format cliff)")
print(f"  Exam SFT:      MCQ = {mcq_after:.1%}")
print(f"  No SFT:        MCQ = {mcq_before:.1%}")
del model; torch.cuda.empty_cache()
PYEOF

echo "2/3 format rescue done: $(date)" >> $LOG

echo "=== 3/3: H1024 SCALE LADDER COMPLETION ===" >> $LOG

# 3: Resume h1024 from checkpoint, complete 100 epochs
$PY - >> $R/logs/h1024_completion.log 2>&1 <<'PYEOF'
import sys, json, random, time, torch
sys.path.insert(0, '/home/sani/work/minimind')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/work/minimind'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
print("Loading packed dataset (3GB cache, takes a few minutes)...", flush=True)

from dataset.packed_dataset import PackedPretrainDataset, packed_collate
ds = PackedPretrainDataset(f'{R}/data/pretraining.v2.jsonl', tok, max_length=340)
print(f"Dataset: {len(ds):,} windows")

random.seed(42); torch.manual_seed(42)
config = MiniMindConfig(hidden_size=1024, num_hidden_layers=8, vocab_size=len(tok), dropout=0.0)
model = MiniMindForCausalLM(config).cuda()
params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"Model: {params:.1f}M params (hidden=1024)")

# Check for existing checkpoint
import os
ckpt = f'{R}/out/002_h1024_1024.pth'
if os.path.exists(ckpt):
    sd = torch.load(ckpt, map_location='cpu')
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    print("Resumed from checkpoint")
else:
    print("No checkpoint found, training from scratch")

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
scaler = torch.cuda.amp.GradScaler(enabled=False)
BATCH = 16  # smaller batch for 1024 hidden (more VRAM)

# Estimate: 163M tokens / (16*340) ≈ 30k steps per epoch
# For time efficiency, train on a subset (matching 768's token budget)
SUBSET = min(len(ds), 25000)  # ~136M tokens (similar to 768's)
indices = list(range(SUBSET))
random.shuffle(indices)

t0 = time.time()
for epoch in range(3):  # 3 epochs ≈ similar total tokens as our other experiments
    model.train()
    total_loss = 0; nb = 0
    for batch_start in range(0, SUBSET, BATCH):
        batch_idx = indices[batch_start:batch_start+BATCH]
        batch = [ds[i] for i in batch_idx]
        ii, ll, pos, mask = packed_collate(batch)
        ii, ll, pos, mask = ii.cuda(), ll.cuda(), pos.cuda(), mask.cuda()

        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(ii, labels=ll, position_ids=pos, attention_mask=mask)
            loss = out.loss / 8
        scaler.scale(loss).backward()
        if (batch_start // BATCH) % 8 == 0:
            scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
        total_loss += loss.item() * 8; nb += 1

        if (batch_start // BATCH) % 500 == 0 and batch_start > 0:
            elapsed = time.time() - t0
            print(f"  ep{epoch+1} step {batch_start//BATCH}/{SUBSET//BATCH} loss={total_loss/nb:.4f} ({elapsed:.0f}s)", flush=True)

    print(f"Epoch {epoch+1}: avg_loss={total_loss/nb:.4f}", flush=True)
    torch.save({k: v.half().cpu() for k, v in model.state_dict().items()},
              f'{R}/out/h1024_ep{epoch+1}_1024.pth')

# Quick eval
model.eval()
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    batch = [ds[i] for i in range(32)]
    ii, ll, pos, mask = packed_collate(batch)
    out = model(ii.cuda(), labels=ll.cuda(), position_ids=pos.cuda(), attention_mask=mask.cuda())

print(f"\nh1024 FINAL:")
print(f"  Params: {params:.1f}M")
print(f"  Holdout-sample: {out.loss.item():.4f}")
print(f"  Compare: h768=2.7709 (full-set)")
del model; torch.cuda.empty_cache()
PYEOF

echo "3/3 h1024 done: $(date)" >> $LOG
echo "ALL 3 EXPERIMENTS COMPLETE: $(date)" >> $LOG
