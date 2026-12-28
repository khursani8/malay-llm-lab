"""Format-rescue (lora_exam-style): tiny SFT on exam-FORMATTED items from the
stratified train slice -> measure letter-compliance before/after on sft_big.
Style-aligned label applies (same-benchmark train slice)."""
import sys, json, random, re, torch
sys.path.insert(0, '/home/sani/work/minimind')
from transformers import AutoTokenizer

R = '/home/sani/work/minimind'
random.seed(3)
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')

# build exam-format SFT set from the stratified train slice (ids from data/mmlu_split.v1.json)
mmlu = json.load(open('/home/sani/work/MalayMMLU/data/MalayMMLU_0shot.json'))
split = json.load(open(f'{R}/data/mmlu_split.v1.json'))
train_ids = set(split['train_ids'])
items = [x for x in mmlu if x['id'] in train_ids]
random.shuffle(items)
rows = []
for it in items[:1500]:
    rows.append({'conversations': [
        {'role': 'user', 'content': it['prompt'] + '\nJawab dengan huruf pilihan sahaja (contoh: A).'},
        {'role': 'assistant', 'content': it['answer'].split('.', 1)[0].strip()}]})  # bare letter, e.g. 'B'
with open(f'{R}/data/sft_examfmt.v1.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(f"exam-format set: {len(rows)} rows -> data/sft_examfmt.v1.jsonl", flush=True)

# train: tiny SFT on sft_big, 2 epochs, save as sft_examfmt
import subprocess, sys
cmd = [sys.executable, 'trainer/train_full_sft.py',
       '--tokenizer_path', 'model_ms', '--data_path', 'data/sft_examfmt.v1.jsonl',
       '--from_weight', 'sft_big', '--save_weight', 'sft_examfmt',
       '--epochs', '2', '--max_seq_len', '512', '--batch_size', '16',
       '--learning_rate', '2e-5', '--log_interval', '50', '--save_interval', '999999']
subprocess.run(cmd, cwd=R, check=True)
print("sft_examfmt trained", flush=True)

# eval: letter-compliance on stratified eval subset, before (sft_big) vs after (sft_examfmt)
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
def load(w):
    m = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok)))
    m.load_state_dict(torch.load(f'{R}/out/{w}_768.pth', map_location='cpu'))
    return m.cuda().eval()

eval_items = json.load(open(f'{R}/data/mmlu_eval.v1.json'))[:500]
out = open(f'{R}/logs/format_rescue_results.txt', 'w')
for w, tag in [('sft_big', 'BEFORE'), ('sft_examfmt', 'AFTER ')]:
    m = load(w)
    correct = total = 0
    for it in eval_items:
        gold = it['answer'].split('.', 1)[0].strip().upper()
        msgs = [{"role": "user", "content": it['prompt'] + "\nJawab dengan huruf pilihan sahaja (contoh: A)."}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
        ids = tok(text, return_tensors='pt').input_ids.cuda()
        o = m.generate(inputs=ids, attention_mask=torch.ones_like(ids), max_new_tokens=8,
                       temperature=0.1, do_sample=True, eos_token_id=tok.eos_token_id)
        reply = tok.decode(o[0][ids.shape[1]:], skip_special_tokens=False)
        mm = re.search(r'\b([A-D])\b', reply.upper())
        correct += (mm.group(1) if mm else '?') == gold; total += 1
    line = f"{tag} ({w}): letter-compliance {100*correct/total:.2f}% ({correct}/{total})"
    print(line, flush=True); out.write(line + '\n')
    del m; torch.cuda.empty_cache()
out.close()
print("DONE -> logs/format_rescue_results.txt", flush=True)
