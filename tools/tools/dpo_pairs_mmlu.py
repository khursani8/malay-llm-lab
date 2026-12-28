"""Build DPO preference pairs at scale from MalayMMLU ground truth.
For each MCQ: sample 4 answers from the policy model (batched), judge each by
whether the correct answer text appears, chosen=correct sample, rejected=incorrect.
Train/eval split discipline: uses the FIRST 3000 items; eval uses later items."""
import sys, json, random, torch
sys.path.insert(0, '/home/sani/work/minimind')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/work/minimind'
random.seed(0)
mmlu = json.load(open('/home/sani/work/MalayMMLU/data/MalayMMLU_0shot.json'))
split = json.load(open(f'{R}/dataset/mmlu_split.json'))            # FROZEN stratified split
train_ids = set(split['train_ids']); eval_ids = set(split['eval_ids'])
by_id = {x['id']: x for x in mmlu}
TRAIN = [by_id[i] for i in split['train_ids']]
json.dump([by_id[i] for i in split['eval_ids']], open(f'{R}/dataset/mmlu_eval_items.json', 'w'))
print(f"train pool: {len(TRAIN)} | held-out eval: {len(eval_ids)} (frozen stratified split)", flush=True)

tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok)))
model.load_state_dict(torch.load(f'{R}/out/sft_big_768.pth', map_location='cpu'))
model = model.cuda().eval()

def gen4(prompt):
    msgs = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
    ids = tok(text, return_tensors='pt').input_ids.repeat(4, 1).cuda()
    mask = torch.ones_like(ids)
    o = model.generate(inputs=ids, attention_mask=mask, max_new_tokens=90,
                       temperature=0.9, top_p=0.95, do_sample=True,
                       repetition_penalty=1.1, eos_token_id=tok.eos_token_id)
    return [tok.decode(o[i][ids.shape[1]:], skip_special_tokens=False) for i in range(4)]

def correct(text, answer):
    # answer = "B. Sifer (cipher)" -> match the option text (and letter prefix)
    body = answer.split('. ', 1)[-1].strip().lower()
    letter = answer.split('.', 1)[0].strip().lower()
    t = text.lower()
    return (body[:40] in t) or (f"{letter}." in t and body[:12] in t)

pairs, n_nocontrast, n_nocorrect = [], 0, 0
for i, item in enumerate(TRAIN):
    prompt, answer = item['prompt'], item['answer']
    samples = gen4(prompt)
    hits = [s for s in samples if correct(s, answer)]
    miss = [s for s in samples if not correct(s, answer)]
    if hits and miss:
        pairs.append({'chosen': [{'role': 'user', 'content': prompt},
                                 {'role': 'assistant', 'content': hits[0]}],
                      'rejected': [{'role': 'user', 'content': prompt},
                                   {'role': 'assistant', 'content': miss[0]}],
                      'answer': answer, 'subject': item.get('subject', '')})
    elif not hits:
        n_nocorrect += 1
    else:
        n_nocontrast += 1
    if (i + 1) % 200 == 0:
        print(f"{i+1}/{len(TRAIN)} scanned, {len(pairs)} pairs (no-correct {n_nocorrect}, no-contrast {n_nocontrast})", flush=True)

random.shuffle(pairs)
with open(f'{R}/dataset/ms_dpo_pairs.jsonl', 'w') as f:
    for p in pairs:
        f.write(json.dumps({'chosen': p['chosen'], 'rejected': p['rejected']}, ensure_ascii=False) + '\n')
print(f"\nFINAL: {len(pairs)} pairs -> {R}/dataset/ms_dpo_pairs.jsonl", flush=True)
