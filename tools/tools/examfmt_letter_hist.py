"""Letter-output histogram for the exam-SFT model (Q17 verdict support).
Same ask() contract as malaymmlu_eval.py. Distinguishes 'learned the format +
letter distribution' from 'knows answers': a prior-mimic reproduces the A-skew."""
import sys, json, argparse, re, collections, torch
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/malay-llm-lab'
ap = argparse.ArgumentParser()
ap.add_argument('--weight', default='sft_exam_mmlu')
ap.add_argument('--items', type=int, default=500)
a = ap.parse_args()

items = json.load(open(f'{R}/data/mmlu_eval.v1.json'))[:a.items]
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok)))
model.load_state_dict(torch.load(f'{R}/out/{a.weight}_768.pth', map_location='cpu'))
model = model.cuda().eval()

def ask(prompt):
    msgs = [{"role": "user", "content": prompt + "\nJawab dengan huruf pilihan sahaja (contoh: A)."}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
    ids = tok(text, return_tensors='pt').input_ids.cuda()
    o = model.generate(inputs=ids, attention_mask=torch.ones_like(ids), max_new_tokens=12,
                       temperature=0.1, top_p=0.9, do_sample=True,
                       repetition_penalty=1.1, eos_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=False)

pred, gold = collections.Counter(), collections.Counter()
ok = 0
for item in items:
    reply = ask(item['prompt'])
    m = re.search(r'\b([A-D])\b', reply.upper())
    p = m.group(1) if m else '?'
    g = item['answer'].split('.', 1)[0].strip().upper()
    pred[p] += 1; gold[g] += 1; ok += (p == g)

n = len(items)
print(f'predicted-letter dist: {dict(sorted(pred.items()))}')
print(f'gold-letter dist:      {dict(sorted(gold.items()))}')
print(f'letter accuracy: {100*ok/n:.2f}% ({ok}/{n})')
print(f'always-A prior on this subset: {100*gold["A"]/n:.2f}%')
json.dump({'pred_dist': dict(pred), 'gold_dist': dict(gold), 'accuracy': ok / n, 'n': n},
          open(f'{R}/logs/examfmt_letter_hist.json', 'w'))
