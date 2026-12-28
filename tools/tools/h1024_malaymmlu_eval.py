"""MalayMMLU 0-shot eval: held-out MCQs, greedy answers, letter-match scoring.
Usage: malaymmlu_eval.py --weight sft_dpo [--items 1500]"""
import sys, json, argparse, re, torch
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/malay-llm-lab'
ap = argparse.ArgumentParser()
ap.add_argument('--weight', default='sft_dpo')
ap.add_argument('--items', type=int, default=1500)
ap.add_argument('--tag', default=None)
ap.add_argument('--containment', action='store_true', help='score by correct-answer TEXT appearing in reply (knowledge metric) instead of letter match (format metric)')
a = ap.parse_args()

items = json.load(open(f'{R}/data/mmlu_eval.v1.json'))[:a.items]
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok), hidden_size=1024))
model.load_state_dict(torch.load(f'{R}/out/{a.weight}_1024.pth', map_location='cpu'))
model = model.cuda().eval()

def ask(prompt):
    msgs = [{"role": "user", "content": prompt + "\nJawab dengan huruf pilihan sahaja (contoh: A)."}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
    ids = tok(text, return_tensors='pt').input_ids.cuda()
    o = model.generate(inputs=ids, attention_mask=torch.ones_like(ids), max_new_tokens=12,
                       temperature=0.1, top_p=0.9, do_sample=True,
                       repetition_penalty=1.1, eos_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=False)

correct = total = 0
per_subject = {}
for i, item in enumerate(items):
    gold_letter = item['answer'].split('.', 1)[0].strip().upper()   # 'B'
    gold_text = item['answer'].split('.', 1)[-1].strip().lower()    # 'sifer (cipher)'
    reply = ask(item['prompt'])
    if a.containment:
        ok = gold_text[:40] in reply.lower()                        # knowledge: answer text present
        got = 'text' if ok else '?'
    else:
        m = re.search(r'\b([A-D])\b', reply.upper())
        got = m.group(1) if m else '?'
        ok = (got == gold_letter)
    correct += ok; total += 1
    s = item.get('subject', '?')
    per_subject.setdefault(s, [0, 0]); per_subject[s][0] += ok; per_subject[s][1] += 1
    if (i + 1) % 200 == 0:
        print(f"{i+1}/{len(items)}: {100*correct/total:.1f}%", flush=True)

tag = a.tag or a.weight
print(f"\n== {tag}: MalayMMLU 0-shot accuracy {100*correct/total:.2f}% ({correct}/{total}) ==")
for s, (c, t) in sorted(per_subject.items(), key=lambda x: -x[1][1])[:8]:
    print(f"   {s[:28]:28s} {100*c/t:5.1f}% ({c}/{t})")
json.dump({'weight': a.weight, 'accuracy': correct/total, 'n': total, 'per_subject': per_subject},
          open(f'{R}/logs/mmlu_{tag}.json', 'w'), ensure_ascii=False, indent=1)
print(f"saved -> logs/mmlu_{tag}.json")
