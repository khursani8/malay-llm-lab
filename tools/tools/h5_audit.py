"""H5: audit the 15.73% containment anomaly — 25 sampled replies, strict
re-scoring, printed for judgment."""
import sys, json, re, torch
sys.path.insert(0, '/home/sani/work/minimind')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
R = '/home/sani/work/minimind'
items = json.load(open(f'{R}/data/mmlu_eval.v1.json'))[:25]
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
m = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok)))
m.load_state_dict(torch.load(f'{R}/out/q31_cos_sft_768.pth', map_location='cpu')); m = m.cuda().eval()
def ask(p):
    msgs = [{"role": "user", "content": p + "\nJawab dengan huruf pilihan sahaja (contoh: A)."}]
    t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
    ids = tok(t, return_tensors='pt').input_ids.cuda()
    o = m.generate(inputs=ids, attention_mask=torch.ones_like(ids), max_new_tokens=12, temperature=0.1, top_p=0.9, do_sample=True, repetition_penalty=1.1, eos_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=False)
loose = strict = 0
for it in items:
    r = ask(it['prompt'])
    g = it['answer'].split('.', 1)[-1].strip().lower()
    loose_hit = g[:40] in r.lower()
    norm = lambda s: re.sub(r'\W+', '', s.lower())
    strict_hit = norm(g)[:20] in norm(r)
    loose += loose_hit; strict += strict_hit
    print(f"gold={g[:45]!r}\n  reply={r[:110]!r}  loose={loose_hit} strict={strict_hit}")
print(f"\nOVER 25: loose {loose}/25 ({100*loose/25:.0f}%) | strict {strict}/25 ({100*strict/25:.0f}%)")
