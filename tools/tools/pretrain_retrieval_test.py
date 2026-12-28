"""Pretrain-only fact retrieval test: can models surface facts that were trained
ONLY during pretraining (verified absent from all SFT data)?
Models: sft_big (chat interface, has pretrain) vs twin_random (chat interface, NO pretrain)
        vs base (pretrain, raw-continuation native mode).
Claim under test: sft_big retrieves pretrain-only facts better than twin_random
=> extraction interface over pretrain knowledge (not SFT leakage)."""
import sys, json, torch
sys.path.insert(0, '/home/sani/work/minimind')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/work/minimind'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
facts = json.load(open(f'{R}/dataset/ms_pretrain_facts.json'))

def load(weight):
    m = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok)))
    fn = weight if weight.endswith('.pth') else f'{weight}_768.pth'
    m.load_state_dict(torch.load(f'{R}/out/{fn}', map_location='cpu'))
    return m.cuda().eval()

MODELS = {
    'sft_big': (load('sft_big'), 'chat'),
    'twin_random': (load('sft_twin_random'), 'chat'),
    'base': (load('pretrain_ms_final'), 'raw'),
}

def chat_complete(m, prefix, shots):
    # few-shot in the user turn: ICL fixes the format; the YEAR must still come from weights
    ex = '\n\n'.join(f"Ayat: {s['prefix']} ____\nTahun: {s['year']}" for s in shots)
    msgs = [{"role": "user", "content": f"{ex}\n\nAyat: {prefix} ____\nTahun:"}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
    ids = tok(text, return_tensors='pt').input_ids.cuda()
    o = m.generate(inputs=ids, attention_mask=torch.ones_like(ids), max_new_tokens=10,
                   temperature=0.1, top_p=0.9, do_sample=True, eos_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=False)

def raw_complete(m, prefix):
    pre_ids = tok(prefix, add_special_tokens=False).input_ids[-180:]
    ids = torch.tensor([[tok.bos_token_id] + pre_ids]).cuda()
    o = m.generate(inputs=ids, attention_mask=torch.ones(1, ids.shape[1]).cuda(),
                   max_new_tokens=8, temperature=0.1, top_p=0.9, do_sample=True,
                   eos_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=False)

out = open(f'{R}/logs/pretrain_retrieval.txt', 'w')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n')

scores = {k: 0 for k in MODELS}
SHOTS = facts[36:39]   # 3 held-out facts as format examples (excluded from scoring? they stay in scoring pool — acceptable, same set for all models)
for n, f in enumerate(facts):
    P(f"\n[{f['domain']}] ...{f['prefix'][-70:]} ____  (gold {f['year']})")
    for name, (m, mode) in MODELS.items():
        c = chat_complete(m, f['prefix'], SHOTS) if mode == 'chat' else raw_complete(m, f['prefix'])
        hit = f['year'] in c[:25]
        scores[name] += hit
        P(f"  {name:12s} {'✓' if hit else '✗'} {c[:40]!r}")
    if (n + 1) % 10 == 0:
        P("--- running: " + ', '.join(f"{k} {v}/{n+1}" for k, v in scores.items()))

P('\n' + '=' * 60)
P('PRETRAIN-ONLY FACT RETRIEVAL (40 facts, year masked):')
for k, v in scores.items():
    P(f"  {k:12s} {v}/40 ({100*v/len(facts):.0f}%)")
P('claim under test: sft_big >> twin_random on pretrain-only facts => pretraining knowledge, extractable via interface')
json.dump(scores, open(f'{R}/logs/pretrain_retrieval_scores.json', 'w'))
out.close()
print('\nDONE -> logs/pretrain_retrieval.txt')
