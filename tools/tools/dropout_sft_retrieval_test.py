"""THE CORRECT TEST: dropout-pretrained model → SFT → fact retrieval through chat.
This is what the user designed: dropout prevents exact-text memorization during
pretraining, SFT teaches extraction, then we test if facts are retrievable."""
import sys, json, subprocess, torch
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/malay-llm-lab'
W = '/home/sani/work/out'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
facts = json.load(open(f'{R}/data/exp007_facts_test.json'))

def load_sft(weight, hidden=384):
    m = MiniMindForCausalLM(MiniMindConfig(hidden_size=hidden, num_hidden_layers=8, vocab_size=len(tok)))
    m.load_state_dict(torch.load(f'{W}/{weight}_384.pth', map_location='cpu'))
    return m.cuda().eval()

def chat_ask(m, prefix):
    """Ask through the CHAT interface (post-SFT) — this is the extraction test."""
    msgs = [{"role": "user", "content": f"Lengkapkan tahun dalam ayat ini (jawab dengan tahun sahaja):\n{prefix} ____"}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
    ids = tok(text, return_tensors='pt').input_ids.cuda()
    o = m.generate(inputs=ids, attention_mask=torch.ones_like(ids), max_new_tokens=10,
                   temperature=0.1, do_sample=True, eos_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=False)

MODELS = {
    'nodrop_sft': load_sft('nodrop_sft'),
    'drop01_sft': load_sft('drop01_sft'),
    'drop01_100ep_sft': load_sft('004_dropout01_100ep_sft'),  # if exists
}

out = open(f'{R}/logs/dropout_sft_retrieval.txt', 'w')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n')

scores = {}
for name, m in MODELS.items():
    scores[name] = 0

for n, f in enumerate(facts):
    P(f"\n...{f['prefix'][-60:]} ____ (gold {f['year']})")
    for name, m in MODELS.items():
        c = chat_ask(m, f['prefix'])
        hit = f['year'] in c[:25]
        scores[name] += hit
        P(f"  {name:20s} {'✓' if hit else '✗'} {c[:30]!r}")

P('\n' + '=' * 60)
P('FACT RETRIEVAL through CHAT INTERFACE (post-SFT):')
for k, v in scores.items():
    P(f"  {k:20s} {v}/{len(facts)} ({100*v/len(facts):.0f}%)")
json.dump(scores, open(f'{R}/logs/dropout_sft_retrieval_scores.json', 'w'))
out.close()
print('\nDONE')
