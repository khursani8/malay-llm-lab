"""THE CORRECT TEST: dropout-pretrained → SFT → fact retrieval through chat.
Tests the user's hypothesis: dropout makes knowledge more extractable."""
import sys, json, torch
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/malay-llm-lab'
W = '/home/sani/work/out'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
facts = json.load(open(f'{R}/data/exp007_facts_test.json'))

def load(weight):
    m = MiniMindForCausalLM(MiniMindConfig(hidden_size=384, num_hidden_layers=8, vocab_size=len(tok)))
    m.load_state_dict(torch.load(f'{W}/{weight}_384.pth', map_location='cpu'))
    return m.cuda().eval()

def chat_ask(m, prefix):
    msgs = [{"role": "user", "content": f"Lengkapkan tahun dalam ayat ini (jawab dengan tahun sahaja):\n{prefix} ____"}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
    ids = tok(text, return_tensors='pt').input_ids.cuda()
    o = m.generate(inputs=ids, attention_mask=torch.ones_like(ids), max_new_tokens=10,
                   temperature=0.1, do_sample=True, eos_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=False)

MODELS = {
    'nodrop_20ep_sft': load('001_sft'),
    'drop01_50ep_sft': load('003_sft'),
}

out = open(f'{R}/logs/dropout_sft_retrieval.txt', 'w')
scores = {k: 0 for k in MODELS}

for n, f in enumerate(facts):
    for name, m in MODELS.items():
        c = chat_ask(m, f['prefix'])
        hit = f['year'] in c[:25]
        scores[name] += hit
    if (n+1) % 5 == 0:
        line = f"  {n+1}/40: " + ', '.join(f"{k}={v}" for k, v in scores.items())
        print(line, flush=True); out.write(line + '\n')

print('\n' + '=' * 60)
print('YOUR HYPOTHESIS TEST — dropout → SFT → retrieval through chat:')
for k, v in scores.items():
    print(f"  {k:20s} {v}/40 ({100*v/len(facts):.0f}%)")
print(f"\nif drop01 > nodrop: dropout made knowledge more extractable")
print(f"if equal: dropout didn't help extraction")
json.dump(scores, open(f'{R}/logs/dropout_sft_retrieval_scores.json', 'w'))
out.close()
