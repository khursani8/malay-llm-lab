"""THE 3-WAY REEL: same questions -> base / random-SFT / base-SFT models.
This is the filmable proof that pretraining is the engine and SFT the steering."""
import sys, torch
sys.path.insert(0, '/home/sani/work/minimind')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/work/minimind'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')

def load(weight):
    m = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok)))
    m.load_state_dict(torch.load(f'{R}/out/{weight}', map_location='cpu'))
    return m.cuda().eval()

MODELS = {
    'BASE (pretrained only)': load('pretrain_ms_final_768.pth'),
    'TWIN-A (SFT from random)': load('sft_twin_random_768.pth'),
    'TWIN-B (SFT from base)': load('sft_twin_base_768.pth'),
    'SFT-FINAL (9M tok)': load('sft_final_768.pth'),
    'SFT-BIG (92M tok)': load('sft_big_768.pth'),
}
Q = [
    ('chat', 'Apa ibu negara Malaysia?'),
    ('chat', 'Jelaskan apa itu nasi lemak.'),
    ('chat', 'Siapa perdana menteri Malaysia yang pertama?'),
]
out = open(f'{R}/logs/twin_reel.txt', 'w')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n')

for tag, q in Q:
    msgs = [{"role": "user", "content": q}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
    ids = torch.tensor([tok(prompt).input_ids]).cuda()
    mask = torch.ones_like(ids)
    P('\n' + '=' * 70); P(f'Q: {q}'); P('=' * 70)
    for name, m in MODELS.items():
        o = m.generate(inputs=ids, attention_mask=mask, max_new_tokens=110,
                       temperature=0.7, top_p=0.9, do_sample=True,
                       repetition_penalty=1.1, eos_token_id=tok.eos_token_id)
        P(f'\n[{name}]\n' + tok.decode(o[0][ids.shape[1]:], skip_special_tokens=False))
out.close()
print('\nDONE -> logs/twin_reel.txt')
