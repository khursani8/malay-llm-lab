"""Path B evaluation suite: same instrument as finale_eval.py (v1), parameterized weight.
Sections: generation reel, induction-head demo, format illusion, holdout loss+BPB,
embedding telescope. Output: logs/h1024_eval_v2.txt (v1 reference numbers inlined for
the comparison paragraph). Run AFTER training completes: out/{weight}_1024.pth final save."""
import sys, math, json, argparse, torch
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # stock class for generate()
from model.model_minimind_packed import MiniMindConfig as PCfg, MiniMindForCausalLM as PMCausalLM  # packed class for masked holdout eval

ap = argparse.ArgumentParser()
ap.add_argument('--weight', default='malay_model', help='name in out/ (without _1024.pth)')
a = ap.parse_args()

R = '/home/sani/malay-llm-lab'
W = f'{R}/out/{a.weight}_1024.pth'
out = open(f'{R}/logs/h1024_eval_v2.txt', 'w')
def P(*x):
    s = ' '.join(str(v) for v in x); print(s, flush=True); out.write(s + '\n')

P(f'PATH B EVAL — weight: {W} (dropout=0.1 recipe; v1 reference: holdout 2.7709 | ppl 16.0 | BPB 1.142)')

tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok), hidden_size=1024))  # generation model
pmodel = PMCausalLM(PCfg(vocab_size=len(tok), hidden_size=1024))  # packed eval model
pmodel.load_state_dict(torch.load(W, map_location="cpu"))
pmodel = pmodel.cuda().eval()
model.load_state_dict(torch.load(W, map_location='cpu'))
model = model.cuda().eval()

def gen(prompt, n=60, temp=0.8, rep=1.0):
    ids = torch.tensor([tok(prompt).input_ids]).cuda()
    out_ids = model.generate(inputs=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n,
                             temperature=temp, top_p=0.9, do_sample=True,
                             repetition_penalty=rep, eos_token_id=tok.eos_token_id)
    return tok.decode(out_ids[0][ids.shape[1]:], skip_special_tokens=False)

# ---------- 1. GENERATION REEL ----------
P('=' * 70); P('1. GENERATION REEL'); P('=' * 70)
for p in ['Ibu negara Malaysia ialah',
          'Perdana Menteri Malaysia berkata ekonomi negara',
          'DALAM MAHKAMAH RAYUAN MALAYSIA',
          'Resipi nasi lemak yang sedap:',
          'Kuala Lumpur adalah']:
    P(f'\n>>> {p}\n{gen(p)}')

# ---------- 2. INDUCTION-HEAD DEMO ----------
P('\n' + '=' * 70); P('2. INDUCTION-HEAD DEMO — can the base model learn a pattern mid-prompt?'); P('=' * 70)
for pat, expect in [
    ('abcde abcde abcd', 'e'),
    ('kucing anjing kuda kucing anjing kuda kucing anjing', ' kuda'),
    ('RM1 RM2 RM3 RM1 RM2 RM', '3'),
]:
    cont = gen(pat, n=12, temp=0.1, rep=1.0)
    P(f'\nprompt: {pat!r}\ncontinuation: {cont!r}   (looking for {expect!r})')

# ---------- 3. FORMAT ILLUSION ----------
P('\n' + '=' * 70); P('3. FORMAT ILLUSION — same fact, three formats'); P('=' * 70)
fmts = [
    ('cloze',   'Ibu negara Malaysia ialah'),
    ('mcq',     'Ibu negara Malaysia ialah: A) Jakarta B) Kuala Lumpur C) Manila D) Bangkok. Jawapan:'),
    ('reversed','Ibu negara bagi Jakarta ialah Indonesia. Ibu negara bagi Manila ialah Filipina. Ibu negara bagi Kuala Lumpur ialah'),
    ('cloze2',  'Bahasa kebangsaan Malaysia ialah'),
]
for name, p in fmts:
    P(f'\n[{name}] {p}\n-> {gen(p, n=12, temp=0.1, rep=1.0)!r}')

# ---------- 4. HOLDOUT LOSS + BPB (the bar: v1 = 2.7709) ----------
P('\n' + '=' * 70); P('4. HOLDOUT EVAL — nats/token + BPB on ms_holdout_2k (never trained on)'); P('=' * 70)
from dataset.packed_dataset import PackedPretrainDataset, packed_collate
ds = PackedPretrainDataset(f'{R}/dataset/ms_holdout_2k.jsonl', tok, max_length=340)
tot_loss, tot_tok = 0.0, 0
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    for i in range(0, len(ds), 16):
        batch = [ds[j] for j in range(i, min(i + 16, len(ds)))]
        ii, ll, pos, mask = packed_collate(batch)
        res = pmodel(ii.cuda(), labels=ll.cuda(), position_ids=pos.cuda(), attention_mask=mask.cuda())
        n = int((ll != -100).sum())
        tot_loss += res.loss.item() * n; tot_tok += n
L = tot_loss / tot_tok
P(f'holdout: {tot_tok:,} tokens | loss {L:.4f} nats/token | ppl {math.exp(L):.1f} | BPB {L/(3.5*math.log(2)):.3f}')
P(f'(v1 no-dropout bar: 2.7709 | ppl 16.0 | BPB 1.142; dropout=0.1 raises TRAIN loss by design, holdout decides)')

# ---------- 5. EMBEDDING TELESCOPE ----------
P('\n' + '=' * 70); P('5. EMBEDDING TELESCOPE — nearest neighbors in embedding space'); P('=' * 70)
import torch.nn.functional as F
E = model.model.embed_tokens.weight.detach().float()
norm = E / E.norm(dim=1, keepdim=True)
for w in ['Malaysia', 'mahkamah', 'nasi', 'Petronas', 'sekolah']:
    if w not in tok.get_vocab(): P(f'\n{w}: not in vocab'); continue
    idx = tok.get_vocab()[w]
    sims = norm @ norm[idx]
    top = sims.topk(6).indices.tolist()[1:]
    P(f'\n{w:10s} -> ' + ', '.join(repr(tok.decode([t])) for t in top))
out.close()
print('DONE -> logs/h1024_eval_v2.txt')
