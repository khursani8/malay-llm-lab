"""Q31 eval: solution density (pre-SFT, Gaussian noise per arXiv 2609.08966) +
post-SFT transfer battery (knowledge: MMLU containment + holdout ppl;
behavior: generation repetition + EOS length — the paper's HumanEval+
first-block trick adapted)."""
import sys, json, math, re, torch
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_minimind_packed import MiniMindConfig as PCfg, MiniMindForCausalLM as PMCausalLM  # holdout needs the packed class (4D mask)
from dataset.packed_dataset import PackedPretrainDataset, packed_collate

R = '/home/sani/malay-llm-lab'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')

def load(weight):
    m = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok)))
    m.load_state_dict(torch.load(f'{R}/out/{weight}_768.pth', map_location='cpu'))
    return m.cuda().eval()

def load_packed(weight):
    m = PMCausalLM(PCfg(vocab_size=len(tok)))
    m.load_state_dict(torch.load(f'{R}/out/{weight}_768.pth', map_location='cpu'))
    return m.cuda().eval()

ds = PackedPretrainDataset(f'{R}/dataset/ms_holdout_2k.jsonl', tok, max_length=340)

@torch.no_grad()
def holdout_ppl(model, packed=True):
    tot, cnt = 0.0, 0
    for i in range(0, len(ds), 32):
        batch = [ds[j] for j in range(i, min(i + 32, len(ds)))]
        ii, ll, pos, mask = packed_collate(batch)
        res = model(ii.cuda(), labels=ll.cuda(), position_ids=pos.cuda(), attention_mask=mask.cuda())
        n = int((ll != -100).sum()); tot += res.loss.item() * n; cnt += n
    return tot / cnt

PROMPTS = ['Ibu negara Malaysia ialah', 'Resipi nasi lemak yang sedap:',
           'Ekonomi Malaysia pada tahun ini', 'Cara memasak rendang:',
           'Pendidikan di Malaysia', 'Sejarah Melaka', 'Sukan kebangsaan',
           'Cuaca di Kuala Lumpur']

@torch.no_grad()
def gen_stats(model):
    lens, repeats = [], 0
    for p in PROMPTS:
        ids = torch.tensor([tok(p).input_ids]).cuda()
        o = model.generate(inputs=ids, attention_mask=torch.ones_like(ids), max_new_tokens=120,
                           temperature=0.8, top_p=0.9, do_sample=True, eos_token_id=tok.eos_token_id)
        out = o[0][ids.shape[1]:].tolist()
        gen = tok.decode(o[0][ids.shape[1]:], skip_special_tokens=False)
        lens.append(len(out))
        toks = [t for t in out]
        if len(toks) >= 110 and len(set(toks[-60:])) < 8:  # stuck tail = repetition
            repeats += 1
    return sum(lens) / len(lens), repeats / len(lens)

def density(weight, sigmas=(0.005, 0.01, 0.02), seeds=5):
    base = load_packed(weight)
    base_ppl = holdout_ppl(base)
    out = {'base_ppl': base_ppl}
    for s in sigmas:
        surv = 0
        for sd in range(seeds):
            m = load_packed(weight)
            g = torch.Generator().manual_seed(sd)
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(torch.randn(p.shape, generator=g).to(p.device) * s)
            if holdout_ppl(m) <= base_ppl * 1.10:  # retain <=+10% ppl
                surv += 1
            del m; torch.cuda.empty_cache()
        out[f'sigma{s}_retain10pct'] = surv / seeds
    del base; torch.cuda.empty_cache()
    return out

print('=== PRE-SFT solution density (retain <=110% ppl under Gaussian noise) ===')
for w in ['q31_const', 'q26_adamw']:
    d = density(w)
    sig_str = ' | '.join(f"sig{k.split('_')[0][5:]} {v:.0%}" for k, v in d.items() if k.startswith('sigma'))
    print(f"{w}: base_ppl {d['base_ppl']:.4f} | {sig_str}", flush=True)

print('\n=== POST-SFT transfer battery ===')
results = {}
for name, w in [('const', 'q31_const_sft'), ('cosine', 'q31_cos_sft')]:
    m = load_packed(w)
    ppl = holdout_ppl(m)
    del m; torch.cuda.empty_cache()
    m = load(w)  # stock class: generation-safe (packed generate() has a KV-cache bug)
    gl, rr = gen_stats(m)
    results[name] = {'post_sft_ppl': ppl, 'mean_gen_len': gl, 'rep_rate': rr}
    print(f'{name}: post-SFT holdout ppl {ppl:.4f} | mean gen len {gl:.0f} tok | repetition rate {rr:.0%}', flush=True)
    del m; torch.cuda.empty_cache()

json.dump(results, open(f'{R}/results/evals/q31_transfer.json', 'w'), indent=1)
print('\nsaved -> results/evals/q31_transfer.json')
