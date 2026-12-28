"""Q33: robust re-scoring — mean/worst holdout ppl over 10 Gaussian
perturbations (sigma=0.01) per checkpoint. The user's objective: lowest val
loss THAT SURVIVES perturbation. Packed-model class for the 4D mask."""
import sys, json, torch
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind_packed import MiniMindConfig as PCfg, MiniMindForCausalLM as PMCausalLM
from dataset.packed_dataset import PackedPretrainDataset, packed_collate

R = '/home/sani/malay-llm-lab'
SIGMA, SEEDS = 0.01, 10
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
ds = PackedPretrainDataset(f'{R}/dataset/ms_holdout_2k.jsonl', tok, max_length=340)

@torch.no_grad()
def hp(m):
    tot, cnt = 0.0, 0
    for i in range(0, len(ds), 32):
        b = [ds[j] for j in range(i, min(i+32, len(ds)))]
        ii, ll, pos, mask = packed_collate(b)
        res = m(ii.cuda(), labels=ll.cuda(), position_ids=pos.cuda(), attention_mask=mask.cuda())
        n = int((ll != -100).sum()); tot += res.loss.item()*n; cnt += n
    return tot/cnt

def load(w):
    m = PMCausalLM(PCfg(vocab_size=len(tok)))
    m.load_state_dict(torch.load(f'{R}/out/{w}_768.pth', map_location='cpu'))
    return m.cuda().eval()

MODELS = [  # (label, weight, family)
    ('wd 0.0', 'q34_wd0', '330M'),
    ('wd 0.05', 'q34_wd05', '330M'),
    ('wd 0.1', 'q34_wd1', '330M'),
    ('dropout 0.1', 'q34_do1', '330M'),
    ('dropout 0.2', 'q34_do2', '330M'),
    ('MERGE q31const', 'q34_merge', '330M'),
    ('Muon 0.0052 cos', 'q30_muon4x', '330M'),
    ('Muon 0.0026 cos', 'q29_muon_hi', '330M'),
    ('AdamW 1e-3 cos', 'q29_adam_hi', '330M'),
    ('AdamW 5e-4 cos', 'q26_adamw', '330M'),
    ('Muon 0.0052 CONST', 'q32_muon_const', '330M'),
    ('AdamW 1e-3 CONST', 'q32_adam_const', '330M'),
    ('AdamW 5e-4 CONST', 'q31_const', '330M'),
    ('HBreal 3.8e-3', 'q30_hb4x', '330M'),
    ('v1 final (2.5B tok)', 'pretrain_ms_final', '2.5B-ref'),
    ('Path B dropout (2.5B)', 'malay_model', '2.5B-ref'),
]
rows = []
print(f'robust re-scoring: sigma={SIGMA} x {SEEDS} seeds\n| model | clean | mean-pert | worst | sharpness-tax |')
for label, w, fam in MODELS:
    try:
        m = load(w); clean = hp(m); del m; torch.cuda.empty_cache()
        ps = []
        for sd in range(SEEDS):
            m = load(w)
            g = torch.Generator().manual_seed(sd)
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(torch.randn(p.shape, generator=g).to(p.device) * SIGMA)
            ps.append(hp(m)); del m; torch.cuda.empty_cache()
        tax = sum(ps)/len(ps) - clean
        rows.append({'model': label, 'family': fam, 'clean': round(clean,4),
                     'mean_pert': round(sum(ps)/len(ps),4), 'worst': round(max(ps),4),
                     'tax': round(tax,4)})
        print(f"| {label} | {clean:.4f} | {sum(ps)/len(ps):.4f} | {max(ps):.4f} | +{tax:.4f} |", flush=True)
    except Exception as e:
        print(f'| {label} | FAIL {str(e)[:40]} |', flush=True)
rows.sort(key=lambda r: r['mean_pert'])
json.dump(rows, open(f'{R}/results/evals/robust_rescore_q34.json','w'), indent=1)
print('\nRANKING BY ROBUST OBJECTIVE (mean-pert, asc):')
for r in rows: print(f"  {r['mean_pert']:.4f}  {r['model']}")
print('saved -> results/evals/robust_rescore_q34.json')
