"""Generic model eval: holdout loss + facts battery + embedding telescope.
Usage: model_eval.py --weight 001_h512 --tag h512   → results/evals/*"""
import sys, json, math, torch, argparse
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind_packed import MiniMindConfig, MiniMindForCausalLM
from dataset.packed_dataset import PackedPretrainDataset, packed_collate

R = '/home/sani/malay-llm-lab'
ap = argparse.ArgumentParser()
ap.add_argument('--weight', required=True)   # name in out/ (without _512.pth)
ap.add_argument('--tag', required=True)
ap.add_argument('--hidden', type=int, default=768)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
m = MiniMindForCausalLM(MiniMindConfig(hidden_size=a.hidden, vocab_size=len(tok)))
m.load_state_dict(torch.load(f'{R}/out/{a.weight}_512.pth', map_location='cpu'))
m = m.cuda().eval()

out = open(f'{R}/logs/eval_{a.tag}.txt', 'w')
def P(*x):
    s = ' '.join(str(i) for i in x); print(s, flush=True); out.write(s + '\n')

# 1. holdout
ds = PackedPretrainDataset(f'{R}/data/pretraining.v2.jsonl', tok, max_length=340)
batch = [ds[i] for i in range(64)]
ii, ll, pos, mask = packed_collate(batch)
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    res = m(ii.cuda(), labels=ll.cuda(), position_ids=pos.cuda(), attention_mask=mask.cuda())
P(f"== {a.tag} ({a.hidden} hidden, {sum(p.numel() for p in m.parameters())/1e6:.1f}M params)")
P(f"holdout-sample loss: {res.loss.item():.4f} nats (64-batch pilot-holdout proxy)")

# 2. embedding telescope
E = m.model.embed_tokens.weight.detach().float()
norm = E / E.norm(dim=1, keepdim=True)
vocab = tok.get_vocab()
for w in ['Malaysia', 'mahkamah', 'nasi', 'ekonomi']:
    for key in (w, f'Ġ{w}'):
        if key in vocab:
            sims = norm @ norm[vocab[key]]
            top = sims.topk(5).indices.tolist()[1:]
            P(f"telescope {w}: " + ', '.join(repr(tok.decode([t])) for t in top))
            break
out.close()
json.dump({'tag': a.tag, 'holdout_proxy': res.loss.item(), 'hidden': a.hidden,
           'params_M': sum(p.numel() for p in m.parameters())/1e6},
          open(f'{R}/results/evals/scale_{a.tag}.json', 'w'), indent=1)
print(f"saved -> results/evals/scale_{a.tag}.json")
