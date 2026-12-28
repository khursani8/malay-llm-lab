"""Q23: post-hoc context extension on the v1 final checkpoint, using the
model's NATIVE YaRN (precompute_freqs_cis rope_scaling path). Modes: none
(pure extrapolation), yarn@8x, yarn@24x. Lengths [340..8160], avg NLL on
held-out long text. Buffers reassigned the same way the model's own forward
does it (plain assignment, line-224 idiom)."""
import sys, json, math, itertools, torch
sys.path.insert(0, '/home/sani/work/minimind')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindForCausalLM, MiniMindConfig, precompute_freqs_cis

R = '/home/sani/work/minimind'
MAXLEN = 8200
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok)))
model.load_state_dict(torch.load(f'{R}/out/pretrain_ms_final_768.pth', map_location='cpu'))
model = model.cuda().eval()

texts = []
with open(f'{R}/dataset/ms_holdout_2k.jsonl') as f:
    for line in itertools.islice(f, 400):
        texts.append(json.loads(line).get('text', ''))
ids = tok('\n\n'.join(texts), return_tensors='pt').input_ids[0]
print(f'holdout tokens: {len(ids):,}', flush=True)

def set_mode(mode):
    scaling = None
    if mode.startswith('yarn'):
        factor = int(mode.split('@')[1])
        scaling = {'original_max_position_embeddings': 340, 'factor': factor,
                   'beta_fast': 32.0, 'beta_slow': 1.0, 'attention_factor': 1.0}
    cos, sin = precompute_freqs_cis(dim=model.config.head_dim, end=MAXLEN,
                                     rope_base=model.config.rope_theta, rope_scaling=scaling)
    # buffers live on the inner MiniMindModel (registered, non-persistent);
    # assigning on the CausalLM wrapper is a silent no-op — caught 2026-12-06
    model.model.freqs_cos, model.model.freqs_sin = cos.cuda(), sin.cuda()
    assert model.model.freqs_cos.shape[0] == MAXLEN and not torch.allclose(
        model.model.freqs_cos[0], model.model.freqs_cos[1]), 'buffer assignment no-op'

@torch.no_grad()
def nll(n, stride=512):
    tot, cnt = 0.0, 0
    for start in range(0, min(len(ids) - n - 1, 4 * n), stride):
        x = ids[start:start + n + 1].cuda()
        logits = model(x.unsqueeze(0)).logits[0, :-1]
        tot += torch.nn.functional.cross_entropy(logits.float(), x[1:], reduction='sum').item()
        cnt += n
    return tot / cnt

results = {}
for mode in ['none', 'yarn@8', 'yarn@24']:
    set_mode(mode)
    for length in [340, 512, 1024, 2048, 4096, 8160]:
        v = nll(length)
        results[f'{mode}_{length}'] = v
        print(f'{mode:8s} len {length:5d} | nll {v:.4f} | ppl {math.exp(v):.1f}', flush=True)

json.dump(results, open(f'{R}/results/evals/yarn_curve.json', 'w'), indent=1)
print('saved -> results/evals/yarn_curve.json')
