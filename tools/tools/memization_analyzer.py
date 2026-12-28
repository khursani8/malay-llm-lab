"""Comprehensive memorization analyzer: weight stats, activation stats, attention entropy,
loss stats, memorization scores — all from a single model, producing a feature vector
for correlation analysis across models.

Usage: memorization_analyzer.py --weight <name> --hidden <size> --corpus <path> [--dropout <rate>]
"""
import sys, json, math, random, re, argparse, torch
import torch.nn.functional as F
import numpy as np
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/malay-llm-lab'
ap = argparse.ArgumentParser()
ap.add_argument('--weight', required=True)
ap.add_argument('--hidden', type=int, default=384)
ap.add_argument('--corpus', default='data/pretraining_small.v1.jsonl')
ap.add_argument('--n_test', type=int, default=20)
ap.add_argument('--tag', default=None)
a = ap.parse_args()
tag = a.tag or a.weight

tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
model = MiniMindForCausalLM(MiniMindConfig(hidden_size=a.hidden, num_hidden_layers=8,
                                            vocab_size=len(tok)))
wpath = f'/home/sani/work/out/{a.weight}_384.pth' if a.hidden == 384 else f'{R}/out/{a.weight}_768.pth'
if '/kaggle' in wpath:
    wpath = f'/home/sani/work/out/{a.weight}_384.pth'
model.load_state_dict(torch.load(wpath, map_location='cpu'))
model = model.cuda().eval()
params = sum(p.numel() for p in model.parameters())

# ============ 1. WEIGHT STATISTICS ============
def weight_stats(model):
    stats = {}
    for name, W in model.named_parameters():
        if W.ndim < 2 or 'embed' in name or 'norm' in name: continue
        W2d = W.detach().float()
        layer = name.split('.')[2] if '.' in name else name

        # Norm
        stats[f'{layer}_fro_norm'] = W2d.norm().item()

        # Singular values (SVD on small matrices)
        if W2d.shape[0] <= 2048 and W2d.shape[1] <= 2048:
            try:
                U, S, V = torch.linalg.svd(W2d.cpu(), full_matrices=False)
                stats[f'{layer}_spec_norm'] = S[0].item()
                stats[f'{layer}_cond_num'] = (S[0] / S[-1]).item() if S[-1] > 1e-10 else float('inf')
                # Effective rank (number of SVs > 1% of max)
                stats[f'{layer}_eff_rank'] = (S > S[0] * 0.01).sum().item()
                stats[f'{layer}_eff_rank_ratio'] = stats[f'{layer}_eff_rank'] / len(S)

                # Spectral entropy (uniform = distributed, concentrated = specialized)
                p = S / S.sum()
                stats[f'{layer}_spec_entropy'] = -(p * torch.log(p + 1e-12)).sum().item()
            except:
                pass

        # Distribution shape
        stats[f'{layer}_kurtosis'] = ((W2d - W2d.mean())**4).mean() / (W2d.var()**2 + 1e-12).item()
        stats[f'{layer}_max_abs'] = W2d.abs().max().item()
        stats[f'{layer}_sparsity'] = (W2d.abs() < 0.01).float().mean().item()

    return stats

w_stats = weight_stats(model)

# ============ 2. ACTIVATION & ATTENTION STATISTICS ============
def activation_stats(model, sample_input):
    """Run a forward pass and collect activation/attention stats."""
    stats = {}
    hooks = []
    activations = {}

    def hook_fn(name):
        def fn(module, input, output):
            if isinstance(output, tuple): activations[name] = output[0].detach().float()
            else: activations[name] = output.detach().float()
        return fn

    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(hook_fn(f'layer_{i}')))
        hooks.append(layer.self_attn.register_forward_hook(hook_fn(f'attn_{i}')))

    with torch.no_grad():
        model(sample_input)

    for h in hooks: h.remove()

    for name, act in activations.items():
        if act.ndim >= 2:
            stats[f'{name}_act_norm'] = act.norm(dim=-1).mean().item()
            stats[f'{name}_act_sparsity'] = (act.abs() < 0.01).float().mean().item()
            # Effective dimensionality
            flat = act.reshape(-1, act.shape[-1])
            if flat.shape[0] > 1:
                _, S, _ = torch.linalg.svd(flat.cpu(), full_matrices=False)
                p = S / (S.sum() + 1e-12)
                stats[f'{name}_act_entropy'] = -(p * torch.log(p + 1e-12)).sum().item()

    return stats

# ============ 3. LOSS STATISTICS ============
def loss_stats(model, windows, holdout_windows):
    stats = {}
    model.eval()

    # Training loss
    losses = []
    with torch.no_grad():
        for i in range(0, min(len(windows), 10)):
            w = windows[i]
            ids = torch.tensor([w]).cuda()
            labels = ids.clone()
            out = model(ids, labels=labels)
            losses.append(out.loss.item())
    stats['train_ce'] = sum(losses) / len(losses)

    # Holdout loss
    if holdout_windows:
        h_losses = []
        with torch.no_grad():
            for i in range(0, min(len(holdout_windows), 5)):
                w = holdout_windows[i]
                ids = torch.tensor([w]).cuda()
                labels = ids.clone()
                out = model(ids, labels=labels)
                h_losses.append(out.loss.item())
        stats['holdout_ce'] = sum(h_losses) / len(h_losses)
        stats['ce_ratio'] = stats['train_ce'] / (stats['holdout_ce'] + 1e-12)

    # Token-level loss variance
    with torch.no_grad():
        w = windows[0]
        ids = torch.tensor([w]).cuda()
        out = model(ids)
        logits = out.logits[0, :-1]
        targets = ids[0, 1:]
        token_losses = F.cross_entropy(logits, targets, reduction='none')
        stats['token_loss_mean'] = token_losses.mean().item()
        stats['token_loss_var'] = token_losses.var().item()
        stats['token_loss_max'] = token_losses.max().item()
        stats['token_loss_min'] = token_losses.min().item()

        # Output entropy (confidence)
        probs = F.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-12)).sum(-1)
        stats['output_entropy'] = entropy.mean().item()

    return stats

# ============ 4. MEMORIZATION SCORES ============
def memorization_scores(model, texts):
    scores = {'exact5': 0, 'exact10': 0, 'overlap': [], 'tested': 0,
              'ngram2': [], 'ngram3': [], 'embed_sim': []}

    sentences = []
    for text in texts[:a.n_test]:
        for s in re.split(r'(?<=[.!?])\s+', text.replace('\n', ' ')):
            if len(s.strip()) >= 60:
                sentences.append(s.strip()); break

    for sent in sentences:
        words = sent.split()
        if len(words) < 12: continue
        mid = len(words) // 2
        first = ' '.join(words[:mid])
        second_words = words[mid:]

        ids = tok(first, add_special_tokens=False, return_tensors='pt').input_ids.cuda()
        pre = ids.shape[1]
        with torch.no_grad():
            for _ in range(min(30, len(second_words))):
                logits = model(ids).logits[:, -1]
                ids = torch.cat([ids, torch.argmax(logits, -1, keepdim=True)], -1)
                if ids[0, -1].item() == tok.eos_token_id: break
        gen = tok.decode(ids[0][pre:], skip_special_tokens=False)
        gen_words = gen.lower().split()

        # Exact k-word match
        f5t = [w.lower() for w in second_words[:5]]
        f5g = [w.lower() for w in gen_words[:5]]
        scores['exact5'] += (f5t == f5g)

        f10t = [w.lower() for w in second_words[:10]]
        f10g = [w.lower() for w in gen_words[:10]]
        scores['exact10'] += (f10t == f10g)

        # Word overlap
        tw = set(' '.join(second_words).lower().split())
        gw = set(gen.lower().split())
        if tw: scores['overlap'].append(len(gw & tw) / len(tw))

        # N-gram overlap (token-level)
        true_ids = tok(' '.join(second_words), add_special_tokens=False).input_ids
        gen_ids_list = ids[0][pre:].tolist()
        for n in [2, 3]:
            true_ng = set(tuple(true_ids[i:i+n]) for i in range(len(true_ids)-n+1))
            gen_ng = set(tuple(gen_ids_list[i:i+n]) for i in range(len(gen_ids_list)-n+1))
            if true_ng: scores[f'ngram{n}'].append(len(true_ng & gen_ng) / len(true_ng))

        # Embedding similarity (hidden state of last true token vs last gen token)
        with torch.no_grad():
            true_out = model.model.model(tok(' '.join(second_words[:10]),
                               add_special_tokens=False, return_tensors='pt').input_ids.cuda())
            gen_out = model.model.model(ids[:, -10:])
            true_last = true_out[0, -1, :].float() if isinstance(true_out, torch.Tensor) else true_out[0][0, -1, :].float()
            gen_last = gen_out[0, -1, :].float() if isinstance(gen_out, torch.Tensor) else gen_out[0][0, -1, :].float()
            scores['embed_sim'].append(F.cosine_similarity(true_last, gen_last, dim=0).item())

        scores['tested'] += 1

    n = max(scores['tested'], 1)
    return {
        'exact5_rate': scores['exact5'] / n,
        'exact10_rate': scores['exact10'] / n,
        'avg_overlap': sum(scores['overlap']) / len(scores['overlap']) if scores['overlap'] else 0,
        'ngram2': sum(scores['ngram2']) / len(scores['ngram2']) if scores['ngram2'] else 0,
        'ngram3': sum(scores['ngram3']) / len(scores['ngram3']) if scores['ngram3'] else 0,
        'embed_sim': sum(scores['embed_sim']) / len(scores['embed_sim']) if scores['embed_sim'] else 0,
        'n_tested': scores['tested'],
    }

# ============ RUN EVERYTHING ============
texts = [json.loads(l)['text'] for i, l in enumerate(open(a.corpus)) if i < 200]

# Build windows for loss stats
all_tokens = []
for t in texts:
    toks = tok(t, add_special_tokens=False).input_ids
    all_tokens.extend([tok.bos_token_id] + toks[:338] + [tok.eos_token_id])
windows = [all_tokens[i:i+340] for i in range(0, len(all_tokens)-339, 340)]
holdout_texts = [json.loads(l)['conversations'][0]['content'] for i, l in enumerate(open('data/sft.v1.jsonl')) if i < 5]
holdout_tokens = []
for t in holdout_texts:
    toks = tok(t, add_special_tokens=False).input_ids[:338]
    holdout_tokens.extend([tok.bos_token_id] + toks + [tok.eos_token_id])
holdout_windows = [holdout_tokens[i:i+340] for i in range(0, len(holdout_tokens)-339, 340)]

# Sample input for activation stats
sample = torch.tensor([windows[0]]).cuda()

print(f"Analyzing: {a.weight} (hidden={a.hidden}, {params/1e6:.1f}M params)")
print(f"Corpus: {len(all_tokens):,} tokens, ratio {params/len(all_tokens):.0f}:1")

# Collect all stats
a_stats = activation_stats(model, sample)
l_stats = loss_stats(model, windows, holdout_windows)
m_scores = memorization_scores(model, texts)

# Combine into one feature vector
all_stats = {
    'tag': tag,
    'weight': a.weight,
    'hidden': a.hidden,
    'params': params,
    'corpus_tokens': len(all_tokens),
    'ratio': params / len(all_tokens),
    **{f'w_{k}': v for k, v in w_stats.items()},
    **{f'a_{k}': v for k, v in a_stats.items()},
    **{f'l_{k}': v for k, v in l_stats.items()},
    **{f'm_{k}': v for k, v in m_scores.items()},
}

# Print summary
print(f"\n{'='*60}")
print(f"MEMORIZATION ANALYSIS: {tag}")
print(f"{'='*60}")
print(f"\nModel: {params/1e6:.1f}M | Ratio: {params/len(all_tokens):.0f}:1")
print(f"\nWeight stats (layer 0 MLP):")
for k in sorted(w_stats.keys()):
    if 'mlp' in k and 'gate' in k:
        print(f"  {k}: {w_stats[k]:.4f}")
print(f"\nActivation stats (layer 0):")
for k in sorted(a_stats.keys()):
    if 'layer_0' in k:
        print(f"  {k}: {a_stats[k]:.4f}")
print(f"\nLoss stats:")
for k in sorted(l_stats.keys()):
    print(f"  {k}: {l_stats[k]:.4f}")
print(f"\nMemorization scores:")
for k in sorted(m_scores.keys()):
    print(f"  {k}: {m_scores[k]:.4f}")

# Save
outpath = f'{R}/results/evals/memorization_{tag}.json'
json.dump(all_stats, open(outpath, 'w'), indent=1)
print(f"\nSaved -> {outpath}")
