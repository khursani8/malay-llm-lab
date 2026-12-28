"""Architecture shape vs memorization: fix params ~constant, vary (hidden_dim, num_layers).
Tests whether the scaling law depends on WHERE the capacity lives (wide vs deep)."""
import sys, json, random, re, time, math, torch
import torch.nn.functional as F
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/malay-llm-lab'
W = '/home/sani/work/out'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')

# ============ FIXED CORPUS (same as previous experiment) ============
N_DOCS = 50
texts = [json.loads(l)['text'] for i, l in enumerate(open('data/pretraining_small.v1.jsonl')) if i < N_DOCS]
all_tokens = []
for t in texts:
    toks = tok(t, add_special_tokens=False).input_ids
    all_tokens.extend([tok.bos_token_id] + toks[:338] + [tok.eos_token_id])
windows = [all_tokens[i:i+340] for i in range(0, len(all_tokens)-339, 340)]
corpus_tokens = len(all_tokens)

# Test facts
facts = []
for text in texts[:20]:
    for s in re.split(r'(?<=[.!?])\s+', text.replace('\n',' ')):
        m = re.search(r'\b(1[89]\d\d|20[01]\d)\b', s)
        if m and len(s.strip()) >= 60:
            year = m.group(1)
            prefix = s[:m.start()].strip()
            if len(prefix) >= 30:
                facts.append({'year': year, 'prefix': prefix, 'sentence': s.strip()})
random.seed(42); random.shuffle(facts)
test_facts = facts[:20]

# ============ FIND (hidden, layers) COMBOS WITH ~SAME PARAMS ============
def count_params(hidden, layers):
    config = MiniMindConfig(hidden_size=hidden, num_hidden_layers=layers, vocab_size=len(tok))
    model = MiniMindForCausalLM(config)
    return sum(p.numel() for p in model.parameters())
    del model

# Target: ~65M params
TARGET = 65e6
SHAPES = []

# Standard shape
for hidden in [768, 640, 576, 512, 448, 384, 320, 256]:
    # Find layer count closest to target
    best_layers, best_diff = None, float('inf')
    for layers in range(2, 80):
        p = count_params(hidden, layers)
        diff = abs(p - TARGET)
        if diff < best_diff:
            best_layers, best_diff = layers, diff
    actual_params = count_params(hidden, best_layers)
    SHAPES.append((hidden, best_layers, actual_params))
    print(f"  hidden={hidden:4d}, layers={best_layers:2d} → {actual_params/1e6:.1f}M params")

print(f"\nCorpus: {corpus_tokens:,} tokens")
for h, l, p in SHAPES:
    print(f"  {h}×{l}: ratio {p/corpus_tokens:.0f}:1, aspect {h/l:.1f}")

# ============ TRAIN + TEST EACH SHAPE ============
def train_and_test(hidden, layers, label):
    random.seed(42); torch.manual_seed(42)
    config = MiniMindConfig(hidden_size=hidden, num_hidden_layers=layers, vocab_size=len(tok), dropout=0.0)
    model = MiniMindForCausalLM(config).cuda()
    params = sum(p.numel() for p in model.parameters())
    ratio = params / corpus_tokens

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    t0 = time.time()

    for epoch in range(100):
        model.train(); random.shuffle(windows)
        for i in range(0, len(windows), 16):
            batch = windows[i:i+16]
            ml = max(len(w) for w in batch)
            ids = torch.zeros(len(batch), ml, dtype=torch.long).cuda()
            labels = torch.full((len(batch), ml), -100, dtype=torch.long).cuda()
            for j, w in enumerate(batch):
                ids[j,:len(w)] = torch.tensor(w); labels[j,:len(w)] = torch.tensor(w)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(ids, labels=labels)
            out.loss.backward(); optimizer.step(); optimizer.zero_grad()

    # Memorization test
    model.eval()
    mem_exact = 0; overlaps = []
    for f in test_facts:
        ids = tok(f['prefix'], add_special_tokens=False, return_tensors='pt').input_ids.cuda()
        pre = ids.shape[1]
        with torch.no_grad():
            for _ in range(8):
                logits = model(ids).logits[:, -1]
                ids = torch.cat([ids, torch.argmax(logits, -1, keepdim=True)], -1)
                if ids[0,-1].item() == tok.eos_token_id: break
        gen = tok.decode(ids[0][pre:], skip_special_tokens=False)
        mem_exact += f['year'] in gen[:25]
        tw = set(f['sentence'].lower().split()); gw = set(gen.lower().split())
        if tw: overlaps.append(len(gw&tw)/len(tw))

    # Weight stats
    w_norm = model.model.layers[0].mlp.gate_proj.weight.detach().norm().item()

    # Verbatim memorization (first-5-word check)
    exact5 = 0; tested = 0
    for text in texts[:15]:
        for s in re.split(r'(?<=[.!?])\s+', text.replace('\n',' ')):
            if len(s.strip()) < 60: continue
            words = s.strip().split()
            if len(words) < 12: continue
            mid = len(words)//2
            first = ' '.join(words[:mid]); second_w = words[mid:]
            ids = tok(first, add_special_tokens=False, return_tensors='pt').input_ids.cuda()
            pre = ids.shape[1]
            with torch.no_grad():
                for _ in range(min(20, len(second_w))):
                    logits = model(ids).logits[:, -1]
                    ids = torch.cat([ids, torch.argmax(logits, -1, keepdim=True)], -1)
                    if ids[0,-1].item() == tok.eos_token_id: break
            gen = tok.decode(ids[0][pre:], skip_special_tokens=False)
            gen_w = gen.lower().split()
            f5t = [w.lower() for w in second_w[:5]]; f5g = [w.lower() for w in gen_w[:5]]
            exact5 += (f5t == f5g); tested += 1
            break

    del model; torch.cuda.empty_cache()

    return {
        'label': label, 'hidden': hidden, 'layers': layers,
        'params': params, 'ratio': ratio,
        'aspect': hidden / layers,
        'mem_exact': mem_exact, 'mem_exact_rate': mem_exact/len(test_facts),
        'mem_overlap': sum(overlaps)/len(overlaps) if overlaps else 0,
        'exact5_rate': exact5/max(tested,1),
        'w_norm': w_norm,
        'final_loss': out.loss.item(),
        'time': time.time()-t0,
    }

# ============ RUN ============
print(f"\n{'='*60}")
print(f"ARCHITECTURE SHAPE vs MEMORIZATION")
print(f"{'='*60}\n")

results = []
for hidden, layers, params in SHAPES:
    label = f"h{hidden}_L{layers}"
    print(f"Training {label} ({params/1e6:.1f}M, aspect={hidden/layers:.1f})...", flush=True)
    r = train_and_test(hidden, layers, label)
    results.append(r)
    print(f"  mem_exact={r['mem_exact_rate']:.1%} overlap={r['mem_overlap']:.1%} "
          f"exact5={r['exact5_rate']:.1%} ({r['time']:.0f}s)\n", flush=True)

# ============ ANALYSIS + PLOT ============
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

json.dump(results, open(f'{R}/results/evals/shape_vs_memorization.json', 'w'), indent=1)

# Figure: shape vs memorization
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Architecture Shape vs Memorization (Matched Parameter Count)',
             fontsize=14, fontweight='bold')

hiddens = [r['hidden'] for r in results]
layers = [r['layers'] for r in results]
params_m = [r['params']/1e6 for r in results]
mem_scores = [r['mem_exact_rate'] for r in results]
overlap_scores = [r['mem_overlap'] for r in results]
exact5_scores = [r['exact5_rate'] for r in results]
aspects = [r['aspect'] for r in results]

# Panel A: memorization vs hidden dim (wider → more?)
ax = axes[0]
scatter = ax.scatter(hiddens, mem_scores, c=params_m, s=120, cmap='viridis',
                     edgecolors='white', linewidth=2, zorder=5)
ax.set_xlabel('Hidden Dimension (wider →)', fontsize=11)
ax.set_ylabel('Exact Year Retrieval', fontsize=11)
ax.set_title('A. Memorization vs Width', fontsize=12, fontweight='bold')
plt.colorbar(scatter, ax=ax, label='Params (M)', shrink=0.8)
ax.grid(True, alpha=0.2)

# Panel B: memorization vs layers (deeper → more?)
ax = axes[1]
scatter = ax.scatter(layers, mem_scores, c=params_m, s=120, cmap='viridis',
                     edgecolors='white', linewidth=2, zorder=5)
ax.set_xlabel('Number of Layers (deeper →)', fontsize=11)
ax.set_ylabel('Exact Year Retrieval', fontsize=11)
ax.set_title('B. Memorization vs Depth', fontsize=12, fontweight='bold')
plt.colorbar(scatter, ax=ax, label='Params (M)', shrink=0.8)
ax.grid(True, alpha=0.2)

# Panel C: memorization vs aspect ratio (hidden/layers)
ax = axes[2]
colors = ['#FF5722' if a > 20 else '#2196F3' if a > 5 else '#4CAF50' for a in aspects]
ax.scatter(aspects, mem_scores, c=colors, s=120, edgecolors='white', linewidth=2, zorder=5)
ax.set_xlabel('Aspect Ratio (hidden / layers)', fontsize=11)
ax.set_ylabel('Exact Year Retrieval', fontsize=11)
ax.set_title('C. Memorization vs Shape (wide vs deep)', fontsize=12, fontweight='bold')
ax.axvline(x=1, color='gray', linestyle='--', alpha=0.5, label='balanced')
ax.text(0.02, 0.98, '← deep    wide →', transform=ax.transAxes,
        fontsize=10, style='italic', va='top')
ax.legend()
ax.grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig(f'{R}/results/evals/shape_vs_memorization.png', dpi=200, bbox_inches='tight')
plt.savefig(f'{R}/blog/artifacts/shape_vs_memorization.png', dpi=200, bbox_inches='tight')
print(f"Figure saved -> results/evals/shape_vs_memorization.png + blog/artifacts/")

# Summary
print(f"\n{'='*60}")
print(f"RESULTS TABLE")
print(f"{'='*60}")
print(f"{'shape':12s} {'params':>8s} {'ratio':>8s} {'aspect':>7s} {'mem':>6s} {'ovl':>6s} {'ex5':>6s}")
print(f"{'-'*12} {'-'*8} {'-'*8} {'-'*7} {'-'*6} {'-'*6} {'-'*6}")
for r in sorted(results, key=lambda x: x['hidden']):
    print(f"h{r['hidden']}_L{r['layers']:<3d}   {r['params']/1e6:>6.1f}M {r['ratio']:>6.0f}:1 "
          f"{r['aspect']:>6.1f} {r['mem_exact_rate']:>5.1%} {r['mem_overlap']:>5.1%} "
          f"{r['exact5_rate']:>5.1%}")

# Correlations
print(f"\nCorrelations:")
for metric, vals in [('hidden_dim', hiddens), ('num_layers', layers),
                      ('aspect_ratio', aspects), ('params', params_m)]:
    if np.std(vals) > 0 and np.std(mem_scores) > 0:
        rho, p = spearmanr(vals, mem_scores)
        print(f"  {metric:15s} vs mem_exact: ρ={rho:+.3f} p={p:.3f}")
