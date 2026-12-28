"""2D architecture-memorization interaction: full (hidden_dim × num_layers) grid.
Reveals the functional form: separable vs interactive, phase boundaries, isophotes."""
import sys, json, random, re, time, math, torch
import torch.nn.functional as F
import numpy as np
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/malay-llm-lab'
W = '/home/sani/work/out'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')

# ============ FIXED CORPUS ============
N_DOCS = 50
texts = [json.loads(l)['text'] for i, l in enumerate(open('data/pretraining_small.v1.jsonl')) if i < N_DOCS]
all_tokens = []
for t in texts:
    toks = tok(t, add_special_tokens=False).input_ids
    all_tokens.extend([tok.bos_token_id] + toks[:338] + [tok.eos_token_id])
windows = [all_tokens[i:i+340] for i in range(0, len(all_tokens)-339, 340)]
corpus_tokens = len(all_tokens)

# Test facts (same for all)
facts = []
for text in texts[:20]:
    for s in re.split(r'(?<=[.!?])\s+', text.replace('\n',' ')):
        m = re.search(r'\b(1[89]\d\d|20[01]\d)\b', s)
        if m and len(s.strip()) >= 60:
            facts.append({'year': m.group(1), 'prefix': s[:m.start()].strip()})
random.seed(42); random.shuffle(facts)
test_facts = facts[:15]

# ============ 2D GRID ============
# Vary hidden_dim AND num_layers independently
HIDDENS = [192, 256, 320, 384, 448, 512, 640, 768]
LAYERS  = [4, 8, 16, 24, 48]

def train_and_test(hidden, layers):
    """Quick train + memorization test."""
    random.seed(42); torch.manual_seed(42)
    config = MiniMindConfig(hidden_size=hidden, num_hidden_layers=layers, vocab_size=len(tok), dropout=0.0)
    model = MiniMindForCausalLM(config).cuda()
    params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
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
    mem = 0; overlaps = []
    for f in test_facts:
        ids = tok(f['prefix'], add_special_tokens=False, return_tensors='pt').input_ids.cuda()
        pre = ids.shape[1]
        with torch.no_grad():
            for _ in range(8):
                logits = model(ids).logits[:, -1]
                ids = torch.cat([ids, torch.argmax(logits, -1, keepdim=True)], -1)
                if ids[0,-1].item() == tok.eos_token_id: break
        gen = tok.decode(ids[0][pre:], skip_special_tokens=False)
        mem += f['year'] in gen[:25]
        # Word overlap on full sentence
        f_full = facts_facts_map.get(f['prefix'][-30:], f)
        if 'sentence' in f:
            tw = set(f['sentence'].lower().split()); gw = set(gen.lower().split())
            if tw: overlaps.append(len(gw&tw)/len(tw))

    del model; torch.cuda.empty_cache()
    return {
        'hidden': hidden, 'layers': layers, 'params': params,
        'ratio': params/corpus_tokens, 'mem_exact_rate': mem/len(test_facts),
        'mem_overlap': sum(overlaps)/len(overlaps) if overlaps else 0,
        'final_loss': out.loss.item(),
    }

# Build fact map for overlap scoring
facts_full = []
for text in texts[:20]:
    for s in re.split(r'(?<=[.!?])\s+', text.replace('\n',' ')):
        m = re.search(r'\b(1[89]\d\d|20[01]\d)\b', s)
        if m and len(s.strip()) >= 60:
            facts_full.append({'year': m.group(1), 'prefix': s[:m.start()].strip(), 'sentence': s.strip()})
facts_facts_map = {f['prefix'][-30:]: f for f in facts_full}
# Also update test_facts to include sentences
for f in test_facts:
    match = facts_facts_map.get(f['prefix'][-30:])
    if match: f['sentence'] = match['sentence']

# ============ RUN GRID ============
# Skip very large param combos (>200M)
MAX_PARAMS = 200e6
combos = [(h, l) for h in HIDDENS for l in LAYERS]
valid = []
for h, l in combos:
    config = MiniMindConfig(hidden_size=h, num_hidden_layers=l, vocab_size=len(tok))
    m = MiniMindForCausalLM(config)
    p = sum(q.numel() for q in m.parameters())
    del m
    if p <= MAX_PARAMS:
        valid.append((h, l, p))

print(f"Grid: {len(valid)}/{len(combos)} valid combos (params ≤ {MAX_PARAMS/1e6:.0f}M)")
print(f"Estimated time: {len(valid) * 2:.0f} min\n")

results = []
t0 = time.time()
for i, (h, l, p) in enumerate(valid):
    print(f"[{i+1}/{len(valid)}] h{h}_L{l} ({p/1e6:.1f}M)...", end='', flush=True)
    r = train_and_test(h, l)
    results.append(r)
    print(f" mem={r['mem_exact_rate']:.1%} ({time.time()-t0:.0f}s)", flush=True)

json.dump(results, open(f'{R}/results/evals/shape_2d_grid.json', 'w'), indent=1)

# ============ ANALYSIS + PLOTS ============
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

# Create the grid matrix
hidden_unique = sorted(set(r['hidden'] for r in results))
layers_unique = sorted(set(r['layers'] for r in results))
grid_mem = np.full((len(hidden_unique), len(layers_unique)), np.nan)
grid_params = np.full_like(grid_mem, np.nan)

for r in results:
    hi = hidden_unique.index(r['hidden'])
    li = layers_unique.index(r['layers'])
    grid_mem[hi, li] = r['mem_exact_rate']
    grid_params[hi, li] = r['params'] / 1e6

# ============ FIGURE 1: The 2D heatmap ============
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Architecture Shape ↔ Memorization: The 2D Interaction Map',
             fontsize=14, fontweight='bold')

# Panel A: Heatmap of memorization
ax = axes[0]
# Custom colormap: dark blue (0%) → white → dark red (high)
from matplotlib.colors import TwoSlopeNorm
cmap = plt.cm.RdYlBu_r
pass
norm = TwoSlopeNorm(vcenter=0.15)

im = ax.imshow(grid_mem, cmap='RdYlBu_r', aspect='auto', origin='lower')
ax.set_xticks(range(len(layers_unique)))
ax.set_xticklabels([f'{l}' for l in layers_unique])
ax.set_yticks(range(len(hidden_unique)))
ax.set_yticklabels([f'{h}' for h in hidden_unique])
ax.set_xlabel('Number of Layers (depth →)', fontsize=11)
ax.set_ylabel('Hidden Dimension (width →)', fontsize=11)
ax.set_title('A. Memorization Heatmap', fontsize=12, fontweight='bold')
plt.colorbar(im, ax=ax, label='Exact Retrieval Rate', shrink=0.8)

# Add value annotations
for i in range(len(hidden_unique)):
    for j in range(len(layers_unique)):
        if not np.isnan(grid_mem[i, j]):
            color = 'white' if grid_mem[i,j] > 0.3 else 'black'
            ax.text(j, i, f'{grid_mem[i,j]:.0%}', ha='center', va='center',
                    fontsize=8, color=color, fontweight='bold')

# Panel B: Param count map (shows what's feasible)
ax = axes[1]
im2 = ax.imshow(grid_params, cmap='viridis', aspect='auto', origin='lower')
ax.set_xticks(range(len(layers_unique)))
ax.set_xticklabels([f'{l}' for l in layers_unique])
ax.set_yticks(range(len(hidden_unique)))
ax.set_yticklabels([f'{h}' for h in hidden_unique])
ax.set_xlabel('Number of Layers', fontsize=11)
ax.set_ylabel('Hidden Dimension', fontsize=11)
ax.set_title('B. Parameter Count (M)', fontsize=12, fontweight='bold')
plt.colorbar(im2, ax=ax, label='Params (M)', shrink=0.8)

# Add matched-params contour
for target in [20, 40, 65, 100]:
    ax.contour(grid_params, levels=[target], colors=['white'], linewidths=1.5, alpha=0.7)
    ax.text(0.02, 0.95, f'White lines: {20}M, {40}M, {65}M, {100}M',
            transform=ax.transAxes, fontsize=8, color='white', va='top')

# Panel C: Marginal effects (1D slices)
ax = axes[2]
# Width effect at each depth
colors = plt.cm.viridis(np.linspace(0, 1, len(layers_unique)))
for li, l in enumerate(layers_unique):
    mems = [grid_mem[hi, li] for hi in range(len(hidden_unique))]
    hiddens = hidden_unique
    valid_pts = [(h, m) for h, m in zip(hiddens, mems) if not np.isnan(m)]
    if valid_pts:
        ax.plot([p[0] for p in valid_pts], [p[1] for p in valid_pts],
                'o-', color=colors[li], label=f'{l} layers', markersize=6, linewidth=2)

ax.set_xlabel('Hidden Dimension', fontsize=11)
ax.set_ylabel('Exact Retrieval Rate', fontsize=11)
ax.set_title('C. Width Effect at Each Depth', fontsize=12, fontweight='bold')
ax.legend(fontsize=8, title='Depth')
ax.grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig(f'{R}/results/evals/shape_2d_heatmap.png', dpi=200, bbox_inches='tight')
plt.savefig(f'{R}/blog/artifacts/shape_2d_heatmap.png', dpi=200, bbox_inches='tight')
print(f"\nFigure saved -> shape_2d_heatmap.png")

# ============ FIGURE 2: Interaction analysis ============
fig2, axes2 = plt.subplots(1, 3, figsize=(16, 5))
fig2.suptitle('Width × Depth Interaction Analysis', fontsize=14, fontweight='bold')

# Panel D: Is memorization separable? (mem_w × mem_d model)
ax = axes2[0]
# At each depth, compute the width effect (slope of mem vs hidden)
width_effects = {}
for li, l in enumerate(layers_unique):
    mems = [grid_mem[hi, li] for hi in range(len(hidden_unique))]
    if len([m for m in mems if not np.isnan(m)]) >= 3:
        hiddens_v = [hidden_unique[hi] for hi in range(len(hidden_unique)) if not np.isnan(mems[hi])]
        mems_v = [m for m in mems if not np.isnan(m)]
        # Simple slope
        slope = (mems_v[-1] - mems_v[0]) / (hiddens_v[-1] - hiddens_v[0]) if hiddens_v[-1] != hiddens_v[0] else 0
        width_effects[l] = slope

layers_eff = sorted(width_effects.keys())
slopes = [width_effects[l] for l in layers_eff]
ax.bar(range(len(layers_eff)), slopes, color=['#FF5722' if s > 0 else '#2196F3' for s in slopes])
ax.set_xticks(range(len(layers_eff)))
ax.set_xticklabels([f'{l}L' for l in layers_eff])
ax.set_ylabel('Width Effect Slope (mem / hidden_dim)', fontsize=10)
ax.set_title('D. Is Width Effect Consistent Across Depths?', fontsize=11, fontweight='bold')
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax.grid(True, alpha=0.2)
ax.text(0.02, 0.98, 'Flat bars = separable\nVarying bars = interactive',
        transform=ax.transAxes, fontsize=9, va='top', style='italic')

# Panel E: Phase boundary (where does memorization switch on?)
ax = axes2[1]
# For each layer count, find the minimum hidden_dim that gives >0 memorization
thresholds = []
for li, l in enumerate(layers_unique):
    for hi in range(len(hidden_unique)):
        if not np.isnan(grid_mem[hi, li]) and grid_mem[hi, li] > 0.05:
            thresholds.append((l, hidden_unique[hi]))
            break

if thresholds:
    t_layers = [t[0] for t in thresholds]
    t_hiddens = [t[1] for t in thresholds]
    ax.scatter(t_layers, t_hiddens, c='#FF5722', s=100, zorder=5, edgecolors='white', linewidth=2)
    if len(thresholds) >= 2:
        ax.plot(t_layers, t_hiddens, 'r--', alpha=0.5, linewidth=2)
    ax.fill_between(t_layers, t_hiddens, max(hidden_unique), alpha=0.1, color='green', label='memorizes')
    ax.fill_between(t_layers, 0, t_hiddens, alpha=0.1, color='blue', label='no memorization')

ax.set_xlabel('Number of Layers', fontsize=11)
ax.set_ylabel('Minimum Hidden Dim for Memorization', fontsize=11)
ax.set_title('E. Phase Boundary', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.2)

# Panel F: The full scaling surface (both vary)
ax = axes2[2]
# Color by param count, size by memorization
for r in results:
    size = 50 + r['mem_exact_rate'] * 500
    color = plt.cm.viridis(r['params'] / 200e6)
    ax.scatter(r['hidden'], r['layers'], s=size, c=[color], alpha=0.7,
              edgecolors='white', linewidth=1)

ax.set_xlabel('Hidden Dimension', fontsize=11)
ax.set_ylabel('Number of Layers', fontsize=11)
ax.set_title('F. Full Scaling Space\n(size = memorization, color = params)', fontsize=11, fontweight='bold')
ax.grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig(f'{R}/results/evals/shape_2d_interaction.png', dpi=200, bbox_inches='tight')
plt.savefig(f'{R}/blog/artifacts/shape_2d_interaction.png', dpi=200, bbox_inches='tight')
print(f"Figure saved -> shape_2d_interaction.png")

# ============ PRINT ANALYSIS ============
print(f"\n{'='*60}")
print(f"2D INTERACTION ANALYSIS ({len(results)} models)")
print(f"{'='*60}")

# Test separability: is mem(w,d) = f(w) × g(d)?
# If separable, the RATIO mem(w1,d)/mem(w2,d) should be constant across all d
print(f"\nSeparability test:")
for hi1 in range(len(hidden_unique)):
    for hi2 in range(hi1+1, len(hidden_unique)):
        h1, h2 = hidden_unique[hi1], hidden_unique[hi2]
        ratios = []
        for li in range(len(layers_unique)):
            m1, m2 = grid_mem[hi1, li], grid_mem[hi2, li]
            if not np.isnan(m1) and not np.isnan(m2) and m1 > 0:
                ratios.append(m2/m1)
        if len(ratios) >= 2 and np.std(ratios) > 0:
            cv = np.std(ratios) / np.mean(ratios)
            if cv < 0.3:  # Low coefficient of variation = roughly separable
                print(f"  h{h1}→h{h2}: ratio = {np.mean(ratios):.2f} ± {np.std(ratios):.2f} (CV={cv:.2f}) → separable")
            else:
                print(f"  h{h1}→h{h2}: ratio = {np.mean(ratios):.2f} ± {np.std(ratios):.2f} (CV={cv:.2f}) → INTERACTIVE")

print(f"\nPhase boundary:")
for l, h in thresholds:
    print(f"  {l} layers → need hidden ≥ {h} for memorization")

# Fit: mem = A × hidden^α × layers^β (log-linear)
valid_fit = [r for r in results if r['mem_exact_rate'] > 0]
if len(valid_fit) >= 5:
    from scipy.stats import linregress
    log_h = np.log10([r['hidden'] for r in valid_fit])
    log_l = np.log10([r['layers'] for r in valid_fit])
    log_m = np.log10([max(r['mem_exact_rate'], 1e-3) for r in valid_fit])
    # Multi-variable regression
    from numpy.linalg import lstsq
    X = np.column_stack([log_h, log_l, np.ones(len(log_h))])
    coeffs, _, _, _ = lstsq(X, log_m, rcond=None)
    alpha, beta, log_A = coeffs
    # R²
    pred = X @ coeffs
    ss_res = np.sum((log_m - pred)**2)
    ss_tot = np.sum((log_m - np.mean(log_m))**2)
    r2 = 1 - ss_res / ss_tot
    print(f"\nScaling law: mem = {10**log_A:.3f} × hidden^{alpha:.2f} × layers^{beta:.2f}")
    print(f"  R² = {r2:.3f}")
    print(f"  → width exponent α = {alpha:.2f} ({'dominant' if abs(alpha) > abs(beta) else 'weak'})")
    print(f"  → depth exponent β = {beta:.2f} ({'dominant' if abs(beta) > abs(alpha) else 'weak'})")
else:
    print(f"\nInsufficient nonzero data for scaling law fit ({len(valid_fit)} points)")
