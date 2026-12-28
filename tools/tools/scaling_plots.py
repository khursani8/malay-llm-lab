"""Beautiful scaling law plots from the sweep data.
Creates: overlap vs ratio (log-log with fit), weight stats vs ratio,
output entropy vs ratio, and a correlation heatmap."""
import json, math, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import spearmanr, linregress
from pathlib import Path

R = '/home/sani/malay-llm-lab'
data = json.load(open(f'{R}/results/evals/scaling_law_data.json'))

# Separate by model size and dropout
h384_nodrop = [d for d in data if d['hidden']==384 and d['dropout']==0.0]
h768_nodrop = [d for d in data if d['hidden']==768 and d['dropout']==0.0]
h384_drop = [d for d in data if d['hidden']==384 and d['dropout']>0]
h768_drop = [d for d in data if d['hidden']==768 and d['dropout']>0]

# ============ FIGURE 1: The scaling law ============
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle('Memorization Scaling Laws in Transformer Language Models',
             fontsize=16, fontweight='bold', y=0.98)

# Color scheme
c384 = '#2196F3'  # blue
c768 = '#FF5722'  # red-orange
c384d = '#4CAF50' # green
c768d = '#9C27B0' # purple

# Panel A: overlap vs ratio (log-log)
ax = axes[0, 0]
for models, color, label in [(h384_nodrop, c384, '17.9M'), (h768_nodrop, c768, '65.3M'),
                               (h384_drop, c384d, '17.9M + dropout'), (h768_drop, c768d, '65.3M + dropout')]:
    if not models: continue
    ratios = [d['ratio'] for d in models]
    overlaps = [d['avg_overlap'] for d in models]
    ax.scatter(ratios, overlaps, c=color, s=80, alpha=0.7, edgecolors='white',
               linewidth=1, label=label, zorder=5)

    # Fit power law: overlap = A * ratio^alpha
    if len(models) >= 3:
        log_r = np.log10(ratios)
        log_o = np.log10([max(o, 1e-4) for o in overlaps])
        slope, intercept, r_val, p_val, _ = linregress(log_r, log_o)
        xs = np.logspace(log_r.min(), log_r.max(), 50)
        ax.plot(xs, 10**(intercept + slope*np.log10(xs)), color=color, linestyle='--', alpha=0.5, linewidth=2)
        ax.text(0.05, 0.95 - 0.08*(['17.9M','65.3M','17.9M + dropout','65.3M + dropout'].index(label)),
                f'{label}: α={slope:.2f} (R²={r_val**2:.2f})',
                transform=ax.transAxes, fontsize=9, color=color, va='top')

ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Param-to-Token Ratio (N/D)', fontsize=11)
ax.set_ylabel('Word Overlap with Training Text', fontsize=11)
ax.set_title('A. Memorization vs Capacity Ratio', fontsize=12, fontweight='bold')
ax.legend(fontsize=9, loc='lower right')
ax.grid(True, alpha=0.2, which='both')

# Panel B: exact-5-word vs ratio
ax = axes[0, 1]
for models, color, label in [(h384_nodrop, c384, '17.9M'), (h768_nodrop, c768, '65.3M'),
                               (h384_drop, c384d, '17.9M + dropout'), (h768_drop, c768d, '65.3M + dropout')]:
    if not models: continue
    ratios = [d['ratio'] for d in models]
    exact5 = [d['exact5_rate'] for d in models]
    ax.scatter(ratios, exact5, c=color, s=80, alpha=0.7, edgecolors='white', linewidth=1, label=label)

ax.set_xscale('log')
ax.set_xlabel('Param-to-Token Ratio (N/D)', fontsize=11)
ax.set_ylabel('First-5-Word Exact Rate', fontsize=11)
ax.set_title('B. Local Memorization (5-word accuracy)', fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.2, which='both')

# Panel C: weight effective rank vs ratio
ax = axes[1, 0]
for models, color, label in [(h384_nodrop, c384, '17.9M'), (h768_nodrop, c768, '65.3M')]:
    if not models: continue
    ratios = [d['ratio'] for d in models]
    eff_rank = [d['w_eff_rank'] for d in models]
    ax.scatter(ratios, eff_rank, c=color, s=80, alpha=0.7, edgecolors='white', linewidth=1, label=label)

ax.set_xscale('log')
ax.set_xlabel('Param-to-Token Ratio (N/D)', fontsize=11)
ax.set_ylabel('Weight Effective Rank (MLP layer 0)', fontsize=11)
ax.set_title('C. Weight Structure vs Ratio', fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.2, which='both')

# Panel D: output entropy vs ratio
ax = axes[1, 1]
for models, color, label in [(h384_nodrop, c384, '17.9M'), (h768_nodrop, c768, '65.3M')]:
    if not models: continue
    ratios = [d['ratio'] for d in models]
    entropy = [d['output_entropy'] for d in models]
    ax.scatter(ratios, entropy, c=color, s=80, alpha=0.7, edgecolors='white', linewidth=1, label=label)

ax.set_xscale('log')
ax.set_xlabel('Param-to-Token Ratio (N/D)', fontsize=11)
ax.set_ylabel('Output Entropy (nats)', fontsize=11)
ax.set_title('D. Output Entropy vs Ratio', fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.2, which='both')

plt.tight_layout()
plt.savefig(f'{R}/results/evals/scaling_law_plot.png', dpi=200, bbox_inches='tight')
print(f"Figure 1 saved -> results/evals/scaling_law_plot.png")

# ============ FIGURE 2: Correlation heatmap ============
fig2, ax2 = plt.subplots(figsize=(12, 8))

metrics = ['ratio', 'avg_overlap', 'exact5_rate', 'ngram2', 'w_eff_rank',
           'w_spec_entropy', 'w_cond_num', 'w_fro_norm', 'output_entropy', 'final_loss']
labels = ['Ratio', 'Overlap', 'Exact-5', 'N-gram', 'Eff.Rank', 'Spec.Entropy',
          'Cond.Num', 'Frobenius', 'Out.Entropy', 'Train Loss']

n = len(metrics)
corr_matrix = np.zeros((n, n))
pmat = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        vi = [float(d.get(metrics[i], 0)) for d in data]
        vj = [float(d.get(metrics[j], 0)) for d in data]
        if np.std(vi) > 0 and np.std(vj) > 0:
            rho, p = spearmanr(vi, vj)
            corr_matrix[i, j] = rho
            pmat[i, j] = p

im = ax2.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
ax2.set_xticks(range(n)); ax2.set_yticks(range(n))
ax2.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
ax2.set_yticklabels(labels, fontsize=10)

# Add significance markers and values
for i in range(n):
    for j in range(n):
        sig = '***' if pmat[i,j] < 0.001 else '**' if pmat[i,j] < 0.01 else '*' if pmat[i,j] < 0.05 else ''
        color = 'white' if abs(corr_matrix[i,j]) > 0.5 else 'black'
        ax2.text(j, i, f'{corr_matrix[i,j]:.2f}{sig}', ha='center', va='center',
                fontsize=8, color=color, fontweight='bold' if sig else 'normal')

plt.colorbar(im, ax=ax2, label="Spearman ρ", shrink=0.8)
ax2.set_title('Correlation Heatmap: Model Properties vs Memorization',
              fontsize=13, fontweight='bold', pad=15)

plt.tight_layout()
plt.savefig(f'{R}/results/evals/correlation_heatmap.png', dpi=200, bbox_inches='tight')
print(f"Figure 2 saved -> results/evals/correlation_heatmap.png")

# ============ Print summary statistics ============
print(f"\n{'='*60}")
print(f"SCALING LAW SUMMARY ({len(data)} models)")
print(f"{'='*60}")

# Power law fit: overlap ~ ratio^alpha
nodrop = h384_nodrop + h768_nodrop
if len(nodrop) >= 5:
    ratios = [d['ratio'] for d in nodrop]
    overlaps = [max(d['avg_overlap'], 1e-4) for d in nodrop]
    slope, intercept, r, p, se = linregress(np.log10(ratios), np.log10(overlaps))
    print(f"\nPower law: overlap ~ ratio^{slope:.3f} (R²={r**2:.3f}, p={p:.4f})")
    print(f"  → doubling the ratio increases overlap by {2**slope:.1f}×")

# Correlation significance
print(f"\nKey correlations:")
for m in ['w_eff_rank', 'w_spec_entropy', 'w_cond_num', 'w_fro_norm', 'output_entropy', 'final_loss']:
    vals = [float(d.get(m, 0)) for d in data]
    target = [float(d.get('avg_overlap', 0)) for d in data]
    if np.std(vals) > 0:
        rho, p = spearmanr(vals, target)
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        print(f"  {m:20s} ρ={rho:+.3f} p={p:.4f} {sig}")
