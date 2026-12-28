"""Scaling law sweep: train models at multiple ratios, analyze each, build the dataset.
Runs automatically — each model takes ~2-5 min at 18M scale."""
import sys, json, random, re, time, os, math, torch
import torch.nn.functional as F
import numpy as np
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/malay-llm-lab'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')

# Pre-tokenize all available texts
print("Tokenizing corpus pool...", flush=True)
all_texts = [json.loads(l)['text'] for i, l in enumerate(open('data/pretraining_small.v1.jsonl')) if i < 500]
tokenized_docs = []
for t in all_texts:
    toks = tok(t, add_special_tokens=False).input_ids
    tokenized_docs.append([tok.bos_token_id] + toks[:338] + [tok.eos_token_id])
print(f"Pool: {sum(len(d) for d in tokenized_docs):,} tokens across {len(tokenized_docs)} docs")

def build_corpus(n_docs):
    tokens = []
    for d in tokenized_docs[:n_docs]:
        tokens.extend(d)
    return tokens

def train_model(hidden, n_docs, epochs, dropout=0.0, seed=42, lr=5e-4):
    tokens = build_corpus(n_docs)
    windows = [tokens[i:i+340] for i in range(0, len(tokens)-339, 340)]
    if len(windows) < 2: return None, None

    random.seed(seed); torch.manual_seed(seed)
    config = MiniMindConfig(hidden_size=hidden, num_hidden_layers=8, vocab_size=len(tok), dropout=dropout)
    model = MiniMindForCausalLM(config).cuda()
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    for epoch in range(epochs):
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

    final_loss = out.loss.item()
    model.eval()
    return model, {'params': params, 'tokens': len(tokens), 'ratio': params/len(tokens),
                   'epochs': epochs, 'dropout': dropout, 'final_loss': final_loss,
                   'hidden': hidden, 'n_docs': n_docs, 'seed': seed}

def analyze(model, meta, n_test=15):
    """Quick memorization + weight analysis for scaling plots."""
    texts = all_texts[:n_test]

    # Memorization scores
    exact5 = 0; overlaps = []; ngram2s = []; tested = 0
    sentences = []
    for text in texts:
        for s in re.split(r'(?<=[.!?])\s+', text.replace('\n',' ')):
            if len(s.strip()) >= 60: sentences.append(s.strip()); break

    for sent in sentences:
        words = sent.split()
        if len(words) < 12: continue
        mid = len(words)//2
        first = ' '.join(words[:mid]); second_words = words[mid:]
        ids = tok(first, add_special_tokens=False, return_tensors='pt').input_ids.cuda()
        pre = ids.shape[1]
        with torch.no_grad():
            for _ in range(min(25, len(second_words))):
                logits = model(ids).logits[:, -1]
                ids = torch.cat([ids, torch.argmax(logits, -1, keepdim=True)], -1)
                if ids[0,-1].item() == tok.eos_token_id: break
        gen = tok.decode(ids[0][pre:], skip_special_tokens=False)
        gen_words = gen.lower().split()

        f5t = [w.lower() for w in second_words[:5]]
        f5g = [w.lower() for w in gen_words[:5]]
        exact5 += (f5t == f5g)

        tw = set(' '.join(second_words).lower().split())
        gw = set(gen.lower().split())
        if tw: overlaps.append(len(gw&tw)/len(tw))

        true_ids = tok(' '.join(second_words), add_special_tokens=False).input_ids
        gen_ids_list = ids[0][pre:].tolist()
        true_ng = set(tuple(true_ids[i:i+2]) for i in range(len(true_ids)-1))
        gen_ng = set(tuple(gen_ids_list[i:i+2]) for i in range(len(gen_ids_list)-1))
        if true_ng: ngram2s.append(len(true_ng & gen_ng)/len(true_ng))

        tested += 1

    # Weight stats (first layer MLP)
    W = model.model.layers[0].mlp.gate_proj.weight.detach().float()
    try:
        _, S, _ = torch.linalg.svd(W.cpu(), full_matrices=False)
        eff_rank = (S > S[0]*0.01).sum().item()
        spec_entropy = -(S/S.sum() * torch.log(S/S.sum() + 1e-12)).sum().item()
        cond_num = (S[0]/S[-1]).item() if S[-1] > 1e-10 else 999
    except:
        eff_rank, spec_entropy, cond_num = 0, 0, 999

    # Output entropy
    w = build_corpus(meta['n_docs'])
    ids_test = torch.tensor([w[:340]]).cuda()
    with torch.no_grad():
        logits = model(ids_test).logits[0, :-1]
        probs = F.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-12)).sum(-1).mean().item()

    del model; torch.cuda.empty_cache()

    return {
        **meta,
        'exact5_rate': exact5 / max(tested, 1),
        'avg_overlap': sum(overlaps)/len(overlaps) if overlaps else 0,
        'ngram2': sum(ngram2s)/len(ngram2s) if ngram2s else 0,
        'w_eff_rank': eff_rank,
        'w_spec_entropy': spec_entropy,
        'w_cond_num': cond_num,
        'w_fro_norm': W.norm().item(),
        'output_entropy': entropy,
        'n_tested': tested,
    }

# ============ EXPERIMENT MATRIX ============
# Sweep ratio via corpus size for 18M, plus a few 65M points
configs = []

# 18M (hidden=384) at varying ratios
for n_docs, label in [(100, 'r~180'), (50, 'r~350'), (30, 'r~600'),
                       (15, 'r~1200'), (8, 'r~2200'), (4, 'r~4500'), (2, 'r~9000')]:
    for seed in [42, 123]:  # 2 seeds for error bars
        configs.append((384, n_docs, 200, 0.0, seed, f'h384_{label}_s{seed}'))

# 65M (hidden=768) at varying ratios
for n_docs, label in [(200, 'r~300'), (50, 'r~1300'), (15, 'r~4300'), (5, 'r~13000')]:
    for seed in [42, 123]:
        configs.append((768, n_docs, 200, 0.0, seed, f'h768_{label}_s{seed}'))

# A few dropout comparisons at extreme ratio
for drop in [0.0, 0.1, 0.3]:
    configs.append((384, 4, 200, drop, 42, f'h384_r~4500_d{drop}'))
    configs.append((768, 5, 200, drop, 42, f'h768_r~13000_d{drop}'))

print(f"\nTotal experiments: {len(configs)}")
print(f"Estimated time: {len(configs) * 3:.0f} minutes\n")

# ============ RUN ============
results = []
t_start = time.time()

for i, (hidden, n_docs, epochs, dropout, seed, label) in enumerate(configs):
    print(f"[{i+1}/{len(configs)}] {label} (hidden={hidden}, docs={n_docs}, drop={dropout})...",
          end='', flush=True)

    model, meta = train_model(hidden, n_docs, epochs, dropout, seed)
    if model is None:
        print(" SKIP (too small)")
        continue

    stats = analyze(model, meta)
    results.append(stats)
    print(f" ratio={stats['ratio']:.0f}:1 overlap={stats['avg_overlap']:.1%} "
          f"exact5={stats['exact5_rate']:.1%} ({time.time()-t_start:.0f}s)", flush=True)

# Save results
outpath = f'{R}/results/evals/scaling_law_data.json'
json.dump(results, open(outpath, 'w'), indent=1)
print(f"\n{'='*60}")
print(f"COMPLETE: {len(results)} models analyzed in {(time.time()-t_start)/60:.0f} min")
print(f"Saved -> {outpath}")
