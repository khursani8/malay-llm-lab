"""Q22: MoE pilot — dense 768x8 vs use_moe=True at the memorization-probe scale
(50 docs, 100ep — the h765/4559:1 point from Stage 20/21). Registered: MoE
memorizes LESS per-param at equal training (routing splits capacity); if MoE >=
dense, the width-stores law needs a routing amendment."""
import sys, json, random, re, torch
sys.path.insert(0, '/home/sani/work/minimind')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/work/minimind'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')

all_texts = [json.loads(l)['text'] for i, l in enumerate(open(f'{R}/data/pretraining_small.v1.jsonl')) if i < 500]
tokenized_docs = []
for t in all_texts:
    toks = tok(t, add_special_tokens=False).input_ids
    tokenized_docs.append([tok.bos_token_id] + toks[:338] + [tok.eos_token_id])

def train_model(use_moe, n_docs=50, epochs=100, seed=42, lr=5e-4):
    tokens = []
    for d in tokenized_docs[:n_docs]:
        tokens.extend(d)
    windows = [tokens[i:i + 340] for i in range(0, len(tokens) - 339, 340)]
    random.seed(seed); torch.manual_seed(seed)
    config = MiniMindConfig(hidden_size=768, num_hidden_layers=8, vocab_size=len(tok), use_moe=use_moe)
    model = MiniMindForCausalLM(config).cuda()
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    for epoch in range(epochs):
        model.train(); random.shuffle(windows)
        for i in range(0, len(windows), 16):
            batch = windows[i:i + 16]
            ml = max(len(w) for w in batch)
            ids = torch.zeros(len(batch), ml, dtype=torch.long).cuda()
            labels = torch.full((len(batch), ml), -100, dtype=torch.long).cuda()
            for j, w in enumerate(batch):
                ids[j, :len(w)] = torch.tensor(w); labels[j, :len(w)] = torch.tensor(w)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(ids, labels=labels)
            out.loss.backward(); optimizer.step(); optimizer.zero_grad()
    print(f'  {"moe" if use_moe else "dense"}: params {params:,} | tokens {len(tokens):,} | '
          f'ratio {params/len(tokens):.0f}:1 | final loss {out.loss.item():.4f}', flush=True)
    model.eval()
    return model, {'params': params, 'tokens': len(tokens), 'final_loss': out.loss.item()}

def memorization_probe(model, n_test=15):
    sentences = []
    for text in all_texts[:n_test]:
        for s in re.split(r'(?<=[.!?])\s+', text.replace('\n', ' ')):
            if len(s.strip()) >= 60: sentences.append(s.strip()); break
    exact5 = 0; overlaps = []; tested = 0
    for sent in sentences:
        words = sent.split()
        if len(words) < 12: continue
        mid = len(words) // 2
        first = ' '.join(words[:mid]); second_words = words[mid:]
        ids = tok(first, add_special_tokens=False, return_tensors='pt').input_ids.cuda()
        pre = ids.shape[1]
        with torch.no_grad():
            for _ in range(min(25, len(second_words))):
                logits = model(ids).logits[:, -1]
                ids = torch.cat([ids, torch.argmax(logits, -1, keepdim=True)], -1)
                if ids[0, -1].item() == tok.eos_token_id: break
        gen = tok.decode(ids[0][pre:], skip_special_tokens=False)
        f5t = [w.lower() for w in second_words[:5]]; f5g = [w.lower() for w in gen.lower().split()[:5]]
        exact5 += (f5t == f5g)
        tw = set(' '.join(second_words).lower().split()); gw = set(gen.lower().split())
        if tw: overlaps.append(len(gw & tw) / len(tw))
        tested += 1
    return {'exact5': exact5, 'tested': tested,
            'exact5_pct': 100 * exact5 / max(tested, 1),
            'overlap_pct': 100 * sum(overlaps) / max(len(overlaps), 1)}

results = {}
for name, use_moe in [('dense', False), ('moe', True)]:
    print(f'training {name}...', flush=True)
    model, meta = train_model(use_moe)
    meta.update(memorization_probe(model))
    results[name] = meta
    print(f'  -> exact5 {meta["exact5_pct"]:.1f}% | overlap {meta["overlap_pct"]:.1f}%', flush=True)
    del model; torch.cuda.empty_cache()

d, m = results['dense'], results['moe']
print(f"\nVERDICT: dense {d['exact5_pct']:.1f}%/{d['overlap_pct']:.1f}% @ {d['params']:,}p"
      f" vs moe {m['exact5_pct']:.1f}%/{m['overlap_pct']:.1f}% @ {m['params']:,}p"
      f" | per-param exact5: dense {d['exact5_pct']/d['params']*1e6:.2f} vs moe {m['exact5_pct']/m['params']*1e6:.2f} per M params")
json.dump(results, open(f'{R}/results/evals/moe_pilot.json', 'w'), indent=1)
print('saved -> results/evals/moe_pilot.json')
