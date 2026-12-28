"""Memorization → SFT Retrieval experiment.
Fix corpus (50 docs), vary model size → different ratios → different memorization.
SFT all on same data, test retrieval on same facts. Correlate mem→retrieval."""
import sys, json, random, re, time, subprocess, torch
import torch.nn.functional as F
sys.path.insert(0, '/home/sani/work/minimind')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/work/minimind'
W = '/home/sani/work/out'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')

# ============ FIX THE CORPUS (same for all models) ============
N_DOCS = 50
texts = [json.loads(l)['text'] for i, l in enumerate(open('data/pretraining_small.v1.jsonl')) if i < N_DOCS]
all_tokens = []
for t in texts:
    toks = tok(t, add_special_tokens=False).input_ids
    all_tokens.extend([tok.bos_token_id] + toks[:338] + [tok.eos_token_id])
windows = [all_tokens[i:i+340] for i in range(0, len(all_tokens)-339, 340)]
corpus_tokens = len(all_tokens)
print(f"FIXED CORPUS: {N_DOCS} docs, {corpus_tokens:,} tokens, {len(windows)} windows\n")

# Extract test facts FROM THIS CORPUS (same for all models)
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
print(f"TEST FACTS: {len(test_facts)} year-facts from the corpus\n")

# ============ MODEL SIZES TO TEST ============
SIZES = [
    (256,  'h256'),   # ~8M params,  ratio ~2000:1
    (384,  'h384'),   # ~18M params, ratio ~4500:1
    (512,  'h512'),   # ~31M params, ratio ~7700:1
    (768,  'h768'),   # ~65M params, ratio ~12000:1
]

def train_pretrain(hidden, label):
    """Pretrain on the FIXED corpus, no dropout."""
    random.seed(42); torch.manual_seed(42)
    config = MiniMindConfig(hidden_size=hidden, num_hidden_layers=8, vocab_size=len(tok), dropout=0.0)
    model = MiniMindForCausalLM(config).cuda()
    params = sum(p.numel() for p in model.parameters())
    ratio = params / corpus_tokens
    print(f"  {label}: {params/1e6:.1f}M params, ratio {ratio:.0f}:1", flush=True)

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

    # Save pretrained weights (must match SFT trainer's expected naming: {name}_{hidden}.pth)
    model.eval()
    torch.save({k: v.half().cpu() for k, v in model.state_dict().items()},
              f'{W}/{label}_pretrain_{hidden}.pth')
    print(f"    saved: {W}/{label}_pretrain_{hidden}.pth", flush=True)

    # Measure memorization (raw continuation)
    mem_score = 0; overlaps = []
    for f in test_facts:
        ids = tok(f['prefix'], add_special_tokens=False, return_tensors='pt').input_ids.cuda()
        pre = ids.shape[1]
        with torch.no_grad():
            for _ in range(8):
                logits = model(ids).logits[:, -1]
                ids = torch.cat([ids, torch.argmax(logits, -1, keepdim=True)], -1)
                if ids[0,-1].item() == tok.eos_token_id: break
        gen = tok.decode(ids[0][pre:], skip_special_tokens=False)
        mem_score += f['year'] in gen[:25]
        tw = set(f['sentence'].lower().split()); gw = set(gen.lower().split())
        if tw: overlaps.append(len(gw&tw)/len(tw))

    del model; torch.cuda.empty_cache()
    return {
        'label': label, 'params': params, 'ratio': ratio,
        'mem_exact': mem_score, 'mem_exact_rate': mem_score/len(test_facts),
        'mem_overlap': sum(overlaps)/len(overlaps) if overlaps else 0,
    }

def sft_and_retrieve(label, hidden):
    """SFT the pretrained model, then test retrieval through chat."""
    # SFT
    cmd = [sys.executable, f'{R}/trainer/train_full_sft.py',
           '--tokenizer_path', f'{R}/model_ms',
           '--data_path', f'{R}/data/sft.v1.jsonl',
           '--from_weight', f'{label}_pretrain',
           '--save_weight', f'{label}_sft',
           '--hidden_size', str(hidden),
           '--epochs', '3', '--max_seq_len', '768', '--batch_size', '16',
           '--learning_rate', '1e-5', '--log_interval', '100',
           '--save_interval', '999999', '--save_dir', W]
    r = subprocess.run(cmd, cwd=R, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print(f"  SFT FAILED: {r.stderr[-200:]}")
        return None

    # Load SFT model
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=hidden, num_hidden_layers=8,
                                                vocab_size=len(tok)))
    model.load_state_dict(torch.load(f'{W}/{label}_sft_{hidden}.pth', map_location='cpu'))
    model = model.cuda().eval()

    # Test retrieval through chat interface
    retrieved = 0; mcq_correct = 0
    for f in test_facts:
        # Chat retrieval
        msgs = [{"role": "user", "content":
                f"Lengkapkan tahun dalam ayat ini (jawab dengan tahun sahaja):\n{f['prefix']} ____"}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
        ids = tok(text, return_tensors='pt').input_ids.cuda()
        with torch.no_grad():
            for _ in range(10):
                logits = model(ids).logits[:, -1]
                ids = torch.cat([ids, torch.argmax(logits, -1, keepdim=True)], -1)
                if ids[0,-1].item() == tok.eos_token_id: break
        gen = tok.decode(ids[0][tok(text, return_tensors='pt').input_ids.shape[1]:],
                        skip_special_tokens=False)
        retrieved += f['year'] in gen[:25]

        # MCQ retrieval
        year = f['year']
        distractors = random.sample([str(int(year)+d) for d in random.sample(range(-10,11),3)], 3)
        options = distractors + [year]; random.shuffle(options)
        correct = chr(65 + options.index(year))
        mcq_prompt = f"{f['prefix'][-80:]}...\nA. {options[0]}  B. {options[1]}  C. {options[2]}  D. {options[3]}\nJawapan: "
        msgs2 = [{"role": "user", "content": mcq_prompt}]
        text2 = tok.apply_chat_template(msgs2, tokenize=False, add_generation_prompt=True, open_thinking=False)
        ids2 = tok(text2, return_tensors='pt').input_ids.cuda()
        with torch.no_grad():
            for _ in range(5):
                logits2 = model(ids2).logits[:, -1]
                ids2 = torch.cat([ids2, torch.argmax(logits2, -1, keepdim=True)], -1)
                if ids2[0,-1].item() == tok.eos_token_id: break
        mcq_gen = tok.decode(ids2[0][tok(text2, return_tensors='pt').input_ids.shape[1]:],
                            skip_special_tokens=False)
        mcq_correct += correct in mcq_gen[:5].upper()

    del model; torch.cuda.empty_cache()
    return {
        'retrieval_rate': retrieved / len(test_facts),
        'mcq_rate': mcq_correct / len(test_facts),
    }

# ============ RUN THE EXPERIMENT ============
print("Running memorization → SFT retrieval experiment\n")
results = []
t0 = time.time()

for hidden, label in SIZES:
    print(f"\n{'='*50}")
    print(f"MODEL: {label} (hidden={hidden})")
    print(f"{'='*50}")

    # Pretrain
    mem_stats = train_pretrain(hidden, label)
    print(f"  memorization: exact={mem_stats['mem_exact']}/{len(test_facts)} "
          f"overlap={mem_stats['mem_overlap']:.1%}", flush=True)

    # SFT + retrieve
    ret_stats = sft_and_retrieve(label, hidden)
    if ret_stats:
        print(f"  SFT retrieval: {ret_stats['retrieval_rate']:.1%} "
              f"MCQ: {ret_stats['mcq_rate']:.1%}", flush=True)
        results.append({**mem_stats, **ret_stats})
    else:
        results.append(mem_stats)

# ============ ANALYSIS ============
print(f"\n{'='*60}")
print(f"MEMORIZATION → SFT RETRIEVAL RESULTS")
print(f"{'='*60}")
print(f"\n{'model':8s} {'params':>8s} {'ratio':>8s} {'mem_exact':>10s} {'mem_overlap':>12s} {'retrieval':>10s} {'mcq':>6s}")
print(f"{'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*12} {'-'*10} {'-'*6}")
for d in results:
    print(f"{d['label']:8s} {d['params']/1e6:>7.1f}M {d['ratio']:>7.0f}:1 "
          f"{d['mem_exact_rate']:>10.1%} {d['mem_overlap']:>12.1%} "
          f"{d.get('retrieval_rate',0):>10.1%} {d.get('mcq_rate',0):>6.1%}")

# Correlation
from scipy.stats import spearmanr
mem_scores = [d['mem_overlap'] for d in results]
ret_scores = [d.get('retrieval_rate', 0) for d in results]
mcq_scores = [d.get('mcq_rate', 0) for d in results]
ratios = [d['ratio'] for d in results]

if len(results) >= 3:
    rho1, p1 = spearmanr(mem_scores, ret_scores)
    rho2, p2 = spearmanr(mem_scores, mcq_scores)
    rho3, p3 = spearmanr(ratios, mcq_scores)
    print(f"\nCorrelations:")
    print(f"  mem_overlap vs retrieval: ρ={rho1:+.3f} p={p1:.3f}")
    print(f"  mem_overlap vs MCQ:       ρ={rho2:+.3f} p={p2:.3f}")
    print(f"  ratio vs MCQ:             ρ={rho3:+.3f} p={p3:.3f}")
    print(f"\nHypothesis: higher pretraining memorization → better SFT retrieval")
    if rho1 > 0: print(f"  SUPPORTED (ρ={rho1:+.3f})")
    elif rho1 < 0: print(f"  REJECTED (ρ={rho1:+.3f}) — more memorization = worse retrieval")
    else: print(f"  NO RELATIONSHIP")

json.dump(results, open(f'{R}/results/evals/mem_to_retrieval.json', 'w'), indent=1)
print(f"\nSaved -> results/evals/mem_to_retrieval.json")
print(f"Total time: {(time.time()-t0)/60:.0f} min")
