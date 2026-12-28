"""Midtraining experiment: pretrain → midtrain → SFT vs pretrain → SFT (our baseline).
Tests whether a transition stage bridges the format cliff and enables fact retrieval."""
import sys, json, random, re, time, subprocess, torch
import torch.nn.functional as F
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/malay-llm-lab'
W = '/home/sani/work/out'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')

# Fixed corpus (same as all our experiments)
texts = [json.loads(l)['text'] for i, l in enumerate(open('data/pretraining_small.v1.jsonl')) if i < 50]
corpus_tokens = []
for t in texts:
    toks = tok(t, add_special_tokens=False).input_ids
    corpus_tokens.extend([tok.bos_token_id] + toks[:338] + [tok.eos_token_id])
corpus_windows = [corpus_tokens[i:i+340] for i in range(0, len(corpus_tokens)-339, 340)]

# Test facts (same as all experiments)
facts_full = []
for text in texts[:20]:
    for s in re.split(r'(?<=[.!?])\s+', text.replace('\n',' ')):
        m = re.search(r'\b(1[89]\d\d|20[01]\d)\b', s)
        if m and len(s.strip()) >= 60:
            facts_full.append({'year': m.group(1), 'prefix': s[:m.start()].strip(), 'sentence': s.strip()})
random.seed(42); random.shuffle(facts_full)
test_facts = facts_full[:15]

# Midtrain data
midtrain_texts = [json.loads(l)['text'] for l in open('data/midtrain.v1.jsonl')]
midtrain_tokens = []
for t in midtrain_texts:
    toks = tok(t, add_special_tokens=False).input_ids
    midtrain_tokens.extend([tok.bos_token_id] + toks[:338] + [tok.eos_token_id])
midtrain_windows = [midtrain_tokens[i:i+340] for i in range(0, len(midtrain_tokens)-339, 340)]
print(f"Corpus: {len(corpus_tokens):,} tokens | Midtrain: {len(midtrain_tokens):,} tokens\n")

HIDDEN = 384  # 17.9M params (our standard experimental size)

def pretrain_on(windows, epochs, label):
    """Next-token pretraining on given windows."""
    random.seed(42); torch.manual_seed(42)
    config = MiniMindConfig(hidden_size=HIDDEN, num_hidden_layers=8, vocab_size=len(tok), dropout=0.0)
    model = MiniMindForCausalLM(config).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)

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

    model.eval()
    torch.save({k: v.half().cpu() for k, v in model.state_dict().items()},
              f'{W}/{label}.pth')
    return model

def test_retrieval(model, label):
    """Test MCQ + chat retrieval on the same fact set."""
    mcq = 0; chat = 0; tested = 0
    random.seed(0)  # same MCQ options across models
    for f in test_facts:
        # MCQ
        year = f['year']
        distractors = random.sample([str(int(year)+d) for d in random.sample(range(-10,11),3)], 3)
        options = distractors + [year]; random.shuffle(options)
        correct = chr(65 + options.index(year))
        prompt = f"{f['prefix'][-80:]}...\nA. {options[0]}  B. {options[1]}  C. {options[2]}  D. {options[3]}\nJawapan: "
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
        ids = tok(text, return_tensors='pt').input_ids.cuda()
        pre = ids.shape[1]
        with torch.no_grad():
            for _ in range(5):
                logits = model(ids).logits[:, -1]
                ids = torch.cat([ids, torch.argmax(logits, -1, keepdim=True)], -1)
                if ids[0,-1].item() == tok.eos_token_id: break
        gen = tok.decode(ids[0][pre:], skip_special_tokens=False)
        mcq += correct in gen[:5].upper()

        # Chat retrieval
        msgs2 = [{"role": "user", "content":
                f"Lengkapkan tahun dalam ayat ini (jawab dengan tahun sahaja):\n{f['prefix']} ____"}]
        text2 = tok.apply_chat_template(msgs2, tokenize=False, add_generation_prompt=True, open_thinking=False)
        ids2 = tok(text2, return_tensors='pt').input_ids.cuda()
        pre2 = ids2.shape[1]
        with torch.no_grad():
            for _ in range(10):
                logits2 = model(ids2).logits[:, -1]
                ids2 = torch.cat([ids2, torch.argmax(logits2, -1, keepdim=True)], -1)
                if ids2[0,-1].item() == tok.eos_token_id: break
        gen2 = tok.decode(ids2[0][pre2:], skip_special_tokens=False)
        chat += f['year'] in gen2[:25]

        tested += 1

    return {'mcq_rate': mcq/tested, 'chat_rate': chat/tested, 'n': tested}

def sft_model(model, label):
    """SFT on conversation data."""
    # Save current weights for SFT trainer
    torch.save({k: v.half().cpu() for k, v in model.state_dict().items()},
              f'{W}/{label}_for_sft_{HIDDEN}.pth')
    del model; torch.cuda.empty_cache()

    cmd = [sys.executable, f'{R}/trainer/train_full_sft.py',
           '--tokenizer_path', f'{R}/model_ms',
           '--data_path', f'{R}/data/sft.v1.jsonl',
           '--from_weight', f'{label}_for_sft',
           '--save_weight', f'{label}_sft',
           '--hidden_size', str(HIDDEN),
           '--epochs', '3', '--max_seq_len', '768', '--batch_size', '16',
           '--learning_rate', '1e-5', '--log_interval', '100',
           '--save_interval', '999999', '--save_dir', W]
    r = subprocess.run(cmd, cwd=R, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print(f"  SFT FAILED: {r.stderr[-200:]}")
        return None

    m = MiniMindForCausalLM(MiniMindConfig(hidden_size=HIDDEN, num_hidden_layers=8, vocab_size=len(tok)))
    m.load_state_dict(torch.load(f'{W}/{label}_sft_{HIDDEN}.pth', map_location='cpu'))
    return m.cuda().eval()

# ============ RUN ============
print("="*60)
print("MIDTRAINING EXPERIMENT")
print("="*60)

# === Condition A: pretrain → SFT (our baseline) ===
print("\n[A] pretrain → SFT (baseline, no midtraining)")
model_a = pretrain_on(corpus_windows, 100, 'no_midtrain_pre')
print(f"  pretrain done, testing pre-SFT retrieval...")
ret_a_pre = test_retrieval(model_a, 'no_midtrain_pre')
print(f"  pre-SFT: MCQ={ret_a_pre['mcq_rate']:.1%} chat={ret_a_pre['chat_rate']:.1%}")

model_a_sft = sft_model(model_a, 'no_midtrain')
if model_a_sft:
    ret_a_post = test_retrieval(model_a_sft, 'no_midtrain_sft')
    print(f"  post-SFT: MCQ={ret_a_post['mcq_rate']:.1%} chat={ret_a_post['chat_rate']:.1%}")

# === Condition B: pretrain → midtrain → SFT ===
print("\n[B] pretrain → midtrain → SFT")
model_b = MiniMindForCausalLM(MiniMindConfig(hidden_size=HIDDEN, num_hidden_layers=8,
                                              vocab_size=len(tok), dropout=0.0))
model_b.load_state_dict(torch.load(f'{W}/no_midtrain_pre.pth', map_location='cpu'))
model_b = model_b.cuda()

# Midtrain: continued training on instruction-formatted data
optimizer_b = torch.optim.AdamW(model_b.parameters(), lr=2e-4, weight_decay=0.01)  # lower lr
for epoch in range(50):
    model_b.train(); random.shuffle(midtrain_windows)
    for i in range(0, len(midtrain_windows), 16):
        batch = midtrain_windows[i:i+16]
        ml = max(len(w) for w in batch)
        ids = torch.zeros(len(batch), ml, dtype=torch.long).cuda()
        labels = torch.full((len(batch), ml), -100, dtype=torch.long).cuda()
        for j, w in enumerate(batch):
            ids[j,:len(w)] = torch.tensor(w); labels[j,:len(w)] = torch.tensor(w)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model_b(ids, labels=labels)
        out.loss.backward(); optimizer_b.step(); optimizer_b.zero_grad()

model_b.eval()
torch.save({k: v.half().cpu() for k, v in model_b.state_dict().items()},
          f'{W}/midtrain_pre.pth')
print(f"  midtrain done, testing pre-SFT retrieval...")
ret_b_mid = test_retrieval(model_b, 'midtrain_pre')
print(f"  post-mid: MCQ={ret_b_mid['mcq_rate']:.1%} chat={ret_b_mid['chat_rate']:.1%}")

model_b_sft = sft_model(model_b, 'midtrain')
if model_b_sft:
    ret_b_post = test_retrieval(model_b_sft, 'midtrain_sft')
    print(f"  post-SFT: MCQ={ret_b_post['mcq_rate']:.1%} chat={ret_b_post['chat_rate']:.1%}")

# === Summary ===
print(f"\n{'='*60}")
print(f"RESULTS")
print(f"{'='*60}")
print(f"\n{'condition':30s} {'MCQ':>8s} {'chat':>8s}")
print(f"{'-'*30} {'-'*8} {'-'*8}")
print(f"{'A: pretrain only':30s} {ret_a_pre['mcq_rate']:>8.1%} {ret_a_pre['chat_rate']:>8.1%}")
if model_a_sft: print(f"{'A: pretrain → SFT':30s} {ret_a_post['mcq_rate']:>8.1%} {ret_a_post['chat_rate']:>8.1%}")
print(f"{'B: pretrain → midtrain':30s} {ret_b_mid['mcq_rate']:>8.1%} {ret_b_mid['chat_rate']:>8.1%}")
if model_b_sft: print(f"{'B: → midtrain → SFT':30s} {ret_b_post['mcq_rate']:>8.1%} {ret_b_post['chat_rate']:>8.1%}")

if model_a_sft and model_b_sft:
    print(f"\nHYPOTHESIS TEST:")
    if ret_b_post['chat_rate'] > ret_a_post['chat_rate']:
        print(f"  ✓ midtraining IMPROVED retrieval ({ret_b_post['chat_rate']:.1%} vs {ret_a_post['chat_rate']:.1%})")
    elif ret_b_post['chat_rate'] == ret_a_post['chat_rate']:
        print(f"  ~ no difference in retrieval")
    else:
        print(f"  ✗ midtraining HURT retrieval")
    if ret_b_post['mcq_rate'] > ret_a_post['mcq_rate']:
        print(f"  ✓ midtraining improved MCQ ({ret_b_post['mcq_rate']:.1%} vs {ret_a_post['mcq_rate']:.1%})")

json.dump({
    'A_pre': ret_a_pre, 'A_post': ret_a_post if model_a_sft else None,
    'B_mid': ret_b_mid, 'B_post': ret_b_post if model_b_sft else None,
}, open(f'{R}/results/evals/midtrain_experiment.json', 'w'), indent=1)
