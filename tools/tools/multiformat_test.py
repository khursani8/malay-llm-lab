"""Multi-format knowledge generalization test.
Tests whether dropout-pretrained knowledge GENERALIZES across formats
better than no-dropout knowledge (which may be stored as exact text).

Formats:
  1. exact_continue: raw continuation of the training text prefix
  2. paraphrase: same fact, different question phrasing
  3. mcq: multiple choice format
  4. new_context: fact embedded in a novel sentence context
"""
import sys, json, random, torch
sys.path.insert(0, '/home/sani/work/minimind')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/work/minimind'
W = '/home/sani/work/out'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
facts = json.load(open(f'{R}/data/exp007_facts_v2.json'))
random.seed(0)

def load(weight):
    m = MiniMindForCausalLM(MiniMindConfig(hidden_size=384, num_hidden_layers=8, vocab_size=len(tok)))
    m.load_state_dict(torch.load(f'{W}/{weight}_384.pth', map_location='cpu'))
    return m.cuda().eval()

def gen(m, prompt, mode='raw', n=10):
    if mode == 'chat':
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
        ids = tok(text, return_tensors='pt').input_ids.cuda()
    else:
        pre_ids = tok(prompt, add_special_tokens=False).input_ids[-180:]
        ids = torch.tensor([[tok.bos_token_id] + pre_ids]).cuda()
    o = m.generate(inputs=ids, attention_mask=torch.ones(1, ids.shape[1]).cuda(),
                   max_new_tokens=n, temperature=0.1, do_sample=True,
                   eos_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=False)

def build_formats(fact):
    """Build 4 different presentations of the same fact."""
    year = fact['year']
    prefix = fact['prefix']
    sentence = fact['sentence']

    # 1. Exact continuation (memorization test)
    fmt_exact = prefix

    # 2. Paraphrased question (generalization test)
    fmt_paraphrase = f"Pada tahun berapakah peristiwa ini berlaku: {prefix[-60:]}"

    # 3. MCQ (generalization test)
    distractors = random.sample([str(int(year) + d) for d in random.sample(range(-10, 11), 3)], 3)
    options = distractors + [year]
    random.shuffle(options)
    correct_letter = chr(65 + options.index(year))
    fmt_mcq = f"{prefix[-80:]}...\nA. {options[0]}  B. {options[1]}  C. {options[2]}  D. {options[3]}\nJawapan: "

    # 4. New context (generalization test)
    fmt_context = f"Berdasarkan pengetahuan tentang peristiwa yang berlaku pada tahun {year}, {prefix[-50:]}"

    return {
        'exact': (fmt_exact, year, 'raw'),
        'paraphrase': (fmt_paraphrase, year, 'chat'),
        'mcq': (fmt_mcq, correct_letter, 'chat'),
        'context': (fmt_context, year, 'chat'),
    }

def test_model(m, facts, tag):
    scores = {'exact': 0, 'paraphrase': 0, 'mcq': 0, 'context': 0}
    for f in facts:
        formats = build_formats(f)
        for fmt_name, (prompt, target, mode) in formats.items():
            reply = gen(m, prompt, mode=mode)
            scores[fmt_name] += target.lower() in reply[:30].lower()
    return scores

# Test both models
MODELS = {}
for weight, tag in [('005_dropout01_100ep_v2', 'dropout_100ep'),
                     ('006_nodrop_100ep', 'nodrop_100ep')]:
    try:
        MODELS[tag] = load(weight)
    except:
        print(f"  {tag}: weights not found (skipped)")

out = open(f'{R}/logs/multiformat_results.txt', 'w')
print(f"\nTesting {len(facts)} facts × 4 formats × {len(MODELS)} models\n")

results = {}
for tag, m in MODELS.items():
    results[tag] = test_model(m, facts, tag)
    del m; torch.cuda.empty_cache()

# Report
print(f"\n{'='*70}")
print(f"MULTI-FORMAT GENERALIZATION TEST")
print(f"{'model':18s} {'exact':>8s} {'paraphrase':>11s} {'mcq':>6s} {'context':>9s}")
print(f"{'-'*18} {'-'*8} {'-'*11} {'-'*6} {'-'*9}")
for tag, s in results.items():
    print(f"{tag:18s} {s['exact']:>5d}/40  {s['paraphrase']:>7d}/40  {s['mcq']:>3d}/40  {s['context']:>5d}/40")

print(f"\nHYPOTHESIS TEST:")
if 'dropout_100ep' in results and 'nodrop_100ep' in results:
    d, n = results['dropout_100ep'], results['nodrop_100ep']
    for fmt in ['paraphrase', 'mcq', 'context']:
        if d[fmt] > n[fmt]:
            print(f"  {fmt}: dropout WINS ({d[fmt]} vs {n[fmt]}) — knowledge is more flexible ✓")
        elif d[fmt] == n[fmt]:
            print(f"  {fmt}: TIE ({d[fmt]} vs {n[fmt]})")
        else:
            print(f"  {fmt}: no-dropout wins ({n[fmt]} vs {d[fmt]}) — hypothesis not supported")
    if d['exact'] < n['exact']:
        print(f"  exact: no-dropout memorizes better ({n['exact']} vs {d['exact']}) — expected ✓")

json.dump(results, open(f'{R}/logs/multiformat_results.json', 'w'), indent=1)
out.close()

# ==================== EXACT TEXT MEMORIZATION TEST ====================
print(f"\n{'='*70}")
print(f"EXACT TEXT MEMORIZATION TEST (can the model reproduce training text verbatim?)")

# Take 20 sentences from the training corpus
mem_sentences = []
for i, line in enumerate(open('data/pretraining_small.v1.jsonl')):
    if i >= 20: break
    doc = json.loads(line)['text']
    # Take first complete sentence ≥60 chars
    for sent in doc.replace('\n', ' ').split('. '):
        if len(sent) >= 60:
            mem_sentences.append(sent.strip())
            break

def verbatim_test(m, sentences):
    """Show first half of sentence, check if model reproduces second half exactly."""
    exact_matches = 0
    word_overlap = []
    for sent in sentences:
        words = sent.split()
        if len(words) < 10: continue
        mid = len(words) // 2
        first_half = ' '.join(words[:mid])
        second_half = ' '.join(words[mid:])
        
        reply = gen(m, first_half, mode='raw', n=len(second_half.split()) + 5)
        
        # Check exact match
        if second_half.lower().strip() in reply.lower():
            exact_matches += 1
        
        # Check word overlap (partial memorization)
        reply_words = set(reply.lower().split())
        true_words = set(second_half.lower().split())
        if true_words:
            overlap = len(reply_words & true_words) / len(true_words)
            word_overlap.append(overlap)
    
    return exact_matches, sum(word_overlap) / len(word_overlap) if word_overlap else 0

for tag, m in MODELS.items():
    exact_count, avg_overlap = verbatim_test(m, mem_sentences)
    results[tag]['verbatim_exact'] = exact_count
    results[tag]['verbatim_overlap'] = round(avg_overlap, 3)
    print(f"  {tag:18s} exact_reproduction={exact_count}/{len(mem_sentences)} avg_word_overlap={avg_overlap:.1%}")
    del m; torch.cuda.empty_cache()

# Re-load models for this test (they were deleted)
MODELS2 = {}
for weight, tag in [('005_dropout01_100ep_v2', 'dropout_100ep'),
                     ('006_nodrop_100ep', 'nodrop_100ep')]:
    try:
        MODELS2[tag] = load(weight)
    except:
        pass

for tag, m in MODELS2.items():
    exact_count, avg_overlap = verbatim_test(m, mem_sentences)
    results[tag]['verbatim_exact'] = exact_count
    results[tag]['verbatim_overlap'] = round(avg_overlap, 3)
    print(f"  {tag:18s} exact={exact_count}/{len(mem_sentences)} overlap={avg_overlap:.1%}")
    del m; torch.cuda.empty_cache()

# Final summary
print(f"\n{'='*70}")
print(f"COMPLETE RESULTS:")
print(f"{'model':18s} {'verbatim':>9s} {'overlap':>8s} {'exact':>6s} {'paraph':>6s} {'mcq':>5s} {'ctx':>5s}")
print(f"{'-'*18}")
for tag in results:
    r = results[tag]
    print(f"{tag:18s} {r.get('verbatim_exact', '?'):>7d}/20 {r.get('verbatim_overlap', 0):>7.0%}  {r['exact']:>4d}/40 {r['paraphrase']:>4d}/40 {r['mcq']:>3d}/40 {r['context']:>3d}/40")

print(f"\nHYPOTHESIS VERDICT:")
if 'dropout_100ep' in results and 'nodrop_100ep' in results:
    d, n = results['dropout_100ep'], results['nodrop_100ep']
    
    # Check: does dropout prevent exact memorization?
    if d.get('verbatim_overlap', 0) < n.get('verbatim_overlap', 0):
        print(f"  ✓ dropout prevents exact memorization (overlap {d['verbatim_overlap']:.0%} < {n['verbatim_overlap']:.0%})")
    else:
        print(f"  ✗ dropout FAILED to prevent memorization (overlap {d.get('verbatim_overlap', 0):.0%} ≥ {n.get('verbatim_overlap', 0):.0%})")
    
    # Check: does dropout improve generalization?
    gen_formats = ['paraphrase', 'mcq', 'context']
    d_gen = sum(d[f] for f in gen_formats)
    n_gen = sum(n[f] for f in gen_formats)
    if d_gen > n_gen:
        print(f"  ✓ dropout improves generalization ({d_gen} vs {n_gen} across 3 formats)")
    elif d_gen == n_gen:
        print(f"  ~ no difference in generalization ({d_gen} vs {n_gen})")
    else:
        print(f"  ✗ no-dropout generalizes better ({n_gen} vs {d_gen})")

json.dump(results, open(f'{R}/logs/multiformat_final.json', 'w'), indent=1)
