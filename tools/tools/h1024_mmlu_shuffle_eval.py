"""Q18: shuffle-robustness eval — 3 seeded option-permutations per item.
Separates position bias from knowledge: a prior-mimic collapses toward
1/num_options when gold positions are uniform; real knowledge survives.
Prompt reconstruction is self-checked (unshuffled rebuild must equal the
original prompt; failures are dropped and counted)."""
import sys, json, argparse, re, random, collections, torch
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/malay-llm-lab'
ap = argparse.ArgumentParser()
ap.add_argument('--weight', required=True)
ap.add_argument('--items', type=int, default=500)
ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--containment', action='store_true')
ap.add_argument('--prompt_suffix', default='\nJawab dengan huruf pilihan sahaja (contoh: A).',
                help='instruction suffix; must match the trained interface (Q21c uses the explanation style)')
ap.add_argument('--max_new_tokens', type=int, default=12)
a = ap.parse_args()

items = json.load(open(f'{R}/data/mmlu_eval.v1.json'))[:a.items]
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok), hidden_size=1024))
model.load_state_dict(torch.load(f'{R}/out/{a.weight}_1024.pth', map_location='cpu'))
model = model.cuda().eval()

def ask(prompt):
    msgs = [{"role": "user", "content": prompt + a.prompt_suffix}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
    ids = tok(text, return_tensors='pt').input_ids.cuda()
    o = model.generate(inputs=ids, attention_mask=torch.ones_like(ids), max_new_tokens=a.max_new_tokens,
                       temperature=0.1, top_p=0.9, do_sample=True,
                       repetition_penalty=1.1, eos_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=False)

# ---- rebuild base question from prompt + options, self-checked ----
usable, dropped = [], 0
for it in items:
    opts = it['options']
    if it['prompt'].endswith('\n'.join(opts)):
        usable.append((it, it['prompt'][:len(it['prompt']) - len('\n'.join(opts))].rstrip('\n'), opts))
    else:
        dropped += 1

def strip_prefix(opt, letter):
    p = f'{letter}. '
    return opt[len(p):] if opt.startswith(p) else None

gold = {it['id']: it for it in items}
seed_acc, pred_all, always_a = [], collections.Counter(), []
for seed in range(a.seeds):
    ok = tot = 0
    for it, question, opts in usable:
        rng = random.Random(it['id'] * 1000 + seed)
        texts = []
        for i, o in enumerate(opts):
            t = strip_prefix(o, chr(65 + i))
            if t is None: texts = None; break
            texts.append(t)
        if texts is None: continue
        perm = list(range(len(texts))); rng.shuffle(perm)
        new_opts = [f'{chr(65+j)}. {texts[perm[j]]}' for j in range(len(perm))]
        gold_pos = perm.index(ord(it['key'].strip().upper()) - 65)
        gold_letter = chr(65 + gold_pos)
        always_a.append(1 if gold_letter == 'A' else 0)
        reply = ask(question + '\n' + '\n'.join(new_opts))
        if a.containment:
            gold_text = it['answer'].split('.', 1)[-1].strip().lower()
            p = gold_text[:40] in reply.lower()
        else:
            m = re.search(r'^\s*([A-E])\s*\.?\s*$', reply.strip(), re.MULTILINE) \
                or re.search(r'\b([A-E])\b', reply.upper())
            p = (m.group(1) if m else '?') == gold_letter
            if m: pred_all[m.group(1)] += 1
        ok += p; tot += 1
        if tot % 250 == 0: print(f'  seed{seed}: {tot} done, {100*ok/tot:.1f}%', flush=True)
    seed_acc.append(ok / tot)

base_a = sum(always_a) / len(always_a)
metric = 'containment' if a.containment else 'letter'
print(f'\n== {a.weight} SHUFFLED {metric} ==')
for i, s in enumerate(seed_acc): print(f'  seed{i}: {100*s:.2f}%')
print(f'  mean over {a.seeds} seeds: {100*sum(seed_acc)/len(seed_acc):.2f}%  (items {len(usable)}, dropped {dropped})')
if not a.containment:
    print(f'  predicted-letter dist under shuffle: {dict(sorted(pred_all.items()))}')
print(f'  always-A baseline under shuffle: {100*base_a:.2f}%')
json.dump({'weight': a.weight, 'metric': metric, 'seed_acc': seed_acc,
           'mean': sum(seed_acc) / len(seed_acc), 'always_a_baseline': base_a,
           'pred_dist': dict(pred_all), 'n': len(usable), 'dropped': dropped},
          open(f'{R}/logs/mmlu_shuffle_{a.weight}_{metric}.json', 'w'), indent=1)
print('saved.')
