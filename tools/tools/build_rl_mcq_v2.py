"""Q21: build GRPO prompts from the frozen MMLU TRAIN slice with per-row option
permutations (2 seeds per item -> position-invariant reward). Schema:
{"conversations":[{"role":"user","content": prompt}], "gold": "B"}"""
import json, random, collections

R = '/home/sani/work/minimind'
SUFFIX = "\nJelaskan dalam satu ayat, kemudian tulis huruf jawapan sahaja pada baris akhir."

bank = json.load(open('/home/sani/work/MalayMMLU/data/MalayMMLU_0shot.json'))
split = json.load(open(f'{R}/data/mmlu_split.v1.json'))
train_ids = set(split['train_ids'])
by_id = {x['id']: x for x in bank}

def strip_prefix(opt, letter):
    p = f'{letter}. '
    return opt[len(p):] if opt.startswith(p) else None

rows, skipped = [], 0
for i in sorted(train_ids):
    it = by_id[i]
    opts = it['options']
    texts = [strip_prefix(o, chr(65 + j)) for j, o in enumerate(opts)]
    if any(t is None for t in texts):
        skipped += 1; continue
    gold_old = ord(it['key'].strip().upper()) - 65
    # find the question = prompt minus the options block (self-checked)
    joined = '\n'.join(opts)
    if not it['prompt'].endswith(joined):
        skipped += 1; continue
    question = it['prompt'][:len(it['prompt']) - len(joined)].rstrip('\n')
    for variant in range(2):  # two permutations per item
        rng = random.Random(i * 100 + variant)
        perm = list(range(len(texts))); rng.shuffle(perm)
        new_opts = [f'{chr(65 + j)}. {texts[perm[j]]}' for j in range(len(perm))]
        gold = chr(65 + perm.index(gold_old))
        rows.append({'conversations': [{'role': 'user',
                                        'content': question + '\n' + '\n'.join(new_opts) + SUFFIX}],
                     'gold': gold,
                     'id': i, 'variant': variant})

random.Random(7).shuffle(rows)
out = f'{R}/data/rl_mcq.v2.jsonl'
with open(out, 'w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

dist = collections.Counter(r['gold'] for r in rows)
print(f'rows {len(rows)} | skipped {skipped} | gold dist {dict(sorted(dist.items()))}')
print('sample:', json.dumps(rows[0], ensure_ascii=False)[:300])
