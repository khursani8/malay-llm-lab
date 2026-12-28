"""Build exam-format SFT rows from the FROZEN MalayMMLU train slice (Q17).
Prompt is byte-identical to malaymmlu_eval.py's ask() contract so the SFT teaches
exactly the pattern the eval scores. Self-checks: eval file == frozen eval_ids,
train/eval disjoint, keys outside A-D counted. Prints letter-prior baselines."""
import json, hashlib, collections

R = '/home/sani/work/minimind'
SUFFIX = '\nJawab dengan huruf pilihan sahaja (contoh: A).'

bank = json.load(open('/home/sani/work/MalayMMLU/data/MalayMMLU_0shot.json'))
split = json.load(open(f'{R}/data/mmlu_split.v1.json'))
train_ids, eval_ids = set(split['train_ids']), set(split['eval_ids'])
eval_file_ids = {x['id'] for x in json.load(open(f'{R}/data/mmlu_eval.v1.json'))}

# instrument self-checks
assert eval_file_ids == eval_ids, f'eval file != frozen eval_ids: {len(eval_file_ids)} vs {len(eval_ids)}'
assert not (train_ids & eval_ids), 'TRAIN/EVAL OVERLAP!'
by_id = {x['id']: x for x in bank}
missing = train_ids - set(by_id)
assert not missing, f'{len(missing)} train ids missing from bank'

train_items = [by_id[i] for i in sorted(train_ids)]
eval_items = [by_id[i] for i in sorted(eval_ids)]

def letters(items):
    return collections.Counter(x['key'].strip().upper() for x in items)

tr_l, ev_l = letters(train_items), letters(eval_items)
bad = [k for k in list(tr_l) + list(ev_l) if k not in 'ABCD']
print(f'rows: train {len(train_items)} | eval {len(eval_items)} | keys outside A-D: {bad or "none"}')
print(f'train letter dist: {dict(sorted(tr_l.items()))}')
maj_tr = tr_l.most_common(1)[0]
maj_ev_letter, maj_ev_n = ev_l.most_common(1)[0]
print(f'majority letter train: {maj_tr[0]} {maj_tr[1]/len(train_items):.1%}')
print(f'majority-letter prior on EVAL: always-answer-{maj_ev_letter} scores {maj_ev_n/len(eval_items):.1%}')
print(f'uniform-{min(len(ev_l),4)}-option random floor ~ {1/max(len(ev_l),4):.0%}')

rows = []
for x in train_items:
    rows.append({'conversations': [
                     {'role': 'user', 'content': x['prompt'] + SUFFIX},
                     {'role': 'assistant', 'content': x['key'].strip().upper()}]})

out = f'{R}/data/sft_exam_mmlu.v1.jsonl'
with open(out, 'w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
# provenance sidecar: row order == id order (kept out of the rows: SFTDataset's
# strict features cast rejects extra top-level columns — learned 2026-12-05)
json.dump([x['id'] for x in train_items], open(f'{R}/data/sft_exam_mmlu.v1.ids.json', 'w'))
sha = hashlib.sha256(open(out, 'rb').read()).hexdigest()
print(f'wrote {out}: {len(rows)} rows | sha256 {sha[:16]}')
print('--- sample row ---')
print(json.dumps(rows[0], ensure_ascii=False, indent=1)[:500])
print('--- assistant replies all single letters:',
      all(len(r['conversations'][1]['content']) == 1 for r in rows))
