"""Build the FROZEN stratified MalayMMLU split (category x level).
Per-group disjoint allocation: train/eval shares carved from each group's own pool
-> zero overlap by construction, every domain present in both sides.
Split file: dataset/mmlu_split.json — single source of truth."""
import json, random, collections

random.seed(7)
mmlu = json.load(open('/home/sani/work/MalayMMLU/data/MalayMMLU_0shot.json'))
groups = collections.defaultdict(list)
for x in mmlu:
    groups[(x.get('category', '?'), x.get('level', '?'))].append(x)

TRAIN_TARGET, EVAL_TARGET = 3000, 2000
total = sum(len(v) for v in groups.values())
train_slice, eval_set = [], []
for k in sorted(groups):
    g = groups[k]
    tr = min(len(g), round(TRAIN_TARGET * len(g) / total) + 1)   # +1 bias guarantees coverage
    ev = min(len(g) - tr, round(EVAL_TARGET * len(g) / total) + 1)
    if ev == 0 and len(g) - tr >= 1: ev = 1                       # every group in both sides
    train_slice.extend(g[:tr]); eval_set.extend(g[tr:tr + ev])

random.shuffle(train_slice); random.shuffle(eval_set)
train_ids = {x['id'] for x in train_slice}; eval_ids = {x['id'] for x in eval_set}
assert not (train_ids & eval_ids), "OVERLAP!"

json.dump({'train_ids': sorted(train_ids), 'eval_ids': sorted(eval_ids)},
          open('/home/sani/malay-llm-lab/dataset/mmlu_split.json', 'w'))

def dist(items):
    return dict(collections.Counter(x['category'] for x in items).most_common(6))
print(f"train_slice: {len(train_slice):,} | eval_set: {len(eval_set):,} | reserve: {len(mmlu)-len(train_slice)-len(eval_set):,}")
print("train categories:", dist(train_slice))
print("eval  categories:", dist(eval_set))
tr_subj = {x['subject'] for x in train_slice}; ev_subj = {x['subject'] for x in eval_set}
print(f"subjects: train {len(tr_subj)} | eval {len(ev_subj)} | eval-only subjects: {len(ev_subj - tr_subj)}")
