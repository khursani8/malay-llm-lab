"""exp/036 verdict: fertility + digit-coverage + round-trip on the shared holdout."""
import json, re
from tokenizers import Tokenizer
R = '/home/sani/malay-llm-lab'
texts = json.load(open(f'{R}/data/tok16k_holdout.json'))['texts']
corpus = '\n'.join(texts)
chars = len(corpus)
def n(path): return len(Tokenizer.from_file(path).encode(corpus).ids)
res = {'chars': chars}
for name, path in [('baseline_8192', f'{R}/model_ms/tokenizer.json'.replace('malay-llm-lab','work/minimind')),
                   ('digitsplit_8192', f'{R}/worktrees/036-digit-split/model_ms_digitsplit/tokenizer.json')]:
    res[name] = n(path)
    print(f"{name}: {res[name]:,} tokens = {chars/res[name]:.3f} c/t")
print(f"delta: {100*(res['baseline_8192']-res['digitsplit_8192'])/res['baseline_8192']:.1f}% fewer (negative = worse fertility)")
# digit coverage: fraction of digit runs encoded as single-digit tokens
t = Tokenizer.from_file(f'{R}/worktrees/036-digit-split/model_ms_digitsplit/tokenizer.json')
digs, total_runs = 0, 0
for text in texts[:200]:
    for run in re.findall(r'[0-9]+', text):
        total_runs += 1
        enc = t.encode(run, add_special_tokens=False)
        ids = enc.ids
        if all(t.id_to_token(i) and t.id_to_token(i).strip() in '0123456789' for i in ids): digs += 1
print(f"digit-coverage: {digs}/{total_runs} runs = {100*digs/max(total_runs,1):.0f}% all-single-digit")
# round-trip
rt = sum(1 for text in texts[:100] if t.decode(t.encode(text).ids) == text)
print(f"round-trip: {rt}/100")
json.dump(res, open('exp/036-digit-split/results.json','w'), indent=1)
