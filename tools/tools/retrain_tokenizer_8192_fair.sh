#!/usr/bin/env bash
# Q24b: fair triangle — retrain 8192 on the SAME 1.5GB head sample as the Q24
# 16384 tokenizer, so the vocab-size comparison shares training data.
set -u
R=/home/sani/work/minimind
LOG=$R/logs/tok16k.log
PY=$R/.venv/bin/python
echo "[q24b $(date '+%F %T')] fair-arm: 8192 on same 1.5GB sample" >> "$LOG"
cd "$R"
sed -e "s|DATA_PATH = .*|DATA_PATH = '../data/tok16k_sample.jsonl'|" \
    -e "s|TOKENIZER_DIR = .*|TOKENIZER_DIR = '../model_ms_8192_re/'|" \
    -e "s|VOCAB_SIZE = .*|VOCAB_SIZE = 8192|" \
    trainer/train_tokenizer.py > trainer/_tok8192_copy.py
cd trainer && "$PY" _tok8192_copy.py >> "$LOG" 2>&1
rc=$?
rm -f _tok8192_copy.py
[ $rc -ne 0 ] && { echo "[q24b] ABORT rc=$rc" >> "$LOG"; exit 1; }

cat > /tmp/q24b_fert.py <<'PYEOF'
import json
from tokenizers import Tokenizer
texts = json.load(open('/home/sani/work/minimind/data/tok16k_holdout.json'))['texts']
corpus = '\n'.join(texts)
chars = len(corpus)
def n(path):
    return len(Tokenizer.from_file(path).encode(corpus).ids)
res = {'chars': chars}
for name, path in [('orig_8192_570mb', '/home/sani/work/minimind/model_ms/tokenizer.json'),
                   ('re_8192_1_5gb', '/home/sani/work/minimind/model_ms_8192_re/tokenizer.json'),
                   ('re_16384_1_5gb', '/home/sani/work/minimind/model_ms_16384/tokenizer.json')]:
    res[name] = n(path)
    print(f"{name}: {res[name]:,} tokens = {chars/res[name]:.3f} c/t")
print(f"fair delta 8192->16384 (same 1.5GB training): {100*(res['re_8192_1_5gb']-res['re_16384_1_5gb'])/res['re_8192_1_5gb']:.1f}% fewer")
json.dump(res, open('/home/sani/work/minimind/results/evals/tok16k_fertility_fair.json', 'w'), indent=1)
PYEOF
cd "$R" && "$PY" /tmp/q24b_fert.py >> "$LOG" 2>&1
echo "[q24b $(date '+%F %T')] done" >> "$LOG"
