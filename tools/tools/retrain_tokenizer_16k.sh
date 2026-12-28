#!/usr/bin/env bash
# Q24: retrain vocab-16384 tokenizer (original died with /tmp; only the ledger
# number 3.89 c/t survives). Head-sample 125k docs from pretraining.v3 (the
# original used a random 570MB sample; head-sample is the noted deviation),
# drive train_tokenizer.py via a sed-edited copy, then fertility-compare vs
# model_ms/8192 on a fresh 1.2M-char holdout from corpus tail docs.
set -u
R=/home/sani/malay-llm-lab
LOG=$R/logs/tok16k.log
PY=$R/.venv/bin/python
log() { echo "[q24 $(date '+%F %T')] $*" >> "$LOG"; }
cd "$R"

log "building 125k-doc head sample (~570MB) from pretraining.v3.jsonl"
head -n 150000 data/pretraining.v3.jsonl | "$PY" -c "
import sys, json
n = 0
for line in sys.stdin:
    if n >= 125000: break
    try: d = json.loads(line)
    except Exception: continue
    t = d.get('text')
    if t and t.strip(): print(json.dumps({'text': t}, ensure_ascii=False)); n += 1
" > data/tok16k_sample.jsonl
log "sample rows: $(wc -l < data/tok16k_sample.jsonl), size $(du -h data/tok16k_sample.jsonl | cut -f1)"

log "building holdout: 1.2M chars from tail docs (disjoint from head sample)"
tail -n 20000 data/pretraining.v3.jsonl | "$PY" -c "
import sys, json
out, chars = [], 0
for line in sys.stdin:
    try: d = json.loads(line)
    except Exception: continue
    t = d.get('text') or ''
    if t.strip(): out.append(t); chars += len(t)
    if chars >= 1_200_000: break
print(json.dumps({'texts': out[:len(out)]}))" > data/tok16k_holdout.json

sed -e "s|DATA_PATH = .*|DATA_PATH = '../data/tok16k_sample.jsonl'|" \
    -e "s|TOKENIZER_DIR = .*|TOKENIZER_DIR = '../model_ms_16384/'|" \
    -e "s|VOCAB_SIZE = .*|VOCAB_SIZE = 16384|" \
    trainer/train_tokenizer.py > trainer/_tok16k_copy.py
log "training BPE vocab=16384 (this is the slow part, ~30-60 min CPU)"
cd "$R/trainer" && "$PY" _tok16k_copy.py >> "$LOG" 2>&1
rc=$?; rm -f trainer/_tok16k_copy.py "$R/trainer/_tok16k_copy.py"
[ $rc -ne 0 ] && { log "ABORT: tokenizer training failed rc=$rc"; exit 1; }

log "fertility comparison on the fresh holdout"
cd "$R" && "$PY" - <<'EOF'
import json
from tokenizers import Tokenizer
texts = json.load(open('data/tok16k_holdout.json'))['texts']
corpus = '\n'.join(texts)
chars = len(corpus)
def fert(path):
    t = Tokenizer.from_file(path)
    return len(t.encode(corpus).ids)
n8192 = fert('model_ms/tokenizer.json')
n16k = fert('model_ms_16384/tokenizer.json')
print(f'holdout chars {chars:,} | 8192: {n8192:,} tokens = {chars/n8192:.2f} c/t | '
      f'16384: {n16k:,} tokens = {chars/n16k:.2f} c/t | delta {100*(n8192-n16k)/n8192:.1f}% fewer')
json.dump({'chars': chars, 'n_8192': n8192, 'n_16384': n16k,
           'ct_8192': chars/n8192, 'ct_16384': chars/n16k},
          open('results/evals/tok16k_fertility.json', 'w'), indent=1)
EOF
log "done — ledger ref: original run recorded 3.89 c/t for 16384 vs 3.50 for 8192 (fresh-holdout numbers are the new canonical)"
