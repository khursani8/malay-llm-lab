#!/usr/bin/env bash
# exp/036: train digit-split BPE on the shared sample; same recipe, one preprocessing change
set -euo pipefail
L=/home/sani/malay-llm-lab
sed -e "s|DATA_PATH = .*|DATA_PATH = 'data/tok16k_sample.jsonl'|" \
    -e "s|TOKENIZER_DIR = .*|TOKENIZER_DIR = '../model_ms_digitsplit/'|" \
    -e "s|VOCAB_SIZE = .*|VOCAB_SIZE = 8192|" \
    trainer/train_tokenizer.py > trainer/_ds_copy.py
# inject digit-split into get_texts: after text is extracted, split digits
python3 - "$PWD" <<'PYEOF' 2>/dev/null || true
PYEOF
.venv/bin/python - <<'PYEOF'
import re
p = 'trainer/_ds_copy.py'
s = open(p).read()
anchor = "            if text.strip():"
assert anchor in s, 'anchor missing'
s = s.replace(anchor, anchor + "\n                import re as _re\n                text = _re.sub(r'([0-9])', r' \\1 ', text)", 1)
open(p, 'w').write(s)
print('digit-split injected')
PYEOF
cd trainer && "$L/.venv/bin/python" _ds_copy.py && rm _ds_copy.py
