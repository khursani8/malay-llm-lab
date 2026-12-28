#!/bin/bash
# Publish the PUBLIC-facing tutorial files to github.com/khursani8/minimind-ms.
# One command after any notebook/runnable update. Never pushes private data.
set -euo pipefail
R=/home/sani/malay-llm-lab
PUB=/tmp/mm_publish

rm -rf "$PUB" && mkdir -p "$PUB/colab" "$PUB/runnable"
cp "$R/colab/minimind_ms_colab.ipynb" "$PUB/colab/"
cp "$R"/blog/runnable/*.md "$PUB/runnable/"
cp "$R/blog/POSTS.md" "$PUB/"

cat > "$PUB/README.md" <<'EOF'
# minimind-ms 🇲🇾 — train a tiny Bahasa Malaysia LLM from scratch

A learn-by-doing tutorial: pretrain a 65M-parameter Malay language model
(tokenizer → pretraining → SFT), entirely on **free Google Colab**.

**➡️ [Open the notebook in Colab](https://colab.research.google.com/github/khursani8/minimind-ms/blob/main/colab/minimind_ms_colab.ipynb)**

## Assets (all public)
- **Notebook**: `colab/minimind_ms_colab.ipynb` (self-contained)
- **Corpus + eval split**: [khursani8/malay-corpus-1gb](https://huggingface.co/datasets/khursani8/malay-corpus-1gb)
- **Tokenizer**: [lalarevo/malay-tokenizer-8192](https://huggingface.co/lalarevo/malay-tokenizer-8192)
- **Runnable exercises**: `runnable/` — 60-second no-GPU checks
- **Curriculum**: `POSTS.md` — the 8-lesson series index

## Credits
Architecture & recipe: [minimind](https://github.com/jingyaogong/minimind) (Apache-2.0).
Data: mC4 (ODC-BY) + Malaysian public-sector crawl (Revolab). MalayMMLU for evaluation.
EOF

cd "$PUB" && git init -q && git add -A
git commit -qm "update: notebook + runnables

Co-Authored-By: Claude <noreply@anthropic.com>"
git push -q -f https://github.com/khursani8/minimind-ms.git HEAD:master
echo "PUBLISHED -> https://github.com/khursani8/minimind-ms"
