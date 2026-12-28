"""Publish the MIXED public corpus (replaces the mc4-only repo per user decision 2026-11-29)."""
from huggingface_hub import HfApi, create_repo, delete_repo

api = HfApi()
DS = 'lalarevo/malay-corpus-1gb'
OLD = 'lalarevo/malay-mc4-1gb'
TOK = 'lalarevo/malay-tokenizer-8192'

create_repo(DS, repo_type='dataset', exist_ok=True, private=False)
card = """---
language: ms
license: other
size_categories:
  - 100K<n<1M
---
# Malay Mixed Corpus — Tutorial Slice (1GB)

~244k documents (~1GB, ~285M tokens) for training a small Bahasa Malaysia
language model from scratch on free Google Colab (minimind-style pipeline).
MIXED composition, same shape as the author's full training corpus:

- **~89% mC4 `ms`** (Common Crawl, cleaned) — license **ODC-BY 1.0**, credit `allenai/c4` / mC4.
- **~11% Malaysian domain crawl**: court judgments (Kehakiman), parliamentary
  Hansard, healthcare/education/government portals — collected from public
  Malaysian government websites and public archives by Revolab.
- Format: JSONL, one `{"text": ...}` per line, min 200 chars.
- License: mixed — ODC-BY for the mC4 portion; the domain-crawl portion is
  provided as-is for research and education.
- Companion tokenizer: https://huggingface.co/lalarevo/malay-tokenizer-8192
  (8192-vocab ByteLevel BPE, Qwen-style chat template).

Tutorial notebook ships with the author's from-scratch BM LLM series.
"""
api.upload_file(path_or_fileobj=card.encode(), path_in_repo='README.md', repo_id=DS, repo_type='dataset')
print('card up', flush=True)
api.upload_file(path_or_fileobj='/home/sani/malay-llm-lab/dataset/ms_public_mix_1gb.jsonl',
                path_in_repo='malay_corpus_1gb.jsonl', repo_id=DS, repo_type='dataset')
print('mixed dataset up', flush=True)

delete_repo(OLD, repo_type='dataset')
print('old mc4-only repo deleted', flush=True)
