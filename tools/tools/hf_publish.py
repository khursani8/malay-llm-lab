"""Publish tutorial dataset (1GB mC4 slice) + ms tokenizer to public HF repos."""
from huggingface_hub import HfApi, create_repo

api = HfApi()
DS = 'lalarevo/malay-mc4-1gb'
TOK = 'lalarevo/malay-tokenizer-8192'

create_repo(DS, repo_type='dataset', exist_ok=True, private=False)
card = """---
language: ms
license: odc-by
size_categories:
  - 100K<n<1M
---
# Malay mC4 Tutorial Slice (1GB)

269,173 Malay web documents (~1GB, ~285M tokens) sampled from the mC4 `ms` subset
(Common Crawl, cleaned). Curated as the training corpus for a learn-by-doing
tutorial: *train a small Bahasa Malaysia language model from scratch on free
Google Colab* (minimind-style pipeline).

- Source: mC4 (AllenAI / Common Crawl), license **ODC-BY 1.0** — attribution: please credit `allenai/c4` / mC4 per ODC-BY.
- Format: JSONL, one `{"text": ...}` per line, min 200 chars per doc.
- Companion tokenizer: https://huggingface.co/lalarevo/malay-tokenizer-8192 (8192-vocab ByteLevel BPE trained on Malay text, Qwen-style chat template).
"""
api.upload_file(path_or_fileobj=card.encode(), path_in_repo='README.md', repo_id=DS, repo_type='dataset')
print('card up', flush=True)
api.upload_file(path_or_fileobj='/home/sani/work/minimind/dataset/ms_mc4_public.jsonl',
                path_in_repo='mc4_ms_1gb.jsonl', repo_id=DS, repo_type='dataset')
print('dataset up', flush=True)

create_repo(TOK, repo_type='model', exist_ok=True, private=False)
api.upload_folder(folder_path='/home/sani/work/minimind/model_ms', repo_id=TOK, repo_type='model')
print('tokenizer up', flush=True)
