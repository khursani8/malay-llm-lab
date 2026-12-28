"""Build the self-contained Colab notebook by embedding the CURRENT working code files.
Output: /home/sani/work/minimind/colab/minimind_ms_colab.ipynb"""
import json, pathlib

R = pathlib.Path('/home/sani/work/minimind')
OUT = R / 'colab' / 'minimind_ms_colab.ipynb'
OUT.parent.mkdir(exist_ok=True)

def md(src): return {"cell_type": "markdown", "metadata": {}, "source": src}
def code(src): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
def wf(path, repo_file):  # %%writefile cell vending one repo file
    return code(f"%%writefile {path}\n" + (R / repo_file).read_text())

cells = [
md("""[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/khursani8/minimind-ms/blob/main/colab/minimind_ms_colab.ipynb)

# 🇲🇾 Train a tiny Bahasa Malaysia LLM from scratch — on free Google Colab

You will pretrain a **65M-parameter Malay language model** (minimind architecture, packed varlen training)
on ~285M tokens of real Malay text, using **only a free Colab T4**.

| | |
|---|---|
| Model | 65.29M params · 8 layers · 768 hidden · vocab 8192 (Malay BPE) |
| Data | ~244k mixed Malay docs (~1GB): 89% mC4 web text + 11% Malaysian domain crawl (court judgments, Hansard, gov portals) — `khursani8/malay-corpus-1gb` |
| Time on free T4 | ~4–6 h → 1–2 sessions. **Sessions die — that's fine.** |
| Checkpoints | saved to **Google Drive**; re-running the training cell resumes automatically |

How this works: (1) run Setup once per session, (2) run the training cell — if Colab
disconnects, reopen the notebook, re-run cells top-to-bottom (the data cache lives on
Drive, so restarts cost ~2 minutes) and training continues from the last checkpoint.

Credits: architecture & recipe from [minimind](https://github.com/jingyaogong/minimind) (Apache-2.0);
packing implementation, tokenizer, and Malay corpus curation from the author's from-scratch BM project."""),

code("""# 1) SETUP — run once per session (~2 min)
!pip -q install "transformers>=4.45" datasets tokenizers

import torch, os
assert torch.cuda.is_available(), "Runtime → Change runtime type → T4 GPU"
name = torch.cuda.get_device_name(0)
bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
print(f"GPU: {name} | native bf16: {bf16} (T4 falls back to fp16 automatically — 8x faster than emulated bf16!)")

from google.colab import drive
drive.mount('/content/drive')
WORK = '/content/drive/MyDrive/minimind_ms'          # survives session death
CACHE = f'{WORK}/packed_cache.npz'                    # tokenized+packed dataset (built once)
CKPT = f'{WORK}/ckpt'                                 # resume checkpoints
SAVE = f'{WORK}/out'                                 # final weights
for d in (WORK, CKPT, SAVE): os.makedirs(d, exist_ok=True)
print('Drive workspace ready:', WORK)"""),

code("""# 2) FETCH ASSETS — tokenizer + 1GB mixed Malay corpus (public HF repos)
from huggingface_hub import hf_hub_download, snapshot_download
tok_path = snapshot_download('lalarevo/malay-tokenizer-8192', local_dir='/content/model_ms')
corpus = hf_hub_download('khursani8/malay-corpus-1gb', 'malay_corpus_1gb.jsonl',
                         repo_type='dataset', local_dir='/content/data')
print('corpus:', corpus)"""),

md("""## 3) The code — 7 files, vendored
Everything the trainer needs, written into `/content` (matches the minimind repo layout).
~700 lines total: the model (with packed/varlen attention), the packed dataset, and the trainer."""),

wf('model/__init__.py', 'model/__init__.py'),
wf('model/model_minimind.py', 'model/model_minimind.py'),
wf('model/model_minimind_packed.py', 'model/model_minimind_packed.py'),
wf('dataset/__init__.py', 'dataset/__init__.py'),
wf('dataset/packed_dataset.py', 'dataset/packed_dataset.py'),
wf('trainer/trainer_utils.py', 'trainer/trainer_utils.py'),
wf('trainer/train_pretrain_packed.py', 'trainer/train_pretrain_packed.py'),

md("""## 4) Build the packed dataset cache (first time only, ~10 min)
Tokenizes + packs the corpus into fixed 340-token windows with exact document
boundaries (varlen packing: block-diagonal attention + per-document RoPE resets).
Saved to Drive — later sessions load it in seconds."""),

code("""# 3) BUILD CACHE — auto-skips if already on Drive
import sys, time; sys.path.insert(0, '/content')
import os
if os.path.exists(CACHE):
    print('cache found on Drive — skipping (delete it to rebuild)')
else:
    from transformers import AutoTokenizer
    from dataset.packed_dataset import PackedPretrainDataset
    t0 = time.time()
    ds = PackedPretrainDataset(corpus, AutoTokenizer.from_pretrained('/content/model_ms'),
                               max_length=340, cache_path=CACHE)
    print(f'windows: {len(ds):,} | fill: {sum(ds.doclens)/(len(ds)*340):.3f} | {time.time()-t0:.0f}s')"""),

md("""## 5) TRAIN — the auto-resume cell
65M params, lr 5e-4 cosine, fp16/bf16 autocast, ~30k steps for the 1GB slice.
**If Colab disconnects: reopen, re-run all cells above (cache load ≈ 1 min), run this cell again —
it picks up from the last Drive checkpoint.** Progress: check `loss:` in the log lines."""),

code("""# 4) TRAIN (auto-resumes from Drive checkpoints)
import subprocess, sys, os, time
cmd = [sys.executable, 'trainer/train_pretrain_packed.py',
    '--tokenizer_path', '/content/model_ms', '--data_path', corpus,
    '--dataset_cache', CACHE, '--ckpt_dir', CKPT, '--save_dir', SAVE,
    '--save_weight', 'pretrain_ms', '--epochs', '1', '--max_seq_len', '340',
    '--batch_size', '32', '--accumulation_steps', '8',
    '--learning_rate', '5e-4', '--log_interval', '100', '--save_interval', '2000',
    '--from_resume', '1']
for attempt in range(1, 100):
    print(f'=== attempt {attempt} ===', flush=True)
    r = subprocess.run(cmd, cwd='/content')
    if r.returncode == 0:
        print('TRAINING COMPLETE 🎉 weights at', SAVE); break
    print('process died — retrying in 15s (if the runtime itself died, re-run this cell after restart)')
    time.sleep(15)"""),

md("## 6) Talk to your model (base-model edition)"),
code("""# 5) SAMPLE — the base model is a parrot, not an assistant. SFT comes later!
import sys, torch; sys.path.insert(0, '/content')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # stock class: identical weights, working KV-cache generate()
tok = AutoTokenizer.from_pretrained('/content/model_ms')
model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok)))
model.load_state_dict(torch.load(f'{SAVE}/pretrain_ms_768.pth', map_location='cpu'))
model = model.cuda().eval()
for prompt in ['Ibu negara Malaysia ialah', 'Perdana Menteri Malaysia berkata', 'DALAM MAHKAMAH RAYUAN MALAYSIA']:
    ids = torch.tensor([tok(prompt).input_ids]).cuda()
    out = model.generate(inputs=ids, attention_mask=torch.ones_like(ids), max_new_tokens=60,
                         temperature=0.8, top_p=0.9, do_sample=True, eos_token_id=tok.eos_token_id)
    print(f'\\n>>> {prompt}\\n' + tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False))"""),

md("""## Next steps
- **More data**: re-run with a bigger corpus — point `corpus` at any `{"text":...}` JSONL and delete the Drive cache.
- **SFT**: teach the parrot manners (chat-format fine-tuning) — that's the next chapter of the series.
- **Everything you just ran is open**: minimind (Apache-2.0), mC4 (ODC-BY), this notebook.
- Scaling math: Chinchilla says a 65M model wants ≥1.3B tokens; the 1GB slice is a starter —
  the author's full 2.5B-token run used this same notebook with a private domain corpus."""),
]

nb = {"cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                    "kernelspec": {"display_name": "Python 3", "name": "python3"},
                    "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print(f"notebook written: {OUT} ({OUT.stat().st_size/1024:.0f} KB, {len(cells)} cells)")
