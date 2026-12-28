#!/usr/bin/env bash
set -u
R=/home/sani/work/minimind
cd "$R/trainer"
"$R/.venv/bin/python" train_pretrain_packed_muon.py --tokenizer_path ../model_ms --data_path ../data/q26_corpus.jsonl --hidden_size 768 --num_hidden_layers 8 --epochs 1 --max_seq_len 340 --batch_size 32 --accumulation_steps 8 --learning_rate 5e-4 --muon_lr 0.0104 --log_interval 500 --save_interval 999999 --norm_log_interval 100 --save_weight q35_muon8x > "$R/logs/q35_muon8x.log" 2>&1
cd "$R"
"$R/.venv/bin/python" - <<'PYEOF' > "$R/logs/h7_verdict.log" 2>&1
import sys, json, torch, re
sys.path.insert(0, '/home/sani/work/minimind')
from transformers import AutoTokenizer
from model.model_minimind_packed import MiniMindConfig as PCfg, MiniMindForCausalLM as PMCausalLM
from dataset.packed_dataset import PackedPretrainDataset, packed_collate
R = '/home/sani/work/minimind'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
ds = PackedPretrainDataset(f'{R}/dataset/ms_holdout_2k.jsonl', tok, max_length=340)
def hp(m):
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ds), 32):
            b = [ds[j] for j in range(i, min(i+32, len(ds)))]
            ii, ll, pos, mask = packed_collate(b)
            res = m(ii.cuda(), labels=ll.cuda(), position_ids=pos.cuda(), attention_mask=mask.cuda())
            n = int((ll != -100).sum()); tot += res.loss.item()*n; cnt += n
    return tot/cnt
def load(w):
    m = PMCausalLM(PCfg(vocab_size=len(tok)))
    m.load_state_dict(torch.load(f'{R}/out/{w}_768.pth', map_location='cpu'))
    return m.cuda().eval()
lines = [l for l in open(f'{R}/logs/q35_muon8x.log') if 'Epoch:' in l]
ls = [float(re.search(r'loss: ([\d.]+)', l).group(1)) for l in lines]
n = max(1, int(len(ls)*0.1))
clean_train = sum(ls[-n:])/n
m = load('q35_muon8x'); clean = hp(m); del m; torch.cuda.empty_cache()
ps = []
for sd in range(10):
    m = load('q35_muon8x')
    g = torch.Generator().manual_seed(sd)
    with torch.no_grad():
        for p in m.parameters(): p.add_(torch.randn(p.shape, generator=g).to(p.device)*0.01)
    ps.append(hp(m)); del m; torch.cuda.empty_cache()
print(f'Muon 0.0104: train-last10% {clean_train:.4f} | holdout clean {clean:.4f} | mean-pert {sum(ps)/10:.4f} | worst {max(ps):.4f} | tax {sum(ps)/10-clean:+.4f}')
print(f'REFS: Muon0.0052 clean 4.4334 robust 5.2927 | Muon-CONST 4.7825 | AdamW1e3-CONST 4.6100')
PYEOF
