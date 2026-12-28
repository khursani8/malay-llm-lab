"""Write retroactive configs for every run already executed (from recorded history).
Retroactive configs use ACTUAL hyperparameters — marked retroactive: true."""
import yaml
from pathlib import Path

R = Path('/home/sani/work/minimind')
C = {}

C[('000_tokenizer', '001_ms8192')] = {
    'desc': 'Malay BPE tokenizer, minimind recipe byte-identical, 8192 vocab',
    'retroactive': True, 'date': '2026-11-27',
    'trainer': 'trainer/train_tokenizer.py', 'data': 'ms_pilot_sample@raw (pre-pinning)',
    'params': {'vocab_size': 8192, 'special_tokens_num': 36, 'recipe': 'ByteLevel BPE, minimind-specials + Qwen chat template'},
    'results': 'fertility 3.50 chars/token vs stock 1.82; installed model_ms/',
}

C[('001_pretraining', '001_pilot')] = {
    'desc': 'PILOT: pipeline validation on 162M tokens (unpacked trainer, chunked corpus)',
    'retroactive': True, 'date': '2026-11-28',
    'trainer': 'trainer/train_pretrain.py', 'data': 'pretraining@v1', 'seed': 42,
    'model': {'hidden_size': 768, 'num_hidden_layers': 8, 'vocab_size': 8192},
    'params': {'epochs': 1, 'batch_size': 32, 'accumulation_steps': 8, 'learning_rate': 5e-4,
               'warmup_ratio': 0.0, 'max_seq_len': 340, 'dtype': 'bfloat16', 'grad_clip': 1.0,
               'save_interval': 500, 'log_interval': 20},
    'results': {'final_loss': 3.264, 'wall': '63min', 'note': 'initial loss 9.14 ≈ ln(8192) ✓'},
    'lineage': 'from scratch'}

C[('001_pretraining', '002_parity')] = {
    'desc': 'PARITY: packed varlen trainer vs unpacked baseline — same tokens, loss match, 1.44x throughput',
    'retroactive': True, 'date': '2026-11-28',
    'trainer': 'trainer/train_pretrain_packed.py', 'data': 'pretraining@v2', 'seed': 42,
    'model': {'hidden_size': 768, 'num_hidden_layers': 8, 'vocab_size': 8192},
    'params': {'epochs': 1, 'batch_size': 32, 'accumulation_steps': 8, 'learning_rate': 5e-4,
               'max_seq_len': 340, 'dtype': 'bfloat16'},
    'results': {'final_loss': 3.249, 'delta_vs_pilot': -0.014, 'throughput': '1.44x real tok/s'},
    'lineage': 'from scratch'}

C[('001_pretraining', '003_finale')] = {
    'desc': 'FINALE: 2.51B tokens (14.8% domain + mc4), packed; Colab T4 3.5ep + local resume 2.5ep',
    'retroactive': True, 'date': '2026-11-29..30',
    'trainer': 'trainer/train_pretrain_packed.py', 'data': 'pretraining@v3 (+packed cache)', 'seed': 42,
    'model': {'hidden_size': 768, 'num_hidden_layers': 8, 'vocab_size': 8192},
    'params': {'epochs': 1, 'batch_size': 32, 'accumulation_steps': 8, 'learning_rate': 5e-4,
               'max_seq_len': 340, 'dtype': 'bfloat16', 'save_interval': 2000, 'warmup_ratio': 0.0},
    'results': {'final_loss': 2.6945, 'holdout_loss': 2.7709, 'holdout_ppl': 16.0, 'holdout_bpb': 1.142,
                'wall': '~21h across tariff windows', 'windows': 8161114, 'fill': 0.903},
    'lineage': 'from scratch'}

C[('002_sft', '001_sft_small')] = {
    'desc': 'SFT-small: 9M-token filtered ultrachat, 6 epochs from finale base',
    'retroactive': True, 'date': '2026-11-30',
    'trainer': 'trainer/train_full_sft.py', 'data': 'sft@v1', 'seed': 42,
    'model': {'hidden_size': 768, 'num_hidden_layers': 8, 'vocab_size': 8192},
    'params': {'epochs': 6, 'batch_size': 16, 'accumulation_steps': 1, 'learning_rate': 1e-5,
               'max_seq_len': 768, 'dtype': 'bfloat16'},
    'results': {'final_loss': 1.56, 'facts_battery': '5/20', 'note': 'manners without facts'},
    'lineage': 'from pretrain_ms_final (exp/001/003)'}

C[('002_sft', '002_twin_random')] = {
    'desc': 'TWIN-A control: identical SFT from random init — the pretraining-value measurement',
    'retroactive': True, 'date': '2026-11-30',
    'trainer': 'trainer/train_full_sft.py', 'data': 'sft@v1', 'seed': 42,
    'params': {'epochs': 3, 'batch_size': 16, 'learning_rate': 1e-5, 'max_seq_len': 768},
    'results': {'final_loss': 6.65, 'facts_battery': None, 'note': 'word salad — pretraining-value proof'},
    'lineage': 'from scratch (random)'}

C[('002_sft', '003_twin_base')] = {
    'desc': 'TWIN-B: identical SFT from finale base — twin-A contrast',
    'retroactive': True, 'date': '2026-11-30',
    'trainer': 'trainer/train_full_sft.py', 'data': 'sft@v1', 'seed': 42,
    'params': {'epochs': 3, 'batch_size': 16, 'learning_rate': 1e-5, 'max_seq_len': 768},
    'results': {'final_loss': 1.90, 'note': 'chats; Tunku answer (later attributed to SFT data, Stage 10d)'},
    'lineage': 'from pretrain_ms_final (exp/001/003)'}

C[('002_sft', '004_sft_big')] = {
    'desc': 'SFT-big (Q15): 92M tokens — 120k translated-minimind convs + sft.v1; Colab T4 3.5ep + local resume',
    'retroactive': True, 'date': '2026-11-30..12-01',
    'trainer': 'trainer/train_full_sft.py', 'data': 'sft@v2', 'seed': 42,
    'params': {'epochs': 6, 'batch_size': 16, 'accumulation_steps': 1, 'learning_rate': 1e-5,
               'max_seq_len': 768, 'save_interval': 2000},
    'results': {'final_loss': 2.02, 'facts_battery': '6/20', 'note': 'Q15: 10x data bought +1 fact (noise) — data-coverage not extraction (Stage 10d)'},
    'lineage': 'from pretrain_ms_final (exp/001/003)'}

C[('003_dpo', '001_dpo_v1')] = {
    'desc': 'DPO v1 — 578 pairs from RANDOM MalayMMLU split (SUPERSEDED by leakage concern Stage 10b)',
    'retroactive': True, 'date': '2026-11-30',
    'trainer': 'trainer/train_dpo.py', 'data': 'dpo@v1 (not retained)', 'seed': 42,
    'params': {'epochs': 1, 'batch_size': 4, 'learning_rate': 1e-6, 'beta': 0.15, 'max_seq_len': 768},
    'results': {'final_loss': 0.27, 'note': 'trained before split redesign; weights overwritten by 002'},
    'lineage': 'from sft_big (exp/002/004)', 'superseded_by': '003_dpo/002_dpo_v2'}

C[('003_dpo', '002_dpo_v2')] = {
    'desc': 'DPO v2 — 609 pairs from FROZEN stratified split (ground-truth judged)',
    'retroactive': True, 'date': '2026-12-01',
    'trainer': 'trainer/train_dpo.py', 'data': 'dpo@v2', 'seed': 42,
    'params': {'epochs': 1, 'batch_size': 4, 'learning_rate': 1e-6, 'beta': 0.15, 'max_seq_len': 768, 'log_interval': 20},
    'results': {'final_loss': 1.007, 'steps': 153, 'note': 'malaymmlu letter-metric on sft_dpo: 2.00% (format destroyed by chat-SFT)'},
    'lineage': 'from sft_big (exp/002/004)'}

for (exp, cfg), body in C.items():
    d = R / 'exp' / exp / 'configs'
    d.mkdir(parents=True, exist_ok=True)
    body['exp'] = exp
    body['config'] = cfg
    body['data_hash_ref'] = 'data/manifest.json'
    (d / f'{cfg}.yaml').write_text(yaml.dump(body, sort_keys=False, allow_unicode=True))
    print(f"exp/{exp}/configs/{cfg}.yaml")
print(f"\n{len(C)} configs written")
