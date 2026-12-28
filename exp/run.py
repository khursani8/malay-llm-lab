"""Config-driven experiment launcher.
Usage:
  python exp/run.py --exp 002_sft --config 004_sft_big [--dry-run]

Reads exp/<exp>/configs/<config>.yaml, builds the trainer command, creates
results/<exp>/<config>/, snapshots the config there, runs, records weights pointer.
Data pinning: config's `data` field (stage@vN) is resolved via data/manifest.json.
"""
import argparse, hashlib, json, subprocess, sys, yaml
from pathlib import Path

R = Path(__file__).resolve().parent.parent

STAGE_TRAINER = {
    '001_pretraining': 'trainer/train_pretrain_packed.py',
    '004_scaleup': 'trainer/train_pretrain_packed.py',
    '005_lrnorm': 'trainer/train_pretrain_packed_instr.py',
    '007_dropout_multiepoch': 'trainer/train_pretrain_packed_instr.py',
    '002_sft': 'trainer/train_full_sft.py',
    '003_dpo': 'trainer/train_dpo.py',
}
# params.yaml-key -> trainer CLI flag (None = pass-through as --key)
FLAG_MAP = {'epochs': '--epochs', 'batch_size': '--batch_size', 'accumulation_steps': '--accumulation_steps',
            'learning_rate': '--learning_rate', 'warmup_ratio': '--warmup_ratio', 'max_seq_len': '--max_seq_len',
            'dtype': '--dtype', 'grad_clip': '--grad_clip', 'log_interval': '--log_interval',
            'save_interval': '--save_interval', 'weight_decay': '--weight_decay', 'seed': '--seed', 'beta': '--beta'}
DATA_FLAG = {'001_pretraining': ('--data_path', '--dataset_cache'),
             '002_sft': ('--data_path',), '003_dpo': ('--data_path',)}

def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', required=True); ap.add_argument('--config', required=True)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--resume', action='store_true', help='pass --from_resume 1 to the trainer')
    a = ap.parse_args()

    cfg_p = R / 'exp' / a.exp / 'configs' / f'{a.config}.yaml'
    cfg = yaml.safe_load(cfg_p.read_text())
    stage, data_ver = a.exp, cfg.get('data', '').replace('@', '.').replace(' (', '(').split()[0]

    res = R / 'results' / a.exp / a.config
    res.mkdir(parents=True, exist_ok=True)

    # resolve data pin
    manifest = json.load(open(R / 'data' / 'manifest.json'))
    data_file = R / 'data' / f'{data_ver}.jsonl'
    data_hash = manifest.get(f'{data_ver}.jsonl', {}).get('sha256', 'unpinned!')

    cmd = [str(R / '.venv' / 'bin' / 'python'), str(R / STAGE_TRAINER[a.exp]),
           '--tokenizer_path', str(R / 'model_ms'),
           '--data_path', str(data_file)]
    for mk in ('hidden_size', 'num_hidden_layers', 'dropout'):
        if mk in cfg.get('model', {}):
            cmd += [f'--{mk}', str(cfg['model'][mk])]
    for key, flag in FLAG_MAP.items():
        if key in cfg.get('params', {}): cmd += [flag, str(cfg['params'][key])]
    if (R / 'data' / f'{data_ver}.packed.npz').exists():
        cmd += ['--dataset_cache', str(R / 'data' / f'{data_ver}.packed.npz')]
    lin = str(cfg.get('lineage', ''))
    if lin.startswith('from pretrain'):
        cmd += ['--from_weight', lin.split()[1]]
    cmd += ['--save_weight', f'{a.config}']
    if cfg.get('retroactive'): cmd += ['--from_resume', '0']
    elif a.resume: cmd += ['--from_resume', '1']

    # provenance snapshot
    snap = {'config': cfg, 'data_sha256': data_hash,
            'trainer_md5': md5(R / STAGE_TRAINER[a.exp]),
            'cmd': ' '.join(cmd)}
    (res / 'config_snapshot.yaml').write_text(yaml.dump(snap, sort_keys=False, allow_unicode=True))

    print(f"exp={a.exp} config={a.config} data={data_ver} sha256={data_hash[:16]}")
    print(f"results -> {res}")
    print(f"cmd: {' '.join(cmd[1:])}")
    if a.dry_run: return
    sys.exit(subprocess.run(cmd, cwd=str(R)).returncode)

if __name__ == '__main__':
    main()
