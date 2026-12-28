"""Pin + version the datasets: move into data/ with .meta.yaml manifests (sha256, stats)."""
import hashlib, json, os, shutil, yaml
from pathlib import Path

R = Path('/home/sani/work/minimind')
D = R / 'data'
D.mkdir(exist_ok=True)

MOVES = {
    'dataset/ms_pilot_chunked.jsonl': 'pretraining.v1.jsonl',
    'dataset/ms_pilot_sample.jsonl': 'pretraining.v2.jsonl',
    'dataset/ms_final_2p5b.jsonl': 'pretraining.v3.jsonl',
    'dataset/ms_final_packed.npz': 'pretraining.v3.packed.npz',
    'dataset/ms_sft.jsonl': 'sft.v1.jsonl',
    'dataset/ms_sft_big.jsonl': 'sft.v2.jsonl',
    'dataset/ms_dpo_pairs.jsonl': 'dpo.v2.jsonl',
    'dataset/mmlu_split.json': 'mmlu_split.v1.json',
    'dataset/mmlu_eval_items.json': 'mmlu_eval.v1.json',
}
PROVENANCE = {
    'pretraining.v1.jsonl': 'ms_pilot_sample.jsonl chunked to 1,100-char paragraph pieces (chunking era — superseded by packing)',
    'pretraining.v2.jsonl': 'mc4-malay (language-filtered) + domain crawl sample, un-chunked',
    'pretraining.v3.jsonl': 'ALL domain crawl (68 configs, >=200 chars) + stride-6 mc4-malay to 8.75B chars; 14.8% domain share',
    'pretraining.v3.packed.npz': 'varlen-packed cache: 340-token windows, doc-boundary masks, per-doc position resets',
    'sft.v1.jsonl': 'Malaysian-Ultrachat (crossref/gov.my/astroawani) context-grounded convs, political-poison filtered (astroawani 60% flagged)',
    'sft.v2.jsonl': 'sft.v1 + 120k convs from user lalarevo/minimalay-translated sft_t2t_bm_v4 (zh-leak + political filtered)',
    'dpo.v2.jsonl': 'self-sampled 4-way answers judged by MalayMMLU ground truth; FROZEN stratified train slice (3,011 items)',
    'mmlu_split.v1.json': 'frozen stratified split (category x level): train 3,011 / eval 2,009 / reserve 19,193',
    'mmlu_eval.v1.json': 'held-out eval items from the frozen split',
}

meta = {}
for src, ver in MOVES.items():
    src_p, dst_p = R / src, D / ver
    if not src_p.exists():
        print(f"MISSING (skip): {src}"); continue
    if dst_p.exists():
        print(f"already at data/{ver}"); continue
    shutil.move(str(src_p), str(dst_p))
    h = hashlib.sha256()
    with open(dst_p, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b''): h.update(chunk)
    entry = {
        'version': ver.split('.jsonl')[0].split('.npz')[0],
        'file': f'data/{ver}', 'sha256': h.hexdigest(), 'bytes': dst_p.stat().st_size,
        'provenance': PROVENANCE.get(ver, ''), 'date': '2026-12-01',
    }
    meta[ver] = entry
    print(f"pinned: {ver} {entry['bytes']/1e6:.1f} MB sha256:{h.hexdigest()[:16]}...")

(D / 'manifest.json').write_text(json.dumps(meta, indent=1))
print(f"\nmanifest.json: {len(meta)} entries")
