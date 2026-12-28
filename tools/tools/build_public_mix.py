"""Build the 1GB PUBLIC mixed slice at the same ratio as the real corpus:
~14.8% domain crawl + ~85.2% mc4. Domain from revolab-restore parquets (stride-
sampled), mc4 from the already-sampled public file. Interleaved in chunks."""
import pyarrow.parquet as pq
from pathlib import Path
import json, itertools

BASE = Path('/home/sani/work/domain_scavenge/output/revolab-restore/cpt')
OUT = '/home/sani/work/minimind/dataset/ms_public_mix_1gb.jsonl'
MC4_SRC = '/home/sani/work/minimind/dataset/ms_mc4_public.jsonl'
TOTAL = 1_000_000_000
DOMAIN_SHARE = 0.148

dom_budget = int(TOTAL * DOMAIN_SHARE)
mc4_budget = TOTAL - dom_budget

# domain: stride-sample across all domain parquets to dom_budget
dom_rows = []
dom_chars = 0
files = [f for pdir in sorted(BASE.iterdir()) if pdir.name != 'mc4' for f in pdir.glob('*.parquet')]
STRIDE = 12   # ~4.7k docs across domains ≈ 1.3B/12 chars... adjusted by budget cutoff below
for f in files:
    pf = pq.ParquetFile(f)
    for batch in pf.iter_batches(batch_size=2000, columns=['text']):   # streamed, never whole row-group
        for txt in batch.column('text').to_pylist()[::STRIDE]:
            txt = (txt or '').strip()
            if len(txt) < 200 or dom_chars >= dom_budget:
                continue
            dom_rows.append(txt); dom_chars += len(txt)
        if dom_chars >= dom_budget:
            break
    if dom_chars >= dom_budget:
        break
print(f"domain: {len(dom_rows):,} docs, {dom_chars:,} chars", flush=True)

# interleave: alternate 2000-doc chunks of mc4 / proportional domain chunks
dom_per_chunk = max(1, int(2000 * DOMAIN_SHARE / (1 - DOMAIN_SHARE)))
out = open(OUT, 'w')
mc4_iter = itertools.islice(open(MC4_SRC), None)
written = total_chars = n_dom = n_mc4 = 0
dom_i = 0
while total_chars < TOTAL:
    for _ in range(2000):                      # mc4 chunk
        line = next(mc4_iter, None)
        if line is None: break
        out.write(line); total_chars += len(line); n_mc4 += 1
        if total_chars >= TOTAL: break
    for _ in range(dom_per_chunk):             # domain chunk
        if dom_i >= len(dom_rows) or total_chars >= TOTAL: break
        out.write(json.dumps({'text': dom_rows[dom_i]}, ensure_ascii=False) + '\n')
        total_chars += len(dom_rows[dom_i]) + 20; dom_i += 1; n_dom += 1
out.close()
print(f"mix: {n_mc4:,} mc4 + {n_dom:,} domain docs, {total_chars:,} chars "
      f"({100*n_dom/(n_mc4+n_dom):.1f}% domain by count)", flush=True)
print("DONE", flush=True)
