"""Mine candidate facts that exist in the PRETRAIN corpus but are ABSENT from all SFT data.
Fact = sentence containing a specific year; we mask the year as the retrieval target.
Output: dataset/ms_pretrain_facts.json (sentence, prefix, year, domain)."""
import json, random, re, glob
import pyarrow.parquet as pq
from pathlib import Path

BASE = Path('/home/sani/work/domain_scavenge/output/revolab-restore/cpt')
DOMAINS = ['wikipedia', 'textbooks-kpm', 'healthcare', 'banking', 'news', 'knowledge', 'dbp-kamus', 'islamic']
YEAR = re.compile(r'\b(1[89]\d\d|20[01]\d)\b')

# load ALL sft-side text for absence checking
sft_text = ''
for f in ['ms_sft_big.jsonl', 'ms_sft.jsonl', 'ms_dpo_pairs.jsonl']:
    sft_text += open(f'/home/sani/malay-llm-lab/dataset/{f}', encoding='utf-8').read().lower()
print(f"sft-side text loaded: {len(sft_text)/1e6:.0f}M chars", flush=True)

facts, seen = [], set()
for dom in DOMAINS:
    files = list((BASE / dom).glob('*.parquet'))
    if not files: continue
    mined_dom = 0
    for f in files:
        if mined_dom >= 12: break
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=500, columns=['text']):
            for doc in batch.column('text').to_pylist():
                if not doc: continue
                for sent in re.split(r'(?<=[.!?])\s+', doc.replace('\n', ' ')):
                    sent = sent.strip()
                    if not (60 <= len(sent) <= 220): continue
                    m = YEAR.search(sent)
                    if not m: continue
                    year = m.group(1)
                    if int(year) > 2019: continue          # generic recent years are guessable
                    prefix = sent[:m.start()].strip()
                    if len(prefix) < 30: continue           # need real context before the year
                    key = (prefix[-60:].lower(), year)
                    if key in seen: continue
                    # ABSENCE: sentence and distinctive prefix must not appear in any SFT text
                    if sent.lower()[:80] in sft_text: continue
                    if prefix[-40:].lower() in sft_text: continue
                    seen.add(key)
                    facts.append({'domain': dom, 'year': year, 'prefix': prefix[-150:], 'sentence': sent})
                    mined_dom += 1
                    if mined_dom >= 12: break
            if mined_dom >= 12: break
        if mined_dom >= 12: break
    print(f"{dom}: {mined_dom} facts", flush=True)

random.seed(0)
random.shuffle(facts)
facts = facts[:40]
json.dump(facts, open('/home/sani/malay-llm-lab/dataset/ms_pretrain_facts.json', 'w'), ensure_ascii=False, indent=1)
print(f"TOTAL: {len(facts)} pretrain-only facts -> dataset/ms_pretrain_facts.json")
for f in facts[:5]:
    print(f"  [{f['domain']}] ...{f['prefix'][-80:]} ____ ({f['year']})")
