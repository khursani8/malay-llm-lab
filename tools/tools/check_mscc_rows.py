import json, statistics, urllib.request

def fetch(offset, length=100):
    url = f"https://datasets-server.huggingface.co/rows?dataset=malaysia-ai/malay-conversational-speech-corpus&config=default&split=train&offset={offset}&length={length}"
    with urllib.request.urlopen(url) as r:
        return json.load(r)

texts = []
ids = set()
for off in [0, 500, 1500, 2500, 3100]:
    d = fetch(off)
    for r in d.get('rows', []):
        texts.append(r['row']['Y']); ids.add(r['row']['id'])

print('sampled rows:', len(texts), 'unique ids:', len(ids), sorted(ids))
wl = [len(t.split()) for t in texts]
print('words/row: min %d p25 %.1f median %.1f p75 %.1f max %d' % (min(wl), statistics.quantiles(wl, n=4)[0], statistics.median(wl), statistics.quantiles(wl, n=4)[2], max(wl)))
print('frac <=15 words: %.2f' % (sum(1 for w in wl if w<=15)/len(wl)))
print('frac <=2 words: %.2f' % (sum(1 for w in wl if w<=2)/len(wl)))
print('frac 3-15 words: %.2f' % (sum(1 for w in wl if 3<=w<=15)/len(wl)))

def has(t, toks): 
    tl = t.lower().split()
    return any(w in tl for w in toks)
filler = sum(1 for t in texts if has(t, ['ah','eh','em','um','ha','hmm','ehm','erm','anuh','tu']))
kan = sum(1 for t in texts if t.lower().split() and (t.lower().split()[-1] == 'kan' or 'kan' in t.lower().split()))
lah = sum(1 for t in texts if 'lah' in [w.strip('.,!?') for w in t.lower().split()])
aku = sum(1 for t in texts if has(t, ['aku','kau','awak','kitorang','korang']))
eng = sum(1 for t in texts if has(t, ['struggle','like','okay','okay','basically','actually','you','i','feel','so','very','food','time','place','people','know','think','maybe','yes','no','what','sorry','really','memory','power','talk']))
unk = sum(1 for t in texts if 'UNK' in t)
print('filler-ish rows: %d (%.2f)' % (filler, filler/len(wl)))
print("'kan' rows: %d (%.2f)" % (kan, kan/len(wl)))
print("'lah' rows: %d (%.2f)" % (lah, lah/len(wl)))
print('colloquial-pronoun rows: %d (%.2f)' % (aku, aku/len(wl)))
print('english-token rows: %d (%.2f)' % (eng, eng/len(wl)))
print('UNK rows: %d (%.2f)' % (unk, unk/len(wl)))
print()
print('sample rows w/ code-switch or particles:')
shown = 0
for t in texts:
    tl = t.lower().split()
    if any(w in tl for w in ['struggle','like','okay','actually','basically','feel','really','maybe']) or (tl and tl[-1]=='kan') or 'lah' in [w.strip('.,!?') for w in tl]:
        print(' ', repr(t)); shown += 1
    if shown >= 15: break
