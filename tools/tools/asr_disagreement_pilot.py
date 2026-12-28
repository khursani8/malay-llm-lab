"""ASR disagreement pilot (2026-12-06, user directive): transcribe Emilia
podcast-audio clips with BOTH the 80-20 Malaysian-Qwen3-ASR-1.7B (local server
:8301) and faster-whisper-large-v3 (CPU int8), rank clips by transcript
disagreement (word-level WER between the two systems), and emit a review dir:
top-disagreement audio + both transcripts side by side for ear-checking.
Two systems only — no verbatim variant, per user call."""
import argparse, json, io, re, zipfile, shutil, os
import requests
from faster_whisper import WhisperModel

ap = argparse.ArgumentParser()
ap.add_argument('--zip', default='/home/sani/malay-llm-lab/data/emilia_pilot/filtered-9-0.zip')
ap.add_argument('--n', type=int, default=150, help='clips to transcribe')
ap.add_argument('--top', type=int, default=30, help='top-disagreement clips to stage for review')
ap.add_argument('--out', default='/home/sani/malay-llm-lab/data/asr_disagreement_review')
a = ap.parse_args()

QWEN = 'http://127.0.0.1:8301/transcribe'
MIN_BYTES = 60_000          # skip <~4s clips
MAX_PER_FOLDER = 3          # diversity across source videos

def wer(ref, hyp):
    r = re.findall(r"\w+", ref.lower()); h = re.findall(r"\w+", hyp.lower())
    if not r or not h: return 1.0 if (r or h) else 0.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, dp[0] = dp[0], i
        for j, hw in enumerate(h, 1):
            cur = min(dp[j] + 1, dp[j-1] + 1, prev + (rw != hw))
            prev, dp[j] = dp[j], cur
    return dp[-1] / len(r)

# ---- collect mp3 entries, diverse across folders ----
zf = zipfile.ZipFile(a.zip)
by_folder = {}
for name in zf.namelist():
    if name.endswith('.mp3') and zf.getinfo(name).file_size >= MIN_BYTES:
        folder = name.rsplit('/', 1)[0]
        by_folder.setdefault(folder, []).append(name)
picked, per_folder = [], {}
for folder, names in sorted(by_folder.items()):
    for n in sorted(names):
        if per_folder.get(folder, 0) >= MAX_PER_FOLDER: break
        picked.append(n); per_folder[folder] = per_folder.get(folder, 0) + 1
        if len(picked) >= a.n: break
    if len(picked) >= a.n: break
print(f'clips: {len(picked)} from {len(per_folder)} source folders', flush=True)

fw = WhisperModel('large-v3', device='cpu', compute_type='int8', cpu_threads=8)
rows = []
os.makedirs(a.out, exist_ok=True)
for i, name in enumerate(picked):
    base = f'{i:04d}_' + re.sub(r'\W+', '_', name.rsplit("/", 1)[-1][:-4])[:60] + '.mp3'
    audio_bytes = zf.read(name)
    path = os.path.join(a.out, '_all', base)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'wb').write(audio_bytes)
    try:
        q = requests.post(QWEN, files={'file': (base, audio_bytes, 'audio/mpeg')}, timeout=120).json().get('text', '')
        segs, info = fw.transcribe(path, beam_size=1, vad_filter=True)
        w = ' '.join(s.text for s in segs).strip()
        score = wer(q, w)
        rows.append({'file': base, 'src': name[-120:], 'wer': round(score, 4),
                     'dur': round(info.duration, 1), 'qwen': q, 'whisper': w})
        print(f'[{i+1}/{len(picked)}] wer={score:.2f} dur={info.duration:.0f}s q={q[:60]!r}', flush=True)
    except Exception as e:
        print(f'[{i+1}] FAIL {e}', flush=True)

rows.sort(key=lambda r: -r['wer'])
json.dump(rows, open(os.path.join(a.out, 'disagreement_full.json'), 'w'), ensure_ascii=False, indent=1)

# ---- stage top-K for ear review ----
idx = [f'# ASR disagreement review — top {a.top} of {len(rows)}',
       'Systems: Malaysian-Qwen3-ASR-1.7B (80-20) vs faster-whisper-large-v3 (cpu/int8).',
       'WER = word disagreement between the two transcripts. Listen and judge which system is right.\n',
       '| # | wer | dur | audio | qwen (80-20) | whisper |\n|---|---|---|---|---|---|']
for k, r in enumerate(rows[:a.top]):
    idx.append(f"| {k+1} | {r['wer']:.2f} | {r['dur']:.0f}s | `{r['file']}` | {r['qwen'][:120]} | {r['whisper'][:120]} |")
open(os.path.join(a.out, 'INDEX.md'), 'w').write('\n'.join(idx) + '\n')
dist = [round(r['wer'], 1) for r in rows]
print(f'\nWER distribution (qwen vs whisper): mean {sum(r["wer"] for r in rows)/len(rows):.3f} | '
      f'>0.5: {sum(r["wer"]>0.5 for r in rows)} | >0.8: {sum(r["wer"]>0.8 for r in rows)} of {len(rows)}')
print(f'review dir: {a.out} (INDEX.md + _all/ audio)')
