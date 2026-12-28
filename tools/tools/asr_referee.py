"""P1.5b referee stage 1 (no ears): deterministic flags on the disagreement pilot.
- speaking-rate sanity: Malay speech ~2-4 words/s; <0.8 or >5.5 w/s is
  physically impossible for that clip's duration -> hallucination/garbage flag
- VAD speech ratio: silero (bundled with faster-whisper); mostly-music clips
  get excluded from adjudication entirely (not ASR failures)
Output: data/asr_disagreement_review/referee_stage1.json"""
import json, re
from faster_whisper.vad import get_speech_timestamps, VadOptions
from faster_whisper.audio import decode_audio

R = '/home/sani/malay-llm-lab/data/asr_disagreement_review'
rows = json.load(open(f'{R}/disagreement_full.json'))
out = []
for r in rows:
    path = f"{R}/_all/{r['file']}"
    audio = decode_audio(path, sampling_rate=16000)
    dur = len(audio) / 16000.0
    ts = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=500))
    speech = sum(t['end'] - t['start'] for t in ts) / 16000.0
    ratio = speech / max(dur, 0.1)
    wq = len(re.findall(r'\w+', r['qwen'])); ww = len(re.findall(r'\w+', r['whisper']))
    wps_q, wps_w = wq / max(dur, 0.1), ww / max(dur, 0.1)
    flags = []
    if ratio < 0.5: flags.append(f'low_speech({ratio:.2f})')
    if wps_q < 0.8: flags.append(f'qwen_rate_impossible({wps_q:.2f})')
    if wps_w < 0.8: flags.append(f'whisper_rate_impossible({wps_w:.2f})')
    if wps_q > 5.5: flags.append(f'qwen_rate_absurd({wps_q:.2f})')
    if wps_w > 5.5: flags.append(f'whisper_rate_absurd({wps_w:.2f})')
    out.append({**r, 'vad_ratio': round(ratio, 3), 'wps_qwen': round(wps_q, 2),
                'wps_whisper': round(wps_w, 2), 'flags': flags})

json.dump(out, open(f'{R}/referee_stage1.json', 'w'), ensure_ascii=False, indent=1)
flagged = [r for r in out if r['flags']]
print(f'{len(out)} clips | flagged {len(flagged)} | low_speech {sum("low_speech" in f for r in out for f in [r["flags"]])} | '
      f'rate-impossible {sum(any("impossible" in f for f in r["flags"]) for r in out)}')
print('\nTOP-DISAGREEMENT FLAGS (the ear-check shortlist becomes the judge list):')
for r in sorted(out, key=lambda x: -x['wer'])[:12]:
    print(f"  wer={r['wer']:.2f} vad={r['vad_ratio']:.2f} wps q={r['wps_qwen']:.1f}/w={r['wps_whisper']:.1f} {r['flags']} | {r['file'][:44]}")
