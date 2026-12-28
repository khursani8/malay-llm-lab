# PLAN.md — Malay Talking-Agent: a small LLM that writes dialogue people speak

Created 2026-12-06, after deep research (105-agent verified sweep; findings and
citations below). Owner: sani. Status: PLANNING — phases gate on pre-registered
predictions per project discipline.

## STATUS LOG (newest first)
- **2026-12-07 01:40** — P1 ASR-triage pilot DONE (see P1 notes): 150 clips,
  Qwen-80-20 vs whisper-large-v3, mean disagreement 0.179, review pack at
  data/asr_disagreement_review/. Top rows suggest whisper outro-hallucination
  dominates the disagreement list — ear-check pending (sani). NEXT: ear verdict
  -> transcription recipe lock -> full P1 on podcast-heavy shards.
- **2026-12-07 01:30** — h1024-dropout (Q25) RESUMED after the 23:04 oomd
  incident killed it ~10.5h in (checkpoints held; resumed ~step 110k/255k;
  ETA Dec 8 morning; eval watcher re-armed on h1024-resume).
- **2026-12-06 23:xx** — infra banked: local ASR server (revo_hf asr_server.py
  :8301, model = 80-20 recipe) + venv pins transformers==4.57.6 / av<19 /
  soundfile 0.14 / faster-whisper. LAN box 192.168.1.25:8300 still down.
- **STANDING OPS RULE (learned the hard way 2026-12-06 23:04)**: before adding
  ANY memory-heavy process alongside the training run, check `free -h` against
  peak+4G and stop social — oomd kills by pressure and takes the training with
  it. Whisper-CPU conversion peaks ~4-7G.

## 0. The product

A from-scratch Bahasa Malaysia LLM (<200M params, on our existing minimind-BM
lineage) that generates NATURAL TWO-SPEAKER SPOKEN DIALOGUE — the way friends
talk, not how novels are written: short turns (3-15 words), fragments,
fillers (ah, eke), particles (lah, kan, je), backchannels, mid-sentence rojak
code-switching. Its output is a transcript that a dialogue TTS performs as a
talking agent / podcast-style conversation.

Non-goals: exam knowledge (the MalayMMLU campaign is closed — five doors, one
key), long-form written answers, assistant-formality.

## 1. What research established (verified, cited)

**The corpus gap IS the project.** No public training-scale diarized
two-speaker Malay dialogue TEXT corpus exists. What exists:
- mesolitica/Malaysian-Emilia: 622.8h Malaysian podcast AUDIO (213k files,
  machine transcripts, NO documented diarization; CC BY-NC-4.0; a v2 exists)
  — the only at-scale public real-Malay conversational source.
- malaysia-ai/malay-conversational-speech-corpus (ASR-MalCSC mirror): 5h,
  3,241 turns, EXACTLY our target register ("ah makanan bagi aku macam
  struggle kan") — but tiny. Role: register reference + eval seed.
- ~615h Scicom call-center audio: private, unreleased. Dead end.
- Scripted TV/drama dialogue: legitimate surrogate with quantified skew
  (Biber analysis: Friends over-represents certain features vs natural speech).

**The TTS side already exists — this changes our architecture.**
mesolitica/Malaysian-Podcast-Dia-1.6B is a full finetune of nari-labs/Dia-1.6B:
a dialogue TTS that performs TWO-SPEAKER conversations directly from a
transcript using [S1]/[S2] tags plus nonverbal cues. Our LM's output format
should be a Dia-compatible transcript. We do not build TTS; we write what it
performs. (Fallback/companion: malaysia-ai Multilingual-TTS, 191k hours.)

**Numeric naturalness targets exist (non-Malay; treat as extrapolation
until we measure Malay ourselves):**
- Turn-taking universals (Stivers 2009, PNAS, 10 languages): mean response
  offset +208ms, modal offset 0ms — for text generation the analog is turn
  structure, not timing.
- Backchannels ≈ 23% of apparent turns (German Corps 2022) — a big slice of
  "turns" are not substantive turns.
- Disfluencies 5-10% of words in natural English conversation (Shriberg).
- Malay code-switching is mostly INTRA-sentential: 86.8% in one Keluar
  Sekejap episode (single 2h20m elite-political episode; medium confidence —
  scope-limited).
- MalayPrag (EMNLP 2026): discourse particles are a demonstrated hard spot
  even for frontier LLMs; hardest pragmatic dimension is prosody-bound.

**Refuted in verification — do NOT cite:** the malay-conversational-speech-
corpus license claim (verify before use), the Corps turn-duration distribution
(2s/1s/1-word), the 33.67% code-switch TTF split, the "you know/kan"
floor-holding pair.

**Research gaps we must fill ourselves (workflow found nothing verified):**
small-LM multi-party training format (speaker tokens vs script style, teaching
early stopping), and TTS->ASR round-trip WER as naturalness proxy. These
become our own pre-registered ablations — consistent with how everything in
this project has been won.

**Eval literature to adapt:** Conversational Distribution Score (Wasserstein-2
distance between behavior distributions vs human reference; 100 = human-like),
TurnNat, DailyTalk lessons (evaluate in dialogue units; fillers belong in
~half the dialogues; context-awareness and audio quality are separate axes).

## 2. Re-evaluation of the initial sketch (what changed)

| initial sketch | research verdict | revised plan |
|---|---|---|
| "Run ASR on two-speaker audio ourselves" | 622.8h public podcast audio exists; diarized text does NOT; we own an ASR stack | diarization pipeline becomes Phase 1 CORE WORK, not side quest |
| "Which TTS? choose/build" | Malaysian Dia finetune exists, takes [S1]/[S2] transcripts | adopt Dia-compatible format day one; no TTS build |
| "fingerprint from scratch" | CDS gives a validated distributional method; numbers exist for non-Malay | adapt CDS to text features; measure MALAY baselines ourselves from Phase-1 corpus |
| "SFT on social-pulse register" | register yes, but monologue ≠ turn-taking | social-pulse = register source; turn STRUCTURE must come from diarized dialogue |
| model ~65-113M | fits <200M budget; h1024 running | keep; dialogue SFT layers on Path B/h1024 |

## 3. Phases (each gated by pre-registered predictions)

### P1 — Build the corpus (the moat)
1. Pull Malaysian-Emilia podcast audio (CC BY-NC-4.0; hobbyist use — resolved)
2. Diarize + transcribe: **nvidia/Nemotron-3-Diarization** (open-weight 100M,
   #1 VoiceArena, streaming+offline, 8 speakers, overlap-aware, transformers
   native, GGUF quant — trivial on the 3090) for who-spoke-when, paired with
   **our own Malaysian-Qwen3-ASR-1.7B** (`~/work/revo_hf/models/`, current
   recipe shortchunk-v7b-swa-80-20, WER 12.42% vs base 37.79%) for the words.
   **Two transcription arms (user directive 2026-12-06):** (a) pilot NOW on
   the existing 80-20 model (+ the -Verbatim variant, which preserves the
   fillers our corpus needs); (b) **2nd run: 50-50 branch** — retrain the ASR
   with a 50/50 Malay-English mix for the rojak-heavy podcast audio, then
   re-transcribe and diff. Registered prediction: the 50-50 arm raises
   measured code-switch turn rate and intra-sentential switch retention vs
   the 80-20 arm (if CS rate does NOT move, the mix was not the bottleneck).
   GPU note: 1.7B finetune queues behind h1024 (~done Dec 7 evening).
   ASR-MalCSC transcripts confirmed good by user = trusted register reference.
   Output: [S1]/[S2] turn transcripts.
3. Spot-check 20 random files by ear before trusting (instrument validation;
   the YaRN no-op rule applies to data too).
4. Measure the MALAY fingerprint on the result (turn length dist, particle
   rate, backchannel rate, CS rate + position, fragment rate) + same metrics
   on ASR-MalCSC (reference) and our current SFT data (the gap table).
   Registered prediction: median turn < 12 words; backchannels 15-30% of
   turns; particles >= 1 per 2 turns; CS > 10% of turns, mostly intra-turn.

### P1.5 — triage pilot (DONE, results above fold into P1 step 2)
0. **ASR triage — PILOT DONE 2026-12-07** (user spec: 80-20 model, no
   verbatim, rank by disagreement): 150 clips from Emilia shard filtered-9-0
   (cartoon-dub heavy — real corpus pulls podcast shards), transcribed by
   Qwen-80-20 (local :8301 server) AND faster-whisper-large-v3 (cpu/int8).
   Mean cross-system WER 0.179, 6 clips >0.5. Review pack:
   data/asr_disagreement_review/ (INDEX.md top-30 + audio). Early read:
   whisper outro-hallucination dominates the top of the list — the 80-20
   model looks strong on colloquial speech. **GATE: sani's ear-check of the
   top-30 locks the transcription recipe (Qwen-primary, whisper
   cross-check?) before the full corpus run.**

### P2 — Speakability + naturalness harness (before any training)
- Yapping coefficient: words-per-turn vs P1 distribution.
- Text-level CDS-adapted score: Wasserstein distance over turn length,
  particle rate, backchannel rate, CS rate vs P1 human reference; distractor
  = our current sft_big output (the "press-conference" anchor).
- TTS->ASR round-trip: generated transcript -> Dia TTS -> our ASR -> WER.
  Baseline all three metrics on sft_big + Path B BEFORE training (the gap is
  the blog post AND the spec).

### P3 — Dialogue SFT (format experiments as ablations)
- Format A: script-style [S1]/[S2] transcript continuation (Dia-native).
- Format B: chat-template with speaker roles.
- Teach early stopping: short-turn data + length-conditioned examples.
- Register mixing: diarized turns (structure) + social-pulse (register) +
  ASR-MalCSC (seed). One factor per experiment; P2 harness is the judge.
- Base: Path B (dropout — the prose-containment evidence points this way);
  h1024 arm when it lands if coherence scales.

### P4 — The agent loop
- Topic conditioning (stay-on-subject beats hallucinated facts), turn cap,
- Dia performance + demo reels; human eval (DailyTalk protocol:
  dialogue-unit MOS, pairwise).
- Release decision: model + demo + fingerprint table (license-clean subset
  if NC binds).

## 4. What we already have (from the minimind campaign)
- Fluent Malay bases: v1 (2.7709 holdout), Path B (dropout, containment
  10.06%), h1024 training now (~28h, done 2026-12-07 evening)
- The eval discipline: pre-registration, no-op checks, shuffle audits
- ASR stack + leaderboard (the round-trip instrument), 8M-post social corpus
- The packed trainer, eval harness, ops (transient units, driver blacklist)

## 5. Standing risks / unknowns
- License: hobbyist/educational — NC accepted; revisit only if commercial use ever appears
- Machine-transcript noise becomes training data (Whisper errors on particles?
  measure in P1 spot-check)
- Malay baselines unmeasured — all published numbers are extrapolation
- Dia output quality on our transcripts untested — P2 includes a manual listen
- Workflow gaps (RQ3/RQ4): no external evidence on small-LM dialogue formats;
  we ablate instead of citing

## 6. Immediate next actions (on user word)
1. License resolved: hobbyist use, CC BY-NC fine — proceed
2. P1.1: pull Emilia subset (10h audio), run diarization+ASR pilot, listen
3. P2 harness skeleton (yapping coefficient + CDS-adapt) baselined on sft_big
4. h1024 verdict slots in when training completes (~Dec 7 evening)
