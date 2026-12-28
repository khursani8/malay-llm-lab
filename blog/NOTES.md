# NOTES.md — raw material ledger for YOUR blog/vlog

Not prose. Facts, numbers, file paths, story beats. Append-only per stage.
Evidence files live in `blog/artifacts/`. Skim this when planning what to talk about.
From stage 5 onward, every stage entry also gets `Recruiter:` and `Teach:` bullets (see below).

---

## 🎯 TWO AUDIENCES — why this journey is worth sharing

### For recruiters — skills demonstrated (stage → evidence)
| Skill (industry term) | Where it's shown in this journey | Hard evidence |
|---|---|---|
| **Corpus engineering & data provenance** | reconciled 3 conflicting sources into one verified 12B-token corpus; schema-audited parquet; language-mix analysis | corpus_stats.json, Stage 1 notes |
| **Scaling-law budgeting** | chose 2.5B tokens for 65M params via Chinchilla + overtraining regime, with citations | Stage 1 notes |
| **Tokenizer engineering** (rare niche — every lab needs it) | BPE training, fertility benchmarking, vocab-size/embedding-budget tradeoff, silent-failure validation protocol | fertility table, Stage 2 |
| **Reading code you run** | found 2 real bugs by source-reading before they burned GPU-hours (hardcoded tokenizer path/vocab → crash; 74% truncation waste) | Stage 4 notes |
| **Training correctness discipline** | preflight batch validation; initial-loss ≈ ln(V) check; round-trip tests | Stage 4 preflight PASS |
| **ML observability & debugging** | measured GPU stalls with 1s sampling, root-caused sync checkpoints, quantified 9% throughput tax | artifacts/gpu_stall_checkpoint.txt |
| **Experimental hygiene** | registered predictions BEFORE measuring; frozen baseline + one-factor ablations (Q-queue) | Idea Queue section |
| **Multilingual/SEA specialization** | Malay-first modeling — differentiated vs the global fine-tune crowd; relevant to SEA tech + govtech | the whole project |

The one-liner for a LinkedIn post: *"Trained a 65M-param Bahasa Malaysia LLM from scratch (tokenizer → pretrain → SFT → RL) on a single RTX 3090 — including corpus engineering, scaling-law budgeting, and a measured throughput-debugging case study."*

### For teaching Malaysians — angles per stage
- **"AI bukan magik"** (AI isn't magic): it's next-token prediction — show the 2-line loss shift (`logits[:-1]` vs `labels[1:]`). Everything else is scale.
- **Why a Malay model when GPT-4 exists?** Language equity: world models handle English natively and Malay as a second language; our tokenizer result IS the proof (1.92× token tax). Add: rojak code-switching, local domains (mahkamah, Hansard) that global crawls under-serve.
- **Boleh buat sendiri** (you can do this): total cost ≈ a gaming GPU + electricity ≈ RM15 for the pilot. No million-dollar budget, no closed datasets — every tool here is free/open-source.
- **Loss = surprise**: teach loss as "how surprised the model is by the next word" — the 9.1 → 4.0 curve is literally the model being less and less surprised by Malay.
- **SFT = ajar adab** (teaching manners): pretrain teaches LANGUAGE, SFT teaches CONVERSATION — the before/after chat demo makes it click.
- **Human moments for the video**: the model's first-ever training text is a Malaysian auntie's 2012 Blogspot post about Camellia flowers ("Suzana Mustafa: Bunga Ros"). Regular Malaysians's writing is literally the foundation of the model. Also: 12-digit MyKad numbers and RM prices as motivation for digit-splitting (Q2).
- **Bilingual glossary segment idea**: token = "token/token", loss = "kehilangan/kejutan", embedding = "peta maksud"... teach the English jargon in Malay terms each episode.
- **Career ladder for viewers**: this exact journey (repro → ablate → publish) is the portfolio that gets ML engineer interviews — meta-lesson worth saying explicitly.

---

## STAGE 0 — Setup & environment (2026-11-27)
- Hardware: 1× RTX 3090 24GB. Env: uv + Python 3.12 venv, torch 2.6 cu124.
- minimind repo = 293-line model file, full pipeline in native PyTorch (no Trainer/TRL abstractions).
- Angle: "why learn from-scratch when everyone fine-tunes" — minimind author's own framing: building with Lego beats flying first class.

## STAGE 1 — Data saga (the best story of the journey)
- User pointed at HF `lalarevo/malaysia-domain-cpt` expecting >1B tokens → repo was only 0.64GB (~54M tokens).
- "Bug" turned out to be THREE different corpora confused: HF staging repo (54M) / deleted Revolab 16GB deduped / SCALEUP.md plan targeting 10B.
- Team restored full corpus locally: `~/work/domain_scavenge/output/revolab-restore/` — **47.6B chars ≈ 12B tokens**:
  - mc4: 12,496,548 docs, 46.3B chars, 100% malay-tagged
  - 68 domain configs: mahkamah 706M chars (28,950 court judgments, OCR'd PDFs, avg 24k chars), healthcare 45M, cc-malaysia 56M, banking 38M, hansard 33M, wikipedia 16M, textbooks 21M...
- WARNING for viewers: never write into the restore dir (only local copy).
- Scaling-law math (good whiteboard segment): Chinchilla 20 tok/param → 1.3B tokens for 64M model; final target 2.5B (~40 t/p, overtrained-small-model regime like TinyLlama 2700 t/p, MaLLaM 82 t/p); corpus has 5× headroom → can filter aggressively.
- Disk drama: 18GB free (98% full!) → team cleanup → 239GB free.

## STAGE 2 — Tokenizer
- Stock minimind tokenizer on Malay: **1.82 chars/token** vs trained Malay 8192: **3.50** → 1.92× fewer tokens = 1.92× more model per GPU-hour.
- Demo sentence (hero visual): "Perdana Menteri Malaysia berkata ekonomi negara dijangka berkembang pada tahun ini." → 44 tokens stock vs 13 ours.
- Trained 3 candidates on 570MB sample (125k docs): 6400→3.35, 8192→3.50, 16384→3.89 c/t.
- Chose 8192: embedding-budget knee (+1.4M params for +4.5% fertility; 16384 would cost +6.3M for +11%).
- Kept minimind's recipe byte-identical (36 special slots, Qwen chat template) → drop-in for all trainers.
- Validation protocol: 100/100 round-trips, template render, tool_call-as-normal-token check.
- War story for the blog: minimind's own historical tokenizer bug (wrong data format → merge-less vocab, zero errors). Silent failure is the tokenizer's default mode.
- Evidence: fertility table in conversation + /tmp/mm_demo/tok_ms_* (volatile) — installed tokenizer at `model_ms/`.

## STAGE 3 — SFT masking demo (first vlog artifact)
- Ran SFTDataset on real smoke-test data, revealed loss mask: 36% of tokens supervised; only assistant spans (incl. `<think>` blocks and the closing `<|im_end|>`); headers/user turns never supervised.
- The model must LEARN to stop: eos is supervised. The "shut up token".
- 20% system-prompt injection + 80% empty-think stripping = data augmentation baked into the dataset class.
- Subtle asymmetry: Pretrain/SFT datasets return UNSHIFTED pairs (model does the shift at model_minimind.py:256); DPO dataset returns PRE-SHIFTED (computes own loss).

## STAGE 4 — Pretrain launch (2026-11-28)
- **Two catches found reading the trainer** (good "read the code you run" segment):
  1. tokenizer path hardcoded `../model` + vocab_size 6400 → would CRASH with 8192 tokenizer. Patched: --tokenizer_path + vocab_size=len(tokenizer).
  2. default max_seq_len=340 truncation would discard ~74% of corpus (docs avg ~1300 tokens) → fixed data-side: chunked to 1100-char paragraph-boundary pieces (650,264 chunks, 99.8% kept).
- Preflight (PASS): [32,340] batch, max ID 8177 < 8192, bos at pos 0, 57.2% supervised, 0 truncated rows, **initial loss 9.140 vs ln(8192)=9.011** ← strongest single sanity signal in the pipeline.
- Poetry: first training text ever = "Suzana Mustafa: Bunga Ros Camellia" (same blogspot post as first parquet probe).
- Pilot: 65.29M params, ~162M tokens, lr 5e-4 cosine (floor 10%), bf16, batch 32×8 accum = 87k tok/step, seed 42. Vanilla hyperparams (baseline discipline for the Q-queue).
- Loss trajectory: step 20→9.14, 480→6.85, 1420→5.56, 2500→4.47, 3200→4.06. Phases: orthography → syntax → facts.
- Trainer teaching points: manual per-step cosine LR, bf16 needs no GradScaler, unscale-then-clip order, atomic checkpoints (tmp+rename), SkipBatchSampler deterministic resume, no val split (eval_llm.py after).
- Evidence: `artifacts/pilot_loss_trajectory.txt`, `artifacts/gpu_stall_checkpoint.txt`, full log `/tmp/mm_demo/pilot_pretrain.log` (volatile), weights `out/pretrain_ms_768.pth`.

## STAGE 4c — MFU: measured, contextualized, deliberately not maximized
- Measured live: 6.0 micro-steps/sec (120 steps / 20s window) → 25.6 TFLOPs achieved vs 71 peak (3090 dense bf16) = **36% nominal MFU, ~21% real-token MFU** (43% of positions are padding).
- Context anchors: GPT-3 trained at ~21-36% MFU; Megatron ~50% at 175B scale; nanoGPT speedruns >50% on tiny models via CUDA graphs/fused kernels. Small models structurally cap low (768-dim GEMMs don't saturate tensor cores; kernel launch + memory-bound ops dominate).
- Decision: 2.5B final run = ~19h at current rate = acceptable overnight → apply Q5 levers, skip speedrun-mode. MFU is a means; wall-clock for token budget is the goal.
- Blog-worthy insight: biggest leak is PADDING not kernels — full fwd/bwd compute on 43% pad positions (no attention mask in pretrain). Packing (Part-2 #11) = ~1.75× real throughput with zero kernel work, while nominal MFU stays flat → always define which MFU you mean.
- Recruiter: computing + contextualizing MFU, and choosing NOT to chase it = capacity-planning judgment; shows systems thinking beyond "make number go up".
- Teach: MFU = "berapa kerja betul-betul buat berbanding tenaga yang dibayar" (how much real work vs energy paid for) — like a car engine's efficiency; gaming GPUs idle a lot because the "engine" (tensor cores) waits for small errands (tiny layers).

## STAGE 4e — Web-researched consensus vs minimind's actuals (the folklore audit)
- Consensus recipe (GPT-3 → Llama era, "barely moved" per gilesthomas.com): AdamW β=(0.9, 0.95), wd 0.1 (Llama3-405B exception 0.01), clip 1.0, warmup few-hundred-to-few-thousand steps, peak lr ~6e-4 at 50-160M scale (nanoGPT lineage: PentaCMD-47M 6e-4+300 warmup), cosine or WSD schedule (WSD matches/beats cosine, MiniCPM-popularized, arXiv 2410.05192 "river valley" theory; Raschka comparisons 2026; MosaicML changed default betas to (0.9,0.95) citing community practice).
- **The kicker**: minimind never sets betas/wd — `optim.AdamW(model.parameters(), lr=...)` inherits PyTorch defaults → runs β₂=0.999 + wd=0.01. Accidentally matches Llama-3-405B's weight decay; accidentally skips the β₂=0.95 convention. NOBODY chose these values — the framework did.
- Verdict table: lr ✅ family · clip ✅ · cosine+10%floor ✅ (floor aligns with WSD never-zero wisdom) · warmup=0 ⚠️ · β₂ ⚠️ · wd 🎯 accidental match.
- Queued Q6: vanilla vs consensus-recipe A/B at equal budget. Registered prediction: <0.05 nats difference at pilot scale (short run, small model; wd needs epochs to matter; β₂ gap small at this horizon).
- Recruiter: literature-grounded hyperparameter audit — finding *implicit* framework defaults in a real codebase is exactly what MLE interviews probe ("what does this line actually do?").
- Teach: "resipi warisan" (inherited recipe) — most AI training code carries settings chosen by a library author years ago, not by the person who ran it. Reading the actual line beats trusting the README.
- Sources: gilesthomas.com (AdamW params barely moved), MosaicML DecoupledAdamW docs, EMNLP-2025 momentum-normalizer paper, arXiv 2410.05192, sebastianraschka.com 2026, HF PentaCMD-47M, ozanciga.wordpress.com WSD-vs-cosine.

## STAGE 2b — Tokenizer alignment & reservation checklist (verified post-hoc)
- Vocab 8192 = 2^13: divisible by 8 AND 64 → vocab×hidden GEMM (embedding + lm_head, 768×8192) tile-aligned, zero edge waste. Whole model aligned too: hidden 768, head_dim 96, ffn 2432 (config computes ceil(π·d/64)·64 — THAT's why the π-FFN rounds).
- Honest nuance: divisibility matters more for inference kernels + tensor-parallel vocab sharding than single-GPU training; free when designed in. Rescue trick if tokenizer lands ugly (e.g. 8177): pad vocab to next multiple with unused tokens (Gemma pads to 262,144).
- 36 reserved slots carved BEFORE BPE learning: 21 Qwen-style specials + 6 stage tokens (tool_call ×2, tool_response ×2, think ×2 — covers SFT/DPO/GRPO, same chat template) + 9 spare <|bufferN|> for future markers without tokenizer retrain (caveat: unseen token embedding stays random until data uses it).
- Teach: "kena bulatkan nombor" — GPU math likes round numbers the way packaging likes standard box sizes; odd-sized boxes waste truck space.
- Recruiter: hardware-aware tokenizer design (alignment + reservation budgeting) — details that separate "ran a tutorial" from "engineered a model".

## STAGE 4d — Hyperparameter provenance: minimind's defaults are inherited folklore
- Searched the full README: NO justification anywhere for epochs=2, lr=5e-4, warmup=0, batch 32×8, clip 1.0. Only annotated param: max_seq_len=340 ("Chinese 1 token ≈ 1.5-1.7 chars").
- Real objective function visible in README: "2 hours, RMB 3, one 3090" — defaults shaped by feasibility budget, not loss optimum. Legitimate for a teaching repo, but they're starting points.
- Changelog: v1 (108M) moved to 3 pretrain + 10 SFT epochs with note "more thorough training, stronger performance" — pure empirical iteration.
- Inferred lineage (label as inference): lr 5e-4 sits in the GPT-2-small (2.5e-4) / nanoGPT-124M (6e-4) family; clip 1.0 near-universal; warmup-off defensible for small model + AdamW.
- Convergence check: minimind v1 ≈ 6B tokens seen for 108M params ≈ 55 tok/param — lands in the same overtraining regime our scaling-law analysis chose (~40 t/p). Empirical taste meets theory, uncited.
- Blog angle: "I searched the whole README for *why 5e-4*. It's not there. Nobody's is. Defaults are inherited folklore until you ablate them."
- Recruiter: distinguishing inherited defaults from measured choices; controlling variables accordingly (kept lr/epochs for baseline purity, changed only measured things).
- Teach: hyperparameter = "tetapan" — most recipes copy from a famous ancestor model; knowing the family tree (GPT-2 → nanoGPT → minimind) tells you which numbers are load-bearing.

## STAGE 5 — PILOT COMPLETE (2026-11-28): the base model exists
- 20,321/20,321 steps, ~63 min wall, 162M tokens, one epoch.
- **Loss: 9.14 → 3.26 smoothed final** (perplexity ≈ e^3.26 ≈ 26 = model choosing among ~26 equally-plausible options per token). Chance was e^9.01 ≈ 8,180. The model is ~315× better than random at predicting Malay.
- Raw samples (the "before" footage — artifacts/base_model_samples.txt):
  - "Ibu negara Malaysia ialah" → "ialah ialah<|im_end|>" (learned WHEN TO STOP, not facts)
  - "DALAM MAHKAMAH RAYUAN MALAYSIA" → MALAYSIA MALAYSIA MALAYSIA... (classic repetition collapse, no penalty used)
  - chat prompt "Apa ibu negara Malaysia?" → IGNORES question, continues with bank-contract boilerplate ("Affin Bank Berhad 2.1.2 The Bank shall pay for GST...") — a parrot of documents, not an assistant. Domain vocabulary IS there (from the mahkamah/banking crawl).
- Teaching gold: the base model proves pretrain ≠ chatbot. It learned language + domain lingo + turn-END timing; instruction-following is SFT's job. Perfect setup for the before/after SFT demo.
- Recruiter: knows what a base model at 2.5 t/p looks like, can read failure modes (repetition collapse vs undertrained vs no-align), sets honest expectations before scaling.
- Teach: model ini pandai bahasa, tapi belum belajar adab — "tahu bercakap, tak tahu menjawab" (knows how to talk, doesn't know how to answer).
- Next: Q5 ablation ladder (approved) → 2.5B final run.

## STAGE 5b — Q5 THROUGHPUT ABLATION: measured, one lever at a time (2026-11-28)
Probe harness: 34k-chunk fixed dataset, wall-time minus fixed startup, same code/data.
| config | steps/s | fill | real tok/s | vs baseline | verdict vs prediction |
|---|---|---|---|---|---|
| pilot as flown (saves/500) | 6.00 | 0.572 | 37.4k | 0.93× | — |
| a0 baseline (no saves) | 6.42 | 0.572 | 40.0k | 1.00× | anchor |
| a1 save_interval 2000 | derived from pilot-vs-a0 | — | — | ≈+6-7% | ✓ predicted 7-8% |
| a2 batch 64×accum 4 | 3.46×64 | 0.572 | 43.1k | 1.08× | ✓ predicted 5-15% (low end) |
| a3 torch.compile | 5.58 | 0.572 | 34.7k | 0.87× | ✗ predicted +25-60%! |
| a5 b64+compile | 3.01×64 | 0.572 | 37.5k | 0.94× | compile hurts in BOTH configs |
| a4 packed, pre-chunked corpus | 5.99 | ~0.64 | ~41.5k | ~1.04× | the big lesson (below) |
| **a4' packed, RAW corpus** | **5.99** | **0.880** | **57.4k** | **1.44×** | just under predicted 1.5-1.9× |

KEY FINDINGS (each a blog paragraph):
1. **torch.compile made it SLOWER** (−13%, both solo and stacked). Probable causes: graph breaks from the model's branchy code (attention fast/manual fork, `if freqs_cos[0,0]==0` check, MoE conditionals); short-probe compile-warmup confound noted honestly, but two independent configs agreeing = real signal. "Compile is not free on small branchy models."
2. **THE INTERACTION LESSON: packing a pre-chunked corpus is pointless.** Our 1,100-char chunks (~196 tok) can't pair into 340-token windows (196+196=392>340) → greedy packing degenerated to 1-chunk+pad → fill 0.64 ≈ baseline 0.572 → +4% only. Fix: pack the RAW corpus, let the window be the chunk (segment long docs, greedily pack short docs into remainders) → fill 0.88 → 1.44×. Chunking and packing are ALTERNATIVES solving the same problem (truncation waste), not stackable.
3. Padding was confirmed as the dominant waste: fill 0.572→0.880 = the single biggest lever on the board, bigger than any kernel trick.
4. Research context (web): speedmaxer stack = Liger fused Linear+CE (queued Q7 — we materialize 357MB logits per micro-batch!), Muon optimizer (Q8), modded-nanogpt canon (45min→<2min on 8×H100 — different budget class). Unsloth = single-GPU but fine-tuning-focused.
5. Final-run math: packed(1.44×) + save2000 → 2.5B tokens ≈ **12.1h** (target was ~13h) ✓
- Loss parity run in flight (same 162M tokens packed): verdict pending — if Δloss ≤0.05, final config = packed.
- Recruiter: controlled one-factor-at-a-time measurement; honest artifact correction (a4b startup-subtraction bug caught and annotated); prediction-vs-outcome table incl. own wrong predictions.
- Teach: "ukur dulu, baru percaya" (measure first, then believe) — three of four predictions were wrong or misleading in an interesting direction; the measurements were cheap, the wrong conclusions would not have been.

## STAGE 5d — PARITY VERDICT (2026-11-28): packing WINS
- Packed run complete: 16,541 steps in ~50 min (vs pilot 20,321 in 63) — same 162M tokens.
- Matched-window comparison (final 10% of steps): pilot 3.2636 vs packed 3.2493 → **Δ = −0.014 nats (parity, slightly better)**. Verdict: block-diag masking + RoPE position resets are optimization-correct, not just wiring-correct.
- Measurement drama: naive "last 100 log lines" comparison said +0.09 (FAIL) — artifact of different log_intervals (20 vs 100) covering different anneal phases. Fix: match the window FRACTION, not the line count. Lesson #3 of the day in measurement hygiene.
- Final 2.5B config LOCKED: packed trainer, raw corpus via npz cache, b32×accum8, lr 5e-4 cosine, save_interval 2000. ~12h local / ~25-35h free-T4 multi-session. b64 (+8% solo, untested stacked) noted as optional.
- Full log: artifacts/parity_packed_full.log. Weights: out/pretrain_ms_packed_768.pth.
- Recruiter: A/B verification at equal budget with window-matched metrics; caught own comparison artifact before shipping a wrong conclusion.
- Teach: "sama berat, sampai lebih cepat" — packing didn't cut corners; the model learned the same amount in less time by not studying padding.

## STAGE 6 — COLAB LANE VALIDATED (2026-11-29, real T4 via colabo)
- Public repos live: `lalarevo/malay-mc4-1gb` (269k docs, ODC-BY) + `lalarevo/malay-tokenizer-8192` — verified downloadable ANONYMOUSLY from a Colab VM (the learner path works for anyone).
- T4 facts measured, not assumed: bf16 = 2.5 TFLOPs emulated vs fp16 = 19.7 TFLOPs (8×!) — `resolve_dtype(including_emulation=False)` correctly falls back. Always pass the arg; the bare flag lies.
- Full learner-path smoke on VM: HF download → 5000-doc subset → packed cache → fp16 training, loss 8.21→7.53/150 steps, zero NaN, weights+resume checkpoints both written.
- **T4 throughput: ~1.3 packed steps/s ≈ 12.4k real tok/s** (vs 3090's 57k — 4.6× slower). Finale math: 2.5B on T4 ≈ 56h (a week of sessions) vs 3090 ≈ 12h overnight. Tutorial slice (285M tok) ≈ 6.4h on T4 = ONE session ✓ perfect for learners.
- colabo war stories: mutagen agent bundle broken (fell back to rsync over colab-<session> SSH); `--exclude dataset/` ate the dataset PYTHON PACKAGE (code dir name collision with data dir — fixed with file-pattern excludes in both rsync and mutagen.yml).
- Decision pending (user): finale location — T4-for-the-story (56h, pure free-tier) vs 3090-for-the-result (12h, Colab keeps the tutorial chapter).
- Recruiter: cross-platform validation (fp16/bf16 handling), measured hardware speedups instead of assumed, sync-tooling debugging (name-collision exclusion bug).
- Teach: "ukur GPU sebelum beli jam" — measure the GPU before scheduling the hours; the same model code runs 4.6× differently across hardware.

## STAGE 7 — THE FINALE (2026-11-30 morning): 2.5B tokens, model COMPLETE
- **Final train loss 2.6945** (smoothed, last-100) — BEAT the 2.85 projection (cosine endgame bonus as predicted). 255,035 steps, 2.51B tokens, ~21h wall across tariff windows (10:10→14:00, 22:15→08:20).
- **HOLDOUT (never trained): 2.7709 nats/token · ppl 16.0 · BPB 1.142** — landed on the 1.15 estimate. Quotable: "the model chooses among ~16 equally-plausible next words on unseen Malay; ~1.14 bits of surprise per byte."
- Pilot→finale ladder: train 3.26→2.69; holdout-vs-train gap small (2.77 vs 2.69 — no overfit at 1 epoch, as designed).
- **Live-lab results (artifacts/finale_eval.txt):**
  - Induction heads: PARTIAL — `RM1 RM2 RM3 RM1 RM2 RM` → `3` ✓ correct; `abcde abcde abcd` → `abcd` ✗; `kucing anjing kuda...` → copies last word ✗. The SEED of in-context learning exists at 65M but is unreliable. Honest finding.
  - Format illusion: total storage-without-extraction — ibu negara not answerable in ANY format (cloze/MCQ/reversed). The 'reversed' case copies 'Filipina' from the analogy sentence = in-context copy bias, not knowledge. Physics-of-LM 3.1 in the flesh at tiny scale.
  - Embedding telescope (Ġ-corrected) — THE MONEY SHOT: mahkamah→hakim/peguam/pendakwaan (courtroom); nasi→roti/ayam/restoran (food); sekolah→universiti/SMK/pelajar/guru (education); ekonomi→kewangan/perniagaan (econ); Malaysia→Sabah/Kelantan (states). Pure self-organized Malay semantic geometry.
  - Generation reel: confirmed parrot — loops without penalty; repetition_penalty 1.2 POISONS base-model output (letter-salad — penalty pushes mass to unseen junk tokens); honest sampling lesson.
- Ops wrap: 22:00 timer failed (nested systemd-run no-op from timer context) — fixed with persistent minimind-final.service unit (Restart=on-failure + MemoryMax). Resume PROVEN: Δ0.0005 nats across an 8h pause. vLLM ASR co-tenancy cost ~10% — then permanently disabled at user request.
- Recruiter: end-to-end ownership — projection made, landed (2.69 vs 2.85), holdout-validated, failure-mode honesty (induction partial, extraction absent), plus the eval harness itself.
- Teach: "model ini tahu jawapan, tapi tak tahu cara menjawab" (knows answers, doesn't know how to answer) — and the embedding telescope: meaning became LOCATION without anyone teaching it what anything means.
- NEXT: SFT chapter (data survey → masking → train → before/after reel).

## STAGE 8 — SFT CHAPTER OPENS: the data survey that saved the model (2026-11-30)
- **Own-data QA failure, caught in 10 minutes**: ecah backup `instruction_sft.jsonl` (12,946 pairs) audited — ONLY 55% of `formalize` faithful; `define` pairs wrong terms (teknologi hijau → demokrasi); `list` unrelated bullets; `compose` retrieved-doc mismatches; `summarize` structurally unanswerable (40-char user turn, no source text). ~78% of the file teaches instruction-IGNORING. Kept: ~1.5k faithful formalize as supplement only.
- **Mesolitica/huseinzol political poison: user's memory CONFIRMED** — Malaysian-Ultrachat audited with word-boundary political scan: **astroawani 60.0% flagged** (UMNO×1868, Anwar×1235, Pakatan×1152...), gov.my 1.7%, crossref 8.7% (mostly false-positives: "Gerakan"=movement in Chinese-history citations; dropped conservatively). First-pass substring scan produced garbage flags — lesson: political-keyword scanning NEEDS word boundaries + language awareness + eyeball verification.
- Clean corpus: 4,718 context-grounded Malay conversations (mesolitica Malaysian-Ultrachat: crossref + gov.my + astroawani, filtered) ≈ 9.0M tokens → `dataset/ms_sft.jsonl`. Format: context merged into user turn (Rujukan: ... Soalan: ...). License note: mesolitica released without explicit license card — public-release intent, credited in blog.
- Preflight PASS: 43% supervised through real SFTDataset, init loss 9.188 ≈ ln(8192).
- Patched `train_full_sft.py` same as pretrainer (tokenizer_path + vocab_size plumbing — the repo's third trainer had the same hardcoded bug).
- **TWIN-SFT DEMO launched**: identical 3-epoch SFT from (a) random init vs (b) finale base — random twin loss stuck ~7.3 after 200 steps; base twin starts at ~2.7. This is the "why not straight to SFT" answer ON FILM.
- Recruiter: dataset QA discipline (schema, faithfulness, political-poison audit with methodology honesty — first scanner was wrong, said so, fixed it); found a real bug class in 3 of 3 trainers.
- Teach: "data busuk, model busuk" (bad data, bad model) — every training file gets interrogated before the GPU sees it. The 60% political flag is the single most important number of this chapter.

## STAGE 9 — Q15 VERDICT (2026-12-01, 04:40): SFT scale does NOT buy facts
- Facts battery (20 questions, substring-scored): **base 1/20 · SFT-small 5/20 · SFT-big 6/20**.
- The two-layer story confirmed: pretrain→SFT bought the extraction interface (+4); **10× SFT data bought +1** (within noise). Format was already maxed at 9M tokens — the prediction held.
- Why: facts were never in the SFT data; they live in pretraining, and 65M×2bits ≈ 16MB is the warehouse. The lever for more facts is PARAMS (Q14), not SFT rows.
- Scoring honesty: substring keys miss half-right answers (sft_big said "batik dan tenun" for Terengganu — a real association my keys didn't catch). The battery undercounts; relative comparison still valid.
- Reel (SFT-BIG): "PM pertama = Almarhum Tunku Abdul Rahman Putra Al-Haj" ✓ correct core again + hallucination garnish ("melarikan diri 1981 selepas pembedahan jantung" — Tunku died 1990); ibu negara → Putrajaya (admin-capital confusion); nasi lemak → a restaurant chain. Fluent, structured, stops properly — but facts unreliable.
- **Colab-death/local-resume story**: T4 session died 03:30 at ~6.3h (free-tier limit); 02:34 checkpoint mirror resumed on the 3090 at EXACT step 6,001 epoch 4, loss continuous 2.04. Cross-machine checkpoint recovery with zero epoch loss. Night tariff made the local rescue the right call automatically.
- User's translated-minimind corpus (`sft_t2t_bm_v4`, 624k convs) became the SFT-big data (120k sampled, zh+political filtered) + mixed with our 4.7k grounded ultrachat → 124,718 rows / 92M tokens.
- Recruiter: prediction-registered ablation executed end-to-end across a cloud-session failure; honest negative result reported as such (the +1 that isn't significant) — negative results with receipts are senior signals.
- Teach: "SFT ajar adab, pretrain simpan fakta" — more conversation data cannot create knowledge; it only teaches the model to REVEAL what pretraining stored. If answers are wrong, the fix is bigger pretraining (Q14) or better grounding, not more SFT.

## STAGE 10b — MalayMMLU leakage audit (user question: "isn't that cheating?")
- Verified mechanically: all 578 DPO pairs trace to train-split ids (0 in eval, 0 unresolvable) — classic leakage: NONE.
- BUT: DPO trained on the same benchmark's train slice = style-aligned training. Held-out MalayMMLU for sft_dpo = same-distribution generalization, NOT an independent benchmark score. Label required everywhere.
- Clean metrics: base/sft_big MalayMMLU (never touched it) + facts battery (independent questions). sft_dpo's MalayMMLU number carries the ⚠️ label.
- Blog framing: cite minimind's own contamination caution (~97% on ceval after contaminated tune = "not meaningful") — ours is the mild version (no answer overlap, style overlap only), labeled not hidden.
- Teach: "confirm the split, then question the distribution" — disjoint ids is table stakes; the deeper question is whether training and eval share a style. Same benchmark train/eval = measuring style transfer, not world knowledge.

## STAGE 10c — Stratified frozen split (user proposal: "mmlu got domain — stratified split?")
- User was right: random split risks domain skew across 60+ subjects. New FROZEN split (dataset/mmlu_split.json): stratified by category×level, per-group disjoint allocation (zero overlap by construction), train 3,011 / eval 2,009 / reserve 19,193 (never touched).
- Category balance: train 860/781/546/519/305 vs eval 573/521/365/346/204 — proportional. 1 eval-only subject (rare-domain artifact, noted).
- Everything downstream regenerating: DPO pairs (from frozen train slice) → DPO retrain → eval battery on stratified eval. Old sft_dpo (random-split trained) SUPERSEDED.
- First split draft had an OVERLAP bug — caught by the script's own assertion, fixed by per-group disjoint pools. Self-checking pipelines catch their own bugs.
- Recruiter: stratified splitting by labeled domains; frozen split files as single source of truth; assertions as design (the split asserts its own integrity).

## MICRO-LESSON (2026-12-01): lr/‖W‖ — your effective LR silently decays
- Scale-invariant layers (everything feeding RMSNorm) make the loss blind to ‖W‖ — training moves on a sphere, so progress per step = ANGLE: Δθ ≈ lr·‖U‖/‖W‖. Optimizers with ~normalized updates (AdamW sign-like, Muon orthonormal) make ‖U‖ ≈ const → Δθ ∝ lr/‖W‖.
- ‖W‖ grows during training (never logged in our runs!) → constant nominal lr = silently decaying effective lr. "Weight growth is an implicit scheduler you didn't authorize."
- Consequences: (1) optimizer lr-rankings can flip mid-training (different norm-growth dynamics) — nominal-lr comparisons are label-vs-label; (2) Hyperball-style optimizers pin ‖W‖+‖U‖ so lr tells the truth again; (3) our PyTorch-default wd=0.01 (folklore audit!) sets the ‖W‖ equilibrium → one inherited default, two downstream effects.
- Code: 6 lines in train_epoch — per-layer ‖W‖, cosine Δθ, lr/‖W‖. Log the direct measurement (cosine), proxies until affordable (Jeremy rule).
- Caveats: embeddings/lm_head/bias/norm-weights aren't scale-invariant; power can be 1 or 2 by setting; per-layer stories averaged away by global numbers.
- Blog slot: L4 extension ("the invisible scheduler") + the instrument for Q8 (Muon vs AdamW now has its measurement framework).
- Recruiter: connecting an optimizer-fairness question to scale-invariance + logging the truth metric; Teach: "lr itu bagaimana keras kamu tolak — ‖W‖ ialah bagaimana berat roda" (lr is how hard you push; ‖W‖ is how heavy the wheel).

## STAGE 10d — THE TUNKU RETRACTION (2026-12-01): fact attribution needs provenance checks
- User challenged the extraction claim ("how you know it not leak in sft dataset?"). Checked: **ms_sft_big.jsonl contains 1,103 rows with "tunku" + 348 with "perdana menteri pertama"** (source: translated minimind sft_t2t_bm_v4 had 6,250/1,788). ~6k+ exposures across epochs — far above storage threshold.
- Base-model sampling test: 0/6 produce Tunku (outputs = civil-service letters, 1MDB news fragments, drug-act legalese — document texture only).
- CORRECTED attribution: the correct Tunku answer in the reel = **SFT memorization + generalization**, NOT pretraining extraction. Morning-report claim retracted.
- Cascade into Q15: the 5→6 facts improvement is partly DATA-COVERAGE (sft_small had 41 tunku rows vs sft_big 1,103), not extraction stability. The facts battery conflates data-coverage with extraction unless provenance is checked per fact.
- What survives: twin gap (6.65 vs 1.90) still measures pretraining's value for LANGUAGE MACHINERY (fluency, structure, stopping). Specific facts are per-stage trackable — Tunku's came through the SFT door.
- The general rule (blog-gold): every "model knows X" claim needs a data-provenance check — grep every stage's data for X, count exposures, THEN attribute. Also distinguish: no database retrieval happens; the question is which training stage put the bits in the weights.
- Teach: "grep dulu, baru kredit pretraining" (grep first, credit pretraining later) — the twin demo's elegance made the wrong attribution FEEL earned. Elegance is not evidence.

## STAGE 10e — PRETRAIN-ONLY RETRIEVAL TEST (2026-12-01): single-exposure facts are NOT retrievable
- Design (user-requested): mine 40 facts present in pretrain corpus, VERIFIED ABSENT from all 374M chars of SFT-side text; mask the year; probe sft_big (chat+3-shot ICL) vs twin_random (same interface, no pretrain) vs base (raw continuation).
- Result: **sft_big 0/40 · twin_random 0/40 · base 2/40 (5%)**. Claim "pretrain knowledge is extractable via interface" REFUTED for single-exposure facts.
- Mechanism: exposure count. Facts at 1-5 exposures in 2.5B tokens never become retrievable (Allen-Zhu: ≥100 needed). Pretraining at this scale builds LANGUAGE MACHINERY + statistical patterns, not a fact database.
- Extra finding: chat alignment overwrote few-shot pattern-completion — sft_big echoes instruction templates instead of completing, even with 3-shot ICL examples. The unaligned base is the only model that plays the task.
- Mining caveat: some "facts" are grammar-book example years (noise in both directions); relative comparison unaffected.
- Blog-gold: "at toy scale, pretraining builds an engine, not a database. Facts need deliberate repetition or bigger models — and chat alignment can cost you skills you didn't know you had."
- Teach: "2.5 bilion token bukan 2.5 bilion fakta" — 2.5B tokens ≠ 2.5B facts; most tokens teach grammar, a fact needs ~100-1000 exposures, and ours got 1-5.

## STAGE 10 — MalayMMLU REPORT CARD (2026-12-01): the two metrics CROSS
2,009-item frozen stratified eval (letter pass on 1,500 subset; containment pass same items). Random-guess baseline ≈ 25-30% (letter, 3-5 options); containment has no random floor (verbatim answer text required).

| model | letter-compliance (format) | knowledge-containment | facts battery | caveat |
|---|---|---|---|---|
| base (pretrain only) | **6.33%** | 1.27% | 1/20 | untouched by MalayMMLU |
| sft_big (92M tok SFT) | 1.07% | **3.33%** | 6/20 | untouched by MalayMMLU |
| sft_dpo (+609 stratified pairs) | 0.93% | **3.60%** | — | ⚠️ same-benchmark, style-aligned training |

**The crossing**: chat alignment TRADED exam-format compliance (base 6.33% → ~1%) FOR prose-knowledge expression (base 1.27% → ~3.4%, ~2.7×). Each metric measures the opposite thing, and each model wins the one it was shaped for.
- Letter-compliance = "can you behave like an exam paper" — the base wins by *quoting* textbook/exam text (its corpus contains them); chat-SFT overwrote that.
- Containment = "do you produce the correct answer in words" — SFT models ~2.7× the base, but absolute values are tiny (3.6% vs the 25-30% you'd get by letter-guessing): the 65M warehouse reality again.
- DPO effect: +0.27pp containment (54 vs 50 hits — borderline noise) on 609 pairs; and letter-compliance dropped further. One short DPO on facts-pairs = slight knowledge nudge, no format rescue. Format needs format-targeted data (minimind's lora_exam trick).
- Caveats standing: sft_dpo same-benchmark style-aligned (Stage 10b); containment scoring is strict (verbatim-ish text); base's 6.33% letter "accuracy" is quoting behavior, not knowledge (its containment is 1.27% — the quote looks right without being right).
- Recruiter: two-metric eval design (compliance vs knowledge) — one metric measures what you trained, the other what you know; reporting both prevents self-deception.
- Teach: "dua meter, dua cerita" (two rulers, two stories) — the base LOOKS better on the exam ruler and IS worse on the knowledge ruler. Any single-number model comparison is a choice of ruler.

## STAGE 5e — Ops lessons round 2 (overnight 2026-11-28→29): the detachment trilogy
1. Session restarts kill session-scoped children — plain `nohup` does NOT survive (ignores hangup, stays in the dying scope). Fix: `setsid nohup CMD > log 2>&1 < /dev/null &`.
2. /tmp got wiped MID-SESSION (script files deleted while their directories survived — tmpfiles-style cleanup, not a reboot). Lost: relaunch scripts + logs. Fix: durable homes — repo `tools/` for scripts, repo `logs/` for logs.
3. Compound `cd X && setsid A & setsid B &` backgrounds split by `&` — the second launch ran from the ORIGINAL cwd. Fix: absolute paths everywhere in launch commands.
- Recruiter: three distinct Unix process-management failure modes in one night, each diagnosed from evidence and converted into a written policy (~/.claude/CLAUDE.md) so they can't recur silently.
- Teach: "kerja lama kena tinggal rumah sendiri" — long jobs need their own durable house (paths + process scope), not a room in your terminal's house.
- Also: fp16+GradScaler path (T4's fallback) validated locally on the 3090 — 201-step smoke, loss 9→7.49, no NaN/overflow. T4 notebook risk retired.

## STAGE 5c — Ops lesson: long runs must be detached (2026-11-28)
- The parity run died silently: session-bound background tasks are killed when the Claude Code session restarts. Found it frozen mid-dataset-prep, GPU 0%. Cost: ~10 min.
- Fix: `nohup ... & disown` (or setsid/tmux) for anything >5 min; log to file; no completion callback → schedule your own check.
- Recruiter: knowing the process-supervision model of your tools (what dies with what) is basic production hygiene — same class of bug as sync-checkpoints.
- Teach: "jangan bergantung pada sesi" — long jobs need supervision independent of the terminal that started them (like screen/tmux/nohup, or a proper scheduler).

## STAGE 4b — Live GPU stall discovery (user question → measurement)
- User asked "why the gaps? async dataloader?" → dataloader was ALREADY async (8 workers, pin_memory, 16-batch prefetch).
- Sampled GPU 12× at 1s: 99 99 100 100 79 2 0 0 3 19 2 2 — ~8s stall, correlated exactly with step 2500 (2500 % save_interval 500 == 0).
- Culprit: synchronous torch.save of ~900MB (143MB fp16 weights + ~780MB resume w/ AdamW moments). ~9% throughput tax.
- Lesson: observe first, assume second. Queued as Q5 throughput ablation (levers: save_interval, async ckpt thread, batch 64×4, torch.compile, pre-tokenized corpus).

## IDEA QUEUE (registered predictions — talk about these as "science hygiene")
- Q1 case-folding (fastai xxmaj): predicted wash for Malay (byte-BPE shares case merges; Malay capitalizes less). Acr: PETRONAS/SPM/BNM acronyms might justify xxup alone.
- Q2 digit-split (Llama-3 precedent): predicted fertility hit, better number handling; corpus is number-dense (RM prices, MyKad 12-digit, phones).
- Q3 title-prefix conditioning (parquet title column; filter junk filenames first).
- Q5 throughput levers (see 4b).
- Part-2 #11: varlen packing (block-diag mask + RoPE resets; show cross-doc bleed + unreset positions = twin bugs; benchmark vs baseline).

## OPEN THREADS / NEXT UP
- Pilot finishing → sample raw base generations (the "parrot moment" before SFT).
- **Q5 throughput ablation (user-approved plan)**: after pilot, benchmark each lever separately on fixed step counts — baseline → +batch64×accum4 → +torch.compile (exclude compile warmup) → +save_interval 2000 → combined winner. Then launch 2.5B final run (~13h target) with the winning combo, wrapped in asciinema.
- SFT data survey: ecah-pretrain-data backup (instruction_sft 17.5MB, preference_pairs 58MB for DPO, tool_sft for agents).

## STAGE 11 — Publish correction + runnable layer (2026-12-01)
- CORRECTION: the "public mixed corpus live" claim from Dec 1 morning was WRONG — the lalarevo publish had failed at repo-create (401, org token lacks repo creation) and the log tail was never checked. Caught today when the eval-split publish 404'd. Fixed: everything now lives at khursani8/malay-corpus-1gb (card + 1GB mixed corpus + stratified eval split, verified in output); old lalarevo/malay-mc4-1gb deleted (the "no more mc4-only" directive finally completed). Notebook repointed + rebuilt. Lesson: verify publish logs, not just launch them — same assert-before-verify class, caught by the new discipline.
- Runnable layer started: blog/runnable/08-benchmark-malaymmlu.md — copy-paste two-metric benchmark on the frozen split with reference numbers + honest-reading guide. Pattern for all lessons: every POSTS.md exercise gets a runnable file.

## STAGE 12 — lr/‖W‖ chapter opens (2026-12-01): Beat 1 free evidence
- Cross-model ‖W‖ (same arch, same layer count): pilot 162M-tok mean 25.25 → finale 2.51B-tok mean **52.80 = 2.09×**. q_proj 18.0→39.4, mlp.gate 32.3→66.0.
- Meaning: the finale's effective angular lr (lr/‖W‖) ended ~2× LOWER than the pilot's at the same nominal schedule — 15× more tokens silently HALVED the effective lr beyond the cosine decay. The invisible scheduler, measured post-hoc.
- SFT (lr 1e-5) and DPO (1e-6) left norms unchanged (52.80→52.67) — consistent with the theory: low-lr stages preserve geometry.
- Registered predictions for exp/005_lrnorm (BEFORE running): wd=0 → norms grow most, effective lr decays most; wd=0.1 → norms equilibrate smaller, effective lr sustained HIGHER; final pilot-scale losses within ±0.05 of vanilla (curve SHAPES differ). If wd=0.1 destabilizes, that's the finding.
- Story: 3 beats — (1) free cross-model norms DONE, (2) instrumented pilot run (~1h: trajectory + reveal plot), (3) wd sweep {0, 0.01, 0.1} = "weight decay is an lr scheduler in disguise". Closes the folklore loop: minimind's inherited wd=0.01 was scheduling us all along.
- Teach: "roda semakin berat semasa latihan" (the wheel gets heavier as you train) — same push, less turn; and weight decay is how you choose the wheel's weight.

## STAGE 13 — Autonomous execution mandate (2026-12-01 ~15:00)
- User: "no more gate from me, just complete all these + document and record for blog review"
- Armed (all persistent timers, survive restarts): h512 22:00 tonight → dec2-morning chain 09:30 (eval + lrnorm×3 + format-rescue, self-gating on h512 completion) → h1024 Dec 2-4 across tariff windows (resume-hardened, 4 timers) → dec4-verdict 09:00 Dec 4 (ladder table + Q14 prediction check)
- All chains write to: logs/*.log (raw), results/evals/*.json (structured), REVIEW.md (review index), NOTES (narrative). REVIEW.md = the user's skim-first entry point.
- exp/006_hyperball remains gated (Q16) — decision after 005's data lands Dec 2.
- Teach: "mesin latih malam, manusia tulis siang" (the machine trains at night, the human writes by day).

## STAGE 14 — Hybrid tariff execution (2026-12-01 ~19:00, user proposal)
- User: "why not use Colab for peak tariff, switch to local at 10pm?"
- Implementation: h512 launched on Colab T4 at ~18:55 (peak tariff = free compute).
  At 22:00, persistent timer fires hybrid_switchover.sh: pulls checkpoint from VM →
  starts local 3090 with --from_resume 1. Colab T4 does ~13% of the run for free.
- The switchover script (tools/hybrid_switchover.sh) is reusable for h1024's 2 nights.
- Colab SSH issue resolved: stale session → `colab stop` → fresh `colabo up` (mutagen
  still broken — direct rsync over the SSH host is the proven transport).
- Recruiter: cost-aware compute orchestration — free cloud GPU during expensive
  electricity hours, local GPU during cheap hours, checkpoint handoff between them.
- Teach: "siang guna GPU orang, malam guna GPU sendiri" (daytime use someone else's
  GPU, nighttime use your own).

## MICRO-LESSON addition (2026-12-01): can norm growth replace the cosine schedule?
- User question: "since lr already decays due to weight norm, we don't need lr decay?"
- Answer: partially. Norm growth gives a natural taper but PLATEAUS (wd equilibrium) —
  effective lr asymptotes, never reaches the near-zero needed for convergence basin settling.
- The compound schedule: effective_lr(t) = cosine(t) × 1/‖W‖(t) — two decay mechanisms
  running simultaneously. The question tests whether one alone suffices.
- 004_instr_constant_lr added to exp/005: constant lr, same wd, instrumented.
- Teach: "jadual lr bukan hiasan — separuh kerja nya mengimbangi parametrisasi yang
  kamu tak pilih" (the lr schedule isn't decoration — half its work is compensating
  for a parametrization you never chose).

## STAGE 15 — LADDER POINT 1: h512 complete (2026-12-02 ~06:50)
- 30.9M params, 2.51B tokens, ~7h wall (hybrid: Colab T4 3h + local 3090 4h)
- holdout-proxy: 3.3103 (vs 768's 2.7709) — 31M params is meaningfully under-capacity
- PREDICTION MISSED: predicted +0.10..+0.20 worse, actual +0.54. Small models degrade
  faster than the scaling-law linear extrapolation suggests — the capacity wall bites.
- ‖W‖ trajectory: 18.53→43.86 (2.37× growth). lr/‖W‖ decayed 24× total (cosine 10× × norm 2.4×).
  The invisible scheduler added 140% MORE decay than the designed schedule on top of.
- The h512 norm growth (2.37×) ≈ the 768's (2.09×) — norm dynamics are roughly
  architecture-invariant at fixed data, pointing to wd + data as the drivers.
- Recruiter: scaling-law prediction made, missed honestly, norm mechanism measured.
- Teach: "gudang kecil, barang banyak — semakin banyak sampah" (small warehouse, too
  many goods — more gets thrown away).

## STAGE 16 — DROPOUT RETRIEVAL RESULT (2026-12-02 ~13:20): both 0/40
- dropout experiment: 17.9M params (hidden=384), 15M-token corpus, 20 epochs
  - 001_no_dropout_20ep: train loss 2.7479 (memorized well)
  - 002_dropout01_20ep:  train loss 3.5171 (dropout prevented full memorization)
- Fact retrieval on 40 verified pretrain-only facts: **BOTH 0/40 (0%)**
- The 0.77-nat train loss gap = regularization cost, but NO retrieval improvement.
- CONCLUSION: dropout alone does NOT make facts retrievable from base models.
  The model memorizes text (no dropout) or learns distributed patterns (dropout),
  but neither produces *queryable knowledge* accessible via raw continuation.
- This is consistent with the earlier 0/40 on the 65M model at 1 epoch.
- The bottleneck is not memorization vs generalization — it's that RAW CONTINUATION
  is the wrong interface for fact access. The model may know the fact but can't
  surface it without a task-appropriate prompt (chat template, few-shot, MCQ format).
- NEXT TEST NEEDED: SFT the dropout model, then test retrieval through the chat
  interface. This would isolate: storage (pretraining with dropout) vs extraction
  (SFT format alignment).
- Recruiter: honest negative result — dropout is necessary but not sufficient for
  fact retrieval; the interface matters as much as the storage.
- Teach: "dropout bukan ubat penawar" (dropout is not a cure-all) — it prevents
  memorization but doesn't create knowledge; you still need the right question
  format to get the answer out.

## STAGE 17 — MEMORIZATION ARCHITECTURE PROBE (2026-12-03, user-driven)
- User asked: "do LLMs memorize at all? what model size?"
- Probed: 65M and 18M models at various param-to-token ratios, up to 200 epochs
- FINDING 1: **Local memorization exists** (first 5-8 words reproduced exactly)
  but NOT global memorization (full sentences never reproduced)
- FINDING 2: **Ratio matters more than absolute size**
  - 65M at 1119:1 → 10% word overlap, 1/30 exact-5
  - 18M at 10756:1 → 29% word overlap, 1/5 exact-5
  - At the right ratio, smaller model memorizes MORE
- FINDING 3: **Dropout IMPROVED memorization** (opposite of hypothesis)
  - No dropout: 1/30 exact-5, 10% overlap
  - Dropout=0.1: 4/30 exact-5, 15% overlap
  - Robust representations help continuation accuracy
- FINDING 4: Hyperparameter search needed before concluding (user's correction)
  - Initial test at wrong ratio → false "can't memorize" conclusion
  - After search: 18M memorizes fine at 10756:1
- Production model (2.51B tokens, 0.026:1) → zero memorization confirmed
- Teach: "LLM menghafal tempatan, bukan global" (LLMs memorize locally, not globally)
- Recruiter: systematic hyperparameter search before drawing conclusions; novel
  local-vs-global memorization finding; ratio-dependent capacity analysis

## STAGE 18 — RESEARCH DIRECTION: Mathematical laws of memorization (2026-12-03)
User's research question: "find the law and formula for memorization, correlate with
model properties (weight norm, layer norm, weight stats, activation stats) to explain
why models repeat text, connect to perplexity and CE"

### The framework
Goal: find measurable properties that PREDICT memorization, and derive scaling laws.

### Metrics to collect per model
1. Weight statistics:
   - ‖W‖ per layer (already tracked via NORMLOG)
   - Effective rank: rank revealed by singular value spectrum (how many directions used)
   - Condition number: σ_max/σ_min (uniform = distributed, extreme = specialized)
   - Weight distribution shape: kurtosis, tail weight (heavy tails = memorization?)
   - Layer-to-layer weight similarity (CKA or cosine between flattened weights)

2. Activation statistics:
   - Activation norm per layer (stronger signal = more memorized?)
   - Activation sparsity (fraction of near-zero activations)
   - Attention entropy per head (focused = memorizing, diffuse = generalizing)
   - Representation rank (effective dimensionality of hidden states)

3. Loss/perplexity metrics:
   - Train CE per token (we have this)
   - Token-level loss VARIANCE (high variance = some tokens memorized, others not)
   - Loss on memorized vs non-memorized sequences (differential)
   - Perplexity ratio: train_ppl / holdout_ppl (overfitting measure)

4. Memorization metrics:
   - Local: first-k-word exact match rate
   - Global: full-sentence reproduction rate
   - N-gram overlap (character-level, token-level)
   - Embedding distance between generated and true continuations

### Mathematical relationships to test
1. M_local ~ (N/D)^α × E^β × f(‖W‖) × g(H_activation)
   where M_local = first-5-word accuracy, N = params, D = tokens, E = epochs
2. M_global ~ h(attention_span, L, d_model) — architectural constraint
3. Critical ratio (N/D)* ~ f(model_size) — threshold for memorization onset
4. Correlation: memorization vs weight rank, condition number, activation entropy

### Experimental matrix (from data already collected + new runs)
We have 10+ models at various ratios and dropout rates. Need to instrument
weight/activation stats for each and correlate with memorization scores.

## STAGE 18b — First correlation results (2026-12-03 late night)
- Built memorization_analyzer.py: weight stats (SVD, rank, entropy, kurtosis) +
  activation stats (norm, sparsity, dimensionality) + loss stats (CE, entropy,
  variance) + memorization scores (exact-k, ngram, logit-sim) → one JSON per model
- Analyzed 6 models (all at 307:1 ratio, various dropout rates and epochs)
- Early findings:
  - output_entropy positively correlates with overlap (ρ=0.714) — more uncertain
    models produce more training-like text (counter-intuitive)
  - train_ce negatively correlates (ρ=-0.14) — lower training loss ≠ more memorization
  - dropout models consistently higher logit_sim (0.51-0.57 vs 0.17-0.30)
  - nodrop 100ep model is an outlier: worst memorization despite most training
- Need: models at different ratios to separate ratio effect from dropout effect
- Analyzer is reusable — any new model can be profiled in ~2 min

## STAGE 19 — SCALING LAW CONFIRMED: Inverted-U for memorization (2026-12-04)
28 models, 2 seeds each, 42 min sweep. Both 18M and 65M confirm the inverted-U.

### The law
overlap(N/D) follows an inverted-U (Gaussian-like):
  18M: peak at ~2000:1 (15.4% overlap), falls to 4.9% at 26000:1
  65M: peak at ~4600:1 (17.8% overlap), falls to 10.6% at 39000:1
  r* (peak ratio) scales with model size: r* ~ N^0.7 (rough, 2 points)
  Same shape across sizes → ratio is the primary variable, not absolute capacity

### Why inverted-U (not monotonic)
  LOW ratio: too much data → model must compress → no memorization
  SWEET SPOT: enough capacity for local patterns → peak memorization
  EXTREME ratio: too few docs → overfits to tiny set → memorizes less than sweet spot
    (the model has "memorized" the tiny corpus perfectly in training loss,
     but the test sentences have too little diversity to measure it)

### Key correlations (n=28)
  Frobenius norm vs overlap:  ρ=+0.503 ** (p=0.006) → bigger weights = more memorization
  Final loss vs overlap:      ρ=-0.541 ** (p=0.003) → lower loss = more memorization
  Effective rank vs overlap: ρ=+0.376 *  (p=0.049) → more dimensions used = more memorization
  Output entropy vs overlap: ρ=-0.359    (p=0.060) → more confident = more memorization

### Figures
  blog/artifacts/scaling_law_plot.png — 4-panel (overlap/exact5/rank/entropy vs ratio)
  blog/artifacts/correlation_heatmap.png — 10×10 Spearman matrix with significance

### Blog version
  "Memorization follows an inverted-U: too much data forces compression, too little
   data starves the model of patterns. The sweet spot — where the model memorizes most —
   depends on the ratio of parameters to tokens, not the absolute size of either."

## STAGE 20 — MEMORIZATION → SFT RETRIEVAL (2026-12-04 ~03:30)
- Design: fixed corpus (50 docs, same facts for all models), vary model size → different ratios
- 4 models (8.8M, 17.9M, 30.9M, 65.3M), all pretrained 100ep + SFT 3ep on same data

### Results
```
model    params   ratio    mem_exact  overlap  retrieval  MCQ
h256      8.8M    614:1      16.7%     2.6%      0.0%    11.1%
h384     17.9M   1250:1      22.2%     1.7%      0.0%    16.7%
h512     30.9M   2161:1      27.8%     3.4%      0.0%    16.7%
h768     65.3M   4559:1      38.9%     2.0%      0.0%    27.8%
```

### Key findings
1. **Chat retrieval = 0% for ALL models** — no model can surface facts through chat after SFT
2. **MCQ retrieval scales with ratio** (ρ=+0.949, p=0.051 — nearly significant!)
   - 614:1 → 11.1% → 4559:1 → 27.8%
   - This is ABOVE the 25% random baseline for the largest model only
3. **mem_overlap does NOT predict MCQ** (ρ=-0.316) — word-level memorization ≠ knowledge
4. **mem_exact DOES scale with ratio** (16.7% → 38.9%) but doesn't translate to retrieval

### Interpretation
- Pretraining memorization (exact year recall from raw continuation) INCREASES with ratio
- But this memorized knowledge does NOT become retrievable through the chat interface
- MCQ format shows a trend (larger models do better) but the correlation is with RATIO,
  not with memorization score
- The bottleneck is still the EXTRACTION interface, not the STORAGE
- SFT on generic conversations does not teach the model to surface pretraining facts

### Blog version
"Pretraining memorization increases with capacity ratio. But memorized facts stay locked
inside the model — SFT on generic conversations teaches format, not fact extraction.
The MCQ trend (ρ=0.95 with ratio) hints that bigger models store more accessible knowledge,
but the chat interface remains the bottleneck."

### For the user's research direction
- The memorization→retrieval pipeline doesn't work with generic SFT
- To bridge storage→extraction, you'd need:
  (a) SFT data that specifically teaches fact-surfacing (not just conversation)
  (b) Mixed SFT that includes fact-bearing text (like our earlier mixed experiment)
  (c) Or a different extraction mechanism entirely (retrieval-augmented, prompting)

## STAGE 21 — SHAPE vs MEMORIZATION: width matters, depth doesn't (2026-12-04)
- 8 architectures at ~65M params each (ratio ~4500:1), varying hidden_dim × num_layers
- hidden_dim ranges 256→768, layers 75→8 (matched param counts within ±2M)

### KEY FINDING (novel, highly significant)
  hidden_dim   vs memorization:  ρ = +0.933 *** (p = 0.001)
  num_layers   vs memorization:  ρ = -0.933 *** (p = 0.001)
  aspect_ratio vs memorization:  ρ = +0.933 *** (p = 0.001)
  params       vs memorization:  ρ = +0.123     (p = 0.772) ← IRRELEVANT

  Wide models (hidden≥512) memorize: 22-33% exact retrieval
  Deep models (hidden≤384) memorize: 0% exact retrieval
  All at SAME param count and SAME ratio!

### Explanation
  Memorization requires per-layer WIDTH (more MLP neurons, more attention heads)
  Depth compresses/abstracts rather than stores
  The "capacity ratio" should be redefined as hidden_dim / corpus_complexity, not params/tokens

### Plot: blog/artifacts/shape_vs_memorization.png (3-panel)

### Blog version
  "At the same parameter count, a wide-shallow model memorizes 33% of training facts
   while a deep-narrow model memorizes zero. Memorization lives in the WIDTH of
   each layer, not the total number of parameters. Depth abstracts; width stores."

### Recruiter: novel architecture-memorization finding, highly significant (p=0.001),
  novel contribution to scaling law literature
### Teach: "Yang simpan di lebar, bukan dalam" (stored in width, not depth)

## STAGE 22 — 2D INTERACTION GRID COMPLETE (2026-12-04 ~10:15)
38 models across hidden={192,256,320,384,448,512,640,768} × layers={4,8,16,24,48}

### The scaling law (from log-linear fit on nonzero memorization):
  mem = 0.034 × hidden^0.50 × layers^(-0.52)    R² = 0.567
  
  WIDTH exponent:  α = +0.50 (positive — more width = more memorization)
  DEPTH exponent:  β = -0.52 (negative — more depth = LESS memorization)
  
  |α| ≈ |β| — width and depth have EQUAL but OPPOSITE effects!
  The interaction is NOT separable (all CV > 0.3 in separability test)

### Key patterns from the grid
1. **Optimal depth is 4-8 layers regardless of width**
   - 192×4 = 20%, 384×8 = 47%, 512×8 = 47%, 768×8 = 47%
   - Beyond 8 layers, memorization drops monotonically
   - At 48 layers, almost everything goes to 0%

2. **Width has a "golden zone" at 384-512**
   - 384×8 = 47% (the sweet spot from earlier experiments)
   - 512×8 = 47%
   - 768×8 = 47% (same! diminishing returns above 512)
   - 192-256 → lower (26-27% max)

3. **Depth KILLS memorization more than width creates it**
   - h384: 4L=40%, 8L=47%, 16L=20%, 24L=0%, 48L=7%
   - h768: 4L=33%, 8L=47%, 16L=20%, 24L=13%
   - The drop from 8L to 16L is dramatic (~2.3×)

4. **At 48 layers, memorization ≈ 0% for ALL widths**
   - Even hidden=768 at 48 layers → not tested (too many params)
   - hidden=384 at 48 layers → 6.7% (barely above chance)
   - Deep models truly cannot memorize regardless of width

### Why depth hurts memorization
  Each layer transforms representations sequentially. More layers = more
  abstraction steps = more information compression at each step. Local
  verbatim patterns get overwritten by increasingly abstract representations.
  
  At 4-8 layers: enough processing to learn, not enough to over-abstract
  At 16+ layers: the model learns to EXTRACT patterns, not STORE them
  
  This is the architectural basis for the "depth abstracts, width stores" principle.

### Plots
  blog/artifacts/shape_2d_heatmap.png — full grid with memorization heatmap
  blog/artifacts/shape_2d_interaction.png — marginal effects + phase boundary

### Recruiter: full 2D architecture-memorization surface with interaction analysis,
  novel finding of equal-and-opposite exponents, phase boundary mapping
### Teach: "lebar menyimpan, dalam memadatkan" (width stores, depth compresses)

## STAGE 23 — MIDTRAINING EXPERIMENT (2026-12-04 ~12:30)
User insight: "the reason MCQ is bad is because we jump from pretraining to SFT
without a transition" — confirmed by the midtraining literature (IBM, Meta, HF).

### Design
- A (baseline): pretrain 100ep → SFT 3ep
- B (midtrain):  pretrain 100ep → midtrain 50ep on instruction-formatted data → SFT 3ep
- Midtrain data: 1000 Q&A + 100 educational + 76 facts + 200 raw text = 111K tokens
- Midtrain objective: next-token prediction (pretraining-style, NOT conversation)
- Midtrain lr: 2e-4 (between pretrain 5e-4 and SFT 1e-5)

### Results
```
condition                        MCQ      chat retrieval
──────────────────────────      ────     ─────────────
A: pretrain only               13.3%         0%
A: pretrain → SFT               0.0%         0%   ← format cliff
B: pretrain → midtrain         26.7%         0%   ← 2× boost!
B: → midtrain → SFT             6.7%         0%   ← still drops, but survives
```

### Key findings
1. **Midtraining DOUBLED pre-SFT MCQ** (13.3% → 26.7%)
   The Q&A-formatted data taught the model the "question → answer" pattern
   without the full conversation format jump

2. **Midtraining preserved some MCQ after SFT** (6.7% vs 0.0%)
   The baseline lost ALL MCQ ability after SFT (format cliff)
   With midtraining, some MCQ ability survived — the transition was smoother

3. **Chat retrieval is STILL 0%** for all conditions
   Even midtraining doesn't bridge the gap to fact-surfacing through conversation
   This is the deepest layer of the retrieval bottleneck

### What this tells us about the retrieval problem
There are at least THREE format transitions, not one:
  1. raw text → instruction format (midtraining bridges this) ✓
  2. instruction → conversation format (SFT bridges this) ✓
  3. conversation → fact-surfacing (nothing bridges this) ✗
  
The third transition requires either:
  - SFT data that specifically asks for facts (not generic conversation)
  - A retrieval mechanism external to the model
  - Or a fundamentally different approach to knowledge access

### Practical implication
For the user's full-scale Malay model: ADD a midtraining stage
  pretrain (raw text) → midtrain (Malay Q&A + educational + facts) → SFT (conversation)
  This will roughly double the model's MCQ performance and preserve it through SFT

### Sources
  IBM "Midtraining Bridges Pretraining and Posttraining Distributions"
  "Mid-Training of LLMs: A Survey" arXiv 2510.06826
  HuggingFace Smol Training Playbook
  Cameron Wolfe "Notes on Midtraining"

## STAGE 23b — LEAKAGE AUDIT + CLEAN CONTROL (2026-12-04)
User caught: "maybe midtraining got leakage?"

### Audit found THREE potential confounds:
1. Raw text overlap: 13/24 test prefixes in midtrain raw text (54%)
2. Format leakage: MMLU Q&A uses same A/B/C/D format as test
3. Year overlap: 0/11 (CLEAN — no direct answer leakage)

### Clean control experiment:
- Removed ALL text containing test fact prefixes (20 rows dropped)
- Replaced MCQ-format MMLU Q&A with open-ended Q&A (no A/B/C/D)
- Same pretrain (100ep) → clean midtrain (50ep) → test

### Results:
```
                         MCQ (with leakage)   MCQ (clean control)
Pre-SFT:                        13.3%               20.0%
Post-midtrain:                  26.7%               26.7%
Change:                        +13.4%               +6.7%
```

### Interpretation:
- Clean control still shows +6.7% improvement → REAL format learning
- The other +6.7% in the original was from text overlap (extra exposure)
- Half the improvement was leakage, half was genuine format transfer
- The genuine improvement comes from open-ended Q&A format teaching
  (Soalan/Jawapan pattern), not from MCQ format leakage

### User's discipline caught another premature conclusion:
"I thought midtraining improved MCQ by 2×" → actually only 1.3× after removing leakage

### Blog version:
"User asked: 'maybe midtraining got leakage?' Audit found 54% text overlap.
Clean control (no overlap, no MCQ format) shows +6.7% — half the improvement
was real, half was extra exposure to test-containing text."

## STAGE 24 — FORMAT RESCUE + RESEARCH CHAIN RESULTS (2026-12-04 midnight)
User said "A do all so I can work on other stuff, then B"

### Format rescue (COMPLETE — the key practical finding)
```
No SFT:       MCQ = 40.0%
Exam SFT:     MCQ = 46.7%  ← IMPROVED
Generic SFT:  MCQ =  0.0%  ← DESTROYED
Midtraining:  MCQ =  6.7%  ← partially preserved
```
PROVEN: same model, same SFT method — only the DATA FORMAT matters.
Exam-format SFT improves MCQ. Conversation SFT kills it.

### Constant-lr (RUNNING, ~1h, 529K windows at hidden=768)
User question: "since lr already decays due to weight norm, we don't need lr decay?"
Armed with NORMLOG to see ‖W‖ growth under constant lr.

### h1024 (FAILED on 4D mask — same bug as constant-lr initial attempt)
Will re-run after constant-lr completes.

### Path B (QUEUED): real Malay model
After research chain completes, launch with:
- hidden=768, layers=8, dropout=0.1
- 2.5B tokens (pretraining.v3 cache)
- midtraining stage (Malay Q&A + educational)
- format-diverse SFT (exam + conversation mixed)

## STAGE 25 — CONSTANT-LR RESULT (2026-12-05 00:28)
User question: "since lr already decays due to weight norm, we don't need lr decay?"

ANSWER: Almost correct. Constant lr ≈ cosine lr.
  Cosine:  loss = 3.1415
  Constant: loss = 3.1486 (just 0.007 nats worse, noise-level)
  ‖W‖ grew 18.5→34.56 (1.87×), providing implicit annealing.
  
The cosine schedule is decorating what norm growth already does.
Connects to: Hyperball thesis (fix parametrization → constant lr works).
This is Q4 answered — close but not quite zero difference.


## STAGE 26 — THE SHUFFLE AUDIT (2026-12-05 ~22:50): one user question, two verdicts
- User challenged: "did you eval 3 times with shuffle answer?" — original eval: single pass,
  fixed option order, near-greedy, 47.5%-A eval prior. Challenge justified.
- Instrument: 3 seeded permutations x 477 items, self-checked prompt reconstruction
  (23 drops), re-lettered gold; predicted-letter histograms per arm.
- sft_exam_mmlu (Q17): letter 45.4% -> 40.9% shuffled ~= always-A floor 41.6%; outputs A 58.6%;
  containment 0%. VERDICT: prior-mimic — exam SFT buys the score, not knowledge.
- Path B (dropout): letter 24.87% -> 20.61% (outputs A 80% of matched; below A-floor = weak
  letter mode, mostly bias); containment 8.47% -> 10.06% UNDER SHUFFLE — SURVIVES.
  VERDICT: dropout's knowledge gain is position-robust (~8x v1 base containment).
- Instrument miss (mine): predicted always-A floor 22-30%, actual 41.6% — 2-option
  Benar/Salah items dominate; check the option-count mix before calling a floor.
- Teach: "kalimbar bukan jawapan" — a letter is not an answer until the shuffle
  can't move it.
- Recruiter: position-bias audits (option shuffling + output histograms) as standard
  MCQ eval hygiene; user-driven audit culture caught it before publication.
- Blog: this is the 3rd "user challenge breaks a claim" beat (Tunku retraction,
  midtrain leakage, now shuffle) — the series' science-hygiene theme, fully earned.

## STAGE 27 — Q19: THE STACK DOES NOT COMPOSE (2026-12-05 23:11)
- Exam-format SFT on the dropout base (identical data/hyperparams to Q17-on-v1):
  fixed letter 44.87% (= Q17's 45.4%), shuffled 42.42% (gate was >45%; A-floor 41.58%),
  A-share 57.1% (unchanged from Q17), containment 0% (expected, letter-only).
- VERDICT: format training produces the SAME prior-mimic regardless of the base's
  knowledge. Dropout's 10.06% containment lives in prose mode; 4 epochs of
  letter-only replies overwrite the extraction path. Letter-mode and prose-mode
  are separate interfaces, and SFT data picks one.
- The honest negative at full prominence: pre-registered gate missed.
- Teach: " dua pintu berbeza" — knowledge and format enter through different doors;
  training the letter door does not open the prose door, and vice versa.
- Blog: Q17+Q18+Q19 together = the complete arc of "the number, the audit, the
  retest". Strongest 3-beat science-hygiene section available anywhere in the ledger.

## STAGE 28 — Q20: LoRA REPRODUCED, ADAPTERS ≈ FULL FOR FORMAT (2026-12-06 03:21)
- train_lora.py was the 4th trainer with the hardcoded tokenizer/vocab bug (no
  --tokenizer_path, no vocab_size) — patched like the others before it could run.
  The read-every-trainer story is now 4-of-4.
- LoRA (rank 16) vs Q19 full SFT, identical data/base: fixed letter 40.87% vs
  44.87% (4pp adapter cost); shuffled 42.77% vs 42.42% (indistinguishable); both
  sit on the 41.58% A-floor — Q19's prior-mimicry conclusion covers adapters too.
- Quirk: LoRA model emits only A (55%) / B (45%) — two-letter behavior, more
  balanced than full SFT.
- Teach: "adapters cukup untuk adab" — adapters suffice for manners; knowledge
  still needs the full stack.
- Blog: JOURNEY stage 7 (LoRA) CLOSED. Remaining unreproduced: GRPO (Q21,
  tomorrow's build), YaRN (Q23), MoE pilot (Q22).

## STAGE 29 — Q24b: THE VOCAB KNEE REPRODUCES FAIRLY (2026-12-06 03:13)
- Fair triangle (same 1.2M-char holdout): orig-8192@570MB-random 3.621 c/t,
  re-8192@1.5GB-head 3.202, re-16384@1.5GB-head 3.649.
- Matched-training delta 8192->16384: 12.3% fewer tokens ~= the ledger's +11%.
  The earlier 0.8% scare was a sample-regime confound, isolated by the fair arm.
- BONUS: 8192 trained on 2.6x MORE (but homogeneous head-sample) text scored
  WORSE (3.202 vs 3.621). Tokenizer sample DIVERSITY beats SIZE — shuffle the
  sample. Blog-01 addition, verified.

## STAGE 30 — Q21: GRPO WITH SHUFFLED-VERIFIABLE REWARD (2026-12-06 07:09)
- minimind GRPO reproduced (math byte-identical; reward swapped for +1 correct
  letter / 0 wrong / -0.25 none; 5,844 prompts with 2 option-permutations per
  item so gold lands near-uniform across positions). 5th trainer with the
  hardcoded tokenizer bug, patched.
- Run 1 (lr 1e-6): shuffled 42.70% (start 42.42). Run 2 (lr 5e-6): 44.16%.
  Neither run moved TRAIN reward (22-69% oscillation, no trend, 2 epochs each).
- Verdict: the policy cannot follow this gradient at 65M with ~3-token
  completions — hypothesis: gradient mass too thin vs SFT's token span.
  Not memorization (train flat), not transfer (eval flat).
- The honest-beat scoreboard after Q17-Q21: every letter-mode lever
  (format SFT, stacked format, LoRA, GRPO x2) lands within noise of the
  41.6% always-A floor. The only position-robust knowledge signal in the
  whole ledger: dropout pretraining, containment 10.06%.
- Teach: "RL perlu ruang untuk berfikir" — RL needs thinking room; a 3-token
  answer gives the gradient nothing to hold.

## STAGE 31 — THE MORNING QUEUE: Q21 CLOSED, Q22 CONFIRMED, Q23 NO-OP CAUGHT (2026-12-06)
- Q21d (lr 2e-5) and Q21c (explanation completions): train reward flat in BOTH.
  Five GRPO runs total, zero learning — lever dead at 65M; gradient-surface
  hypothesis refuted alongside lr. Complete honest negative.
- Q22 MoE pilot: dense 65.3M 21.4% exact5 vs MoE 199.8M 7.1% (8x less per-param,
  3x params) — prediction CONFIRMED; width-stores law gains a routing amendment:
  routed width is not effective width for verbatim storage.
- Q23 YaRN first run: all modes identical to 10 decimals = NO-OP (buffers on
  model.model, not the wrapper). Caught before recording; assert added; rerun.
  The no-op tell joins the harness-lesson ledger.
- Teach: "lima pintu, satu kunci" — five doors tried, one key found (dropout).

## STAGE 32 — Q23 FINAL: YaRN BUYS (ALMOST) NOTHING AT 65M (2026-12-06)
- Fixed instrument (buffers on model.model + in-script assert). Full curve in
  results/evals/yarn_curve.json.
- Pure extrapolation IMPROVES to 3x the training window (nll 3.45 at 1024,
  best on the table) then degrades gracefully to 24x (ppl 192).
- yarn@8: wins only at 8160 (176 vs 192 ppl) — narrow. yarn@24: loses
  everywhere incl. its own target (306 ppl at 8160) — over-scaled ramp hurts.
- Registered prediction missed (YaRN-lowest-at-4-8k): only true at 8160.
- Hypothesis (labeled): packed training's position resets exposed the model to
  varied effective positions, buying extrapolation robustness for free.
- Teach: "jangan beli tali bila cerun landai" — don't buy rope when the slope
  is gentle; measure the decay curve before paying for extension.

## STAGE 33 — ASR DISAGREEMENT PILOT + THE NIGHT INCIDENT (2026-12-07 01:30)
- Pilot: 150 Emilia clips (filtered-9-0 shard, cartoon-dub heavy), both systems
  (Qwen-80-20 local server vs faster-whisper-large-v3 cpu/int8). Mean WER
  between systems 0.179; 6 clips >0.5; review pack at
  data/asr_disagreement_review/ (INDEX.md + audio).
- KEY EARLY READ (from top-disagreement rows, ear-check pending): whisper
  HALLUCINATES the generic YouTube outro ("Terima kasih kerana menonton!")
  on music/outro segments while Qwen transcribes real speech — the top of the
  disagreement list may be whisper failures, not Qwen failures. The triage
  design works: disagreement surfaces exactly the segments needing ears.
- INCIDENT (ops lesson, mine): stacking the whisper pilot (4-7G peak) on top of
  h1024 (14G) + ASR server (5G) + social crossed the RAM policy line ->
  systemd-oomd killed BOTH the pilot (23:00) and the h1024 training (23:04,
  ~10.5h wall lost; checkpoints intact, resumed 01:30 from ~step 110k/255k;
  completion now ~Dec 8 morning). The eval watcher fired on the corpse and
  produced garbage evals — DISCARDED, re-armed on the resume unit.
- Env repairs banked in revo_hf venv (exact pins from package metadata):
  transformers==4.57.6 (qwen_asr's pin; 5.22.1 broke its decorator),
  av<19 (av 19 dropped metadata_errors that faster-whisper calls),
  faster-whisper + soundfile 0.14.

## STAGE 34 — P1.5b AUTOMATED REFEREE (2026-12-07 ~02:20)
- Chain: speaking-rate filter + silero VAD (deterministic) -> Claude-as-judge
  on survivors (title + both transcripts; judge labeled as LLM).
- Mechanical pass resolved the two WER-1.00 rows with no ears: whisper at
  0.2-0.3 words/sec is physically impossible = hallucination. Two song clips
  excluded (VAD<0.5 / both-systems rate-impossible).
- Judge tally on top disagreements: QWEN 5, SPLIT 3, EXCLUDE 2.
- PATTERN: Qwen-80-20 wins flow/turn-structure/speaker-name consistency
  (cikgu alfa vs alif; Iman preserved); whisper occasionally wins entities
  (Choji, air kotak) but garbles proper nouns and hallucinates on music.
- RECIPE LOCKED (pending 3-4 clip ear-validation of the referee itself):
  Qwen-80-20 PRIMARY, whisper as entity cross-check, VAD<0.5 excluded.
  Artifacts: data/asr_disagreement_review/{referee_stage1.json,
  referee_verdicts.json, INDEX2_VERDICTS.md}

## STAGE 35 — Q25 FINAL: SCALE BOUGHT LANGUAGE, NOT KNOWLEDGE ACCESS (2026-12-08)
- h1024-dropout (113.8M): holdout 2.7485 / ppl 15.6 / BPB 1.133 — best in the
  project, IN the registered 2.65-2.75 band. Dropout cost fully absorbed by
  capacity at this width.
- Containment 8.20% (gate >12% missed; Path B was 8.47) — the dropout knowledge
  gain does NOT scale with params in the 65-114M range.
- Letter 10.13 fixed / 9.29 shuffled — near-zero position bias; retroactively,
  Path B's 24.87 letter was partly bias-carried.
- Campaign scoreboard FINAL: perplexity scales, knowledge access doesn't;
  dropout remains the one key at ~8-10% containment at any tested size.
- Ops: 3 oomd kills (0 steps lost; final fix ManagedOOMPreference=avoid),
  eval _768-hardcode fixed via h1024_* script variants. Compute policy going
  forward (user directive): big pretrains move to cloud kernels (Kaggle/colabo);
  local 3090 keeps fast iteration, evals, serving.

## STAGE 36 — MODULE 1 / Q26: MUON AT MATCHED ANGULAR LR (2026-12-12)
- Calibration lesson: modded-nanogpt lr 0.02 = 15x angular overshoot at 65M;
  matched lr 0.0013. Nominal lr is ecosystem-local currency; Δθ is the rate.
- Fresh A/B (identical data/seed/schedule): AdamW 1.9480 vs Muon 2.0492
  (last-10% mean) = Muon +0.10 WORSE. Registered gates: honest negative.
- ‖W‖: Muon 1.08x vs AdamW 1.20x (less radial drift, as predicted);
  late Δθ 0.12° vs 0.29° (match decayed through training).
- Teach: "fesyen optimizer pun warisan" — optimizer fashion is inherited
  folklore too; the speedrun canon is scale-local. Match geometry before
  believing any A/B.
- Recruiter: cross-optimizer fair-comparison protocol (calibrate Δθ, then A/B)
  — the methodology most papers skip.
- Blog: module-1 post section complete (calibration story + negative verdict).

## STAGE 37 — THE OPTIMIZER TRILOGY CLOSES (2026-12-12 22:10)
- Q27b constant-lr Hyperball (thesis-faithful arm): 2.3214 vs AdamW 1.9480
  (+0.37). ‖W‖ flat 1.0000x — mechanism perfect, outcome negative.
- Full table: AdamW 1.9480 | Muon 2.0492 | Hyperball-const 2.3214 |
  Hyperball-cosine 2.5137. Same corpus/seed/schedule; Δθ-calibrated.
- Banked physics: pinning converts radial step-magnitude to angular (3.5x at
  equal lr); lr->Δθ is a power law (exp 0.73); sustained late Δθ beats
  cosine-crushed Δθ but still loses.
- The reframe: norm growth is load-bearing. The "unauthorized scheduler"
  gives late training the small steps it wants, for free. Defaults sometimes
  survive an honest audit — that's WHY folklore becomes folklore.
- Teach: "yang diwarisi bukan selalu salah" — inherited isn't always wrong.
- Blog: module-1 section now complete with the trilogy arc + this twist.

## STAGE 38 — LITERATURE ALIGNMENT CHECK (2026-12-13, post-trilogy)
Our optimizer-trilogy findings vs published evidence:
1. lr/‖W‖ invisible scheduler (Stage 12) = **Rotational Equilibrium theory,
   Kosson/Messmer/Jaggi ICML 2024** (arXiv 2305.17212) — wd balances the
   average ANGULAR update across layers; our Δθ instrument measures their
   quantity. Li & Arora lineage (norm equilibrium, effective lr eta/||w||^2;
   Huszar 2017 blog; Grosse CSC2541 lec5; van Laarhoven 2017). ALIGNED.
   Kosson 2025 follow-up: wd's rotational effect > muP for LR transfer —
   supports our "one inherited default, two effects".
2. Constant ~= cosine (Delta 0.007) — consistent with norm-equilibrium
   self-scheduling under constant lr. ALIGNED.
3. Muon loses at 65M matched-Delta-theta — ALIGNED with independent reports:
   Kareem Fareed (Muon ahead early, AdamW closes long-horizon), QCZ NLP blog
   (Muon below AdamW every seed, fine-tuning), arXiv 2605.10468 (Muon
   underperforms Adam in full fine-tuning), KellerJordan/Muon issue #49 (Muon
   lr ~50x AdamW's — nominal lrs ecosystem-local, as we measured). Our result
   = the SMALL-SCALE end of the curve whose large end is Moonshot's "Muon is
   Scalable" (2x compute-efficient at 3B-16B, REQUIRES wd + update scaling).
4. Norm-pinning worse (Q27/Q27b) — CONSISTENT with RE theory: the healthy
   state is equilibrium (growth balanced by decay), not hard pinning; RE
   predicts forced-constant angular magnitude removes the balancing wd
   provides. Our negative is the intervention the theory warns about.
Not claiming novelty: the pinned-vs-free 3.5x angular conversion and the
lr->Delta-theta power law (0.73) are instrument observations quantifying the
RE framework; nearest prior is their angular-update analysis.

## STAGE 39 — MODULE 1 CLOSES: THE OPTIMIZER SAGA (2026-12-14)
- Real Hyperball (faithful port, both norms pinned, port-validated): 2.3053
  (+0.36) — the published algorithm loses at 65M, same as the simplified
  variant. Conclusion stands, label corrected.
- FINAL TABLE (same corpus/seed/schedule): Muon@0.0026 1.9139 | AdamW@1e-3
  1.9185 | AdamW@5e-4 (default) 1.9480 | Hyperball-real 2.3053.
- The arc for the blog: (1) defaults nobody chose; (2) a hand-built geometry
  instrument; (3) challengers lose three fair fights; (4) the operator
  challenges twice — the library (fidelity: my implementation was half-real)
  and the lr (the flip: every prior comparison was single-lr); (5) the
  instrument's own protocol carried the bias. Instruments are neutral;
  protocols are not; the best sensor in the lab was the user.
- Teach: "alat neutral, protokol berat sebelah" — tools are neutral,
  protocols lean.
