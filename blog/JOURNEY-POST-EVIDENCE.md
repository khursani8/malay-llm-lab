# JOURNEY-POST-EVIDENCE.md — evidence pack for the journey post

Assembled 2026-12-05 ~10:55. Every number below traced to its artifact and
(re)verified today unless marked otherwise. Voice drafting happens in the post
file; this is the quarry. Verification marks: ✅ re-verified against artifact
today · 📓 recorded in NOTES.md (primary artifact volatile/moved) · ⏳ pending.

Post structure = WRITING-PLAYBOOK.md §5A, REVISED 2026-12-05 (user): the post
now OPENS on the motivating question — what does each training stage actually
buy? — and the journey becomes the answer. Order: S0 (motivation + vehicle) →
S2/S3 (the build) → S4/S5 (what pretraining bought) → S0b (the four-door
ledger = the answer) → S7 (report card) → S8/S9 (ledger + next). Numbers here
are FINAL — if you write a different number in prose, one of us made an error.

---

## S0 — Motivation: the question (new opening, 2026-12-05)

The motivating question, user's own framing: **understand pretraining,
midtraining, SFT, post-training (RL) — what does each stage actually DO?**

Why from-scratch answers it (available argument): you can't see what a stage
buys if you inherit someone else's stage handoffs — from scratch, every
handoff is yours and every claim is measurable. Why Malay as the vehicle:
the 1.92× tokenizer tax (S4) makes it non-trivial, there's no English-prior
shortcut to hide behind, and every token of data is a choice you made.

Visual for the opening — the SAME question, three models (✅ twin_reel.txt):
- Q: "Apa ibu negara Malaysia?"
- BASE (pretrained only): fluent rambling that never answers —
  "Saya rasa ada sesuatu yang telah berlaku di Malaysia..."
- TWIN-A (SFT from random init): " untuk dan.<|im_end|>" — garbage, stops on time
- TWIN-B (SFT from the base): confident ministry-press-release nonsense about
  LRT Sentral and Kementerian Pengangkutan — perfect manners, zero knowledge
- Caption writes itself: pretraining bought the language, SFT bought the
  manners, neither bought the answer.

## S0b — The four-door ledger (the ANSWER section — what each stage bought)

Everything the journey measured, sorted by stage. All numbers verified this
pack unless marked 📓. Honest-n flags included — keep them in the prose.

**Door 1 — PRETRAINING buys language machinery, not a database:**
- Twin gap: identical SFT from random init vs from base — twin-A stuck ~7.3
  loss @200 steps vs twin-B ~2.7 start (final 6.65 vs 1.90 per NOTES S9). 📓
- Embedding geometry self-organizes: mahkamah→hakim/peguam/pendakwaan;
  nasi→roti/ayam/restoran; Malaysia→Sabah/Kelantan. ✅ finale_eval.txt
- Induction heads: PARTIAL (RM-pattern ✓, abstract-pattern ✗). ✅ finale_eval
- But facts: single-exposure retrieval sft_big 0/40 · twin 0/40 · base 2/40. ✅
  pretrain_retrieval_scores.json
- Capacity frame: 65M × ~2 bits ≈ 16MB of Malaysia. Facts need ~100+
  exposures (Allen-Zhu); ours got 1–5. 📓 S10e
- Memorization is ratio-governed (28-model inverted-U, peak r* ~ N^0.7) and
  lives in WIDTH: ρ(hidden,mem)=+0.933, ρ(depth,mem)=−0.933 at equal params. ✅
  (sequel-hook detail; one line in this post)

**Door 2 — MIDTRAINING buys format transition #1 (raw text → Q&A):**
- Same model, +50ep midtrain on 111K tok of Q&A: MCQ 13.3% → 26.7% (that's
  2/15 → 4/15, **n=15 — say it**). ✅ midtrain_experiment.json
- User's leakage challenge halved the claim: 54% of test prefixes appeared in
  midtrain raw text; clean control: real gain +6.7%, apparent +13.4%. 📓 S23b
- After SFT it decays to 6.7% (vs 0% without midtrain — the cliff is softer).

**Door 3 — SFT buys manners + the extraction interface, and DESTROYS exam format:**
- Facts battery 1/20 → 5/20 (small) → 6/20 (big): the interface (+4), not
  knowledge (10× data bought +1, within noise). ✅ facts_scores.json
- Tunku caveat travels with it: the famous correct answer came through the
  SFT data door (1,103 rows), not extraction. ✅ re-grepped today, S6.
- The crossing: letter-compliance 6.33% → 1.07% / containment 1.27% → 3.33%. ✅
- Format cliff on its own data: MCQ 40.0% before generic SFT → 0.0% after;
  exam-format SFT instead: 46.7%. Same model, same method, only data format
  differs. ✅ format_rescue_v2.log
- Chat alignment OVERWROTE few-shot pattern-completion: sft_big echoes
  instruction templates even with 3-shot examples; only the unaligned base
  plays the task. 📓 S10e

**Door 4 — POST-TRAINING (DPO) buys preference polish — at this scale, borderline:**
- 609 stratified pairs: containment 3.33% → 3.60% (+0.27pp = 54 vs 50/1500),
  letter further down. Verdict as recorded: borderline noise, reported as
  such. ✅ mmlu JSONs
- ⚠️ same-benchmark style-alignment label (ids mechanically disjoint 0/578).

**The deeper answer (the post's thesis):** the stages aren't a knowledge
ladder — they're a FORMAT ladder. Storage (pretraining: exposure counts +
architecture width govern it) is a different axis from extraction (which
format unlocks it). A model can store a fact and still fail every format you
ask it in; and each format you teach overwrites a previous one. Available
one-liners (pick/rewrite in your voice): "pretraining builds the engine,
SFT builds the steering wheel, and the seatbelt is RL" / "tahu bercakap,
tak tahu menjawab" (S5, NOTES) / the twin-reel caption above.

---

## S1 — Cold open (pick one, both verified)

**Option A — the 1am GPU stall** (watching, not assuming):
- GPU sampled 12× at 1s: `99 99 100 100 79 2 0 0 3 19 2 2` — ~8s dead stop.
  ✅ blog/artifacts/gpu_stall_checkpoint.txt
- Correlated exactly with step 2500 (2500 % save_interval 500 == 0) →
  synchronous ~900MB `torch.save` (143MB fp16 + ~780MB AdamW resume state).
  Measured tax: ~9% of epoch (40 saves × 8s over ~65 min). ✅ same artifact
- Kicker: the dataloader was ALREADY async — 8 workers, pin_memory, prefetch.
  The gap wasn't loading. 📓 NOTES Stage 4b.

**Option B — 13 vs 44 tokens** (the equity number, best visual):
- "Perdana Menteri Malaysia berkata ekonomi negara dijangka berkembang pada
  tahun ini." → 44 tokens (stock minimind zh/en tokenizer) vs 13 (ours).
  📓 NOTES Stage 2 / draft post §demo. Visual needs regenerating for the post
  (original in /tmp — volatile). TODO if used as hero image.

## S2 — The wager (why Malay, why from-scratch, what it costs)

- Hardware: 1× RTX 3090 24GB, personal machine. 📓 Stage 0
- Corpus found locally after the "0.64GB vs 16GB" three-corpora confusion:
  47.6B chars ≈ 12B tokens — mc4 12,496,548 docs / 46.3B chars + 68 domain
  configs (mahkamah 706M chars, 28,950 court judgments; hansard; healthcare;
  textbooks). 📓 Stage 1
- Sizing on paper BEFORE spending GPU-hours: Chinchilla 20 t/p → 1.3B minimum
  for 64M; chose 2.5B (~40 t/p, overtrained-small regime; TinyLlama ~2700 t/p,
  MaLLAM ~82 t/p). 📓 Stage 1
- Model: 65.29M params (768 hidden × 8 layers). ✅ logs/malay_model.log header
  ("Model Params: 65.29M")
- ⚠️ **COST NUMBER — DECISION NEEDED (do not publish before resolving)**:
  - NOTES line 28 says "≈ RM15 for the pilot" — looks wrong/rough (pilot was
    ~63 min).
  - POSTS.md L0 says "RM3/night" — probably a misread of minimind's README
    ("2 hours, RMB 3" — China tariff, China currency). 📓 Stage 4d
  - Honest computation: ~500W system draw × 21h finale ≈ 10.5 kWh ≈
    **RM2.30–5.50** at TNB domestic rates (RM0.218–0.52/kWh by bracket).
    Pilot (~1h) ≈ RM0.15–0.30.
  - Recommendation: publish the computation, not a round number — "the whole
    21-hour finale cost about as much as a plate of nasi lemak + kopi" with
    the kW×h×tariff math shown. Fits the playbook's falsifiable-specifics rule.

## S3 — The map (six stages, what each bought)

| stage | what it bought | headline number | status |
|---|---|---|---|
| corpus | 12B-token curated national corpus | 47.6B chars, 68 domains | 📓 S1 |
| tokenizer | 1.92× cheaper Malay | 1.82 → 3.50 c/t | ✅ draft post table (347,505 vs 667,800 tokens on 1.2M-char holdout) |
| pretrain | language machinery | 2.51B tok, train 2.6945 / holdout 2.7709 | ✅ artifacts/final_loss.txt + finale_eval.txt:52 |
| SFT | conversation manners | twin 6.65 vs 1.90; facts 1/20→6/20 | 📓 S8/S9 |
| DPO | preference polish | +0.27pp containment (borderline — say so) | ✅ mmlu JSONs (54 vs 50 /1500) |
| eval | two-metric report card | format↔knowledge crossing | ✅ below |

Wall time honesty: finale planned at 12.1h, actually ~21h across tariff
windows (vLLM co-tenancy ~10%, resume pauses). Use 21h, footnote the 12.1
projection. 📓 S5b/S7

## S4 — Proof beat A: the tokenizer tax (fertility table ready)

- Held-out 1.2M-char sample: stock 6400 → 667,800 tokens (1.82 c/t);
  Malay 8192 → 347,505 (3.50 c/t) = **−48% tokens = 1.92× more model per
  GPU-hour**. ✅ blog/01-...md:39-46
- Vocab-size ladder: 6400→3.35, 8192→3.50, 16384→3.89 c/t. Knee at 8192
  (+4.5% fertility for +1.4M params; 16384 = +6.3M params = embedding 18% of
  model). 📓 Stage 2 / ✅ draft post
- Drop-in discipline: same 36 specials, same Qwen chat template, byte-identical
  recipe — only the training text changed. ✅ draft post:39
- Stance available (Goedecke rule): tokenizer choice is a budget decision, not
  a nationalism gesture — the number just happens to be the equity argument.

## S5 — Proof beat B: preflight (know WHEN you're right)

- Fresh model initial loss must equal ln(vocab). Measured **9.140 vs
  ln(8192) = 9.011** before any GPU-night. Batch shape [32,340], max token id
  8177 < 8192, 57.2% supervised, 0 truncated rows. 📓 Stage 4 (preflight
  output); trajectory start ✅ artifacts/pilot_loss_trajectory.txt (step 20
  → 9.14)
- Two bugs caught reading the trainer first (never burned a GPU-hour):
  hardcoded vocab_size 6400 → would crash on first Malay token ≥6400; default
  truncation would silently discard ~74% of the corpus (fixed: 1100-char
  paragraph-boundary chunks, 99.8% kept). 📓 Stage 4
- The same hardcoded-path bug existed in the SFT trainer too (3 of 3 trainers
  pattern). 📓 Stage 8

## S6 — Proof beat C: the retraction (most credible paragraph we own)

- Morning claim: "SFT taught the model to extract the Tunku fact from
  pretraining." User challenged → grep every stage's data:
  - **sft.v2 (big): 1,103 rows contain "tunku", 348 contain "perdana menteri
    pertama"** — ✅ RE-RUN TODAY while assembling this pack (grep -ci on
    data/sft.v2.jsonl; exact match to Stage 10d's 2026-12-01 counts)
  - sft.v1 (small): 41 tunku rows ✅ same re-run
- Corrected attribution: the correct answer came through the SFT door
  (~6k+ exposures across epochs), not pretraining extraction. Base model
  sampling: 0/6 prompts produce Tunku (outputs = civil-service letters,
  1MDB fragments, drug-act legalese). 📓 Stage 10d
- Cascade: the 5→6 facts gain (small→big SFT) is partly data coverage, not
  extraction stability. Facts battery: base 1/20, small 5/20, big 6/20 —
  ✅ results/evals/facts_scores.json
- What survives the correction: twin gap (random-init twin stuck ~7.3 vs
  base twin ~2.7 loss — pretraining's value is language MACHINERY). 📓 S8
- The rule (post-gold): every "model knows X" claim needs a provenance grep
  with exposure counts. Elegance is not evidence.

## S7 — Report card (two metrics that cross)

Frozen stratified 2,009-item eval; letter on 1,500 subset. All ✅ vs
results/evals/mmlu_*.json + mmlu_containment_pass.log (re-read today):

| model | letter-compliance | knowledge-containment |
|---|---|---|
| base | **6.33%** (95/1500) | 1.27% (19/1500) |
| sft_big | 1.07% (16/1500) | **3.33%** (50/1500) |
| sft_dpo | 0.93% (14/1500) | **3.60%** (54/1500) ⚠️ |

- The crossing: chat-SFT traded exam-format compliance (~6× down) for prose
  knowledge expression (~2.7× up). Each model wins the metric it was shaped
  for. One-ruler comparisons are a choice of ruler.
- ⚠️ label travels with sft_dpo: trained on the same benchmark's train slice
  (style-aligned; ids mechanically disjoint — 0/578 leakage, verified Stage
  10b). Label, don't hide.
- Honest floor: 3.6% containment vs 25-30% random-guess letter floor — the
  65M warehouse reality. Say it.

## S8 — The ledger + what's queued

Done: reproduction pipeline end-to-end (tokenizer → pretrain → SFT → DPO →
eval); throughput ablation (compile −13% ✗, packing +44% ✓ — prediction
table incl. our misses, NOTES 5b); lr/‖W‖ invisible-scheduler instrument;
28-model memorization sweep.

Queued (teasers only): Q14 params ladder (h512 point done: 3.3103 holdout-
proxy, prediction missed +0.10..0.20 vs actual +0.54 — the capacity wall;
h1024 rung pending after a mask bug), Q1/Q2/Q3 tokenizer ablations, Q7 Liger,
Q8 Muon, Q9 dedup, Q16 Hyperball.

Sequel-hook bank (PART 2 material, one line each in the post):
- Inverted-U memorization law (28 models): peak at ratio r* ~ N^0.7;
  scaling_law_plot.png + correlation_heatmap.png ✅ results/evals
- Width stores, depth compresses: 8 archs at ~65M, ρ(width,mem)=+0.933 vs
  ρ(depth,mem)=−0.933 at SAME params; 2D grid 38 models: mem ≈ 0.034 ×
  hidden^0.50 × layers^−0.52 (|α|≈|β|, equal-and-opposite). ✅ shape_2d_grid.json
- Midtraining: doubled pre-SFT MCQ — then the user's leakage challenge halved
  it (clean control +6.7% real vs +13.4% apparent). 📓 Stage 23/23b,
  ✅ results/evals/midtrain_experiment.json
- Format rescue: same model, same method — exam-format SFT 46.7% MCQ vs
  generic conversational SFT 0.0%. 📓 Stage 24
- Constant-lr vs cosine: 3.1486 vs 3.1415 — "the cosine decorates what norm
  growth already does." ✅ logs/lrnorm_004_v2.log

## S9 — ⏳ Path B finale (lands ~18:00 tonight)

malay-model.service: 768×8, dropout=0.1, 2.5B tokens, midtraining-informed
recipe. At pack time: step 154,200/255,035 (60.5%), ‖W‖ 64.0, Δθ 0.55-0.59.
Slots to fill after eval:
- holdout (bar to beat: **2.7709** — but dropout=0.1 raises train loss, so
  the comparison needs its own paragraph, not a bare delta)
- train loss final; facts battery; MMLU two-metric card; generation reel
- NOTE for prose: this is v2 of the model — the post can either end on the
  v1 numbers (clean story, Part-2 tease) or include v2 if it lands before
  publish. Recommend: draft with v1 finals, slot v2 as the closing beat.

## Reproduce-the-headline commands (playbook §6 requirement)

- Fertility: encode the demo sentence with both tokenizers (runnable/01)
- Preflight: initial-loss check cell (notebook / runnable L3)
- Holdout: eval_llm.py against out/pretrain_ms_final_768.pth on
  dataset/ms_holdout_2k.jsonl
- Tunku grep: `grep -ci tunku data/sft.v2.jsonl` → 1103 (this IS the
  retraction demo — cheap, devastating, copy-pasteable)

## S0b UPDATE — door 4 closed hard (2026-12-06)

Door 4 (post-training) final form across the whole campaign:
- DPO: +0.27pp containment, borderline (registered)
- GRPO with shuffled-verifiable reward: FIVE runs (lr x3, long-completions),
  zero train-reward movement — the lever is dead at 65M under minimind GRPO.
  The complete letter-mode scoreboard: format SFT 42.4%, stacked 42.4%, LoRA
  42.8%, GRPO 40.5-44.2% — all within noise of the 41.6% always-A floor.
- The ONLY position-robust knowledge signal in the ledger: dropout
  pretraining, containment 10.06% under shuffle (~8x base).
- Thesis line for the post: "five doors, one key" (lima pintu, satu kunci).
