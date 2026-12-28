# REVIEW.md — per-day review index (for blog writing)

Updated at each milestone. Skim this to find: what landed, where the evidence lives,
what to write about. Companion to NOTES.md (raw material) and JOURNEY.md (status).

---

## Dec 1 (setup day — everything armed)

**What landed:**
- exp/results/data structure live (10 retroactive configs, sha256-pinned data, launcher)
- Colab protocol (push/pull scripts, survival mirrors, execution.json provenance)
- Public presence: github.com/khursani8/minimind-ms + HF khursani8/malay-corpus-1gb
  (with eval split) + old mc4-only repo deleted
- Beat 1 free evidence: ‖W‖ doubles from 162M→2.51B tokens (25.25→52.80)
- Claim discipline + experiment discipline written into global CLAUDE.md + memory
- exp/004_scaleup armed (h512 tonight 22:00, h1024 Dec 2-4 nights)
- exp/005_lrnorm staged (3 instrumented runs, registered predictions)
- exp/006_hyperball queued (gated on 005's verdict)

**Armed timers (all persistent, survive everything):**
- 22:00 Dec 1 → h512 launch (7-9h, done ~06:00)
- 09:30 Dec 2 → dec2-morning chain: h512 eval + lrnorm×3 + format-rescue (self-gating)
- 22:00 Dec 2 → h1024 start · 07:00 Dec 3 stop · 22:00 Dec 3 resume · 07:00 Dec 4 stop
- 09:00 Dec 4 → dec4-verdict: h1024 eval + ladder table + Q14 verdict

**Evidence to review:**
- logs/build_final_cache.log → packed cache stats
- logs/mine_facts.log → pretrain-only fact miner
- logs/pretrain_retrieval.txt → the 0/40 result
- logs/facts_probe.txt → facts battery
- results/evals/mmlu_*.json → two-metric report card
- logs/eval_*.txt → per-model telescope outputs (as they land)

**What to write about (when ready):**
- L0: the map (all stages done through DPO — the full pipeline exists)
- L1: tokenizer (draft + runnable/01)
- L2: data audits (Stage 8: 78% mismatch + 60% political)
- L3: preflight (every preflight PASS in logs)
- L4: loss curves (pilot 9.14→3.26, finale →2.69, +h512/h1024 as they land)
- L5: physics (Stage 7 telescope + Stage 10e retrieval + Stage 12 norms)
- L6: SFT (twin 6.65 vs 1.90 + Q15 null + Stage 10d retraction)
- L7: hygiene (Stage 10b leakage + 10c stratified + 10d provenance)
- L8: report card (two-metric table + format-rescue when it lands)

## Dec 1 evening addition: Hybrid tariff execution
- h512 started on Colab T4 at ~18:55 (user's idea: free GPU during peak tariff)
- At 22:00, timer pulls checkpoint → starts local 3090 for the night shift
- Evidence: logs/scaleup_h512.log (will contain both Colab and local portions)
- Write about: cost-aware compute orchestration as a practical skill

## Dec 2 morning: LADDER POINT 1 (h512) + ‖W‖ trajectory COMPLETE

**h512 (31M params, 2.51B tokens) — DONE:**
- holdout-proxy loss: 3.3103 (vs 768's 2.7709 full-set reference)
- gap: +0.54 worse → **worse than the +0.10..+0.20 prediction**
- embedding telescope: semantic clusters already forming (mahkamah→hakim/peguam, nasi→roti/ikan/ayam)
- this is what under-capacity looks like: the model tried to learn 2.51B tokens
  with 31M params and the warehouse overflowed

**‖W‖ TRAJECTORY (the invisible scheduler, fully mapped on h512):**
- ‖W‖ grew 18.53 → 43.86 = **2.37×** over the run
- lr/‖W‖ decayed 2.70e-05 → 1.14e-06 = **24× total effective decay**
- decomposition: cosine contributed 10×, norm growth contributed 2.4× ON TOP
- the invisible scheduler added 140% more decay than the schedule you designed
- comparison: 768 model's norms also grew ~2.09× (25.25→52.80) — reproducible across sizes

**Files:** results/evals/scale_h512.json · results/evals/h512_normlog.txt (5,100 points)

## Dec 3-4: Memorization Research Marathon

### What landed (chronological)
1. **Dropout rate ablation** (0.0, 0.1, 0.3 at 50ep, hidden=384)
   - 0.1 is the sweet spot; 0.3 too destructive at small scale
   - Evidence: logs/dropout_rates_results.json

2. **Greedy vs sampled decoding** — neither memorizes at 17.9M
   - 0/30 exact for both; word overlap 7-16%
   - Evidence: logs/shape_vs_mem.log

3. **Memorization threshold probe** (tiny corpus, 65M model)
   - 65M at 1119:1 ratio → LOCAL memorization (first 5-8 words)
   - Architecture prevents full-sentence reproduction even at extreme ratio
   - Evidence: in conversation, NOT Stage 10e earlier

4. **Dropout IMPROVED memorization** (counter to hypothesis)
   - nodrop: 1/30 exact-5, drop.1: 4/30 exact-5
   - Robust representations help continuation accuracy
   - Evidence: in conversation

5. **Hyperparameter search correction** (user caught premature conclusion)
   - 18M at 1117:1 initially showed "no memorization" → wrong
   - After search: 18M at 10756:1 → 29% overlap (ratio was too low before)
   - Evidence: in conversation

6. **Scaling sweep** (28 models, 2 seeds, 42 min)
   - Inverted-U confirmed for both 18M and 65M
   - 18M peak at ~2000:1 (15.4%), 65M peak at ~4600:1 (17.8%)
   - Evidence: results/evals/scaling_law_data.json
   - Plots: blog/artifacts/scaling_law_plot.png, correlation_heatmap.png

7. **Memorization → SFT retrieval experiment** (4 model sizes)
   - Chat retrieval = 0% for ALL models regardless of memorization
   - MCQ correlates with ratio (ρ=+0.949) not with memorization score
   - Evidence: results/evals/mem_to_retrieval.json

8. **Architecture shape vs memorization** (8 shapes, matched ~65M params)
   - **BREAKTHROUGH**: width matters (ρ=+0.933***), depth doesn't (ρ=-0.933***)
   - params are IRRELEVANT (ρ=0.12, p=0.77)
   - Wide models memorize, deep models don't, at SAME param count
   - Evidence: results/evals/shape_vs_memorization.json
   - Plot: blog/artifacts/shape_vs_memorization.png

9. **2D interaction grid** (RUNNING, 38 models)
   - Full (hidden × layers) grid with heatmap, phase boundary, interaction test
   - Will show whether width×depth is separable or interactive
   - Evidence: results/evals/shape_2d_grid.json (when done)

### Key files to review for blog writing
- blog/NOTES.md — Stages 12-21 (all findings with numbers)
- blog/artifacts/scaling_law_plot.png — 4-panel scaling figure
- blog/artifacts/correlation_heatmap.png — correlation matrix
- blog/artifacts/shape_vs_memorization.png — width vs depth figure
- blog/artifacts/shape_2d_heatmap.png — full 2D map (when done)
- blog/artifacts/shape_2d_interaction.png — interaction analysis (when done)
- results/evals/*.json — all raw data

### The three headline findings for the blog
1. Memorization follows an inverted-U in capacity ratio (not a power law)
2. Memorization depends on WIDTH not total params (at fixed ratio)
3. Memorized knowledge does NOT become retrievable through standard SFT

### The one-sentence summary
"At the same parameter count, a wide-shallow model memorizes 33% of training
facts while a deep-narrow model memorizes zero — and neither can surface
those facts through a chat interface after standard SFT."

## Dec 5 morning: Path B Malay model progress
- 45% complete (115K/255K steps), loss 3.10, ‖W‖=60.07
- dropout=0.1, 65.29M params, 2.5B tokens (packed varlen, NORMLOG instrumented)
- Higher train loss than no-dropout (expected — regularization cost)
- ‖W‖ growing faster than no-dropout model (interesting — dropout may 
  cause the model to compensate by increasing weight magnitude)
- ETA ~18:30 tonight, then midtraining + SFT chain automatically
