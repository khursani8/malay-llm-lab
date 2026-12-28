# REPRODUCTION-POST-EVIDENCE.md — evidence pack for post 02 (repro story)

Assembled 2026-12-05 night, while the recovery chain runs. Post 02 = "how I
reproduced minimind for Bahasa Melayu". Post 03 (four-stages analysis) keeps
JOURNEY-POST-EVIDENCE.md. Shared headline numbers (holdout 2.7709, tokenizer
fertility, twin reel) live THERE — this pack owns the reproduction-specific
material. Voice: user drafts; Claude supplies numbers + provenance only.

Verification marks: ✅ verified this week against artifact/log · 📓 NOTES.md
ledger · 🆕 fresh tonight, provenance listed.

---

## THE CLAIM UNDER TEST (the post's spine)

- minimind README's stated budget: "2 hours, RMB 3, one 3090". 📓 Stage 4d
- Our Malay reproduction, measured: **21 hours wall across tariff windows,
  2.51B tokens, ~10.5 kWh ≈ RM2.30–5.50 by TNB bracket** (cost math shown,
  not rounded — RM DECISION still pending, flag carried from the other pack).
- Result: train 2.6945 (beat the 2.85 projection) · holdout 2.7709 / ppl 16.0 /
  BPB 1.142. ✅ final_loss.txt + finale_eval.txt:52
- Framing: the claim survives translation with amendments — bigger language
  budget (2.5B tok vs minimind's smaller default), same hardware class, same
  order of electricity cost. Honest both ways.

## THE THREE BUGS (read-the-code-you-run section)

1. **Hardcoded vocab ceiling**: trainer hardcoded `vocab_size=6400` and
   tokenizer path `../model` → would crash on the first Malay token id ≥6400
   with our 8192 tokenizer. Patched: `--tokenizer_path` + `vocab_size=len(tokenizer)`. 📓 Stage 4
2. **Silent 74% truncation**: default `max_seq_len=340` vs docs averaging
   ~1300 tokens → default settings would train on a quarter of the corpus,
   no warning. Fixed data-side: 1100-char paragraph-boundary chunks,
   650,264 chunks, 99.8% kept. 📓 Stage 4
3. **Same bug in all three trainers**: the SFT trainer carried the identical
   hardcoded path/vocab bug — found while opening the SFT chapter. Pattern,
   not accident: teaching repos copy themselves. 📓 Stage 8

## THE FOLKLORE AUDIT (original angle — keep prominent)

- minimind never sets β₂ or weight decay: `optim.AdamW(model.parameters(), lr=...)`
  inherits PyTorch defaults → β₂=0.999, wd=0.01. Nobody chose these values;
  the framework did. wd=0.01 accidentally matches Llama-3-405B. 📓 Stage 4e
- README justifies none of: epochs, lr 5e-4, warmup 0, batch 32×8. Only
  annotated param: max_seq_len=340 ("Chinese 1 token ≈ 1.5-1.7 chars"). 📓 Stage 4d
- Community consensus since GPT-3/Llama: β₂=0.95, wd=0.1, warmup few-hundred
  steps. minimind skips the β₂ convention entirely, by omission. 📓 Stage 4e
- The quotable: "I searched the whole README for why 5e-4. It's not there.
  Nobody's is. Defaults are inherited folklore until you ablate them." 📓
- Downstream proof the folklore matters: our wd=0.01 sets the ‖W‖ equilibrium
  → the invisible lr/‖W‖ scheduler — one inherited default, two effects. 📓 Stage 12

## THROUGHPUT ENGINEERING (measured, one lever at a time)

| lever | result | prediction was |
|---|---|---|
| save_interval 500→2000 | ≈+6-7% | ✓ 7-8% |
| batch 64×accum 4 | +8% | ✓ 5-15% |
| torch.compile | **−13%** | ✗ predicted +25-60% |
| packed on pre-chunked corpus | +4% | — |
| **packed on RAW corpus** | **+44% (fill 0.572→0.880)** | just under 1.5-1.9× |

📓 Stage 5b — full table + the interaction lesson (chunking and packing are
alternatives, not stackable; 196-tok chunks can't pair into 340-tok windows).
- The 1am stall: GPU sampled 12× at 1s → `99 99 100 100 79 2 0 0 3 19 2 2`;
  correlated exactly with step 2500 (2500%500==0) → synchronous ~900MB
  torch.save; measured ~9% tax. ✅ artifacts/gpu_stall_checkpoint.txt
- Packing parity at equal tokens: pilot 3.2636 vs packed 3.2493 (Δ −0.014). 📓 Stage 5d

## THE RUN (timeline for the narrative)

- 2.51B tokens, 255,035 steps, ~21h across tariff windows (10:10→14:00,
  22:15→08:20). 📓 Stage 7
- Resume proven: Δ0.0005 nats across an 8h pause. 📓 Stage 7
- Colab death + local rescue: T4 session died 03:30 at 6.3h (free-tier cap);
  02:34 checkpoint mirror resumed on the 3090 at exactly step 6,001, loss
  continuous 2.04. 📓 Stage 9
- vLLM co-tenancy cost ~10%, then disabled. 📓 Stage 7
- 🆕 **The driver incident (2026-12-05, tonight)**: unattended-upgrades
  silently swapped NVIDIA userspace 580.178→580.196 at 06:47 while the 12h
  Path B run was 38% done (apt history.log + unattended-upgrades.log, times
  verified); the trainer survived on its already-loaded context and finished;
  every new CUDA process then failed (error 804) until reboot. Post-fix:
  `/etc/apt/apt.conf.d/51_nvidia-no-auto-update.conf` blacklists nvidia from
  auto-updates (dry-run verified). The line that writes itself: "the training
  outran the upgrade that was trying to replace the ground under it."

## WHAT CAME OUT (pointer section, numbers live in the other pack)

- The parrot model: "tahu bercakap, tak tahu menjawab" — base reel ✅ twin_reel/finale_eval
- Report card two-metric crossing ✅ — JOURNEY-POST-EVIDENCE.md S7
- ⏳ TONIGHT: Path B (dropout=0.1 rerun) holdout + Q17 exam-format transfer
  verdict — slots exist for both; if Q17 lands before publishing, it's the
  closing beat (format cliff measured on the real benchmark).

## Cost-of-reproduction ledger (for the ending)

- Hardware: 1× RTX 3090 (used market ~RM2.5-3k — don't state as fact without
  checking; [NEED: price check or drop])
- Electricity: ~10.5 kWh finale ≈ RM2.30-5.50 (bracket math shown in-post)
- Colab T4 free tier: did ~13% of the h512 ladder run (Stage 14) — free
  compute exists, at session-death risk (proven twice)
- Human: nights and mornings, machine-trains-at-night pattern

## STAGE-CHECK ADDITIONS (2026-12-06 morning queue — all verified)

- **YaRN (Q23)**: minimind's model ships NATIVE YaRN (`precompute_freqs_cis`
  rope_scaling with gamma-ramp) — the extension experiment rides the repo's own
  code, which is itself a reproduction finding (the capability was there all
  along, undocumented in the README). Curve: results/evals/yarn_curve.json
  (rerun after the no-op fix — numbers pending this section update).
  Ops beat: first run assigned RoPE buffers on the wrong object (CausalLM
  wrapper vs model.model) — all three modes identical to 10 decimals —
  caught by the no-op tell before recording. INSTRUMENT LESSON for the post.
- **MoE (Q22)**: dense 65.3M 21.4% exact5 vs MoE 199.8M 7.1% at the same 50-doc
  100ep probe — 8x less memorization per-param at 3x params. Routed width is
  not effective width. ✅ moe_pilot.json
- **GRPO (Q21, five runs)**: verifiable-letter reward, five variations
  (lr 1e-6/5e-6/2e-5, 64-token explanations) — zero train-reward movement in
  all five. The stage REPRODUCES (algorithm + evals + 12-min loop); the scaling
  does not transfer to 65M. "RL needs thinking room" — full saga in
  logs/q21{,b,c,d}_grpo.log.
- **LoRA (Q20)**: adapters = full SFT for format (shuffled-indistinguishable),
  4pp fixed-order cost; train_lora.py was the 4th hardcoded-tokenizer trainer.

### YaRN curve (final, fixed instrument — nll on held-out long text)
| length | none | yarn@8 | yarn@24 |
|---|---|---|---|
| 340 | 3.74 | 3.86 | 3.95 |
| 1024 | **3.45** | 3.70 | 4.01 |
| 4096 | 4.44 | **4.39** | 5.22 |
| 8160 | 5.26 | **5.17** | 5.72 |

Story beats: extrapolation IMPROVES to 3x window (registered "cliff before 2k"
missed); YaRN@8 wins only >=12x, narrowly; YaRN@24 loses everywhere including
its own target. "Don't buy rope when the slope is gentle."
