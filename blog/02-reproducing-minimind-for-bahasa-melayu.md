# DRAFT v1 — Claude-written, every line yours to veto (playbook: you arbitrate wording)
# Status: awaiting red pen. Numbers are FINAL (REPRODUCTION-POST-EVIDENCE.md); flagged [DECISION]/[NEED] items at bottom.

---

# Reproducing minimind in Bahasa Melayu: 2.5 billion tokens, three bugs the README doesn't mention

*Part 2 of a series: training a Bahasa Malaysia language model from scratch, on a single RTX 3090, using the excellent [minimind](https://github.com/jingyaogong/minimind) as the blueprint. [Part 1](https://blog.khursani.dev/why-my-malaysian-llm-needed-its-own-tokenizer/) built the tokenizer.*

The first thing I did was read the trainer. The second was patch it, because it would have crashed on the first Malay token it saw.

minimind is a from-scratch LLM pipeline that fits in one repository: a 293-line model file, a tokenizer trainer, pretraining, SFT, LoRA, DPO, and RL, all in plain PyTorch. Its README makes a promise I wanted to test: two hours of training, RMB 3 of electricity, one RTX 3090. I ran that promise through Bahasa Melayu. It took 21 hours across tariff windows, 2.51 billion tokens, and about RM 5 of electricity, and the model landed where the math said it would. The interesting parts are everything between the promise and the landing.

Why reproduce instead of fine-tuning someone else's model? Because I wanted to know what each training stage actually does to the weights, and you cannot see that if you inherit someone else's handoffs between stages. From scratch, every handoff is mine, and every claim becomes measurable. Malay makes it honest: the tokenizer tax from Part 1 means no shortcut, and the corpus has to be built, not downloaded.

## Three bugs the README doesn't mention

The trainer hardcodes a vocabulary size of 6400 and a tokenizer path pointing at the stock Chinese-English model. My tokenizer from Part 1 has 8192 entries. The first Malay token with an id of 6400 or above would have crashed training, hours in. The fix is two arguments: a tokenizer path and `vocab_size=len(tokenizer)`.

The second bug is quieter. The default sequence length is 340 tokens, and my corpus documents average about 1,300. Default settings would have silently trained on a quarter of the corpus, no warning anywhere. I chunked the corpus at paragraph boundaries into 650,264 pieces and kept 99.8% of it.

The third bug is the pattern: when I opened the SFT chapter weeks later, the SFT trainer carried the identical hardcoded path and vocab. So did the LoRA trainer, and so did the GRPO trainer when I reached it this morning. Four of four trainers, same bug family. Teaching repositories copy themselves. Baca kod, jangan percaya README: read the code, don't trust the README.

## Defaults nobody chose

Reading the trainer closely turned up something stranger than bugs. minimind never sets the AdamW beta2 or weight decay. It calls `optim.AdamW(model.parameters(), lr=...)` and inherits PyTorch's defaults: beta2 of 0.999, weight decay of 0.01. Nobody chose these values; the framework did. The weight decay accidentally matches Llama-3-405B. The beta2 skips the 0.95 convention the whole field has used since GPT-3.

I searched the whole README for why the learning rate is 5e-4. It isn't there. Nobody's is. Defaults are inherited folklore until you ablate them, and the folklore has consequences: that inherited weight decay sets how fast the weight norms grow, which silently decays your effective learning rate on a schedule nobody wrote. I measured this. A constant learning rate run finished within 0.007 nats of the cosine schedule, because norm growth was already annealing the effective rate. The schedule was decorating what the parametrization did anyway.

## Making it fit the night

The pilot run had gaps in its GPU utilisation, so I sampled the card once per second for twelve seconds: 99, 99, 100, 100, 79, 2, 0, 0, 3, 19, 2, 2. Eight seconds dead, and the trainer log had just printed step 2500, which divides evenly by the checkpoint interval. Synchronous saving of a 900MB checkpoint, about a 9% throughput tax, measured not guessed.

Then I ablated the throughput levers one at a time with predictions written down first, and the predictions mostly lost. Bigger batches: +8%, as predicted. torch.compile made training 13% slower; I had predicted a 25 to 60% speedup. The winner was packing: concatenate short documents into full 340-token windows so the GPU stops computing padding. Fill went from 0.57 to 0.88, real throughput up 44%. The subtle part was learning that chunking and packing are alternatives for the same problem, not stackable; packing pre-chunked text bought 4% because 196-token chunks cannot pair into 340-token windows.

Packing also had to prove it didn't change what the model learns. At equal token budget, packed training finished at 3.2493 nats against the unpacked 3.2636. The block-diagonal attention mask and the position resets work.

## The run

2.51 billion tokens, 255,035 steps, about 21 hours across electricity tariff windows. A resume across an eight-hour pause reproduced the loss trajectory to within 0.0005 nats. A free-tier Colab session died mid-run at its 6.3-hour cap, and the checkpoint mirror picked up on the 3090 at exactly step 6,001.

On the last morning the operating system tried to kill it. Unattended-upgrades silently swapped the NVIDIA driver libraries at 06:47 while the run was 38% done. The trainer survived because Linux doesn't confiscate a process's already-loaded libraries; it finished, and every new CUDA process on the machine failed until I rebooted. The training outran the upgrade that was trying to replace the ground under it. The driver stack is now blacklisted from automatic updates.

Final numbers: train loss 2.6945 against a registered projection of 2.85. On a held-out 2,000-document set the model never trained on: 2.7709 nats per token, perplexity 16, 1.142 bits per byte. The model chooses among roughly sixteen equally plausible next words on unseen Malay.

## What came out

A parrot. Fluent Malay, domain vocabulary from court judgments and Hansard, and complete indifference to questions. Asked for the capital it answers with a bank contract. "Tahu bercakap, tak tahu menjawab": it knows how to talk, not how to answer. Pretraining built the language machinery; manners are SFT's job, and what each stage actually buys is measured in the next post.

## What it cost

Electricity: about 500W for 21 hours is 10.5 kWh, which is RM 2.30 to RM 5.50 depending on your TNB bracket. The whole finale cost about a plate of nasi lemak with kopi. The Colab free tier did real work between session deaths. The human cost is the machine-trains-at-night, human-writes-by-day pattern; this post is the daytime half.

Next: the stage-by-stage audit of what pretraining, midtraining, SFT, and RL each actually bought, including the reader question that broke my evaluation and the five levers that all failed the same way. The notebook, the corpus, and every number's provenance are public.

*[NEED: links to notebook + HF corpus repo once confirmed]*

---

## Red-pen flags for you
- [DECISION] RM figure: I wrote the computation (RM 2.30-5.50 + nasi lemak line); confirm or replace with your own framing
- [NEED] closing links: notebook + corpus repo URLs not yet inserted
- Voice check: I matched your ai-twin post register (plain declaratives, semicolons, no em dashes, one Malay phrase per section); confirm it sounds like you
- Length: ~1,050 words. Cut candidates if you want it shorter: the Colab rescue sentence, the YaRN/MoE/GRPO are already only implied (post 03 material)
