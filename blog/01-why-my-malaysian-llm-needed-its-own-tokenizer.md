# Why my Malaysian LLM needed its own tokenizer

*Part 1 of a series: training a Bahasa Malaysia language model from scratch, on a single RTX 3090, using the excellent [minimind](https://github.com/jingyaogong/minimind) as the blueprint.*

---

## The sentence that started it

Before writing any training code, I ran one sentence through two tokenizers:

> *"Perdana Menteri Malaysia berkata ekonomi negara dijangka berkembang pada tahun ini."*

minimind's stock tokenizer, trained on Chinese and English, turned it into **44 tokens**:

```
P · er · d · ana · ĠM · ent · er · i · ĠM · al · ays · ia · Ġb · er · k · ata · ...
```

The tokenizer I trained on Malay text needed **13**:

```
Per · dana · ĠMenteri · ĠMalaysia · Ġberkata · Ġekonomi · Ġnegara · Ġdijangka · ...
```

A model never sees text, only token IDs, and the 3090 bills by the token: every fragment is a full pass through 65M parameters. The same algorithm produced both rows above. One of the tokenizers had read Malay before, and that decides how much model a fixed GPU budget buys.

## Measuring it properly

The training corpus is 47.6 billion characters of Malaysian text: mC4 Malay web pages plus a domain crawl of court judgments, parliamentary Hansard, healthcare, and about 60 more domains. I sampled 570MB of it, kept the code-switched English because Malaysians write that way, and trained three tokenizers with minimind's recipe unchanged. Same byte-level BPE, same 36 special tokens, same chat template; only the training text differed. Then I measured fertility, characters per token, on a held-out 1.2M-character sample the tokenizers never saw:

- Malay, vocab 6400: 362,641 tokens, 3.35 chars per token
- **Malay, vocab 8192: 347,505 tokens, 3.50 chars per token (chosen)**
- Malay, vocab 16384: 312,568 tokens, 3.89 chars per token
- stock minimind 6400: 667,800 tokens, 1.82 chars per token

The stock tokenizer needs 1.92× more tokens for the same text. ByteLevel BPE can always fall back to single bytes, and a zh/en tokenizer facing Malay lives in that fallback: it never learned merges like Ġdijangka or Ġberkata, so it shatters morphemes into pieces of one to three characters. Nothing logs an error, and half the compute buys nothing.

## Why 8192

Vocab size is an embedding-budget decision. The embedding matrix costs vocab × hidden parameters and is paid at every position of every step: going 8192 to 16384 adds 6.3M parameters, takes the embedding from about 10% to about 18% of the model, and buys an 11% fertility gain. Going 6400 to 8192 costs 1.4M parameters for 4.5%. 8192 is the knee. 16384 is defensible when inference throughput, not training budget, is the constraint.

Before trusting the winner I ran 100 round-trips on held-out text, all exact, and checked that the chat template renders. Tokenizers fail silently: minimind's own docs record a historical bug where training on the wrong data format produced a merge-less vocabulary with zero errors.

## The 30-second check at step zero

With the tokenizer wired in, a fresh model's first-batch loss should land near ln(vocab_size). Mine measured 9.14 against ln(8192) = 9.01, within 0.13 nats before a minute of training. That number says the embedding table, the labels, and the predict-next-token shift are wired correctly. It is the cheapest end-to-end correctness check in the pipeline.

Two fastai-inspired ablations are queued against this tokenizer as the frozen baseline, digit-splitting and case-folding, with predictions registered before measuring. Next post: what each training stage actually buys, pretraining through RL, measured on a 65M-parameter model.

*Data note: the corpus is private team infrastructure; the tokenizer and training code follow minimind's Apache-2.0 recipe.*
