# Blog Post: My Questions → My Findings
# Structure: motivation → questions → how I searched → what I found → surprises

## Your motivation (from the journey)
- Malaysian ML practitioner, wanted to learn from-scratch pretraining (not fine-tuning)
- Wanted a Malay LLM because global models pay a 1.92× token tax on Malay
- Wanted to understand what pretraining actually BUILDS (not just "it works")
- Wanted the journey to be useful for other Malaysians ("boleh buat sendiri")
- Budget: one RTX 3090, ~RM3 of electricity per overnight run

## Your questions (chronological, from the conversation)
### Q1: Setup & infrastructure
- "why got gap between process?" → found sync-checkpoint GPU stalls (9% throughput tax)
- "can we stop other running process by pausing?" → learned SIGSTOP ≠ free RAM
- "why you keep on crashing?" → systemd-oomd sweeps, 3-layer fix (nohup→setsid→service)

### Q2: Data quality  
- "i remember mesolitica data are pollute with politics poison" → found 60% contamination in news source
- "is that not cheating or leakage?" → designed stratified frozen split, verified 0/578 overlap
- "how you know it not leak in sft dataset?" → Tunku retraction (grep before crediting pretraining)

### Q3: Scaling & architecture
- "why only 2B tokens? why not 5B?" → Chincilla math, but discovered params are the real lever
- "so if i make a video, what should care about pretraining, why not just sft?" → twin experiment
- "what i should care about for pretraining?" → the full checklist (shape, ratio, dropout, wd, lr)

### Q4: The learning rate mystery  
- "since lr already decay due to weight norm, we dont need lr decay?" → constant ≈ cosine (PROVEN)
- Connection to: warmup, wd as inverse lr, Hyperball thesis

### Q5: Memorization & knowledge
- "so basically pretraining is knowledge gathering is a myth?" → partially yes
- "so do 100 epochs and it remember?" → local only (5-8 words), never global
- "maybe because we not do any regularization?" → dropout improves MCQ but not via memorization prevention
- "for dropout where you put it?" → MLP output (the missing 4th position)

### Q6: Architecture shape
- "how about feature interaction like scaling of depth and width?" → 2D grid, 38 models
- "what if at different axis, inside of hidden dim larger, we stack more layers?" → width>depth

### Q7: The retrieval mystery (THE BIG ONE)
- "so what i can appreciate from it?" → SFT teaches manners, not facts
- "maybe the reason why mcq bad is due to us not do midtraining?" → YES, +6.7% clean
- "ohh so it not sft fault, more like sft dataset fault?" → PROVEN (exam SFT=47%, generic SFT=0%)
- "or maybe midtraining got leakage?" → audited, half was leakage, half was real

## What you found (the novel findings)
1. Tokenizer = cheapest multiplier (1.92×)
2. Memorization follows inverted-U in ratio (not power law)
3. Width stores, depth compresses (α=+0.50 vs β=-0.52, EQUAL magnitude, OPPOSITE sign)
4. Memorization doesn't lead to SFT retrieval (0% always)
5. SFT teaches FORMAT, not knowledge (dataset determines behavior)
6. Constant lr ≈ cosine (norm growth does the annealing)
7. Dropout improves MCQ but NOT via memorization prevention
8. LLMs memorize locally (5-8 words) never globally
9. ‖W‖ grows 2-3× during training (invisible scheduler)

## What surprised you
- Dropout IMPROVED memorization (opposite of hypothesis)
- SFT didn't destroy knowledge, it taught the wrong format
- 18M can memorize at high enough ratio (after hyperparameter search)
- Half the midtraining improvement was leakage (your own audit caught it)
- The cosine schedule is almost unnecessary (norm growth handles it)

## The Malaysian angle
- Total cost: RM15 of electricity
- "boleh buat sendiri" (you can do this yourself)
- "AI bukan magik" (AI isn't magic)
- "lebar menyimpan, dalam memadatkan" (width stores, depth compresses)
- "mesin latih malam, manusia tulis siang" (machine trains at night, human writes by day)
