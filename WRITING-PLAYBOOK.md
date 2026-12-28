# WRITING-PLAYBOOK.md — how we write posts people finish

Synthesized 2026-12-05 from web research + our material. Serves POSTS.md (lesson
posts) and the journey/series posts. Private; the rules apply to everything we
publish under the project.

Sources: Sean Goedecke (seangoedecke.com/on-writing) · Phil Eaton
(notes.eatonphil.com/2024-04-10-what-makes-a-great-tech-blog.html) · freeCodeCamp
writing guide · Writing Cooperative + George Kao on AI-voice · r/MachineLearning
on negative results · build-in-public guides. Links in NOTES.

---

## 1. The one-sentence test

**Every paragraph must contain something that could be wrong.**

A claim that can be checked (a number, a command, a file, a date, a failure) is
the opposite of slop. "The tokenizer significantly improved efficiency" is slop;
"1.82 → 3.50 chars/token, a 1.92× tax" is journalism. We already generate the
first kind as a side effect of the prove-everything discipline — the playbook is
mostly: never let a generality stand where we have the measurement.

## 2. What the research says (condensed)

**Goedecke** — take a stance not everyone agrees with; ground it in real work;
be clear and casual; state your experience level up front so readers can
calibrate; don't over-hedge (thoughtful readers assume personal experience);
write many posts rather than polishing one forever; set up RSS before the first
big post lands.

**Eaton** — tackle hard/confusing topics where even experts hand-wave; show
complete working code; make complex things simple without being reductive;
**"nothing builds trust like talking about the issues with something you
built"**; avoid meme/slang/sarcasm (alienates non-native English readers —
note: our Malay anchors are concrete cultural references, not memes; keep
them); admit gaps, ask readers for help.

**freeCodeCamp / general** — one topic, committed; specific audience; real
beginning-middle-end; draft and edit as separate passes.

**Negative-results literature** (r/ML, aqnichol "Research That Didn't Pan Out",
arXiv 2407.12220) — publish the nulls with the same rigor as the wins; the
"file drawer" problem is why the field repeats mistakes.

## 3. Our unfair advantages — use them in every post

1. **Registered predictions.** Q-queue predictions were written BEFORE
   measuring (JOURNEY idea-queue). Almost no blog does this. Format:
   *prediction → number → verdict*, including when we were wrong
   (compile −13%, packing 1.44 vs predicted 1.5–1.9).
2. **Honest negatives on equal billing.** Q15 retraction (the Tunku fact was IN
   the SFT-big data — the 5→6 gain was coverage, not extraction) is the most
   credible paragraph we own. Don't bury it in a footnote.
3. **Provenance greps.** "Exposure counts with the claim" — e.g. 1,103 rows vs
   41 rows — is a trust move no generated post can fake.
4. **Failure artifacts.** h1024 missing rung, first poison-scanner garbage,
   78% of our own SFT file mismatched. Each is a section, not a footnote.
5. **Human anchors.** Auntie's 2012 Camellia Blogspot post as the model's first
   text; RM15/night; tariff-scheduled training. Specific, local, unfakeable.

## 4. AI-slop checklist (run before publishing anything)

**Tells to kill:**
- Triads everywhere / "not just X, but Y" / "it's not about X — it's about Y"
- Vocabulary: delve, tapestry, landscape (fig.), crucial, pivotal, seamless,
  robust, leverage (verb), harness, unlock, supercharge, game-changer,
  "in today's fast-paced world", "let's dive in"
- Em-dash asides in every paragraph; uniform mid-length sentences; no fragments
- Summary/conclusion paragraphs that restate the body in vaguer words
- Symmetric sections of identical length; headings like "Introduction" /
  "Conclusion"
- Abstractions where a number belongs ("improved performance", "significant")
- Fake enthusiasm; rhetorical questions to the reader; "Exciting, right?"
- Zero first person, zero doubt, zero mistakes survived into the text

**Fixes:**
- Read it aloud; anywhere you wouldn't say it to a friend at mamak, rewrite
- Cut 20% mechanically — the last draft is always better shorter
- Vary rhythm on purpose: some five-word sentences, some thirty, one word
  where it lands ("Then it stalled.")
- Replace every abstraction with our actual number, file, or command
- Keep at least one thing that went wrong IN the body
- Dictate a first draft (or voice-note it) when stuck — your speech rhythm
  is your voice; text from a prompt is not

**Division of labor (us):** Claude assembles evidence packs, checks numbers
against logs, flags tells from §4, proposes structure. Sani writes voice and
makes every wording call. Claude never rewrites a sentence Sani has voiced
without marking it as a suggestion.

## 5. Structure templates

### A. Journey post (narrative essay — the "talk about this journey" one)
1. **Cold open**: one concrete moment, mid-crisis or mid-numbers — e.g. the
   night the 900MB checkpoint stall was found because you were watching the
   GPU graph at 1am; or 13 vs 44 tokens rendered side by side. No scene-setting
   paragraph about AI transforming the world.
2. **The wager**: why from-scratch, why Malay, why a 3090, at RM15/night.
   State experience level honestly (Goedecke) — learning from scratch IS the
   story; claim it, don't cloak it.
3. **The map**: 6 stages, one line each, what each costs (the L0 table).
4. **Three proof beats** (pick from SPINE): tokenizer tax (best visual),
   preflight ln(vocab) ritual, the honest retraction. Each = claim, number,
   artifact link.
5. **What it's like to use / what it can't do**: MalayMMLU two-metric report
   card with caveats labeled.
6. **The ledger**: what the journey cost (nights, RM, watts) and what's queued
   (Q-queue teasers, PART 2). End on the next concrete step, not a moral.

### B. Lesson post (POSTS.md format — keep as designed)
Skill → evidence from OUR run → runnable exercise → checkpoint. The exercise
links (runnable/NN-*.md) ARE the "working code" Eaton demands — that box is
already ticked; never publish a lesson without its runnable.

### C. Experiment/negative-result post (Q-series)
1. The question and why anyone cares
2. Registered prediction (dated quote from JOURNEY)
3. Instrument: HOW we measured, validated on a known case first
4. Number(s), with the control named and one-factor-changed stated
5. Verdict vs prediction — including "prediction wrong"
6. What we'd do differently / what it changes downstream

## 6. Style rules (ours)

- First person, active voice, present tense for the work where possible
- One jargon word per post gets the Malay frame (loss = kejutan), then use the
  English term after — teach once, don't re-translate every time
- Numbers over adjectives, always, and units always (nats, ppl, tok/param)
- Keep rojak code-switching where it's the true register; gloss only what a
  non-Malaysian needs to follow the argument
- Screenshot real terminal output, not prettified mockups; keep colors as-is
- Every post ends with: repo link, notebook cell, and the exact command that
  reproduces the headline number
- Titles: concrete + numbered + stakes. "My Malay tokenizer pays a 1.92× tax
  on every GPU-hour" not "Building a Tokenizer for Bahasa Malaysia"

## 7. Pre-publish checklist

- [ ] Read aloud end to end
- [ ] §4 slop pass done (by Claude, disputed wording marked, Sani arbitrates)
- [ ] Every number traced to a log/artifact (Claude's evidence check)
- [ ] At least one failure kept in the body
- [ ] Runnable/exercise link works from a clean checkout
- [ ] Title has a number or a named cost
- [ ] Reproduce-the-headline command present and copy-pasteable
- [ ] RSS/analytics in place BEFORE first big push (Goedecke's regret)
