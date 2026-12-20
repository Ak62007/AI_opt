# Phase 0: EDA on MNLI

**Status (2026-12-20):** steps 1–4 done. Next: step 5 (premise reuse) and step 6 (overlap between train and the dev sets).
**Notebook:** `notebooks/01_loading_initial_eda.ipynb`. **Shared code:** `src/scripts/pmi_calculation.py`.

## The big question
In MNLI, a crowdworker read a premise and wrote three hypotheses: one definitely true (entailment), one that might be true (neutral) and one definitely false (contradiction).

Without the premise, you logically can't know the label. "The man is sleeping" could be any of the three. So if the hypothesis alone predicts the label, the annotators must have left clues in how they wrote. These are called **annotation artifacts**.

My EDA is mainly about one thing: **how much can you guess about the label without reading the premise, and from what?** This matters for every model I train later. A model can score well by learning these clues instead of actually comparing the premise and the hypothesis.

## Setup
- Data: Hugging Face `nyu-mll/multi_nli` (revision not pinned yet).
- Sizes: train 392,702 pairs, dev-matched 9,815, dev-mismatched 9,832. The dev sets are test sets for me, so all the detailed EDA below is on train only.
- Labels: 0 = entailment, 1 = neutral, 2 = contradiction. In the notebook, `label` holds the strings and `label_id` the integers.
- I dropped the parse columns.
- For lengths, a word is anything between spaces. For the word analysis, I use my own tokenizer: lowercase, curly apostrophes made straight, contractions kept whole ("isn't" stays one word), and numbers kept as one token ("1,000").

## Step 1: genres
Train and dev-matched share 5 genres. Dev-mismatched has 5 different ones.

| Set | Genres (number of pairs) |
|---|---|
| Train | telephone 83,348, government 77,350, travel 77,350, fiction 77,348, slate 77,306 |
| Dev-matched | travel 1,976, fiction 1,973, telephone 1,966, slate 1,955, government 1,945 |
| Dev-mismatched | letters 1,977, facetoface 1,974, nineeleven 1,974, oup 1,961, verbatim 1,946 |

**What it means:** matched tests the same kinds of text as train; mismatched tests new kinds of text. The gap between the two will show how well a model generalizes to new genres.

## Step 2: label balance
The labels in train are almost perfectly balanced: about 33.33% each. Always predicting the most common label gets **33.33%**. That's the floor every model has to beat.

## Step 3: lengths
### Premise length is the same for every label
Mean premise length is **19.81 words for all three labels**. That makes sense: the same premise is reused for all three hypotheses. I used this as a sanity check on the data.

### Hypothesis length differs a little by label
| Label | Mean hypothesis length (words) | 95th percentile | 99th percentile |
|---|---|---|---|
| Neutral | 10.71 | 18 | 24 |
| Entailment | 9.87 | 18 | 24 |
| Contradiction | 9.34 | 16 | 21 |

Neutral hypotheses are the longest, contradictions the shortest. The difference is small and the distributions overlap a lot.

### Genre affects premise length much more than label does
| Genre | Mean premise length | Mean hypothesis length | 99th percentile premise |
|---|---|---|---|
| Fiction | 11.90 | 8.42 | 41 |
| Slate | 18.47 | 10.14 | 55 |
| Travel | 21.81 | 10.85 | 50 |
| Government | 21.84 | 10.97 | 57 |
| Telephone | 24.66 | 9.52 | 104 |

Telephone premises are long and have a long tail (transcribed speech). This will matter later for the maximum sequence length and for latency.

### How much does length alone predict the label?
I built a lookup table: for each hypothesis length, predict the most common label for that length.

| Measured on | Accuracy |
|---|---|
| All of train, in-sample | 37.92% |
| Built on my working train part, scored on the held-out part | **37.80%** |

So length alone is worth about **4.5 points** over the 33.33% floor. That's real (far beyond noise on this many examples) but small. Train and held-out are almost the same, because a table with about 70 lengths can't overfit much.

## Step 4: which hypothesis words go with which label
### A working split
To test anything honestly, I need to build on one part of the data and score on another. I split train 80/20 **by `promptID`**, with seed 42:
- Working train part (`train_sample`): 314,118 hypotheses.
- Held-out part (`train_test`): 78,584 hypotheses.
- No premise appears in both parts (checked with an assert). Labels are balanced in both.

I grouped by premise because each premise has hypotheses for all three labels. A random row split put 96% of held-out rows next to a premise from the training part. This is only a working split for EDA; the final validation split is decided after steps 5–6.

### First attempt: per-word accuracy (dropped)
I counted labels for each word, predicted each word's most common label, and got 39.40%. That number doesn't mean what it looks like:
1. **Wrong unit:** it scored (hypothesis, word) pairs, not hypotheses. Long hypotheses counted more, and one hypothesis could get several "predictions".
2. **Wrong baseline:** neutral hypotheses are longer, so they contribute more pairs. Always guessing neutral scores 35.75% on that table, not 33.33%.
3. **Scored on the same data it was built on:** with shuffled labels, the same calculation still gave 34.7%. With about 6,000 words, many with few examples, luck alone gives some accuracy.

So I dropped it.

### Majority vote of words
To get one prediction per hypothesis: every known word votes for its most common label, and the label with the most votes wins.

| | Accuracy |
|---|---|
| Train part | 38.88% |
| Held-out | **38.43%** |

That's only about 0.6 points above length alone. It predicted neutral for about 80–86% of hypotheses: neutral hypotheses are longer, so common words with no real signal end up with "neutral" as their majority label, and they outvote the few useful words. Ties also went to neutral.

The lesson: **every word getting an equal vote is a bad way to combine evidence.** "the" counts as much as "never".

### PMI: how strongly each word is linked to each label
PMI (pointwise mutual information) asks: when this word appears, how much more likely does each label become than usual?

**PMI(word, label) = log( P(label | word) ÷ P(label) )**

- PMI > 0: the word makes the label more likely.
- PMI ≈ 0: the word says nothing about the label.
- PMI < 0: the word makes the label less likely.

Using the log makes it symmetric (twice as likely = +0.69, half as likely = −0.69) and lets evidence be added up.

**Settings:**
- Built on `train_sample` only.
- Each word counted once per hypothesis.
- Only words seen in at least 50 hypotheses: **5,086 words**.
- Add-10 smoothing on each label's count, so rare words get pulled towards 0. Without it, a word seen once would get the maximum PMI, log(3) ≈ 1.10.

**Top words per label:**
| Label | Top words (count of hypotheses) | Largest PMI |
|---|---|---|
| Contradiction | never (6,621), refused, none, whatsoever, no (13,135), nothing (2,210), perfectly, completely, hate, dull, any (6,064), silent, nobody | 0.86 |
| Neutral | besides, demons (69), vampire (59), also (2,182), addition, hoping, because (7,241), dangerous, thorough, delicious | 0.76 |
| Entailment | suppose (90), various, yes, goodbye, observed, indeed, sometimes (711), some (5,030), potentially, ought, aware | 0.55 |

**Words that argue against a label** (most negative PMI):
- Against entailment: never, hate, none, refused, totally, no, nobody, nothing.
- Against contradiction: sometimes, also, some, might, besides, somewhat, may, maybe.

These are mirror images. Contradiction hypotheses use absolute negative words. Entailment hypotheses avoid them, and contradiction hypotheses avoid soft, hedging words like "some", "might" and "maybe".

At this point the lists were only candidates. They could come from real annotator habits, from luck, or from my pipeline. The two controls test the last two.

### Control 1: shuffled labels (is it luck?)
I randomly reassigned the labels across the training hypotheses (seed 42) and ran the same PMI pipeline. This destroys any real link between words and labels but keeps everything else: the same words, the same frequencies and the same label balance. Whatever PMI is left is pure luck.

**Largest shuffled PMI:** about 0.33 per label (contradiction 0.33, entailment 0.33, neutral 0.33). Luck alone can make PMI reach about 0.33.

**Luck depends on frequency.** A word seen 60 times is like 60 coin flips, so it can easily come out lopsided. A word seen 6,000 times can't. Here "strength" is a word's largest |PMI| over the three labels:

| Words appearing | Number of words | Shuffled: p99 strength | Shuffled: max | Real: p99 strength |
|---|---|---|---|---|
| 50–99 times | 1,951 | 0.37 | 0.45 | 0.63 |
| 100–299 | 1,927 | 0.29 | 0.41 | 0.76 |
| 300–999 | 887 | 0.19 | 0.26 | 0.91 |
| 1,000–4,999 | 251 | 0.10 | 0.12 | 1.00 |
| 5,000+ | 70 | 0.04 | 0.04 | 1.37 |

**1,035 of 5,086 words beat the shuffled 99th percentile for their band.** By chance I'd expect about 51.

| Words appearing | Share that beats luck |
|---|---|
| 50–99 times | 8.5% |
| 100–299 | 15.9% |
| 300–999 | 36.1% |
| 1,000–4,999 | 70.5% |
| 5,000+ | 94.3% |

**What it means:**
- **Frequent words carry unmistakable signal.** "Never" (6,621 hypotheses) has PMI 0.86, where luck reaches about 0.04. The same goes for "no", "any", "nothing", "because", "also" and "some".
- **Rare words need care.** For words seen 50–99 times, luck can reach 0.45. A rare word at the top of a list may be partly luck.
- **By label:** contradiction's artifacts are strong and frequent. Neutral's are real too ("also", "because"); even "demons" (n = 69, PMI 0.72) beats the largest shuffled value in its band. Entailment is the weakest: its top word "suppose" (n = 90, PMI 0.55) is only a bit above luck. Its reliable signal comes from frequent words like "some" (0.41, n = 5,030) and "sometimes" (0.41, n = 711).

### Control 2: premises with the real labels (is it the pipeline?)
I ran the same pipeline on the premises, with the real labels. Each premise appears once under each label, so every premise word is counted equally for all three labels, and its PMI should be **zero by design**.

**Result:** the largest premise PMI for any label is **0.023**. "Never", "no", "also" and "because" are all 0.00 in premises, against 0.6–0.9 in hypotheses. The tiny non-zero values come from the few premises that don't have all three labels.

**What it means:**
1. My pipeline doesn't create signal by itself.
2. The same word means nothing about the label in a premise but a lot in a hypothesis. The signal isn't in the words themselves, but in **how annotators wrote** each kind of hypothesis.

### The three runs together
| Run | Largest PMI | What it rules out |
|---|---|---|
| Real hypotheses | 0.86 | – |
| Shuffled labels | about 0.33 (about 0.04 for frequent words) | Luck |
| Premises, real labels | 0.02 | My pipeline and the data design |

### Summed-PMI classifier
To turn the PMI table into a classifier: for each hypothesis, add up the PMI of its known words separately for each label, and predict the label with the highest total. Each word now votes with its strength, so "the" adds almost nothing and "never" adds a lot.

Adding is right because PMI is a log: independent pieces of evidence multiply, and logs turn multiplying into adding. With balanced labels, this is the same as **Naive Bayes** on which words are present. Its weakness is the "naive" part: it treats words as independent, so correlated words like "no" and "any" get counted twice. It also ignores word order and context.

**Rules:** words not in the table (seen fewer than 50 times) add nothing. Ties, including the 59 held-out hypotheses with no known words, go to neutral.

**Comparison, all built on the train part and scored on the held-out part:**
| Method | Train accuracy | Held-out accuracy | Gap |
|---|---|---|---|
| Majority class | 33.33% | 33.33% | 0.00 |
| Length only | 37.95% | 37.80% | 0.15 |
| Majority vote of words | 38.88% | 38.43% | 0.45 |
| **Summed PMI** | 48.02% | **47.36%** | 0.66 |

**Summed PMI is about 14 points above the floor and 9 points above majority voting.** Weighting words by strength matters a lot. The train/held-out gap is still small (0.66), so the PMI table generalizes; the model is limited by how much signal the words carry, not by overfitting.

**Confusion matrix on held-out:**
| True ↓ / Predicted → | Neutral | Entailment | Contradiction | Recall |
|---|---|---|---|---|
| Neutral | 22,108 | 2,367 | 1,719 | 84.4% |
| Entailment | 18,272 | 5,860 | 2,063 | 22.4% |
| Contradiction | 14,346 | 2,602 | 9,247 | 35.3% |

It predicts neutral for **69.6%** of hypotheses (entailment 13.8%, contradiction 16.6%), while the truth is a third each.

**What it means:**
- **When it says contradiction, it's usually right:** 9,247 of 13,029 contradiction predictions are correct (71%). That's the negation artifact at work. But it only finds 35% of contradictions, because most contradictions don't contain a strong word like "never" or "no".
- **Entailment is the hardest label** without the premise: only 22% recall. This matches the PMI results, where entailment had the weakest artifacts.
- **Neutral acts as the default.** Most of its "recall" comes from predicting neutral whenever there is no strong evidence for something else.

**Where the pull towards neutral comes from:**
| Hypothesis length | Hypotheses | True neutral share | Predicted neutral share | Accuracy |
|---|---|---|---|---|
| 1–5 words | 9,326 | 20.1% | 54.3% | 43.2% |
| 6–8 | 21,856 | 29.7% | 64.5% | 46.9% |
| 9–11 | 23,725 | 35.4% | 71.6% | 48.2% |
| 12–15 | 16,133 | 38.9% | 76.6% | 48.5% |
| 16+ | 7,544 | 41.7% | 82.6% | 48.6% |

The predicted neutral share rises with length much faster than the true share. My working explanation: neutral hypotheses are longer, so an average word appears a bit more often in neutral hypotheses and gets a small positive neutral PMI (like "the" at +0.09). Summed over many words, these small amounts add up, so longer hypotheses get pushed towards neutral. Even for 1–5-word hypotheses, though, it predicts neutral 54% of the time against a true 20%, so length isn't the whole story. I haven't proven this yet; it's a hypothesis to check.

## What this means for the project
1. **MNLI has real annotation artifacts in the hypotheses.** They are strongest for contradiction (negation words), clear for neutral (adding reasons or extra detail: "because", "also"), and weakest for entailment.
2. **A simple word-counting model with no premise gets 47.4%**, 14 points above the floor. So any model's accuracy has to be read against that: part of what models learn on MNLI can be these clues rather than inference.
3. **The real hypothesis-only baseline** (later in Phase 0) should land at or above this, because it can combine words better than Naive Bayes. I've read that published hypothesis-only models get about 52–55% on MNLI, but **I still have to verify that number in the papers** (Gururangan et al. 2018; Poliak et al. 2018).
4. **HANS matters.** If a model learned "never → contradiction", it will fail on examples built to break such shortcuts. That's why HANS is in my robustness table.
5. **The artifacts are strong but narrow.** "No" appears in only about 4% of hypotheses and "never" in about 2%. A strong clue helps only on the hypotheses that contain it.

## Mistakes I made and what I learned
- **Histogram bins:** per-label bins made the length plots misleading. Use shared, integer-aligned bins.
- **A lookup table can't score below the majority class.** When mine did, that showed a bug.
- **Per-word accuracy:** I scored word occurrences instead of hypotheses, against the wrong baseline, on the same data I built the table from (see above).
- **Variable reuse:** after `explode()`, `word_count` held one word per row, so a loop over it went through letters. Another time, a loop added to an old `accuracy` variable instead of the new counter. Both ran without errors. Lesson: don't reuse a name when the meaning of a row changes, and keep a count and its division in the same cell.
- **Wrong denominator:** I divided held-out correct predictions by the training size once.
- **pandas index alignment:** `reset_index(drop=True)` on the shuffled labels made pandas pair them with the wrong texts and silently drop about 63,000 rows. The index check in `pmi_calculator` now stops this.
- **Wrong labels in a control:** I first ran the premise control with shuffled labels, which made it a second luck test.
- **Matching by position:** dividing by `p_label.values` matched labels by position in the wrong order. It only gave correct results because the labels are balanced. Always match labels by name.
- **Unseeded, ungrouped split:** my first split sampled rows with no seed. Results weren't reproducible, and the same premise ended up on both sides.
- **Predictions:** I didn't write predictions before some experiments. From now on, I write them first.
