# Phase 0: EDA on MNLI

**Status (2026-12-25):** steps 1–6 and the final validation split done. Next: the evaluation and benchmark harnesses, then the baselines.
**Notebooks:** steps 1–2 in [`01_data_overview`](../../notebooks/01_data_overview.ipynb), step 3 in [`02_length_analysis`](../../notebooks/02_length_analysis.ipynb), step 4 in [`03_word_label_associations`](../../notebooks/03_word_label_associations.ipynb) (PMI and controls) and [`04_hypothesis_only_classifiers`](../../notebooks/04_hypothesis_only_classifiers.ipynb) (classifiers and the bias correction), step 5 in [`05_premise_reuse`](../../notebooks/05_premise_reuse.ipynb), step 6 in [`06_train_dev_overlap`](../../notebooks/06_train_dev_overlap.ipynb), the validation split in [`07_validation_split`](../../notebooks/07_validation_split.ipynb). **Shared code:** `src/scripts/pmi_calculation.py`, `src/scripts/utils.py`.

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

That's only about 0.6 points above length alone. It predicted neutral for 84.0% of held-out hypotheses: neutral hypotheses are longer, so common words with no real signal end up with "neutral" as their majority label, and they outvote the few useful words. Ties also went to neutral.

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
- Against entailment: never, hate, none, refused, totally, whatsoever, hated, no, nobody, perfectly.
- Against contradiction: sometimes, also, some, might, besides, somewhat, occasionally, addition, slightly, may.

These are mirror images. Contradiction hypotheses use absolute negative words. Entailment hypotheses avoid them, and contradiction hypotheses avoid soft, hedging words like "some", "might" and "may".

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

### Why these words?
**"Also" and "because" (neutral).** In MNLI, neutral doesn't mean balanced or "seeing both sides". It means the premise neither confirms nor rules out the hypothesis. The easiest way to write one is to take the premise and add something it doesn't say. "Also" adds an extra fact, and "because" adds a reason the premise never gives. For example, the premise "i haven't been [bowling] for a while just don't have the time" became the neutral hypothesis "I don't have time for bowling because of our new baby." The reason might be true, but the premise doesn't say so.

**"Demons" and "vampire" (neutral).** These come mostly from fiction premises ("demons": 63 of its 69 hypotheses). But genre alone can't explain the label, because fiction is balanced: a third of each label. What matters is that most of these premises don't mention demons at all: only 6 of the 69 do. The annotator invented them, and adding new, made-up detail is a neutral move. For example, "a glacier stream flowed past…" became "The stream was colored red by blood of demons."

**"The" (slightly neutral, +0.09).** This isn't luck: at its frequency, luck reaches only about 0.04. Neutral hypotheses are longer, so they're more likely to contain any common word. 54% of neutral hypotheses contain "the", against 48% of entailments and 47% of contradictions. Among hypotheses of the same length, the gap mostly disappears (for 16+ words it's gone). So it's mainly a length effect.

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
| **Summed PMI, bias-corrected** (see below) | 52.56% | **51.29%** | 1.27 |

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

The predicted neutral share is far too high at every length, and it rises with length much faster than the true share.

**Why:** it's the same effect as "the", but for every word. Neutral hypotheses are longer, so almost every word appears in them a bit more often. Weighted by how often words appear, the average word has PMI **+0.05 for neutral, −0.03 for entailment and −0.08 for contradiction**. So every word, even "is" or "was", gives neutral a small head start of about 0.13 over contradiction:
- **Short hypotheses:** a 4-word hypothesis starts about 0.5 ahead for neutral, and only a strong word like "never" can overcome that. That's why even 1–5-word hypotheses get neutral 54% of the time. The words that most often pushed short, wrongly predicted hypotheses to neutral were "the", "was", "is", "it" and "are".
- **Longer hypotheses:** more words mean a bigger head start, so the neutral share keeps rising with length.

**The cause is my simplification.** I only add the PMI of words that are **present**. Full Naive Bayes would also count the words that are absent, and that would probably balance this out, because neutral hypotheses are "expected" to contain more words.

### Fixing the neutral bias
**The idea:** measure what an average word gives each label, and subtract it once for every known word in the hypothesis. Then each word only counts for how much it **differs from an average word**:

**score = sum of the PMIs of the known words − (number of known words × average word's PMI)**

The "average word" isn't a real word. It's the average PMI of the words you meet in training hypotheses, with each word weighted by how many hypotheses contain it (its `total`). Without the weighting, rare words like "demons" would count as much as "the", which isn't what a typical hypothesis looks like. The values: **+0.053 for neutral, −0.034 for entailment, −0.076 for contradiction**.

**Example** (made-up word PMIs): "The kids were playing outside", true label entailment.
- Plain sum: neutral +0.31, entailment +0.08, contradiction −0.44, so it predicts **neutral** (wrong). Every word, even "the" and "were", gave neutral a small push.
- Subtract 5 × the average word: neutral +0.06, entailment +0.23, contradiction −0.04, so it predicts **entailment** (right). "The" and "were" now count for about 0, and "playing", which leans towards entailment more than an average word, decides it.

A strong word like "never" is barely affected, because the correction is only 0.03–0.08 per word. It removes the background lean, not real signal.

**Why it's honest:** the average comes only from the training-side PMI table, and there's nothing in it that I tuned on held-out. Dividing by the number of words instead doesn't help at all: dividing all three totals by the same number can't change which one is largest.

**Check:** with the correction switched off, the same function gives exactly 47.36%, the original result.

**Results on held-out:**
| Predicted share | Before | After | Truth |
|---|---|---|---|
| Neutral | 69.6% | 32.0% | 33.3% |
| Entailment | 13.8% | 34.9% | 33.3% |
| Contradiction | 16.6% | 33.1% | 33.3% |

| True ↓ / Predicted → | Neutral | Entailment | Contradiction | Recall (before → after) |
|---|---|---|---|---|
| Neutral | 12,279 | 8,336 | 5,579 | 84.4% → 46.9% |
| Entailment | 7,479 | 13,165 | 5,551 | 22.4% → 50.3% |
| Contradiction | 5,427 | 5,903 | 14,865 | 35.3% → 56.7% |

| Hypothesis length | True neutral share | Predicted neutral, before | Predicted neutral, after | Accuracy, after |
|---|---|---|---|---|
| 1–5 words | 20.1% | 54.3% | 26.0% | 49.4% |
| 6–8 | 29.7% | 64.5% | 29.8% | 52.1% |
| 9–11 | 35.4% | 71.6% | 33.1% | 51.9% |
| 12–15 | 38.9% | 76.6% | 34.7% | 51.0% |
| 16+ | 41.7% | 82.6% | 37.3% | 50.1% |

**What it means:**
- **The correction did what I intended.** Predictions are now balanced, and the predicted neutral share follows the true share at every length instead of overshooting it. Short hypotheses benefit most: their accuracy went from 43.2% to 49.4%.
- **Held-out accuracy rose from 47.36% to 51.29%**, about 18 points above the floor.
- **Entailment went from swamped to found half the time** (22% → 50% recall). The entailment signal was there; it was just buried under the neutral lean.
- **Contradiction trades precision for recall.** Before, a contradiction prediction was right 71% of the time but only 35% of contradictions were found. Now it finds 57% and is right 57% of the time. Before, the model only said contradiction when a strong word like "never" overcame the neutral lean; now weaker clues count too.
- **The train/held-out gap doubled, from 0.66 to 1.27.** After the correction, the small, word-specific differences decide many more predictions. Those differences are least reliable for rare words, where part of the PMI is luck from the training data (see Control 1). So some of what the model now uses is noise that doesn't carry over to new data. The gap is still small.

**What it doesn't fix:** it's one fixed correction per label, the same for every word, so it's a rough fix, not a learned one. Words are still treated as independent, so "no" and "any" can still be counted twice. Logistic regression in Phase 1 learns the word weights and a bias per label together, from the data.

## Step 5: premise reuse (checking my assumptions)
Until now I assumed a simple structure: **each premise has exactly 3 hypotheses, one per label, the label matches the letter in `pairID`, and one premise text ↔ one `promptID`.** My grouped split, the premise control and "premise length is the same for every label" all rely on it. I should have checked this before the modelling in step 4. It turned out to hold well enough that nothing in step 4 changes.

| Claim | Result on train |
|---|---|
| Every premise has 3 hypotheses | True for 125,748 of 128,107 premises (98.2%). 1,849 have 6 and 476 have 9; 34 have 1, 2, 4 or 5 |
| One of each label | Same 98.2%. The 6 and 9 premises have two or three of each label. Only 34 premises break the balance |
| Label = letter in `pairID` | True for every row |
| One text ↔ one `promptID` | 151 `promptID`s have two texts; 152 premise texts (normalized) have several `promptID`s |

**What's behind the exceptions:**
- **Reused premises.** The 6 and 9 premises are the same premise given to 2 or 3 writers, each writing one hypothesis per label. They're all travel (1,825) and slate (500), so travel and slate premises are reused more than the other genres. The two "texts" in 151 of these `promptID`s are the same sentence with encoding differences, mostly broken accents ("Musée" stored as "Mus??e", in 119 of them). Because of the reuse, **`pairID` is not unique**: 15,404 rows share a `pairID` with another row, so I can't use it as a row key.
- **Train labels are the writers' labels.** Every label matches the `pairID` letter, so train has no validator relabeling. Label noise will only show up in the dev sets, which have validator labels.
- **Premise texts under several `promptID`s** (1,005 rows) are mostly short, generic lines ("Of course not.", "What is it?", "I blinked.") and repeated government boilerplate. Median length: 3 words. Most are fiction (642 rows) and government (255).
- **Junk pairs.** 114 premise–hypothesis pairs appear more than once, and 84 of them have conflicting labels. Many have placeholder hypotheses like "n/a", "na" or "asdasd". They're a tiny share, but they're unlearnable noise.

**What it means for my grouped split.** Grouping by `promptID` already keeps reused premises together, because a reused premise keeps its `promptID`. The only leak is premise texts shared across `promptID`s: **154 held-out rows (0.20%)** have a premise that's also in train. Almost all are short, generic lines, so the leak gives away very little. Grouping by normalized premise text as well would remove it.

This also explains the small values in Control 2. A premise word gets a PMI of exactly 0 only if every premise it appears in has the same number of each label. The words with the largest premise PMI ("genre", "1947", "gaps") each appear in one of the 34 unbalanced premises, which leaves them with, for example, 20 contradiction rows against 19 entailment and 19 neutral. That gives a PMI of about 0.02.

## Step 6: overlap between train and the dev sets
The dev sets are my test sets, so I checked whether their examples, premises or hypotheses also appear in train. Text is normalized (lowercase, trimmed, collapsed whitespace).

| | Dev-matched | Dev-mismatched |
|---|---|---|
| Exact (premise, hypothesis) pair in train | 0 | 0 |
| Premise in train | 308 rows (3.14%) | 12 rows (0.12%) |
| Hypothesis in train | 66 rows (0.67%) | 18 rows (0.18%) |

- **No answers leak.** No dev pair appears in train.
- **Dev-mismatched is clean.** Its 12 shared premises are all 5 words or fewer.
- **Dev-matched shares premises, mostly in travel.** 238 of the 308 rows are travel (12% of travel rows) and 40 are slate. 284 of the 308 have the **same `promptID`** as in train. These are the reused premises from step 5: the same premise was given to several writers, and one writer's hypotheses went to train while another's went to dev. They're mostly long premises, so this is a real leak of context: a model has seen the premise, but not these hypotheses or their labels.
- **Shared hypotheses are short and generic** ("I am not sure.", "I agree."), so they don't matter.

**What I'll do:** I keep the dev sets unchanged so my numbers stay comparable to published ones. For the main models, I'll also report dev-matched accuracy without the 308 shared-premise rows. A model that scores much higher on those rows is using memorized premises.

## The final validation split
I need a set to make choices on (hyperparameters, features, which model is better), so the dev sets stay untouched for the final numbers. Steps 5 and 6 decided how to build it.

- **Groups:** rows that share a `promptID` or a normalized premise get the same group. That gives 127,926 groups, slightly fewer than the 128,107 `promptID`s, because the same sentence sometimes has several IDs.
- **Split:** I sampled groups, not rows, with the same fraction from each genre. Result: **382,725 train rows and 9,977 validation rows** (3,258 groups).
- **No leaks:** train and validation share no `promptID` and no normalized premise. My earlier working split still shared a premise for 0.20% of held-out rows.

| Share of rows | Train | Validation | Dev-matched |
|---|---|---|---|
| Fiction | 19.7% | 19.8% | 20.1% |
| Government | 19.7% | 19.7% | 19.8% |
| Slate | 19.7% | 19.5% | 19.9% |
| Telephone | 21.2% | 21.3% | 20.0% |
| Travel | 19.7% | 19.8% | 20.1% |
| Entailment | 33.3% | 33.3% | 35.4% |
| Neutral | 33.3% | 33.3% | 31.8% |
| Contradiction | 33.3% | 33.3% | 32.7% |

Validation looks like train, and close to dev-matched. The one real difference is the labels: **dev-matched has more entailment, so always guessing entailment gets 35.4% there**, not 33.3%.

The validation `promptID`s are saved in `splits/mnli_val_prompt_ids.json`, and `load_split()` reads them, so every later model uses exactly the same rows.

## What this means for the project
1. **MNLI has real annotation artifacts in the hypotheses.** They are strongest for contradiction (negation words), clear for neutral (adding reasons or extra detail: "because", "also"), and weakest for entailment.
2. **A simple word-counting model with no premise gets 47.4%, or 51.3% with the length bias corrected**, 14–18 points above the floor. So any model's accuracy has to be read against that: part of what models learn on MNLI can be these clues rather than inference.
3. **The real hypothesis-only baseline** (later in Phase 0) should land at or above this, because it can combine words better than Naive Bayes. Published hypothesis-only models get **53–55% on MNLI** (and about 67–69% on SNLI; Gururangan et al. 2018; Poliak et al. 2018). My simple word model gets 47.4%, or 51.3% with the neutral bias removed, so it's already most of the way there. Their numbers are on the dev sets, not my held-out split, so the comparison is only rough.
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
- **Sign error in the bias correction:** I added the average word's PMI instead of subtracting it, which doubled the bias. Accuracy fell to 39.7%. Lesson: after a fix, check that it did what I intended (here, the predicted shares), not just the accuracy.
- **Columns made by hand:** my first version of the correction read a `weigth` column that only existed because I'd added it in the notebook. A shared function should compute what it needs from its inputs.
- **Checking assumptions late:** I checked the data structure (step 5) after modelling on it (step 4). It held, but data-quality checks should come first.
- **Wrong column:** I first built the split's groups from the hypothesis instead of the premise. The group count looked almost right (128,078 instead of 127,926), and my check passed because it only tested one `promptID`. Lesson: a check has to cover every row, not one example.
- **Splitting rows instead of groups:** my first attempt at the split passed rows to `train_test_split`, which would have brought the leak back. Split the table of groups, then map back to rows.
- **Predictions:** I didn't write predictions before some experiments. From now on, I write them first.
