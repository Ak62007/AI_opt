# Decisions log

What I decided, why, and when. Newest at the bottom of each section.

## Project
- **Goal:** a hands-on lab to learn which model techniques work when (and why), on one task at a time. For every task I climb from simple baselines to optimized models and compare them on accuracy **and** efficiency (latency, throughput, size, cost per 1M predictions). I post the results weekly.
- **First task:** natural language inference (NLI) on MultiNLI (MNLI). SNLI and HANS are for evaluation only.
- **Phases:** 0 foundations, 1 heuristics and classical ML, 2 deep learning from scratch (BiLSTM, ESIM), 3 fine-tuning pretrained encoders, 4 small LLMs (prompting, then LoRA), 5 optimization (distillation, quantization, ONNX), 6 synthesis (robustness table, Pareto plots, cost analysis, write-up).
- **Out of scope:** a serving API, other tasks, models above about 3B, an interactive dashboard, training on SNLI.
- **Done when:** every model is on one Pareto plot under a frozen protocol, with the robustness table, the cost analysis and a write-up.
- **Habits:** write a prediction before every experiment; tune only on my own validation split; one results file; a short note per phase.

## Evaluation protocol
- MNLI train (392,702 pairs) is split into my own train and validation sets. **dev-matched (9,815) and dev-mismatched (9,832) are test sets only.** The official test labels are hidden.
- Detailed inspection and idea generation happen on train only. On the dev sets I only look at summary statistics.
- Metrics: accuracy (headline), per-class F1 and a confusion matrix, with fixed seeds.
- Label mappings must be explicit wherever labels cross a boundary. In MNLI: 0 = entailment, 1 = neutral, 2 = contradiction. Other datasets and model checkpoints may use different orders.
- HANS has 2 labels (entailment / non-entailment), so 3-way predictions need a mapping. SNLI has examples with no gold label, which need handling.
- **2026-12-25, final validation split:** 9,977 validation rows and 382,725 train rows, from `notebooks/07_validation_split.ipynb`. It replaces the 80/20 working split for everything after the EDA.
  - **Grouped** by `promptID` and normalized premise text, so no premise is on both sides (EDA steps 5–6 showed both are needed).
  - **Stratified by genre**, seed 42. Labels stay balanced without stratifying, because almost every group has one of each.
  - **About 10,000 rows**, the same size as each dev set. At 80% accuracy the standard error is about 0.4 points, so differences well under 1 point may just be luck.
  - **Saved** as a list of 3,263 validation `promptID`s in `splits/mnli_val_prompt_ids.json`. Always load it with `load_split()` from `src/scripts/utils.py`; never resample.
- **2026-12-25:** every choice (hyperparameters, features, early stopping, which model is better) is made on validation. The test sets are only for the final numbers of a finished model.
- **2026-12-25:** the majority baseline on dev-matched is **35.4%**, not 33.3%, because its labels aren't perfectly balanced. Compare dev-matched results with that.

## Data
- Source: Hugging Face `nyu-mll/multi_nli` (it has `promptID` and genre; the GLUE version doesn't). The parse columns are dropped.
- Plan: pin the dataset revision, and push the processed split to a private HF dataset repo so every machine uses the same split. **Not done yet.** The split's IDs are saved in this repo, so it can already be rebuilt on any machine.
- **2026-12-25:** keep the junk pairs from EDA step 5 (placeholder hypotheses, duplicates with conflicting labels), so train stays as published. They're about 250 rows.

## Hardware and benchmarking
- **Training:** Kaggle (2× T4, no bf16, no FlashAttention 2). Pin the environment.
- **Benchmarks and cost:** Modal. GPU = L4. CPU not decided yet: test whether Modal's CPUs are consistent and modern first (waiting on account review).
- **Cost per 1M predictions** = container price per second ÷ throughput, using Modal's prices. It assumes 100% utilization, so I report it with latency and analyse break-even traffic later.
- The benchmark is a standalone script that loads saved models, so I can re-run it on new hardware.

## Phase 0 EDA
- **Before 2026-12-16:** keep contractions whole when tokenizing ("isn't" stays one word), because negations matter for NLI. Don't remove stopwords blindly.
- **2026-12-16:** for EDA experiments on train, use a working 80/20 split **grouped by `promptID`**, with seed 42. Each premise has hypotheses for all three labels, so a row-level split would put the same premise on both sides. This is a working split for EDA, not the final validation split.
- **Before 2026-12-16:** count each word once per hypothesis (presence, not frequency), and only keep words seen in at least 50 training hypotheses.
- **2026-12-16:** PMI uses add-10 smoothing on each label's count. I won't tune the smoothing or the ≥50 filter on the held-out part; tuning waits for a proper validation split.
- **2026-12-20:** shared code goes in `src/scripts/` instead of being copied between notebook cells.
- **2026-12-22:** split the single Phase 0 notebook into one notebook per task, numbered in reading order. Each notebook has its own setup, so it runs on its own.

## Planned: how much data does a model need?
- **2026-12-22:** from Phase 1 on, every model gets a **learning curve**: accuracy on MNLI dev and HANS when trained on 1%, 5%, 10%, 25%, 50% and 100% of train, using **random** subsets. This is the baseline for any data-selection claim.
- **2026-12-22:** after fine-tuning, a **data-selection phase**: compare same-size subsets chosen at random, by ambiguity (dataset cartography, Swayamdipta et al. 2020) and by removing artifact-heavy examples (using my hypothesis-only model, as in AFLite, Le Bras et al. 2020). Score each on MNLI dev **and** HANS. A small, clean set may lose a little on dev (which has the same artifacts as train) but gain on HANS. Any method has to beat random selection.
