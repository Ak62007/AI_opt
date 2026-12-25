# Small Model Adaptation Lab

A hands-on lab where I implement what I've learned and find out **which techniques work when, and why**: classical ML, models built from scratch, fine-tuning, LoRA, distillation, quantization and more. For each task I climb from simple baselines to optimized models and compare them on accuracy **and** efficiency (latency, throughput, size, cost per 1M predictions).

**First task:** natural language inference (NLI) on MultiNLI (MNLI). SNLI and HANS are used for evaluation only.

## Where things are
| Path | What's in it |
|---|---|
| `notebooks/` | The work, one notebook per task, numbered in the order to read them |
| `src/scripts/` | Code shared between notebooks |
| `splits/` | The saved validation split (load it with `load_split()` from `src/scripts/utils.py`) |
| `docs/findings/` | What the results mean, one file per phase |
| `docs/decisions.md` | What I decided, why, and when |

## Phase 0: foundations (in progress)
| Notebook | What it does |
|---|---|
| [01_data_overview](notebooks/01_data_overview.ipynb) | Splits, labels, genres, label balance |
| [02_length_analysis](notebooks/02_length_analysis.ipynb) | Premise and hypothesis lengths; how well length alone predicts the label |
| [03_word_label_associations](notebooks/03_word_label_associations.ipynb) | Which hypothesis words give away the label (PMI), checked with two controls |
| [04_hypothesis_only_classifiers](notebooks/04_hypothesis_only_classifiers.ipynb) | Classifiers that never see the premise: majority vote, summed PMI, bias correction |
| [05_premise_reuse](notebooks/05_premise_reuse.ipynb) | Checks my assumptions about the data: hypotheses per premise, label patterns, IDs, duplicates |
| [06_train_dev_overlap](notebooks/06_train_dev_overlap.ipynb) | Whether dev examples, premises or hypotheses also appear in train |
| [07_validation_split](notebooks/07_validation_split.ipynb) | The final train/validation split: grouped by premise, stratified by genre, saved to `splits/` |

Findings: [docs/findings/phase0_eda.md](docs/findings/phase0_eda.md).

## Running it
1. Install the environment with `uv sync` (Python 3.13).
2. Open a notebook from `notebooks/` and run it top to bottom. Each one loads MNLI from Hugging Face (`nyu-mll/multi_nli`) and stands on its own.
