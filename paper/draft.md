# FNC-1 Revisited: Leakage, Metric Misalignment and Lexical Shortcuts in Headline–Body Stance Detection

*Working draft, 2026-12-20. Status of every number: **[measured]** = produced by code in this repository and
stored in `results/`; **[pending]** = the code exists and runs end to end on a smoke test, but the experiment
needs a GPU and has not been run. No pending cell is filled with an estimate.*

## Abstract

The Fake News Challenge (FNC-1) headline–body stance task is still used as a benchmark, often scored with its
official weighted metric. We re-evaluate it with a leak-free protocol. [measured] (1) A row-random development
split, as used in our own 2021 course project, puts the article body of 99.8% of development pairs in the
training set and inflates development macro-F1 by 0.18 to 0.27 over test, against 0.05 to 0.09 for a split
grouped by body. (2) A degenerate system that classifies relatedness perfectly and labels every related pair
*discuss* scores 83.3% on the FNC-1 metric, above the 2017 winner, while its macro-F1 is 0.444; our 2021 BERT
model scores 86.4% FNC but 0.691 macro-F1 and 0.363 F1 on *disagree*. (3) Lexical cues carry much of the
signal: a headline-only stance classifier reaches 0.422 macro-F1 over the three related classes against 0.258
for the majority class, and the 2021 BERT model's *disagree* F1 falls from 0.456 to 0.121 when the body
contains none of six common refuting words. (4) Inserting "not" into the headline of *agree* pairs changes
the prediction of classical systems for only 27% to 31% of pairs and yields the mapped *disagree* label for
1% to 7%. [pending] We release code that repeats every analysis for modern encoders (RoBERTa, DeBERTa-v3,
ModernBERT with 2,048 tokens), two-stage and distilled models, and an LLM baseline.

## 1. Introduction

FNC-1 asks whether a news body *agrees*, *disagrees*, *discusses* or is *unrelated* to a headline. Its test set
is dominated by *unrelated* (72.2%) and has few *disagree* pairs (2.7%). Hanselowski et al. (2018) showed that
the official metric rewards majority-class behaviour and proposed macro-F1. Later transformer results
(Slovikovskaya & Attardi, 2020) report both metrics. This paper is a systematic re-evaluation, starting from a
2021 course project (BERT-base, 86.41% FNC) as a worked example of how evaluation choices shape conclusions.

Contributions: (i) a leak-free protocol (body-grouped splits, macro-F1 as the primary metric, body-clustered
bootstrap intervals, three seeds); (ii) quantified leakage and metric misalignment; (iii) shortcut probes
(headline-only, body-only, refuting-cue split, negation contrast set); (iv) an open, tested implementation
of modern encoder, long-context, two-stage, distillation and LLM baselines under the same protocol.

## 2. Related work

FNC-1 derives from the Emergent rumour dataset (Ferreira & Vlachos, 2016). Hanselowski et al. (2018) analysed
the top systems, the metric and cross-dataset generalisation. Slovikovskaya & Attardi (2020) fine-tuned BERT,
XLNet and RoBERTa (RoBERTa-base: 89.17% FNC, 0.781 macro-F1). Hypothesis-only baselines and annotation
artifacts in NLI (Poliak et al., 2018; Gururangan et al., 2018) and contrast sets (Gardner et al., 2020)
motivate our probes. ModernBERT (Warner et al., 2024) offers 8,192-token encoders. AVeriTeC (Schlichtkrull
et al., 2023) is a more recent real-world claim verification benchmark with retrieved evidence.

## 3. Protocol

- **Data.** Official FNC-1 train (49,972 pairs, 1,683 bodies) and competition test (25,413 pairs, 904 bodies;
  no body overlap with train).
- **Splits.** Development data are 20% of training *bodies* (seeds 0, 1, 2). The 2021 row-random split is kept
  only to measure leakage.
- **Metrics.** Macro-F1 over the four classes is primary; per-class F1, the official FNC-1 score, accuracy and
  expected calibration error (15 bins) are reported. 95% intervals resample bodies (1,000 draws), because pairs
  that share a body are correlated.
- **Decision rules.** Besides argmax we report (a) the Bayes rule for the FNC-1 score, argmax_p Σ_g P(g|x)U[g,p],
  which is exact because the score is a sum of per-pair utilities, and (b) per-class log-probability offsets
  tuned for macro-F1 on the grouped development split.

## 4. Results [measured]

### 4.1 The 2021 systems, re-scored

| System | FNC % | macro-F1 (95% CI) | F1 disagree |
|---|---|---|---|
| 2021 BERT-base | 86.4 | 0.691 (0.667–0.714) | 0.363 |
| 2021 TF-IDF logistic regression (best of four) | 43.1 | 0.275 (0.262–0.290) | 0.000 |
| All *unrelated* | 39.4 | 0.210 | 0.000 |
| Perfect relatedness, related = *discuss* | 83.3 | 0.444 | 0.000 |

The 2021 baselines are barely above the all-*unrelated* system. Fixing their prediction bug alone (one-vs-rest
`predict` followed by argmax) changes little (42.2% FNC, 0.254 macro-F1): the concatenated bag of words cannot
see headline–body overlap.

### 4.2 Split leakage

| Split | System | dev macro-F1 | test macro-F1 | dev − test |
|---|---|---|---|---|
| row-random (2021) | TF-IDF LR, bug fixed | 0.523 | 0.252 | +0.271 |
| row-random (2021) | feature GBDT | 0.709 | 0.530 | +0.179 |
| grouped by body | TF-IDF LR, bug fixed | 0.336 | 0.249 | +0.087 |
| grouped by body | feature GBDT | 0.585 | 0.537 | +0.048 |

With row-random splitting, 99.8% of development pairs share a body with training (100% share a headline). The
2021 BERT model reached 99.2% development accuracy against 90.4% on test.

### 4.3 Fixed classical systems (mean ± s.d. over 3 seeds, argmax)

| System | FNC % | macro-F1 | F1 agree | F1 disagree | F1 discuss | ECE |
|---|---|---|---|---|---|---|
| Feature GBDT (official-baseline style) | 78.0 ± 0.2 | 0.527 ± 0.009 | 0.397 | 0.065 | 0.677 | 0.055 |
| Pair TF-IDF + features, LR | 81.4 ± 0.2 | 0.589 ± 0.001 | 0.555 | 0.100 | 0.727 | 0.037 |
| Two-stage (GBDT relatedness, LR stance) | 80.4 ± 0.4 | 0.578 ± 0.003 | 0.558 | 0.081 | 0.707 | 0.036 |

The best classical system is close to the 2017 winner on FNC-1 score (82.0%) and macro-F1 (0.604) but weak on
*disagree*. Decision rules move results little for calibrated systems: the FNC-Bayes rule changes FNC score by
at most 0.1 point and lowers macro-F1 by 0.004–0.009; for the poorly calibrated bag-of-words model it raises
FNC by 5.5 points with no macro-F1 gain. Full tables: `results/RESULTS.md`.

### 4.4 Shortcut probes

- Headline-only stance (related pairs, test): macro-F1 0.422; body-only 0.434; majority 0.258.
- Headline words with the highest PMI with *disagree* in training are story-specific (for example *pope*,
  *heaven*, *priest*, *putin*), which suggests claim-level label memorisation; test headlines are almost all new
  (10 of about 900 overlap), so this mainly inflates development scores.
- 2021 BERT, related test pairs: *disagree* F1 0.456 when the body contains a refuting cue (fake, hoax, false,
  denied, debunk, not), 0.121 when it does not. Of 697 gold *disagree* pairs, 221 were predicted *agree* and 193
  *discuss*.
- 2021 BERT by body length: macro-F1 0.716 for 200–350 words, 0.632 above 600 words (bodies past 512 tokens are
  truncated; length is confounded with topic, so this is suggestive only).

### 4.5 Negation contrast set (automatic, not yet human-validated)

Inserting "not" after the first auxiliary verb of the headline gives 1,924 test pairs (433 agree, 185 disagree,
1,306 discuss). For *agree* pairs, whose mapped label is *disagree*:

| System | prediction changed | predicts mapped label |
|---|---|---|
| Feature GBDT | 31.2% | 7.2% |
| Pair TF-IDF LR | 30.5% | 2.3% |
| Two-stage | 27.5% | 0.9% |

## 5. Neural experiments [pending]

Configured in `configs/neural_grid.yaml`, run with `notebooks/colab_neural.ipynb`, aggregated with
`scripts/evaluate_runs.py` and analysed with `scripts/analyze_run.py` (all smoke-tested on CPU with a randomly
initialised two-layer BERT).

| Run | Question | FNC % | macro-F1 | F1 disagree | contrast: agree→disagree |
|---|---|---|---|---|---|
| bert-base, 2021 input, CE | Does a leak-free protocol reproduce 0.691? | pending | pending | pending | pending |
| bert-base, pair input, CE | Effect of segment ids | pending | pending | pending | pending |
| bert-base, pair input, weighted CE | Effect of class weights | pending | pending | pending | pending |
| roberta-large / deberta-v3-large / ModernBERT-large | Modern encoders | pending | pending | pending | pending |
| ModernBERT-large, 2,048 tokens | Does truncation hurt *disagree*? | pending | pending | pending | pending |
| deberta-v3-large, evidence selection (300 words) | Headline-guided reading | pending | pending | pending | pending |
| two-stage with focal-loss stage 2 | Minority classes | pending | pending | pending | pending |
| ModernBERT-base distilled | Cost/accuracy trade-off | pending | pending | pending | pending |
| Claude, zero- and few-shot (1,000 stratified test pairs first) | LLM baseline | pending | pending | pending | pending |

## 6. Toward a research contribution

The re-evaluation above is careful but not novel enough on its own for a top machine learning venue: the
metric critique dates to 2018, and FNC-1 is a 2017 benchmark. Two directions could carry a stronger paper.

1. **A cross-dataset stance contrast benchmark (fits a Datasets & Benchmarks track).** Human-validated minimal
   edits of the claim side (negation, hedging, attribution, quantity, entity swap) for FNC-1, a second news
   stance set and claim–evidence pairs from AVeriTeC or FEVER, with shortcut diagnostics (claim-only,
   cue-only) and a common protocol for encoders and LLMs. Needs about 2,000–3,000 validated edits with two or
   three annotators and reported agreement, and several model families. The automatic negation set and probes
   here are the pilot.
2. **Consistency training against lexical shortcuts.** Train with automatically generated counterfactual pairs
   and a consistency loss (for example, predictions for a headline and its negation must swap *agree* and
   *disagree*), then test whether contrast-set robustness improves without hurting in-distribution macro-F1,
   and whether it transfers across datasets. The method is close to existing counterfactual augmentation, so
   the contribution rests on breadth and on a clear analysis of when it helps.

A realistic path is the re-evaluation plus the neural results as a workshop or Findings paper, then direction
1 as a benchmark paper.

## 7. Limitations

The contrast set is rule-based and unvalidated. Classical systems are our own re-implementations, not the
original 2017 code. Truncation effects are confounded with topic. LLM results will depend on the model version
and prompt. All neural results are pending.

## References

- Ferreira, W. and Vlachos, A. (2016). Emergent: a novel data-set for stance classification. NAACL.
- Gardner, M. et al. (2020). Evaluating models' local decision boundaries via contrast sets. Findings of EMNLP.
- Gururangan, S. et al. (2018). Annotation artifacts in natural language inference data. NAACL.
- Hanselowski, A. et al. (2018). A retrospective analysis of the Fake News Challenge stance-detection task. COLING. https://aclanthology.org/C18-1158/
- Poliak, A. et al. (2018). Hypothesis only baselines in natural language inference. *SEM.
- Schlichtkrull, M., Guo, Z. and Vlachos, A. (2023). AVeriTeC: a dataset for real-world claim verification with evidence from the web. arXiv:2305.13117. https://arxiv.org/abs/2305.13117
- Slovikovskaya, V. and Attardi, G. (2020). Transfer learning from transformers to Fake News Challenge stance detection (FNC-1) task. LREC. https://aclanthology.org/2020.lrec-1.152
- Warner, B. et al. (2024). Smarter, better, faster, longer: a modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference (ModernBERT). arXiv:2412.13663.
