# Measured results (CPU, classical systems)

All numbers below were produced by `scripts/run_classical.py` on the official FNC-1 competition test set (25,413 pairs). CIs are 95% percentile intervals from a bootstrap that resamples article bodies (1,000 draws). No neural-model number appears here until `notebooks/colab_neural.ipynb` is run.

## 1. The 2021 systems, re-scored

| System | FNC % | macro-F1 (95% CI) | F1 agree | F1 disagree | F1 discuss | F1 unrelated |
|---|---|---|---|---|---|---|
| BERT | 86.4 | 0.691 (0.667-0.714) | 0.613 | 0.363 | 0.810 | 0.978 |
| BernoulliNB_with_CountVectorizer | 41.5 | 0.249 (0.237-0.260) | 0.000 | 0.000 | 0.200 | 0.795 |
| BernoulliNB_with_TfidfVectorizer | 41.5 | 0.249 (0.237-0.260) | 0.000 | 0.000 | 0.200 | 0.795 |
| LogisticRegression_with_CountVectorizer | 41.3 | 0.243 (0.231-0.255) | 0.000 | 0.000 | 0.146 | 0.826 |
| LogisticRegression_with_TfidfVectorizer | 43.1 | 0.275 (0.262-0.290) | 0.102 | 0.000 | 0.287 | 0.713 |
| REF_all_unrelated | 39.4 | 0.210 | 0.000 | 0.000 | 0.000 | 0.839 |
| REF_oracle_relatedness_all_discuss | 83.3 | 0.444 | 0.000 | 0.000 | 0.774 | 1.000 |

## 2. Split leakage

| Split | System | dev rows whose body is in train | dev macro-F1 | test macro-F1 | dev - test |
|---|---|---|---|---|---|
| row_random_2021 | bow_2021_fixed | 99.8% | 0.523 | 0.252 | +0.271 |
| row_random_2021 | feat_gbdt | 99.8% | 0.709 | 0.530 | +0.179 |
| grouped_by_body | bow_2021_fixed | 0.0% | 0.336 | 0.249 | +0.087 |
| grouped_by_body | feat_gbdt | 0.0% | 0.585 | 0.537 | +0.048 |

## 3. Fixed classical systems (3 seeds; body-grouped dev split for tuning)

Decision rules: `argmax`; `fnc_bayes` = expected-FNC-score-maximising rule; `macro_f1_tuned` = per-class log-probability offsets tuned on the grouped dev split.

| System | Rule | FNC % | macro-F1 | F1 agree | F1 disagree | F1 discuss | F1 unrelated | ECE |
|---|---|---|---|---|---|---|---|---|
| bow_2021_fixed | argmax | 42.2 ± 0.5 | 0.254 ± 0.005 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.206 ± 0.022 | 0.810 ± 0.005 | 0.040 ± 0.001 |
| bow_2021_fixed | fnc_bayes | 47.7 ± 0.5 | 0.259 ± 0.005 | 0.208 ± 0.012 | 0.000 ± 0.000 | 0.341 ± 0.004 | 0.486 ± 0.025 | 0.040 ± 0.001 |
| bow_2021_fixed | macro_f1_tuned | 41.9 ± 0.5 | 0.258 ± 0.013 | 0.035 ± 0.039 | 0.000 ± 0.000 | 0.193 ± 0.030 | 0.806 ± 0.015 | 0.040 ± 0.001 |
| feat_gbdt | argmax | 78.0 ± 0.2 | 0.527 ± 0.009 | 0.397 ± 0.021 | 0.065 ± 0.019 | 0.677 ± 0.003 | 0.968 ± 0.001 | 0.055 ± 0.005 |
| feat_gbdt | fnc_bayes | 78.0 ± 0.1 | 0.521 ± 0.010 | 0.392 ± 0.023 | 0.066 ± 0.020 | 0.665 ± 0.002 | 0.962 ± 0.001 | 0.055 ± 0.005 |
| feat_gbdt | macro_f1_tuned | 76.8 ± 1.0 | 0.536 ± 0.015 | 0.389 ± 0.051 | 0.125 ± 0.053 | 0.662 ± 0.029 | 0.969 ± 0.002 | 0.055 ± 0.005 |
| pair_tfidf_lr | argmax | 81.4 ± 0.2 | 0.589 ± 0.001 | 0.555 ± 0.005 | 0.100 ± 0.002 | 0.727 ± 0.002 | 0.972 ± 0.001 | 0.037 ± 0.003 |
| pair_tfidf_lr | fnc_bayes | 81.3 ± 0.1 | 0.580 ± 0.001 | 0.546 ± 0.004 | 0.099 ± 0.001 | 0.711 ± 0.002 | 0.964 ± 0.001 | 0.037 ± 0.003 |
| pair_tfidf_lr | macro_f1_tuned | 81.1 ± 0.6 | 0.589 ± 0.008 | 0.535 ± 0.030 | 0.108 ± 0.031 | 0.741 ± 0.010 | 0.972 ± 0.001 | 0.037 ± 0.003 |
| two_stage | argmax | 80.4 ± 0.4 | 0.578 ± 0.003 | 0.558 ± 0.003 | 0.081 ± 0.006 | 0.707 ± 0.002 | 0.967 ± 0.001 | 0.036 ± 0.002 |
| two_stage | fnc_bayes | 80.4 ± 0.3 | 0.574 ± 0.005 | 0.552 ± 0.004 | 0.090 ± 0.011 | 0.695 ± 0.003 | 0.961 ± 0.001 | 0.036 ± 0.002 |
| two_stage | macro_f1_tuned | 80.4 ± 0.5 | 0.580 ± 0.015 | 0.552 ± 0.008 | 0.094 ± 0.059 | 0.709 ± 0.004 | 0.966 ± 0.004 | 0.036 ± 0.002 |

Seed-0 clustered 95% CIs (argmax): bow_2021_fixed: macro-F1 0.237-0.261, FNC 39.3-44.1%; feat_gbdt: macro-F1 0.519-0.556, FNC 76.2-79.5%; pair_tfidf_lr: macro-F1 0.565-0.610, FNC 79.6-82.6%; two_stage: macro-F1 0.558-0.592, FNC 78.3-81.5%

## 7. Cross-dataset transfer (FNC-1 <-> ARC), argmax rule, mean ± std over 3 seeds

| System | Train | Test | FNC % | macro-F1 | F1 disagree |
|---|---|---|---|---|---|
| feat_gbdt | ARC | ARC | 62.2 ± 0.2 | 0.441 ± 0.007 | 0.381 ± 0.010 |
| feat_gbdt | ARC | FNC | 58.1 ± 0.5 | 0.372 ± 0.004 | 0.141 ± 0.008 |
| feat_gbdt | FNC | ARC | 55.7 ± 0.5 | 0.352 ± 0.003 | 0.015 ± 0.010 |
| feat_gbdt | FNC | FNC | 78.0 ± 0.2 | 0.527 ± 0.009 | 0.065 ± 0.019 |
| pair_tfidf_lr | ARC | ARC | 62.7 ± 0.0 | 0.463 ± 0.000 | 0.441 ± 0.000 |
| pair_tfidf_lr | ARC | FNC | 59.7 ± 0.0 | 0.372 ± 0.000 | 0.098 ± 0.000 |
| pair_tfidf_lr | FNC | ARC | 57.8 ± 0.1 | 0.365 ± 0.004 | 0.032 ± 0.005 |
| pair_tfidf_lr | FNC | FNC | 81.4 ± 0.2 | 0.589 ± 0.001 | 0.100 ± 0.002 |
| two_stage | ARC | ARC | 64.5 ± 0.3 | 0.504 ± 0.003 | 0.451 ± 0.002 |
| two_stage | ARC | FNC | 61.6 ± 0.0 | 0.370 ± 0.001 | 0.096 ± 0.001 |
| two_stage | FNC | ARC | 57.1 ± 0.4 | 0.358 ± 0.004 | 0.039 ± 0.014 |
| two_stage | FNC | FNC | 80.4 ± 0.4 | 0.578 ± 0.003 | 0.081 ± 0.006 |

## 4. Dataset artifacts

```json
{
 "majority_related3_macro_f1": 0.2582,
 "headline_only_related3_macro_f1": 0.422,
 "body_only_related3_macro_f1": 0.4344,
 "headline_pmi_top15": {
  "agree": [
   {
    "word": "culkin",
    "pmi": 0.852,
    "with_label": 13,
    "total": 15
   },
   {
    "word": "macaulay",
    "pmi": 0.852,
    "with_label": 13,
    "total": 15
   },
   {
    "word": "years",
    "pmi": 0.723,
    "with_label": 16,
    "total": 21
   },
   {
    "word": "dog",
    "pmi": 0.693,
    "with_label": 17,
    "total": 23
   },
   {
    "word": "actor",
    "pmi": 0.685,
    "with_label": 11,
    "total": 15
   },
   {
    "word": "own",
    "pmi": 0.567,
    "with_label": 15,
    "total": 23
   },
   {
    "word": "fake",
    "pmi": 0.55,
    "with_label": 25,
    "total": 39
   },
   {
    "word": "arrested",
    "pmi": 0.532,
    "with_label": 17,
    "total": 27
   },
   {
    "word": "hoax",
    "pmi": 0.527,
    "with_label": 52,
    "total": 83
   },
   {
    "word": "head",
    "pmi": 0.525,
    "with_label": 10,
    "total": 16
   },
   {
    "word": "banksy",
    "pmi": 0.494,
    "with_label": 20,
    "total": 33
   },
   {
    "word": "hospital",
    "pmi": 0.484,
    "with_label": 9,
    "total": 15
   },
   {
    "word": "chops",
    "pmi": 0.469,
    "with_label": 13,
    "total": 22
   },
   {
    "word": "tiger",
    "pmi": 0.456,
    "with_label": 14,
    "total": 24
   },
   {
    "word": "internet",
    "pmi": 0.456,
    "with_label": 14,
    "total": 24
   }
  ],
  "disagree": [
   {
    "word": "catholic",
    "pmi": 1.488,
    "with_label": 9,
    "total": 18
   },
   {
    "word": "pope",
    "pmi": 1.434,
    "with_label": 9,
    "total": 19
   },
   {
    "word": "heaven",
    "pmi": 1.419,
    "with_label": 7,
    "total": 15
   },
   {
    "word": "priest",
    "pmi": 1.413,
    "with_label": 13,
    "total": 28
   },
   {
    "word": "48",
    "pmi": 1.354,
    "with_label": 7,
    "total": 16
   },
   {
    "word": "bird",
    "pmi": 1.354,
    "with_label": 7,
    "total": 16
   },
   {
    "word": "putin",
    "pmi": 1.287,
    "with_label": 9,
    "total": 22
   },
   {
    "word": "vladimir",
    "pmi": 1.264,
    "with_label": 6,
    "total": 15
   },
   {
    "word": "god",
    "pmi": 1.254,
    "with_label": 19,
    "total": 48
   },
   {
    "word": "homeless",
    "pmi": 1.128,
    "with_label": 15,
    "total": 43
   },
   {
    "word": "nasa",
    "pmi": 1.125,
    "with_label": 8,
    "total": 23
   },
   {
    "word": "female",
    "pmi": 1.082,
    "with_label": 8,
    "total": 24
   },
   {
    "word": "espn",
    "pmi": 1.082,
    "with_label": 5,
    "total": 15
   },
   {
    "word": "domestic",
    "pmi": 1.082,
    "with_label": 5,
    "total": 15
   },
   {
    "word": "teen",
    "pmi": 1.082,
    "with_label": 5,
    "total": 15
   }
  ],
  "discuss": [
   {
    "word": "reportedly",
    "pmi": 0.64,
    "with_label": 52,
    "total": 53
   },
   {
    "word": "gold",
    "pmi": 0.608,
    "with_label": 19,
    "total": 20
   },
   {
    "word": "launch",
    "pmi": 0.519,
    "with_label": 20,
    "total": 23
   },
   {
    "word": "apple",
    "pmi": 0.517,
    "with_label": 124,
    "total": 143
   },
   {
    "word": "macbook",
    "pmi": 0.516,
    "with_label": 13,
    "total": 15
   },
   {
    "word": "contracted",
    "pmi": 0.516,
    "with_label": 13,
    "total": 15
   },
   {
    "word": "service",
    "pmi": 0.477,
    "with_label": 20,
    "total": 24
   },
   {
    "word": "10",
    "pmi": 0.477,
    "with_label": 15,
    "total": 18
   },
   {
    "word": "sister",
    "pmi": 0.477,
    "with_label": 20,
    "total": 24
   },
   {
    "word": "hostage",
    "pmi": 0.471,
    "with_label": 29,
    "total": 35
   },
   {
    "word": "amazon",
    "pmi": 0.465,
    "with_label": 14,
    "total": 17
   },
   {
    "word": "korea",
    "pmi": 0.463,
    "with_label": 23,
    "total": 28
   },
   {
    "word": "fired",
    "pmi": 0.459,
    "with_label": 18,
    "total": 22
   },
   {
    "word": "ankles",
    "pmi": 0.452,
    "with_label": 13,
    "total": 16
   },
   {
    "word": "may",
    "pmi": 0.443,
    "with_label": 29,
    "total": 36
   }
  ]
 },
 "test_body_words": {
  "median": 292.0,
  "p90": 735.5000000000002,
  "share_over_350_words": 0.3772
 }
}
```

## 5. Negation contrast set (automatic, unvalidated)

```json
{
 "n_pairs": 1924,
 "by_orig_stance": {
  "discuss": 1306,
  "disagree": 185,
  "agree": 433
 },
 "feat_gbdt": {
  "by_orig_stance": {
   "agree": {
    "n": 433,
    "prediction_changed": 0.3118,
    "acc_negated_mapped": 0.0716
   },
   "disagree": {
    "n": 185,
    "prediction_changed": 0.2595,
    "acc_negated_mapped": 0.3027
   },
   "discuss": {
    "n": 1306,
    "prediction_changed": 0.2994,
    "acc_negated_mapped": 0.5
   }
  },
  "prediction_changed": 0.2983,
  "acc_on_original": 0.578,
  "acc_on_negated_mapped_labels": 0.3846
 },
 "pair_tfidf_lr": {
  "by_orig_stance": {
   "agree": {
    "n": 433,
    "prediction_changed": 0.3048,
    "acc_negated_mapped": 0.0231
   },
   "disagree": {
    "n": 185,
    "prediction_changed": 0.3514,
    "acc_negated_mapped": 0.6486
   },
   "discuss": {
    "n": 1306,
    "prediction_changed": 0.3109,
    "acc_negated_mapped": 0.4227
   }
  },
  "prediction_changed": 0.3134,
  "acc_on_original": 0.6169,
  "acc_on_negated_mapped_labels": 0.3545
 },
 "two_stage": {
  "by_orig_stance": {
   "agree": {
    "n": 433,
    "prediction_changed": 0.2748,
    "acc_negated_mapped": 0.0092
   },
   "disagree": {
    "n": 185,
    "prediction_changed": 0.3351,
    "acc_negated_mapped": 0.6595
   },
   "discuss": {
    "n": 1306,
    "prediction_changed": 0.3354,
    "acc_negated_mapped": 0.3821
   }
  },
  "prediction_changed": 0.3217,
  "acc_on_original": 0.6034,
  "acc_on_negated_mapped_labels": 0.3248
 }
}
```

## 6. Error analysis of the 2021 BERT predictions

```json
{
 "body_words_0_200": {
  "fnc": 0.8674,
  "macro_f1": 0.6844,
  "accuracy": 0.9004,
  "f1_agree": 0.6079,
  "f1_disagree": 0.3387,
  "f1_discuss": 0.8207,
  "f1_unrelated": 0.9705,
  "n": 7392
 },
 "body_words_200_350": {
  "fnc": 0.8871,
  "macro_f1": 0.7158,
  "accuracy": 0.9211,
  "f1_agree": 0.6837,
  "f1_disagree": 0.3564,
  "f1_discuss": 0.8386,
  "f1_unrelated": 0.9843,
  "n": 8985
 },
 "body_words_350_600": {
  "fnc": 0.8516,
  "macro_f1": 0.6875,
  "accuracy": 0.8959,
  "f1_agree": 0.5497,
  "f1_disagree": 0.4277,
  "f1_discuss": 0.7913,
  "f1_unrelated": 0.9813,
  "n": 6110
 },
 "body_words_600_1000000": {
  "fnc": 0.8116,
  "macro_f1": 0.6321,
  "accuracy": 0.8753,
  "f1_agree": 0.5353,
  "f1_disagree": 0.303,
  "f1_discuss": 0.718,
  "f1_unrelated": 0.9723,
  "n": 2926
 },
 "body_has_refuting_cue_related_only": {
  "fnc": 0.7962,
  "macro_f1": 0.4812,
  "accuracy": 0.7364,
  "f1_agree": 0.6286,
  "f1_disagree": 0.4558,
  "f1_discuss": 0.8405,
  "f1_unrelated": 0.0,
  "n": 4651
 },
 "body_no_refuting_cue_related_only": {
  "fnc": 0.7988,
  "macro_f1": 0.4034,
  "accuracy": 0.7426,
  "f1_agree": 0.6326,
  "f1_disagree": 0.1205,
  "f1_discuss": 0.8606,
  "f1_unrelated": 0.0,
  "n": 2413
 },
 "gold_disagree_predicted_as": {
  "agree": 221,
  "discuss": 193,
  "unrelated": 54,
  "disagree": 229
 }
}
```
