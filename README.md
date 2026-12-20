# Fake News Stance Detection: 2021 Course Project and 2026 Re-evaluation

**[中文说明见下方](#中文说明)**

This repository has two parts.

1. **The 2021 course project** (SFU CMPT 413/713, October to December 2021), preserved unchanged in
   [`legacy_2021/`](legacy_2021/): a BERT-base classifier for the Fake News Challenge (FNC-1) headline–body
   stance task, with bag-of-words baselines, the report and the slides.
2. **The 2026 re-evaluation** in the repository root: a leak-free, metric-aware protocol, fixed and stronger
   baselines, shortcut probes, a negation contrast set, and ready-to-run code for modern encoders, long context,
   two-stage models, distillation and an LLM baseline.

**Paper:** [`paper/main.pdf`](paper/main.pdf), *Revisiting FNC-1 Stance Detection: Leakage, Metric
Misalignment and Lexical Shortcuts* (ACL format, LaTeX source in [`paper/`](paper/)).

## The 2021 course project

**Course and team.** *Prompt-based Text Matching Methods for Fake News Stance Detection* was the final project of
SFU CMPT 413/713 (Computational Linguistics / Natural Language Processing), October to December 2021, taught by
Prof. Angel Chang. Team AWSL: Zeyong Jin (researched BERT and designed its training code), Yuqing Wu (TF-IDF and count-vector
baselines, comparative experiments) and Zhi Feng (experimental design, data preprocessing, evaluation code and
plots). All three wrote the report and the slides.

**Task.** FNC-1 pairs a news headline with an article body and asks for one of four labels: *agree*, *disagree*,
*discuss* or *unrelated*. Training has 49,972 pairs over 1,683 bodies; the competition test set has 25,413 pairs
over 904 bodies.

**What we built.**
- **Data preparation:** stances and bodies joined on `Body ID`, labels mapped to integers, and each pair turned
  into one string, `headline + "[SEP]" + body`.
- **Baselines:** Bernoulli naive Bayes and logistic regression (one-vs-rest), each on count and TF-IDF features
  of 1- and 2-grams with English stop words removed (four systems).
- **Main model:** `bert-base-uncased` fine-tuned with Hugging Face `BertForSequenceClassification`, inputs cut or
  padded to 512 tokens, 3 epochs, batch size 16 (64 for evaluation), 500 warm-up steps, weight decay 0.01, on a
  Colab TPU. The checkpoint was saved to Google Drive and reloaded for testing.
- **Preliminary idea we dropped:** Sentence-BERT embeddings of headline and body gave cosine similarities close
  to 1.0 for almost every pair, so similarity alone could not separate the stances.
- **Evaluation:** accuracy, weighted precision and F1, micro- and macro-averaged ROC AUC, and the official FNC-1
  score from the challenge's `scorer.py`.

**What we reported in 2021** (report, Table 1):

| System | Accuracy | Precision | F1 | Micro ROC AUC | Macro ROC AUC | FNC score |
|---|---|---|---|---|---|---|
| LR, count vectors | 71.27% | 59.20% | 62.58% | 0.96 | 0.89 | 4,815.5 (41.33%) |
| LR, TF-IDF | 59.00% | 57.94% | 58.30% | 0.96 | 0.90 | 5,026.75 (43.14%) |
| Bernoulli NB, count vectors | 66.51% | 56.59% | 60.90% | 0.87 | 0.84 | 4,834.75 (41.49%) |
| Bernoulli NB, TF-IDF | 66.51% | 56.59% | 60.90% | 0.87 | 0.84 | 4,834.75 (41.49%) |
| **BERT-base** | **90.37%** | **90.60%** | **90.43%** | **0.99** | **0.97** | **10,068.25 (86.41%)** |

The report's own limitations were that the FNC-1 score was not built into the training objective and that the
prompt-based ideas in the title were left for future work.

**How the 2026 re-evaluation reads these results.** The BERT predictions re-score exactly (86.41%), but their
macro-F1 is 0.691 and *disagree* F1 is 0.363; the 99.2% validation accuracy came from a row-random split in which
the same bodies appear in training. The baseline names for count and TF-IDF features are swapped in the notebook,
the one-vs-rest `predict` + `argmax` step sends uncertain pairs to *unrelated*, and the report describes a
BiLSTM-and-pooling head that the code does not use. Details are in the main findings below and in the paper.

**Where things are.** `legacy_2021/source/project.ipynb` (all code), `legacy_2021/output/` (prediction files and
the official `scorer.py`), `legacy_2021/report.pdf`, `legacy_2021/presentation.pdf`, and the original README in
`legacy_2021/README.md`.

## Main findings (measured)

| Finding | Number |
|---|---|
| 2021 BERT on the official test set | 86.4% FNC score, but macro-F1 0.691 (95% CI 0.667–0.714) and *disagree* F1 0.363 |
| A degenerate system (perfect relatedness, every related pair = *discuss*) | 83.3% FNC score, above the 2017 winner; macro-F1 0.444 |
| Row-random development split (used in 2021) | 99.8% of dev pairs share a body with training; dev macro-F1 exceeds test by 0.18–0.27 (0.05–0.09 when split by body) |
| Fixing the 2021 baselines' prediction bug alone | Almost no change (42.2% FNC, macro-F1 0.254): the concatenated bag of words cannot see headline–body overlap |
| Best fixed classical system (pair TF-IDF + overlap features, LR) | 81.4% FNC, macro-F1 0.589 ± 0.001 over 3 seeds |
| Headline-only stance classifier (related pairs) | macro-F1 0.422 against 0.258 for the majority class |
| 2021 BERT *disagree* F1 with / without a refuting word in the body | 0.456 / 0.121 |
| Negated headlines of *agree* pairs (classical systems) | Predicted *disagree* for only 1%–7% of pairs |
| Trained on FNC-1, tested on the ARC corpus (classical systems) | macro-F1 falls from 0.53–0.59 to 0.35–0.37; *disagree* F1 falls to 0.02–0.04 |

Every number comes from code in this repository; the full tables are in
[`results/RESULTS.md`](results/RESULTS.md).

## What is measured and what still needs a GPU

| Part | Status |
|---|---|
| Re-scoring of the 2021 predictions, leakage study, classical baselines (3 seeds), decision rules, shortcut probes, negation contrast set, error analysis | Measured on CPU |
| BERT / RoBERTa / DeBERTa-v3 / ModernBERT fine-tuning, ModernBERT at 2,048 tokens, evidence selection, two-stage, distillation | Implemented and smoke-tested end to end on CPU with a tiny random model; results need a GPU run of [`notebooks/colab_neural.ipynb`](notebooks/colab_neural.ipynb) |
| Free-tier GPU set (no API): base-size BERT / RoBERTa / DeBERTa-v3 / ModernBERT with 3 seeds, negation-augmented training, truncation ablation, zero-shot NLI, Qwen2.5-1.5B zero-shot, ARC transfer of every model | Implemented and smoke-tested on CPU; **pending** a run of [`notebooks/colab_free_tier.ipynb`](notebooks/colab_free_tier.ipynb) on a free Colab T4 |
| Cross-dataset test on ARC, classical systems | Measured on CPU |
| LLM baseline (Claude API, Message Batches, structured output) | Implemented, not run (paid API) |

## Repository layout

```
legacy_2021/         the 2021 project as submitted: source/project.ipynb, output/ (predictions, scorer),
                     report.pdf, presentation.pdf, original README
src/fncr/            data loading and grouped splits, metrics (exact official scorer), features,
                     classical systems, decision rules, negation contrast set
src/fncr/neural/     train_encoder.py: pair input, weighted/focal loss, two-stage, evidence selection, distillation,
                     negation augmentation, truncation side, ARC evaluation; zero_shot_nli.py
src/fncr/llm/        llm_baseline.py: zero/few-shot Claude baseline (paid API);
                     open_llm_zero_shot.py: small open LLM scored by answer-letter probability (free GPU)
scripts/             run_classical.py, run_neural_grid.py, evaluate_runs.py, analyze_run.py, make_tables.py,
                     summarize_free_colab.py
configs/             neural_grid.yaml: every GPU experiment, 3 seeds each; free_colab.yaml: the free-T4 subset
notebooks/           colab_neural.ipynb (A100/L4), colab_free_tier.ipynb (free T4, no API)
results/             every measured number (JSON / CSV) and RESULTS.md
paper/               ACL-format paper (main.tex, references.bib, main.pdf)
tests/               the metric equals the official scorer; splits do not leak; the Bayes rule is exact
```

## Reproduce

```bash
pip install -r requirements.txt
bash scripts/download_data.sh            # public FNC-1 and ARC data, downloaded at run time
python -m pytest -q
python scripts/run_classical.py --all    # under an hour on 4 CPU cores, incl. significance and ARC transfer
python scripts/make_tables.py
python scripts/make_figures.py           # paper figures; then: cd paper && latexmk -pdf main.tex
```

Free GPU experiments: open [`notebooks/colab_free_tier.ipynb`](notebooks/colab_free_tier.ipynb) in Colab,
choose Runtime > Change runtime type > T4 GPU, run the cells in order, and keep the zip the last cell downloads.
Seed 0 of every experiment runs first; finished runs are skipped after a disconnect.

Larger GPU experiments: open `notebooks/colab_neural.ipynb` in Colab (Runtime > GPU), or locally

```bash
pip install -r requirements-neural.txt && pip install -e .
python scripts/run_neural_grid.py --only roberta-large --seeds 0 1 2
python scripts/evaluate_runs.py "runs/*-s[0-9]" --out results/neural_summary.csv
```

LLM baseline (paid API; `--dry_run` prints a token estimate, about 0.57M input tokens for 1,000 pairs):

```bash
ant auth login   # or set ANTHROPIC_API_KEY
python -m fncr.llm.llm_baseline --model MODEL_ID --split test --subset 1000 --out runs/llm-1k --dry_run
```

Paper: `cd paper && latexmk -pdf main.tex`. Following ACL's publication ethics policy, which does not allow AI
tools as authors, Zeyong Jin is the sole author and Claude's role is disclosed in the Acknowledgements.

## Protocol in one paragraph

Development data are 20% of training **bodies**, never rows. Macro-F1 over the four classes is the primary
metric; per-class F1, the official FNC-1 score, accuracy and calibration error are also reported, with 95%
intervals from a bootstrap that resamples bodies. Each system is reported under argmax, the Bayes decision rule
for the FNC-1 score, and macro-F1-tuned class offsets. Neural models select their epoch on grouped-dev
macro-F1 and run with three seeds.

## Authors and credits

- 2021 course project: Zeyong Jin, Yuqing Wu and Zhi Feng (team AWSL), SFU CMPT 413/713, instructor Prof. Angel Chang.
- 2026 re-evaluation and paper: Zeyong Jin, with code, experiments and drafting by Claude (Anthropic), as disclosed in the paper's Acknowledgements.

## Academic integrity

The 2021 materials are kept as a record. Students should not use them to complete their own coursework; see
SFU Policy S10.01 and the full note in [`legacy_2021/README.md`](legacy_2021/README.md).

## License

Apache License 2.0. FNC-1 data come from [FakeNewsChallenge/fnc-1](https://github.com/FakeNewsChallenge/fnc-1)
and are downloaded at run time, apart from the gold test labels and predictions kept in `legacy_2021/output/`
as part of the 2021 submission.

---

## 中文说明

本仓库包含两部分：

1. **2021 年课程项目**（SFU CMPT 413/713，2021 年 10 月至 12 月），原样保存在 `legacy_2021/`：用 BERT-base
   做 FNC-1 标题与正文的立场分类，附词袋 baseline、报告和幻灯片。
2. **2026 年重新评估**（仓库根目录）：无泄漏、以 macro-F1 为主的评估流程，修好并加强的 baseline，数据捷径探针，
   否定对抗集，以及可直接运行的现代编码器、长文本、两阶段、蒸馏和 LLM 基线代码。

**论文：** `paper/main.pdf`，ACL 格式，LaTeX 源文件在 `paper/`。按 ACL 出版伦理规定（AI 工具不能署名），
作者为 Zeyong Jin，Claude 的贡献写在致谢里。

### 2021 年课程作业

- **课程与团队：** SFU CMPT 413/713（计算语言学 / 自然语言处理）期末项目，2021 年 10 月至 12 月，授课老师 Angel Chang。
  题目为 *Prompt-based Text Matching Methods for Fake News Stance Detection*。团队 AWSL：Zeyong Jin（研究 BERT、
  设计 BERT 训练代码），Yuqing Wu（TF-IDF 和计数向量 baseline、对比实验），Zhi Feng（实验设计、数据预处理、
  评估代码和图表），三人共同完成报告和幻灯片。
- **任务：** FNC-1 给出新闻标题和正文，判断 agree、disagree、discuss 或 unrelated。训练集 49,972 对（1,683 篇正文），
  测试集 25,413 对（904 篇正文）。
- **做法：** 按 Body ID 合并标题和正文，拼成 `标题 + "[SEP]" + 正文`；baseline 为伯努利朴素贝叶斯和逻辑回归，各配计数和
  TF-IDF 特征（1–2 元词组，去停用词）；主模型为 `bert-base-uncased`，最长 512 token，3 个 epoch，batch 16，
  warm-up 500 步，weight decay 0.01，在 Colab TPU 上训练。先试过 Sentence-BERT 相似度，几乎所有标题与正文的相似度都接近
  1.0，无法区分立场，所以放弃。
- **当时报告的结果：** BERT 准确率 90.37%、加权 F1 90.43%、FNC 分数 10,068.25（86.41%）；四个 baseline 的 FNC 分数在
  41%–43% 之间。完整表格见上方英文部分。
- **2026 年复核：** BERT 的 86.41% 可以精确重现，但 macro-F1 只有 0.691，disagree F1 0.363；验证集 99.2% 的准确率来自
  按行随机切分的泄漏。notebook 里计数和 TF-IDF 两个 baseline 的名字贴反了，报告里写的 BiLSTM 加池化输出层在代码里也没有用到。
- **文件位置：** 代码在 `legacy_2021/source/project.ipynb`，预测文件和官方 `scorer.py` 在 `legacy_2021/output/`，
  报告和幻灯片在 `legacy_2021/`。

### 主要实测结论

- 2021 年的 BERT：FNC 分数 86.4%，但 macro-F1 只有 0.691（95% 置信区间 0.667–0.714），disagree F1 0.363。
- “相关性全对、相关样本一律判 discuss”的退化系统，FNC 分数就有 83.3%，比 2017 年冠军还高。
- 2021 年按行随机切分验证集：99.8% 的验证样本的正文在训练集里出现过，验证集 macro-F1 比测试集高 0.18 到 0.27；
  按正文分组后只高 0.05 到 0.09。
- 只修 2021 年 baseline 的预测 bug，分数几乎不变；加上标题与正文的重叠特征后，逻辑回归的 FNC 到 81.4%、
  macro-F1 到 0.589（3 个种子）。
- 只看标题就能把 related 三分类的 macro-F1 做到 0.422，多数类是 0.258。
- 2021 BERT 的 disagree F1：正文里有 fake、hoax、denied 等反驳词时是 0.456，没有时只有 0.121。
- 把 agree 样本的标题改成否定句后，经典模型只有 1% 到 7% 会改判为 disagree。
- 跨数据集：在 FNC-1 上训练的经典模型拿到 ARC 数据集上测，macro-F1 从 0.53–0.59 掉到 0.35–0.37，
  disagree F1 只剩 0.02–0.04。

### 哪些还没跑

BERT、RoBERTa、DeBERTa-v3、ModernBERT 等预训练模型的实验代码已完成，并用随机小模型在 CPU 上跑通，
真实结果需要用 GPU 跑。

免费方案（不用 API）：在 Colab 打开 `notebooks/colab_free_tier.ipynb`，运行时选 T4 GPU，按顺序运行各格，
最后一格会下载 `free_colab_results.zip`。包括：base 版 BERT / RoBERTa / DeBERTa-v3 / ModernBERT（3 个种子）、
否定句数据增强训练、截断位置消融、零样本 NLI、Qwen2.5-1.5B 零样本，以及所有模型在 ARC 上的跨数据集测试。
这些结果在论文和本文件里都标为“待测”（pending），没有估算任何数字。

更大的模型用 `notebooks/colab_neural.ipynb`（A100 或 L4）。Claude API 的 LLM 基线代码已完成，没有运行（要付 API 费用）。

### 复现

见上方英文 Reproduce 部分的命令。

### 学术诚信

2021 年的材料只作存档，学生不要用它完成自己的课程作业，详见 `legacy_2021/README.md`。
