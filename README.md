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

Every number comes from code in this repository; the full tables are in
[`results/RESULTS.md`](results/RESULTS.md).

## What is measured and what still needs a GPU

| Part | Status |
|---|---|
| Re-scoring of the 2021 predictions, leakage study, classical baselines (3 seeds), decision rules, shortcut probes, negation contrast set, error analysis | Measured on CPU |
| BERT / RoBERTa / DeBERTa-v3 / ModernBERT fine-tuning, ModernBERT at 2,048 tokens, evidence selection, two-stage, distillation | Implemented and smoke-tested end to end on CPU with a tiny random model; results need a GPU run of [`notebooks/colab_neural.ipynb`](notebooks/colab_neural.ipynb) |
| LLM baseline (Claude API, Message Batches, structured output) | Implemented, not run (paid API) |

## Repository layout

```
legacy_2021/         the 2021 project as submitted: source/project.ipynb, output/ (predictions, scorer),
                     report.pdf, presentation.pdf, original README
src/fncr/            data loading and grouped splits, metrics (exact official scorer), features,
                     classical systems, decision rules, negation contrast set
src/fncr/neural/     train_encoder.py: pair input, weighted/focal loss, two-stage, evidence selection, distillation
src/fncr/llm/        llm_baseline.py: zero/few-shot LLM baseline
scripts/             run_classical.py, run_neural_grid.py, evaluate_runs.py, analyze_run.py, make_tables.py
configs/             neural_grid.yaml: every GPU experiment, 3 seeds each
notebooks/           colab_neural.ipynb
results/             every measured number (JSON / CSV) and RESULTS.md
paper/               ACL-format paper (main.tex, references.bib, main.pdf)
tests/               the metric equals the official scorer; splits do not leak; the Bayes rule is exact
```

## Reproduce

```bash
pip install -r requirements.txt
bash scripts/download_data.sh            # public FNC-1 data, downloaded at run time
python -m pytest -q
python scripts/run_classical.py --all    # about 20 minutes on 4 CPU cores
python scripts/make_tables.py
```

GPU experiments: open `notebooks/colab_neural.ipynb` in Colab (Runtime > GPU), or locally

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

Paper: `cd paper && latexmk -pdf main.tex`. For a submission to an ACL venue set `\submissiontrue` in
`main.tex`: ACL's publication ethics policy does not allow AI tools as authors, so the switch lists Zeyong Jin
only and discloses Claude's role in the Acknowledgements.

## Protocol in one paragraph

Development data are 20% of training **bodies**, never rows. Macro-F1 over the four classes is the primary
metric; per-class F1, the official FNC-1 score, accuracy and calibration error are also reported, with 95%
intervals from a bootstrap that resamples bodies. Each system is reported under argmax, the Bayes decision rule
for the FNC-1 score, and macro-F1-tuned class offsets. Neural models select their epoch on grouped-dev
macro-F1 and run with three seeds.

## Authors and credits

- 2021 course project: Zeyong Jin, Yuqing Wu and Zhi Feng (team AWSL), SFU CMPT 413/713, instructor Prof. Angel Chang.
- 2026 re-evaluation and paper: Zeyong Jin and Claude (Anthropic).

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

**论文：** `paper/main.pdf`，ACL 格式，LaTeX 源文件在 `paper/`。投稿 ACL 系列会议时，把 `main.tex` 里的
`\submissionfalse` 改成 `\submissiontrue`：ACL 的出版伦理规定不允许 AI 工具署名，开关打开后作者只列 Zeyong Jin，
Claude 的贡献写在致谢里。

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

### 哪些还没跑

BERT、RoBERTa、DeBERTa-v3、ModernBERT 等预训练模型的实验代码已完成，并用随机小模型在 CPU 上跑通，
真实结果需要用 `notebooks/colab_neural.ipynb` 在 GPU 上跑。LLM 基线代码已完成，没有运行（要付 API 费用）。

### 复现

见上方英文 Reproduce 部分的命令。

### 学术诚信

2021 年的材料只作存档，学生不要用它完成自己的课程作业，详见 `legacy_2021/README.md`。
