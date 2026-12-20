# FNC-1 Revisited

**A leak-free, metric-aware re-evaluation of headline–body stance detection (Fake News Challenge, FNC-1).**
**[中文说明见下方](#中文说明)**

This repository is the 2026 successor of the 2021 SFU CMPT 413 course project
[Fake-News-Stance-Detection](https://github.com/zeyongj/Fake-News-Stance-Detection) (kept unchanged). It turns
that project into a reproducible study: body-grouped splits, macro-F1 as the primary metric with clustered
confidence intervals and three seeds, fixed and stronger baselines, shortcut probes, a negation contrast set,
and ready-to-run code for modern encoders, long context, two-stage models, distillation and an LLM baseline.

## Status: what is measured and what is not

| Part | Status |
|---|---|
| Re-scoring the 2021 predictions, leakage study, classical baselines (3 seeds), decision rules, shortcut probes, negation contrast set, error analysis of the 2021 BERT | **Measured** on CPU. Numbers in [`results/RESULTS.md`](results/RESULTS.md) |
| Encoders (BERT, RoBERTa, DeBERTa-v3, ModernBERT), 2,048-token ModernBERT, evidence selection, two-stage, distillation | **Code done and smoke-tested** on CPU with a tiny random model. Needs a GPU: [`notebooks/colab_neural.ipynb`](notebooks/colab_neural.ipynb) |
| LLM baseline (Claude, Message Batches, structured output) | **Code done, not run** (paid API). Start with `--dry_run`, then `--subset 1000` |
| Paper | [`paper/draft.md`](paper/draft.md): measured sections written, neural table marked *pending* |

## Key measured findings

| Finding | Number |
|---|---|
| 2021 BERT on the official test set | 86.4% FNC score, but macro-F1 0.691 (95% CI 0.667–0.714), *disagree* F1 0.363 |
| A degenerate system (perfect relatedness, every related pair = *discuss*) | 83.3% FNC score, above the 2017 winner, macro-F1 0.444 |
| Row-random dev split (2021) | 99.8% of dev pairs share a body with train; dev macro-F1 exceeds test by 0.18–0.27 (0.05–0.09 with a body-grouped split) |
| Best fixed classical system (pair TF-IDF + overlap features, LR) | 81.4% FNC, macro-F1 0.589 ± 0.001 over 3 seeds (2021 baselines: 0.24–0.28) |
| Headline-only stance classifier (related pairs) | macro-F1 0.422 vs 0.258 for the majority class |
| 2021 BERT *disagree* F1 with / without a refuting word in the body | 0.456 / 0.121 |
| Negated headlines of *agree* pairs (classical systems) | predicted *disagree* for only 1%–7% of pairs |

## Layout

```
src/fncr/            data, metrics, features, classical systems, decision rules, contrast set
src/fncr/neural/     train_encoder.py (pair input, weighted/focal loss, two-stage, evidence selection, distillation)
src/fncr/llm/        llm_baseline.py (Claude, Message Batches, structured output)
scripts/             run_classical.py, run_neural_grid.py, evaluate_runs.py, analyze_run.py, make_tables.py
configs/             neural_grid.yaml (all GPU experiments, 3 seeds each)
notebooks/           colab_neural.ipynb
results/             every measured number (JSON/CSV) + RESULTS.md
legacy_2021/         the 2021 prediction files, re-scored in results/reproduce_2021.json
paper/               draft.md
tests/               metric equals the official scorer; splits do not leak; Bayes rule is exact
```

## Reproduce

```bash
pip install -r requirements.txt
bash scripts/download_data.sh            # public FNC-1 data, not redistributed here
python -m pytest -q
python scripts/run_classical.py --all    # about 20 minutes on 4 CPU cores
python scripts/make_tables.py
```

GPU experiments: open `notebooks/colab_neural.ipynb` in Colab, or

```bash
pip install -r requirements-neural.txt && pip install -e .
python scripts/run_neural_grid.py --only roberta-large --seeds 0 1 2
python scripts/evaluate_runs.py "runs/*-s[0-9]" --out results/neural_summary.csv
```

LLM baseline (costs money; the dry run prints a token estimate, about 0.57M input tokens for 1,000 pairs):

```bash
ant auth login   # or set ANTHROPIC_API_KEY
python -m fncr.llm.llm_baseline --split test --subset 1000 --out runs/llm-zs-1k --dry_run
```

## Protocol in one paragraph

Development data are 20% of training **bodies**, never rows. Macro-F1 over four classes is primary; per-class
F1, the official FNC-1 score, accuracy and calibration error are reported; 95% intervals resample bodies. Each
system is reported under argmax, the Bayes decision rule for the FNC-1 score, and macro-F1-tuned class offsets.
Neural models select the epoch on grouped-dev macro-F1 and are run with three seeds.

## License and data

Code: Apache-2.0. FNC-1 data come from the [FakeNewsChallenge/fnc-1](https://github.com/FakeNewsChallenge/fnc-1)
repository and are downloaded at run time.

---

## 中文说明

本仓库是 2021 年 SFU CMPT 413 课程项目
[Fake-News-Stance-Detection](https://github.com/zeyongj/Fake-News-Stance-Detection) 的 2026 年升级版，旧仓库保持不变。
目标是把课程项目变成一个可复现的研究：按正文分组切分、以 macro-F1 为主指标并给出按正文聚类的置信区间和 3 个随机种子、
修好并加强 baseline、数据捷径探针、否定对抗集，以及可直接运行的现代编码器、长文本、两阶段、蒸馏和 LLM 基线代码。

### 哪些是实测的

| 部分 | 状态 |
|---|---|
| 重算 2021 年预测、泄漏实验、经典 baseline（3 个种子）、决策规则、捷径探针、否定对抗集、2021 BERT 错误分析 | **已在 CPU 上实测**，数字见 `results/RESULTS.md` |
| BERT、RoBERTa、DeBERTa-v3、ModernBERT，2,048 token 的 ModernBERT，证据句选择，两阶段，蒸馏 | **代码已完成**，用随机小模型在 CPU 上跑通；需要 GPU，用 `notebooks/colab_neural.ipynb` |
| LLM 基线（Claude，批处理，结构化输出） | **代码已完成，未运行**（要付 API 费用），先用 `--dry_run` 估算，再用 `--subset 1000` |
| 论文 | `paper/draft.md`：实测部分已写，神经网络结果标为 pending，没有填任何估计值 |

### 主要实测结论

- 2021 年的 BERT：FNC 分数 86.4%，但 macro-F1 只有 0.691（95% 置信区间 0.667–0.714），disagree F1 0.363。
- 一个“相关性全对、相关样本一律判 discuss”的退化系统，FNC 分数就有 83.3%，比 2017 年冠军还高。
- 按行随机切分时，99.8% 的验证样本的正文在训练集里出现过，验证集 macro-F1 比测试集高 0.18 到 0.27；按正文分组后只高 0.05 到 0.09。
- 只修 2021 年 baseline 的预测 bug，分数几乎不变；加上标题与正文的重叠特征后，逻辑回归的 FNC 到 81.4%、macro-F1 到 0.589。
- 只看标题就能把 related 三分类的 macro-F1 做到 0.422（多数类是 0.258），说明数据里有词汇捷径。
- 2021 BERT 的 disagree F1：正文里有 fake、hoax、denied 等反驳词时是 0.456，没有时只有 0.121。
- 把 agree 样本的标题改成否定句后，经典模型只有 1% 到 7% 会改判为 disagree。

### 复现

见上方英文 Reproduce 部分的命令。
