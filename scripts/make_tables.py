"""Render results/RESULTS.md from the JSON/CSV files written by run_classical.py."""
from __future__ import annotations

import json
import os

import pandas as pd

R = os.path.join(os.path.dirname(__file__), "..", "results")


def pct(x):
    return f"{100 * x:.1f}"


def main():
    L = ["# Measured results (CPU, classical systems)\n",
         "All numbers below were produced by `scripts/run_classical.py` on the official FNC-1 competition "
         "test set (25,413 pairs). CIs are 95% percentile intervals from a bootstrap that resamples article "
         "bodies (1,000 draws). No neural-model number appears here until `notebooks/colab_neural.ipynb` is run.\n"]
    rep = json.load(open(os.path.join(R, "reproduce_2021.json")))
    L += ["## 1. The 2021 systems, re-scored\n", "| System | FNC % | macro-F1 (95% CI) | F1 agree | F1 disagree | F1 discuss | F1 unrelated |",
          "|---|---|---|---|---|---|---|"]
    for k, v in rep.items():
        ci = v.get("macro_f1_ci95")
        cis = f" ({ci[0]:.3f}-{ci[1]:.3f})" if ci else ""
        L.append(f"| {k} | {pct(v['fnc'])} | {v['macro_f1']:.3f}{cis} | {v['f1_agree']:.3f} | {v['f1_disagree']:.3f} | {v['f1_discuss']:.3f} | {v['f1_unrelated']:.3f} |")
    lk = json.load(open(os.path.join(R, "leakage.json")))
    L += ["\n## 2. Split leakage\n", "| Split | System | dev rows whose body is in train | dev macro-F1 | test macro-F1 | dev - test |",
          "|---|---|---|---|---|---|"]
    for k, v in lk.items():
        s, m = k.split("/")
        L.append(f"| {s} | {m} | {pct(v['leakage']['dev_rows_body_seen_in_train'])}% | {v['dev']['macro_f1']:.3f} | {v['test']['macro_f1']:.3f} | {v['dev_minus_test_macro_f1']:+.3f} |")
    sm = os.path.join(R, "main_classical_runs.csv")
    if os.path.exists(sm):
        df = pd.read_csv(sm)
        ci = json.load(open(os.path.join(R, "main_classical_ci_seed0.json")))
        L += ["\n## 3. Fixed classical systems (3 seeds; body-grouped dev split for tuning)\n",
              "Decision rules: `argmax`; `fnc_bayes` = expected-FNC-score-maximising rule; `macro_f1_tuned` = per-class "
              "log-probability offsets tuned on the grouped dev split.\n",
              "| System | Rule | FNC % | macro-F1 | F1 agree | F1 disagree | F1 discuss | F1 unrelated | ECE |", "|---|---|---|---|---|---|---|---|---|"]
        cols = ["fnc", "macro_f1", "f1_agree", "f1_disagree", "f1_discuss", "f1_unrelated", "ece"]
        g = df.groupby(["system", "rule"])[cols]
        mean, std = g.mean(), g.std()
        for (s, r) in mean.index:
            cells = []
            for c in cols:
                mu, sd = mean.loc[(s, r), c], std.loc[(s, r), c]
                cells.append(f"{pct(mu)} ± {pct(sd)}" if c == "fnc" else f"{mu:.3f} ± {sd:.3f}")
            L.append(f"| {s} | {r} | " + " | ".join(cells) + " |")
        L += ["", "Seed-0 clustered 95% CIs (argmax): " + "; ".join(
            f"{s}: macro-F1 {v['macro_f1_ci95'][0]:.3f}-{v['macro_f1_ci95'][1]:.3f}, FNC {pct(v['fnc_ci95'][0])}-{pct(v['fnc_ci95'][1])}%"
            for s, v in ci.items())]
    p = os.path.join(R, "cross_dataset_runs.csv")
    if os.path.exists(p):
        cd = pd.read_csv(p)
        L += ["\n## 7. Cross-dataset transfer (FNC-1 <-> ARC), argmax rule, mean ± std over 3 seeds\n",
              "| System | Train | Test | FNC % | macro-F1 | F1 disagree |", "|---|---|---|---|---|---|"]
        g = cd.groupby(["system", "train", "test"])[["fnc", "macro_f1", "f1_disagree"]]
        mean, std = g.mean(), g.std()
        for k in mean.index:
            L.append(f"| {k[0]} | {k[1]} | {k[2]} | {pct(mean.loc[k, 'fnc'])} ± {pct(std.loc[k, 'fnc'])} | "
                     f"{mean.loc[k, 'macro_f1']:.3f} ± {std.loc[k, 'macro_f1']:.3f} | "
                     f"{mean.loc[k, 'f1_disagree']:.3f} ± {std.loc[k, 'f1_disagree']:.3f} |")
    for name, title in [("artifacts.json", "4. Dataset artifacts"), ("contrast.json", "5. Negation contrast set (automatic, unvalidated)"),
                        ("error_analysis_2021_bert.json", "6. Error analysis of the 2021 BERT predictions")]:
        p = os.path.join(R, name)
        if os.path.exists(p):
            L += [f"\n## {title}\n", "```json", json.dumps(json.load(open(p)), indent=1)[:6000], "```"]
    open(os.path.join(R, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    print("wrote results/RESULTS.md")


if __name__ == "__main__":
    main()
