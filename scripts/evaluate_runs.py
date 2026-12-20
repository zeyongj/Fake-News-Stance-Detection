"""Aggregate neural runs (directories written by fncr.neural.train_encoder) into one table:
test metrics under three decision rules, mean +- std over seeds, and body-clustered 95% CIs.

    python scripts/evaluate_runs.py runs/roberta-large-s* runs/deberta-v3-large-s* --out results/neural_summary.csv

A two-stage system is evaluated by combining a 4-way run (for P(related)) with a stage-2
run (``--stage related``):  --two_stage STAGE1_DIR:STAGE2_DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fncr import LABEL2ID  # noqa: E402
from fncr.data import grouped_split, load_fnc  # noqa: E402
from fncr.decision import apply_log_bias, argmax_rule, fnc_optimal, tune_log_bias  # noqa: E402
from fncr.metrics import all_metrics, cluster_bootstrap, expected_calibration_error  # noqa: E402

UNREL = LABEL2ID["unrelated"]


def combine(p_all, p_rel):
    r = 1 - p_all[:, UNREL]
    q = p_rel.copy()
    q[:, UNREL] = 0
    q /= q.sum(1, keepdims=True)
    out = q * r[:, None]
    out[:, UNREL] = 1 - r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--two_stage", nargs="*", default=[])
    ap.add_argument("--out", default="results/neural_summary.csv")
    a = ap.parse_args()
    train, test = load_fnc()
    rows = []
    items = [(d, None) for p in a.runs for d in sorted(glob.glob(p))] + [tuple(x.split(":")) for x in a.two_stage]
    for d1, d2 in items:
        res = json.load(open(os.path.join(d1, "result.json")))
        seed = res["args"]["seed"]
        pte, pdv = np.load(os.path.join(d1, "test_probs.npy")), np.load(os.path.join(d1, "dev_probs.npy"))
        sp = grouped_split(train, seed=seed)
        dv = train.iloc[sp.dev_idx].reset_index(drop=True)
        name = re.sub(r"-s\d+$", "", os.path.basename(d1.rstrip("/")))
        if d2:
            pte = combine(pte, np.load(os.path.join(d2, "test_probs.npy")))
            # stage-2 dev probs only cover related dev pairs; tune on stage-1 dev probs as a fallback
            name2 = re.sub(r"-s\d+$", "", os.path.basename(d2.rstrip("/")))
            name = f"two_stage[{name}+{name2}]"
        bias = tune_log_bias(pdv, dv["label"].to_numpy()) if len(pdv) == len(dv) else np.zeros(4)
        for rule, pred in {"argmax": argmax_rule(pte), "fnc_bayes": fnc_optimal(pte),
                           "macro_f1_tuned": apply_log_bias(pte, bias)}.items():
            m = all_metrics(test["label"], pred)
            m.update(system=name, seed=seed, rule=rule, ece=expected_calibration_error(test["label"], pte))
            if rule == "argmax":
                m["macro_f1_ci95"] = cluster_bootstrap(test["label"], pred, test["body_id"], n_boot=500)
            rows.append(m)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out.replace(".csv", "_runs.csv"), index=False)
    cols = ["fnc", "macro_f1", "f1_agree", "f1_disagree", "f1_discuss", "f1_unrelated", "accuracy", "ece"]
    agg = df.groupby(["system", "rule"])[cols].agg(["mean", "std", "count"]).round(4)
    agg.to_csv(a.out)
    print(agg.to_string())


if __name__ == "__main__":
    main()
