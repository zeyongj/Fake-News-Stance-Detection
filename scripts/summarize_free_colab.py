"""Collect the free-Colab experiments (configs/free_colab.yaml plus the zero-shot NLI and open-LLM
runs) into one table, results/free_colab_summary.csv.

    python scripts/summarize_free_colab.py RUNS_DIR

Rows:
  * encoder runs (directories named NAME-sSEED): mean +- std over seeds of FNC score, macro-F1 and
    disagree F1 on the FNC-1 test set, macro-F1 on the ARC test set (cross-dataset, if --eval_arc was
    used), and the share of negation-contrast pairs whose prediction changed;
  * zero-shot NLI runs (result.json has "test_with_oracle_relatedness");
  * open-LLM runs (result.json has "metrics_on_subset"; scored on a stratified subset, so not
    directly comparable to full-test rows).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fncr.contrast import build_contrast  # noqa: E402
from fncr.data import load_fnc  # noqa: E402


def contrast_changed(run_dir, test_cs_index):
    p_test = os.path.join(run_dir, "test_probs.npy")
    p_cs = os.path.join(run_dir, "contrast_probs.npy")
    if not (os.path.exists(p_test) and os.path.exists(p_cs)):
        return np.nan
    pt, pc = np.load(p_test).argmax(1), np.load(p_cs).argmax(1)
    if len(pc) != len(test_cs_index):
        return np.nan
    return float((pc != pt[test_cs_index]).mean())


def fmt(vals):
    vals = [v for v in vals if v == v]
    if not vals:
        return ""
    return f"{np.mean(vals):.4f}" if len(vals) == 1 else f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dir")
    ap.add_argument("--out", default="results/free_colab_summary.csv")
    a = ap.parse_args()
    _, test = load_fnc()
    cs_index = build_contrast(test)["orig_index"].to_numpy()

    enc = defaultdict(lambda: defaultdict(list))
    rows = []
    for rj in sorted(glob.glob(os.path.join(a.runs_dir, "*", "result.json"))):
        d = os.path.dirname(rj)
        res = json.load(open(rj))
        base = os.path.basename(d)
        if "metrics_on_subset" in res:
            m = res["metrics_on_subset"]
            rows.append({"system": base, "kind": "open_llm_zero_shot", "seeds": 1,
                         "split": f"{res['args']['split']} subset n={res['n']}",
                         "fnc": f"{m['fnc']:.4f}", "macro_f1": f"{m['macro_f1']:.4f}",
                         "f1_disagree": f"{m['f1_disagree']:.4f}"})
        elif "test_with_oracle_relatedness" in res:
            for key, label in [("test_with_classical_relatedness", "FNC test, classical relatedness"),
                               ("test_with_oracle_relatedness", "FNC test, gold relatedness"),
                               ("arc_test_with_oracle_relatedness", "ARC test, gold relatedness")]:
                if key in res:
                    m = res[key]
                    rows.append({"system": base, "kind": "zero_shot_nli", "seeds": 1, "split": label,
                                 "fnc": f"{m['fnc']:.4f}", "macro_f1": f"{m['macro_f1']:.4f}",
                                 "f1_disagree": f"{m['f1_disagree']:.4f}"})
            rows.append({"system": base, "kind": "zero_shot_nli", "seeds": 1,
                         "split": "FNC test, related pairs only (3-class macro-F1)",
                         "macro_f1": f"{res['related_only_macro_f1_3class']:.4f}"})
        elif "test" in res:
            name = re.sub(r"-s\d+$", "", base)
            g = enc[name]
            g["fnc"].append(res["test"]["fnc"])
            g["macro_f1"].append(res["test"]["macro_f1"])
            g["f1_disagree"].append(res["test"]["f1_disagree"])
            g["arc_macro_f1"].append(res.get("arc_test", {}).get("macro_f1", np.nan))
            g["contrast_changed"].append(contrast_changed(d, cs_index))
    for name, g in enc.items():
        rows.append({"system": name, "kind": "fine_tuned_encoder", "seeds": len(g["fnc"]), "split": "FNC test",
                     "fnc": fmt(g["fnc"]), "macro_f1": fmt(g["macro_f1"]), "f1_disagree": fmt(g["f1_disagree"]),
                     "arc_macro_f1": fmt(g["arc_macro_f1"]), "contrast_prediction_changed": fmt(g["contrast_changed"])})
    df = pd.DataFrame(rows, columns=["system", "kind", "seeds", "split", "fnc", "macro_f1", "f1_disagree",
                                     "arc_macro_f1", "contrast_prediction_changed"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.fillna("").to_string(index=False))


if __name__ == "__main__":
    main()
