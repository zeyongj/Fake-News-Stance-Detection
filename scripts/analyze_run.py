"""Error analysis for one run directory (neural or classical probabilities):
length buckets, refuting-cue split, negation contrast set, calibration, decision rules.

    python scripts/analyze_run.py runs/deberta-v3-large-s0 --out results/analysis_deberta.json
    python scripts/analyze_run.py results/probs_test_two_stage_seed0.npy --out results/analysis_two_stage.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fncr import LABELS  # noqa: E402
from fncr.contrast import build_contrast  # noqa: E402
from fncr.data import load_fnc  # noqa: E402
from fncr.decision import fnc_optimal  # noqa: E402
from fncr.features import tokens  # noqa: E402
from fncr.metrics import all_metrics, expected_calibration_error  # noqa: E402

CUES = {"fake", "hoax", "false", "denied", "debunk", "not"}


def related3(g, p):
    m = all_metrics(g, p)
    return {k: round(m[f"f1_{k}"], 4) for k in LABELS[:3]} | {"macro_f1_related3": round(np.mean([m[f"f1_{k}"] for k in LABELS[:3]]), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _, test = load_fnc()
    probs = np.load(a.run if a.run.endswith(".npy") else os.path.join(a.run, "test_probs.npy"))
    g, p = test["label"].to_numpy(), probs.argmax(1)
    out = {"overall": {k: round(v, 4) for k, v in all_metrics(g, p).items()},
           "overall_fnc_bayes_rule": {k: round(v, 4) for k, v in all_metrics(g, fnc_optimal(probs)).items()},
           "ece": round(expected_calibration_error(g, probs), 4)}
    blen = test["body"].map(lambda b: len(str(b).split())).to_numpy()
    for lo, hi in [(0, 200), (200, 350), (350, 600), (600, 10**6)]:
        m = (blen >= lo) & (blen < hi)
        out[f"body_words_{lo}_{hi}"] = {"n": int(m.sum()), "macro_f1": round(all_metrics(g[m], p[m])["macro_f1"], 4)}
    cue = test["body"].map(lambda b: bool(CUES & set(tokens(b)))).to_numpy()
    rel = g != LABELS.index("unrelated")
    out["related_body_with_refuting_cue"] = related3(g[rel & cue], p[rel & cue])
    out["related_body_without_refuting_cue"] = related3(g[rel & ~cue], p[rel & ~cue])
    cpath = os.path.join(a.run, "contrast_probs.npy") if not a.run.endswith(".npy") else None
    if cpath and os.path.exists(cpath):
        cs = build_contrast(test)
        pc = np.load(cpath).argmax(1)
        p0 = p[cs["orig_index"].to_numpy()]
        per = {}
        for st in ["agree", "disagree", "discuss"]:
            m = (cs["stance_orig"] == st).to_numpy()
            per[st] = {"n": int(m.sum()), "prediction_changed": round(float((pc[m] != p0[m]).mean()), 4),
                       "acc_negated_mapped": round(float((pc[m] == cs["label"].to_numpy()[m]).mean()), 4)}
        out["contrast"] = {"n": int(len(cs)), "by_orig_stance": per, "prediction_changed": round(float((pc != p0).mean()), 4),
                           "acc_on_negated_mapped_labels": round(float((pc == cs["label"].to_numpy()).mean()), 4)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
