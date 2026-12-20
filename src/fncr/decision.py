"""Decision rules on top of class probabilities.

``fnc_optimal`` is the Bayes decision rule for the official FNC-1 score: because that
score is a sum of per-instance utilities, the expected-score-maximising prediction is
argmax_p sum_g P(g|x) U[g, p].  Comparing it with ``argmax`` and with a macro-F1-tuned
rule makes the misalignment between the FNC-1 score and macro-F1 measurable.
"""
from __future__ import annotations

import numpy as np

from .metrics import FNC_UTILITY, all_metrics


def argmax_rule(probs) -> np.ndarray:
    return np.asarray(probs).argmax(1)


def fnc_optimal(probs) -> np.ndarray:
    return (np.asarray(probs) @ FNC_UTILITY).argmax(1)


def tune_log_bias(dev_probs, dev_y, metric="macro_f1", grid=np.linspace(-3, 3, 61), rounds=3) -> np.ndarray:
    """Coordinate ascent on per-class additive log-probability offsets, on a dev set."""
    lp = np.log(np.clip(np.asarray(dev_probs), 1e-12, 1))
    bias = np.zeros(lp.shape[1])
    best = all_metrics(dev_y, (lp + bias).argmax(1))[metric]
    for _ in range(rounds):
        for k in range(lp.shape[1]):
            for v in grid:
                trial = bias.copy()
                trial[k] = v
                s = all_metrics(dev_y, (lp + trial).argmax(1))[metric]
                if s > best + 1e-9:
                    best, bias = s, trial
    return bias


def apply_log_bias(probs, bias) -> np.ndarray:
    return (np.log(np.clip(np.asarray(probs), 1e-12, 1)) + bias).argmax(1)
