"""Metrics: the official FNC-1 score, macro-F1 (Hanselowski et al., 2018), per-class F1,
cluster bootstrap confidence intervals, paired tests and calibration error."""
from __future__ import annotations

import numpy as np

from . import LABELS, LABEL2ID

UNRELATED = LABEL2ID["unrelated"]
K = len(LABELS)

# Per-instance utility of predicting column p when the gold label is row g, exactly as
# in the official scorer: +0.25 for a correct unrelated / related-vs-related decision,
# +0.75 in total for an exactly correct related label.
FNC_UTILITY = np.zeros((K, K))
for g in range(K):
    for p in range(K):
        u = 0.0
        if g == p:
            u += 0.25
            if g != UNRELATED:
                u += 0.50
        if g != UNRELATED and p != UNRELATED:
            u += 0.25
        FNC_UTILITY[g, p] = u


def _as_int(y) -> np.ndarray:
    y = np.asarray(y)
    if y.dtype.kind in "OUS":
        y = np.array([LABEL2ID[v] for v in y])
    return y.astype(int)


def fnc_score(y_true, y_pred) -> tuple[float, float, float]:
    """Return (raw score, max score, relative score) as the official scorer computes it."""
    g, p = _as_int(y_true), _as_int(y_pred)
    raw = FNC_UTILITY[g, p].sum()
    mx = FNC_UTILITY[g, g].sum()
    return float(raw), float(mx), float(raw / mx)


def confusion(y_true, y_pred) -> np.ndarray:
    g, p = _as_int(y_true), _as_int(y_pred)
    cm = np.zeros((K, K), dtype=int)
    np.add.at(cm, (g, p), 1)
    return cm


def per_class_f1(y_true, y_pred) -> np.ndarray:
    cm = confusion(y_true, y_pred)
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(K), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(K), where=cm.sum(1) > 0)
    return np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)


def all_metrics(y_true, y_pred) -> dict:
    f1 = per_class_f1(y_true, y_pred)
    g, p = _as_int(y_true), _as_int(y_pred)
    out = {"fnc": fnc_score(g, p)[2], "macro_f1": float(f1.mean()), "accuracy": float((g == p).mean())}
    out.update({f"f1_{l}": float(v) for l, v in zip(LABELS, f1)})
    return out


def cluster_bootstrap(y_true, y_pred, groups, metric="macro_f1", n_boot=1000, seed=0, alpha=0.05):
    """Percentile CI resampling *bodies* (clusters), since pairs sharing a body are correlated."""
    g, p = _as_int(y_true), _as_int(y_pred)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        vals.append(all_metrics(g[idx], p[idx])[metric])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_cluster_bootstrap(y_true, pred_a, pred_b, groups, metric="macro_f1", n_boot=1000, seed=0):
    """Share of resamples in which system A does NOT beat system B (a one-sided p-value proxy)."""
    g, a, b = _as_int(y_true), _as_int(pred_a), _as_int(pred_b)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    worse = 0
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        if all_metrics(g[idx], a[idx])[metric] <= all_metrics(g[idx], b[idx])[metric]:
            worse += 1
    return worse / n_boot


def expected_calibration_error(y_true, probs, n_bins=15) -> float:
    g = _as_int(y_true)
    probs = np.asarray(probs)
    conf, pred = probs.max(1), probs.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == g[m]).mean() - conf[m].mean())
    return float(ece)


def paired_cluster_bootstrap_diff(y_true, pred_a, pred_b, groups, metric="macro_f1", n_boot=1000, seed=0, alpha=0.05):
    """Observed difference A - B, its percentile CI from a body-clustered paired bootstrap, and the
    share of resamples in which A does not beat B (a one-sided p-value proxy)."""
    g, a, b = _as_int(y_true), _as_int(pred_a), _as_int(pred_b)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        diffs.append(all_metrics(g[idx], a[idx])[metric] - all_metrics(g[idx], b[idx])[metric])
    diffs = np.array(diffs)
    obs = all_metrics(g, a)[metric] - all_metrics(g, b)[metric]
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(obs), "ci95": [float(lo), float(hi)], "p_one_sided": float((diffs <= 0).mean())}
