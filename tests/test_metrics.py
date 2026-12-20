import itertools
import os

import numpy as np
import pandas as pd
import pytest

from fncr import LABELS
from fncr.decision import fnc_optimal
from fncr.metrics import FNC_UTILITY, all_metrics, fnc_score

ROOT = os.path.dirname(os.path.dirname(__file__))
GOLD = os.path.join(ROOT, "data/fnc-1/competition_test_stances.csv")


def official_score(gold, pred):
    """Verbatim logic of fnc-1/scorer.py score_submission."""
    s = 0.0
    for g, t in zip(gold, pred):
        if g == t:
            s += 0.25
            if g != "unrelated":
                s += 0.50
        if g in LABELS[:3] and t in LABELS[:3]:
            s += 0.25
    return s


def test_utility_matches_official_on_all_pairs():
    for g, p in itertools.product(range(4), range(4)):
        assert FNC_UTILITY[g, p] == official_score([LABELS[g]], [LABELS[p]])


@pytest.mark.skipif(not os.path.exists(GOLD), reason="run scripts/download_data.sh first")
def test_reproduces_2021_bert_score():
    gold = pd.read_csv(GOLD)["Stance"]
    pred = pd.read_csv(os.path.join(ROOT, "legacy_2021/output/BERT.csv"))["Stance"]
    raw, mx, rel = fnc_score(gold, pred)
    assert raw == pytest.approx(10068.25) and mx == pytest.approx(11651.25)
    assert raw == pytest.approx(official_score(gold, pred))
    assert all_metrics(gold, pred)["macro_f1"] == pytest.approx(0.6910, abs=1e-4)


def test_fnc_optimal_is_bayes_rule():
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(4), size=200)
    pred = fnc_optimal(P)
    for i in range(200):
        exp = [sum(P[i, g] * FNC_UTILITY[g, p] for g in range(4)) for p in range(4)]
        assert exp[pred[i]] == pytest.approx(max(exp))


def test_paired_bootstrap_identical_systems_has_zero_difference():
    from fncr.metrics import paired_cluster_bootstrap_diff
    rng = np.random.default_rng(1)
    y = rng.integers(0, 4, 300)
    p = rng.integers(0, 4, 300)
    r = paired_cluster_bootstrap_diff(y, p, p, rng.integers(0, 30, 300), n_boot=50)
    assert r["diff"] == 0 and r["ci95"] == [0.0, 0.0] and r["p_one_sided"] == 1.0
