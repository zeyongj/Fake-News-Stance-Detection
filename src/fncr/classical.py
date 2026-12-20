"""Classical (CPU) systems.  Every system returns an (n, 4) probability matrix in the
label order of ``fncr.LABELS``, so all decision rules and metrics apply uniformly."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import LABEL2ID
from .features import PairFeaturizer

UNREL = LABEL2ID["unrelated"]


def _full_proba(model, X, n_classes=4):
    p = np.zeros((X.shape[0], n_classes))
    p[:, model.classes_] = model.predict_proba(X)
    return p


class Bow2021Fixed:
    """The 2021 baseline (TF-IDF of 'headline [SEP] body', 1-2 grams, English stop words)
    with the prediction bug fixed: one multinomial model on integer labels, argmax of
    predict_proba.  Isolates the effect of the bug, nothing else changes."""

    name = "bow_2021_fixed"

    def fit(self, df, seed=0):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=2, max_features=200000)
        X = self.vec.fit_transform(df["headline"] + " [SEP] " + df["body"])
        self.m = LogisticRegression(max_iter=2000, random_state=seed).fit(X, df["label"])
        return self

    def predict_proba(self, df):
        return _full_proba(self.m, self.vec.transform(df["headline"] + " [SEP] " + df["body"]))


class FeatureGBDT:
    """Official-baseline-style: hand-crafted pair features + gradient boosted trees."""

    name = "feat_gbdt"

    def __init__(self, class_weight=None):
        self.class_weight = class_weight

    def fit(self, df, seed=0, feats=None):
        self.fz = PairFeaturizer().fit(df)
        X = self.fz.transform(df) if feats is None else feats
        self.m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, random_state=seed,
                                                class_weight=self.class_weight).fit(X, df["label"])
        return self

    def predict_proba(self, df, feats=None):
        X = self.fz.transform(df) if feats is None else feats
        return _full_proba(self.m, X)


class PairTfidfLR:
    """Separate TF-IDF blocks for headline and body plus scaled dense pair features,
    multinomial logistic regression (optionally class-balanced)."""

    name = "pair_tfidf_lr"

    def __init__(self, class_weight="balanced", C=1.0):
        self.class_weight, self.C = class_weight, C

    def _X(self, df, dense):
        H = self.fz.tfidf.transform(df["headline"])
        B = self.fz.tfidf.transform(df["body"])
        return sp.hstack([H, B, sp.csr_matrix(self.sc.transform(dense))]).tocsr()

    def fit(self, df, seed=0, dense=None):
        self.fz = PairFeaturizer().fit(df)
        dense = self.fz.transform(df) if dense is None else dense
        self.sc = StandardScaler().fit(dense)
        self.m = LogisticRegression(max_iter=3000, C=self.C, class_weight=self.class_weight,
                                    random_state=seed).fit(self._X(df, dense), df["label"])
        return self

    def predict_proba(self, df, dense=None):
        dense = self.fz.transform(df) if dense is None else dense
        return _full_proba(self.m, self._X(df, dense))


class TwoStage:
    """Stage 1: related vs unrelated (GBDT on pair features).  Stage 2: agree / disagree /
    discuss on related pairs only (class-balanced pair TF-IDF LR).
    P(unrelated) = 1 - r, P(k) = r * q_k."""

    name = "two_stage"

    def fit(self, df, seed=0, dense=None):
        self.fz = PairFeaturizer().fit(df)
        dense = self.fz.transform(df) if dense is None else dense
        y_rel = (df["label"] != UNREL).astype(int)
        self.s1 = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, random_state=seed).fit(dense, y_rel)
        rel = (df["label"] != UNREL).to_numpy()
        self.s2 = PairTfidfLR(class_weight="balanced")
        self.s2.fz = self.fz
        self.s2.sc = StandardScaler().fit(dense[rel])
        sub = df[rel]
        self.s2.m = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed).fit(
            self.s2._X(sub, dense[rel]), sub["label"])
        return self

    def predict_proba(self, df, dense=None):
        dense = self.fz.transform(df) if dense is None else dense
        r = self.s1.predict_proba(dense)[:, 1]
        q = _full_proba(self.s2.m, self.s2._X(df, dense))
        q[:, UNREL] = 0
        q = q / q.sum(1, keepdims=True)
        p = q * r[:, None]
        p[:, UNREL] = 1 - r
        return p
