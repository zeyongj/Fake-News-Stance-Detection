"""Hand-crafted headline-body features, re-implemented in the spirit of the official
FNC-1 baseline (word overlap, refuting words, polarity, n-gram co-occurrence) plus a
TF-IDF cosine and hedging cues.  This is our own code, not the official baseline code."""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

TOKEN = re.compile(r"[a-z0-9]+")
REFUTING = ["fake", "fraud", "hoax", "false", "deny", "denies", "denied", "not", "despite",
            "nope", "doubt", "doubts", "bogus", "debunk", "pranks", "retract", "retracts", "refute", "refutes"]
HEDGING = ["reportedly", "allegedly", "alleged", "claim", "claims", "claimed", "rumor", "rumors", "rumour",
           "unconfirmed", "according", "purportedly", "apparently", "unverified", "may", "might", "could"]
STOP = set("a an the of to in on for and or is are was were be been by with at from as that this it its "
           "he she they his her their after over into about than then but".split())


def tokens(text: str) -> list[str]:
    return TOKEN.findall(str(text).lower())


def _ngrams(toks, n):
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def _char_grams(text, n):
    t = " ".join(tokens(text))
    return {t[i:i + n] for i in range(len(t) - n + 1)}


@lru_cache(maxsize=4096)
def _body_info(body: str):
    b = tokens(body)
    return (b, set(b), set(tokens(str(body)[:255])),
            {n: _ngrams(b, n) for n in (2, 3, 4)}, {n: _char_grams(body, n) for n in (3, 5, 8)},
            sum(b.count(w) for w in REFUTING), sum(b.count(w) for w in HEDGING),
            sum(1 for w in b if w in REFUTING) % 2)


def pair_features(headline: str, body: str) -> list[float]:
    h = tokens(headline)
    b, bs, early, b_ng, b_cg, n_ref, n_hedge, pol_b = _body_info(str(body))
    hs = set(h)
    hc = hs - STOP
    f = []
    f.append(len(hs & bs) / max(1, len(hs | bs)))                    # Jaccard word overlap
    f.append(len(hc & bs) / max(1, len(hc)))                          # content-word recall
    f.append(len(hc & early) / max(1, len(hc)))                       # recall in the first 255 chars
    for n in (2, 3, 4):
        hg = _ngrams(h, n)
        f.append(len(hg & b_ng[n]) / max(1, len(hg)))
    for n in (3, 5, 8):
        hg = _char_grams(headline, n)
        f.append(len(hg & b_cg[n]) / max(1, len(hg)))
    f += [1.0 if w in hs else 0.0 for w in REFUTING]                  # refuting words in headline
    nb = max(1, len(b))
    f.append(n_ref / nb * 100)            # refuting density in body
    f.append(n_hedge / nb * 100)             # hedging density in body
    f.append(sum(1 for w in h if w in REFUTING) % 2)                  # polarity of headline
    f.append(pol_b)                                                   # polarity of body
    f.append(1.0 if "?" in str(headline) else 0.0)
    f.append(np.log1p(len(h)))
    f.append(np.log1p(len(b)))
    return f


FEATURE_NAMES = (["jaccard", "content_recall", "content_recall_early", "ng2", "ng3", "ng4", "cg3", "cg5", "cg8"]
                 + [f"ref_h_{w}" for w in REFUTING]
                 + ["ref_body_density", "hedge_body_density", "pol_h", "pol_b", "h_question", "log_len_h", "log_len_b"])


class PairFeaturizer:
    """Dense features + a TF-IDF cosine fitted on the training texts only."""

    def __init__(self, max_features: int = 50000):
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_features,
                                     stop_words="english", sublinear_tf=True)

    def fit(self, df):
        texts = list(df["headline"].drop_duplicates()) + list(df.drop_duplicates("body_id")["body"])
        self.tfidf.fit(texts)
        return self

    def _cos(self, df):
        H = self.tfidf.transform(df["headline"])
        ub = df.drop_duplicates("body_id")
        Bu = self.tfidf.transform(ub["body"])
        pos = {b: i for i, b in enumerate(ub["body_id"])}
        B = Bu[[pos[b] for b in df["body_id"]]]
        return np.asarray(H.multiply(B).sum(1)).ravel()

    def transform(self, df) -> np.ndarray:
        dense = np.array([pair_features(h, b) for h, b in zip(df["headline"], df["body"])], dtype=float)
        return np.column_stack([dense, self._cos(df)])

    @property
    def names(self):
        return FEATURE_NAMES + ["tfidf_cosine"]
