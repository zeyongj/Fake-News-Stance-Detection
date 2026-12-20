"""Rule-based negation contrast set (a diagnostic, not a gold benchmark).

For related test pairs we insert "not" after the first auxiliary verb of the headline
and map the label agree <-> disagree (discuss stays discuss).  The rewrite is automatic
and therefore noisy: some negated headlines are ungrammatical or flip meaning in ways
the mapped label does not capture.  Use it to measure *sensitivity* (does the prediction
move at all?) and only treat label accuracy as indicative until a human-validated sample
exists (see paper/draft.md, Limitations)."""
from __future__ import annotations

import re

import pandas as pd

AUX = r"\b(is|are|was|were|will|has|have|had|can|could|would|should|does|did|do|may|might|must)\b"
SKIP = re.compile(r"\b(not|no|never|n't|nothing|none)\b|n't", re.I)
FLIP = {"agree": "disagree", "disagree": "agree", "discuss": "discuss"}


def negate(headline: str):
    if SKIP.search(headline):
        return None
    m = re.search(AUX, headline, flags=re.I)
    if not m:
        return None
    return headline[: m.end()] + " not" + headline[m.end():]


def build_contrast(df: pd.DataFrame) -> pd.DataFrame:
    rel = df[df["stance"] != "unrelated"].copy()
    rel["orig_index"] = rel.index
    rel["headline_neg"] = rel["headline"].map(negate)
    out = rel[rel["headline_neg"].notna()].copy()
    out["headline_orig"] = out["headline"]
    out["headline"] = out["headline_neg"]
    out["stance_orig"] = out["stance"]
    out["stance"] = out["stance"].map(FLIP)
    from . import LABEL2ID
    out["label"] = out["stance"].map(LABEL2ID)
    return out.drop(columns=["headline_neg"]).reset_index(drop=True)
