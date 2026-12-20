"""fncr: a rigorous re-evaluation toolkit for FNC-1 headline-body stance detection."""

LABELS = ["agree", "disagree", "discuss", "unrelated"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
RELATED = ["agree", "disagree", "discuss"]

__version__ = "0.1.0"
