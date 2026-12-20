"""Headline-guided evidence selection for long bodies.

Keeps the lead sentence plus the sentences with the highest content-word overlap with
the headline, in original order, until a word budget is used.  This lets a 512-token
encoder see the parts of a long body most likely to carry the stance, instead of a
blind truncation of the tail (about 38% of test bodies exceed 350 words)."""
from __future__ import annotations

import re

from ..features import STOP, tokens

SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(body: str) -> list[str]:
    return [s.strip() for s in SENT.split(str(body)) if s and s.strip()]


def select_evidence(headline: str, body: str, budget_words: int = 300) -> str:
    sents = split_sentences(body)
    if sum(len(s.split()) for s in sents) <= budget_words or len(sents) <= 1:
        return str(body)
    h = set(tokens(headline)) - STOP
    scored = []
    for i, s in enumerate(sents):
        st = set(tokens(s))
        overlap = len(h & st) / max(1, len(h))
        scored.append((overlap + (1.0 if i == 0 else 0.0), i))
    keep, used = set(), 0
    for _, i in sorted(scored, key=lambda x: (-x[0], x[1])):
        n = len(sents[i].split())
        if used + n > budget_words and keep:
            continue
        keep.add(i)
        used += n
        if used >= budget_words:
            break
    return " ".join(sents[i] for i in sorted(keep))
