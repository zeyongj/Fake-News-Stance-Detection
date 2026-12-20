"""Helpers of the GPU scripts.  Skipped where torch is not installed (the CPU-only CI)."""
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from fncr import LABEL2ID  # noqa: E402
from fncr.llm.open_llm_zero_shot import letter_ids  # noqa: E402
from fncr.neural.train_encoder import augment_with_negation  # noqa: E402
from fncr.neural.zero_shot_nli import nli_columns  # noqa: E402


def _df():
    rows = [("Police confirm the mayor resigned", "agree"), ("Police confirm the mayor resigned", "disagree"),
            ("Scientists say the comet is visible", "discuss"), ("A cat won the lottery", "unrelated")]
    return pd.DataFrame({"headline": [h for h, _ in rows], "body": ["b"] * 4, "body_id": [1, 1, 2, 3],
                         "stance": [s for _, s in rows], "label": [LABEL2ID[s] for _, s in rows]})


def test_augment_flips_agree_disagree_and_leaves_unrelated():
    df = _df()
    out = augment_with_negation(df, prob=1.0, seed=0)
    assert len(out) > len(df) and out.iloc[: len(df)].equals(df)
    new = out.iloc[len(df):]
    assert "unrelated" not in set(new["stance"])
    for _, r in new.iterrows():
        assert r["label"] == LABEL2ID[r["stance"]]
        assert r["headline"] not in set(df["headline"])
    assert augment_with_negation(df, prob=0.0, seed=0).equals(df)


def test_nli_columns_maps_by_name_and_by_order():
    assert nli_columns({0: "contradiction", 1: "entailment", 2: "neutral"}) == [1, 0, 2]
    assert nli_columns({0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"}) == [0, 2, 1]
    assert nli_columns({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}, "entailment,neutral,contradiction") == [0, 2, 1]
    with pytest.raises(ValueError):
        nli_columns({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})


class _Tok:
    vocab = {"A": 1, "B": 2, "C": 3, "D": 4, " A": 11, " B": 12, " C": 13, " D": 14}

    def encode(self, text, add_special_tokens=False):
        return [self.vocab[text]]


def test_letter_ids_take_bare_and_spaced_tokens():
    assert letter_ids(_Tok()) == [[1, 11], [2, 12], [3, 13], [4, 14]]
