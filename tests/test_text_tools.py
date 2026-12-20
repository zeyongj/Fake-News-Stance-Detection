import pandas as pd

from fncr.contrast import build_contrast, negate
from fncr.neural.selection import select_evidence


def test_negate_inserts_not_after_first_auxiliary():
    assert negate("Apple will release a gold watch") == "Apple will not release a gold watch"
    assert negate("Man has not died") is None          # already negated
    assert negate("Spider burrows under skin") is None  # no auxiliary


def test_contrast_maps_labels():
    df = pd.DataFrame({"headline": ["X is dead", "Y was seen", "Z will run", "W is here"],
                       "body": ["b"] * 4, "body_id": [1, 2, 3, 4],
                       "stance": ["agree", "disagree", "discuss", "unrelated"], "label": [0, 1, 2, 3]})
    cs = build_contrast(df)
    assert list(cs["stance"]) == ["disagree", "agree", "discuss"]
    assert list(cs["headline"]) == ["X is not dead", "Y was not seen", "Z will not run"]


def test_evidence_selection_keeps_lead_and_relevant_sentence():
    body = "Lead sentence here. " + " ".join(f"Filler sentence number {i} about nothing." for i in range(80)) + \
           " The mayor denied the bridge collapse."
    out = select_evidence("Mayor confirms bridge collapse", body, budget_words=20)
    assert out.startswith("Lead sentence here.")
    assert "denied the bridge collapse" in out
    assert len(out.split()) <= 25
