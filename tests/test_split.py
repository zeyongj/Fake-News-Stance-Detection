import numpy as np
import pandas as pd

from fncr.data import grouped_split, leakage_report, row_random_split


def toy(n_bodies=50, per=20):
    rows = [{"body_id": b, "headline": f"h{b}_{j}", "body": f"b{b}"} for b in range(n_bodies) for j in range(per)]
    return pd.DataFrame(rows)


def test_grouped_split_has_no_body_overlap():
    df = toy()
    for seed in range(5):
        s = grouped_split(df, seed=seed)
        assert leakage_report(df, s)["dev_rows_body_seen_in_train"] == 0.0
        assert len(np.intersect1d(s.train_idx, s.dev_idx)) == 0
        assert len(s.train_idx) + len(s.dev_idx) == len(df)


def test_row_split_leaks():
    df = toy()
    assert leakage_report(df, row_random_split(df))["dev_rows_body_seen_in_train"] > 0.9
