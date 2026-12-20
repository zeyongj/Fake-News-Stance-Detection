"""Loading FNC-1 and building leak-free splits.

The single most important rule in this repository: a development split must be
grouped by article body (``Body ID``).  FNC-1 pairs each body with ~30 headlines,
so a row-random split puts the same body in train and dev for ~99.8% of dev rows
(see ``scripts/run_classical.py --experiment leakage``).
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import LABEL2ID

FNC_REPO = "https://github.com/FakeNewsChallenge/fnc-1.git"


def ensure_data(data_dir: str = "data/fnc-1") -> str:
    """Clone the public FNC-1 data repository if it is not there yet."""
    if not os.path.exists(os.path.join(data_dir, "train_stances.csv")):
        os.makedirs(os.path.dirname(data_dir) or ".", exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", FNC_REPO, data_dir], check=True)
    return data_dir


def _merge(stances: pd.DataFrame, bodies: pd.DataFrame) -> pd.DataFrame:
    df = stances.merge(bodies, on="Body ID", how="left", validate="m:1")
    assert df["articleBody"].notna().all(), "every stance row must have a body"
    df = df.rename(columns={"Headline": "headline", "articleBody": "body", "Stance": "stance", "Body ID": "body_id"})
    df["label"] = df["stance"].map(LABEL2ID).astype(int)
    return df.reset_index(drop=True)


def load_fnc(data_dir: str = "data/fnc-1") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) frames with columns headline, body, body_id, stance, label.

    ``test`` is the official competition test set (25,413 pairs) in its original row
    order, which is what the official scorer expects.
    """
    ensure_data(data_dir)
    rd = lambda f: pd.read_csv(os.path.join(data_dir, f), encoding="utf-8")
    train = _merge(rd("train_stances.csv"), rd("train_bodies.csv"))
    test = _merge(rd("competition_test_stances.csv"), rd("competition_test_bodies.csv"))
    return train, test


@dataclass
class Split:
    train_idx: np.ndarray
    dev_idx: np.ndarray


def grouped_split(df: pd.DataFrame, dev_frac: float = 0.2, seed: int = 0) -> Split:
    """Hold out a random ``dev_frac`` of *bodies*; all their pairs go to dev."""
    rng = np.random.default_rng(seed)
    bodies = np.array(sorted(df["body_id"].unique()))
    rng.shuffle(bodies)
    dev_bodies = set(bodies[: int(round(len(bodies) * dev_frac))])
    is_dev = df["body_id"].isin(dev_bodies).to_numpy()
    return Split(np.flatnonzero(~is_dev), np.flatnonzero(is_dev))


def row_random_split(df: pd.DataFrame, dev_frac: float = 0.2, seed: int = 0) -> Split:
    """The 2021 split (row-random).  Kept only to measure how much it leaks."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_dev = int(round(len(df) * dev_frac))
    return Split(np.sort(idx[n_dev:]), np.sort(idx[:n_dev]))


def leakage_report(df: pd.DataFrame, split: Split) -> dict:
    tr, dv = df.iloc[split.train_idx], df.iloc[split.dev_idx]
    return {
        "dev_rows": int(len(dv)),
        "dev_rows_body_seen_in_train": float(dv["body_id"].isin(set(tr["body_id"])).mean()),
        "dev_rows_headline_seen_in_train": float(dv["headline"].isin(set(tr["headline"])).mean()),
    }
