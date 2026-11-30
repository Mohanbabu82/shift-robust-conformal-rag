"""Leakage-safe splits.

base split (fixed, master seed): proper_train (unlabelled use only: density ratios, domain
classifiers) vs pool. Per experiment seed, the pool is re-split 50/50 into calibration / test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CONFIG
from src.utils import norm_key, short_hash


def base_split(Q: pd.DataFrame, seed: int) -> pd.DataFrame:
    out = []
    for ds, g in Q.groupby("dataset"):
        rng = np.random.default_rng([seed, int(short_hash(ds, 8), 16)])
        ids = np.array(sorted(g["qid"]))
        ids = ids[rng.permutation(len(ids))]
        n_pt = int(round(CONFIG["proper_train_fraction"] * len(ids)))
        out += [{"qid": q, "dataset": ds, "base": "proper_train"} for q in ids[:n_pt]]
        out += [{"qid": q, "dataset": ds, "base": "pool"} for q in ids[n_pt:]]
    return pd.DataFrame(out)


def seed_splits(base: pd.DataFrame, seeds) -> pd.DataFrame:
    rows = []
    pool = base[base["base"] == "pool"]
    for s in seeds:
        for ds, g in pool.groupby("dataset"):
            ids = np.array(sorted(g["qid"]))
            rng = np.random.default_rng([1000 + s, int(short_hash(ds, 8), 16)])
            ids = ids[rng.permutation(len(ids))]
            h = len(ids) // 2
            rows += [{"seed": s, "qid": q, "dataset": ds, "role": "calibration"} for q in ids[:h]]
            rows += [{"seed": s, "qid": q, "dataset": ds, "role": "test"} for q in ids[h:]]
    return pd.DataFrame(rows)


def check_leakage(Q: pd.DataFrame, base: pd.DataFrame, seeds_df: pd.DataFrame) -> dict:
    pt = set(base.loc[base["base"] == "proper_train", "qid"])
    res = {"proper_train_overlaps_pool": len(pt & set(base.loc[base["base"] == "pool", "qid"]))}
    worst = 0
    for s, g in seeds_df.groupby("seed"):
        cal = set(g.loc[g["role"] == "calibration", "qid"]); te = set(g.loc[g["role"] == "test", "qid"])
        worst = max(worst, len(cal & te), len((cal | te) & pt))
    res["max_cal_test_or_pt_overlap"] = worst
    keys = Q.set_index("qid")["text"].map(norm_key)
    res["duplicate_normalized_queries"] = int(keys.duplicated().sum())
    assert all(v == 0 for v in res.values()), f"leakage detected: {res}"
    return res
