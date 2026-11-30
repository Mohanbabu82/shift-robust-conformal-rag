"""Phase-1 feasibility simulation: does the planned method behave as the theory predicts
when the two domains have (a) partial overlap and (b) near-zero overlap?
Synthetic only — NOT a research result. Real data starts in Phase 2."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.conformal.core import (calibrate_marginal, calibrate_mondrian, nonconformity_universal,
                                weighted_conformal_quantile, effective_sample_size)
from src.conformal.weights import DensityRatioModel


def make_domain(rng, n, mu, dim=8, difficulty=1.5):
    X = rng.normal(0, 1, (n, dim)); X[:, 0] += mu
    S = np.empty(n)
    for i in range(n):
        k = 20; y = np.zeros(k, bool); y[rng.choice(k, rng.integers(1, 4), replace=False)] = True
        s = rng.normal(0, 1, k) + y * (2.0 - difficulty * np.tanh(X[i, 0]))
        S[i] = nonconformity_universal(s, y)
    return X, S


def run(seed=0, alpha=0.1, n_cal=500, n_bio_cal=100, n_test=1000):
    rows = []
    for regime, mu_bio in [("partial_overlap", 1.0), ("near_zero_overlap", 6.0)]:
        rng = np.random.default_rng(seed)
        Xg, Sg = make_domain(rng, n_cal, 0.0)
        Xb_cal, Sb_cal = make_domain(rng, n_bio_cal, mu_bio)
        Xb_unl, _ = make_domain(rng, 500, mu_bio)          # unlabeled deployment queries
        Xg_unl, _ = make_domain(rng, 500, 0.0)
        Xt, St = make_domain(rng, n_test, mu_bio)          # biomedical test
        # marginal (general calibration only)
        q_m = calibrate_marginal(Sg, alpha)
        # mondrian with small labelled biomedical set
        q_g = calibrate_mondrian(np.r_[Sg, Sb_cal], np.r_[["gen"] * n_cal, ["bio"] * n_bio_cal], alpha)["bio"]
        # weighted, zero target labels
        dr = DensityRatioModel(clip_quantile=None).fit(Xg_unl, Xb_unl, seed=seed)
        wc = dr.weights(Xg); wt = dr.weights(Xt)
        q_w = np.array([weighted_conformal_quantile(Sg, wc, float(t), alpha) for t in wt])
        for name, q in [("marginal_general_cal", np.full(n_test, q_m)),
                        ("mondrian_bio_cal_n%d" % n_bio_cal, np.full(n_test, q_g)),
                        ("weighted_zero_target_labels", q_w)]:
            rows.append({"regime": regime, "method": name, "alpha": alpha,
                         "coverage": float(np.mean(St <= q)),
                         "frac_keep_all": float(np.mean(np.isinf(q))),
                         "domain_auc": dr.auc_, "ess_cal": effective_sample_size(wc)})
    return pd.DataFrame(rows)
