"""Unit + statistical tests for the conformal core. Run: python -m pytest -q tests/"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.conformal.core import (calibrate_mondrian, conformal_quantile, covered, effective_sample_size,
                                nonconformity_existential, nonconformity_universal, query_report,
                                threshold_from_quantile, weighted_conformal_quantile, calibrate_marginal)
from src.conformal.weights import GASWCF, DensityRatioModel

# ---------------------------------------------------------------- nonconformity

def test_nonconformity_definitions():
    s = [3.0, 1.0, -2.0, 0.5]; y = [1, 0, 1, 0]
    assert nonconformity_universal(s, y) == 2.0      # -min(3,-2)
    assert nonconformity_existential(s, y) == -3.0   # -max(3,-2)
    assert math.isnan(nonconformity_universal(s, [0, 0, 0, 0]))
    with pytest.raises(ValueError):
        nonconformity_universal([1.0], [1, 0])


def test_score_threshold_equivalence():
    """covered(t) <=> S <= -t, for both targets, on random instances."""
    rng = np.random.default_rng(0)
    for _ in range(2000):
        k = rng.integers(1, 15); s = rng.normal(size=k); y = rng.random(k) < 0.3
        if not y.any():
            continue
        t = rng.normal()
        assert covered(s, y, t, "universal") == (nonconformity_universal(s, y) <= -t)
        assert covered(s, y, t, "existential") == (nonconformity_existential(s, y) <= -t)

# ---------------------------------------------------------------- quantiles

def test_quantile_order_statistic():
    s = np.arange(1, 10, dtype=float)  # n=9
    assert conformal_quantile(s, 0.1) == 9.0   # ceil(10*0.9)=9 -> 9th smallest (float-safe)
    assert conformal_quantile(s, 0.2) == 8.0   # ceil(8)=8
    assert conformal_quantile(s, 0.5) == 5.0   # ceil(5)=5
    assert conformal_quantile(np.arange(5.0), 0.1) == math.inf  # ceil(5.4)=6 > 5
    assert conformal_quantile([], 0.1) == math.inf
    with pytest.raises(ValueError):
        conformal_quantile([1.0, np.nan], 0.1)
    with pytest.raises(ValueError):
        conformal_quantile([1.0], 1.5)


def test_weighted_equals_unweighted_with_unit_weights():
    rng = np.random.default_rng(1)
    for n in [5, 19, 50, 333]:
        s = rng.normal(size=n)
        for a in [0.05, 0.1, 0.15, 0.2]:
            assert weighted_conformal_quantile(s, np.ones(n), 1.0, a) == conformal_quantile(s, a)


def test_weighted_quantile_ties_and_inf():
    s = np.array([1.0, 1.0, 2.0]); w = np.ones(3)
    assert weighted_conformal_quantile(s, w, 1.0, 0.5) == 1.0  # cum 1/4,2/4 -> 1.0
    assert weighted_conformal_quantile(s, w, 100.0, 0.1) == math.inf  # test mass dominates
    with pytest.raises(ValueError):
        weighted_conformal_quantile(s, -w, 1.0, 0.1)


def test_ess():
    assert effective_sample_size(np.ones(50)) == pytest.approx(50)
    assert effective_sample_size(np.r_[1.0, np.zeros(49)]) == pytest.approx(1)
    assert effective_sample_size([]) == 0.0

# ---------------------------------------------------------------- statistical validity

def _simulate_queries(rng, n, shift=0.0):
    """Synthetic queries: covariate x ~ N(shift,1); scores of relevant docs depend on x."""
    x = rng.normal(shift, 1.0, size=n)
    S = []
    for xi in x:
        k = 20; y = np.zeros(k, bool); y[rng.choice(k, rng.integers(1, 4), replace=False)] = True
        s = rng.normal(0, 1, k) + y * (2.0 - 1.5 * xi)   # harder queries for large x
        S.append(nonconformity_universal(s, y))
    return x, np.array(S)


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2])
def test_marginal_coverage_exchangeable(alpha):
    rng = np.random.default_rng(42); hits = []; n = 200
    for _ in range(600):
        _, S = _simulate_queries(rng, n + 1)
        hits.append(S[-1] <= calibrate_marginal(S[:-1], alpha))
    cov = np.mean(hits); upper = 1 - alpha + 1 / (n + 1)
    se = math.sqrt(alpha * (1 - alpha) / 600)
    assert cov >= 1 - alpha - 3 * se and cov <= upper + 3 * se


def test_marginal_undercovers_and_weighted_repairs_under_covariate_shift():
    """Known density ratio N(1,1)/N(0,1) = exp(x - 0.5)."""
    rng = np.random.default_rng(7); alpha = 0.1; n = 400
    h_m, h_w = [], []
    for _ in range(500):
        xc, Sc = _simulate_queries(rng, n, 0.0); xt, St = _simulate_queries(rng, 1, 1.0)
        h_m.append(St[0] <= calibrate_marginal(Sc, alpha))
        w = np.exp(xc - 0.5); wt = float(np.exp(xt[0] - 0.5))
        h_w.append(St[0] <= weighted_conformal_quantile(Sc, w, wt, alpha))
    se = math.sqrt(0.09 / 500)
    assert np.mean(h_m) < 1 - alpha - 3 * se          # marginal fails under shift
    assert np.mean(h_w) >= 1 - alpha - 3 * se         # weighted restores coverage


def test_mondrian_group_coverage():
    rng = np.random.default_rng(3); alpha = 0.1; hits = {0: [], 1: []}
    for _ in range(400):
        x0, S0 = _simulate_queries(rng, 150, 0.0); x1, S1 = _simulate_queries(rng, 150, 1.5)
        S = np.r_[S0, S1]; G = np.r_[np.zeros(150), np.ones(150)]
        q = calibrate_mondrian(S, G, alpha)
        _, t0 = _simulate_queries(rng, 1, 0.0); _, t1 = _simulate_queries(rng, 1, 1.5)
        hits[0].append(t0[0] <= q[0.0]); hits[1].append(t1[0] <= q[1.0])
    se = math.sqrt(0.09 / 400)
    for g in (0, 1):
        assert np.mean(hits[g]) >= 1 - alpha - 3 * se


def test_mondrian_small_group_keep_all():
    q = calibrate_mondrian([1.0, 2.0, 3.0, 4.0], ["a", "a", "b", "b"], 0.1)
    assert q["a"] == math.inf and q["b"] == math.inf
    assert threshold_from_quantile(math.inf) == -math.inf

# ---------------------------------------------------------------- filtering / accounting

def test_query_report_accounting():
    s = [2.0, 0.5, -1.0, 1.5]; y = [1, 0, 1, 0]
    r = query_report(s, y, threshold=0.0, n_total_relevant=3, token_lengths=[10, 10, 10, 10])
    assert r["n_kept"] == 3 and r["n_filter_removed_relevant"] == 1
    assert r["n_never_retrieved_relevant"] == 1
    assert r["covered_universal"] is False and r["covered_existential"] is True
    assert r["context_reduction"] == pytest.approx(0.25) and r["token_reduction"] == pytest.approx(0.25)
    assert query_report(s, [0, 0, 0, 0], 0.0)["covered_universal"] is None
    with pytest.raises(ValueError):
        query_report(s, y, 0.0, n_total_relevant=1)

# ---------------------------------------------------------------- leakage guards

def test_calibrators_do_not_accept_test_labels():
    import inspect
    for fn in (calibrate_marginal, calibrate_mondrian, weighted_conformal_quantile):
        params = set(inspect.signature(fn).parameters)
        assert not any("test_label" in p or "test_S" in p for p in params)
    params = set(inspect.signature(GASWCF.quantiles).parameters)
    assert params == {"self", "test_groups", "test_X"}   # covariates + groups only


def test_gaswcf_runs_and_regimes():
    rng = np.random.default_rng(5)
    xc, Sc = _simulate_queries(rng, 300, 0.0); Xc = xc[:, None]
    G = np.where(rng.random(300) < 0.5, "gen", "bio")
    xu, _ = _simulate_queries(rng, 200, 0.5); Gu = np.where(rng.random(200) < 0.5, "gen", "bio")
    m = GASWCF(alpha=0.1, ess_min=20).fit(Sc, G, Xc, xu[:, None], Gu)
    Q, regime, ess = m.quantiles(np.array(["gen", "bio", "new"]), np.array([[0.1], [0.9], [0.0]]))
    assert regime[2] == "no_calibration_keep_all" and Q[2] == math.inf
    assert set(regime[:2]) <= {"weighted", "fallback_mondrian", "mondrian"}


def test_density_ratio_recovers_known_ratio():
    rng = np.random.default_rng(11)
    Xs = rng.normal(0, 1, (4000, 1)); Xt = rng.normal(1, 1, (4000, 1))
    dr = DensityRatioModel(C=10.0).fit(Xs, Xt)
    grid = np.linspace(-1, 2, 7)[:, None]
    est = dr.weights(grid); true = np.exp(grid[:, 0] - 0.5)
    assert np.allclose(np.log(est), np.log(true), atol=0.25)
    assert 0.6 < dr.auc_ < 0.85   # partial overlap
