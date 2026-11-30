"""Core conformal routines for query-level evidence filtering.

Conventions
-----------
* Relevance scores s(q, d): higher = more relevant.
* Nonconformity S(q): lower = easier. A query is covered by threshold t iff S(q) <= -t.
* Quantiles return +inf when the calibration set is too small (keep-all filter).
* Calibration routines take ONLY calibration data; test labels never enter them.
"""
from __future__ import annotations

import math
from typing import Dict, Hashable, Iterable, Optional, Sequence

import numpy as np

# ------------------------------------------------------------------ nonconformity

def nonconformity_universal(scores: Sequence[float], labels: Sequence[int]) -> float:
    """S_U(q) = -min_{d in E(q)} s(q,d). Returns nan when E(q) is empty (vacuous query)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    if s.shape != y.shape:
        raise ValueError("scores and labels must have the same shape")
    if not y.any():
        return float("nan")
    return float(-s[y].min())


def nonconformity_existential(scores: Sequence[float], labels: Sequence[int]) -> float:
    """S_X(q) = -max_{d in E(q)} s(q,d). Returns nan when E(q) is empty."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    if s.shape != y.shape:
        raise ValueError("scores and labels must have the same shape")
    if not y.any():
        return float("nan")
    return float(-s[y].max())


NONCONFORMITY = {"universal": nonconformity_universal, "existential": nonconformity_existential}

# ------------------------------------------------------------------ quantiles

def conformal_quantile(cal_scores: Sequence[float], alpha: float) -> float:
    """Split-conformal quantile: k = ceil((n+1)(1-alpha))-th smallest score, +inf if k > n.

    NaN (vacuous) scores must be removed by the caller; we raise to make this explicit.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0,1)")
    s = np.asarray(cal_scores, dtype=float)
    if np.isnan(s).any():
        raise ValueError("calibration scores contain NaN; drop vacuous queries first")
    n = s.size
    k = math.ceil((n + 1) * (1.0 - alpha) - 1e-9)  # tolerance guards float error, e.g. 10*0.9
    if n == 0 or k > n:
        return float("inf")
    return float(np.partition(s, k - 1)[k - 1])


def weighted_conformal_quantile(cal_scores: Sequence[float], cal_weights: Sequence[float],
                                test_weight: float, alpha: float) -> float:
    """Tibshirani et al. (2019) weighted quantile with a point mass at +inf for the test point.

    Q = inf{ s : sum_{i: S_i <= s} p_i >= 1 - alpha },  p_i = w_i / (sum w + w_test).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0,1)")
    s = np.asarray(cal_scores, dtype=float)
    w = np.asarray(cal_weights, dtype=float)
    if s.shape != w.shape:
        raise ValueError("scores and weights must align")
    if np.isnan(s).any() or np.isnan(w).any():
        raise ValueError("NaN in scores or weights")
    if (w < 0).any() or test_weight < 0:
        raise ValueError("weights must be non-negative")
    total = w.sum() + test_weight
    if s.size == 0 or total <= 0:
        return float("inf")
    order = np.argsort(s, kind="mergesort")
    cum = np.cumsum(w[order]) / total
    idx = np.searchsorted(cum, 1.0 - alpha - 1e-12, side="left")
    if idx >= s.size:
        return float("inf")
    return float(s[order][idx])


def effective_sample_size(weights: Sequence[float]) -> float:
    w = np.asarray(weights, dtype=float)
    if w.size == 0 or w.sum() <= 0:
        return 0.0
    return float(w.sum() ** 2 / np.square(w).sum())

# ------------------------------------------------------------------ calibrators

def calibrate_marginal(cal_S: Sequence[float], alpha: float) -> float:
    S = np.asarray(cal_S, dtype=float)
    return conformal_quantile(S[~np.isnan(S)], alpha)


def calibrate_mondrian(cal_S: Sequence[float], cal_groups: Sequence[Hashable], alpha: float) -> Dict[Hashable, float]:
    """Per-group quantiles. Groups must be label-free functions of the query."""
    S = np.asarray(cal_S, dtype=float)
    G = np.asarray(cal_groups, dtype=object)
    if S.shape[0] != G.shape[0]:
        raise ValueError("scores and groups must align")
    keep = ~np.isnan(S)
    out = {}
    for g in np.unique(G):
        m = keep & (G == g)
        out[g] = conformal_quantile(S[m], alpha)
    return out


def threshold_from_quantile(q: float) -> float:
    """Filter keeps d iff s(q,d) >= -Q.  Q=+inf -> threshold -inf (keep all)."""
    return -q

# ------------------------------------------------------------------ filtering & coverage

def filter_mask(scores: Sequence[float], threshold: float) -> np.ndarray:
    return np.asarray(scores, dtype=float) >= threshold


def covered(scores: Sequence[float], labels: Sequence[int], threshold: float, target: str = "universal") -> Optional[bool]:
    """Coverage indicator for one query; None for vacuous queries (no retrieved evidence)."""
    y = np.asarray(labels, dtype=bool)
    if not y.any():
        return None
    keep = filter_mask(scores, threshold)
    if target == "universal":
        return bool(keep[y].all())
    if target == "existential":
        return bool(keep[y].any())
    raise ValueError(target)


def query_report(scores, labels, threshold, n_total_relevant: Optional[int] = None,
                 token_lengths: Optional[Sequence[int]] = None) -> dict:
    """Per-query evidence accounting separating filter loss from retrieval loss."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    keep = filter_mask(s, threshold)
    n_ret_rel = int(y.sum())
    rep = {
        "k": int(s.size),
        "n_kept": int(keep.sum()),
        "n_retrieved_relevant": n_ret_rel,
        "n_kept_relevant": int((keep & y).sum()),
        "n_filter_removed_relevant": int((~keep & y).sum()),
        "vacuous": n_ret_rel == 0,
        "covered_universal": covered(s, y, threshold, "universal"),
        "covered_existential": covered(s, y, threshold, "existential"),
        "context_reduction": 1.0 - keep.mean() if s.size else 0.0,
        "evidence_precision": float((keep & y).sum() / keep.sum()) if keep.sum() else float("nan"),
        "evidence_recall": float((keep & y).sum() / n_ret_rel) if n_ret_rel else float("nan"),
    }
    if n_total_relevant is not None:
        if n_total_relevant < n_ret_rel:
            raise ValueError("total relevant cannot be smaller than retrieved relevant")
        rep["n_never_retrieved_relevant"] = int(n_total_relevant - n_ret_rel)
        rep["end_to_end_hit"] = bool((keep & y).any())
    if token_lengths is not None:
        t = np.asarray(token_lengths, dtype=float)
        rep["token_reduction"] = 1.0 - t[keep].sum() / t.sum() if t.sum() else 0.0
    return rep


def empirical_coverage(indicators: Iterable[Optional[bool]]) -> float:
    vals = [v for v in indicators if v is not None]
    return float(np.mean(vals)) if vals else float("nan")
