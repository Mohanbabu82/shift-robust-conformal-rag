"""Vectorised experiment engine for conformal context filtering.

A `CandidateSet` holds, for one retrieval configuration and depth k, every (query, candidate)
with its cross-encoder score, binary label and token length. All conformal methods produce a
per-test-query quantile Q; the filter keeps candidates with score >= -Q.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.conformal.core import conformal_quantile, effective_sample_size
from src.conformal.weights import DensityRatioModel


@dataclass
class CandidateSet:
    qids: np.ndarray          # (n_q,)
    dataset: np.ndarray
    domain: np.ndarray
    n_rel_total: np.ndarray   # |E*(q)| in the corpus
    cq: np.ndarray            # candidate -> query index
    score: np.ndarray
    label: np.ndarray         # bool
    tokens: np.ndarray
    S_U: np.ndarray           # nan for vacuous queries
    S_X: np.ndarray
    k_q: np.ndarray           # candidates per query
    tok_q: np.ndarray         # total tokens per query
    n_ret_rel: np.ndarray

    @classmethod
    def build(cls, cands: pd.DataFrame, queries: pd.DataFrame, k: int) -> "CandidateSet":
        """cands: qid, docid, rank, ce_score, label, n_tokens ; queries: qid, dataset, domain, n_rel_total."""
        qs = queries.reset_index(drop=True)
        pos = pd.Series(np.arange(len(qs)), index=qs["qid"].values)
        c = cands[cands["rank"] <= k]
        c = c[c["qid"].isin(pos.index)]
        cq = pos.loc[c["qid"]].to_numpy()
        score = c["ce_score"].to_numpy(np.float64); label = c["label"].to_numpy(bool); tok = c["n_tokens"].to_numpy(np.float64)
        n = len(qs)
        big = np.inf
        min_rel = np.full(n, big); np.minimum.at(min_rel, cq[label], score[label])
        max_rel = np.full(n, -big); np.maximum.at(max_rel, cq[label], score[label])
        n_ret_rel = np.bincount(cq[label], minlength=n)
        S_U = np.where(n_ret_rel > 0, -min_rel, np.nan); S_X = np.where(n_ret_rel > 0, -max_rel, np.nan)
        return cls(qids=qs["qid"].to_numpy(), dataset=qs["dataset"].to_numpy(), domain=qs["domain"].to_numpy(),
                   n_rel_total=qs["n_rel_total"].to_numpy(), cq=cq, score=score, label=label, tokens=tok,
                   S_U=S_U, S_X=S_X, k_q=np.bincount(cq, minlength=n), tok_q=np.bincount(cq, weights=tok, minlength=n),
                   n_ret_rel=n_ret_rel)

    def index(self, qids) -> np.ndarray:
        pos = pd.Series(np.arange(len(self.qids)), index=self.qids)
        return pos.loc[list(qids)].to_numpy()

    def S(self, target: str) -> np.ndarray:
        return self.S_U if target == "universal" else self.S_X

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, test_idx: np.ndarray, Q: np.ndarray) -> pd.DataFrame:
        """Per-test-query report for quantiles Q (aligned with test_idx)."""
        n = len(self.qids)
        thr = np.full(n, np.nan); thr[test_idx] = -np.asarray(Q, float)
        m = np.isin(self.cq, test_idx)
        cq = self.cq[m]; keep = self.score[m] >= thr[cq]; lab = self.label[m]
        n_kept = np.bincount(cq, weights=keep, minlength=n)[test_idx]
        kept_rel = np.bincount(cq, weights=keep & lab, minlength=n)[test_idx]
        kept_tok = np.bincount(cq, weights=keep * self.tokens[m], minlength=n)[test_idx]
        nr = self.n_ret_rel[test_idx]; k = self.k_q[test_idx]; tq = self.tok_q[test_idx]
        nonvac = nr > 0
        cov_u = np.where(nonvac, kept_rel == nr, np.nan)
        cov_x = np.where(nonvac, kept_rel > 0, np.nan)
        # sanity: score-space and set-space coverage agree
        su = self.S_U[test_idx]
        chk = np.where(nonvac, su <= np.asarray(Q, float), np.nan)
        assert np.array_equal(np.nan_to_num(chk, nan=-1), np.nan_to_num(cov_u.astype(float), nan=-1)), "coverage mismatch"
        return pd.DataFrame({
            "qidx": test_idx, "dataset": self.dataset[test_idx], "domain": self.domain[test_idx],
            "Q": Q, "keep_all": np.isinf(Q), "vacuous": ~nonvac,
            "cov_universal": cov_u, "cov_existential": cov_x,
            "n_kept": n_kept, "k": k, "context_reduction": 1 - n_kept / np.maximum(k, 1),
            "token_reduction": 1 - kept_tok / np.maximum(tq, 1),
            "evidence_precision": np.where(n_kept > 0, kept_rel / np.maximum(n_kept, 1), np.nan),
            "evidence_recall": np.where(nonvac, kept_rel / np.maximum(nr, 1), np.nan),
            "filter_removed_rel": nr - kept_rel,
            "never_retrieved_rel": self.n_rel_total[test_idx] - nr,
            "end_to_end_hit": kept_rel > 0,
            "kept_tokens": kept_tok,
        })


def summarize(rep: pd.DataFrame, alpha: float, by: Optional[str] = None) -> pd.DataFrame:
    def agg(g):
        cu = g["cov_universal"].dropna(); cx = g["cov_existential"].dropna()
        return pd.Series({
            "n_test": len(g), "n_nonvacuous": len(cu),
            "coverage": cu.mean() if len(cu) else np.nan,
            "coverage_existential": cx.mean() if len(cx) else np.nan,
            "coverage_deviation": (cu.mean() - (1 - alpha)) if len(cu) else np.nan,
            "coverage_gap": max(0.0, (1 - alpha) - cu.mean()) if len(cu) else np.nan,
            "retrieval_miss_rate": g["vacuous"].mean(), "end_to_end_hit": g["end_to_end_hit"].mean(),
            "avg_kept": g["n_kept"].mean(), "context_reduction": g["context_reduction"].mean(),
            "token_reduction": g["token_reduction"].mean(), "avg_kept_tokens": g["kept_tokens"].mean(),
            "evidence_precision": g["evidence_precision"].mean(), "evidence_recall": g["evidence_recall"].mean(),
            "filter_removed_rel": g["filter_removed_rel"].mean(), "never_retrieved_rel": g["never_retrieved_rel"].mean(),
            "keep_all_rate": g["keep_all"].mean(),
        })
    if by is None:
        out = agg(rep).to_frame().T; out.insert(0, "group", "ALL"); return out
    out = rep.groupby(by).apply(agg, include_groups=False).reset_index().rename(columns={by: "group"})
    return out


# ---------------------------------------------------------------------- quantile methods

def q_marginal(S_cal, n_test, alpha):
    S = S_cal[~np.isnan(S_cal)]
    return np.full(n_test, conformal_quantile(S, alpha))


def q_mondrian(S_cal, g_cal, g_test, alpha):
    Q = np.full(len(g_test), np.inf)
    for g in np.unique(g_test):
        m = (g_cal == g) & ~np.isnan(S_cal)
        Q[g_test == g] = conformal_quantile(S_cal[m], alpha)
    return Q


def q_weighted(S_cal, w_cal, w_test, alpha):
    """Vectorised Tibshirani et al. weighted quantile (point mass at +inf for the test point)."""
    keep = ~np.isnan(S_cal)
    S, w = S_cal[keep], w_cal[keep]
    o = np.argsort(S, kind="mergesort"); S, w = S[o], w[o]
    cw = np.cumsum(w); W = cw[-1] if len(cw) else 0.0
    target = (1 - alpha) * (W + np.asarray(w_test, float))
    idx = np.searchsorted(cw, target - 1e-12 * np.maximum(target, 1), side="left")
    Q = np.full(len(w_test), np.inf)
    ok = idx < len(S)
    Q[ok] = S[idx[ok]]
    return Q


def make_dr(kind: str, clip):
    from sklearn.ensemble import HistGradientBoostingClassifier

    class _HGB(DensityRatioModel):
        def fit(self, Xs, Xt, seed=0):
            from sklearn.metrics import roc_auc_score
            from sklearn.model_selection import cross_val_predict
            X = np.vstack([Xs, Xt]); y = np.r_[np.zeros(len(Xs)), np.ones(len(Xt))]
            mk = lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, random_state=seed)
            p = cross_val_predict(mk(), X, y, cv=5, method="predict_proba")[:, 1]
            self.auc_ = float(roc_auc_score(y, p))
            self.clf = mk().fit(X, y); self.prior_ratio = len(Xs) / len(Xt)
            if self.clip_quantile is not None:
                self.clip_value = float(np.quantile(self._raw(Xs), self.clip_quantile))
            return self

    if kind == "logistic":
        return DensityRatioModel(C=1.0, clip_quantile=clip)
    if kind == "logistic_C0.1":
        return DensityRatioModel(C=0.1, clip_quantile=clip)
    if kind == "hgb":
        return _HGB(clip_quantile=clip)
    raise ValueError(kind)


def group_weights(g_cal, X_cal, g_test, X_test, src_X: Dict, tgt_X: Dict, clip=0.99, dr_kind="logistic", seed=0):
    """Within-group density ratios fitted on unlabeled proper-train samples:
    src_X[g] ~ calibration law of group g, tgt_X[g] ~ deployment law of group g.
    Returns (w_cal, w_test, diagnostics). Groups without enough unlabeled data get weight 1 (=Mondrian)."""
    w_cal = np.ones(len(g_cal)); w_test = np.ones(len(g_test)); diag = []
    for g in np.unique(g_test):
        if not (g in src_X and g in tgt_X and len(src_X[g]) >= 10 and len(tgt_X[g]) >= 10):
            continue
        dr = make_dr(dr_kind, clip).fit(src_X[g], tgt_X[g], seed=seed)
        mc, mt = g_cal == g, g_test == g
        if mc.any():
            w_cal[mc] = dr.weights(X_cal[mc])
        w_test[mt] = dr.weights(X_test[mt])
        diag.append({"group": g, "domain_auc": dr.auc_, "ess_cal": effective_sample_size(w_cal[mc]),
                     "n_cal": int(mc.sum()), "w_max_over_mean": float(w_cal[mc].max() / w_cal[mc].mean()) if mc.any() else np.nan})
    return w_cal, w_test, diag


def q_group_weighted(S_cal, g_cal, g_test, w_cal, w_test, alpha, ess_min=0.0):
    """GASW-CF quantiles: weighted CP inside each group; if ESS of the group's non-vacuous calibration
    weights < ess_min, fall back to the unweighted Mondrian quantile (empirical safeguard)."""
    Q = np.full(len(g_test), np.inf); regime = np.empty(len(g_test), object)
    for g in np.unique(g_test):
        mt = g_test == g; mc = (g_cal == g) & ~np.isnan(S_cal)
        if mc.sum() == 0:
            regime[mt] = "no_calibration"; continue
        ess = effective_sample_size(w_cal[mc])
        if ess >= ess_min:
            Q[mt] = q_weighted(S_cal[mc], w_cal[mc], w_test[mt], alpha); regime[mt] = "weighted"
        else:
            Q[mt] = conformal_quantile(S_cal[mc], alpha); regime[mt] = "fallback_mondrian"
    return Q, regime


# ---------------------------------------------------------------------- sampling helpers

def sample_mix(ids_by_ds: Dict[str, np.ndarray], mix: Dict[str, float], rng, n: Optional[int] = None):
    """Largest (or n-sized) sample with the requested dataset proportions, without replacement."""
    feas = min(len(ids_by_ds[d]) / p for d, p in mix.items() if p > 0)
    n = int(min(n, feas)) if n is not None else int(feas)
    out = []
    for d, p in mix.items():
        m = int(round(p * n)); m = min(m, len(ids_by_ds[d]))
        out.append(rng.choice(ids_by_ds[d], m, replace=False))
    return np.concatenate(out) if out else np.array([], int)
