"""Density-ratio estimation, diagnostics and the GASW-CF procedure."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Hashable, Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from .core import conformal_quantile, effective_sample_size, weighted_conformal_quantile


@dataclass
class DensityRatioModel:
    """w(x) = dP_test/dP_cal (x) estimated by a probabilistic domain classifier.

    Must be fit on a split DISJOINT from the calibration/test queries used for evaluation
    (or on unlabeled features only), never on test labels.
    """
    C: float = 1.0
    clip_quantile: Optional[float] = None
    eps: float = 1e-6
    clf: LogisticRegression = field(default=None, init=False)
    prior_ratio: float = field(default=1.0, init=False)
    clip_value: float = field(default=np.inf, init=False)
    auc_: float = field(default=float("nan"), init=False)

    def fit(self, X_source: np.ndarray, X_target: np.ndarray, seed: int = 0) -> "DensityRatioModel":
        X = np.vstack([X_source, X_target])
        y = np.r_[np.zeros(len(X_source)), np.ones(len(X_target))]
        self.clf = LogisticRegression(C=self.C, max_iter=2000, random_state=seed)
        # out-of-fold AUC as an overlap diagnostic (AUC ~ 1 => no support overlap)
        try:
            p_oof = cross_val_predict(LogisticRegression(C=self.C, max_iter=2000, random_state=seed),
                                      X, y, cv=5, method="predict_proba")[:, 1]
            self.auc_ = float(roc_auc_score(y, p_oof))
        except ValueError:
            self.auc_ = float("nan")
        self.clf.fit(X, y)
        self.prior_ratio = len(X_source) / len(X_target)
        if self.clip_quantile is not None:
            self.clip_value = float(np.quantile(self._raw(X_source), self.clip_quantile))
        return self

    def _raw(self, X: np.ndarray) -> np.ndarray:
        p = np.clip(self.clf.predict_proba(X)[:, 1], self.eps, 1 - self.eps)
        return self.prior_ratio * p / (1 - p)

    def weights(self, X: np.ndarray) -> np.ndarray:
        return np.minimum(self._raw(X), self.clip_value)


def weight_diagnostics(cal_w: np.ndarray, test_w: float) -> dict:
    tot = cal_w.sum() + test_w
    return {
        "ess": effective_sample_size(cal_w),
        "p_max": float(max(cal_w.max(initial=0), test_w) / tot) if tot > 0 else float("nan"),
        "p_test": float(test_w / tot) if tot > 0 else float("nan"),
    }


def weighted_thresholds(cal_S: np.ndarray, cal_w: np.ndarray, test_w: np.ndarray, alpha: float):
    """Per-test-query weighted quantiles plus diagnostics."""
    keep = ~np.isnan(cal_S)
    S, W = cal_S[keep], cal_w[keep]
    Q = np.array([weighted_conformal_quantile(S, W, float(tw), alpha) for tw in test_w])
    ess = effective_sample_size(W)
    return Q, ess


@dataclass
class GASWCF:
    """Group-Aware Shift-Weighted Conformal Filtering.

    Guaranteed core (true within-group ratios, no fallback): group-conditional coverage under
    within-group covariate shift. Estimated weights and the ESS fallback are empirical safeguards.
    """
    alpha: float
    ess_min: float = 20.0
    clip_quantile: Optional[float] = 0.99
    use_weights: bool = True
    seed: int = 0
    models_: Dict[Hashable, DensityRatioModel] = field(default_factory=dict, init=False)
    cal_: Dict[Hashable, tuple] = field(default_factory=dict, init=False)
    mondrian_q_: Dict[Hashable, float] = field(default_factory=dict, init=False)

    def fit(self, cal_S, cal_groups, cal_X, unlabeled_target_X=None, unlabeled_target_groups=None):
        """cal_*: calibration queries (labels used only via cal_S).
        unlabeled_target_*: deployment-distribution queries WITHOUT labels, disjoint from test set."""
        cal_S = np.asarray(cal_S, float); G = np.asarray(cal_groups, object); cal_X = np.asarray(cal_X, float)
        nonvac = ~np.isnan(cal_S)
        for g in np.unique(G):
            m = (G == g) & nonvac
            self.cal_[g] = (cal_S[m], cal_X[m])
            self.mondrian_q_[g] = conformal_quantile(cal_S[m], self.alpha)
            if self.use_weights and unlabeled_target_X is not None:
                tg = np.asarray(unlabeled_target_groups, object) == g
                if tg.sum() >= 10 and m.sum() >= 10:
                    self.models_[g] = DensityRatioModel(clip_quantile=self.clip_quantile).fit(
                        cal_X[m], np.asarray(unlabeled_target_X, float)[tg], seed=self.seed)
        return self

    def quantiles(self, test_groups, test_X):
        test_groups = np.asarray(test_groups, object); test_X = np.asarray(test_X, float)
        Q = np.full(len(test_groups), np.inf); regime = np.empty(len(test_groups), object)
        ess_out = np.full(len(test_groups), np.nan)
        for g in np.unique(test_groups):
            idx = np.where(test_groups == g)[0]
            if g not in self.cal_:
                regime[idx] = "no_calibration_keep_all"; continue
            S, Xc = self.cal_[g]
            if g in self.models_:
                wc = self.models_[g].weights(Xc); wt = self.models_[g].weights(test_X[idx])
                ess = effective_sample_size(wc); ess_out[idx] = ess
                if ess >= self.ess_min:
                    Q[idx] = [weighted_conformal_quantile(S, wc, float(t), self.alpha) for t in wt]
                    regime[idx] = "weighted"; continue
                regime[idx] = "fallback_mondrian"
            else:
                regime[idx] = "mondrian"
            Q[idx] = self.mondrian_q_[g]
        return Q, regime, ess_out
