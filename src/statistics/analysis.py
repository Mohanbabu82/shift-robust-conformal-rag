"""Seed-level aggregation, bootstrap CIs, paired tests with Holm correction."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

KEYS = ["experiment", "method", "retrieval", "target", "alpha", "group"]
METRICS = ["coverage", "coverage_existential", "coverage_gap", "coverage_deviation", "context_reduction",
           "token_reduction", "avg_kept", "evidence_precision", "evidence_recall", "keep_all_rate",
           "retrieval_miss_rate", "end_to_end_hit", "filter_removed_rel", "never_retrieved_rel"]


def bootstrap_ci(x, n_boot=2000, seed=0, level=0.95):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, (n_boot, len(x)), replace=True).mean(1)
    return tuple(np.quantile(bs, [(1 - level) / 2, 1 - (1 - level) / 2]))


def aggregate(df: pd.DataFrame, extra_keys=()) -> pd.DataFrame:
    keys = [k for k in KEYS + list(extra_keys) if k in df.columns]
    rows = []
    for kv, g in df.groupby(keys, dropna=False):
        r = dict(zip(keys, kv)); r["n_seeds"] = g["seed"].nunique(); r["n_test_mean"] = g["n_test"].mean()
        for m in METRICS:
            if m in g:
                v = g[m].astype(float)
                r[f"{m}_mean"] = v.mean(); r[f"{m}_std"] = v.std(ddof=1)
                if m in ("coverage", "context_reduction"):
                    lo, hi = bootstrap_ci(v); r[f"{m}_ci_lo"] = lo; r[f"{m}_ci_hi"] = hi
        rows.append(r)
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p); adj = np.empty(n); run = 0.0
    for i, j in enumerate(order):
        run = max(run, (n - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def worst_group(df: pd.DataFrame, groups) -> pd.DataFrame:
    """Per (method, seed, alpha, ...): worst coverage gap across the given groups."""
    d = df[df["group"].isin(groups)]
    keys = ["experiment", "method", "retrieval", "target", "alpha", "seed"]
    return d.groupby(keys, as_index=False).agg(worst_gap=("coverage_gap", "max"), min_coverage=("coverage", "min"))


def paired_tests(df: pd.DataFrame, experiment: str, proposed: str, baselines, groups, target="universal",
                 retrieval="hybrid@20") -> pd.DataFrame:
    d = df[(df["experiment"] == experiment) & (df["target"] == target) & (df["retrieval"] == retrieval)]
    wg = worst_group(d, groups)
    allg = d[d["group"] == "ALL"][["method", "alpha", "seed", "context_reduction", "coverage"]]
    rows = []
    for a in sorted(d["alpha"].unique()):
        for b in baselines:
            for metric, src in (("worst_gap", wg), ("context_reduction", allg), ("coverage", allg)):
                x = src[(src["method"] == proposed) & (src["alpha"] == a)].set_index("seed")[metric]
                y = src[(src["method"] == b) & (src["alpha"] == a)].set_index("seed")[metric]
                j = x.index.intersection(y.index); diff = (x.loc[j] - y.loc[j]).to_numpy()
                if len(j) < 3 or np.allclose(diff, 0):
                    p = 1.0
                else:
                    p = stats.wilcoxon(diff, zero_method="zsplit").pvalue
                rows.append({"experiment": experiment, "alpha": a, "proposed": proposed, "baseline": b, "metric": metric,
                             "mean_proposed": x.loc[j].mean(), "mean_baseline": y.loc[j].mean(), "mean_diff": diff.mean(),
                             "n_pairs": len(j), "wilcoxon_p": p})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["wilcoxon_p"].to_numpy()); out["significant_0.05"] = out["p_holm"] < 0.05
    return out
