"""Reproducibility + implementation audit and the results summary used for manuscript drafting."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CONFIG, PATHS
from src.utils import save_json

R = Path(PATHS["results"]); L = Path(PATHS["logs"]); ROOT = Path(PATHS["root"])
REQUIRED = ["dataset_statistics.csv", "retrieval_performance.csv", "relevance_scores.csv", "marginal_cp_results.csv",
            "group_conditional_results.csv", "weighted_cp_results.csv", "proposed_method_results.csv", "domain_shift_results.csv",
            "ablation_results.csv", "sensitivity_results.csv", "statistical_comparisons.csv"]


def regenerate_check(alpha=0.10, seed=0):
    """Recompute E6 GASW-CF and Mondrian coverage for one seed from saved candidates; compare with saved results."""
    from src.experiments import domain_classifier, run_e6
    from src.pipeline import load_ctx
    ctx = load_ctx(); res, _ = run_e6(ctx, seed, domain_classifier(ctx, seed), targets=("universal",), ablations=False)
    saved = pd.read_csv(R / "proposed_method_results.csv")
    out = []
    for me in ("gasw", "mondrian_domain", "marginal_pooled"):
        a = res[(res.method == me) & (res.alpha == alpha) & (res.group == "ALL")]["coverage"].iloc[0]
        b = saved[(saved.method == me) & (saved.alpha == alpha) & (saved.group == "ALL") & (saved.seed == seed)
                  & (saved.target == "universal") & (saved.retrieval == "hybrid@20")]["coverage"].iloc[0]
        out.append({"method": me, "recomputed": a, "saved": b, "match": bool(np.isclose(a, b))})
    return out


def run_audit():
    rep = {"files": {}, "checks": {}}
    for f in REQUIRED + ["downstream_rag_results.csv"]:
        p = R / f
        rep["files"][f] = {"exists": p.exists(), "rows": int(sum(1 for _ in open(p)) - 1) if p.exists() else 0,
                           "sha256_16": hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None}
    rep["checks"]["all_required_present"] = all(rep["files"][f]["exists"] for f in REQUIRED)
    rep["checks"]["regeneration"] = regenerate_check()
    rep["checks"]["regeneration_ok"] = all(x["match"] for x in rep["checks"]["regeneration"])
    rep["checks"]["split_report"] = json.load(open(L / "stage03_split_report.json"))["leakage_checks"]
    p = pd.read_csv(R / "proposed_method_results.csv")
    rep["checks"]["identical_test_sets_across_methods"] = bool(
        p[(p.group == "ALL")].groupby(["seed", "alpha", "target", "retrieval"])["n_test"].nunique().max() == 1)
    try:
        import subprocess, sys
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], capture_output=True, text=True, cwd=ROOT)
        rep["checks"]["unit_tests"] = r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-300:]
    except Exception as e:
        rep["checks"]["unit_tests"] = f"not run: {e}"
    rep["downstream"] = json.load(open(L / "downstream_status.json")) if (L / "downstream_status.json").exists() else {"executed": False}
    rep["figures_tables"] = pd.read_csv(L / "figures_tables_status.csv").to_dict("records") if (L / "figures_tables_status.csv").exists() else []
    import importlib
    vers = {}
    for m in ("numpy", "pandas", "scipy", "sklearn", "torch", "transformers", "sentence_transformers", "datasets", "matplotlib"):
        try:
            vers[m] = importlib.import_module(m).__version__
        except Exception:
            vers[m] = None
    rep["environment"] = {"python": platform.python_version(), **vers}
    rep["models"] = CONFIG["models"]
    save_json(rep, "implementation_audit.json")
    write_summary(rep)
    return rep


def _t(df, cols=None, n=None):
    d = df if cols is None else df[cols]
    d = d.head(n) if n else d
    try:
        return d.to_markdown(index=False, floatfmt=".4f")
    except ImportError:
        return d.to_string(index=False)


def write_summary(rep):
    a = 0.10; S = ["# RESULTS SUMMARY (auto-generated from saved CSVs; no manual numbers)\n"]
    S.append("## Datasets\n" + _t(pd.read_csv(R / "dataset_statistics.csv"),
             ["dataset", "domain", "n_queries", "n_docs", "mean_relevant_per_query", "mean_doc_words"]))
    rp = pd.read_csv(R / "retrieval_performance.csv")
    S.append("\n## Retrieval\n" + _t(rp, ["retriever", "dataset", "recall@5", "recall@10", "recall@20", "mrr", "ndcg@10", "hit@20"]))
    if (R / "scorer_quality.csv").exists():
        S.append("\n## Cross-encoder quality (AUC among hybrid top-20)\n" + _t(pd.read_csv(R / "scorer_quality.csv")))
    cols = ["experiment", "method", "alpha", "coverage_mean", "coverage_std", "coverage_ci_lo", "coverage_ci_hi",
            "keep_all_rate_mean", "context_reduction_mean", "retrieval_miss_rate_mean"]
    for f, title in (("marginal_cp_results", "E1-E3 marginal"), ("weighted_cp_results", "E2 weighted + E5 mixture shift"),
                     ("group_conditional_results", "E4 group-conditional"), ("proposed_method_results", "E6 combined")):
        d = pd.read_csv(R / f"{f}_aggregated.csv")
        d = d[(d.group == "ALL") & (d.target == "universal") & (d.retrieval == "hybrid@20") & (d.alpha == a)]
        S.append(f"\n## {title} (ALL test queries, universal, alpha={a})\n" + _t(d, [c for c in cols if c in d]))
    for f, title in (("group_conditional_results", "E4 per group"), ("proposed_method_results", "E6 per group")):
        d = pd.read_csv(R / f"{f}_aggregated.csv")
        d = d[(d.target == "universal") & (d.retrieval == "hybrid@20") & (d.alpha == a) & (d.group != "ALL")]
        S.append(f"\n## {title} (alpha={a})\n" + _t(d.pivot_table(index="method", columns="group", values="coverage_mean").reset_index()))
        S.append("\ncontext reduction:\n" + _t(d.pivot_table(index="method", columns="group", values="context_reduction_mean").reset_index()))
    d = pd.read_csv(R / "proposed_method_results_aggregated.csv")
    d = d[(d.group == "ALL") & (d.target == "existential") & (d.alpha == a)]
    S.append("\n## E6 existential target (ALL)\n" + _t(d, ["method", "coverage_mean", "context_reduction_mean"]))
    d = pd.read_csv(R / "proposed_method_results_aggregated.csv")
    d = d[(d.group == "ALL") & (d.target == "universal") & (d.retrieval == "hybrid@20")]
    S.append("\n## E6 all alphas (ALL)\n" + _t(d[d.method.isin(["marginal_pooled", "mondrian_domain", "weighted_global", "gasw"])],
             ["method", "alpha", "coverage_mean", "coverage_std", "context_reduction_mean", "token_reduction_mean", "evidence_precision_mean"]))
    s = pd.read_csv(R / "domain_shift_results_aggregated.csv"); s = s[(s.alpha == a) & s.group.isin(["ALL", "biomedical"])]
    S.append("\n## E8 shift severity (alpha=0.10)\n" + _t(s, ["method", "bio_fraction", "group", "coverage_mean", "coverage_std", "context_reduction_mean"]))
    S.append("\n## E9 score / covariate shift\n" + _t(pd.read_csv(R / "score_shift_statistics.csv")))
    s = pd.read_csv(R / "sensitivity_results_aggregated.csv"); s = s[(s.alpha == a) & (s.group == "biomedical")]
    S.append("\n## E7 calibration size (biomedical group, alpha=0.10)\n" + _t(s, ["method", "n_bio_labels", "coverage_mean", "coverage_std", "context_reduction_mean"]))
    ab = pd.read_csv(R / "ablation_results_aggregated.csv"); ab = ab[(ab.alpha == a)]
    piv = ab[ab.group.isin(["ALL", "biomedical", "beir_nfcorpus", "msmarco_passage"])].pivot_table(index=["retrieval", "method"], columns="group", values="coverage_mean")
    S.append("\n## Ablations: coverage (alpha=0.10)\n" + _t(piv.reset_index()))
    piv = ab[ab.group == "ALL"].pivot_table(index=["retrieval", "method"], values=["context_reduction_mean", "keep_all_rate_mean"])
    S.append("\n## Ablations: efficiency (ALL)\n" + _t(piv.reset_index()))
    for f in ("weight_diagnostics_E2_E5.csv", "weight_diagnostics_E6.csv"):
        w = pd.read_csv(R / f); keys = [c for c in ("experiment", "variant", "clip", "domain", "group") if c in w.columns]
        num = [c for c in ("domain_auc", "ess_cal", "n_cal", "w_max_over_mean") if c in w.columns]
        S.append(f"\n## {f}\n" + _t(w.groupby(keys, dropna=False)[num].mean().reset_index()))
    st = pd.read_csv(R / "statistical_comparisons.csv")
    S.append("\n## Paired tests (Wilcoxon over seeds, Holm)\n" + _t(st))
    if (R / "downstream_rag_results.csv").exists():
        S.append("\n## Downstream RAG (PubMedQA, Qwen2.5-1.5B)\n" + _t(pd.read_csv(R / "downstream_rag_results.csv")))
    else:
        S.append("\n## Downstream RAG: NOT EXECUTED")
    S.append("\n## Audit\n```\n" + json.dumps(rep["checks"], indent=1, default=str)[:3000] + "\n```")
    (R / "RESULTS_SUMMARY.md").write_text("\n".join(S))
