"""Publication figures (300 dpi PNG + PDF) and tables (CSV + Markdown), all generated from saved CSVs."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.config import CONFIG, PATHS

R = Path(PATHS["results"]); F = Path(PATHS["figures"]); T = Path(PATHS["tables"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 300, "axes.titlesize": 10})
PAL = {"marginal_pooled": "#7f7f7f", "marginal_general_cal": "#7f7f7f", "mondrian_domain": "#1f77b4",
       "weighted_global": "#ff7f0e", "gasw": "#2ca02c", "mondrian_dataset_oracle_groups": "#9467bd",
       "gasw_oracle_weights": "#8c564b", "marginal_bio_cal": "#17becf"}
MARK = {"marginal_pooled": "o", "mondrian_domain": "s", "weighted_global": "^", "gasw": "D",
        "mondrian_dataset_oracle_groups": "v", "gasw_oracle_weights": "P"}
LABEL = {"marginal_pooled": "Marginal (pooled)", "mondrian_domain": "Mondrian (domain)", "weighted_global": "Weighted (global)",
         "gasw": "GASW-CF (proposed)", "mondrian_dataset_oracle_groups": "Mondrian (dataset, oracle)",
         "gasw_oracle_weights": "GASW-CF (oracle weights)", "marginal_general_cal": "Marginal (general cal.)",
         "marginal_bio_cal": "Marginal (biomedical cal.)"}
DSL = {"hotpotqa_distractor": "HotpotQA", "msmarco_passage": "MS MARCO", "beir_scifact": "SciFact", "beir_nfcorpus": "NFCorpus"}


def _save(fig, name):
    F.mkdir(parents=True, exist_ok=True)
    fig.savefig(F / f"{name}.png", bbox_inches="tight"); fig.savefig(F / f"{name}.pdf", bbox_inches="tight"); plt.close(fig)


def _boxes(ax, items, arrows, title):
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off"); ax.set_title(title, fontsize=11, weight="bold")
    for (x, y, w, h, txt, col) in items:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=col, ec="#333", lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.5, wrap=True)
    for ar in arrows:
        a, b = ar[0], ar[1]; cs = ar[2] if len(ar) > 2 else "arc3"
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, lw=0.9, color="#333", connectionstyle=cs))


def fig_architecture():
    fig, ax = plt.subplots(figsize=(10, 5))
    it = [(0.1, 4.2, 1.8, 1.2, "Queries\n(general +\nbiomedical)", "#eef"), (2.4, 4.2, 2.0, 1.2, "Hybrid retrieval\nBM25 + BGE (RRF)\ntop-k", "#def"),
          (4.9, 4.2, 2.0, 1.2, "Cross-encoder\nscoring s(q,d)\nMiniLM-L6", "#def"), (7.4, 4.2, 2.4, 1.2, "Conformal context\nfilter: keep s >= -Q(q)", "#dfd"),
          (7.4, 2.2, 2.4, 1.2, "Filtered context\n-> generator (optional)", "#ffd"),
          (2.4, 1.0, 2.0, 1.2, "Calibration queries\n(qrels, non-vacuous)\nnonconformity S(q)", "#fed"),
          (4.9, 1.0, 2.0, 1.2, "Quantile Q(q):\nmarginal / Mondrian /\nweighted / GASW-CF", "#fed"),
          (0.1, 1.0, 1.8, 1.2, "Unlabeled queries\n(density ratios,\ndomain map g)", "#eee")]
    ar = [((1.9, 4.8), (2.4, 4.8)), ((4.4, 4.8), (4.9, 4.8)), ((6.9, 4.8), (7.4, 4.8)), ((8.6, 4.2), (8.6, 3.4)),
          ((4.4, 1.6), (4.9, 1.6)), ((6.9, 1.9), (7.6, 4.2)), ((1.9, 1.6), (2.4, 1.6)), ((1.0, 2.25), (5.9, 2.25), "arc3,rad=-0.25")]
    _boxes(ax, it, ar, "Fig. 1  Overall system architecture"); _save(fig, "fig01_architecture")


def fig_retrieval_workflow():
    fig, ax = plt.subplots(figsize=(10, 3.6))
    it = [(0.1, 2.3, 1.7, 1.3, "Query q", "#eef"), (2.2, 3.4, 2.0, 1.1, "BM25 (k1=0.9,b=0.4)\ntop-100", "#def"),
          (2.2, 1.4, 2.0, 1.1, "Dense BGE-small /\nE5-small top-100", "#def"), (4.7, 2.3, 1.8, 1.3, "RRF fusion\n(k=60) top-50", "#dfd"),
          (7.0, 2.3, 1.6, 1.3, "Cross-encoder\nscores", "#ffd"), (8.8, 2.3, 1.1, 1.3, "Candidate\nset @k", "#fed")]
    ar = [((1.8, 2.95), (2.2, 3.95)), ((1.8, 2.95), (2.2, 1.95)), ((4.2, 3.95), (4.7, 2.95)), ((4.2, 1.95), (4.7, 2.95)),
          ((6.5, 2.95), (7.0, 2.95)), ((8.6, 2.95), (8.8, 2.95))]
    _boxes(ax, it, ar, "Fig. 2  Retrieval workflow"); _save(fig, "fig02_retrieval_workflow")


def fig_proposed():
    fig, ax = plt.subplots(figsize=(10, 4.2))
    it = [(0.1, 3.6, 2.0, 1.2, "Test query x\ngroup g(x) (label-free)", "#eef"),
          (2.6, 3.6, 2.3, 1.2, "Calibration subset C_g\n(non-vacuous, labelled)", "#fed"),
          (5.3, 3.6, 2.2, 1.2, "Within-group ratio\nw_g = p_test/p_cal\n(logistic, clipped)", "#def"),
          (7.9, 3.6, 2.0, 1.2, "ESS_g >= 20 ?", "#ffd"),
          (5.3, 1.2, 2.2, 1.2, "Weighted quantile\n(Tibshirani et al.)\n[guaranteed if w exact]", "#dfd"),
          (7.9, 1.2, 2.0, 1.2, "Fallback: Mondrian\nquantile on C_g\n[empirical switch]", "#fdd"),
          (2.6, 1.2, 2.3, 1.2, "Keep d with\ns(x,d) >= -Q(x)", "#eee")]
    ar = [((2.1, 4.2), (2.6, 4.2)), ((4.9, 4.2), (5.3, 4.2)), ((7.5, 4.2), (7.9, 4.2)), ((8.4, 3.6), (6.6, 2.4)),
          ((8.9, 3.6), (8.9, 2.4)), ((5.3, 1.8), (4.9, 1.8)), ((7.9, 1.8), (4.9, 1.6))]
    _boxes(ax, it, ar, "Fig. 3  GASW-CF: group-aware shift-weighted conformal filtering"); _save(fig, "fig03_proposed_framework")


def _agg(name):
    return pd.read_csv(R / f"{name}_aggregated.csv")


def fig_domain_shift():
    m = _agg("marginal_cp_results"); w = _agg("weighted_cp_results"); s = _agg("domain_shift_results")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    a = 0.10
    rows = [("E1: general->general", m, "E1_in_domain_general", "marginal_general_cal"),
            ("E2: general->biomed", m, "E2_cross_domain", "marginal_general_cal"),
            ("E2: weighted, 0 labels", w, "E2_cross_domain", "weighted_zero_label_clip0.99"),
            ("E3: biomed->biomed", m, "E3_biomedical_cal", "marginal_bio_cal")]
    vals, errs, red = [], [], []
    for lab, df, ex, me in rows:
        r = df[(df.experiment == ex) & (df.method == me) & (df.alpha == a) & (df.group == "ALL") & (df.target == "universal")]
        vals.append(r["coverage_mean"].iloc[0]); errs.append(r["coverage_std"].iloc[0]); red.append(r["context_reduction_mean"].iloc[0])
    x = np.arange(len(rows)); axs[0].bar(x, vals, yerr=errs, color=["#7f7f7f", "#d62728", "#ff7f0e", "#17becf"], capsize=3)
    for i, rr in enumerate(red):
        axs[0].text(i, 0.02, f"red.\n{rr:.0%}", ha="center", fontsize=7, color="white")
    axs[0].axhline(1 - a, ls="--", c="k", lw=0.8); axs[0].set_xticks(x); axs[0].set_xticklabels([r[0] for r in rows], rotation=15, fontsize=7)
    axs[0].set_ylabel("Universal evidence coverage"); axs[0].set_ylim(0, 1.05); axs[0].set_title("(a) Calibration / test domains, alpha=0.10")
    for me, c in (("marginal_general_cal", "#d62728"), ("marginal_pooled", "#7f7f7f"), ("mondrian_domain", "#1f77b4")):
        r = s[(s.method == me) & (s.alpha == a) & (s.group == "biomedical")].sort_values("bio_fraction")
        axs[1].errorbar(r["bio_fraction"], r["coverage_mean"], yerr=r["coverage_std"], marker="o", c=c, label=LABEL.get(me, me) + " - biomed", capsize=2)
        r2 = s[(s.method == me) & (s.alpha == a) & (s.group == "ALL")].sort_values("bio_fraction")
        axs[1].plot(r2["bio_fraction"], r2["coverage_mean"], ls=":", c=c, marker=".", label=LABEL.get(me, me) + " - all")
    axs[1].axhline(1 - a, ls="--", c="k", lw=0.8); axs[1].set_xlabel("Biomedical fraction of test queries"); axs[1].set_ylabel("Coverage")
    axs[1].set_title("(b) Shift severity (E8)"); axs[1].legend(fontsize=6)
    fig.suptitle("Fig. 4  Domain-shift performance", weight="bold"); _save(fig, "fig04_domain_shift")


def fig_coverage_vs_nominal():
    p = _agg("proposed_method_results")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, grp in zip(axs, ("ALL", "beir_nfcorpus")):
        for me in ("marginal_pooled", "mondrian_domain", "weighted_global", "gasw", "mondrian_dataset_oracle_groups"):
            r = p[(p.method == me) & (p.group == grp) & (p.target == "universal") & (p.retrieval == "hybrid@20")].sort_values("alpha")
            ax.errorbar(1 - r["alpha"], r["coverage_mean"], yerr=[r["coverage_mean"] - r["coverage_ci_lo"], r["coverage_ci_hi"] - r["coverage_mean"]],
                        marker=MARK[me], c=PAL[me], label=LABEL[me], capsize=2)
        ax.plot([0.78, 0.97], [0.78, 0.97], "k--", lw=0.8); ax.set_xlabel("Nominal coverage 1 - alpha")
        ax.set_title(f"({'a' if grp == 'ALL' else 'b'}) {'All test queries' if grp == 'ALL' else 'NFCorpus (shifted sub-domain)'}")
    axs[0].set_ylabel("Empirical universal coverage (95% CI)"); axs[0].legend(fontsize=7)
    fig.suptitle("Fig. 5  Coverage versus nominal confidence (E6)", weight="bold"); _save(fig, "fig05_coverage_vs_nominal")


def fig_groupwise():
    p = _agg("proposed_method_results"); a = 0.10
    ms = ["marginal_pooled", "mondrian_domain", "weighted_global", "gasw", "mondrian_dataset_oracle_groups"]
    groups = ["hotpotqa_distractor", "msmarco_passage", "beir_scifact", "beir_nfcorpus"]
    fig, ax = plt.subplots(figsize=(10, 3.8)); wdt = 0.16
    for i, me in enumerate(ms):
        r = p[(p.method == me) & (p.alpha == a) & (p.target == "universal") & (p.retrieval == "hybrid@20")].set_index("group")
        ax.bar(np.arange(len(groups)) + (i - 2) * wdt, [r.loc[g, "coverage_mean"] for g in groups], wdt,
               yerr=[r.loc[g, "coverage_std"] for g in groups], color=PAL[me], label=LABEL[me], capsize=2)
    ax.axhline(1 - a, ls="--", c="k", lw=0.8); ax.set_xticks(range(len(groups))); ax.set_xticklabels([DSL[g] for g in groups])
    ax.set_ylabel("Universal coverage"); ax.set_ylim(0, 1.05); ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.set_title("Fig. 6  Group-wise evidence coverage (E6, alpha=0.10, mean +/- s.d. over seeds)", weight="bold"); _save(fig, "fig06_groupwise_coverage")


def fig_tradeoff():
    p = _agg("proposed_method_results")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for me in ("marginal_pooled", "mondrian_domain", "weighted_global", "gasw", "mondrian_dataset_oracle_groups"):
        r = p[(p.method == me) & (p.group == "ALL") & (p.target == "universal") & (p.retrieval == "hybrid@20")].sort_values("alpha")
        ax.plot(r["context_reduction_mean"], r["coverage_mean"], marker=MARK[me], c=PAL[me], label=LABEL[me])
        for _, rr in r.iterrows():
            ax.annotate(f"{rr['alpha']:.2f}", (rr["context_reduction_mean"], rr["coverage_mean"]), fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel("Context reduction (fraction of top-20 passages removed)"); ax.set_ylabel("Universal coverage")
    ax.legend(fontsize=7); ax.set_title("Fig. 7  Coverage vs context reduction (labels = alpha)", weight="bold"); _save(fig, "fig07_coverage_vs_reduction")


def fig_calsize():
    s = _agg("sensitivity_results"); a = 0.10
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for me in ("marginal_pooled", "mondrian_domain", "weighted_global", "gasw"):
        r = s[(s.method == me) & (s.alpha == a) & (s.group == "biomedical")].sort_values("n_bio_labels")
        axs[0].errorbar(r["n_bio_labels"], r["coverage_mean"], yerr=r["coverage_std"], marker=MARK[me], c=PAL[me], label=LABEL[me], capsize=2)
        axs[1].plot(r["n_bio_labels"], r["context_reduction_mean"], marker=MARK[me], c=PAL[me], label=LABEL[me])
    axs[0].axhline(1 - a, ls="--", c="k", lw=0.8); axs[0].set_xscale("log"); axs[1].set_xscale("log")
    axs[0].set_xlabel("Labelled biomedical calibration queries"); axs[1].set_xlabel("Labelled biomedical calibration queries")
    axs[0].set_ylabel("Biomedical coverage"); axs[1].set_ylabel("Biomedical context reduction"); axs[0].legend(fontsize=7)
    fig.suptitle("Fig. 8  Calibration-size sensitivity (E7, alpha=0.10)", weight="bold"); _save(fig, "fig08_calibration_size")


def fig_weights():
    d2 = pd.read_csv(R / "weight_diagnostics_E2_E5.csv"); d6 = pd.read_csv(R / "weight_diagnostics_E6.csv")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
    e2 = d2[d2["experiment"] == "E2"]
    e2.boxplot(column="ess_cal", by="clip", ax=axs[0]); axs[0].set_title("(a) E2 zero-label: ESS of general calibration"); axs[0].set_xlabel("clip quantile"); axs[0].set_ylabel("ESS")
    e5 = d2[d2["experiment"] == "E5"]
    if len(e5):
        e5.boxplot(column="ess_cal", by="domain", ax=axs[1]); axs[1].set_title("(b) E5 within-domain: ESS")
    g = d6[d6["variant"].isin(["gasw", "gasw_noclip", "gasw_clip0.95", "gasw_hgb", "gasw_logisticC0.1"])]
    g.boxplot(column="ess_cal", by=["variant"], ax=axs[2], rot=30); axs[2].set_title("(c) E6 GASW variants: ESS"); axs[2].axhline(CONFIG["ess_min"], ls="--", c="r", lw=0.8)
    aucs = e2.groupby("clip")["domain_auc"].mean().mean()
    fig.suptitle(f"Fig. 9  Importance-weight diagnostics (general vs biomedical domain-classifier AUC = {aucs:.3f})", weight="bold")
    _save(fig, "fig09_weight_diagnostics")


def fig_ablation():
    ab = _agg("ablation_results"); a = 0.10
    m = ab[(ab.experiment == "E6_combined") & (ab.alpha == a) & (ab.retrieval == "hybrid@20")]
    meths = [x for x in ["marginal_pooled", "weighted_global", "mondrian_domain", "gasw", "gasw_noclip", "gasw_clip0.95", "gasw_logisticC0.1",
                         "gasw_hgb", "gasw_no_ess_fallback", "gasw_predicted_domain", "gasw_e5_features", "gasw_oracle_weights",
                         "mondrian_dataset_oracle_groups"] if x in set(m.method)]
    wg = m[m.group.isin(["hotpotqa_distractor", "msmarco_passage", "beir_scifact", "beir_nfcorpus"])].groupby("method")["coverage_mean"].min()
    red = m[m.group == "ALL"].set_index("method")["context_reduction_mean"]
    cov = m[m.group == "ALL"].set_index("method")["coverage_mean"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    y = np.arange(len(meths))
    axs[0].barh(y, [wg[x] for x in meths], color="#2ca02c"); axs[0].axvline(1 - a, ls="--", c="k", lw=0.8)
    axs[0].set_yticks(y); axs[0].set_yticklabels(meths, fontsize=7); axs[0].set_xlabel("Worst-dataset coverage"); axs[0].set_xlim(0, 1)
    axs[1].barh(y, [red[x] for x in meths], color="#1f77b4"); axs[1].set_yticks(y); axs[1].set_yticklabels([])
    axs[1].set_xlabel("Context reduction (all queries)")
    for i, x in enumerate(meths):
        axs[1].text(red[x] + 0.005, i, f"cov {cov[x]:.3f}", va="center", fontsize=6)
    fig.suptitle("Fig. 10  Ablation comparison (E6 scenario, alpha=0.10)", weight="bold"); _save(fig, "fig10_ablation")


def fig_retrieval():
    rp = pd.read_csv(R / "retrieval_performance.csv")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    rets = rp["retriever"].unique(); dss = ["hotpotqa_distractor", "msmarco_passage", "beir_scifact", "beir_nfcorpus"]
    for ax, met in zip(axs, ("recall@20", "ndcg@10", "mrr")):
        for i, r in enumerate(rets):
            v = [rp[(rp.retriever == r) & (rp.dataset == d)][met].iloc[0] for d in dss]
            ax.bar(np.arange(4) + (i - 1.5) * 0.2, v, 0.2, label=r)
        ax.set_xticks(range(4)); ax.set_xticklabels([DSL[d] for d in dss], fontsize=7); ax.set_title(met)
    axs[0].legend(fontsize=6); fig.suptitle("Fig. 11  Retrieval performance comparison", weight="bold"); _save(fig, "fig11_retrieval")


# ---------------------------------------------------------------------------- tables
def _md(df, name, floatfmt=".3f"):
    T.mkdir(parents=True, exist_ok=True); df.to_csv(T / f"{name}.csv", index=False)
    try:
        (T / f"{name}.md").write_text(df.to_markdown(index=False, floatfmt=floatfmt))
    except ImportError:
        (T / f"{name}.md").write_text(df.to_string(index=False))


def make_tables():
    a = 0.10
    _md(pd.read_csv(R / "dataset_statistics.csv"), "table1_dataset_characteristics")
    cfg = [{"setting": k, "value": str(v)} for k, v in [("alphas", CONFIG["alphas"]), ("seeds", len(CONFIG["seeds"])),
           ("max queries / dataset", CONFIG["max_queries_per_dataset"]), ("retrieval depths", CONFIG["retrieval_depths"]),
           ("default k", CONFIG["default_k"]), ("dense models", CONFIG["models"]["dense_candidates"]),
           ("cross-encoder", CONFIG["models"]["cross_encoder"]), ("RRF k", CONFIG["rrf_k"]), ("ESS minimum", CONFIG["ess_min"]),
           ("proper-train fraction", CONFIG["proper_train_fraction"]), ("bio label budget (E6)", CONFIG["scenario"]["bio_label_budget"]),
           ("cal mixture bio", CONFIG["scenario"]["cal_mix_bio"]), ("test mixture bio", CONFIG["scenario"]["test_mix_bio"]),
           ("cal mixture general", CONFIG["scenario"]["cal_mix_gen"]), ("test mixture general", CONFIG["scenario"]["test_mix_gen"])]]
    _md(pd.DataFrame(cfg), "table2_experimental_configuration")
    _md(pd.read_csv(R / "retrieval_performance.csv").round(4), "table3_retrieval_performance")
    cols = ["experiment", "method", "alpha", "coverage_mean", "coverage_std", "coverage_ci_lo", "coverage_ci_hi", "keep_all_rate_mean", "context_reduction_mean"]
    parts = []
    for f in ("marginal_cp_results", "weighted_cp_results", "group_conditional_results", "proposed_method_results"):
        d = _agg(f); d = d[(d.group == "ALL") & (d.target == "universal") & (d.retrieval == "hybrid@20")]; parts.append(d[cols])
    cov = pd.concat(parts); _md(cov.round(4), "table4_coverage_comparison")
    p = _agg("proposed_method_results")
    g = p[(p.alpha == a) & (p.target == "universal") & (p.retrieval == "hybrid@20") & p.method.isin(
        ["marginal_pooled", "mondrian_domain", "weighted_global", "gasw", "mondrian_dataset_oracle_groups", "gasw_oracle_weights"])]
    _md(g.pivot_table(index="method", columns="group", values="coverage_mean").round(4).reset_index(), "table5_groupwise_coverage")
    eff = p[(p.group == "ALL") & (p.target == "universal") & (p.retrieval == "hybrid@20")][
        ["method", "alpha", "avg_kept_mean", "context_reduction_mean", "token_reduction_mean", "evidence_precision_mean", "evidence_recall_mean"]]
    _md(eff.round(4), "table6_context_efficiency")
    ab = _agg("ablation_results"); ab = ab[(ab.alpha == a)]
    abl = ab[ab.group.isin(["ALL", "biomedical", "beir_nfcorpus"])].pivot_table(index=["retrieval", "method"], columns="group",
                                                                                   values=["coverage_mean", "context_reduction_mean"]).round(4)
    abl.columns = [f"{x}|{y}" for x, y in abl.columns]; _md(abl.reset_index(), "table7_ablation")
    s = _agg("sensitivity_results"); s = s[(s.group == "biomedical")][["method", "alpha", "n_bio_labels", "coverage_mean", "coverage_std", "context_reduction_mean"]]
    _md(s.round(4), "table8_sensitivity")
    _md(pd.read_csv(R / "statistical_comparisons.csv").round(5), "table9_statistical_comparisons")


def make_all():
    out = []
    for f in (fig_architecture, fig_retrieval_workflow, fig_proposed, fig_domain_shift, fig_coverage_vs_nominal, fig_groupwise,
              fig_tradeoff, fig_calsize, fig_weights, fig_ablation, fig_retrieval, make_tables):
        try:
            f(); out.append((f.__name__, "ok"))
        except Exception as e:  # never hide: record and continue
            out.append((f.__name__, f"FAILED: {type(e).__name__}: {e}"))
    pd.DataFrame(out, columns=["artifact", "status"]).to_csv(Path(PATHS["logs"]) / "figures_tables_status.csv", index=False)
    return out
