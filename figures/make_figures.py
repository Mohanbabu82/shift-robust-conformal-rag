"""Regenerate manuscript figures (paper numbering) from the aggregated results of the Kaggle run
(values transcribed from results/*_aggregated.csv via RESULTS_SUMMARY.md). No titles inside figures
(Discover Computing rule); Arial-metric font (Liberation Sans), 8-12 pt; 300 dpi PNG."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "legend.fontsize": 8})
OUT = "fig"
C = {"marg": "#8c8c8c", "wg": "#e08a2c", "mond": "#3b75af", "gasw": "#2a9d3f", "orac": "#8a5fa8", "bio": "#17a3b8"}
M = {"marg": "o", "wg": "^", "mond": "s", "gasw": "D", "orac": "v"}
L = {"marg": "Marginal (pooled)", "wg": "Weighted (global)", "mond": "Mondrian (domain)", "gasw": "GASW-CF (proposed)",
     "orac": "Mondrian (dataset, oracle)"}


def save(fig, n):
    fig.savefig(f"{OUT}/Fig{n}.png", bbox_inches="tight"); plt.close(fig)


def boxes(ax, items, arrows, w=10, h=6):
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    for (x, y, bw, bh, txt, col) in items:
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0.05", fc=col, ec="#333", lw=0.8))
        ax.text(x + bw / 2, y + bh / 2, txt, ha="center", va="center", fontsize=8.5)
    for ar in arrows:
        cs = ar[2] if len(ar) > 2 else "arc3"
        ax.add_patch(FancyArrowPatch(ar[0], ar[1], arrowstyle="-|>", mutation_scale=10, lw=0.9, color="#333", connectionstyle=cs))


def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    it = [(0.1, 4.2, 1.8, 1.2, "Queries\n(general +\nbiomedical)", "#eaeaf8"), (2.4, 4.2, 2.0, 1.2, "Hybrid retrieval\nBM25 + BGE (RRF)\ntop-k", "#dbe9f6"),
          (4.9, 4.2, 2.0, 1.2, "Cross-encoder\nscoring s(q,d)", "#dbe9f6"), (7.4, 4.2, 2.4, 1.2, "Conformal context\nfilter: keep\ns(q,d) ≥ −Q(q)", "#dcf1dc"),
          (7.4, 1.0, 2.4, 1.2, "Filtered context\n→ LLM generator", "#fbf6d5"),
          (2.4, 1.0, 2.0, 1.2, "Labelled calibration\nqueries → S(q)", "#fbe6d3"),
          (4.9, 1.0, 2.0, 1.2, "Quantile Q(q):\nmarginal / Mondrian /\nweighted / GASW-CF", "#fbe6d3"),
          (0.1, 1.0, 1.8, 1.2, "Unlabeled queries\n(density ratios,\ndomain map g)", "#ececec")]
    ar = [((1.9, 4.8), (2.4, 4.8)), ((4.4, 4.8), (4.9, 4.8)), ((6.9, 4.8), (7.4, 4.8)), ((8.6, 4.2), (8.6, 2.2)),
          ((4.4, 1.6), (4.9, 1.6)), ((6.9, 1.9), (7.6, 4.2)), ((1.9, 1.6), (2.4, 1.6)), ((1.0, 2.25), (5.9, 2.25), "arc3,rad=-0.3")]
    boxes(ax, it, ar); save(fig, 1)


def fig2():
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    it = [(0.1, 3.6, 2.0, 1.3, "Test query x\ngroup g(x)\n(label-free)", "#eaeaf8"),
          (2.6, 3.6, 2.3, 1.3, "Calibration subset C_g\n(labelled,\nnon-vacuous)", "#fbe6d3"),
          (5.3, 3.6, 2.2, 1.3, "Within-group ratio\nw_g = p_deploy / p_cal\n(logistic, clipped)", "#dbe9f6"),
          (7.9, 3.6, 2.0, 1.3, "ESS_g ≥ 20 ?", "#fbf6d5"),
          (5.3, 0.9, 2.2, 1.3, "Weighted quantile\n(guaranteed if\nw_g is exact)", "#dcf1dc"),
          (7.9, 0.9, 2.0, 1.3, "Fallback:\nMondrian quantile\n(empirical switch)", "#f8dcdc"),
          (2.6, 0.9, 2.3, 1.3, "Keep d with\ns(x,d) ≥ −Q(x)", "#ececec")]
    ar = [((2.1, 4.25), (2.6, 4.25)), ((4.9, 4.25), (5.3, 4.25)), ((7.5, 4.25), (7.9, 4.25)), ((8.4, 3.6), (6.6, 2.2)),
          ((8.9, 3.6), (8.9, 2.2)), ((5.3, 1.55), (4.9, 1.55)), ((7.9, 1.55), (7.5, 1.55))]
    boxes(ax, it, ar, h=5.2)
    ax.text(8.0, 2.9, "yes", fontsize=8); ax.text(9.0, 2.9, "no", fontsize=8)
    save(fig, 2)


def fig3():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    it = [(0.1, 2.3, 1.6, 1.3, "Query q", "#eaeaf8"), (2.1, 3.5, 2.1, 1.1, "BM25 (k1 = 0.9,\nb = 0.4) top-100", "#dbe9f6"),
          (2.1, 1.2, 2.1, 1.1, "Dense BGE-small /\nE5-small top-100", "#dbe9f6"), (4.7, 2.3, 1.8, 1.3, "RRF fusion\n(k = 60)\ntop-50", "#dcf1dc"),
          (7.0, 2.3, 1.6, 1.3, "Cross-encoder\nscores", "#fbf6d5"), (8.9, 2.3, 1.05, 1.3, "Candidate\nset @k", "#fbe6d3")]
    ar = [((1.7, 2.95), (2.1, 4.05)), ((1.7, 2.95), (2.1, 1.75)), ((4.2, 4.05), (4.7, 2.95)), ((4.2, 1.75), (4.7, 2.95)),
          ((6.5, 2.95), (7.0, 2.95)), ((8.6, 2.95), (8.9, 2.95))]
    boxes(ax, it, ar, h=5); save(fig, 3)


def fig4():
    ds = ["HotpotQA", "MS MARCO", "SciFact", "NFCorpus"]
    R = {"BM25": {"recall@20": [.882, .918, .834, .167], "nDCG@10": [.730, .555, .665, .308], "MRR": [.859, .460, .637, .522]},
         "BGE-small": {"recall@20": [.880, .990, .887, .205], "nDCG@10": [.785, .724, .730, .348], "MRR": [.890, .645, .704, .561]},
         "E5-small": {"recall@20": [.910, .988, .848, .191], "nDCG@10": [.824, .722, .693, .334], "MRR": [.922, .645, .669, .552]},
         "Hybrid (RRF)": {"recall@20": [.927, .979, .882, .203], "nDCG@10": [.808, .657, .723, .344], "MRR": [.903, .570, .696, .561]}}
    cols = ["#b9b9b9", "#7fa7cf", "#3b75af", "#2a9d3f"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, met, lab in zip(axs, ("recall@20", "nDCG@10", "MRR"), "abc"):
        for i, (r, c) in enumerate(zip(R, cols)):
            ax.bar(np.arange(4) + (i - 1.5) * 0.2, R[r][met], 0.2, color=c, label=r)
        ax.set_xticks(range(4)); ax.set_xticklabels(ds, fontsize=7.5, rotation=20); ax.set_ylim(0, 1.05)
        ax.text(0.01, 1.02, f"({lab}) {met}", transform=ax.transAxes, fontsize=9, va="bottom")
    axs[0].set_ylabel("Score"); axs[0].legend(fontsize=7, loc="lower left", frameon=False)
    save(fig, 4)


def fig5():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    labs = ["Gen. \u2192 gen.", "Gen. \u2192 bio.", "Gen. \u2192 bio.\n(weighted,\n0 labels)", "Bio. \u2192 bio."]
    cov = [.901, .480, .321, .900]; sd = [.008, .017, .035, .019]; red = [.652, .771, .902, .227]
    axs[0].bar(range(4), cov, yerr=sd, capsize=3, color=["#8c8c8c", "#c0392b", "#e08a2c", "#17a3b8"])
    for i, r in enumerate(red):
        axs[0].text(i, 0.04, f"red.\n{r:.0%}", ha="center", fontsize=7.5, color="white")
    axs[0].axhline(.9, ls="--", c="k", lw=.8); axs[0].set_xticks(range(4)); axs[0].set_xticklabels(labs, fontsize=7.5)
    axs[0].set_ylabel("Universal evidence coverage"); axs[0].set_ylim(0, 1.05); axs[0].text(0, 1.06, "(a)", fontsize=9)
    p = [0, .25, .5, .75, 1]
    axs[1].plot(p, [.901, .803, .713, .594, .474], marker="o", c="#c0392b", label="Marginal, general cal. (all)")
    axs[1].plot(p, [.921, .835, .748, .638, .527], marker="o", c=C["marg"], label="Marginal, pooled (all)")
    axs[1].plot(p[1:], [.536, .529, .529, .527], marker="o", ls=":", c=C["marg"], label="Marginal, pooled (biomed.)")
    axs[1].plot(p, [.901, .901, .913, .912, .923], marker="s", c=C["mond"], label="Mondrian, domain (all)")
    axs[1].plot(p[1:], [.920, .922, .920, .923], marker="s", ls=":", c=C["mond"], label="Mondrian, domain (biomed.)")
    axs[1].axhline(.9, ls="--", c="k", lw=.8); axs[1].set_xlabel("Biomedical fraction of test queries")
    axs[1].set_ylabel("Coverage"); axs[1].set_ylim(.4, 1); axs[1].legend(fontsize=6.5, frameon=False, loc="lower left")
    axs[1].text(0, 1.01, "(b)", fontsize=9)
    fig.tight_layout(); save(fig, 5)


def fig6():
    g = ["HotpotQA", "MS MARCO", "SciFact", "NFCorpus"]
    V = {"marg": [.888, .990, .882, .381], "wg": [.896, .992, .907, .440], "mond": [.879, .989, .961, .606],
         "gasw": [.800, .980, .989, .878], "orac": [.893, .896, .906, .910]}
    fig, ax = plt.subplots(figsize=(7.2, 3.0)); w = .16
    for i, k in enumerate(V):
        ax.bar(np.arange(4) + (i - 2) * w, V[k], w, color=C[k], label=L[k])
    ax.axhline(.9, ls="--", c="k", lw=.8); ax.set_xticks(range(4)); ax.set_xticklabels(g)
    ax.set_ylabel("Universal evidence coverage"); ax.set_ylim(0, 1.05)
    ax.legend(ncol=3, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1))
    save(fig, 6)


def fig7():
    nom = [.95, .90, .85, .80]
    A = {"marg": ([.817, .747, .709, .669], [.606, .465, .391, .318]), "wg": ([.862, .773, .704, .658], [.700, .519, .383, .301]),
         "mond": ([.921, .836, .781, .728], [.840, .666, .556, .453]), "gasw": ([.964, .928, .889, .843], [.950, .897, .849, .786]),
         "orac": ([.966, .902, .870, .819], [.994, .910, .901, .856])}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for j, (ax, lab) in enumerate(zip(axs, ("(a) All test queries", "(b) Biomedical queries"))):
        for k, v in A.items():
            ax.plot(nom, v[j], marker=M[k], c=C[k], label=L[k], lw=2.2 if k == "gasw" else 1.2,
                    ls="--" if k == "orac" else "-")
        ax.plot([.78, .97], [.78, .97], c="k", ls=":", lw=.8); ax.set_xlabel("Nominal coverage 1 − α")
        ax.set_xticks(nom[::-1]); ax.text(.78, 1.01, lab, fontsize=9)
    axs[0].set_ylabel("Empirical universal coverage"); axs[0].set_ylim(.25, 1.02)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(.5, -.08))
    fig.tight_layout(rect=(0, .08, 1, 1)); save(fig, 7)


def fig8():
    al = [.05, .10, .15, .20]
    D = {"marg": ([.817, .747, .709, .669], [.508, .618, .675, .725]), "wg": ([.862, .773, .704, .658], [.421, .582, .681, .738]),
         "mond": ([.921, .836, .781, .728], [.378, .525, .604, .672]), "gasw": ([.964, .928, .889, .843], [.319, .412, .477, .539])}
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    for k, (cov, red) in D.items():
        ax.plot(red, cov, marker=M[k], c=C[k], label=L[k], lw=2.2 if k == "gasw" else 1.2)
        for a, x, y in zip(al, red, cov):
            if k == "gasw" or a in (.05, .20):
                ax.annotate(f"\u03b1={a:.2f}", (x, y), xytext=(4, 4) if k == "gasw" else (4, -10), textcoords="offset points", fontsize=7, color=C[k])
    ax.set_xlabel("Context reduction (fraction of top-20 passages removed)"); ax.set_ylabel("Universal coverage (all queries)")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left"); save(fig, 8)


def fig9():
    n = [25, 50, 100, 200, 300]
    D = {"marg": ([.450, .457, .465, .477, .495], [.014, .019, .018, .017, .026]),
         "wg": ([.389, .462, .519, .552, .638], [.045, .026, .054, .055, .052]),
         "mond": ([.657, .676, .666, .612, .635], [.179, .061, .053, .060, .043]),
         "gasw": ([.657, .676, .897, .872, .870], [.179, .061, .077, .044, .040])}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for k, (m, s) in D.items():
        axs[0].errorbar(n, m, yerr=s, marker=M[k], c=C[k], label=L[k], capsize=2, lw=2.2 if k == "gasw" else 1.2)
    axs[0].axhline(.9, ls="--", c="k", lw=.8); axs[0].set_xscale("log"); axs[0].minorticks_off(); axs[0].set_xticks(n); axs[0].set_xticklabels(n)
    axs[0].set_xlabel("Labelled biomedical calibration queries"); axs[0].set_ylabel("Biomedical coverage"); axs[0].set_ylim(.3, 1.05)
    axs[0].text(25, 1.07, "(a)", fontsize=9)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, ncol=4, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(.5, -.06))
    axs[1].plot(n, [.498, .482, .197, .259, .257], marker="D", c=C["gasw"], lw=2.2)
    axs[1].set_xscale("log"); axs[1].minorticks_off(); axs[1].set_xticks(n); axs[1].set_xticklabels(n)
    axs[1].set_xlabel("Labelled biomedical calibration queries"); axs[1].set_ylabel("GASW-CF biomedical context reduction")
    axs[1].set_ylim(0, .6); axs[1].text(25, .62, "(b)", fontsize=9)
    axs[1].text(27, .40, "25-50 labels: ESS < 20,\nMondrian fallback", fontsize=7)
    fig.tight_layout(rect=(0, .06, 1, 1)); save(fig, 9)


def fig10():
    rows = [("GASW-CF (full)", .928, .897, .412), ("w/o group conditioning", .773, .519, .582),
            ("w/o importance weights", .836, .666, .525), ("w/o domain labels (predicted)", .908, .841, .416),
            ("w/o weight clipping", .897, .833, .457), ("clip at 0.95", .927, .889, .415),
            ("logistic C = 0.1", .894, .801, .457), ("gradient boosting ratio", .899, .822, .459),
            ("E5-small features", .932, .909, .406), ("oracle ratios (reference)", .912, .924, .430),
            ("BM25 only, k = 20", .906, .842, .536), ("BGE only, k = 20", .920, .882, .415),
            ("hybrid, k = 10", .913, .861, .340), ("hybrid, k = 50", .910, .862, .511)]
    y = np.arange(len(rows))[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True)
    axs[0].barh(y + .18, [r[1] for r in rows], .36, color="#9fc5a8", label="All queries")
    axs[0].barh(y - .18, [r[2] for r in rows], .36, color=C["gasw"], label="Biomedical queries")
    axs[0].axvline(.9, ls="--", c="k", lw=.8); axs[0].set_xlim(.4, 1); axs[0].set_xlabel("Universal coverage")
    axs[0].set_yticks(y); axs[0].set_yticklabels([r[0] for r in rows], fontsize=7.5)
    axs[0].legend(fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=2)
    axs[0].text(.25, len(rows) + .1, "(a)", fontsize=9)
    axs[1].barh(y, [r[3] for r in rows], .5, color=C["mond"]); axs[1].set_xlabel("Context reduction (all queries)"); axs[1].set_xlim(0, .7)
    axs[1].text(0, len(rows) + .1, "(b)", fontsize=9)
    fig.tight_layout(); save(fig, 10)


def fig11():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    axs[0].bar(["none", "0.99", "0.95"], [106.3, 229.2, 379.9], color="#e08a2c")
    axs[0].axhline(1400, ls=":", c="k", lw=.8); axs[0].text(0, 1300, "n = 1,400", fontsize=7)
    axs[0].set_xlabel("Clip quantile"); axs[0].set_ylabel("ESS"); axs[0].set_ylim(0, 1500)
    axs[0].text(-.4, 1520, "(a) Cross-domain, AUC 0.963", fontsize=8)
    axs[1].bar(["Biomedical\n(n = 454)", "General\n(n = 823)"], [144.8, 221.1], color=C["mond"])
    axs[1].set_ylabel("ESS"); axs[1].text(-.4, 236, "(b) Within-domain (E5)", fontsize=8)
    v = ["clip .99", "no clip", "clip .95", "C = 0.1", "boosting"]
    axs[2].bar(v, [36.0, 26.7, 44.9, 84.1, 56.1], color=C["gasw"]); axs[2].axhline(20, ls="--", c="r", lw=.8)
    axs[2].set_ylabel("ESS (biomedical, n = 100)"); axs[2].tick_params(axis="x", labelsize=7, rotation=30)
    axs[2].text(-.5, 92, "(c) GASW-CF variants (E6)", fontsize=8)
    fig.tight_layout(); save(fig, 11)


if __name__ == "__main__":
    import os; os.makedirs(OUT, exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, fig11):
        f()
    print("ok")
