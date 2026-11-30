"""Experiments E1-E10 and ablations. Every method sees identical test sets within a seed
(sampling RNG depends only on seed + scenario name), and calibration never reads test labels."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from src.config import CONFIG, DOMAIN
from src.conformal.engine import (CandidateSet, group_weights, make_dr, q_group_weighted, q_marginal, q_mondrian,
                                  q_weighted, sample_mix, summarize)
from src.conformal.core import effective_sample_size
from src.utils import get_logger, short_hash

log = get_logger()
GEN = ["hotpotqa_distractor", "msmarco_passage"]; BIO = ["beir_scifact", "beir_nfcorpus"]


@dataclass
class Ctx:
    queries: pd.DataFrame            # qid, dataset, domain, n_rel_total (fixed order)
    base: pd.DataFrame               # qid, dataset, base
    roles: pd.DataFrame              # seed, qid, dataset, role
    emb: Dict[str, np.ndarray]       # model tag -> (n_q, d) aligned with queries
    cs: Dict[str, CandidateSet]      # retrieval key -> CandidateSet (same query order)

    def __post_init__(self):
        self.pos = pd.Series(np.arange(len(self.queries)), index=self.queries["qid"].values)
        self.ds = self.queries["dataset"].to_numpy(); self.dom = self.queries["domain"].to_numpy()
        pt = self.base[self.base["base"] == "proper_train"]
        self.pt = {d: self.pos.loc[g["qid"]].to_numpy() for d, g in pt.groupby("dataset")}

    def role_ids(self, seed: int, role: str) -> Dict[str, np.ndarray]:
        r = self.roles[(self.roles["seed"] == seed) & (self.roles["role"] == role)]
        return {d: self.pos.loc[g["qid"]].to_numpy() for d, g in r.groupby("dataset")}


def _rng(seed, name):
    return np.random.default_rng([seed, int(short_hash(name, 8), 16)])


def _rows(rep, alpha, meta, groups=("domain", "dataset")):
    out = [summarize(rep, alpha)]
    for g in groups:
        out.append(summarize(rep, alpha, by=g))
    df = pd.concat(out, ignore_index=True)
    for k, v in meta.items():
        df[k] = v
    return df


def _eval(ctx, key, target, alpha, cal, test, Q, meta):
    cs = ctx.cs[key]
    rep = cs.evaluate(test, Q)
    df = _rows(rep, alpha, {**meta, "retrieval": key, "target": target, "alpha": alpha})
    if target == "existential":
        df["coverage_universal_at_threshold"] = df["coverage"]; df["coverage"] = df["coverage_existential"]
        df["coverage_deviation"] = df["coverage"] - (1 - alpha); df["coverage_gap"] = (1 - alpha - df["coverage"]).clip(lower=0)
    return df


# ======================================================================= E1-E3 + E2 weighting
def run_e1_e3(ctx: Ctx, seed: int, keys=("hybrid@20",), targets=("universal", "existential")):
    res, diag = [], []
    cal, test = ctx.role_ids(seed, "calibration"), ctx.role_ids(seed, "test")
    cg, tg = np.concatenate([cal[d] for d in GEN]), np.concatenate([test[d] for d in GEN])
    cb, tb = np.concatenate([cal[d] for d in BIO]), np.concatenate([test[d] for d in BIO])
    X = ctx.emb["bge"]
    src = np.concatenate([ctx.pt[d] for d in GEN]); tgt = np.concatenate([ctx.pt[d] for d in BIO])
    W = {}
    for clip in (None, 0.99, 0.95):
        dr = make_dr("logistic", clip).fit(X[src], X[tgt], seed=seed)
        wc, wt = dr.weights(X[cg]), dr.weights(X[tb])
        W[clip] = (wc, wt)
        diag.append({"experiment": "E2", "seed": seed, "clip": str(clip), "domain_auc": dr.auc_,
                     "ess_cal": effective_sample_size(wc), "n_cal": len(cg),
                     "w_max_over_mean": float(wc.max() / wc.mean()),
                     "median_test_mass": float(np.median(wt / (wc.sum() + wt)))})
    for key in keys:
        for target in targets:
            S = ctx.cs[key].S(target)
            for a in CONFIG["alphas"]:
                res.append(_eval(ctx, key, target, a, cg, tg, q_marginal(S[cg], len(tg), a),
                                 {"experiment": "E1_in_domain_general", "method": "marginal_general_cal", "seed": seed}))
                res.append(_eval(ctx, key, target, a, cg, tb, q_marginal(S[cg], len(tb), a),
                                 {"experiment": "E2_cross_domain", "method": "marginal_general_cal", "seed": seed}))
                for clip, (wc, wt) in W.items():
                    Sc = S[cg]; nv = ~np.isnan(Sc)
                    Q = q_weighted(Sc, wc, wt, a)
                    res.append(_eval(ctx, key, target, a, cg, tb, Q,
                                     {"experiment": "E2_cross_domain", "method": f"weighted_zero_label_clip{clip}", "seed": seed}))
                res.append(_eval(ctx, key, target, a, cb, tb, q_marginal(S[cb], len(tb), a),
                                 {"experiment": "E3_biomedical_cal", "method": "marginal_bio_cal", "seed": seed}))
    return pd.concat(res, ignore_index=True), pd.DataFrame(diag)


# ======================================================================= E4 group-conditional
def domain_classifier(ctx: Ctx, seed: int):
    from sklearn.linear_model import LogisticRegression
    idx = np.concatenate(list(ctx.pt.values()))
    clf = LogisticRegression(max_iter=2000, random_state=seed).fit(ctx.emb["bge"][idx], ctx.dom[idx])
    return clf.predict(ctx.emb["bge"])


def run_e4(ctx: Ctx, seed: int, pred_dom, keys=("hybrid@20",), targets=("universal", "existential")):
    res = []
    cal, test = ctx.role_ids(seed, "calibration"), ctx.role_ids(seed, "test")
    c = np.concatenate(list(cal.values())); t = np.concatenate(list(test.values()))
    for key in keys:
        for target in targets:
            S = ctx.cs[key].S(target)
            for a in CONFIG["alphas"]:
                m = {"experiment": "E4_group_conditional", "seed": seed}
                res.append(_eval(ctx, key, target, a, c, t, q_marginal(S[c], len(t), a), {**m, "method": "marginal_pooled"}))
                res.append(_eval(ctx, key, target, a, c, t, q_mondrian(S[c], ctx.dom[c], ctx.dom[t], a), {**m, "method": "mondrian_domain"}))
                res.append(_eval(ctx, key, target, a, c, t, q_mondrian(S[c], ctx.ds[c], ctx.ds[t], a), {**m, "method": "mondrian_dataset"}))
                res.append(_eval(ctx, key, target, a, c, t, q_mondrian(S[c], pred_dom[c], pred_dom[t], a), {**m, "method": "mondrian_predicted_domain"}))
    return pd.concat(res, ignore_index=True)


# ======================================================================= scenario builder (E5-E8)
def realistic_scenario(ctx: Ctx, seed: int, n_bio: int, name="E6"):
    sc = CONFIG["scenario"]; rng = _rng(seed, f"{name}-{n_bio}")
    cal, test = ctx.role_ids(seed, "calibration"), ctx.role_ids(seed, "test")
    c_gen = sample_mix(cal, sc["cal_mix_gen"], rng)
    c_bio = sample_mix(cal, sc["cal_mix_bio"], rng, n=n_bio)
    t_gen = sample_mix(test, sc["test_mix_gen"], rng); t_bio = sample_mix(test, sc["test_mix_bio"], rng)
    n_t = min(len(t_gen), len(t_bio)); t_gen = rng.choice(t_gen, n_t, replace=False); t_bio = rng.choice(t_bio, n_t, replace=False)
    # unlabeled proper-train samples representing calibration and deployment laws per domain
    s_gen = sample_mix(ctx.pt, sc["cal_mix_gen"], rng); s_bio = sample_mix(ctx.pt, sc["cal_mix_bio"], rng)
    u_gen = sample_mix(ctx.pt, sc["test_mix_gen"], rng); u_bio = sample_mix(ctx.pt, sc["test_mix_bio"], rng)
    c = np.concatenate([c_gen, c_bio]); t = np.concatenate([t_gen, t_bio])
    # pooled (domain-agnostic) source sample mirrors the calibration domain proportions
    m_bio = max(10, int(round(len(s_gen) * len(c_bio) / max(len(c_gen), 1))))
    s_pool = np.concatenate([s_gen, rng.choice(s_bio, min(m_bio, len(s_bio)), replace=False)])
    u_pool = np.concatenate([u_gen[: min(len(u_gen), len(u_bio))], u_bio[: min(len(u_gen), len(u_bio))]])
    # oracle (known) within-domain mixture ratios pi_test / pi_cal
    def oracle(idx):
        w = np.ones(len(idx))
        for d, dom in DOMAIN.items():
            mixc = sc["cal_mix_gen"] if dom == "general" else sc["cal_mix_bio"]
            mixt = sc["test_mix_gen"] if dom == "general" else sc["test_mix_bio"]
            w[ctx.ds[idx] == d] = mixt[d] / mixc[d]
        return w
    return dict(c=c, t=t, src={"general": s_gen, "biomedical": s_bio}, tgt={"general": u_gen, "biomedical": u_bio},
                s_pool=s_pool, u_pool=u_pool, oracle_c=oracle(c), oracle_t=oracle(t))


def _gasw_variants(ctx, sc, seed, groups_c, groups_t, emb="bge", variants=None):
    X = ctx.emb[emb]
    src = {g: X[i] for g, i in sc["src"].items()}; tgt = {g: X[i] for g, i in sc["tgt"].items()}
    out, diag = {}, []
    for name, (clip, kind) in (variants or {"gasw": (0.99, "logistic")}).items():
        wc, wt, d = group_weights(groups_c, X[sc["c"]], groups_t, X[sc["t"]], src, tgt, clip=clip, dr_kind=kind, seed=seed)
        out[name] = (wc, wt); diag += [{**x, "variant": name, "seed": seed} for x in d]
    return out, diag


def run_e6(ctx: Ctx, seed: int, pred_dom, n_bio=None, keys=("hybrid@20",), targets=("universal", "existential"),
           ablations=True, experiment="E6_combined"):
    n_bio = n_bio or CONFIG["scenario"]["bio_label_budget"]
    sc = realistic_scenario(ctx, seed, n_bio); c, t = sc["c"], sc["t"]
    gc, gt = ctx.dom[c], ctx.dom[t]
    variants = {"gasw": (0.99, "logistic")}
    if ablations:
        variants.update({"gasw_noclip": (None, "logistic"), "gasw_clip0.95": (0.95, "logistic"),
                         "gasw_logisticC0.1": (0.99, "logistic_C0.1"), "gasw_hgb": (0.99, "hgb")})
    W, diag = _gasw_variants(ctx, sc, seed, gc, gt, variants=variants)
    extra = {}
    if ablations:
        # no domain information: groups from a label-free domain classifier
        pc, pt_ = pred_dom[c], pred_dom[t]
        Wp, d2 = _gasw_variants(ctx, sc, seed, pc, pt_); extra["gasw_predicted_domain"] = (pc, pt_, *Wp["gasw"])
        if "e5" in ctx.emb:
            We, d3 = _gasw_variants(ctx, sc, seed, gc, gt, emb="e5"); extra["gasw_e5_features"] = (gc, gt, *We["gasw"]); d2 += d3
        diag += d2
    X = ctx.emb["bge"]
    drg = make_dr("logistic", 0.99).fit(X[sc["s_pool"]], X[sc["u_pool"]], seed=seed)
    wgc, wgt = drg.weights(X[c]), drg.weights(X[t])
    diag.append({"group": "ALL", "variant": "weighted_global", "seed": seed, "domain_auc": drg.auc_,
                 "ess_cal": effective_sample_size(wgc), "n_cal": len(c)})
    res = []
    for key in keys:
        for target in targets:
            S = ctx.cs[key].S(target); Sc = S[c]
            for a in CONFIG["alphas"]:
                m = {"experiment": experiment, "seed": seed, "n_bio_labels": n_bio}
                E = lambda Q, name: res.append(_eval(ctx, key, target, a, c, t, Q, {**m, "method": name}))
                E(q_marginal(Sc, len(t), a), "marginal_pooled")
                E(q_mondrian(Sc, gc, gt, a), "mondrian_domain")
                E(q_weighted(Sc, wgc, wgt, a), "weighted_global")
                for name, (wc, wt) in W.items():
                    E(q_group_weighted(Sc, gc, gt, wc, wt, a, ess_min=CONFIG["ess_min"])[0], name)
                if ablations:
                    wc, wt = W["gasw"]
                    E(q_group_weighted(Sc, gc, gt, wc, wt, a, ess_min=0)[0], "gasw_no_ess_fallback")
                    E(q_group_weighted(Sc, gc, gt, sc["oracle_c"], sc["oracle_t"], a)[0], "gasw_oracle_weights")
                    E(q_mondrian(Sc, ctx.ds[c], ctx.ds[t], a), "mondrian_dataset_oracle_groups")
                    for name, (g1, g2, wc, wt) in extra.items():
                        E(q_group_weighted(Sc, g1, g2, wc, wt, a, ess_min=CONFIG["ess_min"])[0], name)
    return pd.concat(res, ignore_index=True), pd.DataFrame(diag)


# ======================================================================= E5 within-domain mixture shift
def run_e5(ctx: Ctx, seed: int, keys=("hybrid@20",)):
    sc = CONFIG["scenario"]; res, diag = [], []
    cal, test = ctx.role_ids(seed, "calibration"), ctx.role_ids(seed, "test")
    X = ctx.emb["bge"]
    for dom, cm, tm in (("biomedical", sc["cal_mix_bio"], sc["test_mix_bio"]), ("general", sc["cal_mix_gen"], sc["test_mix_gen"])):
        rng = _rng(seed, f"E5-{dom}")
        c = sample_mix(cal, cm, rng); t = sample_mix(test, tm, rng)
        s = sample_mix(ctx.pt, cm, rng); u = sample_mix(ctx.pt, tm, rng)
        dr = make_dr("logistic", 0.99).fit(X[s], X[u], seed=seed); wc, wt = dr.weights(X[c]), dr.weights(X[t])
        oc = np.array([cm[d] for d in ctx.ds[c]]); ot = np.array([cm[d] for d in ctx.ds[t]])
        woc = np.array([tm[d] / cm[d] for d in ctx.ds[c]]); wot = np.array([tm[d] / cm[d] for d in ctx.ds[t]])
        diag.append({"experiment": "E5", "domain": dom, "seed": seed, "domain_auc": dr.auc_, "ess_cal": effective_sample_size(wc),
                     "n_cal": len(c), "n_test": len(t)})
        for key in keys:
            S = ctx.cs[key].S("universal"); Sc = S[c]
            for a in CONFIG["alphas"]:
                m = {"experiment": f"E5_mixture_shift_{dom}", "seed": seed}
                E = lambda Q, name: res.append(_eval(ctx, key, "universal", a, c, t, Q, {**m, "method": name}))
                E(q_marginal(Sc, len(t), a), "marginal")
                E(q_weighted(Sc, wc, wt, a), "weighted_estimated")
                E(q_weighted(Sc, woc, wot, a), "weighted_oracle")
                E(q_mondrian(Sc, ctx.ds[c], ctx.ds[t], a), "mondrian_dataset")
    return pd.concat(res, ignore_index=True), pd.DataFrame(diag)


# ======================================================================= E8 shift severity
def run_e8(ctx: Ctx, seed: int, key="hybrid@20"):
    sc = CONFIG["scenario"]; res = []
    cal, test = ctx.role_ids(seed, "calibration"), ctx.role_ids(seed, "test")
    rng = _rng(seed, "E8")
    cg = np.concatenate([cal[d] for d in GEN])
    cb = rng.choice(np.concatenate([cal[d] for d in BIO]), sc["bio_label_budget"], replace=False)
    tg_all = np.concatenate([test[d] for d in GEN]); tb_all = np.concatenate([test[d] for d in BIO])
    S = ctx.cs[key].S("universal"); c = np.concatenate([cg, cb])
    n_tot = min(sc["n_test_shift"], len(tg_all), len(tb_all))
    for p in sc["shift_fractions"]:
        nb = int(round(p * n_tot)); ng = n_tot - nb
        t = np.concatenate([rng.choice(tg_all, ng, replace=False), rng.choice(tb_all, nb, replace=False)])
        for a in CONFIG["alphas"]:
            m = {"experiment": "E8_shift_severity", "seed": seed, "bio_fraction": p}
            E = lambda Q, cc, name: res.append(_eval(ctx, key, "universal", a, cc, t, Q, {**m, "method": name}))
            E(q_marginal(S[cg], len(t), a), cg, "marginal_general_cal")
            E(q_marginal(S[c], len(t), a), c, "marginal_pooled")
            E(q_mondrian(S[c], ctx.dom[c], ctx.dom[t], a), c, "mondrian_domain")
    return pd.concat(res, ignore_index=True)


# ======================================================================= E9 score / covariate shift
def run_e9(ctx: Ctx, seed: int = 0, key="hybrid@20"):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict
    cal = ctx.role_ids(seed, "calibration"); cs = ctx.cs[key]
    ref = np.concatenate([cal[d] for d in GEN]); Sref = cs.S_U[ref]; Sref = Sref[~np.isnan(Sref)]
    ce_ref = cs.score[np.isin(cs.cq, ref)]
    X = ctx.emb["bge"]; rows = []
    gen_pt = np.concatenate([ctx.pt[d] for d in GEN])
    for d in GEN + BIO:
        idx = cal[d]; S = cs.S_U[idx]; S = S[~np.isnan(S)]; ce = cs.score[np.isin(cs.cq, idx)]
        ks = stats.ks_2samp(S, Sref); ksce = stats.ks_2samp(ce, ce_ref)
        auc = np.nan
        if d not in GEN:
            Z = np.vstack([X[gen_pt], X[ctx.pt[d]]]); y = np.r_[np.zeros(len(gen_pt)), np.ones(len(ctx.pt[d]))]
            pr = cross_val_predict(LogisticRegression(max_iter=2000), Z, y, cv=5, method="predict_proba")[:, 1]
            auc = roc_auc_score(y, pr)
        rows.append({"dataset": d, "domain": DOMAIN[d], "n_nonvacuous": len(S),
                     "nonconformity_mean": S.mean(), "nonconformity_q90": np.quantile(S, 0.9),
                     "ks_nonconformity_vs_general": ks.statistic, "ks_pvalue": ks.pvalue,
                     "w1_nonconformity_vs_general": stats.wasserstein_distance(S, Sref),
                     "ks_ce_scores_vs_general": ksce.statistic, "w1_ce_scores_vs_general": stats.wasserstein_distance(ce, ce_ref),
                     "domain_auc_vs_general": auc, "mmd_rbf_vs_general": mmd_rbf(X[ctx.pt[d]], X[gen_pt], seed)})
    return pd.DataFrame(rows)


def mmd_rbf(A, B, seed=0, n=500):
    rng = np.random.default_rng(seed)
    A = A[rng.choice(len(A), min(n, len(A)), replace=False)]; B = B[rng.choice(len(B), min(n, len(B)), replace=False)]
    Z = np.vstack([A, B]); sq = (Z ** 2).sum(1); D = sq[:, None] + sq[None] - 2 * Z @ Z.T
    sigma2 = np.median(D[D > 0]); K = np.exp(-D / sigma2)
    na = len(A); Kaa, Kbb, Kab = K[:na, :na], K[na:, na:], K[:na, na:]
    return float(Kaa.mean() + Kbb.mean() - 2 * Kab.mean())
