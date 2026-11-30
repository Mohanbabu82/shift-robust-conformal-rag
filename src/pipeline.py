"""Stage functions 01-17. Each stage reads the previous stages' saved outputs and writes its own,
so any stage can be re-run independently (Kaggle session-friendly)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CONFIG, DOMAIN, PATHS, dump_config, ensure_dirs
from src.utils import device, get_logger, save_df, save_json, set_seed, timer

log = get_logger()
P = {k: Path(v) for k, v in PATHS.items()}
DS = ["hotpotqa_distractor", "msmarco_passage", "beir_scifact", "beir_nfcorpus"]


def _dsfile(name, kind):
    return P["datasets"] / f"{name}__{kind}.parquet"


# ------------------------------------------------------------------ 01-02 data
def stage01_download(names=DS):
    from src.data.loaders import LOADERS
    ensure_dirs(); dump_config(); set_seed(CONFIG["master_seed"]); reports = {}
    for n in names:
        with timer(f"download {n}"):
            Q, D, R, info = LOADERS[n](CONFIG["max_queries_per_dataset"], CONFIG["master_seed"])
        (P["datasets"] / "raw_frames").mkdir(parents=True, exist_ok=True)
        for kind, df in (("queries", Q), ("corpus", D), ("qrels", R)):
            df.to_parquet(P["datasets"] / "raw_frames" / f"{n}__{kind}.parquet", index=False)
        reports[n] = {**info, "raw_queries": len(Q), "raw_docs": len(D), "raw_qrels": len(R)}
        log.info(f"{n}: {reports[n]}")
    save_json(reports, "stage01_download_report.json")
    return reports


def stage02_harmonise(names=DS):
    from src.data.loaders import dataset_statistics, harmonise
    stats_rows, reps = [], {}
    for n in names:
        rd = lambda k: pd.read_parquet(P["datasets"] / "raw_frames" / f"{n}__{k}.parquet")
        Q, D, R, rep = harmonise(n, rd("queries"), rd("corpus"), rd("qrels"), {})
        for kind, df in (("queries", Q), ("corpus", D), ("qrels", R)):
            df.to_parquet(_dsfile(n, kind), index=False)
        reps[n] = rep; stats_rows.append(dataset_statistics(Q, D, R, n))
    st = pd.DataFrame(stats_rows); save_df(st, "dataset_statistics.csv"); save_json(reps, "stage02_validation_report.json")
    return st


def load_all():
    Q = pd.concat([pd.read_parquet(_dsfile(n, "queries")) for n in DS], ignore_index=True)
    D = pd.concat([pd.read_parquet(_dsfile(n, "corpus")) for n in DS], ignore_index=True)
    R = pd.concat([pd.read_parquet(_dsfile(n, "qrels")) for n in DS], ignore_index=True)
    return Q, D, R


# ------------------------------------------------------------------ 03 splits
def stage03_splits():
    from src.data.splits import base_split, check_leakage, seed_splits
    Q, D, R = load_all()
    Q = Q.sort_values(["dataset", "qid"]).reset_index(drop=True)
    rel = R[R["rel"] >= CONFIG["relevance_threshold"]]
    Q["n_rel_total"] = Q["qid"].map(rel.groupby("qid").size()).fillna(0).astype(int)
    Q[["qid", "dataset", "domain", "text", "n_rel_total"]].to_parquet(P["manifests"] / "query_master.parquet", index=False)
    base = base_split(Q, CONFIG["master_seed"]); roles = seed_splits(base, CONFIG["seeds"])
    leak = check_leakage(Q, base, roles)
    base.to_csv(P["manifests"] / "base_split_manifest.csv", index=False)
    roles.to_csv(P["manifests"] / "seed_split_manifest.csv", index=False)
    roles[roles["role"] == "calibration"].to_csv(P["manifests"] / "calibration_id_manifest.csv", index=False)
    roles[roles["role"] == "test"].to_csv(P["manifests"] / "test_id_manifest.csv", index=False)
    summ = base.groupby(["dataset", "base"]).size().unstack(fill_value=0)
    save_json({"leakage_checks": leak, "base_counts": summ.to_dict()}, "stage03_split_report.json")
    return summ, leak


def query_master():
    return pd.read_parquet(P["manifests"] / "query_master.parquet")


# ------------------------------------------------------------------ 04-06 retrieval
def stage04_bm25():
    from src.retrieval.retrievers import bm25_retrieve
    Q = query_master(); _, D, _ = load_all()
    with timer("bm25"):
        run = bm25_retrieve(Q, D, CONFIG["fusion_depth"])
    run.to_parquet(P["scores"] / "run_bm25.parquet", index=False)
    return run


def stage05_dense():
    from src.retrieval.retrievers import dense_retrieve
    Q = query_master(); _, D, _ = load_all(); out = {}
    for tag, model in (("bge", CONFIG["models"]["dense_candidates"][0]), ("e5", CONFIG["models"]["dense_candidates"][1])):
        with timer(f"dense {tag} on {device()}"):
            run, qe = dense_retrieve(Q, D, model, CONFIG["fusion_depth"], tag)
        run.to_parquet(P["scores"] / f"run_dense_{tag}.parquet", index=False)
        np.save(P["embeddings"] / f"query_emb_{tag}.npy", np.stack([qe[q] for q in Q["qid"]]))
        out[tag] = run
    return out


def stage06_hybrid():
    from src.retrieval.retrievers import retrieval_metrics, rrf_fuse
    Q = query_master(); _, _, R = load_all()
    bm = pd.read_parquet(P["scores"] / "run_bm25.parquet"); bg = pd.read_parquet(P["scores"] / "run_dense_bge.parquet")
    e5 = pd.read_parquet(P["scores"] / "run_dense_e5.parquet")
    hy = rrf_fuse([bm, bg], CONFIG["k_max"], CONFIG["rrf_k"]); hy.to_parquet(P["scores"] / "run_hybrid.parquet", index=False)
    rows = []
    dsmap = Q.set_index("qid")["dataset"]
    for name, run in (("bm25", bm), ("dense_bge", bg), ("dense_e5", e5), ("hybrid_bm25+bge_rrf", hy)):
        run = run[run["rank"] <= CONFIG["k_max"]]
        for ds in DS:
            qs = set(Q.loc[Q["dataset"] == ds, "qid"])
            m = retrieval_metrics(run[run["qid"].isin(qs)], R[R["qid"].isin(qs)])
            rows.append({"retriever": name, "dataset": ds, "domain": DOMAIN[ds], **m})
    perf = pd.DataFrame(rows); save_df(perf, "retrieval_performance.csv")
    return perf


# ------------------------------------------------------------------ 07 scoring
KEYS = {"hybrid": ("run_hybrid.parquet", 50), "bm25": ("run_bm25.parquet", 20),
        "dense_bge": ("run_dense_bge.parquet", 20), "dense_e5": ("run_dense_e5.parquet", 20)}


def stage07_scoring():
    from src.retrieval.scoring import score_pairs, token_lengths
    Q = query_master(); _, D, R = load_all()
    runs = {k: pd.read_parquet(P["scores"] / f)[lambda d, kk=k: d["rank"] <= KEYS[kk][1]] for k, (f, _) in KEYS.items()}
    pairs = pd.concat([r[["qid", "docid"]] for r in runs.values()]).drop_duplicates().reset_index(drop=True)
    log.info(f"unique (query, doc) pairs to score: {len(pairs)} on {device()}")
    with timer("cross-encoder"):
        ce = score_pairs(pairs, Q, D, P["scores"] / "ce_scores.parquet")
    with timer("token lengths"):
        tl = token_lengths(D)
    allc = []
    for k, run in runs.items():
        c = run.merge(ce, on=["qid", "docid"], how="left")
        assert c["ce_score"].notna().all(), f"missing CE scores for {k}"
        c = c.merge(R[["qid", "docid", "rel"]], on=["qid", "docid"], how="left")
        c["rel"] = c["rel"].fillna(0).astype(int)
        c["label"] = c["rel"] >= CONFIG["relevance_threshold"]
        c["n_tokens"] = c["docid"].map(tl).astype(int)
        c["retrieval"] = k
        c.to_parquet(P["scores"] / f"cands_{k}.parquet", index=False); allc.append(c)
    allc = pd.concat(allc, ignore_index=True)
    save_df(allc[["retrieval", "qid", "docid", "rank", "score", "ce_score", "rel", "label", "n_tokens"]], "relevance_scores.csv")
    # scorer quality per dataset (AUC of CE score for relevance among retrieved candidates)
    from sklearn.metrics import roc_auc_score
    hy = allc[(allc["retrieval"] == "hybrid") & (allc["rank"] <= 20)].merge(Q[["qid", "dataset"]], on="qid")
    sq = [{"dataset": d, "ce_auc_top20": roc_auc_score(g["label"], g["ce_score"]) if g["label"].nunique() > 1 else np.nan,
           "positive_rate_top20": g["label"].mean()} for d, g in hy.groupby("dataset")]
    save_df(pd.DataFrame(sq), "scorer_quality.csv")
    return pd.DataFrame(sq)


# ------------------------------------------------------------------ context for experiments
def load_ctx():
    from src.conformal.engine import CandidateSet
    from src.experiments import Ctx
    Q = query_master()
    base = pd.read_csv(P["manifests"] / "base_split_manifest.csv"); roles = pd.read_csv(P["manifests"] / "seed_split_manifest.csv")
    emb = {t: np.load(P["embeddings"] / f"query_emb_{t}.npy") for t in ("bge", "e5") if (P["embeddings"] / f"query_emb_{t}.npy").exists()}
    cs = {}
    hy = pd.read_parquet(P["scores"] / "cands_hybrid.parquet")
    for k in (10, 20, 50):
        cs[f"hybrid@{k}"] = CandidateSet.build(hy, Q, k)
    for k in ("bm25", "dense_bge", "dense_e5"):
        cs[f"{k}@20"] = CandidateSet.build(pd.read_parquet(P["scores"] / f"cands_{k}.parquet"), Q, 20)
    return Ctx(queries=Q[["qid", "dataset", "domain", "n_rel_total"]], base=base, roles=roles, emb=emb, cs=cs)


def _seeds(seeds):
    return CONFIG["seeds"] if seeds is None else seeds


# ------------------------------------------------------------------ 08 / 10 marginal + weighted (E1-E3, E5)
def stage08_marginal(seeds=None):
    from src.experiments import run_e1_e3
    ctx = load_ctx(); res, diag = [], []
    for s in _seeds(seeds):
        r, d = run_e1_e3(ctx, s); res.append(r); diag.append(d)
    res = pd.concat(res, ignore_index=True); diag = pd.concat(diag, ignore_index=True)
    save_df(res[~res["method"].str.startswith("weighted")], "marginal_cp_results.csv")
    res[res["method"].str.startswith("weighted")].to_csv(P["results"] / "_e2_weighted.csv", index=False)
    diag.to_csv(P["results"] / "_e2_weight_diagnostics.csv", index=False)
    return res


def stage09_group(seeds=None):
    from src.experiments import domain_classifier, run_e4
    ctx = load_ctx(); res = []
    for s in _seeds(seeds):
        res.append(run_e4(ctx, s, domain_classifier(ctx, s)))
    res = pd.concat(res, ignore_index=True); save_df(res, "group_conditional_results.csv"); return res


def stage10_weighted(seeds=None):
    from src.experiments import run_e5
    ctx = load_ctx(); res, diag = [], []
    for s in _seeds(seeds):
        r, d = run_e5(ctx, s); res.append(r); diag.append(d)
    e2 = pd.read_csv(P["results"] / "_e2_weighted.csv")
    res = pd.concat([e2] + res, ignore_index=True); save_df(res, "weighted_cp_results.csv")
    diag = pd.concat([pd.read_csv(P["results"] / "_e2_weight_diagnostics.csv")] + diag, ignore_index=True)
    save_df(diag, "weight_diagnostics_E2_E5.csv")
    return res


# ------------------------------------------------------------------ 11 proposed (E6)
def stage11_proposed(seeds=None):
    from src.experiments import domain_classifier, run_e6
    ctx = load_ctx(); res, diag = [], []
    for s in _seeds(seeds):
        with timer(f"E6 seed {s}"):
            r, d = run_e6(ctx, s, domain_classifier(ctx, s)); res.append(r); diag.append(d)
    res = pd.concat(res, ignore_index=True); save_df(res, "proposed_method_results.csv")
    save_df(pd.concat(diag, ignore_index=True), "weight_diagnostics_E6.csv")
    return res


# ------------------------------------------------------------------ 12 shift (E8, E9)
def stage12_shift(seeds=None):
    from src.experiments import run_e8, run_e9
    ctx = load_ctx()
    res = pd.concat([run_e8(ctx, s) for s in _seeds(seeds)], ignore_index=True); save_df(res, "domain_shift_results.csv")
    sh = run_e9(ctx, 0); save_df(sh, "score_shift_statistics.csv")
    return res, sh


# ------------------------------------------------------------------ 13 ablations + sensitivity
def stage13_ablation(seeds=None):
    from src.experiments import domain_classifier, run_e6
    ctx = load_ctx(); sens, abl = [], []
    for s in _seeds(seeds):
        pdm = domain_classifier(ctx, s)
        for nb in CONFIG["scenario"]["bio_label_budgets"]:
            r, _ = run_e6(ctx, s, pdm, n_bio=nb, targets=("universal",), ablations=False, experiment="E7_calibration_size")
            sens.append(r)
        r, _ = run_e6(ctx, s, pdm, keys=("bm25@20", "dense_bge@20", "dense_e5@20", "hybrid@10", "hybrid@50"),
                      targets=("universal",), ablations=False, experiment="ABL_retrieval")
        abl.append(r)
    sens = pd.concat(sens, ignore_index=True); abl = pd.concat(abl, ignore_index=True)
    save_df(sens, "sensitivity_results.csv")
    # method-level ablations come from E6 variants; retrieval ablations from ABL_retrieval
    e6 = pd.read_csv(P["results"] / "proposed_method_results.csv")
    e6 = e6[e6["target"] == "universal"]
    save_df(pd.concat([e6, abl], ignore_index=True), "ablation_results.csv")
    return sens, abl


# ------------------------------------------------------------------ 14 statistics
def stage14_statistics():
    from src.statistics.analysis import aggregate, paired_tests
    files = {"marginal": "marginal_cp_results.csv", "group": "group_conditional_results.csv", "weighted": "weighted_cp_results.csv",
             "proposed": "proposed_method_results.csv", "shift": "domain_shift_results.csv", "sensitivity": "sensitivity_results.csv",
             "ablation": "ablation_results.csv"}
    aggs = {}
    for k, f in files.items():
        df = pd.read_csv(P["results"] / f)
        extra = [c for c in ("bio_fraction", "n_bio_labels") if c in df.columns]
        aggs[k] = aggregate(df, extra); aggs[k].to_csv(P["results"] / f.replace(".csv", "_aggregated.csv"), index=False)
    e6 = pd.read_csv(P["results"] / "proposed_method_results.csv")
    tests = paired_tests(e6, "E6_combined", "gasw", ["marginal_pooled", "mondrian_domain", "weighted_global"], groups=DS)
    e4 = pd.read_csv(P["results"] / "group_conditional_results.csv")
    tests4 = paired_tests(e4, "E4_group_conditional", "mondrian_domain", ["marginal_pooled"], groups=DS)
    allt = pd.concat([tests, tests4], ignore_index=True)
    from src.statistics.analysis import holm
    allt["p_holm_global"] = holm(allt["wilcoxon_p"].to_numpy())
    save_df(allt, "statistical_comparisons.csv")
    return aggs, allt


# ------------------------------------------------------------------ 15 downstream (optional)
def stage15_downstream():
    from src.downstream import run_downstream
    return run_downstream()


# ------------------------------------------------------------------ 16 figures + tables
def stage16_figures():
    from src.visualization.figures import make_all
    return make_all()


# ------------------------------------------------------------------ 17 audit
def stage17_audit():
    from src.audit import run_audit
    return run_audit()
