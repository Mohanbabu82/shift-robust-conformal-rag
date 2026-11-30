import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.conformal.core import conformal_quantile, weighted_conformal_quantile
from src.conformal.engine import (CandidateSet, q_group_weighted, q_mondrian, q_weighted, sample_mix, summarize)
from src.data.splits import base_split, check_leakage, seed_splits
from src.retrieval.retrievers import BM25, retrieval_metrics, rrf_fuse, tokenize, topk


def test_bm25_matches_formula():
    docs = ["apple banana apple", "banana cherry", "cherry cherry cherry date"]
    m = BM25(k1=1.2, b=0.75).fit(docs)
    toks = [tokenize(d) for d in docs]; N = 3; avg = np.mean([len(t) for t in toks])
    def ref(q):
        out = []
        for t in toks:
            s = 0.0
            for w in tokenize(q):
                df = sum(w in x for x in toks); tf = t.count(w)
                if df == 0:
                    continue
                idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
                s += idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * len(t) / avg))
            out.append(s)
        return np.array(out)
    for q in ["apple", "banana cherry", "date unknownword"]:
        assert np.allclose(m.scores(q), ref(q))
    assert np.allclose(m.scores("zzz"), 0)


def test_topk_and_rrf():
    s = np.array([0.1, 0.9, 0.5, 0.7]); assert list(topk(s, 2)) == [1, 3]
    r1 = pd.DataFrame({"qid": "q", "docid": ["a", "b", "c"], "rank": [1, 2, 3]})
    r2 = pd.DataFrame({"qid": "q", "docid": ["b", "a", "d"], "rank": [1, 2, 3]})
    f = rrf_fuse([r1, r2], depth=3, k=60)
    assert set(f["docid"][:2]) == {"a", "b"} and len(f) == 3 and list(f["rank"]) == [1, 2, 3]


def test_retrieval_metrics():
    run = pd.DataFrame({"qid": "q", "docid": ["x", "a", "y", "b"], "rank": [1, 2, 3, 4]})
    R = pd.DataFrame({"qid": "q", "docid": ["a", "b", "c"], "rel": [2, 1, 1]})
    m = retrieval_metrics(run, R)
    assert m["recall@5"] == pytest.approx(2 / 3) and m["mrr"] == pytest.approx(0.5)
    dcg = 3 / np.log2(3) + 1 / np.log2(5); idcg = 3 + 1 / np.log2(3) + 1 / np.log2(4)
    assert m["ndcg@10"] == pytest.approx(dcg / idcg)


def test_vectorised_weighted_matches_scalar():
    rng = np.random.default_rng(0)
    S = rng.normal(size=300); S[::17] = np.nan; w = rng.exponential(size=300); wt = rng.exponential(size=50)
    for a in (0.05, 0.1, 0.2):
        v = q_weighted(S, w, wt, a)
        m = ~np.isnan(S)
        ref = [weighted_conformal_quantile(S[m], w[m], t, a) for t in wt]
        assert np.allclose(v, ref)
        assert np.allclose(q_weighted(S, np.ones(300), np.ones(5), a), conformal_quantile(S[m], a))


def test_group_weighted_unit_weights_equals_mondrian():
    rng = np.random.default_rng(1)
    S = rng.normal(size=400); g = rng.choice(["a", "b"], 400); gt = rng.choice(["a", "b"], 60)
    Q1, reg = q_group_weighted(S, g, gt, np.ones(400), np.ones(60), 0.1)
    assert np.allclose(Q1, q_mondrian(S, g, gt, 0.1)) and set(reg) == {"weighted"}
    Q2, reg2 = q_group_weighted(S, g, gt, np.r_[1e6, np.ones(399)], np.ones(60), 0.1, ess_min=1e9)
    assert set(reg2) == {"fallback_mondrian"} and np.allclose(Q2, q_mondrian(S, g, gt, 0.1))


def _toy_cs():
    q = pd.DataFrame({"qid": ["q0", "q1", "q2"], "dataset": ["d", "d", "e"], "domain": ["g", "g", "b"], "n_rel_total": [2, 1, 3]})
    c = pd.DataFrame({"qid": ["q0"] * 3 + ["q1"] * 3 + ["q2"] * 3, "docid": list("abcdefghi"), "rank": [1, 2, 3] * 3,
                      "ce_score": [3.0, 1.0, -1.0, 0.5, 0.2, 0.1, 2.0, -2.0, 0.0],
                      "label": [1, 0, 1, 0, 0, 0, 1, 1, 0], "n_tokens": [10] * 9})
    c["label"] = c["label"].astype(bool)
    return CandidateSet.build(c, q, 3)


def test_candidate_set_scores_and_evaluation():
    cs = _toy_cs()
    assert cs.S_U[0] == 1.0 and cs.S_X[0] == -3.0 and np.isnan(cs.S_U[1]) and cs.S_U[2] == 2.0
    rep = cs.evaluate(np.array([0, 1, 2]), np.array([1.0, 1.0, 1.0]))   # threshold -1
    assert list(rep["cov_universal"].fillna(-1)) == [1.0, -1.0, 0.0]
    assert list(rep["cov_existential"].fillna(-1)) == [1.0, -1.0, 1.0]
    assert list(rep["n_kept"]) == [3, 3, 2] and list(rep["filter_removed_rel"]) == [0, 0, 1]
    assert list(rep["never_retrieved_rel"]) == [0, 1, 1]
    rep2 = cs.evaluate(np.array([0, 2]), np.array([np.inf, -3.0]))     # keep-all / threshold 3
    assert list(rep2["n_kept"]) == [3, 0] and bool(rep2["keep_all"].iloc[0])
    s = summarize(rep, 0.1)
    assert s["coverage"].iloc[0] == 0.5 and s["retrieval_miss_rate"].iloc[0] == pytest.approx(1 / 3)


def test_sample_mix_proportions():
    rng = np.random.default_rng(0)
    ids = {"a": np.arange(100), "b": np.arange(100, 130)}
    s = sample_mix(ids, {"a": 0.85, "b": 0.15}, rng)
    na = np.isin(s, ids["a"]).sum(); nb = np.isin(s, ids["b"]).sum()
    assert len(set(s)) == len(s) and abs(na / (na + nb) - 0.85) < 0.02 and na <= 100
    s2 = sample_mix(ids, {"a": 0.5, "b": 0.5}, rng, n=40)
    assert len(s2) == 40


def test_splits_disjoint_and_deterministic():
    Q = pd.DataFrame({"qid": [f"x::{i}" for i in range(50)] + [f"y::{i}" for i in range(30)],
                      "dataset": ["x"] * 50 + ["y"] * 30, "text": [f"query number {i}" for i in range(80)]})
    b1 = base_split(Q, 7); b2 = base_split(Q, 7)
    assert b1.equals(b2)
    roles = seed_splits(b1, [0, 1])
    assert check_leakage(Q, b1, roles)["max_cal_test_or_pt_overlap"] == 0
    assert not roles[roles.seed == 0].sort_values("qid")["role"].equals(roles[roles.seed == 1].sort_values("qid")["role"])
