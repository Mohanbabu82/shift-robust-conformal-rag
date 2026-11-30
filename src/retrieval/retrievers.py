"""BM25 (sparse, dependency-free), dense (sentence-transformers), hybrid (RRF), and IR metrics."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import CONFIG, PATHS
from src.utils import device, get_logger

log = get_logger()

STOP = set("""a an and are as at be but by for from has have he her his i in is it its of on or our she so
that the their them then there these they this to was we were what when where which who why will with you your
do does did how can could would should not no than""".split())
_TOK = re.compile(r"[a-z0-9]+")


def tokenize(text: str):
    return [t for t in _TOK.findall(text.lower()) if t not in STOP]


class BM25:
    """Okapi BM25 (k1=0.9, b=0.4, Lucene/Anserini defaults) with idf = ln(1 + (N-df+0.5)/(df+0.5))."""

    def __init__(self, k1: float = 0.9, b: float = 0.4):
        self.k1, self.b = k1, b

    def fit(self, docs):
        vocab, rows, cols, vals = {}, [], [], []
        lens = np.zeros(len(docs))
        for i, d in enumerate(docs):
            toks = tokenize(d); lens[i] = len(toks)
            counts = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            for t, c in counts.items():
                j = vocab.setdefault(t, len(vocab)); rows.append(i); cols.append(j); vals.append(c)
        tf = sp.csr_matrix((np.array(vals, float), (rows, cols)), shape=(len(docs), len(vocab)))
        N = len(docs); df = np.bincount(cols, minlength=len(vocab))
        self.idf = np.log(1 + (N - df + 0.5) / (df + 0.5))
        avgdl = lens.mean() if N else 0.0
        tf = tf.tocoo()
        denom = tf.data + self.k1 * (1 - self.b + self.b * lens[tf.row] / max(avgdl, 1e-9))
        w = self.idf[tf.col] * tf.data * (self.k1 + 1) / denom
        self.W = sp.csc_matrix((w, (tf.row, tf.col)), shape=tf.shape)
        self.vocab = vocab
        return self

    def scores(self, query: str) -> np.ndarray:
        ids = [self.vocab[t] for t in tokenize(query) if t in self.vocab]   # repeated terms count repeatedly
        if not ids:
            return np.zeros(self.W.shape[0])
        q = np.bincount(ids, minlength=self.W.shape[1]).astype(float)
        return np.asarray(self.W @ q).ravel()


def topk(scores: np.ndarray, k: int):
    k = min(k, scores.shape[-1])
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="stable")]


def doc_strings(D: pd.DataFrame):
    return (D["title"].fillna("") + ". " + D["text"].fillna("")).str.strip(". ").tolist()


def bm25_retrieve(Q: pd.DataFrame, D: pd.DataFrame, depth: int) -> pd.DataFrame:
    rows = []
    for ds, Dq in D.groupby("dataset"):
        Dq = Dq.reset_index(drop=True); model = BM25().fit(doc_strings(Dq))
        for qid, text in Q.loc[Q["dataset"] == ds, ["qid", "text"]].itertuples(index=False):
            s = model.scores(text); idx = topk(s, depth)
            rows += [(qid, Dq.at[i, "docid"], r + 1, float(s[i])) for r, i in enumerate(idx)]
    return pd.DataFrame(rows, columns=["qid", "docid", "rank", "score"])


# ----------------------------------------------------------------------------- dense

PREFIX = {"BAAI/bge-small-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
          "intfloat/e5-small-v2": ("query: ", "passage: ")}


def encode(model_name: str, texts, is_query: bool, cache: Path):
    if cache.exists():
        arr = np.load(cache)
        if arr.shape[0] == len(texts):
            return arr
    from sentence_transformers import SentenceTransformer
    dev = device()
    m = SentenceTransformer(model_name, device=dev); m.max_seq_length = CONFIG["dense_max_length"]
    qp, dp = PREFIX.get(model_name, ("", ""))
    texts = [(qp if is_query else dp) + t for t in texts]
    emb = m.encode(texts, batch_size=128 if dev == "cuda" else 32, normalize_embeddings=True,
                   show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True); np.save(cache, emb)
    return emb


def dense_retrieve(Q, D, model_name: str, depth: int, tag: str):
    rows, qembs = [], {}
    emb_dir = Path(PATHS["embeddings"])
    for ds, Dq in D.groupby("dataset"):
        Dq = Dq.reset_index(drop=True); Qq = Q[Q["dataset"] == ds].reset_index(drop=True)
        de = encode(model_name, doc_strings(Dq), False, emb_dir / f"{tag}__{ds}__docs.npy")
        qe = encode(model_name, Qq["text"].tolist(), True, emb_dir / f"{tag}__{ds}__queries.npy")
        S = qe @ de.T
        for i, qid in enumerate(Qq["qid"]):
            idx = topk(S[i], depth)
            rows += [(qid, Dq.at[j, "docid"], r + 1, float(S[i, j])) for r, j in enumerate(idx)]
            qembs[qid] = qe[i]
    return pd.DataFrame(rows, columns=["qid", "docid", "rank", "score"]), qembs


def rrf_fuse(runs, depth: int, k: int = 60) -> pd.DataFrame:
    """Reciprocal rank fusion: score(d) = sum_r 1/(k + rank_r(d))."""
    allr = pd.concat([r[["qid", "docid", "rank"]] for r in runs], ignore_index=True)
    allr["score"] = 1.0 / (k + allr["rank"])
    fused = allr.groupby(["qid", "docid"], as_index=False)["score"].sum()
    fused = fused.sort_values(["qid", "score", "docid"], ascending=[True, False, True])
    fused["rank"] = fused.groupby("qid").cumcount() + 1
    return fused[fused["rank"] <= depth].reset_index(drop=True)[["qid", "docid", "rank", "score"]]


# ----------------------------------------------------------------------------- IR metrics

def retrieval_metrics(run: pd.DataFrame, R: pd.DataFrame, rel_thr: int = 1) -> dict:
    rel = R[R["rel"] >= rel_thr]
    relset = rel.groupby("qid")["docid"].apply(set).to_dict()
    grade = {(a, b): c for a, b, c in R[["qid", "docid", "rel"]].itertuples(index=False)}
    ideal_all = R[R["rel"] >= rel_thr].groupby("qid")["rel"].apply(lambda v: sorted((2 ** v - 1).tolist(), reverse=True)[:10]).to_dict()
    out = {f"recall@{k}": [] for k in (5, 10, 20)}; out["mrr"] = []; out["ndcg@10"] = []; out["hit@20"] = []
    for qid, g in run.sort_values("rank").groupby("qid"):
        docs = g["docid"].tolist(); rs = relset.get(qid, set())
        if not rs:
            continue
        for k in (5, 10, 20):
            out[f"recall@{k}"].append(len(rs & set(docs[:k])) / len(rs))
        out["hit@20"].append(float(bool(rs & set(docs[:20]))))
        rr = next((1.0 / (i + 1) for i, d in enumerate(docs) if d in rs), 0.0); out["mrr"].append(rr)
        gains = [2 ** grade.get((qid, d), 0) - 1 if grade.get((qid, d), 0) >= rel_thr else 0 for d in docs[:10]]
        dcg = sum(gn / np.log2(i + 2) for i, gn in enumerate(gains))
        ideal = ideal_all.get(qid, [])
        idcg = sum(gn / np.log2(i + 2) for i, gn in enumerate(ideal))
        out["ndcg@10"].append(dcg / idcg if idcg > 0 else 0.0)
    return {k: float(np.mean(v)) if v else float("nan") for k, v in out.items()} | {"n_queries": len(out["mrr"])}
