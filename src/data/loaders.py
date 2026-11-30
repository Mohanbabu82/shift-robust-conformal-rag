"""Dataset download, harmonisation, cleaning, deduplication and validation.

Unified format (per dataset):
  queries: qid, dataset, domain, text, meta
  corpus : docid, dataset, title, text
  qrels  : qid, docid, rel (int, graded allowed)
IDs are prefixed with the dataset name so datasets can never collide.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CONFIG, DOMAIN, PATHS
from src.utils import clean_text, get_logger, norm_key, short_hash

log = get_logger()
RAW = Path(PATHS["datasets"]) / "raw"


def _download(url: str, dest: Path, timeout: int = 600) -> Path:
    import requests
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    log.info(f"downloading {url}")
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return dest


# ----------------------------------------------------------------------------- HotpotQA

def load_hotpotqa(max_q: int, seed: int):
    name = "hotpotqa_distractor"
    try:
        path = _download(CONFIG["sources"][name], RAW / "hotpot_dev_distractor_v1.json")
        data = json.load(open(path))
        src = "official json"
    except Exception as e:  # fallback: HF mirror
        log.info(f"HotpotQA official download failed ({e}); using HF datasets")
        from datasets import load_dataset
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        data = [{"_id": r["id"], "question": r["question"], "type": r["type"], "level": r["level"],
                 "supporting_facts": list(zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"])),
                 "context": list(zip(r["context"]["title"], r["context"]["sentences"]))} for r in ds]
        src = "hf hotpotqa/hotpot_qa"
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(data))[: max_q]
    Q, D, R = [], {}, []
    for i in idx:
        ex = data[int(i)]
        qid = f"{name}::{ex['_id']}"
        Q.append({"qid": qid, "text": ex["question"], "meta": json.dumps({"type": ex.get("type"), "level": ex.get("level")})})
        gold = {t for t, _ in ex["supporting_facts"]}
        for title, sents in ex["context"]:
            text = clean_text(" ".join(sents))
            did = f"{name}::{short_hash(clean_text(title) + '||' + text)}"
            D[did] = {"docid": did, "title": clean_text(title), "text": text}
            if title in gold:
                R.append({"qid": qid, "docid": did, "rel": 1})
    return pd.DataFrame(Q), pd.DataFrame(D.values()), pd.DataFrame(R), {"source": src, "n_raw_queries": len(data)}


# ----------------------------------------------------------------------------- MS MARCO

def load_msmarco(max_q: int, seed: int):
    name = "msmarco_passage"
    from datasets import load_dataset
    ds = load_dataset("microsoft/ms_marco", "v2.1", split="validation")
    n_raw = len(ds)
    keep = [i for i, p in enumerate(ds["passages"]) if sum(p["is_selected"]) >= 1]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(keep)[: max_q]
    Q, D, R = [], {}, []
    sub = ds.select([int(i) for i in idx])
    for ex in sub:
        qid = f"{name}::{ex['query_id']}"
        Q.append({"qid": qid, "text": ex["query"], "meta": json.dumps({"query_type": ex.get("query_type")})})
        for sel, txt in zip(ex["passages"]["is_selected"], ex["passages"]["passage_text"]):
            text = clean_text(txt)
            did = f"{name}::{short_hash(text)}"
            D[did] = {"docid": did, "title": "", "text": text}
            if sel:
                R.append({"qid": qid, "docid": did, "rel": 1})
    return pd.DataFrame(Q), pd.DataFrame(D.values()), pd.DataFrame(R), {"source": "hf microsoft/ms_marco v2.1 validation",
                                                                          "n_raw_queries": n_raw, "n_with_selected": len(keep)}


# ----------------------------------------------------------------------------- BEIR

def _read_beir_zip(zpath: Path, beir_name: str):
    z = zipfile.ZipFile(zpath)
    def rd(member):
        return z.read(member).decode("utf-8")
    names = z.namelist()
    corpus = [json.loads(l) for l in rd(f"{beir_name}/corpus.jsonl").splitlines() if l.strip()]
    queries = [json.loads(l) for l in rd(f"{beir_name}/queries.jsonl").splitlines() if l.strip()]
    qrels = []
    for m in names:
        if m.startswith(f"{beir_name}/qrels/") and m.endswith(".tsv"):
            df = pd.read_csv(io.StringIO(rd(m)), sep="\t", dtype=str)
            df.columns = ["query-id", "corpus-id", "score"][: len(df.columns)]
            df["split"] = Path(m).stem
            qrels.append(df)
    return corpus, queries, pd.concat(qrels, ignore_index=True)


def _read_beir_hf(beir_name: str):
    from datasets import load_dataset
    corpus = list(load_dataset(f"BeIR/{beir_name}", "corpus", split="corpus"))
    queries = list(load_dataset(f"BeIR/{beir_name}", "queries", split="queries"))
    qr = load_dataset(f"BeIR/{beir_name}-qrels")
    frames = []
    for split in qr:
        df = qr[split].to_pandas().astype(str); df["split"] = split
        frames.append(df)
    return corpus, queries, pd.concat(frames, ignore_index=True)


def load_beir(beir_name: str, max_q: int, seed: int):
    name = f"beir_{beir_name}"
    try:
        z = _download(CONFIG["sources"][name], RAW / f"{beir_name}.zip")
        corpus, queries, qrels = _read_beir_zip(z, beir_name); src = "official BEIR zip"
    except Exception as e:
        log.info(f"BEIR zip failed for {beir_name} ({e}); using HF BeIR mirror")
        corpus, queries, qrels = _read_beir_hf(beir_name); src = "hf BeIR"
    qrels["score"] = pd.to_numeric(qrels["score"], errors="coerce")
    qtext = {str(q["_id"]): q["text"] for q in queries}
    labelled = sorted(set(qrels.loc[qrels["score"] >= CONFIG["relevance_threshold"], "query-id"]) & set(qtext))
    rng = np.random.default_rng(seed)
    chosen = set(rng.permutation(labelled)[: max_q])
    Q = pd.DataFrame([{"qid": f"{name}::{q}", "text": qtext[q], "meta": "{}"} for q in sorted(chosen)])
    D = pd.DataFrame([{"docid": f"{name}::{d['_id']}", "title": clean_text(d.get("title", "")),
                       "text": clean_text(d.get("text", ""))} for d in corpus])
    qr = qrels[qrels["query-id"].isin(chosen)]
    R = pd.DataFrame({"qid": name + "::" + qr["query-id"].astype(str), "docid": name + "::" + qr["corpus-id"].astype(str),
                      "rel": qr["score"].astype(float)})
    return Q, D, R, {"source": src, "n_raw_queries": len(queries), "n_labelled_queries": len(labelled),
                     "qrels_splits": sorted(qrels["split"].unique().tolist())}


# ----------------------------------------------------------------------------- harmonisation

def harmonise(name: str, Q: pd.DataFrame, D: pd.DataFrame, R: pd.DataFrame, info: dict):
    """Clean, deduplicate, validate. Returns cleaned frames + a validation report."""
    rep = {"dataset": name, **info, "raw_q": len(Q), "raw_docs": len(D), "raw_qrels": len(R)}
    Q = Q.copy(); D = D.copy(); R = R.copy()
    Q["text"] = Q["text"].map(clean_text); D["title"] = D["title"].map(clean_text); D["text"] = D["text"].map(clean_text)
    # missing values
    rep["dropped_empty_queries"] = int((Q["text"] == "").sum()); Q = Q[Q["text"] != ""]
    empty_doc = (D["text"] == "") & (D["title"] == "")
    rep["dropped_empty_docs"] = int(empty_doc.sum()); D = D[~empty_doc]
    # document dedup (identical normalized title+text) -> canonical id, remap qrels
    D["_k"] = (D["title"].map(norm_key) + "||" + D["text"].map(norm_key))
    canon = D.groupby("_k")["docid"].transform("first")
    remap = dict(zip(D["docid"], canon))
    rep["duplicate_docs_merged"] = int((D["docid"] != canon).sum())
    D = D[D["docid"] == canon].drop(columns="_k").drop_duplicates("docid")
    R["docid"] = R["docid"].map(lambda d: remap.get(d, d))
    # query dedup (normalized text) - keep first, drop the others and their qrels
    Q["_k"] = Q["text"].map(norm_key)
    dup = Q.duplicated("_k", keep="first")
    rep["duplicate_queries_dropped"] = int(dup.sum())
    Q = Q[~dup].drop(columns="_k").drop_duplicates("qid")
    # qrels validation
    R = R.dropna(subset=["rel"])
    R["rel"] = R["rel"].astype(int)
    valid = R["qid"].isin(Q["qid"]) & R["docid"].isin(D["docid"])
    rep["invalid_qrels_dropped"] = int((~valid).sum())
    R = R[valid].groupby(["qid", "docid"], as_index=False)["rel"].max()
    has_rel = set(R.loc[R["rel"] >= CONFIG["relevance_threshold"], "qid"])
    rep["queries_without_relevant_dropped"] = int((~Q["qid"].isin(has_rel)).sum())
    Q = Q[Q["qid"].isin(has_rel)]
    R = R[R["qid"].isin(Q["qid"])]
    Q["dataset"] = name; Q["domain"] = DOMAIN[name]; D["dataset"] = name
    # assertions
    assert Q["qid"].is_unique and D["docid"].is_unique
    assert R["docid"].isin(D["docid"]).all() and R["qid"].isin(Q["qid"]).all()
    assert not Q["text"].map(norm_key).duplicated().any()
    rep.update({"n_queries": len(Q), "n_docs": len(D), "n_qrels": len(R),
                "rel_levels": sorted(R["rel"].unique().tolist())})
    return Q.reset_index(drop=True), D.reset_index(drop=True), R.reset_index(drop=True), rep


def dataset_statistics(Q, D, R, name) -> dict:
    rel = R[R["rel"] >= CONFIG["relevance_threshold"]]
    per_q = rel.groupby("qid").size()
    return {"dataset": name, "domain": DOMAIN[name], "n_queries": len(Q), "n_docs": len(D),
            "n_relevance_judgments": len(R), "mean_relevant_per_query": round(float(per_q.mean()), 3),
            "median_relevant_per_query": float(per_q.median()), "max_relevant_per_query": int(per_q.max()),
            "mean_query_words": round(float(Q["text"].str.split().map(len).mean()), 2),
            "mean_doc_words": round(float((D["title"] + " " + D["text"]).str.split().map(len).mean()), 2),
            "graded_labels": int(R["rel"].nunique() > 1), "licence": CONFIG["licences"][name],
            "source": CONFIG["sources"][name]}


LOADERS = {
    "hotpotqa_distractor": lambda m, s: load_hotpotqa(m, s),
    "msmarco_passage": lambda m, s: load_msmarco(m, s),
    "beir_scifact": lambda m, s: load_beir("scifact", m, s),
    "beir_nfcorpus": lambda m, s: load_beir("nfcorpus", m, s),
}
