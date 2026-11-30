"""Optional downstream RAG evaluation on PubMedQA (pqa_labeled) with Qwen2.5-1.5B-Instruct.
Runs only when a CUDA GPU is available; otherwise records 'not executed'. Core results never depend on it.

Relevance definition for PubMedQA: a passage is relevant iff it is a context paragraph of the question's
own source abstract (PubMedQA provides no passage-level judgments). Thresholds are transferred from the
BEIR/general calibration (seed 0) - PubMedQA labels are never used for calibration.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CONFIG, PATHS
from src.utils import clean_text, device, get_logger, save_df, save_json, timer

log = get_logger()
P = {k: Path(v) for k, v in PATHS.items()}


def _load_pubmedqa():
    from datasets import load_dataset
    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    Q, D, R = [], [], []
    for ex in ds:
        qid = f"pubmedqa::{ex['pubid']}"
        Q.append({"qid": qid, "text": clean_text(ex["question"]), "answer": ex["final_decision"]})
        for i, c in enumerate(ex["context"]["contexts"]):
            did = f"{qid}::{i}"; D.append({"docid": did, "title": "", "text": clean_text(c), "dataset": "pubmedqa"})
            R.append({"qid": qid, "docid": did, "rel": 1})
    Q = pd.DataFrame(Q); Q["dataset"] = "pubmedqa"; Q["domain"] = "biomedical"
    return Q, pd.DataFrame(D), pd.DataFrame(R)


def _thresholds(Qp, X_pub, eval_idx, alpha=0.10, seed=0):
    """Per-question quantiles for each filtering method, calibrated on BEIR + general data only."""
    from src.conformal.engine import group_weights, make_dr, q_group_weighted, q_marginal, q_weighted
    from src.pipeline import load_ctx
    ctx = load_ctx(); cs = ctx.cs["hybrid@20"]; S = cs.S_U
    cal = ctx.role_ids(seed, "calibration")
    cg = np.concatenate([cal[d] for d in ("hotpotqa_distractor", "msmarco_passage")])
    cb = np.concatenate([cal[d] for d in ("beir_scifact", "beir_nfcorpus")])
    n = len(eval_idx); X = ctx.emb["bge"]; Xt = X_pub[eval_idx]
    unl = np.setdiff1d(np.arange(len(Qp)), eval_idx)       # unlabeled PubMedQA questions (not evaluated)
    out = {"top_k_all": np.full(n, np.inf), "fixed_threshold_logit0": np.full(n, 0.0)}
    out["marginal_general_cal"] = q_marginal(S[cg], n, alpha)
    out["group_conditional_bio_cal"] = q_marginal(S[cb], n, alpha)   # Mondrian quantile of the biomedical group
    gen_pt = np.concatenate([ctx.pt[d] for d in ("hotpotqa_distractor", "msmarco_passage")])
    dr = make_dr("logistic", 0.99).fit(X[gen_pt], X_pub[unl], seed=seed)
    out["weighted_zero_label"] = q_weighted(S[cg], dr.weights(X[cg]), dr.weights(Xt), alpha)
    bio_pt = np.concatenate([ctx.pt[d] for d in ("beir_scifact", "beir_nfcorpus")])
    wc, wt, diag = group_weights(np.array(["bio"] * len(cb)), X[cb], np.array(["bio"] * n), Xt,
                                 {"bio": X[bio_pt]}, {"bio": X_pub[unl]}, clip=0.99, seed=seed)
    out["gasw_proposed"], regime = q_group_weighted(S[cb], np.array(["bio"] * len(cb)), np.array(["bio"] * n), wc, wt,
                                                    alpha, ess_min=CONFIG["ess_min"])
    return out, {"zero_label_auc": dr.auc_, "gasw_diag": diag, "gasw_regime": pd.Series(regime).value_counts().to_dict()}


def run_downstream(alpha=0.10, seed=0):
    if device() != "cuda":
        save_json({"executed": False, "reason": "no CUDA GPU in this session"}, "downstream_status.json")
        log.info("downstream skipped: no GPU"); return None
    from src.retrieval.retrievers import bm25_retrieve, dense_retrieve, rrf_fuse
    from src.retrieval.scoring import score_pairs
    cfg = CONFIG["downstream"]
    with timer("pubmedqa load"):
        Qp, Dp, Rp = _load_pubmedqa()
    bm = bm25_retrieve(Qp, Dp, 100); dn, qe = dense_retrieve(Qp, Dp, CONFIG["models"]["dense_candidates"][0], 100, "bge_pubmedqa")
    hy = rrf_fuse([bm, dn], 20)
    ce = score_pairs(hy[["qid", "docid"]], Qp, Dp, P["scores"] / "ce_scores_pubmedqa.parquet")
    hy = hy.merge(ce, on=["qid", "docid"]).merge(Rp, on=["qid", "docid"], how="left"); hy["label"] = hy["rel"].fillna(0) > 0
    X_pub = np.stack([qe[q] for q in Qp["qid"]])
    rng = np.random.default_rng(seed); eval_idx = np.sort(rng.choice(len(Qp), cfg["n_questions"], replace=False))
    Qs, meta = _thresholds(Qp, X_pub, eval_idx, alpha, seed)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = CONFIG["models"]["generator_optional"]
    tok = AutoTokenizer.from_pretrained(name); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map="cuda").eval()
    dtext = Dp.set_index("docid")["text"]
    def prompt(q, docs):
        ctxs = "\n".join(f"[{i+1}] " + " ".join(dtext[d].split()[: cfg["max_words_per_passage"]]) for i, d in enumerate(docs)) or "(no context retrieved)"
        msg = [{"role": "system", "content": "You are a biomedical expert. Answer using only the given context."},
               {"role": "user", "content": f"Context:\n{ctxs}\n\nQuestion: {q}\nAnswer with exactly one word: yes, no, or maybe."}]
        return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    rows = []
    for method, Q in Qs.items():
        prompts, kept_info = [], []
        for j, qi in enumerate(eval_idx):
            qid = Qp.at[qi, "qid"]; g = hy[hy["qid"] == qid].sort_values("rank")
            keep = g[g["ce_score"] >= -Q[j]]
            prompts.append(prompt(Qp.at[qi, "text"], keep["docid"].tolist()))
            kept_info.append((len(keep), int(keep["label"].sum()), int(g["label"].sum())))
        preds = []
        with timer(f"generate {method}"):
            for b in range(0, len(prompts), 8):
                enc = tok(prompts[b:b + 8], return_tensors="pt", padding=True).to("cuda")
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=cfg["max_new_tokens"], do_sample=False)
                for o in tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True):
                    m = re.search(r"\b(yes|no|maybe)\b", o.lower()); preds.append(m.group(1) if m else "invalid")
        for j, qi in enumerate(eval_idx):
            nk, nkr, nr = kept_info[j]
            rows.append({"method": method, "qid": Qp.at[qi, "qid"], "gold": Qp.at[qi, "answer"], "pred": preds[j],
                         "n_kept": nk, "n_kept_relevant": nkr, "n_retrieved_relevant": nr})
    per_q = pd.DataFrame(rows); per_q.to_csv(P["results"] / "downstream_rag_per_question.csv", index=False)
    from sklearn.metrics import f1_score
    summ = []
    for m, g in per_q.groupby("method", sort=False):
        definitive = g["pred"].isin(["yes", "no"])
        summ.append({"method": m, "alpha": alpha, "n_questions": len(g), "accuracy": (g["pred"] == g["gold"]).mean(),
                     "macro_f1": f1_score(g["gold"], g["pred"], labels=["yes", "no", "maybe"], average="macro", zero_division=0),
                     "invalid_rate": (g["pred"] == "invalid").mean(), "avg_passages": g["n_kept"].mean(),
                     "evidence_precision": (g["n_kept_relevant"] / g["n_kept"].replace(0, np.nan)).mean(),
                     "evidence_coverage_any": (g["n_kept_relevant"] > 0).mean(),
                     "unsupported_answer_rate": (definitive & (g["n_kept_relevant"] == 0)).mean()})
    summ = pd.DataFrame(summ); save_df(summ, "downstream_rag_results.csv")
    save_json({"executed": True, "generator": name, "alpha": alpha, **meta}, "downstream_status.json")
    del model; torch.cuda.empty_cache()
    return summ
