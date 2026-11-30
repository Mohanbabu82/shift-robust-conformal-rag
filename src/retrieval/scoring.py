"""Cross-encoder relevance scoring with caching (scores computed once for the union of candidates)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CONFIG, PATHS
from src.utils import device, get_logger

log = get_logger()


def score_pairs(pairs: pd.DataFrame, Q: pd.DataFrame, D: pd.DataFrame, cache: Path) -> pd.DataFrame:
    """pairs: qid, docid. Returns qid, docid, ce_score. Resumes from cache if present."""
    if cache.exists():
        done = pd.read_parquet(cache)
        todo = pairs.merge(done[["qid", "docid"]], how="left", indicator=True)
        todo = todo[todo["_merge"] == "left_only"][["qid", "docid"]]
    else:
        done = pd.DataFrame(columns=["qid", "docid", "ce_score"]); todo = pairs
    if len(todo):
        from sentence_transformers import CrossEncoder
        dev = device()
        ce = CrossEncoder(CONFIG["models"]["cross_encoder"], max_length=CONFIG["ce_max_length"], device=dev)
        qt = Q.set_index("qid")["text"]; dt = (D["title"].fillna("") + ". " + D["text"].fillna("")).str.strip(". ")
        dt.index = D["docid"]
        bs = 256 if dev == "cuda" else 32
        chunk = 20000
        for start in range(0, len(todo), chunk):
            part = todo.iloc[start:start + chunk]
            inp = list(zip(qt.loc[part["qid"]].tolist(), dt.loc[part["docid"]].tolist()))
            sc = ce.predict(inp, batch_size=bs, show_progress_bar=False, convert_to_numpy=True)
            new = part.assign(ce_score=np.asarray(sc, dtype=np.float32))
            done = pd.concat([done, new], ignore_index=True)
            cache.parent.mkdir(parents=True, exist_ok=True); done.to_parquet(cache, index=False)
            log.info(f"cross-encoder scored {min(start + chunk, len(todo))}/{len(todo)} new pairs on {dev}")
    done["ce_score"] = done["ce_score"].astype(np.float32)
    return done


def token_lengths(D: pd.DataFrame) -> pd.Series:
    """Token counts under the cross-encoder tokenizer (title + text, untruncated)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CONFIG["models"]["cross_encoder"])
    texts = (D["title"].fillna("") + ". " + D["text"].fillna("")).str.strip(". ").tolist()
    lens = [len(x) for x in tok(texts, add_special_tokens=False, truncation=False)["input_ids"]]
    return pd.Series(lens, index=D["docid"].values, name="n_tokens")
