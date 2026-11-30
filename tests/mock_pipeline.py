"""Local end-to-end smoke test with synthetic data (no downloads, no neural models).
Exercises stages 02-03, BM25 04, mocked 05/07, then 06 and 08-14, 16, 17."""
import os, sys, shutil
from pathlib import Path
import numpy as np, pandas as pd
try:
    import pyarrow  # noqa
except ImportError:  # local sandbox only: emulate parquet with pickle
    pd.DataFrame.to_parquet = lambda self, path, index=False, **k: self.to_pickle(path)
    pd.read_parquet = lambda path, **k: pd.read_pickle(path)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["SRCCF_ROOT"] = "1"
from src import config
from src.config import CONFIG, PATHS, DOMAIN
for k in list(PATHS):
    if k != "root":
        p = Path(str(PATHS[k]).replace(str(ROOT), str(ROOT / "_mock")))
        PATHS[k] = p
CONFIG["seeds"] = [0, 1, 2]
shutil.rmtree(ROOT / "_mock", ignore_errors=True)
config.ensure_dirs()
from src import pipeline as pl
pl.P = {k: Path(v) for k, v in PATHS.items()}
import src.visualization.figures as figs, src.audit as aud
figs.R, figs.F, figs.T = Path(PATHS["results"]), Path(PATHS["figures"]), Path(PATHS["tables"])
aud.R, aud.L, aud.ROOT = Path(PATHS["results"]), Path(PATHS["logs"]), ROOT

rng = np.random.default_rng(0)
words = [f"w{i}" for i in range(400)]
(Path(PATHS["datasets"]) / "raw_frames").mkdir(parents=True, exist_ok=True)
for ds, nq, nd in (("hotpotqa_distractor", 300, 1500), ("msmarco_passage", 300, 1500), ("beir_scifact", 200, 800), ("beir_nfcorpus", 300, 700)):
    shift = 200 if DOMAIN[ds] == "biomedical" else 0
    D = pd.DataFrame({"docid": [f"{ds}::d{i}" for i in range(nd)], "title": "",
                      "text": [" ".join(rng.choice(words[shift:shift + 200], 30)) for _ in range(nd)]})
    Q, R = [], []
    for i in range(nq):
        rel = rng.choice(nd, rng.integers(1, 4 if ds != "beir_nfcorpus" else 12), replace=False)
        txt = " ".join(rng.choice(D.loc[rel[0], "text"].split(), 6)) + f" q{i}"
        Q.append({"qid": f"{ds}::q{i}", "text": txt, "meta": "{}"})
        R += [{"qid": f"{ds}::q{i}", "docid": f"{ds}::d{j}", "rel": int(rng.integers(1, 3)) if ds == "beir_nfcorpus" else 1} for j in rel]
    for kind, df in (("queries", pd.DataFrame(Q)), ("corpus", D), ("qrels", pd.DataFrame(R))):
        df.to_parquet(Path(PATHS["datasets"]) / "raw_frames" / f"{ds}__{kind}.parquet", index=False)

print(pl.stage02_harmonise())
print(pl.stage03_splits())
bm = pl.stage04_bm25(); print("bm25 rows", len(bm))
Q = pl.query_master(); _, Dall, Rall = pl.load_all()
# mocked dense: perturbed bm25 ranking + random embeddings with a domain offset
for tag in ("bge", "e5"):
    run = bm.copy(); run["score"] = run["score"] + rng.normal(0, 2, len(run))
    run = run.sort_values(["qid", "score"], ascending=[True, False]); run["rank"] = run.groupby("qid").cumcount() + 1
    run.to_parquet(Path(PATHS["scores"]) / f"run_dense_{tag}.parquet", index=False)
    E = rng.normal(0, 1, (len(Q), 32)); E[:, 0] += np.where(Q["domain"] == "biomedical", 1.5, 0) + np.where(Q["dataset"] == "beir_nfcorpus", 1.0, 0)
    np.save(Path(PATHS["embeddings"]) / f"query_emb_{tag}.npy", (E / np.linalg.norm(E, axis=1, keepdims=True)).astype(np.float32))
print(pl.stage06_hybrid().head())
# mocked cross-encoder: relevant docs score higher; biomedical harder
lab = set(map(tuple, Rall[["qid", "docid"]].values))
dmap = Q.set_index("qid")["dataset"]
for k, (f, depth) in pl.KEYS.items():
    run = pd.read_parquet(Path(PATHS["scores"]) / f); run = run[run["rank"] <= depth].copy()
    y = np.array([(a, b) in lab for a, b in zip(run["qid"], run["docid"])])
    hard = run["qid"].map(dmap).map({"hotpotqa_distractor": 0, "msmarco_passage": 0.3, "beir_scifact": 1.0, "beir_nfcorpus": 2.0}).to_numpy()
    run["ce_score"] = (rng.normal(0, 1.5, len(run)) + y * (4 - hard)).astype(np.float32)
    run["rel"] = y.astype(int); run["label"] = y; run["n_tokens"] = rng.integers(50, 300, len(run)); run["retrieval"] = k
    run.to_parquet(Path(PATHS["scores"]) / f"cands_{k}.parquet", index=False)
for st in (pl.stage08_marginal, pl.stage09_group, pl.stage10_weighted, pl.stage11_proposed, pl.stage12_shift, pl.stage13_ablation):
    print(st.__name__, "ok", type(st()))
pl.stage14_statistics(); print("stats ok")
out = pl.stage16_figures(); print(out)
for f in ("marginal_cp_results.csv",): pass
pd.DataFrame([{"artifact": "x", "status": "ok"}]).to_csv(Path(PATHS["logs"]) / "figures_tables_status_dummy.csv")
rep = pl.stage17_audit(); print(rep["checks"])
print(open(Path(PATHS["results"]) / "RESULTS_SUMMARY.md").read()[:4000])
