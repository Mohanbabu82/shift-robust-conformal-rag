"""Generate notebooks/00-17 (independent stage notebooks) and notebooks/KAGGLE_RUNNER.ipynb.
Every notebook embeds the project source as a base64 zip so it is self-contained on Kaggle."""
import base64, io, json, pathlib, zipfile

ROOT = pathlib.Path(__file__).resolve().parent
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    files = ["RESEARCH_PROTOCOL.md", "README.md", "requirements.txt"] + \
            [p.relative_to(ROOT).as_posix() for p in ROOT.glob("src/**/*.py")] + \
            [p.relative_to(ROOT).as_posix() for p in ROOT.glob("tests/test_*.py")]
    for f in files:
        if (ROOT / f).exists():
            z.write(ROOT / f, f)
B64 = base64.b64encode(buf.getvalue()).decode()

def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

SETUP = ("# Setup: unpack project source, set paths and seeds\n"
         "import base64, io, zipfile, os, sys, pathlib, warnings\nwarnings.filterwarnings('ignore')\n"
         "ROOT = pathlib.Path('/kaggle/working/project') if os.path.exists('/kaggle/working') else pathlib.Path('project').resolve()\n"
         "ROOT.mkdir(parents=True, exist_ok=True)\n"
         f"SRC_B64 = '{B64}'\n"
         "zipfile.ZipFile(io.BytesIO(base64.b64decode(SRC_B64))).extractall(ROOT)\n"
         "sys.path.insert(0, str(ROOT)); os.chdir(ROOT)\n"
         "from src.config import CONFIG, PATHS, ensure_dirs; ensure_dirs()\n"
         "from src.utils import set_seed, device; set_seed(CONFIG['master_seed'])\n"
         "import pandas as pd, numpy as np; pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40)\n"
         "print('device:', device())")

STAGES = [
 ("00", "Research protocol and mathematical formulation", None, "See RESEARCH_PROTOCOL.md. Runs the 24 unit/statistical tests.",
  "import subprocess\nr = subprocess.run([sys.executable, '-m', 'pytest', '-q', 'tests/'], capture_output=True, text=True)\nprint(r.stdout[-1500:]); assert r.returncode == 0"),
 ("01", "Dataset downloading and validation", "stage01_download", "Downloads HotpotQA (distractor dev), MS MARCO v2.1 dev, BEIR SciFact, BEIR NFCorpus; caps at 2,000 queries per dataset. Requires Internet ON.", None),
 ("02", "Data cleaning and harmonisation", "stage02_harmonise", "Unified schema, NFKC cleaning, document/query deduplication, qrels validation, dataset statistics.", None),
 ("03", "Dataset splitting and leakage prevention", "stage03_splits", "30% proper-train (unlabeled use only); remaining pool re-split 50/50 calibration/test for each of 10 seeds; manifests saved.", None),
 ("04", "BM25 retrieval", "stage04_bm25", "Sparse BM25 (k1=0.9, b=0.4), top-100 per query within each dataset's corpus.", None),
 ("05", "Dense retrieval", "stage05_dense", "BGE-small-en-v1.5 and E5-small-v2 embeddings (cached), top-100 by cosine. GPU used if available.", None),
 ("06", "Hybrid retrieval", "stage06_hybrid", "Reciprocal rank fusion of BM25 + BGE (k=60), top-50; Recall@5/10/20, MRR, nDCG@10 for all retrievers.", None),
 ("07", "Relevance scoring and nonconformity scores", "stage07_scoring", "MiniLM-L6 cross-encoder scores for the union of candidates (scored once, cached); token lengths; candidate tables.", None),
 ("08", "Marginal conformal prediction (E1-E3)", "stage08_marginal", "Split conformal filtering: in-domain, cross-domain, biomedical calibration; zero-label weighting diagnostics for E2.", None),
 ("09", "Group-conditional conformal prediction (E4)", "stage09_group", "Mondrian by domain, by dataset and by a label-free predicted domain vs pooled marginal.", None),
 ("10", "Importance-weighted conformal prediction (E2, E5)", "stage10_weighted", "Cross-domain zero-label weighting and within-domain mixture-shift weighting (estimated vs oracle ratios).", None),
 ("11", "Proposed combined framework (E6)", "stage11_proposed", "GASW-CF vs baselines in the realistic scenario (100 labelled biomedical queries, sub-domain mixture shift) + method ablations.", None),
 ("12", "Distribution-shift experiments (E8, E9)", "stage12_shift", "Shift severity sweep and score/covariate-shift statistics (KS, W1, domain AUC, MMD).", None),
 ("13", "Ablation and sensitivity experiments (E7)", "stage13_ablation", "Calibration-size sweep; retrieval ablations (BM25-only, dense-only, E5, k=10/50).", None),
 ("14", "Statistical analysis", "stage14_statistics", "Seed-level aggregation, bootstrap CIs, Wilcoxon signed-rank tests with Holm correction.", None),
 ("15", "Optional downstream RAG evaluation", "stage15_downstream", "PubMedQA + Qwen2.5-1.5B-Instruct (fp16). Executes only with a GPU.", None),
 ("16", "Final results, figures and tables", "stage16_figures", "11 figures (PNG 300 dpi + PDF) and 9 tables from saved outputs.", None),
 ("17", "Reproducibility and implementation audit", "stage17_audit", "File checks, regeneration from saved candidates, leakage checks, tests, environment; writes RESULTS_SUMMARY.md.", None),
]

out = ROOT / "notebooks"; out.mkdir(exist_ok=True)
meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
for num, title, fn, desc, custom in STAGES:
    cells = [md(f"# {num} — {title}\n\n{desc}\n\n*Project: Shift-Robust Conformal Context Filtering for RAG.* "
                "Run notebooks in order within one session, or attach the previous notebook's output as input and copy it to "
                "`/kaggle/working/project`."), code(SETUP)]
    if custom:
        cells.append(code(custom))
    else:
        cells.append(code(f"from src import pipeline as pl\nfrom src.utils import timer\nwith timer('stage {num}'):\n    out = pl.{fn}()\nout"))
    cells.append(code("import json; print(json.dumps({'outputs': sorted(str(p.relative_to(ROOT)) for p in (ROOT/'results').glob('*'))}, indent=1)[:3000])"))
    (out / f"{num}_{fn or 'research_protocol'}.ipynb").write_text(json.dumps({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}, indent=1))

# single runner for Kaggle (all stages in one session)
cells = [md("# SRCCF — full pipeline runner (stages 00-17)\nRequires **Internet ON**; GPU recommended (T4/P100) — CPU fallback works but stage 05/07 are slower and stage 15 is skipped."), code(SETUP)]
for num, title, fn, desc, custom in STAGES:
    body = custom if custom else (f"from src import pipeline as pl\nfrom src.utils import timer\nwith timer('stage {num}'):\n    out = pl.{fn}()\n"
                                  + ("try:\n    display(out if not isinstance(out, tuple) else out[0])\nexcept Exception:\n    print(type(out))" if fn not in ("stage15_downstream",) else "print(out)"))
    if fn == "stage15_downstream":
        body = "from src import pipeline as pl\ntry:\n    out = pl.stage15_downstream(); print(out)\nexcept Exception as e:\n    import traceback; traceback.print_exc(); print('DOWNSTREAM FAILED (optional stage):', e)"
    cells += [md(f"## {num} — {title}\n{desc}"), code(body)]
cells.append(code("print(open(ROOT/'results'/'RESULTS_SUMMARY.md').read())"))
(out / "KAGGLE_RUNNER.ipynb").write_text(json.dumps({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}, indent=1))
print("built", len(STAGES), "stage notebooks + runner;", len(B64), "b64 chars")
