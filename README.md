# Shift-Robust Conformal Context Filtering for RAG

This repository holds the code for *Group-Conditional Evidence Coverage Across General and Biomedical Domains*. The target venue is Springer *Discover Computing* (collection: Reliable and Efficient LLMs for NLP Applications).

## Run on Kaggle
1. Import `notebooks/KAGGLE_RUNNER.ipynb`. Set **Internet ON** and **Accelerator GPU T4** (optional; CPU also works).
2. Click Run All. The runtime is about 30–45 minutes with a GPU. Outputs are written to `/kaggle/working/project/{datasets,embeddings,scores,results,figures,tables,logs}`.
3. Notebooks `00`–`17` each run one stage independently. Every stage re-reads the saved outputs of the stages before it.

## Layout
```
src/config.py            central configuration (seeds, alphas, models, datasets, scenario)
src/data/                loaders (download, harmonise, dedup, validate), leakage-safe splits
src/retrieval/           BM25, dense (BGE/E5), RRF hybrid, IR metrics, cross-encoder scoring
src/conformal/           core quantiles + nonconformity; weights (density ratio); engine (vectorised evaluation)
src/experiments.py       E1-E10 and ablations
src/statistics/          aggregation, bootstrap CIs, Wilcoxon + Holm
src/visualization/       11 figures + 9 tables
src/downstream.py        optional PubMedQA + Qwen2.5-1.5B evaluation
src/audit.py             reproducibility audit + RESULTS_SUMMARY.md
tests/                   24 unit/statistical tests; mock end-to-end pipeline
```
All numbers in the figures and tables are generated from saved CSVs. Nothing is entered by hand.
