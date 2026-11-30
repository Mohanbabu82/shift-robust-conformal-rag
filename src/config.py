"""Central configuration for the Shift-Robust Conformal Context Filtering project.

Every notebook imports CONFIG from here; nothing experiment-relevant is hard-coded elsewhere.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
IN_KAGGLE = os.path.exists("/kaggle/working")
ROOT = Path("/kaggle/working/project") if IN_KAGGLE else Path(__file__).resolve().parents[1]

PATHS = {
    "root": ROOT,
    "datasets": ROOT / "datasets",
    "embeddings": ROOT / "embeddings",
    "scores": ROOT / "scores",
    "experiments": ROOT / "experiments",
    "results": ROOT / "results",
    "figures": ROOT / "figures",
    "tables": ROOT / "tables",
    "logs": ROOT / "logs",
    "manifests": ROOT / "datasets" / "manifests",
}

CONFIG = {
    "project": "shift-robust-conformal-context-filtering",
    "version": "0.1.0-phase1",
    "seeds": list(range(10)),
    "master_seed": 2026,
    "alphas": [0.05, 0.10, 0.15, 0.20],
    "retrieval_depths": [10, 20, 50],
    "default_k": 20,
    "calibration_sizes": [25, 50, 100, 200, 500, 1000],
    "weight_clip_quantiles": [None, 0.99, 0.95],
    "ess_min": 20,
    "relevance_threshold": 1,          # graded qrels: rel >= threshold -> relevant
    "relevance_threshold_sensitivity": 2,
    "split_fractions": {"proper_train": 0.3, "calibration": 0.35, "test": 0.35},
    "datasets": {
        "general": ["hotpotqa_distractor", "msmarco_passage"],
        "biomedical": ["beir_scifact", "beir_nfcorpus"],
        "stress_test": ["beir_trec_covid"],
        "downstream": ["pubmedqa_labeled"],
        "excluded": {
            "natural_questions": "BEIR-NQ corpus (2.68M passages) infeasible for CPU embedding/BM25 on Kaggle",
            "bioasq": "requires account registration; not an account-free public download",
        },
    },
    "models": {
        "dense_candidates": ["BAAI/bge-small-en-v1.5", "intfloat/e5-small-v2"],
        "cross_encoder": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "generator_optional": "Qwen/Qwen2.5-1.5B-Instruct",
    },
    "max_queries_per_dataset": 2000,   # user-specified cap (2k queries per dataset)
    "k_max": 50,                       # deepest retrieval depth stored
    "fusion_depth": 100,               # depth of each list fed to RRF
    "rrf_k": 60,
    "ce_max_length": 384,
    "dense_max_length": 256,
    "proper_train_fraction": 0.30,     # unlabeled-use split for density ratios / domain classifier
    "scenario": {                      # realistic deployment scenario (E5-E8)
        "bio_label_budget": 100,
        "bio_label_budgets": [25, 50, 100, 200, 300],
        "cal_mix_bio": {"beir_scifact": 0.85, "beir_nfcorpus": 0.15},
        "test_mix_bio": {"beir_scifact": 0.15, "beir_nfcorpus": 0.85},
        "cal_mix_gen": {"hotpotqa_distractor": 0.85, "msmarco_passage": 0.15},
        "test_mix_gen": {"hotpotqa_distractor": 0.15, "msmarco_passage": 0.85},
        "shift_fractions": [0.0, 0.25, 0.5, 0.75, 1.0],
        "n_test_shift": 600,
    },
    "downstream": {"n_questions": 200, "max_words_per_passage": 120, "max_new_tokens": 4},
    "licences": {
        "hotpotqa_distractor": "CC BY-SA 4.0 (HotpotQA)",
        "msmarco_passage": "MS MARCO terms: non-commercial research use",
        "beir_scifact": "CC BY-NC 2.0 (SciFact)",
        "beir_nfcorpus": "NFCorpus terms (academic research use) - confirm before redistribution",
        "pubmedqa_labeled": "MIT (PubMedQA)",
    },
    "sources": {
        "hotpotqa_distractor": "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json",
        "msmarco_passage": "huggingface: microsoft/ms_marco v2.1 validation",
        "beir_scifact": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
        "beir_nfcorpus": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip",
        "pubmedqa_labeled": "huggingface: qiaojin/PubMedQA pqa_labeled",
    },
}

DOMAIN = {"hotpotqa_distractor": "general", "msmarco_passage": "general",
          "beir_scifact": "biomedical", "beir_nfcorpus": "biomedical"}


def ensure_dirs() -> None:
    for p in PATHS.values():
        Path(p).mkdir(parents=True, exist_ok=True)


def dump_config(path: Path | None = None) -> Path:
    ensure_dirs()
    path = path or (ROOT / "configs" / "config.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(CONFIG, f, indent=2, default=str)
    return path
