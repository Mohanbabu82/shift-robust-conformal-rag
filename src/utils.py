"""Shared utilities: seeding, logging, timing, IO, device detection."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import time
import unicodedata
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PATHS


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_logger(name: str = "srccf") -> logging.Logger:
    log = logging.getLogger(name)
    if not log.handlers:
        log.setLevel(logging.INFO)
        h = logging.StreamHandler(); h.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S"))
        log.addHandler(h)
        Path(PATHS["logs"]).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(PATHS["logs"]) / "pipeline.log"); fh.setFormatter(h.formatter)
        log.addHandler(fh)
    return log


@contextmanager
def timer(label: str, log=None):
    t0 = time.time()
    yield
    msg = f"[time] {label}: {time.time() - t0:.1f}s"
    (log or get_logger()).info(msg)


def device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


_WS = re.compile(r"\s+")


def clean_text(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    x = unicodedata.normalize("NFKC", str(x))
    return _WS.sub(" ", x).strip()


def norm_key(x: str) -> str:
    """Normalization used for duplicate detection (lowercase, alphanumerics only)."""
    return re.sub(r"[^a-z0-9]+", " ", clean_text(x).lower()).strip()


def short_hash(x: str, n: int = 16) -> str:
    return hashlib.sha1(x.encode("utf-8")).hexdigest()[:n]


def save_df(df: pd.DataFrame, name: str, folder: str = "results") -> Path:
    p = Path(PATHS[folder]); p.mkdir(parents=True, exist_ok=True)
    path = p / name
    if name.endswith(".csv"):
        df.to_csv(path, index=False)
    else:
        df.to_parquet(path, index=False)
    return path


def save_json(obj, name: str, folder: str = "logs") -> Path:
    p = Path(PATHS[folder]); p.mkdir(parents=True, exist_ok=True)
    with open(p / name, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    return p / name
