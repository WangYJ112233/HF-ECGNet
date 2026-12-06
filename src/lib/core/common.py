"""Shared utilities: splits and folds based on the hash of subject_id, import of step scripts as modules, file hashing. No outcome is read."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import config_core as V


def _digest(value, salt: str) -> int:
    return int(hashlib.sha256(f"{int(value)}|{salt}".encode()).hexdigest(), 16)


def hash_unit(ids, salt: str) -> np.ndarray:
    """Uniform numbers in [0,1); the same id and salt always give the same value."""
    return np.asarray([(_digest(v, salt) >> 196) / float(1 << 60) for v in ids])


def fold_of(ids) -> np.ndarray:
    return np.asarray([_digest(v, V.FOLD_SALT) % V.N_FOLDS for v in ids], dtype=int)


def newcomer_split(ids) -> np.ndarray:
    u = hash_unit(ids, V.SPLIT_SALT)
    lo, hi = V.NEWCOMER_SPLIT
    return np.where(u < lo, "train", np.where(u < hi, "validation", "new_test"))


def load_step(name: str):
    """Import a step script as a module (file names start with a digit and cannot be imported directly); only its functions are called, main is not run."""
    path, = C.PIPELINE.glob(f"*/{name}.py")
    spec = importlib.util.spec_from_file_location(f"v1_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_ids(values) -> str:
    """Digest of an ID list: hashed line by line after sorting, independent of row order."""
    h = hashlib.sha256()
    for v in sorted(map(str, values)):
        h.update(v.encode() + b"\n")
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def suppress(n: int) -> int | str:
    """Cells <10 in aggregate outputs are not shown as exact counts (consistent with the MIMIC data use agreement)."""
    return "<10" if 0 < int(n) < 10 else int(n)


def mixed_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", format="mixed")
