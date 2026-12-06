"""Shared utilities of HF-ECGNet-EF: splits using only the hash of the ID, held-out guard, import of step scripts as modules, file hashing, waiting for the GPU."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import config_ef as V3


def _digest(value, salt: str) -> int:
    return int(hashlib.sha256(f"{int(value)}|{salt}".encode()).hexdigest(), 16)


def hash_unit(ids, salt: str) -> np.ndarray:
    return np.asarray([(_digest(v, salt) >> 196) / float(1 << 60) for v in ids])


def split_of(ids) -> np.ndarray:
    u = hash_unit(ids, V3.SPLIT_SALT)
    lo, hi = V3.SPLIT_CUTS
    return np.where(u < lo, "train", np.where(u < hi, "validation", "test"))


def fold_of(ids) -> np.ndarray:
    return np.asarray([_digest(v, V3.FOLD_SALT) % V3.N_FOLDS for v in ids], dtype=int)


def step_module(name: str):
    """Import a step script as a module (only its functions are called; main is not run)."""
    path, = C.PIPELINE.glob(f"*/{name}.py")
    spec = importlib.util.spec_from_file_location(f"step_{name}", path)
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
    h = hashlib.sha256()
    for v in sorted(map(str, values)):
        h.update(v.encode() + b"\n")
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def suppress(n: int):
    return "<10" if 0 < int(n) < 10 else int(n)


# ---------------------------------------------------------------- held-out guard
def heldout() -> set[int]:
    """Validation-set and test-set patients of the HF-ECGNet-EF split (those among all patients with a heart failure code whose hash falls in validation/test)."""
    r = pd.read_csv(V3.S13 / "heldout_v3.csv.gz")
    return set(r.subject_id.astype(int))


def assert_trainable(ids, what: str = "training table") -> None:
    bad = set(map(int, ids)) & heldout()
    if bad:
        raise RuntimeError(f"{what} contains {len(bad)} v3 validation/test patients")


def wait_gpu_free(max_wait_s: int = 7200, poll_s: int = 30) -> None:
    """Wait while another compute job is on the GPU (the remote desktop daemon excepted); stop on timeout. Called before each GPU job starts."""
    import os
    import subprocess
    import time
    t0 = time.time()
    while True:
        lines = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                               capture_output=True, text=True).stdout.strip().splitlines()
        others = [ln for ln in lines if ln and "gnome-remote-desktop" not in ln and not ln.startswith(f"{os.getpid()},")]
        if not others:
            return
        if time.time() - t0 > max_wait_s:
            raise SystemExit(f"GPU busy for {max_wait_s}s: {others}")
        print(f"GPU busy, waiting: {others}", flush=True)
        time.sleep(poll_s)
