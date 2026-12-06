"""Reading of the HF-ECGNet-EF supervised cache (shared by Steps 16, 18 and 19)."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config_ef as V3


class SupCache:
    """Supervised cache (Step 14): prep = std | uni; the QC result does not depend on the preprocessing."""

    def __init__(self, prep: str):
        self.array = np.load(V3.S14 / f"sup_{prep}.npy", mmap_mode="r")
        idx = pd.read_csv(V3.S14 / "sup_index.csv.gz")
        self.row = dict(zip(idx.path.astype(str), idx.cache_row))
        self.qc = dict(zip(idx.path.astype(str), idx.qc_pass.astype(bool)))

    def rows(self, paths):
        return np.asarray([self.row[str(p)] for p in paths], dtype=np.int64)

    def passes(self, paths):
        return np.asarray([self.qc.get(str(p), False) for p in paths], dtype=bool)
