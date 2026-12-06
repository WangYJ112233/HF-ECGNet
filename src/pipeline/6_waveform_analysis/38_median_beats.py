#!/usr/bin/env python3
"""Step 38. 12-lead median beats of each set.

The input is the waveform the models actually see (per-lead z-scores after the common preprocessing, 500 Hz, 10 s):
  MIMIC: from the supervised cache of step 14 (sup_uni), the ECGs of the training pool (±7 days), of the training-set out-of-fold rows, of the
         heart-failure index-admission pairs of the validation/test sets, and of the MIMIC-Return-visit test set pairs;
  EchoNext: the test and train/val caches of step 12.
Method as in steps 33 and 35 (hflib/beats.py): R peaks are detected in lead II (V5, I are used instead when fewer than 3 are found), and the
median is taken sample by sample over the window from 300 ms before to 500 ms after each R peak.
Waveforms only; no labels are read.
out: outputs/3_ef/38_median_beats/{mimic,echonext_test,echonext_train,echonext_val}.npy (float16, [N,12,400]) and the matching _index.csv.gz
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config_core as V  # noqa: E402
from hflib import beats as B  # noqa: E402

OUT = V3.V3 / "38_median_beats"
_ARR = None


def _init(path):
    global _ARR
    _ARR = np.load(path, mmap_mode="r")


def _work(rows):
    out = np.full((len(rows), 12, B.PRE + B.POST), np.nan, dtype=np.float16)
    meta = []
    for i, r in enumerate(rows):
        x = np.asarray(_ARR[r], dtype=np.float32)
        peaks, lead = B.r_peaks(x)
        mb, n = B.median_beat(x, peaks) if len(peaks) else (None, 0)
        if n:
            out[i] = mb.astype(np.float16)
        rr = float(np.median(np.diff(peaks)) / B.FS * 1000) if len(peaks) >= 2 else np.nan
        meta.append((int(r), int(n), int(lead), rr))
    return out, meta


def build(name: str, array_path: Path, rows: np.ndarray, extra: pd.DataFrame) -> None:
    if (OUT / f"{name}_index.csv.gz").exists():
        print(name, "exists", flush=True)
        return
    t0 = time.time()
    chunks = np.array_split(rows, max(1, len(rows) // 500))
    with mp.Pool(20, initializer=_init, initargs=(str(array_path),)) as pool:
        res = pool.map(_work, chunks)
    beats = np.concatenate([r[0] for r in res])
    meta = pd.DataFrame([m for r in res for m in r[1]], columns=["cache_row", "n_beats", "r_lead", "rr_ms"])
    if not np.array_equal(meta.cache_row.to_numpy(), rows):
        raise RuntimeError("row order changed")
    idx = pd.concat([extra.reset_index(drop=True), meta], axis=1)
    idx["beat_row"] = np.arange(len(idx))
    np.save(OUT / f"{name}.npy", beats)
    idx.to_csv(OUT / f"{name}_index.csv.gz", index=False, compression="gzip")
    print(name, len(idx), "no full beat:", int(idx.n_beats.eq(0).sum()), f"{time.time() - t0:.0f}s", flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sup = pd.read_csv(V3.S14 / "sup_index.csv.gz")
    keys = set(pd.read_csv(V3.S13 / "pool_7d.csv.gz", usecols=["ecg_path"]).ecg_path.astype(str))
    keys |= set(pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["ecg_path"]).ecg_path.astype(str))
    keys |= set(pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", usecols=["ecg_path"]).ecg_path.astype(str))
    keys |= set(pd.read_csv(V3.S13 / "hf_followup_eval_ids.csv.gz", usecols=["path"]).path.astype(str))
    s = sup[sup.path.astype(str).isin(keys) & sup.qc_pass].sort_values("cache_row")
    build("mimic", V3.S14 / "sup_uni.npy", s.cache_row.to_numpy(), s[["path"]])
    for name, f in (("echonext_test", "echonext_test_all.npy"), ("echonext_train", "echonext_fresh_train.npy"), ("echonext_val", "echonext_fresh_val.npy")):
        n = np.load(V.S12 / "cache" / f, mmap_mode="r").shape[0]
        build(name, V.S12 / "cache" / f, np.arange(n), pd.DataFrame({"row": np.arange(n)}))


if __name__ == "__main__":
    main()
