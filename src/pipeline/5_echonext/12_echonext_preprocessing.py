#!/usr/bin/env python3
"""Step 12. EchoNext preprocessing and waveform cache.

EchoNext 1.1.1 (PhysioNet): all 5,442 rows of the official test split, and the 27,486 patients in train/val who do not overlap with MIMIC and
can be used for external validation (row numbers from step 07).
1. Age and sex in the metadata are checked row by row against tabular_features.npy (train, val and test splits).
2. Waveforms are read as a stream from the zip (float64 [N,1,2500,12]), resampled from 250 Hz to 500 Hz (Kaiser-window polyphase filter)
   and z-scored per lead, as for MIMIC.
This step processes waveforms only: no labels are computed and no model is called; labels and predictions are in step 19.
out: outputs/2_core/12_echonext/{cache/echonext_test_all.npy, cache/echonext_fresh_{train,val}.npy, summary.json}
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C
import config_core as V
from lib.model_definitions import standardize_per_lead
from lib.core.common import write_json

ECHONEXT_NAME = "echonext-a-dataset-for-detecting-echocardiogram-confirmed-structural-heart-disease-from-ecgs-1.1.1"


# ---------------------------------------------------------------- EchoNext
def echonext_meta() -> pd.DataFrame:
    with zipfile.ZipFile(C.ECHONEXT_ZIP) as z:
        return pd.read_csv(io.BytesIO(z.read(f"{ECHONEXT_NAME}/echonext_metadata_100k.csv")), low_memory=False)


def check_alignment(meta: pd.DataFrame, split: str) -> dict:
    """Column 0 of tabular_features.npy is sex and column 1 is age (after a linear transformation); checked row by row against the metadata."""
    part = meta[meta.split.eq(split)].reset_index(drop=True)
    with zipfile.ZipFile(C.ECHONEXT_ZIP) as z:
        tab = np.load(io.BytesIO(z.read(f"{ECHONEXT_NAME}/EchoNext_{split}_tabular_features.npy")))
    if len(tab) != len(part):
        raise RuntimeError(f"EchoNext {split}: tabular rows {len(tab)} != metadata rows {len(part)}")
    age = part.age_at_ecg.to_numpy(float)
    b, a = np.polyfit(age, tab[:, 1], 1)
    resid = np.abs(tab[:, 1] - (a + b * age)).max()
    male = part.sex.eq("male").to_numpy()
    levels = {bool(m): set(np.round(tab[male == m, 0], 6)) for m in (True, False)}
    ok = resid < 1e-6 * max(1.0, np.abs(tab[:, 1]).max()) and all(len(v) == 1 for v in levels.values()) and levels[True] != levels[False]
    if not ok:
        raise RuntimeError(f"EchoNext {split}: metadata and tabular features are misaligned (max residual {resid:.2e})")
    return {"split": split, "rows": len(part), "age_max_residual": float(resid)}


def echonext_cache(meta: pd.DataFrame, split: str, keep_rows: np.ndarray, path: Path) -> np.ndarray:
    """Stream float64 [N,1,2500,12] from the zip, keep only keep_rows, resample 250→500 Hz, then z-score per lead (as in step 06)."""
    if path.exists():
        return np.load(path, mmap_mode="r")
    path.parent.mkdir(parents=True, exist_ok=True)
    n_split = int(meta.split.eq(split).sum())
    mask = np.zeros(n_split, bool)
    mask[keep_rows] = True
    order = np.argsort(keep_rows)
    if not (np.diff(keep_rows[order]) > 0).all():
        raise RuntimeError("Duplicate EchoNext rows")
    partial = path.with_suffix(".partial.npy")
    array = np.lib.format.open_memmap(partial, mode="w+", dtype="float16", shape=(len(keep_rows), 12, C.N_SAMPLES))
    position = np.empty(n_split, dtype=np.int64)
    position[keep_rows] = np.arange(len(keep_rows))
    with zipfile.ZipFile(C.ECHONEXT_ZIP) as archive, archive.open(f"{ECHONEXT_NAME}/EchoNext_{split}_waveforms.npy") as stream:
        version = np.lib.format.read_magic(stream)
        shape, _, dtype = np.lib.format._read_array_header(stream, version)
        if shape != (n_split, 1, 2500, 12):
            raise RuntimeError(f"Unexpected EchoNext {split} shape {shape}")
        last = int(keep_rows.max())
        for start in range(0, n_split, 256):
            if start > last:
                break
            n = min(256, n_split - start)
            wave = np.frombuffer(stream.read(n * 2500 * 12 * dtype.itemsize), dtype=dtype).reshape(n, 1, 2500, 12)
            sel = np.flatnonzero(mask[start:start + n])
            if len(sel):
                x = wave[sel][:, 0].transpose(0, 2, 1).astype(np.float32)
                x = resample_poly(x, 2, 1, axis=2, window=("kaiser", 5.0), padtype="constant")
                for j, rec in zip(sel, x):
                    array[position[start + j]] = standardize_per_lead(rec).astype("float16")
    array.flush()
    del array
    partial.rename(path)
    return np.load(path, mmap_mode="r")


ECHONEXT_COLUMNS = ["ecg_key", "patient_key", "age_at_ecg", "sex", "lvef_value", "lvef_lte_45_flag",
                    "ventricular_rate", "pr_interval", "qrs_duration", "qt_corrected", "location_setting", "race_ethnicity", "split"]


def echonext_caches(meta, out_dir: Path, limit: int | None = None) -> tuple[dict, dict]:
    """Row tables and waveform caches for all 5,442 rows of the official test split (≤45% flag) and the EchoNext external validation set
    (the 27,486 patients in train/val).
    No labels are computed and no model is called here. limit only keeps the first rows for code dry runs."""
    missing = [c for c in ECHONEXT_COLUMNS if c not in meta]
    if missing:
        raise RuntimeError(f"EchoNext metadata lacks {missing}")
    test = meta[meta.split.eq("test")].copy().reset_index(drop=True)
    test["source_split_row"] = np.arange(len(test))
    if limit:
        test = test.head(limit)
    fresh_ids = pd.read_csv(V.S07 / "echonext_fresh_ids.csv.gz")
    tables = {"echonext_test": test.assign(row=np.arange(len(test)), cache="test")}
    cache = {"test": echonext_cache(meta, "test", test.source_split_row.to_numpy(), out_dir / "echonext_test_all.npy")}
    parts = []
    for split in ("train", "val"):
        ids = fresh_ids[fresh_ids.split.eq(split)].sort_values("source_split_row")
        if limit:
            ids = ids.head(limit)
        cache[split] = echonext_cache(meta, split, ids.source_split_row.to_numpy(), out_dir / f"echonext_fresh_{split}.npy")
        part = meta[meta.split.eq(split)].reset_index(drop=True).iloc[ids.source_split_row.to_numpy()].copy()
        if not part.ecg_key.to_numpy().tolist() == ids.ecg_key.tolist():
            raise RuntimeError("EchoNext-fresh row mapping failed")
        parts.append(part.assign(row=np.arange(len(part)), cache=split))
    tables["echonext_fresh"] = pd.concat(parts, ignore_index=True)
    for name, t in tables.items():
        for c, g in t.groupby("cache"):
            if len(cache[c]) != len(g) or not np.array_equal(g.row.to_numpy(), np.arange(len(g))):
                raise RuntimeError(f"{name}: cache '{c}' rows do not match the table")
    return tables, cache


def echonext_labels(t: pd.DataFrame) -> pd.DataFrame:
    """Labels and covariates (called by step 19; label is LVEF≤40%, and step 19 additionally sets the primary endpoint LVEF<50%)."""
    t = t.copy()
    ef = pd.to_numeric(t.lvef_value, errors="coerce")
    t["lvef_v2"] = ef
    t["label"] = (ef <= 40).astype(float).where(ef.notna())
    t["label35"] = (ef <= 35).astype(float).where(ef.notna())
    t["label45"] = pd.to_numeric(t.lvef_lte_45_flag, errors="coerce")
    t["age"], t["sex_male"] = t.age_at_ecg, t.sex.eq("male").astype(float)
    t["ecg_HR"], t["ecg_PR"], t["ecg_QRS"], t["ecg_QTc"] = t.ventricular_rate, t.pr_interval, t.qrs_duration, t.qt_corrected
    return t


def cache_summary(array, n=256) -> dict:
    """Waveforms only: per-lead mean/SD of the first n rows (should be about 0/1 after z-scoring) and the number of non-finite values."""
    x = np.asarray(array[:n], dtype=np.float32)
    return {"rows": int(len(array)), "nonfinite": int((~np.isfinite(x)).sum()),
            "lead_mean_abs_max": round(float(np.abs(x.mean(axis=2)).max()), 4), "lead_sd_median": round(float(np.median(x.std(axis=2))), 4)}


def main() -> None:
    meta = echonext_meta()
    summary = {"alignment": [check_alignment(meta, s) for s in ("train", "val", "test")]}
    tables, caches = echonext_caches(meta, V.S12 / "cache")
    summary["rows"] = {k: len(t) for k, t in tables.items()}
    summary["cache"] = {k: cache_summary(a) for k, a in caches.items()}
    write_json(V.S12 / "summary.json", summary)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
