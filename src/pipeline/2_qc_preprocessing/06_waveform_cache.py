#!/usr/bin/env python3
"""Step 06. Model-input caches (float16, [N, 12, 5000], standard lead order) and lead-order check.

MIMIC: raw WFDB -> mV -> per-record, per-lead z-score, clipped to +/-12.
EchoNext: official test split with non-missing EF; 250 -> 500 Hz (resample_poly up=2, down=1, kaiser 5.0), then z-score.
Lead-order audit: the Einthoven/Goldberger relations (III=II-I, aVF=(II+III)/2, aVL=(I-III)/2, aVR=-(I+II)/2)
are checked on a sample from each source, so that errors such as swapped aVL/aVF cannot enter the model unnoticed.
"""
from __future__ import annotations

import io
import json
import multiprocessing as mp
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C
from lib.model_definitions import read_wfdb_fmt16_millivolts, standardize_per_lead

ECHONEXT_NAME = "echonext-a-dataset-for-detecting-echocardiogram-confirmed-structural-heart-disease-from-ecgs-1.1.1"


def _decode(key: str) -> np.ndarray:
    wave = read_wfdb_fmt16_millivolts(f"{C.MIMIC_ECG_DATASET}/{key}.hea", zip_path=C.MIMIC_ECG_ZIP)
    return standardize_per_lead(wave).astype("float16")


def mimic_cache() -> pd.DataFrame:
    array_path, index_path = C.S06 / "mimic_zscore_float16.npy", C.S06 / "mimic_index.csv.gz"
    pm = pd.read_csv(C.S04 / "phenotype_mimic.csv.gz", usecols=["ecg_path"]).rename(columns={"ecg_path": "path"})
    mm = pd.read_csv(C.S04 / "mortality_mimic.csv.gz", usecols=["path"])
    keys = sorted(set(pm.path.astype(str)) | set(mm.path.astype(str)))
    if array_path.exists() and index_path.exists():  # reuse if already built; to rebuild from scratch, delete outputs/1_cohort/06_waveform_cache/
        index = pd.read_csv(index_path)
        if sorted(index.path.astype(str)) != keys:
            raise RuntimeError(f"Cached MIMIC records differ from cohorts; delete {array_path} to rebuild")
        return index
    started = time.time()
    partial = C.S06 / "mimic_zscore_float16.partial.npy"
    array = np.lib.format.open_memmap(partial, mode="w+", dtype="float16", shape=(len(keys), 12, 5000))
    with mp.get_context("fork").Pool(14) as pool:
        for number, wave in enumerate(pool.imap(_decode, keys, chunksize=32)):
            array[number] = wave
            if (number + 1) % 2500 == 0:
                print(f"MIMIC cache {number+1:,}/{len(keys):,} {time.time()-started:.0f}s", flush=True)
    array.flush()
    del array
    partial.rename(array_path)
    index = pd.DataFrame({"path": keys, "cache_row": np.arange(len(keys))})
    index.to_csv(index_path, index=False, compression="gzip")
    return index


def echonext_cohort_and_cache() -> None:
    table_path, array_path = C.S04 / "echonext_test.csv.gz", C.S06 / "echonext_adapted_float16.npy"
    if table_path.exists() and array_path.exists():
        return
    with zipfile.ZipFile(C.ECHONEXT_ZIP) as archive:
        meta = pd.read_csv(io.BytesIO(archive.read(f"{ECHONEXT_NAME}/echonext_metadata_100k.csv")), low_memory=False)
        test = meta[meta.split.eq("test")].copy().reset_index(drop=True)
        test["source_split_row"] = np.arange(len(test))
        if not (test.patient_key.is_unique and test.ecg_key.is_unique and test.most_recent_ecg.eq(1).all() and test.age_at_ecg.ge(18).all()):
            raise ValueError("Unexpected EchoNext test table")
        ef = pd.to_numeric(test.lvef_value, errors="raise")
        known = test[ef.notna()].copy()
        known["hf_ef40"] = pd.to_numeric(known.lvef_value).le(40).astype(int)
        known["age"] = known.age_at_ecg
        known["sex_male"] = known.sex.map({"male": 1, "female": 0})
        for split in ("train", "val"):
            if set(known.patient_key) & set(meta.loc[meta.split.eq(split), "patient_key"]):
                raise ValueError(f"Patient overlap with EchoNext {split}")
        flow = [("all_metadata", len(meta)), ("official_test", len(test)), ("excluded_missing_numeric_ef", len(test) - len(known)),
                ("included_unique_patients", len(known)), ("included_ef_le40", int(known.hf_ef40.sum()))]
        pd.DataFrame(flow, columns=["stage", "rows"]).to_csv(C.S04 / "echonext_flow.csv", index=False)
        mask = np.zeros(len(test), bool)
        mask[known.source_split_row.to_numpy()] = True
        array = np.lib.format.open_memmap(array_path, mode="w+", dtype="float16", shape=(len(known), 12, 5000))
        with archive.open(f"{ECHONEXT_NAME}/EchoNext_test_waveforms.npy") as stream:
            version = np.lib.format.read_magic(stream)
            shape, _, dtype = np.lib.format._read_array_header(stream, version)
            if shape != (len(test), 1, 2500, 12):
                raise ValueError(f"Unexpected EchoNext shape {shape}")
            out = 0
            for start in range(0, len(test), 128):
                n = min(128, len(test) - start)
                raw = stream.read(n * 2500 * 12 * dtype.itemsize)
                wave = np.frombuffer(raw, dtype=dtype).reshape(n, 1, 2500, 12)
                keep = mask[start:start + n]
                if keep.any():
                    x = wave[keep][:, 0].transpose(0, 2, 1).astype(np.float32)
                    x = resample_poly(x, 2, 1, axis=2, window=("kaiser", 5.0), padtype="constant")
                    for record in x:
                        array[out] = standardize_per_lead(record).astype("float16")
                        out += 1
        array.flush()
    if out != len(known):
        raise ValueError("EchoNext row alignment failed")
    known.drop(columns=["age_at_ecg"], errors="ignore").to_csv(table_path, index=False, compression="gzip")
    print(f"EchoNext patients {len(known):,}; EF<=40 {int(known.hf_ef40.sum()):,}", flush=True)


def lead_correlations(batch: np.ndarray) -> dict:
    """batch [N,12,T]. Amplitude ratios are lost under z-scoring, so correlation coefficients are compared rather than equalities."""
    i, ii, iii, avr, avl, avf = [batch[:, k] for k in range(6)]

    def corr(a, b):
        a = a - a.mean(axis=1, keepdims=True)
        b = b - b.mean(axis=1, keepdims=True)
        denominator = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1)) + 1e-9
        return float(np.nanmedian((a * b).sum(axis=1) / denominator))
    return {"aVF_vs_II+III": corr(avf, ii + iii), "aVL_vs_I-III": corr(avl, i - iii), "aVR_vs_-(I+II)": corr(avr, -(i + ii)),
            "aVF_vs_I-III (swap check)": corr(avf, i - iii), "aVL_vs_II+III (swap check)": corr(avl, ii + iii)}


def lead_audit() -> None:
    rng = np.random.default_rng(C.SEED)
    rows = []
    mimic = np.load(C.S06 / "mimic_zscore_float16.npy", mmap_mode="r")
    sel = np.sort(rng.choice(len(mimic), 400, replace=False))
    rows.append({"source": "MIMIC model input (rebuilt)", **lead_correlations(np.asarray(mimic[sel], dtype="float32"))})
    en = np.load(C.S06 / "echonext_adapted_float16.npy", mmap_mode="r")
    s = np.sort(rng.choice(len(en), 400, replace=False))
    rows.append({"source": "EchoNext adapted", **lead_correlations(np.asarray(en[s], dtype="float32"))})
    audit = pd.DataFrame(rows)
    C.AUDIT.mkdir(parents=True, exist_ok=True)
    audit.to_csv(C.AUDIT / "lead_order_audit.csv", index=False)
    print(audit.round(3).to_string(index=False))


def main() -> None:
    C.S06.mkdir(parents=True, exist_ok=True)
    mimic_cache()
    echonext_cohort_and_cache()
    lead_audit()


if __name__ == "__main__":
    main()
