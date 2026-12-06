#!/usr/bin/env python3
"""Step 10. Waveform quality control and cache (without reading outcomes).

Records: the LVEF training pool of step 07, heart-failure index pairs (all splits), heart-failure follow-up pairs (hf_fresh), baseline ECGs
of the step-04 mortality cohort, the mortality multi-ECG table, ED-visit ECGs (ed_fresh, MIMIC-ED test set).
Each record is decoded once (same decoder as steps 05/06, compact zip index) → QC metrics (inspect_waveform) → QC rules of step 05 (apply_rules)
→ per-lead z-score (standardize_per_lead) → written as float16 to outputs/2_core/10_cache/mimic_v2_float16.npy.
Consistency checks: for records shared with steps 05/06, the QC result must be identical and 500 sampled cache rows must be bit-identical.
out: mimic_v2_float16.npy, mimic_v2_index.csv.gz (path, cache_row, qc_pass, reasons), qc_metrics.csv.gz, summary.json
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C
import config_core as V
from lib.model_definitions import standardize_per_lead
from lib.core import data as D
from lib.core.common import load_step, write_json
from lib.waveform_qc import inspect_waveform

WORKERS = 16


def work(key: str):
    try:
        wave = D.decode_mv(key)
    except Exception as error:  # same failure record as _mimic_metric in step 05
        return key, {"cohort": "MIMIC", "record_key": key, "decoder_success": False, "shape_valid": False, "finite_values": False,
                     "decoder_error": f"{type(error).__name__}: {error}"}, None
    metrics = inspect_waveform("MIMIC", key, wave)
    try:
        z = standardize_per_lead(wave).astype("float16")
    except Exception:
        z = None
    return key, metrics, z


def keys() -> list[str]:
    k = set(pd.read_csv(V.S07 / "lvef_pool.csv.gz", usecols=["ecg_path"]).ecg_path.astype(str))
    k |= set(pd.read_csv(V.S07 / "lvef_index_v2.csv.gz", usecols=["ecg_path"]).ecg_path.astype(str))
    k |= set(pd.read_csv(V.S07 / "hf_fresh.csv.gz", usecols=["path"]).path.astype(str))
    k |= set(pd.read_csv(C.S04 / "mortality_mimic.precheck.csv.gz", usecols=["path"]).path.astype(str))
    k |= set(pd.read_csv(V.S07 / "mortality_multi_ecg.csv.gz", usecols=["path"]).path.astype(str))
    k |= set(pd.read_csv(V.S07 / "ed_fresh.csv.gz", usecols=["path"]).path.astype(str))
    return sorted(k)


def main() -> None:
    V.S10.mkdir(parents=True, exist_ok=True)
    array_path, index_path = V.S10 / "mimic_v2_float16.npy", V.S10 / "mimic_v2_index.csv.gz"
    if array_path.exists() and index_path.exists():
        raise SystemExit(f"{array_path} exists; delete outputs/2_core/10_cache to rebuild")
    started = time.time()
    all_keys = keys()
    index = D.member_index(all_keys)
    print(f"records {len(all_keys):,}; zip index {time.time() - started:.0f}s", flush=True)
    partial = V.S10 / "mimic_v2_float16.partial.npy"
    array = np.lib.format.open_memmap(partial, mode="w+", dtype="float16", shape=(len(all_keys), 12, C.N_SAMPLES))
    position = {k: i for i, k in enumerate(all_keys)}
    metrics = []
    with mp.get_context("fork").Pool(WORKERS, initializer=D.init_worker, initargs=(index,)) as pool:
        for n, (key, m, z) in enumerate(pool.imap_unordered(work, all_keys, chunksize=64), 1):
            metrics.append(m)
            if z is not None:
                array[position[key]] = z
            if n % 10000 == 0:
                print(f"{n:,}/{len(all_keys):,} {time.time() - started:.0f}s", flush=True)
    array.flush()
    del array
    s06 = load_step("05_waveform_qc")
    audit = s06.apply_rules(pd.DataFrame(metrics)).set_index("record_key").loc[all_keys]
    audit.reset_index().to_csv(V.S10 / "qc_metrics.csv.gz", index=False, compression="gzip")
    idx = pd.DataFrame({"path": all_keys, "cache_row": np.arange(len(all_keys)), "qc_pass": audit.waveform_valid_qc_v2.to_numpy(bool),
                        "reasons": audit.waveform_qc_v2_failure_reasons.to_numpy()})

    # consistency of the QC result and the cache with steps 05/06
    v1 = pd.read_csv(C.S05 / "waveform_quality_audit.csv.gz", usecols=["cohort", "record_key", "waveform_valid_qc_v2"])
    v1 = v1[v1.cohort.eq("MIMIC")].set_index("record_key").waveform_valid_qc_v2
    both = idx[idx.path.isin(v1.index)]
    if not (both.qc_pass.to_numpy() == v1.loc[both.path].to_numpy(bool)).all():
        raise RuntimeError("v2 QC disagrees with v1 QC on shared records")
    partial.rename(array_path)
    cache = np.load(array_path, mmap_mode="r")
    old = np.load(C.S06 / "mimic_zscore_float16.npy", mmap_mode="r")
    old_idx = pd.read_csv(C.S06 / "mimic_index.csv.gz")
    shared = old_idx[old_idx.path.astype(str).isin(position)].sample(n=min(500, len(old_idx)), random_state=C.SEED)
    for p, r in zip(shared.path.astype(str), shared.cache_row):
        if not np.array_equal(cache[position[p]], old[r]):
            raise RuntimeError("v2 cache differs from v1 cache on a shared record")
    idx.to_csv(index_path, index=False, compression="gzip")
    summary = {"records": len(idx), "qc_pass": int(idx.qc_pass.sum()), "qc_fail": int((~idx.qc_pass).sum()),
               "shared_with_v1_qc": len(both), "v1_cache_rows_checked_bitwise": len(shared), "seconds": round(time.time() - started)}
    write_json(V.S10 / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
