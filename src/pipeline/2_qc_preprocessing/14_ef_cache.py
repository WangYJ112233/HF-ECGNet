#!/usr/bin/env python3
"""Step 14. Waveform caches for HF-ECGNet-EF (supervised and pretraining caches).

(no argument) Supervised cache: training pool (14 d, which contains all ECGs of the 7 d and 24 h pools), heart-failure
           index pairs (all splits), heart-failure follow-up pairs (all splits).
           --check only verifies that the step-13 training pools, out-of-fold rows and evaluation sets are all in
           the existing cache (otherwise it stops; delete sup_* and rebuild).
           Each record is decoded once (-32768 -> missing) -> QC (missing samples filled with the lead median, then
           the step-05 metrics and rules) -> two float16 caches: standard preprocessing (std) and unified
           preprocessing (uni).
           Checks: for shared records without missing samples, the QC result equals that of step 10 and the std
           cache is bit-identical to the step-10 cache (500 records sampled).
--pretrain std|uni  Pretraining cache: all records of the step-13 pretraining table, built only for the
           preprocessing selected at stage 4 of the step-17 selection rule.
out: outputs/3_ef/14_cache/{sup_std.npy, sup_uni.npy, sup_index.csv.gz,
     pretrain_<prep>.npy, pretrain_index_<prep>.csv.gz, summary*.json}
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
import config as C  # noqa: E402
import config_core as V  # noqa: E402
from lib.core import data as D  # noqa: E402
from lib.waveform_qc import inspect_waveform  # noqa: E402
from hflib import decode as DEC  # noqa: E402
from hflib.common import step_module, write_json  # noqa: E402

WORKERS = 16
_READER = None


def init(index):
    global _READER
    _READER = D.CompactZip(C.MIMIC_ECG_ZIP, index)


def work(args):
    key, preps = args
    try:
        x = DEC.decode_key(_READER, key)
    except Exception as error:
        return key, {"cohort": "MIMIC", "record_key": key, "decoder_success": False, "shape_valid": False, "finite_values": False,
                     "decoder_error": f"{type(error).__name__}: {error}"}, 0, None
    n_missing = int(np.isnan(x).sum())
    metrics = inspect_waveform("MIMIC", key, DEC.fill_for_qc(x))
    out = [DEC.preprocess(x, p).astype("float16") for p in preps]
    return key, metrics, n_missing, out


def build(keys: list[str], preps: list[str], paths: list[Path], log_every=20000):
    index = D.member_index(keys)
    pos = {k: i for i, k in enumerate(keys)}
    partial = [p.with_suffix(".partial.npy") for p in paths]
    arrays = [np.lib.format.open_memmap(p, mode="w+", dtype="float16", shape=(len(keys), 12, C.N_SAMPLES)) for p in partial]
    metrics, missing, t0 = [], {}, time.time()
    with mp.get_context("fork").Pool(WORKERS, initializer=init, initargs=(index,)) as pool:
        for n, (key, m, nm, out) in enumerate(pool.imap_unordered(work, [(k, preps) for k in keys], chunksize=64), 1):
            metrics.append(m)
            missing[key] = nm
            if out is not None:
                for a, z in zip(arrays, out):
                    a[pos[key]] = z
            if n % log_every == 0:
                print(f"{n:,}/{len(keys):,} {time.time() - t0:.0f}s", flush=True)
    for a in arrays:
        a.flush()
    del arrays
    for p, q in zip(partial, paths):
        p.rename(q)
    audit = step_module("05_waveform_qc").apply_rules(pd.DataFrame(metrics)).set_index("record_key").loc[keys]
    idx = pd.DataFrame({"path": keys, "cache_row": np.arange(len(keys)), "qc_pass": audit.waveform_valid_qc_v2.to_numpy(bool),
                        "reasons": audit.waveform_qc_v2_failure_reasons.to_numpy(), "n_missing": [missing[k] for k in keys]})
    return idx, round(time.time() - t0)


def supervised_keys() -> set:
    keys = set(pd.read_csv(V3.S13 / "pool_14d.csv.gz", usecols=["ecg_path"]).ecg_path.astype(str))
    for w in V3.WINDOWS:
        sub = set(pd.read_csv(V3.S13 / f"pool_{w}.csv.gz", usecols=["ecg_path"]).ecg_path.astype(str))
        if not sub <= keys:
            raise RuntimeError(f"pool {w} is not a subset of the 14 d pool")
    # evaluation sets: pairs picked in step 13 by LVEF<50% classifiability; the step-07 pairs (picked by ≤40%) are cached as well
    keys |= set(pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["ecg_path"]).ecg_path.astype(str))
    keys |= set(pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", usecols=["ecg_path"]).ecg_path.astype(str))
    keys |= set(pd.read_csv(V3.S13 / "hf_followup_eval_ids.csv.gz", usecols=["path"]).path.astype(str))
    keys |= set(pd.read_csv(V.S07 / "lvef_index_v2.csv.gz", usecols=["ecg_path"]).ecg_path.astype(str))
    keys |= set(pd.read_csv(V.S07 / "hf_fresh.csv.gz", usecols=["path"]).path.astype(str))
    return keys


def check() -> None:
    have = set(pd.read_csv(V3.S14 / "sup_index.csv.gz", usecols=["path"]).path.astype(str))
    missing = supervised_keys() - have
    if missing:
        raise SystemExit(f"{len(missing)} records are not in the supervised cache; delete outputs/3_ef/14_cache/sup_* and rerun step 14")
    print(f"supervised cache covers all {len(have):,} required records", flush=True)


def supervised() -> None:
    out = V3.S14
    out.mkdir(parents=True, exist_ok=True)
    if (out / "sup_index.csv.gz").exists():
        raise SystemExit("supervised cache exists; delete outputs/3_ef/14_cache/sup_* to rebuild")
    keys = sorted(supervised_keys())
    print(f"supervised records {len(keys):,}", flush=True)
    idx, secs = build(keys, ["std", "uni"], [out / "sup_std.npy", out / "sup_uni.npy"])
    # ---- consistency with the step-10 cache (records without missing samples)
    v2 = pd.read_csv(V.S10 / "mimic_v2_index.csv.gz")
    both = idx.merge(v2, on="path", suffixes=("", "_v2"))
    clean = both[both.n_missing.eq(0)]
    if not (clean.qc_pass.to_numpy() == clean.qc_pass_v2.to_numpy()).all():
        raise RuntimeError("v3 QC differs from v2 QC on records without missing samples")
    cache, old = np.load(out / "sup_std.npy", mmap_mode="r"), np.load(V.S10 / "mimic_v2_float16.npy", mmap_mode="r")
    check = clean.sample(n=min(500, len(clean)), random_state=V3.BOOT_SEED)
    for r, r2 in zip(check.cache_row, check.cache_row_v2):
        if not np.array_equal(cache[r], old[r2]):
            raise RuntimeError("v3 std cache differs from v2 cache on a record without missing samples")
    idx.to_csv(out / "sup_index.csv.gz", index=False, compression="gzip")
    with_missing = idx[idx.n_missing.gt(0)]
    summary = {"records": len(idx), "qc_pass": int(idx.qc_pass.sum()), "records_with_missing_samples": len(with_missing),
               "records_with_missing_qc_pass": int(with_missing.qc_pass.sum()), "shared_with_v2": len(both),
               "shared_with_v2_with_missing": int(both.n_missing.gt(0).sum()),
               "qc_changed_vs_v2_among_missing": int((both.n_missing.gt(0) & both.qc_pass.ne(both.qc_pass_v2)).sum()),
               "v2_cache_rows_checked_bitwise": len(check), "seconds": secs}
    write_json(out / "summary_supervised.json", summary)
    print(summary, flush=True)


def pretrain_cache(prep: str) -> None:
    out = V3.S14
    if (out / f"pretrain_index_{prep}.csv.gz").exists():
        print(f"pretraining cache ({prep}) exists", flush=True)
        return
    pre = pd.read_csv(V3.S13 / "pretrain_records.csv.gz")
    keys = sorted(pre.path.astype(str).unique())
    print(f"pretraining records {len(keys):,} ({prep})", flush=True)
    idx, secs = build(keys, [prep], [out / f"pretrain_{prep}.npy"], log_every=50000)
    idx["prep"] = prep
    idx.to_csv(out / f"pretrain_index_{prep}.csv.gz", index=False, compression="gzip")
    s = {"records": len(idx), "qc_pass": int(idx.qc_pass.sum()), "with_missing": int(idx.n_missing.gt(0).sum()), "prep": prep, "seconds": secs}
    write_json(out / f"summary_pretrain_{prep}.json", s)
    print(s, flush=True)


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    elif "--pretrain" in sys.argv:
        pretrain_cache(sys.argv[sys.argv.index("--pretrain") + 1])
    else:
        supervised()
