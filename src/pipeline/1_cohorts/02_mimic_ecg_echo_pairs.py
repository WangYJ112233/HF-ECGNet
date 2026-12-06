#!/usr/bin/env python3
"""Step 02. Pairing of MIMIC-IV ECGs with echocardiographic LVEF (no more than 24 hours apart).

raw: MIMIC-iv-ECG-All.zip/record_list.csv; mimic-iv-echo/structured-measurement.csv.gz
in : outputs/1_cohort/01_mimic_clinical/mimic_hf_clinical.csv.gz
out: mimic_ecg_candidates.csv.gz    all ECGs within 365 days before or after the index admission
     mimic_clinical_best_ecg.csv.gz best ECG per patient (during admission > before admission > after discharge) → mortality cohort
     mimic_ef_pairs_24h.csv.gz      best pair with |ECG−EF|≤24h → LVEF cohort
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C
from lib.rawio import mimic_ecg_csv

PRE_DAYS, POST_DAYS = 365, 365


def ecg_candidates(cohort: pd.DataFrame) -> pd.DataFrame:
    subjects = set(cohort.subject_id.astype("int64"))
    base = cohort[["subject_id", "hadm_id", "admittime", "dischtime"]].rename(columns={"hadm_id": "index_hadm_id"})
    pieces = []
    for chunk in mimic_ecg_csv("record_list.csv", chunksize=500_000, parse_dates=["ecg_time"]):
        chunk = chunk[chunk.subject_id.isin(subjects)]
        if chunk.empty:
            continue
        m = chunk.merge(base, on="subject_id", how="inner")
        start = m.admittime - pd.to_timedelta(PRE_DAYS, unit="D")
        end = m.dischtime + pd.to_timedelta(POST_DAYS, unit="D")
        m = m[(m.ecg_time >= start) & (m.ecg_time <= end)].copy()
        if m.empty:
            continue
        during = (m.admittime <= m.ecg_time) & (m.ecg_time <= m.dischtime)
        before = m.ecg_time < m.admittime
        m["ecg_timing_category"] = "post_discharge_window"
        m.loc[before, "ecg_timing_category"] = "pre_index_window"
        m.loc[during, "ecg_timing_category"] = "during_index_admission"
        from_adm = (m.ecg_time - m.admittime).dt.total_seconds() / 3600
        from_dis = (m.ecg_time - m.dischtime).dt.total_seconds() / 3600
        m["match_distance_hours"] = from_adm.abs()
        post = m.ecg_timing_category.eq("post_discharge_window")
        m.loc[post, "match_distance_hours"] = from_dis.loc[post].abs()
        m["match_priority"] = m.ecg_timing_category.map(
            {"during_index_admission": 0, "pre_index_window": 1, "post_discharge_window": 2})
        pieces.append(m)
    return pd.concat(pieces, ignore_index=True).sort_values(
        ["subject_id", "index_hadm_id", "match_priority", "match_distance_hours", "ecg_time", "study_id"])


def echo_lvef(subjects: set[int]) -> pd.DataFrame:
    columns = ["subject_id", "measurement_id", "measurement_datetime", "test_type", "measurement", "result"]
    pieces = []
    for chunk in pd.read_csv(C.MIMIC_ECHO_CSV, usecols=columns, chunksize=500_000,
                             parse_dates=["measurement_datetime"], low_memory=False):
        chunk = chunk[chunk.subject_id.isin(subjects) & chunk.measurement.isin({"lvef", "lvef_upper", "lvef_3d"})].copy()
        if len(chunk):
            chunk["result"] = pd.to_numeric(chunk.result, errors="coerce")
            pieces.append(chunk)
    long = pd.concat(pieces, ignore_index=True)
    index_cols = ["subject_id", "measurement_id", "measurement_datetime", "test_type"]
    wide = long.pivot_table(index=index_cols, columns="measurement", values="result", aggfunc="first").reset_index()
    return wide.rename_axis(columns=None)


def main() -> None:
    C.S02.mkdir(parents=True, exist_ok=True)
    clinical = pd.read_csv(C.S01 / "mimic_hf_clinical.csv.gz",
                           parse_dates=["admittime", "dischtime", "deathtime", "dod"], low_memory=False)
    candidates = ecg_candidates(clinical)
    candidates.drop(columns=["admittime", "dischtime"]).to_csv(C.S02 / "mimic_ecg_candidates.csv.gz", index=False, compression="gzip")
    print(f"ECG candidates {len(candidates):,}; patients {candidates.subject_id.nunique():,}", flush=True)

    best = candidates.groupby(["subject_id", "index_hadm_id"], as_index=False).head(1).rename(columns={"index_hadm_id": "hadm_id"})
    ecg_cols = ["subject_id", "hadm_id", "study_id", "ecg_time", "path", "ecg_timing_category"]
    with_ecg = clinical.merge(best[ecg_cols], on=["subject_id", "hadm_id"], how="left")
    with_ecg["has_matched_ecg"] = with_ecg.study_id.notna()
    with_ecg.to_csv(C.S02 / "mimic_clinical_best_ecg.csv.gz", index=False, compression="gzip")

    # LVEF: 5%–100%, from 365 days before admission to discharge, none after discharge; paired with an ECG of the same admission, absolute interval ≤24h
    echo = echo_lvef(set(clinical.subject_id.astype("int64")))
    valid = echo[echo.lvef.between(5.0, 100.0, inclusive="both")]
    adm = clinical[["subject_id", "hadm_id", "admittime", "dischtime"]]
    ef = valid.merge(adm, on="subject_id", how="inner")
    ef = ef[ef.measurement_datetime.between(ef.admittime - pd.to_timedelta(365, unit="D"), ef.dischtime)]
    ef = ef.sort_values(["subject_id", "hadm_id", "measurement_datetime", "measurement_id"]).drop(columns=["admittime", "dischtime"])
    ecg = candidates.rename(columns={"index_hadm_id": "hadm_id", "path": "ecg_path"})[
        ["subject_id", "hadm_id", "study_id", "ecg_time", "ecg_path"]
    ].drop_duplicates(["subject_id", "hadm_id", "study_id", "ecg_time"])
    pairs = ecg.merge(ef, on=["subject_id", "hadm_id"], how="inner")
    pairs["ecg_ef_interval_hours"] = ((pairs.measurement_datetime - pairs.ecg_time).dt.total_seconds() / 3600).abs()
    pairs = pairs[pairs.ecg_ef_interval_hours <= 24.0].sort_values(
        ["subject_id", "hadm_id", "ecg_ef_interval_hours", "measurement_datetime", "ecg_time", "measurement_id", "study_id"])
    best_pair = pairs.groupby(["subject_id", "hadm_id"], sort=False, as_index=False).head(1)
    final = clinical.merge(best_pair, on=["subject_id", "hadm_id"], how="inner")
    final.to_csv(C.S02 / "mimic_ef_pairs_24h.csv.gz", index=False, compression="gzip")
    print(f"24h ECG-EF pairs {len(pairs):,}; patients {len(final):,}", flush=True)


if __name__ == "__main__":
    main()
