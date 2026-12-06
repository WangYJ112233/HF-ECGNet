#!/usr/bin/env python3
"""Step 03. All-cause mortality outcomes with the baseline ECG as time zero.

Positive: death within the window after the ECG. Negative: death after the window, or no recorded death and
death-registry coverage spanning the whole window. Otherwise the label is missing (not counted as survival).

Death-registry coverage (primary analysis):
- dod comes from the state death registry and covers up to 1 year after the last discharge (MIMIC-IV 3.1
  documentation), so for patients without a recorded death the end of coverage = last discharge + 365 days.
- A second set of labels, mortality_*d_locked, takes the last discharge itself as the end of coverage, i.e. a
  negative label requires a hospital record after the window. This definition drops 30-35% of survivors and
  keeps all deaths.
days_ecg_to_followup_end is the end of coverage (used as the censoring time for Kaplan-Meier analyses).
The patient-level 70/15/15 split is fixed in this step (seed 20260806) and shared by all windows and both
label definitions; it is stratified on the combination of the mortality_*d_locked labels across windows.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C

HORIZONS = (30, 60, 90, 365)


def mixed_datetime(series: pd.Series) -> pd.Series:
    return series.map(lambda v: pd.NaT if pd.isna(v) else pd.to_datetime(v, errors="coerce"))


def master_split(table: pd.DataFrame, seed: int) -> pd.Series:
    tokens = table[[f"mortality_{h}d_locked" for h in HORIZONS]].apply(
        lambda row: "".join("U" if pd.isna(v) else str(int(v)) for v in row), axis=1)
    counts = tokens.value_counts()
    strata = tokens.where(tokens.map(counts).ge(10), "rare")
    train, rest = train_test_split(table.index, test_size=0.30, random_state=seed, stratify=strata)
    val, test = train_test_split(rest, test_size=0.50, random_state=seed + 1, stratify=strata.loc[rest])
    split = pd.Series(index=table.index, dtype="object")
    split.loc[train], split.loc[val], split.loc[test] = "train", "validation", "test"
    return split


def horizon_labels(to_death, to_coverage_end, known_death):
    """Returns {h: label}. to_coverage_end: days from the ECG to the end of death-registry coverage."""
    valid = known_death & to_death.notna() & to_death.ge(0)
    labels = {}
    for h in HORIZONS:
        positive = valid & to_death.le(h)
        negative = (~positive) & ((valid & to_death.gt(h)) | ((~known_death) & to_coverage_end.ge(h)))
        label = pd.Series(np.nan, index=to_death.index, dtype="float32")
        label.loc[positive], label.loc[negative] = 1.0, 0.0
        labels[h] = label
    return labels


def add_labels(table, death_time, censor_time, known_death, coverage_days=0, keep_locked=False):
    out = table.copy()
    to_death = (death_time - out.baseline_ecg_time).dt.total_seconds() / 86400.0
    to_censor = (censor_time - out.baseline_ecg_time).dt.total_seconds() / 86400.0
    out["days_ecg_to_death"], out["days_ecg_to_last_followup"] = to_death, to_censor
    out["days_ecg_to_followup_end"] = to_censor + coverage_days
    for h, label in horizon_labels(to_death, out.days_ecg_to_followup_end, known_death).items():
        out[f"mortality_{h}d"] = label
    if keep_locked:
        for h, label in horizon_labels(to_death, to_censor, known_death).items():
            out[f"mortality_{h}d_locked"] = label
    return out


def build_mimic() -> pd.DataFrame:
    d = pd.read_csv(C.S02 / "mimic_clinical_best_ecg.csv.gz", low_memory=False)
    if d.subject_id.duplicated().any():
        raise ValueError("MIMIC source is not one row per patient")
    d["baseline_ecg_time"] = mixed_datetime(d.ecg_time)
    admit = mixed_datetime(d.admittime)
    death = mixed_datetime(d.deathtime).combine_first(
        # out-of-hospital deaths have a date only; they are placed at the end of that day so that a death after a same-day ECG does not get a negative time
        mixed_datetime(d.dod).dt.normalize() + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
    censor = pd.concat([mixed_datetime(d.last_seen_dischtime), mixed_datetime(d.death_or_last_seen_date), death], axis=1).max(axis=1)
    keep = d.baseline_ecg_time.notna() & admit.notna() & d.baseline_ecg_time.ge(admit) & d.path.notna() \
        & d.admission_age.notna() & d.gender.isin(["M", "F"])
    d, admit, death, censor = d.loc[keep].copy(), admit[keep], death[keep], censor[keep]
    d["baseline_age"] = pd.to_numeric(d.admission_age) + (d.baseline_ecg_time - admit).dt.total_seconds() / (365.2425 * 86400.0)
    d["ecg_study_id"] = pd.to_numeric(d.study_id).astype("int64")
    d = add_labels(d, death, censor, death.notna(), coverage_days=C.MIMIC_DOD_COVERAGE_DAYS, keep_locked=True)
    d["split"] = master_split(d, C.SEED)
    return d.reset_index(drop=True)


def main() -> None:
    C.S03.mkdir(parents=True, exist_ok=True)
    m = build_mimic()
    m.to_csv(C.S03 / "mimic_landmark.csv.gz", index=False, compression="gzip")
    print("MIMIC", len(m), {h: (int(m[f"mortality_{h}d"].notna().sum()), int(m[f"mortality_{h}d"].sum())) for h in HORIZONS})
    locked = {h: (int(m[f"mortality_{h}d_locked"].notna().sum()), int(m[f"mortality_{h}d_locked"].sum())) for h in HORIZONS}
    flipped = {h: int(((m[f"mortality_{h}d"] - m[f"mortality_{h}d_locked"]).abs() == 1).sum()) for h in HORIZONS}
    print("MIMIC locked definition", locked, "label flips", flipped)


if __name__ == "__main__":
    main()
