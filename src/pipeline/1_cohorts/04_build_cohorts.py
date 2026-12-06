#!/usr/bin/env python3
"""Step 04. Build the analysis cohorts (before quality control) with harmonised clinical variables and units.

out: phenotype_mimic / mortality_mimic .precheck.csv.gz
Units: Hb g/L (MIMIC g/dL x 10); Cr mg/dL; Na mmol/L.
Hb/Cr/Na are the first blood-specimen values (primary analysis); Hb_legacy/Cr_legacy/Na_legacy use a looser
match on label keywords and serve the alternative definition (definition="locked" in lib/cohorts.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C


LEGACY = ["Hb_legacy", "Cr_legacy", "Na_legacy"]


def binary(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype("float32")
    numeric = pd.to_numeric(series, errors="coerce")
    if set(numeric.dropna().unique()).issubset({0.0, 1.0}):
        return numeric.astype("float32")
    return series.astype(str).str.strip().str.lower().map(
        {"true": 1.0, "false": 0.0, "yes": 1.0, "no": 0.0, "1": 1.0, "0": 0.0}).astype("float32")


def mimic_features(d: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=d.index)
    out["age"] = pd.to_numeric(d.admission_age, errors="coerce")
    out["sex_male"] = d.gender.astype(str).str.upper().map({"M": 1.0, "F": 0.0})
    out["Hb"] = pd.to_numeric(d.lab_hemoglobin_first_blood, errors="coerce") * 10.0
    out["Cr"] = pd.to_numeric(d.lab_creatinine_first_blood, errors="coerce")
    out["Na"] = pd.to_numeric(d.lab_sodium_first_blood, errors="coerce")
    out["AF_AFL"] = binary(d.comorbidity_af)
    out["Hb_legacy"] = pd.to_numeric(d.lab_hemoglobin_first, errors="coerce") * 10.0
    out["Cr_legacy"] = pd.to_numeric(d.lab_creatinine_first, errors="coerce")
    out["Na_legacy"] = pd.to_numeric(d.lab_sodium_first, errors="coerce")
    return out


def phenotype_split(y: pd.Series) -> pd.Series:
    train, rest = train_test_split(np.asarray(y.index), test_size=0.30, random_state=C.SEED, stratify=y)
    val, test = train_test_split(rest, test_size=0.50, random_state=C.SEED + 1, stratify=y.loc[rest])
    split = pd.Series(index=y.index, dtype="object")
    split.loc[train], split.loc[val], split.loc[test] = "train", "validation", "test"
    return split


def main() -> None:
    C.S04.mkdir(parents=True, exist_ok=True)
    # LVEF cohort
    m = pd.read_csv(C.S02 / "mimic_ef_pairs_24h.csv.gz", low_memory=False)
    m = m[pd.to_numeric(m.lvef, errors="coerce").notna() & pd.to_numeric(m.admission_age, errors="coerce").ge(18) & m.ecg_path.notna()].copy()
    if m.subject_id.duplicated().any():
        raise ValueError("MIMIC phenotype cohort is not one row per patient")
    m[C.FEATURES + LEGACY] = mimic_features(m)[C.FEATURES + LEGACY]
    m["hf_ef40"] = pd.to_numeric(m.lvef).le(40).astype("int8")
    m["split"] = phenotype_split(m.hf_ef40)
    m[["subject_id", "hadm_id", "study_id", "ecg_path", "lvef", "hf_ef40", "ecg_ef_interval_hours", "split",
       "lab_hemoglobin_first_itemid", "lab_creatinine_first_itemid", "lab_sodium_first_itemid"] + C.FEATURES + LEGACY
      ].to_csv(C.S04 / "phenotype_mimic.precheck.csv.gz", index=False, compression="gzip")

    # Mortality cohort
    mm = pd.read_csv(C.S03 / "mimic_landmark.csv.gz", low_memory=False)
    mm[C.FEATURES + LEGACY] = mimic_features(mm)[C.FEATURES + LEGACY]
    mm = mm[pd.to_numeric(mm.baseline_age, errors="coerce").ge(18)].copy()
    mm[["subject_id", "hadm_id", "ecg_study_id", "path", "split", "mortality_90d", "mortality_365d", "mortality_90d_locked", "mortality_365d_locked",
        "days_ecg_to_death", "days_ecg_to_last_followup", "days_ecg_to_followup_end", "lab_hemoglobin_first_itemid", "lab_creatinine_first_itemid", "lab_sodium_first_itemid"] + C.FEATURES + LEGACY
       ].to_csv(C.S04 / "mortality_mimic.precheck.csv.gz", index=False, compression="gzip")

    print({"phenotype_mimic": len(m), "mortality_mimic": len(mm)})


if __name__ == "__main__":
    main()
