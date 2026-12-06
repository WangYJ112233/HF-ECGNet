"""Shared functions for stratification by encounter population (Step 32): the admission containing the ECG and whether it carries
a heart failure code; echocardiographic LVEF bands."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
from lib.rawio import mimic_clinical
from lib.core.common import load_step


def encounter(d: pd.DataFrame) -> pd.DataFrame:
    """Admission containing the ECG ([min(ED registration, admission), discharge]) and whether that admission carries
    a heart failure code (any diagnosis position)."""
    s01 = load_step("01_mimic_clinical")
    adm = mimic_clinical("hosp/admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime", "dischtime", "edregtime"],
                         parse_dates=["admittime", "dischtime", "edregtime"])
    adm = adm[adm.subject_id.isin(set(d.subject_id))]
    adm["start"] = adm[["admittime", "edregtime"]].min(axis=1)
    m = d[["study_id", "subject_id", "ecg_time"]].merge(adm, on="subject_id", how="inner")
    m = m[(m.ecg_time >= m.start) & (m.ecg_time <= m.dischtime)].sort_values(["study_id", "admittime"]).drop_duplicates("study_id")
    dx = mimic_clinical("hosp/diagnoses_icd.csv.gz", usecols=["hadm_id", "icd_code", "icd_version"], dtype={"icd_code": "string"})
    dx = dx[dx.hadm_id.isin(set(m.hadm_id))]
    codes = dx[["icd_code", "icd_version"]].drop_duplicates()
    codes["hf"] = [s01.is_hf_icd(c, v) for c, v in zip(codes.icd_code, codes.icd_version)]
    hf_hadm = set(dx.merge(codes[codes.hf], on=["icd_code", "icd_version"]).hadm_id)
    out = d.merge(m[["study_id", "hadm_id"]], on="study_id", how="left")
    out["encounter"] = np.where(out.hadm_id.isna(), "no_admission", np.where(out.hadm_id.isin(hf_hadm), "hf_admission", "non_hf_admission"))
    first_hf = pd.read_csv(C.S01 / "mimic_hf_clinical.csv.gz", usecols=["subject_id", "admittime"], parse_dates=["admittime"])
    out["before_first_hf"] = out.ecg_time < out.subject_id.map(dict(zip(first_hf.subject_id, first_hf.admittime)))
    return out


def band(d) -> pd.Series:
    v = pd.to_numeric(d.get("lvef_v2"), errors="coerce")
    b = pd.cut(v, [-1, 29.999, 39.999, 49.999, 101], labels=["<30", "30-39", "40-49", ">=50"]).astype(object)
    if "kind" in d:
        lo, up = pd.to_numeric(d.get("lvef"), errors="coerce"), pd.to_numeric(d.get("lvef_upper", np.nan), errors="coerce")
        g = d.kind.eq("greater_than")
        b[g & lo.ge(50)] = ">=50"
        b[g & lo.between(40, 49.999)] = "40-49"
        less = d.kind.eq("less_than")
        b[less & up.le(30)] = "<30"
        b[less & up.gt(30)] = "30-39"
    return b
