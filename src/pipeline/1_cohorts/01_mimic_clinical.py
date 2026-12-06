#!/usr/bin/env python3
"""Step 01. MIMIC-IV heart-failure admission cohort and clinical variables.

raw: hosp/{diagnoses_icd,d_icd_diagnoses,admissions,patients,d_labitems,labevents} in mimic-iv-3.1.zip
out: outputs/1_cohort/01_mimic_clinical/mimic_hf_clinical.csv.gz (one row per heart-failure patient: the first heart-failure admission)

Output fields: age, sex, first Hb/Cr/Na values, atrial fibrillation flag, death and follow-up time. Rows are sorted by subject_id;
the downstream patient split depends on this order.

Two sets of laboratory columns: lab_*_first_blood is used in the primary analysis (the analyte in blood only, see BLOOD_RULE);
lab_*_first is a looser match on label keywords that also picks up %HbA1c, urine creatinine and urine sodium; it serves the
alternative definition (definition="locked" in lib/cohorts.py) and is not used in the primary analysis.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C
from lib.rawio import mimic_clinical, mimic_clinical_chunks

# Looser match (on label keywords); also hits non-blood or non-target analytes (%HbA1c, urine creatinine, urine sodium, etc.); used for the alternative definition.
LAB_PATTERNS = {"creatinine": r"\bcreatinine\b", "hemoglobin": r"\bhemoglobin\b", "sodium": r"\bsodium\b"}
# Primary analysis: fluid=Blood in d_labitems and the label is exactly the analyte (optionally followed by ", Whole Blood").
# Excludes ratios, clearances, subtypes such as HbA1c/HbF, calculated values (51645 "Hemoglobin, Calculated") and items whose fluid is Urine.
BLOOD_RULE = r"(Hemoglobin|Creatinine|Sodium)(, Whole Blood)?"
EXPECTED_BLOOD_ITEMS = {"hemoglobin": {50811, 51222, 51640}, "creatinine": {50912, 52024, 52546}, "sodium": {50824, 50983, 52455, 52623}}


def blood_items(selected: pd.DataFrame) -> dict:
    keep = selected.fluid.eq("Blood") & selected.label.str.strip().str.fullmatch(BLOOD_RULE, case=False)
    items = {f: set(selected.loc[keep & selected.lab_feature.eq(f), "itemid"]) for f in LAB_PATTERNS}
    if items != EXPECTED_BLOOD_ITEMS:  # stop for a manual check when the d_labitems version changes
        raise ValueError(f"Blood lab item set changed: {items}")
    return items


def is_hf_icd(code: str, version: int) -> bool:
    code = str(code).strip().upper().replace(".", "")
    if not code or code == "NAN":
        return False
    if int(version) == 9:
        return code.startswith("428") or code in {
            "39891", "40201", "40211", "40291", "40401", "40403", "40411", "40413", "40491", "40493"}
    if int(version) == 10:
        return code.startswith("I50") or code in {"I098", "I110", "I130", "I132"}
    return False


def hf_index_admissions() -> pd.DataFrame:
    diagnoses = mimic_clinical("hosp/diagnoses_icd.csv.gz", dtype={
        "subject_id": "int64", "hadm_id": "int64", "seq_num": "Int64", "icd_code": "string", "icd_version": "int64"})
    admissions = mimic_clinical("hosp/admissions.csv.gz", parse_dates=["admittime", "dischtime", "deathtime"])
    keep = [is_hf_icd(c, v) for c, v in zip(diagnoses.icd_code, diagnoses.icd_version)]
    hf = diagnoses.loc[keep]
    by_admission = hf.sort_values(["subject_id", "hadm_id", "seq_num"]).groupby(
        ["subject_id", "hadm_id"], as_index=False).agg(hf_min_seq_num=("seq_num", "min"))
    merged = by_admission.merge(admissions, on=["subject_id", "hadm_id"], how="left")
    print(f"HF admissions: {len(merged):,}", flush=True)
    index = merged.sort_values(["subject_id", "admittime", "hadm_id"]).groupby("subject_id", as_index=False).head(1)
    print(f"HF patients / index admissions: {len(index):,}", flush=True)
    return index.copy()


def af_flags(index: pd.DataFrame) -> pd.DataFrame:
    diagnoses = mimic_clinical("hosp/diagnoses_icd.csv.gz", dtype={"icd_code": "string"})
    dx = diagnoses.merge(index[["subject_id", "hadm_id"]], on=["subject_id", "hadm_id"], how="inner")
    code = dx.icd_code.str.strip().str.upper().str.replace(".", "", regex=False)
    af = (dx.icd_version.eq(9) & code.str.startswith("42731")) | (dx.icd_version.eq(10) & code.str.startswith("I48"))
    out = dx[["subject_id", "hadm_id"]].drop_duplicates().copy()
    hits = dx.loc[af, ["subject_id", "hadm_id"]].drop_duplicates().assign(comorbidity_af=True)
    return out.merge(hits, on=["subject_id", "hadm_id"], how="left").assign(comorbidity_af=lambda d: d.comorbidity_af.notna())


def first_labs(index: pd.DataFrame) -> pd.DataFrame:
    items = mimic_clinical("hosp/d_labitems.csv.gz")
    frames = []
    for feature, pattern in LAB_PATTERNS.items():
        mask = items.label.str.contains(pattern, case=False, regex=True, na=False)
        frames.append(items.loc[mask, ["itemid", "label", "fluid"]].assign(lab_feature=feature))
    selected = pd.concat(frames, ignore_index=True)
    selected.to_csv(C.S01 / "selected_lab_items.csv", index=False)
    hadm, itemids = set(index.hadm_id.astype("int64")), set(selected.itemid)
    pieces = []
    columns = ["subject_id", "hadm_id", "itemid", "charttime", "valuenum"]
    for number, chunk in enumerate(mimic_clinical_chunks(
            "hosp/labevents.csv.gz", 1_000_000, usecols=columns, parse_dates=["charttime"], low_memory=False), 1):
        chunk = chunk[chunk.hadm_id.isin(hadm) & chunk.itemid.isin(itemids)].dropna(subset=["valuenum"])
        if len(chunk):
            pieces.append(chunk.merge(selected[["itemid", "lab_feature"]], on="itemid", how="left"))
        if number % 20 == 0:
            print(f"labevents chunks {number}", flush=True)
    labs = pd.concat(pieces, ignore_index=True).sort_values(["subject_id", "hadm_id", "lab_feature", "charttime"])
    first = labs.groupby(["subject_id", "hadm_id", "lab_feature"], as_index=False).first()
    value = first.pivot(index=["subject_id", "hadm_id"], columns="lab_feature", values="valuenum")
    item = first.pivot(index=["subject_id", "hadm_id"], columns="lab_feature", values="itemid")
    value.columns = [f"lab_{c}_first" for c in value.columns]
    item.columns = [f"lab_{c}_first_itemid" for c in item.columns]
    blood_mask = pd.Series(False, index=labs.index)
    for feature, ids in blood_items(selected).items():
        blood_mask |= labs.lab_feature.eq(feature) & labs.itemid.isin(ids)
    blood = labs[blood_mask].groupby(["subject_id", "hadm_id", "lab_feature"], as_index=False).first()
    blood = blood.pivot(index=["subject_id", "hadm_id"], columns="lab_feature", values="valuenum")
    blood.columns = [f"lab_{c}_first_blood" for c in blood.columns]
    return value.join(item).join(blood).reset_index()


def main() -> None:
    C.S01.mkdir(parents=True, exist_ok=True)
    index = hf_index_admissions()
    patients = mimic_clinical("hosp/patients.csv.gz", parse_dates=["dod"])
    admissions = mimic_clinical("hosp/admissions.csv.gz", parse_dates=["admittime", "dischtime", "deathtime"])
    base = index[["subject_id", "hadm_id", "admittime", "dischtime", "deathtime"]].merge(
        patients[["subject_id", "gender", "anchor_age", "anchor_year", "dod"]], on="subject_id", how="left")
    # Age at admission = anchor_age + year of admission − anchor_year (MIMIC date de-identification rule)
    base["admission_age"] = base.anchor_age + (base.admittime.dt.year - base.anchor_year)
    base = base.merge(af_flags(index), on=["subject_id", "hadm_id"], how="left")
    base["comorbidity_af"] = base.comorbidity_af.fillna(False).astype(bool)
    base = base.merge(first_labs(index), on=["subject_id", "hadm_id"], how="left")
    last_seen = admissions.groupby("subject_id", as_index=False).dischtime.max().rename(
        columns={"dischtime": "last_seen_dischtime"})
    base = base.merge(last_seen, on="subject_id", how="left")
    base["death_or_last_seen_date"] = base.dod.fillna(base.last_seen_dischtime)
    base.to_csv(C.S01 / "mimic_hf_clinical.csv.gz", index=False, compression="gzip")
    print(base.shape)


if __name__ == "__main__":
    main()
