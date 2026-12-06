#!/usr/bin/env python3
"""Step 09. Variables for the comparator models: clinical variables and routine machine ECG measurements (no outcome is read).

Laboratory tests: first blood value during the index admission (same rule as step 01: fluid=Blood and the label
      is exactly the analyte; the item set is fixed and asserted); values outside the physiological ranges in
      config_core.LAB_RANGES are set to missing. Sensitivity: first value at or before the ECG time only.
      Albumin is an annotation row only.
Comorbidities: ICD codes of the index admission (same source as atrial fibrillation/flutter in step 01).
      Sensitivity: codes from admissions before the index admission only.
      Cerebrovascular disease (Quan 2005 Charlson): ICD-9 430-438, 362.34; ICD-10 G45, G46, H34.0, I60-I69.
      COPD: ICD-9 490-492, 494, 496; ICD-10 J40-J44, J47.
      Malignancy (Quan 2005 Charlson any malignancy + metastatic, excluding non-melanoma skin cancer):
      ICD-9 140-172, 174-208, 238.6; ICD-10 C00-C26, C30-C34, C37-C41, C43, C45-C58, C60-C97.
Routine ECG: MIMIC machine_measurements.csv (RR -> HR, PR, QRS, QT -> Bazett QTc, P/QRS/T axes; sentinel values
      and values outside physiological ranges are set to missing).
out: outputs/2_core/09_clinical/{mortality_clinical.csv.gz, machine_mimic.csv.gz, summary.json}
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C
import config_core as V
from lib.rawio import mimic_clinical, mimic_clinical_chunks, mimic_ecg_csv
from lib.core.common import write_json

T0 = time.time()
ITEM2LAB = {i: k for k, v in V.LAB_ITEMS.items() for i in v}


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def check_items() -> None:
    items = mimic_clinical("hosp/d_labitems.csv.gz")
    sel = items[items.itemid.isin(ITEM2LAB)]
    if len(sel) != len(ITEM2LAB) or not sel.fluid.eq("Blood").all():
        raise RuntimeError("Lab item set is not all-blood or changed")


def labs(hadm: set) -> pd.DataFrame:
    pieces = []
    cols = ["subject_id", "hadm_id", "itemid", "charttime", "valuenum"]
    for chunk in mimic_clinical_chunks("hosp/labevents.csv.gz", 2_000_000, usecols=cols, low_memory=False):
        chunk = chunk[chunk.itemid.isin(ITEM2LAB) & chunk.hadm_id.isin(hadm)].dropna(subset=["valuenum"])
        if len(chunk):
            pieces.append(chunk)
    out = pd.concat(pieces, ignore_index=True)
    out["charttime"] = pd.to_datetime(out.charttime)
    out["hadm_id"] = out.hadm_id.astype("int64")
    out["lab"] = out.itemid.map(ITEM2LAB)
    lo, hi = out.lab.map(lambda k: V.LAB_RANGES[k][0]), out.lab.map(lambda k: V.LAB_RANGES[k][1])
    return out[(out.valuenum >= lo) & (out.valuenum <= hi)].sort_values(["hadm_id", "lab", "charttime", "itemid"])


def first_values(lab: pd.DataFrame, rows: pd.DataFrame, before_col: str | None = None, suffix: str = "") -> pd.DataFrame:
    """rows: subject_id, hadm_id[, time column]. Returns the first value of each item for each row."""
    x = lab.merge(rows[["hadm_id"] + ([before_col] if before_col else [])].drop_duplicates("hadm_id"), on="hadm_id")
    if before_col:
        x = x[x.charttime <= x[before_col]]
    first = x.groupby(["hadm_id", "lab"], as_index=False).first()
    wide = first.pivot(index="hadm_id", columns="lab", values="valuenum")
    wide.columns = [f"{c}{suffix}" for c in wide.columns]
    return rows[["hadm_id"]].merge(wide.reset_index(), on="hadm_id", how="left").drop(columns="hadm_id")


def code_flags(dx: pd.DataFrame) -> pd.DataFrame:
    code = dx.icd_code.astype(str).str.strip().str.upper().str.replace(".", "", regex=False)
    v9, v10 = dx.icd_version.eq(9), dx.icd_version.eq(10)
    r = lambda a, b: tuple(str(i) for i in range(a, b + 1))  # noqa: E731
    c10 = lambda a, b: tuple(f"C{i:02d}" for i in range(a, b + 1))  # noqa: E731
    flags = pd.DataFrame({
        "Stroke": (v9 & (code.str.startswith(r(430, 438)) | code.eq("36234"))) | (v10 & code.str.startswith(("G45", "G46", "H340") + tuple(f"I{i}" for i in range(60, 70)))),
        "COPD": (v9 & code.str.startswith(("490", "491", "492", "494", "496"))) | (v10 & code.str.startswith(("J40", "J41", "J42", "J43", "J44", "J47"))),
        "Cancer": (v9 & (code.str.startswith(r(140, 172) + r(174, 208)) | code.eq("2386")))
                  | (v10 & code.str.startswith(c10(0, 26) + c10(30, 34) + c10(37, 41) + ("C43",) + c10(45, 58) + c10(60, 97))),
    })
    flags[["subject_id", "hadm_id"]] = dx[["subject_id", "hadm_id"]].to_numpy()
    return flags


def comorbidities(rows: pd.DataFrame) -> pd.DataFrame:
    dx = mimic_clinical("hosp/diagnoses_icd.csv.gz", dtype={"subject_id": "int64", "hadm_id": "int64", "icd_code": "string", "icd_version": "int64"})
    dx = dx[dx.subject_id.isin(set(rows.subject_id))]
    f = code_flags(dx)
    cols = list(V.COMORBIDITIES)
    index = f.merge(rows[["subject_id", "hadm_id"]].drop_duplicates(), on=["subject_id", "hadm_id"]).groupby("subject_id")[cols].max()
    adm = mimic_clinical("hosp/admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime"], parse_dates=["admittime"])
    a = adm.merge(rows[["subject_id", "admittime"]].drop_duplicates("subject_id").rename(columns={"admittime": "index_admittime"}), on="subject_id")
    prior = a[a.admittime < a.index_admittime][["subject_id", "hadm_id"]]
    pf = f.merge(prior, on=["subject_id", "hadm_id"]).groupby("subject_id")[cols].max()
    out = rows[["subject_id"]].merge(index.reset_index(), on="subject_id", how="left").merge(
        pf.add_suffix("_prior").reset_index(), on="subject_id", how="left")
    for c in out.columns.drop("subject_id"):
        out[c] = out[c].fillna(False).astype(float)
    return out.drop(columns="subject_id")


def machine(study_ids: set) -> pd.DataFrame:
    cols = ["study_id", "rr_interval", "p_onset", "qrs_onset", "qrs_end", "t_end", "p_axis", "qrs_axis", "t_axis"]
    pieces = [c[c.study_id.isin(study_ids)] for c in mimic_ecg_csv("machine_measurements.csv", chunksize=200_000, usecols=cols, low_memory=False)]
    d = pd.concat(pieces, ignore_index=True).drop_duplicates("study_id")
    for c in cols[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce").where(lambda s: s < 29999)
    out = pd.DataFrame({"study_id": d.study_id})
    rr = d.rr_interval.where(d.rr_interval.between(240, 3000))
    out["ecg_HR"] = 60000.0 / rr
    out["ecg_PR"] = (d.qrs_onset - d.p_onset).where(lambda s: s.between(50, 600))
    out["ecg_QRS"] = (d.qrs_end - d.qrs_onset).where(lambda s: s.between(40, 250))
    qt = (d.t_end - d.qrs_onset).where(lambda s: s.between(200, 750))
    out["ecg_QTc"] = (qt / np.sqrt(rr / 1000.0)).where(lambda s: s.between(250, 800))
    for c in ("p_axis", "qrs_axis", "t_axis"):
        out[f"ecg_{c}"] = d[c].where(d[c].between(-180, 360))
    return out


def main() -> None:
    V.S09.mkdir(parents=True, exist_ok=True)
    summary = {}
    check_items()
    hf = pd.read_csv(C.S01 / "mimic_hf_clinical.csv.gz", usecols=["subject_id", "hadm_id", "admittime"], parse_dates=["admittime"])
    # ---------- mortality rows: step-04 mortality cohort (all splits) + MIMIC-ED test set (ed_fresh); time zero differs
    lm = pd.read_csv(C.S04 / "mortality_mimic.precheck.csv.gz", usecols=["subject_id", "hadm_id", "ecg_study_id", "split"])
    t0 = pd.read_csv(C.S03 / "mimic_landmark.csv.gz", usecols=["subject_id", "baseline_ecg_time"])
    lm = lm.merge(t0, on="subject_id", how="left")
    ed = pd.read_csv(V.S07 / "ed_fresh.csv.gz", usecols=["subject_id", "hadm_id", "ecg_study_id", "baseline_ecg_time"]).assign(split="ed_fresh")
    rows = pd.concat([lm, ed], ignore_index=True)
    rows["baseline_ecg_time"] = pd.to_datetime(rows.baseline_ecg_time, format="mixed")
    rows["hadm_id"] = rows.hadm_id.astype("int64")
    rows = rows.merge(hf[["subject_id", "admittime"]], on="subject_id", how="left")
    if rows.duplicated(["subject_id", "split"]).any() or not rows.hadm_id.isin(set(hf.hadm_id)).all():
        raise RuntimeError("Mortality rows are not one per patient per set, or not index admissions")
    lab = labs(set(hf.hadm_id.astype("int64")))
    log("labs", len(lab))
    first = first_values(lab, rows)
    strict = first_values(lab, rows, "baseline_ecg_time", "_strict")
    com = comorbidities(rows)
    out = pd.concat([rows.reset_index(drop=True), first, strict, com], axis=1)
    out.drop(columns=["admittime"]).to_csv(V.S09 / "mortality_clinical.csv.gz", index=False, compression="gzip")
    dev = out[out.split.eq("train")]
    summary["mortality_train_missing"] = {c: round(float(dev[c].isna().mean()), 4) for c in V.LAB_ITEMS}
    summary["mortality_train_prevalence"] = {c: round(float(dev[c].mean()), 4) for c in com.columns}
    summary["labs_after_ecg_share_train"] = {c: round(float((dev[c].notna() & dev[f"{c}_strict"].isna()).mean()), 4) for c in V.LAB_ITEMS}
    log("mortality clinical", out.shape)

    # ---------- machine measurements for every MIMIC ECG in the step-07 LVEF tables and the mortality rows
    ids = set(pd.read_csv(V.S07 / "lvef_pool.csv.gz", usecols=["study_id"]).study_id) | set(pd.read_csv(V.S07 / "lvef_index_v2.csv.gz", usecols=["study_id"]).study_id) \
        | set(pd.read_csv(V.S07 / "hf_fresh.csv.gz", usecols=["study_id"]).study_id) | set(rows.ecg_study_id.astype("int64"))
    mm = machine(ids)
    mm.to_csv(V.S09 / "machine_mimic.csv.gz", index=False, compression="gzip")
    summary["machine"] = {"requested": len(ids), "found": len(mm), "missing_share": {c: round(float(mm[c].isna().mean()), 4) for c in V.CONV_ECG}}
    log("machine", summary["machine"])

    summary["mimic_train_medians"] = {c: round(float(dev[c].median()), 3) for c in ("Na", "Hb", "Cr", "BUN", "K", "Cl", "Glucose", "WBC", "PLT", "Albumin")}
    write_json(V.S09 / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
