#!/usr/bin/env python3
"""Step 23. Candidate variables for the clinical models (no outcome is read).

The candidate pool is a fixed list of demographics, comorbidities and admission blood tests. It was fixed as the
variables routinely recorded at admission in an external hospital cohort (not part of this release) for which the
MIMIC-IV hosp module holds the same item:
  Demographics: age, sex, BMI (omr table: most recent record from 365 days before admission to discharge of the
        index admission).
  Comorbidities: ICD codes of the index admission (Charlson/Elixhauser code lists of Quan 2005).
  Laboratory tests: first blood value during the index admission (same rule as step 09: fluid=Blood and the label
        is exactly the analyte); values outside the physiological ranges listed in LABS are set to missing.
Not in the pool (decided by the nature of the variable, irrespective of missingness and outcome):
  diagnosis codes that directly reflect LVEF (heart-failure subtype, cardiomyopathy), drugs prescribed according
  to LVEF and other in-hospital medication, NT-proBNP (a separate comparator), echocardiographic measurements,
  quantities computed from other candidates (eGFR), tests whose assay or analyte in MIMIC-IV differs from the one
  in the list (CK-MB mass vs activity, total vs free T3, total vs direct bilirubin), and admission vital signs and
  smoking/alcohol history, which the MIMIC-IV hosp module does not contain.
The only exclusion rule after entry into the pool: missingness >30% in either training set (the selection rows of
the LVEF training set, and the mortality training set).
out: outputs/3_ef/23_clinical_candidates/{mimic_candidates.csv.gz, candidates.csv, summary.json}; figures/data/clinical_candidates.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
import config_core as V  # noqa: E402
from lib.rawio import mimic_clinical, mimic_clinical_chunks  # noqa: E402
from hflib.common import write_json  # noqa: E402

OUT = V3.V3 / "23_clinical_candidates"
MAX_MISSING = 0.30

# variable: (label, MIMIC itemids, physiological range [MIMIC units], unit)
LABS = {
    "Hb": ("Haemoglobin", V.LAB_ITEMS["Hb"], (1, 25), "g/dL"),
    "WBC": ("White-cell count", V.LAB_ITEMS["WBC"], (0.05, 500), "10^9/L"),
    "RBC": ("Red-cell count", [51279], (0.5, 10), "10^12/L"),
    "PLT": ("Platelet count", V.LAB_ITEMS["PLT"], (1, 2500), "10^9/L"),
    "HCT": ("Haematocrit", [51221, 51638, 51639, 52028], (5, 75), "%"),
    "MCV": ("Mean corpuscular volume", [51250, 51691], (40, 150), "fL"),
    "MCH": ("Mean corpuscular haemoglobin", [51248, 53186], (10, 50), "pg"),
    "MCHC": ("Mean corpuscular haemoglobin concentration", [51249, 53185], (20, 45), "g/dL"),
    "RDW": ("Red-cell distribution width", [51277], (8, 40), "%"),
    "Neutrophils": ("Neutrophils", [51256, 53164], (0, 100), "%"),
    "Lymphocytes": ("Lymphocytes", [51244, 53188], (0, 100), "%"),
    "Monocytes": ("Monocytes", [51254], (0, 100), "%"),
    "Glucose": ("Glucose", V.LAB_ITEMS["Glucose"], (10, 2500), "mg/dL"),
    "HbA1c": ("Glycated haemoglobin", [50852], (3, 20), "%"),
    "K": ("Potassium", V.LAB_ITEMS["K"], (1, 12), "mmol/L"),
    "Na": ("Sodium", V.LAB_ITEMS["Na"], (90, 190), "mmol/L"),
    "Cl": ("Chloride", V.LAB_ITEMS["Cl"], (50, 150), "mmol/L"),
    "Ca": ("Calcium", [50893], (2, 20), "mg/dL"),
    "Phosphate": ("Phosphate", [50970], (0.2, 20), "mg/dL"),
    "Mg": ("Magnesium", [50960], (0.3, 10), "mg/dL"),
    "ALT": ("Alanine aminotransferase", [50861, 53084], (1, 20000), "U/L"),
    "AST": ("Aspartate aminotransferase", [50878, 53088], (1, 30000), "U/L"),
    "GGT": ("Gamma-glutamyltransferase", [50927], (1, 5000), "U/L"),
    "ALP": ("Alkaline phosphatase", [50863, 53086], (5, 5000), "U/L"),
    "Albumin": ("Albumin", V.LAB_ITEMS["Albumin"], (0.5, 7), "g/dL"),
    "Globulin": ("Globulin", [50930], (0.5, 10), "g/dL"),
    "DBIL": ("Direct bilirubin", [50883], (0, 50), "mg/dL"),
    "TC": ("Total cholesterol", [50907], (20, 1000), "mg/dL"),
    "TG": ("Triglycerides", [51000], (10, 5000), "mg/dL"),
    "HDL": ("HDL cholesterol", [50904], (2, 200), "mg/dL"),
    "LDL": ("LDL cholesterol", [50905, 50906], (5, 600), "mg/dL"),
    "BUN": ("Urea nitrogen", V.LAB_ITEMS["BUN"], (1, 300), "mg/dL"),
    "Cr": ("Creatinine", V.LAB_ITEMS["Cr"], (0.05, 30), "mg/dL"),
    "UA": ("Uric acid", [51007], (0.2, 30), "mg/dL"),
    "Fibrinogen": ("Fibrinogen", [51214, 51623, 52116], (20, 2000), "mg/dL"),
    "CRP": ("C-reactive protein", [50889], (0, 600), "mg/L"),
    "PT": ("Prothrombin time", [51274, 52921], (5, 150), "s"),
    "INR": ("International normalised ratio", [51237, 51675], (0.5, 20), ""),
    "APTT": ("Activated partial thromboplastin time", [51275, 52923], (10, 200), "s"),
    "TT": ("Thrombin time", [51297, 52948], (5, 200), "s"),
    "D_dimer": ("D-dimer", [50915, 51196, 52551], (0, 100000), "ng/mL"),
    "FT4": ("Free thyroxine", [50995], (0.1, 10), "ng/dL"),
    "TSH": ("Thyroid-stimulating hormone", [50993], (0.001, 500), "mIU/L"),
}
# comorbidity: label
COMORBIDITIES = {"CAD": "Coronary artery disease", "Hypertension": "Hypertension", "Diabetes": "Diabetes",
                 "Hyperlipidemia": "Hyperlipidaemia", "CKD": "Chronic kidney disease",
                 "AF_AFL": "Atrial fibrillation or flutter", "Stroke": "Stroke", "COPD": "Chronic obstructive pulmonary disease",
                 "Cancer": "Cancer"}
ITEM2LAB = {i: k for k, v in LABS.items() for i in v[1]}


def check_items() -> None:
    items = mimic_clinical("hosp/d_labitems.csv.gz")
    sel = items[items.itemid.isin(ITEM2LAB)]
    if len(sel) != len(ITEM2LAB) or not sel.fluid.eq("Blood").all():
        raise RuntimeError("lab item set is not all-blood or has changed")


def first_labs(hf: pd.DataFrame) -> pd.DataFrame:
    hadm = set(hf.hadm_id.astype("int64"))
    pieces = []
    cols = ["subject_id", "hadm_id", "itemid", "charttime", "valuenum"]
    for chunk in mimic_clinical_chunks("hosp/labevents.csv.gz", 2_000_000, usecols=cols, low_memory=False):
        chunk = chunk[chunk.itemid.isin(ITEM2LAB) & chunk.hadm_id.isin(hadm)].dropna(subset=["valuenum"])
        if len(chunk):
            pieces.append(chunk)
    x = pd.concat(pieces, ignore_index=True)
    x["charttime"] = pd.to_datetime(x.charttime)
    x["hadm_id"] = x.hadm_id.astype("int64")
    x["lab"] = x.itemid.map(ITEM2LAB)
    lo, hi = x.lab.map(lambda k: LABS[k][2][0]), x.lab.map(lambda k: LABS[k][2][1])
    x = x[(x.valuenum >= lo) & (x.valuenum <= hi)].sort_values(["hadm_id", "lab", "charttime", "itemid"])
    wide = x.groupby(["hadm_id", "lab"], as_index=False).first().pivot(index="hadm_id", columns="lab", values="valuenum")
    return hf[["subject_id", "hadm_id"]].merge(wide.reset_index(), on="hadm_id", how="left").drop(columns="hadm_id")


def icd_flags(hf: pd.DataFrame) -> pd.DataFrame:
    """ICD codes of the index admission. Quan 2005: coronary heart disease is ICD-9 410–414 and ICD-10 I20–I25 (excluding I25.5, ischaemic
    cardiomyopathy); for the others see the function body."""
    dx = mimic_clinical("hosp/diagnoses_icd.csv.gz", dtype={"subject_id": "int64", "hadm_id": "int64", "icd_code": "string", "icd_version": "int64"})
    dx = dx.merge(hf[["subject_id", "hadm_id"]], on=["subject_id", "hadm_id"])
    code = dx.icd_code.astype(str).str.strip().str.upper().str.replace(".", "", regex=False)
    v9, v10 = dx.icd_version.eq(9), dx.icd_version.eq(10)
    r = lambda a, b: tuple(str(i) for i in range(a, b + 1))  # noqa: E731
    c10 = lambda a, b: tuple(f"C{i:02d}" for i in range(a, b + 1))  # noqa: E731
    f = pd.DataFrame({
        "CAD": (v9 & code.str.startswith(r(410, 414))) | (v10 & code.str.startswith(("I20", "I21", "I22", "I23", "I24", "I25")) & ~code.str.startswith("I255")),
        "Hypertension": (v9 & code.str.startswith(r(401, 405))) | (v10 & code.str.startswith(("I10", "I11", "I12", "I13", "I15", "I16"))),
        "Diabetes": (v9 & code.str.startswith("250")) | (v10 & code.str.startswith(("E08", "E09", "E10", "E11", "E13"))),
        "Hyperlipidemia": (v9 & code.str.startswith(("2720", "2721", "2722", "2723", "2724"))) | (v10 & code.str.startswith(("E780", "E781", "E782", "E783", "E784", "E785"))),
        "CKD": (v9 & (code.str.startswith(("585", "586", "5880", "V420", "V451", "V56", "582", "5830", "5831", "5832", "5834", "5836", "5837"))
                      | code.isin(["40301", "40311", "40391", "40402", "40403", "40412", "40413", "40492", "40493"])))
               | (v10 & (code.str.startswith(("N18", "N19", "N250", "Z490", "Z491", "Z492", "Z940", "Z992", "I120", "I131",
                                              "N032", "N033", "N034", "N035", "N036", "N037", "N052", "N053", "N054", "N055", "N056", "N057")))),
        "Stroke": (v9 & (code.str.startswith(r(430, 438)) | code.eq("36234"))) | (v10 & code.str.startswith(("G45", "G46", "H340") + tuple(f"I{i}" for i in range(60, 70)))),
        "COPD": (v9 & code.str.startswith(("490", "491", "492", "494", "496"))) | (v10 & code.str.startswith(("J40", "J41", "J42", "J43", "J44", "J47"))),
        "Cancer": (v9 & (code.str.startswith(r(140, 172) + r(174, 208)) | code.eq("2386")))
                  | (v10 & code.str.startswith(c10(0, 26) + c10(30, 34) + c10(37, 41) + ("C43",) + c10(45, 58) + c10(60, 97))),
    })
    f["subject_id"] = dx.subject_id.to_numpy()
    out = hf[["subject_id"]].merge(f.groupby("subject_id").max().reset_index(), on="subject_id", how="left")
    return out.drop(columns="subject_id").fillna(False).astype(float)


def bmi(hf: pd.DataFrame) -> pd.Series:
    o = mimic_clinical("hosp/omr.csv.gz", usecols=["subject_id", "chartdate", "result_name", "result_value"])
    o = o[o.result_name.eq("BMI (kg/m2)") & o.subject_id.isin(set(hf.subject_id))].copy()
    o["value"] = pd.to_numeric(o.result_value, errors="coerce")
    o = o[o.value.between(10, 80)].merge(hf[["subject_id", "admittime", "dischtime"]], on="subject_id")
    day = pd.to_datetime(o.chartdate)
    o = o[(day >= o.admittime.dt.normalize() - pd.Timedelta(days=365)) & (day <= o.dischtime)].assign(day=day)
    last = o.sort_values(["subject_id", "day"]).groupby("subject_id").value.last()
    return hf.subject_id.map(last)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    check_items()
    hf = pd.read_csv(C.S01 / "mimic_hf_clinical.csv.gz", usecols=["subject_id", "hadm_id", "admittime", "dischtime", "gender", "admission_age", "comorbidity_af"],
                     parse_dates=["admittime", "dischtime"])
    if not hf.subject_id.is_unique:
        raise RuntimeError("mimic_hf_clinical is not one row per patient")
    m = pd.DataFrame({"subject_id": hf.subject_id, "hadm_id": hf.hadm_id, "age": pd.to_numeric(hf.admission_age, errors="coerce"),
                      "sex_male": hf.gender.astype(str).str.upper().map({"M": 1.0, "F": 0.0}), "BMI": bmi(hf)})
    flags = icd_flags(hf)
    flags.insert(5, "AF_AFL", hf.comorbidity_af.astype(float).to_numpy())
    labs = first_labs(hf)
    m = pd.concat([m, flags[list(COMORBIDITIES)], labs[[k for k in LABS]]], axis=1)
    m.to_csv(OUT / "mimic_candidates.csv.gz", index=False, compression="gzip")

    # missingness in the selection rows of the LVEF training set and in the mortality training set
    oof = pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["subject_id"])
    mort = pd.read_csv(V.S09 / "mortality_clinical.csv.gz", usecols=["subject_id", "split"])
    mt = m[m.subject_id.isin(set(oof.subject_id))]
    mm = m[m.subject_id.isin(set(mort[mort.split.eq("train")].subject_id))]
    names = {"age": ("Age", "Demographics", "years"), "sex_male": ("Male sex", "Demographics", ""), "BMI": ("Body-mass index", "Demographics", "kg/m2"),
             **{k: (v, "Comorbidity", "") for k, v in COMORBIDITIES.items()}, **{k: (v[0], "Laboratory", v[3]) for k, v in LABS.items()}}
    rows = []
    for k, (label, group, unit) in names.items():
        binary = group == "Comorbidity" or k == "sex_male"
        r = {"variable": k, "label": label, "group": group, "unit": unit,
             "missing_mimic_lvef_train": float(mt[k].isna().mean()), "missing_mimic_mortality_train": float(mm[k].isna().mean()),
             "mimic_lvef_train": float(mt[k].mean() if binary else mt[k].median()),
             "summary": "proportion" if binary else "median"}
        r["kept"] = bool(max(r["missing_mimic_lvef_train"], r["missing_mimic_mortality_train"]) <= MAX_MISSING)
        rows.append(r)
    cand = pd.DataFrame(rows)
    cand.to_csv(OUT / "candidates.csv", index=False)
    cand.to_csv(C.ROOT / "figures" / "data" / "clinical_candidates.csv", index=False)      # aggregates only
    write_json(OUT / "summary.json", {"candidates": len(cand), "kept": int(cand.kept.sum()), "kept_variables": cand[cand.kept].variable.tolist(),
                                      "dropped_for_missingness": cand[~cand.kept].variable.tolist(), "max_missing": MAX_MISSING,
                                      "mimic_lvef_train_patients": len(mt), "mimic_mortality_train_patients": len(mm)})
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 100)
    print(cand.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
