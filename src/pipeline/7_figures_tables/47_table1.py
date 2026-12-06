#!/usr/bin/env python3
"""Step 47. Table 1 and baseline characteristics of the mortality analysis populations (Table S3).

LVEF analysis populations: MIMIC-IV training set (out-of-fold rows of the heart-failure index pairs), validation set, MIMIC-Inpatient test set,
MIMIC-Return-visit test set and EchoNext test set.
Mortality analysis populations: MIMIC-IV mortality training set, validation set, MIMIC-Inpatient test set and MIMIC-ED test set.
Variable definitions:
  Demographics: age, sex; race (MIMIC-IV admissions.race grouped into 5 categories); BMI (as in Step 23: the most recent value in the omr table from 365 days
  before admission to discharge).
  Encounter: admitted for heart failure, in the ICU at the ECG, EF unknown at the encounter (no echocardiogram in which LVEF<50% is determinable within
  1–365 days before the ECG); functions as in Steps 07/13.
  Comorbidities: ICD codes of that admission, defined as in step 23 (coronary artery disease, hypertension, diabetes, chronic kidney disease, stroke,
  COPD, cancer) and step 01 (atrial fibrillation or flutter).
  Laboratory values: first blood value within that admission, items and physiological ranges as in step 23; NT-proBNP as in step 36 (itemid 50963).
  ECG: heart rate and QRS duration on the 12-lead median beat of the baseline ECG (methods of Steps 38 and 40; at least 3 beats). The ECGs of the mortality
  populations are taken from the unified preprocessing cache of Step 21.
  Echocardiography: LVEF is the point value or the interval midpoint, one-sided reports are not counted;
  bands as in Step 37 (lower bound included, upper bound excluded).
The ECGs of the MIMIC-Return-visit test set are not necessarily within an admission: comorbidities, laboratory values and NT-proBNP are taken from the first
heart failure admission of the patient, and "admitted for heart failure" does not apply.
Aggregates only (cells with fewer than 10 patients are recorded as <10); intermediate tables with IDs stay on the local machine in outputs/3_ef/47_table1/.
out: outputs/3_ef/47_table1/{table1_lvef.csv, table1_mortality.csv, summary.json}; figures/data/{table1_lvef.csv, table1_mortality.csv}
"""
from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
import config_core as V  # noqa: E402
from lib.rawio import mimic_clinical, mimic_clinical_chunks, mimic_ecg_csv  # noqa: E402
from hflib import beats as B  # noqa: E402
from hflib.common import step_module, write_json  # noqa: E402

OUT = V3.V3 / "47_table1"
FIG = C.ROOT / "figures" / "data"
PRED = V3.S19 / "predictions"
S07, S23, S40, S37 = step_module("07_cohorts_and_labels"), step_module("23_clinical_candidates"), step_module("40_beat_features"), step_module("37_output_and_lvef_change")
S38 = V3.V3 / "38_median_beats"
COMORB = ["CAD", "Hypertension", "Diabetes", "AF_AFL", "CKD", "Stroke", "COPD", "Cancer"]
LABS = ["Hb", "Cr", "BUN", "Na", "K"]
NT_ITEM = 50963
MIN_CELL = 10


# ---------------------------------------------------------------- MIMIC-IV helpers (one row per patient, keyed by subject_id and hadm_id)
def race_of(hadm: pd.Series) -> pd.Series:
    a = mimic_clinical("hosp/admissions.csv.gz", usecols=["hadm_id", "race"])
    r = hadm.map(dict(zip(a.hadm_id, a.race))).astype("string").str.upper()
    out = pd.Series("Other or unknown", index=hadm.index)
    out[r.str.startswith("WHITE", na=False)] = "White"
    out[r.str.startswith("BLACK", na=False)] = "Black"
    out[r.str.contains("HISPANIC|LATINO|SOUTH AMERICAN", na=False)] = "Hispanic"
    out[r.str.startswith("ASIAN", na=False)] = "Asian"
    return out


def admit_times(hadm: pd.Series) -> pd.DataFrame:
    a = mimic_clinical("hosp/admissions.csv.gz", usecols=["hadm_id", "admittime", "dischtime"], parse_dates=["admittime", "dischtime"]).set_index("hadm_id")
    return pd.DataFrame({"admittime": hadm.map(a.admittime), "dischtime": hadm.map(a.dischtime)}, index=hadm.index)


def af_flag(rows: pd.DataFrame) -> np.ndarray:
    dx = mimic_clinical("hosp/diagnoses_icd.csv.gz", dtype={"icd_code": "string"})
    dx = dx[dx.hadm_id.isin(set(rows.hadm_id))]
    code = dx.icd_code.str.strip().str.upper().str.replace(".", "", regex=False)
    af = set(dx.hadm_id[(dx.icd_version.eq(9) & code.str.startswith("42731")) | (dx.icd_version.eq(10) & code.str.startswith("I48"))])
    return rows.hadm_id.isin(af).to_numpy(float)


def first_labs(hadm_ids: set) -> pd.DataFrame:
    """First blood values within that admission (items and physiological ranges of Step 23) and first NT-proBNP (Step 36). Cached on the local machine."""
    path = OUT / "labs_mimic.csv.gz"
    if path.exists():
        lab = pd.read_csv(path)
        if set(hadm_ids) <= set(lab.hadm_id):
            return lab
    items = {i: k for k in LABS for i in S23.LABS[k][1]} | {NT_ITEM: "NTproBNP"}
    rng = {k: S23.LABS[k][2] for k in LABS} | {"NTproBNP": (1e-6, np.inf)}
    pieces = []
    for chunk in mimic_clinical_chunks("hosp/labevents.csv.gz", 2_000_000, usecols=["hadm_id", "itemid", "charttime", "valuenum"], low_memory=False):
        chunk = chunk[chunk.itemid.isin(items) & chunk.hadm_id.isin(hadm_ids)].dropna(subset=["valuenum"])
        if len(chunk):
            pieces.append(chunk)
    x = pd.concat(pieces, ignore_index=True)
    x["lab"] = x.itemid.map(items)
    lo, hi = x.lab.map(lambda k: rng[k][0]), x.lab.map(lambda k: rng[k][1])
    x = x[(x.valuenum >= lo) & (x.valuenum <= hi)].assign(charttime=lambda d: pd.to_datetime(d.charttime), hadm_id=lambda d: d.hadm_id.astype("int64"))
    x = x.sort_values(["hadm_id", "lab", "charttime", "itemid"]).groupby(["hadm_id", "lab"], as_index=False).first()
    lab = x.pivot(index="hadm_id", columns="lab", values="valuenum").reset_index()
    lab = pd.DataFrame({"hadm_id": sorted(hadm_ids)}).merge(lab, on="hadm_id", how="left")
    OUT.mkdir(parents=True, exist_ok=True)
    lab.to_csv(path, index=False, compression="gzip")
    return lab


def mimic_clinical_vars(rows: pd.DataFrame, labs: pd.DataFrame) -> pd.DataFrame:
    """rows: subject_id, hadm_id (one row per patient)."""
    rows = rows.reset_index(drop=True)
    t = admit_times(rows.hadm_id)
    out = pd.DataFrame({"race": race_of(rows.hadm_id), "BMI": S23.bmi(pd.concat([rows[["subject_id"]], t], axis=1)).to_numpy()})
    fl = S23.icd_flags(rows[["subject_id", "hadm_id"]])
    for k in COMORB:
        out[k] = fl[k].to_numpy() if k in fl else np.nan
    out["AF_AFL"] = af_flag(rows)
    lb = rows[["hadm_id"]].merge(labs, on="hadm_id", how="left")
    for k in LABS + ["NTproBNP"]:
        out[k] = lb[k].to_numpy() if k in lb else np.nan
    return out


# ---------------------------------------------------------------- ECG: heart rate and QRS duration on the median beat
def beat_features_from_index(paths: pd.Series) -> pd.DataFrame:
    idx = pd.read_csv(S38 / "mimic_index.csv.gz").assign(path=lambda d: d.path.astype(str))
    f = np.load(V3.V3 / "40_beat_features" / "features_mimic.npy", mmap_mode="r")
    m = pd.DataFrame({"path": paths.astype(str).to_numpy()}).merge(idx[["path", "beat_row", "n_beats"]].drop_duplicates("path"), on="path", how="left")
    hr, qrs = np.full(len(m), np.nan), np.full(len(m), np.nan)
    ok = m.beat_row.notna() & m.n_beats.ge(3)
    rows = m.beat_row[ok].astype(int).to_numpy()
    hr[ok.to_numpy()] = f[rows, S40.NAMES.index("heart_rate")]
    qrs[ok.to_numpy()] = f[rows, S40.NAMES.index("qrs_dur")]
    return pd.DataFrame({"HR": hr, "QRS": qrs, "beat_found": m.beat_row.notna().to_numpy()})


_ARR = None


def _init(path):
    global _ARR
    _ARR = np.load(path, mmap_mode="r")


def _hr_qrs(rows):
    out = []
    for r in rows:
        x = np.asarray(_ARR[r], dtype=np.float32)
        peaks, _ = B.r_peaks(x)
        mb, n = B.median_beat(x, peaks) if len(peaks) else (None, 0)
        if n < 3:
            out.append((np.nan, np.nan)); continue
        rr = float(np.median(np.diff(peaks)) / B.FS * 1000)
        f = S40.measure(mb, rr)
        out.append((f[S40.NAMES.index("heart_rate")], f[S40.NAMES.index("qrs_dur")]))
    return out


def beat_features_mortality(paths: pd.Series) -> pd.DataFrame:
    path = OUT / "mortality_beat_features.csv.gz"
    mi = pd.read_csv(V3.V3.parent / "2_core" / "21_mort" / "mort_index.csv.gz", usecols=["path", "cache_row"]).assign(path=lambda d: d.path.astype(str))
    want = mi[mi.path.isin(set(paths.astype(str)))].drop_duplicates("path")
    if path.exists():
        done = pd.read_csv(path)
        if set(want.path) <= set(done.path):
            return pd.DataFrame({"path": paths.astype(str).to_numpy()}).merge(done, on="path", how="left")[["HR", "QRS"]]
    rows = want.cache_row.to_numpy()
    chunks = np.array_split(rows, max(1, len(rows) // 400))
    with mp.Pool(20, initializer=_init, initargs=(str(V3.V3.parent / "2_core" / "21_mort" / "mort_uni.npy"),)) as pool:
        res = pool.map(_hr_qrs, chunks)
    v = np.array([r for c in res for r in c], dtype=float)
    done = pd.DataFrame({"path": want.path.to_numpy(), "HR": v[:, 0], "QRS": v[:, 1]})
    done.to_csv(path, index=False, compression="gzip")
    return pd.DataFrame({"path": paths.astype(str).to_numpy()}).merge(done, on="path", how="left")[["HR", "QRS"]]


# ---------------------------------------------------------------- summary rows
def summarise(name: str, d: pd.DataFrame, outcomes: list[tuple[str, str]], available: set) -> list[dict]:
    """d: one row per patient. Returns a long table: variable, level, value (formatted)."""
    rows = [{"set": name, "variable": "n", "level": "", "value": f"{len(d):,}"}]

    def cont(var, col, d0=0):
        if col not in available:
            rows.append({"set": name, "variable": var, "level": "", "value": "—", "missing_pct": np.nan}); return
        v = pd.to_numeric(d[col], errors="coerce")
        miss = 100 * v.isna().mean()
        v = v.dropna()
        fm = (lambda x: f"{x:.1f}".rstrip("0").rstrip(".")) if d0 is None else (lambda x: f"{x:,.{d0}f}")      # d0=None: whole numbers, halves kept (ages)
        val = "—" if len(v) < MIN_CELL else f"{fm(v.median())} ({fm(v.quantile(.25))}–{fm(v.quantile(.75))})"
        rows.append({"set": name, "variable": var, "level": "", "value": val, "missing_pct": miss})

    def binary(var, col, level="", denom=None, src=None):
        if (src or col) not in available and src != "always":
            rows.append({"set": name, "variable": var, "level": level, "value": "—"}); return
        v = pd.to_numeric(d[col], errors="coerce")
        if denom is not None:
            v = v[denom]
        v = v.dropna()
        k = int(v.sum())
        val = "<10" if 0 < k < MIN_CELL else f"{k:,} ({100 * k / len(v):.1f})" if len(v) else "—"
        rows.append({"set": name, "variable": var, "level": level, "value": val, "missing_pct": 100 * (1 - len(v) / max(len(d) if denom is None else int(denom.sum()), 1))})

    cont("Age, y", "age", None)
    binary("Men", "sex_male")
    if "race" in available:
        for lv in ("White", "Black", "Hispanic", "Asian", "Other or unknown"):
            d[f"race_{lv}"] = d.race.eq(lv).astype(float)
            binary("Race", f"race_{lv}", lv, src="race")
    else:
        rows.append({"set": name, "variable": "Race", "level": "", "value": "—"})
    cont("BMI, kg/m²", "BMI", 1)
    for var, col in (("Admitted for heart failure", "admitted_for_hf"), ("In the ICU at the ECG", "icu_at_ecg"), ("LVEF unknown at the encounter", "ef_unknown")):
        binary(var, col)
    for var, col in (("Coronary artery disease", "CAD"), ("Hypertension", "Hypertension"), ("Diabetes", "Diabetes"), ("Atrial fibrillation or flutter", "AF_AFL"),
                     ("Chronic kidney disease", "CKD"), ("Stroke", "Stroke"), ("Chronic obstructive pulmonary disease", "COPD"), ("Cancer", "Cancer")):
        binary(var, col)
    for var, col, d0 in (("Haemoglobin, g/dL", "Hb", 1), ("Creatinine, mg/dL", "Cr", 2), ("Urea nitrogen, mg/dL", "BUN", 0), ("Sodium, mmol/L", "Na", 0), ("Potassium, mmol/L", "K", 1)):
        cont(var, col, d0)
    if "NTproBNP" in available:
        d["nt_measured"] = d.NTproBNP.notna().astype(float)
    binary("NT-proBNP measured", "nt_measured", src="NTproBNP")
    cont("NT-proBNP, pg/mL (if measured)", "NTproBNP")
    cont("Heart rate, /min", "HR")
    cont("QRS duration, ms", "QRS")
    cont("LVEF, %", "lvef", 1)
    if "lvef" in available:
        b = S37.band_of(pd.to_numeric(d.lvef, errors="coerce"))
        has = b.notna()
        for lab, nm in (("<30", "<30%"), ("30-39", "30%–39%"), ("40-49", "40%–49%"), ("50-54", "50%–54%"), (">=55", "≥55%")):
            d[f"band_{lab}"] = b.eq(lab).astype(float)
            binary("LVEF band", f"band_{lab}", nm, denom=has, src="lvef")
    for var, col in outcomes:
        binary(var, col, src="always")
    return rows


# ---------------------------------------------------------------- cohorts
def lvef_cohorts(labs_cache: bool = False) -> dict:
    hf = pd.read_csv(C.S01 / "mimic_hf_clinical.csv.gz", usecols=["subject_id", "hadm_id"])
    first_hf = dict(zip(hf.subject_id, hf.hadm_id))
    echo = pd.read_csv(V.S07 / "echo_v2.csv.gz", usecols=["subject_id", "measurement_id", "measurement_datetime"], parse_dates=["measurement_datetime"])
    e3 = pd.read_csv(V3.S13 / "echo_v3.csv.gz", usecols=["measurement_id", "y50", "lvef_v2"])
    echo = echo.merge(e3, on="measurement_id")
    ok = echo[echo.y50.notna()]
    qc = pd.read_csv(V3.V3 / "14_cache" / "sup_index.csv.gz", usecols=["path", "qc_pass"]).assign(path=lambda d: d.path.astype(str))
    qc_ok = set(qc.path[qc.qc_pass.astype(bool)])
    # MIMIC-IV training rows: flags recomputed with the functions of step 07/13 (validated below on the validation and test rows)
    rec = pd.concat(mimic_ecg_csv("record_list.csv", chunksize=500_000, usecols=["study_id", "ecg_time"], parse_dates=["ecg_time"]), ignore_index=True)
    icu = mimic_clinical("icu/icustays.csv.gz", usecols=["subject_id", "intime", "outtime"], parse_dates=["intime", "outtime"])
    oof = pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["subject_id", "study_id", "ecg_path", "measurement_id", "y50", "admission_age", "gender"])
    ev = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", parse_dates=["ecg_time"])
    tr = oof.assign(hadm_id=oof.subject_id.map(first_hf), ecg_time=oof.study_id.map(dict(zip(rec.study_id, rec.ecg_time))), split="train")
    both = pd.concat([tr, ev[ev.split.eq("validation")].assign(_check=True), ev[ev.split.eq("test")].assign(_check=True)], ignore_index=True)
    both["adm_hf_new"] = both.hadm_id.isin(S07.admitted_for_hf(set(both.hadm_id.astype("int64"))))
    both["ef_unknown_new"] = S07.ef_unknown(both, "ecg_time", ok)
    both["icu_new"] = S07.icu_at(both, "ecg_time", icu)
    chk = both[both._check.eq(True)]
    for a, b in (("admitted_for_hf", "adm_hf_new"), ("ef_unknown", "ef_unknown_new"), ("icu_at_ecg", "icu_new")):
        if not (chk[a].astype(bool).to_numpy() == chk[b].astype(bool).to_numpy()).all():
            raise RuntimeError(f"recomputed {a} does not reproduce step 13 on the evaluation rows")
    if not (both.hadm_id.astype("int64").to_numpy() == both.subject_id.map(first_hf).astype("int64").to_numpy()).all():
        raise RuntimeError("index admission is not the first HF admission")
    both = both.assign(admitted_for_hf=both.adm_hf_new, ef_unknown=both.ef_unknown_new, icu_at_ecg=both.icu_new,
                       age=both.admission_age, sex_male=both.gender.astype(str).str.upper().eq("M").astype(float), path=both.ecg_path.astype(str))
    both = both.merge(echo[["measurement_id", "lvef_v2", "y50"]].rename(columns={"y50": "y50_e"}), on="measurement_id", how="left")
    both["lvef"], both["label"] = both.lvef_v2, both.y50.fillna(both.y50_e)
    # analysis sets: QC-passed ECGs (test: the evaluated rows of the prediction file)
    test_ids = set(pd.read_csv(PRED / "lvef_test_index.csv.gz", usecols=["subject_id"]).subject_id)
    sets = {"train": both[both.split.eq("train") & both.path.isin(qc_ok)], "validation": both[both.split.eq("validation") & both.path.isin(qc_ok)],
            "test": both[both.split.eq("test") & both.subject_id.isin(test_ids)]}
    fu = pd.read_csv(V3.S13 / "hf_followup_eval_ids.csv.gz")
    fp = pd.read_csv(PRED / "lvef_test_hf_followup.csv.gz", usecols=["subject_id", "label", "lvef_v2", "age", "sex_male", "icu_at_ecg", "ef_unknown"])
    f = fp.merge(fu[["subject_id", "path"]], on="subject_id", validate="one_to_one").assign(hadm_id=lambda d: d.subject_id.map(first_hf), lvef=lambda d: d.lvef_v2,
                                                                                         path=lambda d: d.path.astype(str))
    sets["hf_fresh"] = f
    hadms = set().union(*[set(s.hadm_id.astype("int64")) for s in sets.values()])
    return sets, hadms


def mortality_cohorts() -> tuple[dict, set]:
    mm = pd.read_csv(C.S04 / "mortality_mimic.csv.gz", usecols=["subject_id", "hadm_id", "path", "split", "mortality_90d", "mortality_365d", "age", "sex_male"])
    mi = pd.read_csv(V3.V3.parent / "2_core" / "21_mort" / "mort_index.csv.gz", usecols=["path", "qc_pass_fixed"]).assign(path=lambda d: d.path.astype(str))
    qc_ok = set(mi.path[mi.qc_pass_fixed.astype(bool)])
    st = pd.read_csv(V.S07 / "mortality_strata.csv.gz", usecols=["subject_id", "admitted_for_hf", "ef_unknown", "icu_at_ecg"])
    mm = mm.assign(path=mm.path.astype(str)).merge(st, on="subject_id", how="left", validate="one_to_one")
    test_ids = set(pd.read_csv(C.ROOT / "outputs" / "2_core" / "22_mortality_evaluation" / "predictions" / "mortality_90d_test.csv.gz", usecols=["subject_id"]).subject_id)
    mm = mm[mm.mortality_90d.notna()]          # analysis cohorts: QC-passed baseline ECG and an evaluable 90-day outcome
    sets = {"train": mm[mm.split.eq("train") & mm.path.isin(qc_ok)], "validation": mm[mm.split.eq("validation") & mm.path.isin(qc_ok)],
            "test": mm[mm.split.eq("test") & mm.subject_id.isin(test_ids)]}
    ed = pd.read_csv(V.S07 / "ed_fresh.csv.gz", parse_dates=["baseline_ecg_time"])
    pr = C.ROOT / "outputs" / "2_core" / "22_mortality_evaluation" / "predictions"
    e90 = pd.read_csv(pr / "mortality_90d_ed_fresh.csv.gz", usecols=["subject_id", "label", "age", "sex_male"]).rename(columns={"label": "mortality_90d"})
    e365 = pd.read_csv(pr / "mortality_365d_ed_fresh.csv.gz", usecols=["subject_id", "label"]).rename(columns={"label": "mortality_365d"})
    icu = mimic_clinical("icu/icustays.csv.gz", usecols=["subject_id", "intime", "outtime"], parse_dates=["intime", "outtime"])
    ed = e90.merge(e365, on="subject_id", how="left").merge(ed[["subject_id", "hadm_id", "path", "baseline_ecg_time", "admitted_for_hf", "ef_unknown"]], on="subject_id", validate="one_to_one")
    ed["icu_at_ecg"] = S07.icu_at(ed, "baseline_ecg_time", icu)
    sets["ed_fresh"] = ed.assign(path=ed.path.astype(str))
    hadms = set().union(*[set(s.hadm_id.astype("int64")) for s in sets.values()])
    return sets, hadms


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    lsets, lh = lvef_cohorts()
    msets, mh = mortality_cohorts()
    labs = first_labs(lh | mh)
    mimic_cols = {"age", "sex_male", "race", "BMI", "admitted_for_hf", "icu_at_ecg", "ef_unknown", *COMORB, *LABS, "NTproBNP", "HR", "QRS"}
    labels = {"train": "MIMIC-IV training set", "validation": "MIMIC-IV validation set", "test": "MIMIC-Inpatient test", "hf_fresh": "MIMIC-Return-visit test",
              "echonext_test": "EchoNext test", "ed_fresh": "MIMIC-ED test"}
    rows = []
    for s, d in lsets.items():
        d = d.reset_index(drop=True)
        d = pd.concat([d, mimic_clinical_vars(d[["subject_id", "hadm_id"]], labs), beat_features_from_index(d.path)[["HR", "QRS"]]], axis=1)
        avail = mimic_cols | {"lvef"}
        if s == "hf_fresh":
            avail = avail - {"admitted_for_hf"}
        rows += summarise(labels[s], d, [("LVEF <50%", "label")], avail)
        summary[f"lvef_{s}"] = {"patients": len(d), "beat_missing_pct": float(100 * d.HR.isna().mean())}
    # EchoNext test (ECG level)
    et = pd.read_csv(PRED / "lvef_echonext_test.csv.gz", usecols=["label", "lvef_v2", "age", "sex_male"])
    ef = np.load(V3.V3 / "40_beat_features" / "features_echonext_test.npy")
    nb = pd.read_csv(S38 / "echonext_test_index.csv.gz").n_beats.to_numpy()
    et = et.assign(HR=np.where(nb >= 3, ef[:, S40.NAMES.index("heart_rate")], np.nan), QRS=np.where(nb >= 3, ef[:, S40.NAMES.index("qrs_dur")], np.nan), lvef=et.lvef_v2)
    et = et[et.label.notna()].reset_index(drop=True)
    rows += summarise(labels["echonext_test"], et, [("LVEF <50%", "label")], {"age", "sex_male", "HR", "QRS", "lvef"})
    t1 = pd.DataFrame(rows)
    # mortality
    mrows = []
    for s, d in msets.items():
        d = d.reset_index(drop=True)
        d = pd.concat([d, mimic_clinical_vars(d[["subject_id", "hadm_id"]], labs), beat_features_mortality(d.path)], axis=1)
        d["death365"] = pd.to_numeric(d.mortality_365d, errors="coerce")
        mrows += summarise(labels[s], d, [("Death within 90 days", "mortality_90d"), ("Death within 365 days (evaluable)", "death365")], mimic_cols)
        summary[f"mort_{s}"] = {"patients": len(d), "evaluable_365": int(d.death365.notna().sum()), "beat_missing_pct": float(100 * d.HR.isna().mean())}
    tm = pd.DataFrame(mrows)
    for name, t in (("table1_lvef.csv", t1), ("table1_mortality.csv", tm)):
        t.to_csv(OUT / name, index=False)
        t.to_csv(FIG / name, index=False)
    write_json(OUT / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
