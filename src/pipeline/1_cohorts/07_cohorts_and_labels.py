#!/usr/bin/env python3
"""Step 07. LVEF labels (including the handling of interval reports), all ECG–echocardiogram pairs and heart-failure baseline pairs.

This step reads the outputs of steps 01/02/03/04 and the raw tables and does not modify them.
1. Echocardiograms: lvef/lvef_upper of all MIMIC echocardiograms → interval-aware labels y40 and y35 (≤40%, ≤35%; lvef_label_v2 in
   lib/core/labels.py) and the label y40_v1 that uses the lower bound lvef only (lvef_label_v1).
2. All pairs: each ECG takes the nearest "classifiable" echocardiogram within ±24 h (ECG level, one label per ECG).
3. Heart-failure index pairs: same rule as step 02 (ECGs in the index window × echo∈[admission−365 d, discharge], |Δt|≤24 h, same
   ordering and first row taken), with the echocardiograms restricted to those classifiable under the interval-aware rule. The rule is
   first run with the step-02 echocardiogram filter (lvef∈[5,100]) and must reproduce the step-02 pairs case by case (study ID and
   echocardiogram ID); otherwise the step stops.
4. Splits: patients in the step-04 LVEF cohort keep their step-04 split; the remaining patients are split 70/15/15
   (train/validation/new_test) by sha256(subject_id,'v2-split').
5. Heart-failure follow-up pairs (hf_fresh, from which step 13 builds the MIMIC-Return-visit test set): patients with a heart-failure
   code, without any heart-failure index pair (step 04 or this step) and with a classifiable pair after the first heart-failure
   admission; the evaluation pair is the earliest pair.
6. ED-visit ECGs (ed_fresh, i.e. the MIMIC-ED test set): heart-failure patients excluded in step 03 because "the best ECG precedes
   admission" and whose ECG lies in the visit window [min(ED registration, admission−24 h), admission); time zero = this ECG (i.e. the
   best ECG of step 02). No label is computed in this step.
7. Mortality multi-ECG table: all ECGs of mortality train patients within 72 h after the index admission (plus the baseline ECG), each
   with mortality labels computed from its own time (for patients without a recorded death, death-registry coverage extends to 1 year
   after the last discharge); the labels of the baseline ECG must be identical to those of step 03.
8. EchoNext external validation patients (echonext_fresh_ids): metadata split∈{train,val}, most_recent_ecg==1, numeric lvef_value,
   age≥18; they must not overlap the official test patients.
9. Stratification flags (not used in any sample or model selection): admitted for heart failure (primary diagnosis of heart failure
   or DRG), EF unknown at presentation, in ICU at the time of the ECG.
The log prints the label composition for train/validation and only the number of patients for test and the other evaluation sets.
out: outputs/2_core/07_cohorts/
"""
from __future__ import annotations

import io
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C
import config_core as V
from lib.rawio import mimic_clinical, mimic_ecg_csv
from lib.core.common import newcomer_split, load_step, write_json
from lib.core.labels import classify, lvef_label_v1, lvef_label_v2, value_v2

ECHONEXT_NAME = "echonext-a-dataset-for-detecting-echocardiogram-confirmed-structural-heart-disease-from-ecgs-1.1.1"
OUT = V.S07
T0 = time.time()


def log(*args):
    print(f"[{time.time() - T0:6.0f}s]", *args, flush=True)


def gz(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT / name, index=False, compression="gzip")


# ---------------------------------------------------------------- echo
def echo_table() -> pd.DataFrame:
    cols = ["subject_id", "measurement_id", "measurement_datetime", "test_type", "measurement", "result"]
    pieces = []
    for chunk in pd.read_csv(C.MIMIC_ECHO_CSV, usecols=cols, chunksize=1_000_000, low_memory=False):
        chunk = chunk[chunk.measurement.isin({"lvef", "lvef_upper"})].copy()
        chunk["result"] = pd.to_numeric(chunk.result, errors="coerce")
        pieces.append(chunk)
    long = pd.concat(pieces, ignore_index=True)
    idx = ["subject_id", "measurement_id", "measurement_datetime", "test_type"]
    wide = long.pivot_table(index=idx, columns="measurement", values="result", aggfunc="first").reset_index().rename_axis(columns=None)
    for c in ("lvef", "lvef_upper"):
        if c not in wide:
            wide[c] = np.nan
    wide = wide[wide.lvef.notna() | wide.lvef_upper.notna()].copy()
    wide["measurement_datetime"] = pd.to_datetime(wide.measurement_datetime)
    wide["kind"] = classify(wide.lvef.to_numpy(), wide.lvef_upper.to_numpy()).to_numpy()
    wide["lvef_v2"] = value_v2(wide.lvef.to_numpy(), wide.lvef_upper.to_numpy()).to_numpy()
    wide["y40"] = lvef_label_v2(wide.lvef.to_numpy(), wide.lvef_upper.to_numpy(), 40).to_numpy()
    wide["y35"] = lvef_label_v2(wide.lvef.to_numpy(), wide.lvef_upper.to_numpy(), 35).to_numpy()
    wide["y40_v1"] = lvef_label_v1(wide.lvef.to_numpy()).to_numpy()
    return wide.reset_index(drop=True)


# ---------------------------------------------------------------- all ECG-echo pairs (ECG level)
def ecg_level_pairs(ecg: pd.DataFrame, echo: pd.DataFrame) -> pd.DataFrame:
    e = echo[echo.y40.notna()][["subject_id", "measurement_id", "measurement_datetime", "test_type", "lvef", "lvef_upper", "kind", "lvef_v2", "y40", "y35"]]
    common = np.intersect1d(ecg.subject_id.unique(), e.subject_id.unique())
    a_all, b_all = ecg[ecg.subject_id.isin(common)], e[e.subject_id.isin(common)]
    pieces = []
    for chunk in np.array_split(common, 40):
        m = a_all[a_all.subject_id.isin(chunk)].merge(b_all[b_all.subject_id.isin(chunk)], on="subject_id")
        m["interval_h"] = ((m.measurement_datetime - m.ecg_time).dt.total_seconds() / 3600).abs()
        pieces.append(m[m.interval_h <= V.PAIR_HOURS])
    pairs = pd.concat(pieces, ignore_index=True)
    return pairs.sort_values(["study_id", "interval_h", "measurement_id"]).drop_duplicates("study_id").reset_index(drop=True)


# ---------------------------------------------------------------- HF index pair (step 02 rule)
def index_pairs(clinical: pd.DataFrame, candidates: pd.DataFrame, echo_ok: pd.DataFrame) -> pd.DataFrame:
    """Line-by-line rewrite of the step-02 pairing rule; echo_ok holds the echocardiograms already filtered by the caller with the classifiability rule it needs."""
    adm = clinical[["subject_id", "hadm_id", "admittime", "dischtime"]]
    ef = echo_ok.merge(adm, on="subject_id", how="inner")
    ef = ef[ef.measurement_datetime.between(ef.admittime - pd.to_timedelta(V.ECHO_WINDOW_DAYS, unit="D"), ef.dischtime)]
    ef = ef.sort_values(["subject_id", "hadm_id", "measurement_datetime", "measurement_id"]).drop(columns=["admittime", "dischtime"])
    pairs = candidates.merge(ef, on=["subject_id", "hadm_id"], how="inner")
    pairs["ecg_ef_interval_hours"] = ((pairs.measurement_datetime - pairs.ecg_time).dt.total_seconds() / 3600).abs()
    pairs = pairs[pairs.ecg_ef_interval_hours <= V.PAIR_HOURS].sort_values(
        ["subject_id", "hadm_id", "ecg_ef_interval_hours", "measurement_datetime", "ecg_time", "measurement_id", "study_id"])
    best = pairs.groupby(["subject_id", "hadm_id"], sort=False, as_index=False).head(1)
    out = clinical.merge(best, on=["subject_id", "hadm_id"], how="inner")
    return out[pd.to_numeric(out.admission_age, errors="coerce").ge(18) & out.ecg_path.notna()].copy()


# ---------------------------------------------------------------- strata
def admitted_for_hf(hadm_ids: set) -> set:
    s01 = load_step("01_mimic_clinical")
    dx = mimic_clinical("hosp/diagnoses_icd.csv.gz", dtype={"icd_code": "string"})
    dx = dx[dx.hadm_id.isin(hadm_ids) & dx.seq_num.eq(1)]
    principal = {h for h, c, v in zip(dx.hadm_id, dx.icd_code, dx.icd_version) if s01.is_hf_icd(c, v)}
    drg = mimic_clinical("hosp/drgcodes.csv.gz", dtype={"drg_code": "string"})
    drg = drg[drg.hadm_id.isin(hadm_ids)]
    code = pd.to_numeric(drg.drg_code, errors="coerce")
    hit = (drg.drg_type.eq("MS") & code.isin([291, 292, 293])) | (drg.drg_type.eq("HCFA") & code.eq(127))
    return principal | set(drg.loc[hit, "hadm_id"])


def ef_unknown(rows: pd.DataFrame, time_col: str, echo_ok: pd.DataFrame) -> np.ndarray:
    """No echocardiogram with a classifiable LVEF in the 1–365 days before the ECG."""
    e = echo_ok[["subject_id", "measurement_datetime"]].sort_values("measurement_datetime")
    r = rows[["subject_id", time_col]].reset_index().rename(columns={time_col: "t"})
    r["probe"] = r.t - pd.Timedelta(days=1)
    r = r.sort_values("probe")
    m = pd.merge_asof(r, e, left_on="probe", right_on="measurement_datetime", by="subject_id", direction="backward")
    known = m.measurement_datetime.notna() & (m.measurement_datetime >= m.t - pd.Timedelta(days=365))
    return ~pd.Series(known.to_numpy(), index=m["index"]).reindex(rows.index).fillna(False).to_numpy()


def icu_at(rows: pd.DataFrame, time_col: str, icu: pd.DataFrame) -> np.ndarray:
    m = rows[["subject_id", time_col]].reset_index().merge(icu, on="subject_id", how="left")
    inside = (m[time_col] >= m.intime) & (m[time_col] <= m.outtime)
    return inside.groupby(m["index"]).any().reindex(rows.index).fillna(False).to_numpy()


# ---------------------------------------------------------------- mortality labels per ECG
def mortality_labels(table: pd.DataFrame, ecg_time: pd.Series) -> pd.DataFrame:
    """Death time, end of coverage (1 year after the last discharge) and mortality labels exactly as in build_mimic of step 03;
    only time zero is replaced by the given ECG."""
    s04 = load_step("03_mortality_outcomes")
    d = table.copy()
    d["baseline_ecg_time"] = ecg_time.to_numpy()
    death = s04.mixed_datetime(d.deathtime).combine_first(
        s04.mixed_datetime(d.dod).dt.normalize() + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
    censor = pd.concat([s04.mixed_datetime(d.last_seen_dischtime), s04.mixed_datetime(d.death_or_last_seen_date), death], axis=1).max(axis=1)
    return s04.add_labels(d, death, censor, death.notna(), coverage_days=C.MIMIC_DOD_COVERAGE_DAYS)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    counts = {}
    # ---------- raw tables
    echo = echo_table()
    gz(echo, "echo_v2.csv.gz")
    counts["echo"] = {"studies": len(echo), "kind": echo.kind.value_counts().to_dict(),
                      "determinable_v2": int(echo.y40.notna().sum()), "determinable_v1": int(echo.y40_v1.notna().sum())}
    log("echo", counts["echo"])
    ecg = pd.concat(mimic_ecg_csv("record_list.csv", chunksize=500_000, usecols=["subject_id", "study_id", "ecg_time", "path"],
                                  parse_dates=["ecg_time"]), ignore_index=True)
    patients = mimic_clinical("hosp/patients.csv.gz", usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    ecg = ecg.merge(patients, on="subject_id", how="left")
    ecg["age_at_ecg"] = ecg.anchor_age + (ecg.ecg_time.dt.year - ecg.anchor_year)
    ecg = ecg.drop(columns=["anchor_age", "anchor_year"])
    log("record_list", len(ecg))

    clinical = pd.read_csv(C.S01 / "mimic_hf_clinical.csv.gz", parse_dates=["admittime", "dischtime", "deathtime", "dod"], low_memory=False)
    hf_ids = set(clinical.subject_id)
    cand = pd.read_csv(C.S02 / "mimic_ecg_candidates.csv.gz", usecols=["subject_id", "index_hadm_id", "study_id", "ecg_time", "path"],
                       parse_dates=["ecg_time"], low_memory=False)
    cand = cand.rename(columns={"index_hadm_id": "hadm_id", "path": "ecg_path"})[["subject_id", "hadm_id", "study_id", "ecg_time", "ecg_path"]] \
        .drop_duplicates(["subject_id", "hadm_id", "study_id", "ecg_time"])
    echo_hf = echo[echo.subject_id.isin(hf_ids)]

    # ---------- 3. first reproduce the step-02 pairs case by case with the step-02 echocardiogram filter
    v1_rule = echo_hf[echo_hf.lvef.between(5.0, 100.0, inclusive="both")][["subject_id", "measurement_id", "measurement_datetime", "test_type", "lvef", "lvef_upper"]]
    rep = index_pairs(clinical, cand, v1_rule)
    v1_pairs = pd.read_csv(C.S02 / "mimic_ef_pairs_24h.csv.gz", usecols=["subject_id", "study_id", "measurement_id", "lvef", "admission_age", "ecg_path"], low_memory=False)
    v1_pairs = v1_pairs[pd.to_numeric(v1_pairs.admission_age, errors="coerce").ge(18) & v1_pairs.ecg_path.notna()]
    a = rep.set_index("subject_id")[["study_id", "measurement_id"]].sort_index()
    b = v1_pairs.set_index("subject_id")[["study_id", "measurement_id"]].sort_index()
    if not (a.index.equals(b.index) and (a.astype("int64").to_numpy() == b.astype("int64").to_numpy()).all()):
        raise RuntimeError("Re-derived v1 pairing does not reproduce step 02")
    counts["v1_pairing_reproduced"] = len(a)
    log("v1 pairing reproduced exactly:", len(a))

    # ---------- heart-failure index pairs (echocardiograms classifiable under the interval-aware rule)
    echo_ok = echo[echo.y40.notna()]
    cols = ["subject_id", "measurement_id", "measurement_datetime", "test_type", "lvef", "lvef_upper", "kind", "lvef_v2", "y40", "y35", "y40_v1"]
    idx2 = index_pairs(clinical, cand, echo_ok[echo_ok.subject_id.isin(hf_ids)][cols])
    v1_pre = pd.read_csv(C.S04 / "phenotype_mimic.precheck.csv.gz", usecols=["subject_id", "study_id", "split", "hf_ef40"], low_memory=False)
    v1_split = dict(zip(v1_pre.subject_id, v1_pre.split))
    v1_pair = v1_pairs.set_index("subject_id")
    idx2["in_v1"] = idx2.subject_id.isin(v1_split)
    idx2["split"] = idx2.subject_id.map(v1_split)
    new = ~idx2.in_v1
    idx2.loc[new, "split"] = newcomer_split(idx2.loc[new, "subject_id"])
    same = idx2.subject_id.map(v1_pair.study_id).eq(idx2.study_id) & idx2.subject_id.map(v1_pair.measurement_id).eq(idx2.measurement_id)
    idx2["pair_unchanged"] = same & idx2.in_v1
    idx2["within_index_stay"] = idx2.measurement_datetime.between(idx2.admittime, idx2.dischtime)
    idx2["tte"] = idx2.test_type.eq("tte")
    hadm_hf = admitted_for_hf(set(idx2.hadm_id.astype("int64")))
    idx2["admitted_for_hf"] = idx2.hadm_id.isin(hadm_hf)
    idx2["ef_unknown"] = ef_unknown(idx2, "ecg_time", echo_ok)
    icu = mimic_clinical("icu/icustays.csv.gz", usecols=["subject_id", "intime", "outtime"], parse_dates=["intime", "outtime"])
    idx2["icu_at_ecg"] = icu_at(idx2, "ecg_time", icu)
    keep = ["subject_id", "hadm_id", "study_id", "ecg_path", "ecg_time", "measurement_id", "measurement_datetime", "test_type", "ecg_ef_interval_hours",
            "kind", "lvef", "lvef_upper", "lvef_v2", "y40", "y35", "y40_v1", "split", "in_v1", "pair_unchanged", "within_index_stay", "tte",
            "admitted_for_hf", "ef_unknown", "icu_at_ecg", "admission_age", "gender"]
    gz(idx2[keep], "lvef_index_v2.csv.gz")
    removed = set(v1_split) - set(idx2.subject_id)
    diff = {}
    for s in ("train", "validation", "test"):
        v1s = {k for k, v in v1_split.items() if v == s}
        row = idx2[idx2.split.eq(s) & idx2.in_v1]
        diff[s] = {"v1_patients": len(v1s), "kept": len(row), "removed_indeterminate": len(v1s & removed),
                   "re_paired": int((~row.pair_unchanged).sum())}
        if s != "test":  # for test, only the number of patients is printed, not the label composition
            u = row[row.pair_unchanged]
            lab_v1 = u.subject_id.map(dict(zip(v1_pre.subject_id, v1_pre.hf_ef40)))
            diff[s]["relabelled_same_pair"] = int((lab_v1 != u.y40).sum())
            diff[s]["prevalence_v2"] = round(float(row.y40.mean()), 4)
    diff["newcomers"] = idx2.loc[new, "split"].value_counts().to_dict()
    counts["lvef_index_v2"] = diff
    log("v2 index pairs", diff)

    # ---------- 2. all ECG-level pairs + 5. heart-failure follow-up pairs (hf_fresh)
    allp = ecg_level_pairs(ecg[["subject_id", "study_id", "ecg_time", "path", "age_at_ecg", "gender"]], echo)
    allp = allp[allp.age_at_ecg.ge(18)].copy()
    allp["hf_coded"] = allp.subject_id.isin(hf_ids)
    first_hf = dict(zip(clinical.subject_id, clinical.admittime))
    have_index = set(v1_split) | set(idx2.subject_id)
    cand_fresh = allp[allp.hf_coded & ~allp.subject_id.isin(have_index)].copy()
    cand_fresh = cand_fresh[cand_fresh.ecg_time >= cand_fresh.subject_id.map(first_hf)]
    hf_fresh = cand_fresh.sort_values(["subject_id", "ecg_time", "interval_h", "measurement_id"]).drop_duplicates("subject_id")
    hf_fresh = hf_fresh[["subject_id", "study_id", "path", "ecg_time", "measurement_id", "interval_h", "age_at_ecg", "gender"]].copy()
    hf_fresh["icu_at_ecg"] = icu_at(hf_fresh, "ecg_time", icu)
    hf_fresh["ef_unknown"] = ef_unknown(hf_fresh, "ecg_time", echo_ok)
    gz(hf_fresh, "hf_fresh.csv.gz")  # no labels; downstream steps look up the label in the echocardiogram table by measurement_id
    counts["hf_fresh"] = {"patients": len(hf_fresh)}

    lvef_eval = {k for k, v in v1_split.items() if v in ("validation", "test")} | set(idx2.loc[idx2.split.isin(["validation", "new_test"]), "subject_id"]) \
        | set(hf_fresh.subject_id)
    pool = allp[~allp.subject_id.isin(lvef_eval)].copy()
    pool = pool.rename(columns={"path": "ecg_path"})[["subject_id", "study_id", "ecg_path", "ecg_time", "measurement_id", "interval_h", "test_type",
                                                        "kind", "lvef_v2", "y40", "y35", "hf_coded", "age_at_ecg", "gender"]]
    gz(pool, "lvef_pool.csv.gz")
    counts["lvef_pool"] = {"ecgs": len(pool), "patients": int(pool.subject_id.nunique()), "hf_coded_patients": int(pool[pool.hf_coded].subject_id.nunique()),
                           "ecg_level_prevalence": round(float(pool.y40.mean()), 4),
                           "hf_coded_ecg_prevalence": round(float(pool[pool.hf_coded].y40.mean()), 4)}
    counts["all_pairs_ecg_level"] = {"ecgs": len(allp), "patients": int(allp.subject_id.nunique())}
    log("pool", counts["lvef_pool"], "fresh", counts["hf_fresh"])

    # ---------- 6. ED-visit ECGs (ed_fresh, MIMIC-ED test set)
    best = pd.read_csv(C.S02 / "mimic_clinical_best_ecg.csv.gz", low_memory=False)
    adm = mimic_clinical("hosp/admissions.csv.gz", usecols=["subject_id", "hadm_id", "edregtime"], parse_dates=["edregtime"])
    best = best.merge(adm, on=["subject_id", "hadm_id"], how="left", validate="one_to_one")
    t = pd.to_datetime(best.ecg_time, errors="coerce")
    admit = pd.to_datetime(best.admittime, errors="coerce")
    start = (admit - pd.Timedelta(hours=24)).where(best.edregtime.isna() | (best.edregtime > admit - pd.Timedelta(hours=24)), best.edregtime)
    dropped = t.notna() & admit.notna() & (t < admit) & best.path.notna() & best.admission_age.notna() & best.gender.isin(["M", "F"])
    window = dropped & (t >= start)
    ed = best[window].copy()
    ed["baseline_ecg_time"] = t[window]
    ed["baseline_age"] = pd.to_numeric(ed.admission_age) + (ed.baseline_ecg_time - admit[window]).dt.total_seconds() / (365.2425 * 86400.0)
    ed = ed[ed.baseline_age.ge(18)]
    ed["ecg_study_id"] = pd.to_numeric(ed.study_id).astype("int64")
    ed["admitted_for_hf"] = ed.hadm_id.isin(admitted_for_hf(set(ed.hadm_id.astype("int64"))))
    ed["ef_unknown"] = ef_unknown(ed, "baseline_ecg_time", echo_ok)
    keep_ed = ["subject_id", "hadm_id", "ecg_study_id", "path", "baseline_ecg_time", "admittime", "dischtime", "edregtime", "admission_age", "baseline_age",
               "gender", "admitted_for_hf", "ef_unknown"]
    gz(ed[keep_ed], "ed_fresh.csv.gz")
    counts["ed_fresh"] = {"patients": len(ed), "dropped_pre_admission_total": int(dropped.sum())}
    log("ED-fresh", counts["ed_fresh"])

    # ---------- 7. mortality multi-ECG (train patients only) + strata for the step-03 mortality cohort
    lm = pd.read_csv(C.S03 / "mimic_landmark.csv.gz", low_memory=False)
    lm["baseline_ecg_time"] = pd.to_datetime(lm.baseline_ecg_time, format="mixed")
    lm["admittime"] = pd.to_datetime(lm.admittime, format="mixed")
    strata = lm[["subject_id", "hadm_id", "split", "baseline_ecg_time", "ecg_timing_category"]].copy()
    strata["admitted_for_hf"] = strata.hadm_id.isin(admitted_for_hf(set(strata.hadm_id.astype("int64"))))
    strata["ef_unknown"] = ef_unknown(strata, "baseline_ecg_time", echo_ok)
    strata["icu_at_ecg"] = icu_at(strata, "baseline_ecg_time", icu)
    strata["post_discharge_baseline"] = strata.ecg_timing_category.eq("post_discharge_window")
    gz(strata.drop(columns=["baseline_ecg_time"]), "mortality_strata.csv.gz")
    tr = lm[lm.split.eq("train")]
    e = ecg[ecg.subject_id.isin(set(tr.subject_id))][["subject_id", "study_id", "ecg_time", "path"]]
    m = e.merge(tr[["subject_id", "admittime", "ecg_study_id"]], on="subject_id")
    in72 = (m.ecg_time >= m.admittime) & (m.ecg_time <= m.admittime + pd.Timedelta(hours=V.MORT_MULTI_HOURS))
    m = m[in72 | m.study_id.eq(m.ecg_study_id)].copy()
    m["is_baseline"] = m.study_id.eq(m.ecg_study_id)
    src = best.set_index("subject_id").loc[m.subject_id, ["deathtime", "dod", "last_seen_dischtime", "death_or_last_seen_date"]].reset_index(drop=True)
    lab = mortality_labels(src, m.ecg_time.reset_index(drop=True))
    m = m.reset_index(drop=True)
    for h in (90, 365):
        m[f"mortality_{h}d"] = lab[f"mortality_{h}d"].to_numpy()
    base = m[m.is_baseline].set_index("subject_id")
    ref = tr.set_index("subject_id")
    for h in (90, 365):
        a_, b_ = base[f"mortality_{h}d"], ref.loc[base.index, f"mortality_{h}d"]
        if not ((a_.isna() & b_.isna()) | (a_ == b_)).all() or len(base) != len(ref):
            raise RuntimeError(f"Per-ECG labels do not reproduce v1 {h}d labels")
    gz(m.drop(columns=["admittime", "ecg_study_id"]), "mortality_multi_ecg.csv.gz")
    counts["mortality_multi_ecg"] = {"ecgs": len(m), "patients": int(m.subject_id.nunique()), "baseline_labels_reproduced": True,
                                     "ecgs_per_patient_median": float(m.groupby("subject_id").size().median())}
    log("multi-ECG", counts["mortality_multi_ecg"])

    # ---------- 8. EchoNext train/val external validation patients (metadata only)
    with zipfile.ZipFile(C.ECHONEXT_ZIP) as archive:
        meta = pd.read_csv(io.BytesIO(archive.read(f"{ECHONEXT_NAME}/echonext_metadata_100k.csv")), low_memory=False)
    frames = []
    for s in ("train", "val"):
        part = meta[meta.split.eq(s)].copy().reset_index(drop=True)
        part["source_split_row"] = np.arange(len(part))
        frames.append(part)
    fresh = pd.concat(frames, ignore_index=True)
    fresh = fresh[fresh.most_recent_ecg.eq(1) & pd.to_numeric(fresh.lvef_value, errors="coerce").notna() & fresh.age_at_ecg.ge(18)]
    if set(fresh.patient_key) & set(meta.loc[meta.split.eq("test"), "patient_key"]) or not fresh.patient_key.is_unique:
        raise RuntimeError("EchoNext-fresh is not patient-disjoint from the official test split")
    gz(fresh[["split", "source_split_row", "ecg_key", "patient_key", "age_at_ecg", "sex", "acquisition_year", "location_setting", "race_ethnicity"]],
       "echonext_fresh_ids.csv.gz")
    counts["echonext_fresh"] = {"patients": len(fresh), "by_split": fresh.split.value_counts().to_dict()}
    log("EchoNext-fresh", counts["echonext_fresh"])
    write_json(OUT / "counts.json", counts)


if __name__ == "__main__":
    main()
