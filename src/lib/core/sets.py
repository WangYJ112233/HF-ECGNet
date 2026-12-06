"""Loading of the sets of the mortality analysis: MIMIC-IV training set, validation set, MIMIC-Inpatient test set and MIMIC-ED test set.

Each function returns one table: patient ID, label column, row index in the waveform cache (row) and the covariates needed by the comparator models.
"""
from __future__ import annotations

import pandas as pd

import config as C
import config_core as V
from lib.core.common import load_step


def v1_features() -> pd.DataFrame:
    """6 variables (age, sex, Hb, creatinine, sodium, atrial fibrillation/flutter; definitions of Step 04)."""
    hf = pd.read_csv(C.S01 / "mimic_hf_clinical.csv.gz", low_memory=False)
    f = load_step("04_build_cohorts").mimic_features(hf)[C.FEATURES]
    return f.assign(subject_id=hf.subject_id.to_numpy())


def machine(d: pd.DataFrame) -> pd.DataFrame:
    mm = pd.read_csv(V.S09 / "machine_mimic.csv.gz")
    return d.merge(mm, on="study_id", how="left", validate="many_to_one")


def mortality_mimic(split: str, task: str, cache) -> pd.DataFrame:
    d = pd.read_csv(C.S04 / "mortality_mimic.csv.gz", low_memory=False)
    d = d[d.split.eq(split) & d[task].notna()].copy()
    return _mortality_features(d, split, task, cache)


def _mortality_features(d, split, task, cache):
    mc = pd.read_csv(V.S09 / "mortality_clinical.csv.gz")
    mc = mc[mc.split.eq(split)].drop(columns=["split", "hadm_id", "ecg_study_id", "baseline_ecg_time"]).rename(
        columns={"Hb": "Hb_v2lab", "Cr": "Cr_v2lab", "Na": "Na_v2lab"})
    d = d.merge(mc, on="subject_id", how="left", validate="one_to_one")
    d["Hb_strict"] = d.Hb_strict * 10.0
    mm = pd.read_csv(V.S09 / "machine_mimic.csv.gz").rename(columns={"study_id": "ecg_study_id"})
    d = d.merge(mm, on="ecg_study_id", how="left")
    d["row"] = cache.rows(d.path)
    d["label"] = d[task].astype(int)
    return d.reset_index(drop=True)


def ed_fresh(task: str, cache) -> pd.DataFrame:
    """MIMIC-ED test set: mortality labels are computed with the same function as in Step 03 (the death registry covers up to 1 year after the last discharge)."""
    ed = pd.read_csv(V.S07 / "ed_fresh.csv.gz", parse_dates=["baseline_ecg_time"])
    ed = ed[cache.passes(ed.path)].copy()
    best = pd.read_csv(C.S02 / "mimic_clinical_best_ecg.csv.gz", low_memory=False).set_index("subject_id")
    src = best.loc[ed.subject_id, ["deathtime", "dod", "last_seen_dischtime", "death_or_last_seen_date"]].reset_index(drop=True)
    s04 = load_step("03_mortality_outcomes")
    t = src.copy()
    t["baseline_ecg_time"] = ed.baseline_ecg_time.to_numpy()
    death = s04.mixed_datetime(t.deathtime).combine_first(s04.mixed_datetime(t.dod).dt.normalize() + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
    censor = pd.concat([s04.mixed_datetime(t.last_seen_dischtime), s04.mixed_datetime(t.death_or_last_seen_date), death], axis=1).max(axis=1)
    lab = s04.add_labels(t, death, censor, death.notna(), coverage_days=C.MIMIC_DOD_COVERAGE_DAYS)
    ed = ed.reset_index(drop=True)
    for c in ("mortality_90d", "mortality_365d", "days_ecg_to_death", "days_ecg_to_followup_end"):
        ed[c] = lab[c].to_numpy()
    ed = ed.drop(columns=["admission_age"]).merge(v1_features(), on="subject_id", how="left")
    ed = ed[ed[task].notna()].copy()
    return _mortality_features(ed, "ed_fresh", task, cache)
