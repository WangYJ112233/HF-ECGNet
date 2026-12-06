#!/usr/bin/env python3
"""Step 51: sex, age and race subgroups (Supplementary Figure S4A) and calibration by sex.

Subgroups: sex (male, female); age <65, 65–79, ≥80 years; race White, Black, Hispanic.
  MIMIC-IV race is admissions.race of the relevant admission (same rule as race_of in step 47; first heart-failure admission
  for the LVEF sets, enrolment admission for the mortality sets); EchoNext uses race_ethnicity from its metadata.
Contrasts (the same as the other rows of Supplementary Figure S4):
  LVEF<50%: HF-ECGNet-EF (ecg_v3) minus the conventional ECG model; conv_full in the MIMIC-Inpatient and MIMIC-Return-visit
            test sets, and the version with age, sex and 4 measurements only (conv_reduced, as in Figure 2) in the EchoNext test set.
  90-day and 365-day mortality: clinical + ECG model (fusion_v2) minus clinical model (clin_clin_e); MIMIC-Inpatient and MIMIC-ED test sets.
Each subgroup: 2,000 outcome-stratified bootstrap resamples (strat_indices, seed 20260806), shared by the two models.
Subgroups with fewer than 100 patients, or fewer than 10 events or non-events, are not shown separately (only the counts are recorded).
Calibration by sex: observed-to-expected ratio and calibration slope of HF-ECGNet-EF (recalibrated probability ecg_v3_recal, as in
Figure 2E) in the three LVEF sets, with 95% CIs from the same bootstrap.
No prediction model is fitted; the whole-set AUROCs are first checked against figures/data/performance.csv. Summary statistics only.
out: figures/data/subgroup_demographics.csv, figures/data/calibration_by_sex.csv
"""
from __future__ import annotations

import importlib.util
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # src/
import config as C  # noqa: E402
import config_core as V  # noqa: E402
import config_ef as V3  # noqa: E402
from lib.rawio import mimic_clinical  # noqa: E402
from lib.core.combine import calibration  # noqa: E402
from lib.core.stats import auc, strat_indices  # noqa: E402


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S30 = _module(C.step_path("30_ef_figure_data"), "s30")
S47 = _module(C.step_path("27_mortality_statistics"), "s27")
S46 = _module(C.step_path("12_echonext_preprocessing"), "s12")
FIG = C.FIG_DATA
MIN_N = 100
REPS, SEED = V3.BOOT_REPS, C.SEED
SEXES = ("Male", "Female")
AGES = ("<65", "65–79", "≥80")
RACES = ("White", "Black", "Hispanic")


def race_mimic(hadm: pd.Series) -> pd.Series:
    """As race_of in step 47."""
    a = mimic_clinical("hosp/admissions.csv.gz", usecols=["hadm_id", "race"])
    r = hadm.map(dict(zip(a.hadm_id, a.race))).astype("string").str.upper()
    out = pd.Series("Other or unknown", index=hadm.index)
    out[r.str.startswith("WHITE", na=False)] = "White"
    out[r.str.startswith("BLACK", na=False)] = "Black"
    out[r.str.contains("HISPANIC|LATINO|SOUTH AMERICAN", na=False)] = "Hispanic"
    out[r.str.startswith("ASIAN", na=False)] = "Asian"
    return out


def race_echonext(keys: pd.Series) -> pd.Series:
    m = S46.echonext_meta()[["ecg_key", "race_ethnicity"]]
    r = keys.map(dict(zip(m.ecg_key, m.race_ethnicity))).astype("string").str.lower()
    out = pd.Series("Other or unknown", index=keys.index)
    out[r.str.contains("white", na=False) & ~r.str.contains("hispanic|latin", na=False)] = "White"
    out[r.str.contains("black|african", na=False) & ~r.str.contains("hispanic|latin", na=False)] = "Black"
    out[r.str.contains("hispanic|latin", na=False)] = "Hispanic"
    return out


def groups(d: pd.DataFrame) -> dict:
    age = pd.to_numeric(d.age, errors="coerce")
    g = {"sex=Male": d.sex_male.eq(1), "sex=Female": d.sex_male.eq(0),
         "age=<65": age.lt(65), "age=65–79": age.ge(65) & age.lt(80), "age=≥80": age.ge(80)}
    g.update({f"race={r}": d.race.eq(r) for r in RACES})
    return g


def subgroup_rows(rows, task, s, d, new, ref):
    d = d[d.label.notna()].reset_index(drop=True)
    for name, sel in groups(d).items():
        x = d[sel.to_numpy()]
        y = x.label.to_numpy(int)
        base = {"analysis": name, "task": task, "set": s, "model": new, "reference": ref}
        if len(y) < MIN_N or y.sum() < 10 or (len(y) - y.sum()) < 10:
            rows.append({**base, "status": "not shown (fewer than 100 patients or 10 events/non-events)", "n_text": str(len(y)),
                         "events_text": str(int(y.sum()))})
            continue
        idx = strat_indices(y, REPS, SEED)
        a = x[new].to_numpy(float)
        ba = np.array([auc(y[i], a[i]) for i in idx])
        r = {**base, "status": "shown", "n": len(y), "events": int(y.sum()), "n_text": str(len(y)), "events_text": str(int(y.sum())),
             "auroc_model": auc(y, a), "auroc_model_lo": float(np.quantile(ba, .025)), "auroc_model_hi": float(np.quantile(ba, .975))}
        b = x[ref].to_numpy(float)
        bb = np.array([auc(y[i], b[i]) for i in idx])
        dd = ba - bb
        r.update({"auroc_reference": auc(y, b), "auroc_reference_lo": float(np.quantile(bb, .025)), "auroc_reference_hi": float(np.quantile(bb, .975)),
                  "delta": auc(y, a) - auc(y, b), "ci_low": float(np.quantile(dd, .025)), "ci_high": float(np.quantile(dd, .975))})
        rows.append(r)


def calib_by_sex(rows, s, d):
    d = d[d.label.notna()].reset_index(drop=True)
    for name, sel in [("All", np.ones(len(d), bool)), ("Male", d.sex_male.eq(1).to_numpy()), ("Female", d.sex_male.eq(0).to_numpy())]:
        x = d[sel]
        y, p = x.label.to_numpy(int), x.ecg_v3_recal.to_numpy(float)
        c = calibration(y, p)
        idx = strat_indices(y, REPS, SEED)
        bc = [calibration(y[i], p[i]) for i in idx]
        oe, sl = np.array([b["o_e"] for b in bc]), np.array([b["cal_slope"] for b in bc])
        rows.append({"task": "lvef", "set": s, "sex": name, "model": "ecg_v3_recal", "n": len(y), "events": int(y.sum()),
                     "observed": float(y.mean()), "mean_predicted": float(p.mean()),
                     "o_e": c["o_e"], "o_e_lo": float(np.quantile(oe, .025)), "o_e_hi": float(np.quantile(oe, .975)),
                     "cal_slope": c["cal_slope"], "cal_slope_lo": float(np.quantile(sl, .025)), "cal_slope_hi": float(np.quantile(sl, .975))})


def main() -> None:
    perf = pd.read_csv(FIG / "performance.csv").set_index(["task", "set", "model"]).auroc
    hf = pd.read_csv(C.S01 / "mimic_hf_clinical.csv.gz", usecols=["subject_id", "hadm_id"])
    first_hf = dict(zip(hf.subject_id, hf.hadm_id))
    tabs = S30.sets()
    lv = {"test": (tabs["test"], "conv_full"), "hf_fresh": (tabs["hf_fresh"], "conv_full"), "echonext_test": (tabs["echonext_test"], "conv_reduced")}
    lv["test"][0]["race"] = race_mimic(lv["test"][0].subject_id.map(first_hf))
    lv["hf_fresh"][0]["race"] = race_mimic(lv["hf_fresh"][0].subject_id.map(first_hf))
    lv["echonext_test"][0]["race"] = race_echonext(lv["echonext_test"][0].ecg_key)
    rows, cal = [], []
    for s, (d, ref) in lv.items():
        x = d[d.label.notna()]
        for m in ("ecg_v3", ref):
            if abs(auc(x.label.astype(int), x[m]) - perf[("lvef", s, m)]) > 1e-9:
                raise RuntimeError(f"LVEF {s} {m}: AUROC does not reproduce performance.csv")
        subgroup_rows(rows, "lvef", s, d, "ecg_v3", ref)
        calib_by_sex(cal, s, d)
    lm = pd.read_csv(C.S03 / "mimic_landmark.csv.gz", usecols=["subject_id", "hadm_id"])
    ed = pd.read_csv(V.S07 / "ed_fresh.csv.gz", usecols=["subject_id", "hadm_id"])
    hadm = {"test": dict(zip(lm.subject_id, lm.hadm_id)), "ed_fresh": dict(zip(ed.subject_id, ed.hadm_id))}
    for task in S47.MORT:
        for s in ("test", "ed_fresh"):
            d = S47.load(task, s)
            d["race"] = race_mimic(d.subject_id.map(hadm[s]))
            for m in ("fusion_v2", "clin_clin_e"):
                if abs(auc(d.label.astype(int), d[m]) - perf[(task, s, m)]) > 1e-9:
                    raise RuntimeError(f"{task} {s} {m}: AUROC does not reproduce performance.csv")
            subgroup_rows(rows, task, s, d, "fusion_v2", "clin_clin_e")
    out = pd.DataFrame(rows)
    out.to_csv(FIG / "subgroup_demographics.csv", index=False)
    pd.DataFrame(cal).to_csv(FIG / "calibration_by_sex.csv", index=False)
    show = out[out.status.eq("shown")]
    print(show[["analysis", "task", "set", "n", "events", "auroc_reference", "auroc_model", "delta", "ci_low", "ci_high"]].round(3).to_string(index=False))
    print(out[out.status.ne("shown")][["analysis", "task", "set", "n_text", "events_text"]].to_string(index=False))
    print(pd.DataFrame(cal)[["set", "sex", "n", "o_e", "o_e_lo", "o_e_hi", "cal_slope", "cal_slope_lo", "cal_slope_hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
