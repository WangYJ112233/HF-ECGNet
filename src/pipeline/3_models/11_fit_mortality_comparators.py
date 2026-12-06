#!/usr/bin/env python3
"""Step 11. Comparator models for the mortality endpoints (mortality training set only; CPU).

Clinical model: Super Learner (6 base learners; meta-weights from out-of-fold predictions on the shared 5 folds of the training set;
  lib/core/combine.py).
  The primary analysis uses 15 variables (age, sex, sodium, urea nitrogen, haemoglobin, creatinine, atrial fibrillation/flutter, stroke,
  COPD, malignancy, potassium, chloride, glucose, white blood cells, platelets);
  several other variable sets are also fitted for comparison in supplementary analyses: the 10 EFFECT-HF variables; 6 variables (age,
  sex, Hb, creatinine, sodium, atrial fibrillation/flutter); the primary-analysis variables plus albumin; laboratory values from the
  strict blood items; comorbidities from diagnoses before the ECG only.
Age–sex model: logistic regression.
Conventional ECG model (measurements only): age, sex and the 7 machine measurements on the report, logistic regression (3-knot restricted
  cubic splines for continuous variables, sin/cos for axes).
  The conventional ECG model with machine diagnostic statements is fitted in step 25.
The training table must not contain patients of the validation, test or external validation sets (lib/core/guard.py).
out: outputs/2_core/11_fit/clinical/{<endpoint>_<variable set>_sl.joblib, <endpoint>_age_sex.joblib, <endpoint>_conventional_full.joblib, fit_log.json}
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C
import config_core as V
from lib.core import combine as K
from lib.core.common import write_json
from lib.core.guard import assert_trainable

MORT = ("mortality_90d", "mortality_365d")
VARIANTS = {"clin_e": V.CLIN_E, "v1_six": C.FEATURES, "effect_v1": V.EFFECT_V1, "clin_e_alb": V.CLIN_E_ALB,
            "clin_e_strict": ["age", "sex_male", "AF_AFL", "Stroke", "COPD", "Cancer", "Na_strict", "BUN_strict", "Hb_strict", "Cr_strict",
                              "K_strict", "Cl_strict", "Glucose_strict", "WBC_strict", "PLT_strict"],
            "clin_e_prior": [c if c not in V.COMORBIDITIES else f"{c}_prior" for c in V.CLIN_E]}


def folds() -> dict:
    f = pd.read_csv(V.S08 / "folds.csv.gz")
    return dict(zip(f.subject_id, f.fold))


def training_table() -> pd.DataFrame:
    """Mortality training set: clinical variables of the admission containing the baseline ECG and the machine measurements of that ECG."""
    mc = pd.read_csv(V.S09 / "mortality_clinical.csv.gz")
    mm = pd.read_csv(V.S09 / "machine_mimic.csv.gz")
    base = pd.read_csv(C.S04 / "mortality_mimic.csv.gz", low_memory=False)
    d = base[base.split.eq("train")].merge(mc[mc.split.eq("train")].drop(columns=["split", "hadm_id", "ecg_study_id", "baseline_ecg_time"]).rename(
        columns={"Hb": "Hb_v2lab", "Cr": "Cr_v2lab", "Na": "Na_v2lab"}), on="subject_id", how="left", validate="one_to_one")
    d = d.merge(mm.rename(columns={"study_id": "ecg_study_id"}), on="ecg_study_id", how="left")
    d["Hb_strict"] = d.Hb_strict * 10.0  # MIMIC g/dL → g/L (same unit as Hb)
    assert_trainable("mortality", d.subject_id)
    d["fold"] = d.subject_id.map(folds())
    return d


def main() -> None:
    out = V.S11 / "clinical"
    out.mkdir(parents=True, exist_ok=True)
    d = training_table()
    log = {}
    for task in MORT:
        t = d[d[task].notna()].copy()
        for name, cols in VARIANTS.items():
            b = K.fit_super_learner_cv(t, cols, task, t.fold.to_numpy())
            joblib.dump(b, out / f"{task}_{name}_sl.joblib")
            log[f"{task}_{name}_weights"] = dict(zip(b["base_names"], np.round(b["weights"], 4).tolist()))
            print(task, name, "done", flush=True)
        joblib.dump(K.fit_age_sex(t, task), out / f"{task}_age_sex.joblib")
        joblib.dump(K.fit_conventional(t, ["age", "sex_male"] + V.CONV_ECG, task), out / f"{task}_conventional_full.joblib")
    write_json(out / "fit_log.json", log)


if __name__ == "__main__":
    main()
