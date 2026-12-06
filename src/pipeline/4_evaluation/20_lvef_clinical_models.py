#!/usr/bin/env python3
"""Step 20. LVEF clinical model with 6 variables (step 25 uses it to write the clinical6 column of the prediction tables).

Variables as in README 2.4: age, sex, Hb, Cr, Na, AF/AFL (first blood tests during the index admission; comorbidities from the ICD codes of the
index admission).
Learner: lib.core.combine.fit_super_learner_cv (6 candidate learners; combination weights from the 5-fold out-of-fold predictions),
fitted in the HF-ECGNet-EF training set (heart-failure index pairs of the training-set patients, 1 row per patient, with the same 5 folds).
Evaluation: MIMIC-Inpatient test set (heart-failure index pairs; the same ECGs as the step 19 predictions).
Reported: AUROC and AUPRC (95% CI) and the paired difference HF-ECGNet-EF − clinical model (2,000 outcome-stratified bootstrap resamples, same
seed as step 26).
The ECGs of the MIMIC-Return-visit test set are not within the index admission, so the laboratory values of the index admission do not correspond
to the time of the ECG and the set is not evaluated; EchoNext has no laboratory values and is not evaluated.
out: outputs/3_ef/20_lvef_clinical/ (step 25 reads the model from it, as a robustness analysis of the composition of the clinical model; the
     figure data for the paper are written by step 25).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
from lib.core import combine as K  # noqa: E402
from lib.core.stats import auc, auprc, paired_delta, strat_indices  # noqa: E402
from hflib.common import write_json  # noqa: E402

OUT = V3.V3 / "20_lvef_clinical"
FIG = C.ROOT / "figures" / "data"
S04 = C.step_path("04_build_cohorts")


def _module(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def mimic_features() -> pd.DataFrame:
    s05 = _module(S04, "s04")
    hf = pd.read_csv(C.S01 / "mimic_hf_clinical.csv.gz", low_memory=False)
    if not hf.subject_id.is_unique:
        raise RuntimeError("mimic_hf_clinical is not one row per patient")
    return s05.mimic_features(hf)[C.FEATURES].assign(subject_id=hf.subject_id.to_numpy(), hadm_id=hf.hadm_id.to_numpy())


def ci(y, p, idx, f):
    v = np.array([f(y[i], p[i]) for i in idx])
    return [float(x) for x in np.quantile(v, [.025, .975])]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    feats = mimic_features()
    tr = pd.read_csv(V3.S13 / "oof_rows.csv.gz").merge(feats, on="subject_id", how="left", validate="one_to_one")
    test_ids = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz")
    test_ids = test_ids[test_ids.split.eq("test")][["subject_id", "hadm_id"]]
    if set(tr.subject_id) & set(test_ids.subject_id):
        raise RuntimeError("training and test patients overlap")
    bundle = K.fit_super_learner_cv(tr, C.FEATURES, V3.LABEL, tr.fold.to_numpy())
    joblib.dump(bundle, OUT / "lvef_clinical_sl.joblib")
    summary = {"train_patients": len(tr), "train_events": int(tr[V3.LABEL].sum()),
               "train_missing": tr[C.FEATURES].isna().mean().round(4).to_dict(),
               "sl_weights": dict(zip(bundle["base_names"], np.round(bundle["weights"], 4).tolist())),
               "train_oof_auroc": auc(tr[V3.LABEL].to_numpy(int), bundle["oof"])}

    # MIMIC-Inpatient test set: the index pairs of step 19 (the same ECGs as HF-ECGNet-EF); clinical variables come from the same index admission
    t = pd.read_csv(V3.S19 / "predictions" / "lvef_test_index.csv.gz")
    t = t[t.label.notna()].reset_index(drop=True)
    t = t.merge(test_ids, on="subject_id", how="left", validate="one_to_one")
    t = t.merge(feats.drop(columns=["age", "sex_male"]), on="subject_id", how="left", validate="one_to_one", suffixes=("", "_f"))
    if not (t.hadm_id == t.hadm_id_f).all():
        raise RuntimeError("test ECG admission differs from the clinical-feature admission")
    t["clinical"] = K.sl_predict(bundle, t)
    summary["mimic_test_missing"] = t[C.FEATURES].isna().mean().round(4).to_dict()

    rows = []
    for name, d, ecg in (("MIMIC-IV test", t, "ecg_v3"),):
        y = d.label.astype(int).to_numpy()
        idx = strat_indices(y, V3.BOOT_REPS, V3.BOOT_SEED)
        for model, col in (("HF-ECGNet-EF", ecg), ("Clinical (6 variables)", "clinical"), ("Age + sex", "age_sex")):
            p = d[col].to_numpy(float)
            a_lo, a_hi = ci(y, p, idx, auc)
            r_lo, r_hi = ci(y, p, idx, auprc)
            rows.append({"set": name, "model": model, "kind": "auroc", "n": len(y), "events": int(y.sum()),
                         "auroc": auc(y, p), "auroc_ci_low": a_lo, "auroc_ci_high": a_hi,
                         "auprc": auprc(y, p), "auprc_ci_low": r_lo, "auprc_ci_high": r_hi})
        for a, b, la in ((ecg, "clinical", "HF-ECGNet-EF - Clinical (6 variables)"), ("clinical", "age_sex", "Clinical (6 variables) - Age + sex")):
            dd = paired_delta(y, d[a].to_numpy(float), d[b].to_numpy(float), idx)
            rows.append({"set": name, "model": la, "kind": "delta", "n": len(y), "events": int(y.sum()),
                         "delta": dd["delta"], "delta_ci_low": dd["ci_low"], "delta_ci_high": dd["ci_high"], "p_boot": dd["p_boot"]})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "lvef_clinical.csv", index=False)
    write_json(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    pd.set_option("display.width", 200)
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
