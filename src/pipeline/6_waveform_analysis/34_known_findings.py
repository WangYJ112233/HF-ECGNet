#!/usr/bin/env python3
"""Step 34. HF-ECGNet-EF and known ECG findings: surrogate model and subgroups by machine interpretation (Figure 2D, Figure S6).

(a) Surrogate model: XGBoost (fixed parameters, no tuning) fitted to the ensemble logit in the MIMIC-IV validation set, with the same inputs as the
    conventional ECG model: age, sex, 7 conventional measurements and all machine diagnostic statement categories (hflib/statements.py);
    in the MIMIC-Inpatient test set (test) it reports R², the AUROC of the surrogate prediction for LVEF<50% (paired differences against
    HF-ECGNet-EF and the conventional ECG model) and TreeSHAP values (XGBoost's built-in pred_contribs).
(b) Subgroups by machine-interpreted findings (test): the positive subgroup of each of the 12 statement categories, QRS≥120 ms, heart rate≥100,
    "no major abnormality" and its complement; AUROC of HF-ECGNet-EF and of the conventional ECG model, and their paired difference
    (2,000 outcome-stratified bootstrap replicates, seed 20260806).
    "No major abnormality": no LBBB, RBBB, atrial fibrillation/flutter, left ventricular hypertrophy, infarction, low voltage or pacing,
    with QRS<120 ms and heart rate<100/min.
The HF-ECGNet-EF predictions for the validation set and test are read directly from steps 18 and 19 (CPU only); the predictions of the
conventional ECG model are conv_full written by step 25.
out: outputs/3_ef/34_known_findings/; figures/data/{surrogate_importance,surrogate_dependence,finding_subgroups,surrogate_summary}.csv (aggregates only).
Prints aggregates only; no identifiers are output; cells with fewer than 10 patients are not exported.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
import config_core as V  # noqa: E402
from lib.core.stats import auc, paired_delta, strat_indices  # noqa: E402
from hflib.cache import SupCache  # noqa: E402
from hflib.common import write_json  # noqa: E402
from hflib import labels as LAB  # noqa: E402
from hflib.lock import load_spec  # noqa: E402
from hflib import statements as ST  # noqa: E402

OUT = V3.V3 / "34_known_findings"
FIG = C.ROOT / "figures" / "data"
SEED, XGB_SEED = 20260806, 20261115
XGB_PARAMS = dict(n_estimators=500, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                  random_state=XGB_SEED, tree_method="hist", n_jobs=8)
FLAGS = {k: ST.CATEGORIES[k][:1] + ST.CATEGORIES[k][2:] for k in ST.SUBGROUP12}      # the 12 categories used for subgroups: (display name, regex)
MAJOR = ["lbbb", "rbbb", "af", "lvh", "infarct", "lowvolt", "paced"]
MEASURES = {"ecg_HR": "Heart rate", "ecg_PR": "PR interval", "ecg_QRS": "QRS duration", "ecg_QTc": "QTc (Bazett)",
            "ecg_p_axis": "P axis", "ecg_qrs_axis": "QRS axis", "ecg_t_axis": "T axis"}
FEATURES = {"age": "Age", "sex_male": "Male sex", **MEASURES, **{f"flag_{k}": v[0] for k, v in ST.CATEGORIES.items()}}   # same inputs as the conventional ECG model


def machine_reports(study_ids) -> pd.DataFrame:
    m = ST.read_reports(study_ids, extra=("rr_interval", "qrs_onset", "qrs_end"))
    out = ST.flags(m)
    # QRS and heart rate come from the raw fields; out-of-range values are missing, and missing counts as no abnormality
    out["qrs_raw"] = (m.qrs_end - m.qrs_onset).where(lambda s: s.between(40, 250)).to_numpy()
    out["hr_raw"] = (60000 / m.rr_interval).where(lambda s: s.between(20, 250)).to_numpy()
    return out


def table(split: str, cache: SupCache) -> pd.DataFrame:
    ids = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", usecols=["subject_id", "study_id", "ecg_path", "measurement_id", "admission_age", "gender", "split"])
    d = ids[ids.split.eq(split)].copy()
    d = d[cache.passes(d.ecg_path)].copy()
    d["row"] = cache.rows(d.ecg_path)
    d["age"], d["sex_male"] = pd.to_numeric(d.admission_age), d.gender.eq("M").astype(float)
    mm = pd.read_csv(V3.S16 / "clinical" / "machine_v3.csv.gz")
    d = d.merge(mm, on="study_id", how="left", validate="many_to_one")
    d = d.merge(machine_reports(d.study_id), on="study_id", how="left", validate="one_to_one")
    return d.reset_index(drop=True)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def r2(y, f) -> float:
    return float(1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2))


def auc_ci(y, p, idx) -> tuple[float, float, float]:
    d = np.array([auc(y[i], p[i]) for i in idx])
    return auc(y, p), float(np.quantile(d, .025)), float(np.quantile(d, .975))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = load_spec()
    cache = SupCache(spec["config"]["prep"])

    # ---- validation set: ensemble predictions saved by step 18
    val = table("validation", cache)
    val = val.merge(LAB.echo(["measurement_id", V3.LABEL]), on="measurement_id", how="left", validate="many_to_one")
    val = val[val[V3.LABEL].notna()].reset_index(drop=True)          # reports with an indeterminate primary endpoint are excluded (same as step 18)
    vp = pd.read_csv(V3.S18 / "validation_predictions.csv.gz", usecols=["subject_id", "label", "ecg_v3"])
    val = val.merge(vp, on="subject_id", how="inner", validate="one_to_one")
    yv = val[V3.LABEL].to_numpy().astype(int)
    val_auc = auc(yv, val.ecg_v3.to_numpy())
    ref = json.loads((V3.S18 / "validation_summary.json").read_text())
    if len(val) != ref["n"] or not (val.label.to_numpy().astype(int) == yv).all() or abs(val_auc - ref["auroc_raw"]) > 1e-6:
        raise RuntimeError(f"validation predictions differ from step 18: n={len(val)}, AUROC {val_auc:.4f} vs {ref['auroc_raw']:.4f}")

    # ---- test: step 19 predictions
    pred = pd.read_csv(V3.S19 / "predictions" / "lvef_test_index.csv.gz", usecols=["subject_id", "label", "ecg_v3", "conv_full"])
    test = table("test", cache).merge(pred, on="subject_id", how="inner", validate="one_to_one")
    if len(test) != len(pred):
        raise RuntimeError("test table does not match step 19 predictions")
    y = test.label.to_numpy().astype(int)

    # ---- (a) surrogate model
    cols = list(FEATURES)
    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(val[cols], logit(val.ecg_v3))
    f_val, f_test = model.predict(val[cols]), model.predict(test[cols])
    target = logit(test.ecg_v3)
    idx = strat_indices(y, V3.BOOT_REPS, SEED)
    a_v3, a_sur, a_conv = auc_ci(y, test.ecg_v3.to_numpy(), idx), auc_ci(y, f_test, idx), auc_ci(y, test.conv_full.to_numpy(), idx)
    d_sur = paired_delta(y, test.ecg_v3.to_numpy(), f_test, idx)
    d_conv = paired_delta(y, f_test, test.conv_full.to_numpy(), idx)
    surrogate = {"n_validation": len(val), "validation_auroc_check": val_auc, "r2_validation_in_sample": r2(logit(val.ecg_v3), f_val),
                 "r2_test": r2(target, f_test), "pearson_test": float(np.corrcoef(target, f_test)[0, 1]),
                 "auroc_v3": a_v3, "auroc_surrogate": a_sur, "auroc_conventional": a_conv,
                 "delta_v3_minus_surrogate": {k: v for k, v in d_sur.items() if k != "draws"},
                 "delta_surrogate_minus_conventional": {k: v for k, v in d_conv.items() if k != "draws"},
                 "n_test": len(test), "events_test": int(y.sum()), "xgb_params": XGB_PARAMS, "xgboost_version": xgb.__version__}
    contrib = model.get_booster().predict(xgb.DMatrix(test[cols]), pred_contribs=True)       # [N, F+1], the last column is the constant term
    shap_ = contrib[:, :-1]
    surrogate["treeshap_additivity_max_error"] = float(np.abs(contrib.sum(axis=1) - f_test).max())
    imp = pd.DataFrame({"feature": cols, "label": [FEATURES[c] for c in cols], "mean_abs_shap": np.abs(shap_).mean(axis=0),
                        "mean_shap": shap_.mean(axis=0), "kind": ["flag" if c.startswith("flag_") else "continuous" for c in cols]})
    imp["share"] = imp.mean_abs_shap / imp.mean_abs_shap.sum()
    imp = imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    dep = []
    for j, c in enumerate(cols):
        x = test[c].to_numpy(float)
        if c.startswith("flag_") or c == "sex_male":
            for val_ in (0, 1):
                sel = x == val_
                if sel.sum() >= 10:
                    dep.append({"feature": c, "label": FEATURES[c], "bin": int(val_), "x_mid": float(val_), "n": int(sel.sum()),
                                "mean_shap": float(shap_[sel, j].mean()), "q25": float(np.quantile(shap_[sel, j], .25)), "q75": float(np.quantile(shap_[sel, j], .75))})
        else:
            ok = np.isfinite(x)
            if ok.sum() >= 10:
                dep.append({"feature": c, "label": FEATURES[c], "bin": -1, "x_mid": np.nan, "n": int((~ok).sum()) if (~ok).sum() >= 10 else np.nan,
                            "mean_shap": float(shap_[~ok, j].mean()) if (~ok).sum() >= 10 else np.nan, "q25": np.nan, "q75": np.nan})
                edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, 11)))
                b = np.clip(np.searchsorted(edges, x[ok], side="right") - 1, 0, len(edges) - 2)
                for k in range(len(edges) - 1):
                    sel = b == k
                    if sel.sum() >= 10:
                        s = shap_[ok, j][sel]
                        dep.append({"feature": c, "label": FEATURES[c], "bin": k, "x_mid": float(np.median(x[ok][sel])), "n": int(sel.sum()),
                                    "mean_shap": float(s.mean()), "q25": float(np.quantile(s, .25)), "q75": float(np.quantile(s, .75))})
    dep = pd.DataFrame(dep)
    dep = dep[dep.n.notna()]

    # ---- (b) subgroups by machine-interpreted findings
    qrs, hr = test.qrs_raw, test.hr_raw
    major = test[[f"flag_{k}" for k in MAJOR]].astype(bool).any(axis=1) | qrs.ge(120).fillna(False) | hr.ge(100).fillna(False)
    groups = [(f"flag_{k}", v[0], test[f"flag_{k}"].astype(bool)) for k, v in FLAGS.items()]
    groups += [("qrs120", "QRS >=120 ms", qrs.ge(120).fillna(False)), ("hr100", "Heart rate >=100/min", hr.ge(100).fillna(False)),
               ("no_major", "No major abnormality", ~major), ("any_major", "Any major abnormality", major), ("all", "All", pd.Series(True, index=test.index))]
    sub = []
    for key, lab, mask in groups:
        m = mask.to_numpy()
        n, e = int(m.sum()), int(y[m].sum())
        row = {"group": key, "label": lab, "n": n if n >= 10 else np.nan, "events": e if e >= 10 else np.nan}
        if e >= 10 and n - e >= 10:
            yi, a, b = y[m], test.ecg_v3.to_numpy()[m], test.conv_full.to_numpy()[m]
            ii = strat_indices(yi, V3.BOOT_REPS, SEED)
            row.update(zip(["auroc_v3", "v3_ci_low", "v3_ci_high"], auc_ci(yi, a, ii)))
            row.update(zip(["auroc_conv", "conv_ci_low", "conv_ci_high"], auc_ci(yi, b, ii)))
            dd = paired_delta(yi, a, b, ii)
            row.update({"delta": dd["delta"], "delta_ci_low": dd["ci_low"], "delta_ci_high": dd["ci_high"]})
        sub.append(row)
    sub = pd.DataFrame(sub)
    peek = {"no_major_n": int((~major).sum()), "no_major_events": int(y[(~major).to_numpy()].sum())}
    if peek["no_major_n"] != 264:                                   # regression check of the subgroup definition
        raise RuntimeError(f"'no major abnormality' no longer has 264 ECGs: {peek}")

    imp.to_csv(OUT / "surrogate_importance.csv", index=False)
    dep.to_csv(OUT / "surrogate_dependence.csv", index=False)
    sub.to_csv(OUT / "finding_subgroups.csv", index=False)
    write_json(OUT / "summary.json", {"surrogate": surrogate, "no_major_check": peek})
    ssum = pd.DataFrame([{"n_test": len(test), "events_test": int(y.sum()), "r2_test": surrogate["r2_test"], "pearson_test": surrogate["pearson_test"],
                          "auroc_v3": a_v3[0], "auroc_surrogate": a_sur[0], "surrogate_ci_low": a_sur[1], "surrogate_ci_high": a_sur[2],
                          "auroc_conventional": a_conv[0], "delta_v3_minus_surrogate": d_sur["delta"], "delta_ci_low": d_sur["ci_low"],
                          "delta_ci_high": d_sur["ci_high"]}])
    ssum.to_csv(OUT / "surrogate_summary.csv", index=False)
    for name, df in (("surrogate_importance.csv", imp), ("surrogate_dependence.csv", dep), ("finding_subgroups.csv", sub), ("surrogate_summary.csv", ssum)):
        df.to_csv(FIG / name, index=False)
    print(json.dumps(surrogate, indent=1, default=float))
    print(imp[["label", "mean_abs_shap", "share", "mean_shap"]].round(3).to_string(index=False))
    print(sub.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
