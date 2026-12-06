#!/usr/bin/env python3
"""Step 25. Comparator models: conventional ECG model, clinical model and their combinations with the ECG (Figure 2B, Figure S7A).

(a) Conventional ECG model (same definition for LVEF and death, fitted for each endpoint): age, sex, the 7 machine measurements on the report
    and all categories of machine diagnostic statements (hflib/statements.py, grouped by the categories of the AHA/ACCF/HRS diagnostic statement
    list). Logistic regression; restricted cubic splines with 3 knots for continuous variables, sin/cos for the axes.
    LVEF: ±24-hour training pool, weighted by 1/number of ECGs per patient; death: baseline ECGs of the mortality training set.
    Written to the conv_full column of the prediction tables. The model with age, sex and the 7 measurements only (conv_meas) is fitted in
    steps 16 and 11 and has already been written to the prediction tables by steps 19 and 22.
    EchoNext has no diagnostic statements or axes and uses conv_reduced (age, sex, 4 measurements; step 19).
(b) LVEF clinical model: the variables screened in step 24 + Super Learner (same learners and folds as the mortality clinical model), fitted on
    the selection rows of the training set; logistic recalibration in the validation set; the clinical + ECG model is a logistic stacking in the
    validation set (logits of HF-ECGNet-EF and the clinical model).
    Evaluation: MIMIC-Inpatient test set (test). Columns added to the step 19 prediction table: clinical, clinical_recal, clin_ecg and
    clinical6 (age, sex, Hb, creatinine, sodium, AF/AFL).
(c) Robustness of the composition of the mortality clinical model: EFFECT-HF variables + the variables screened for each endpoint in step 24,
    Super Learner; stacked with HF-ECGNet-Mort in the validation set;
    Evaluation: test, ed_fresh.
Statistics: 2,000 outcome-stratified bootstrap resamples (same seed as the main analysis).
The training tables must not contain validation or test patients (asserted); EchoNext is used for evaluation only.
out: outputs/3_ef/25_comparators/; comparator columns are added to outputs/3_ef/19_predictions/predictions/lvef_{test_index,test_hf_followup}.csv.gz and
     outputs/2_core/22_mortality_evaluation/predictions/mortality_*_{test,ed_fresh}.csv.gz;
     figures/data/{lvef_clinical,mortality_screened_clinical,conventional_ecg_coefficients}.csv (summary statistics only)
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
import config_core as V  # noqa: E402
from lib.core import combine as K  # noqa: E402
from lib.core import guard as G  # noqa: E402
from lib.core import sets as S  # noqa: E402
from lib.core.stats import auc, auprc, paired_delta, strat_indices  # noqa: E402
from hflib import statements as ST  # noqa: E402
from hflib.common import assert_trainable, write_json  # noqa: E402

OUT = V3.V3 / "25_comparators"
S23, S24 = V3.V3 / "23_clinical_candidates", V3.V3 / "24_clinical_screening"
FIG = C.ROOT / "figures" / "data"
PRED3, PRED2 = V3.S19 / "predictions", V.S22 / "predictions"
MORT = ("mortality_365d", "mortality_90d")
FLAGS = [f"flag_{k}" for k in ST.CATEGORIES]
CONV = ["age", "sex_male"] + list(V.CONV_ECG) + FLAGS
CONV_MEAS = ["age", "sex_male"] + list(V.CONV_ECG)


class NoCache:
    def rows(self, paths):
        return np.full(len(paths), -1, dtype=np.int64)

    def passes(self, paths):
        return np.ones(len(paths), dtype=bool)


def save(d: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name.replace(".csv.gz", ".partial.csv.gz"))
    d.to_csv(tmp, index=False, compression="gzip")
    tmp.rename(path)


def ci(y, p, idx, f):
    v = np.array([f(y[i], p[i]) for i in idx])
    return [float(x) for x in np.quantile(v, [.025, .975])]


def evaluate(task, s, d, models, contrasts, label="label") -> list:
    d = d[d[label].notna()]
    y = d[label].astype(int).to_numpy()
    idx = strat_indices(y, V3.BOOT_REPS, V3.BOOT_SEED)
    rows = []
    for m in models:
        p = d[m].to_numpy(float)
        a, r = ci(y, p, idx, auc), ci(y, p, idx, auprc)
        rows.append({"task": task, "set": s, "kind": "auroc", "model": m, "n": len(y), "events": int(y.sum()), "auroc": auc(y, p),
                     "auroc_ci_low": a[0], "auroc_ci_high": a[1], "auprc": auprc(y, p), "auprc_ci_low": r[0], "auprc_ci_high": r[1]})
    for a, b in contrasts:
        dd = paired_delta(y, d[a].to_numpy(float), d[b].to_numpy(float), idx)
        rows.append({"task": task, "set": s, "kind": "delta", "model": f"{a} - {b}", "n": len(y), "events": int(y.sum()),
                     "delta": dd["delta"], "delta_ci_low": dd["ci_low"], "delta_ci_high": dd["ci_high"], "p_boot": dd["p_boot"]})
    return rows


# ---------------------------------------------------------------- (a) conventional ECG model
def statement_flags(study_ids) -> pd.DataFrame:
    path = OUT / "statement_flags.csv.gz"
    ids = set(map(int, study_ids))
    if path.exists():
        f = pd.read_csv(path)
        if ids <= set(f.study_id) and list(f.columns) == ["study_id"] + FLAGS:
            return f
    f = ST.flags(ST.read_reports(ids))
    f.to_csv(path, index=False, compression="gzip")
    return f


def coefficient_rows(model, endpoint: str) -> list:
    """Standardized logistic coefficients (one or two rows per input: linear and nonlinear spline terms, sin and cos of the axes)."""
    prep, coef = model.named_steps["prep"], model.named_steps["lr"].coef_[0]
    names = []
    for c in prep.columns:
        if c in prep.AXES:
            names += [f"{c} (sin)", f"{c} (cos)"]
        elif c in prep.BINARY or c.startswith(prep.FLAG):
            names.append(c)
        else:
            names += [f"{c} (linear)", f"{c} (spline)"]
    return [{"endpoint": endpoint, "term": n, "coefficient": float(b)} for n, b in zip(names, coef)]


def conventional_lvef(summary: dict) -> list:
    pool = pd.read_csv(V3.S13 / "pool_24h.csv.gz", usecols=["subject_id", "study_id", V3.LABEL, "age_at_ecg", "gender"])
    ev = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", usecols=["subject_id", "study_id", "split"])
    fu = pd.read_csv(V3.S13 / "hf_followup_eval_ids.csv.gz", usecols=["subject_id", "study_id", "split"])
    assert_trainable(pool.subject_id.unique(), "conventional ECG pool")
    mm = pd.read_csv(V3.S16 / "clinical" / "machine_v3.csv.gz")
    fl = statement_flags(set(pool.study_id) | set(ev.study_id) | set(fu.study_id))
    pool = pool.merge(mm, on="study_id", how="left").merge(fl, on="study_id", how="left", validate="many_to_one").rename(columns={"age_at_ecg": "age"})
    if pool[FLAGS].isna().any().any():
        raise RuntimeError("a pool ECG has no machine statements row")
    pool["sex_male"] = pool.gender.eq("M").astype(float)
    w = 1.0 / pool.groupby("subject_id").subject_id.transform("size").to_numpy()
    model = K.fit_conventional(pool, CONV, V3.LABEL, w)
    joblib.dump(model, OUT / "lvef_conventional.joblib")
    summary["conventional_lvef"] = {"pool_ecgs": len(pool), "pool_patients": int(pool.subject_id.nunique()), "inputs": len(CONV), "statement_categories": len(FLAGS),
                                    "statement_prevalence": {k: round(float(pool[k].mean()), 4) for k in FLAGS}}
    for name, ids in (("lvef_test_index", ev[ev.split.eq("test")]), ("lvef_test_hf_followup", fu[fu.split.eq("test")])):
        t = pd.read_csv(PRED3 / f"{name}.csv.gz")
        x = t[["subject_id", "age", "sex_male"]].merge(ids[["subject_id", "study_id"]], on="subject_id", how="left", validate="one_to_one")
        x = x.merge(mm, on="study_id", how="left").merge(fl, on="study_id", how="left")
        if x.study_id.isna().any() or x[FLAGS].isna().any().any():
            raise RuntimeError(f"{name}: an evaluation ECG has no machine statements row")
        t["conv_full"] = model.predict_proba(x[CONV])[:, 1]
        save(t, PRED3 / f"{name}.csv.gz")
    return coefficient_rows(model, "LVEF <50%")


def conventional_mortality(summary: dict) -> list:
    cache, coefs = NoCache(), []
    tabs = {(t, s): (S.mortality_mimic(s, t, cache) if s != "ed_fresh" else S.ed_fresh(t, cache)) for t in MORT for s in ("train", "test", "ed_fresh")}
    fl = statement_flags(set(pd.read_csv(V.S09 / "mortality_clinical.csv.gz", usecols=["ecg_study_id"]).ecg_study_id.astype("int64"))
                         | set(statement_flags_ids()))
    for t in MORT:
        tr = tabs[(t, "train")].merge(fl.rename(columns={"study_id": "ecg_study_id"}), on="ecg_study_id", how="left")
        G.assert_trainable("mortality", tr.subject_id, "conventional ECG mortality training rows")
        tr[FLAGS] = tr[FLAGS].fillna(0.0)                     # ECGs without a machine report row: missing measurements are imputed with the median, statements are set to absent
        model = K.fit_conventional(tr, CONV, t)
        joblib.dump(model, OUT / f"{t}_conventional.joblib")
        summary[f"conventional_{t}"] = {"train_patients": len(tr), "train_events": int(tr[t].sum()), "without_report_row": int(tr.ecg_HR.isna().sum())}
        coefs += coefficient_rows(model, {"mortality_365d": "365-day death", "mortality_90d": "90-day death"}[t])
        for s in ("test", "ed_fresh"):
            p = pd.read_csv(PRED2 / f"{t}_{s}.csv.gz", low_memory=False)
            x = p[["subject_id"]].merge(tabs[(t, s)][["subject_id", "ecg_study_id"] + CONV_MEAS], on="subject_id", how="left", validate="one_to_one")
            x = x.merge(fl.rename(columns={"study_id": "ecg_study_id"}), on="ecg_study_id", how="left")
            x[FLAGS] = x[FLAGS].fillna(0.0)
            if x.age.isna().any():
                raise RuntimeError(f"{t}_{s}: prediction rows and the feature table differ")
            p["conv_full"] = model.predict_proba(x[CONV])[:, 1]
            save(p, PRED2 / f"{t}_{s}.csv.gz")
    return coefs


def statement_flags_ids() -> set:
    f = OUT / "statement_flags.csv.gz"
    return set(pd.read_csv(f, usecols=["study_id"]).study_id) if f.exists() else set()


# ---------------------------------------------------------------- (b) LVEF clinical model
def lvef_clinical(summary: dict) -> list:
    sel = json.loads((S24 / "selected.json").read_text())["lvef"]["model"]
    cand = pd.read_csv(S23 / "mimic_candidates.csv.gz")
    tr = pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["subject_id", V3.LABEL, "fold"]).merge(cand, on="subject_id", how="left", validate="one_to_one")
    assert_trainable(tr.subject_id, "LVEF clinical training rows")
    ids = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", usecols=["subject_id", "hadm_id", "split"])
    if set(tr.subject_id) & set(ids[ids.split.isin(["validation", "test"])].subject_id):
        raise RuntimeError("LVEF clinical training rows contain validation or test patients")
    bundle = K.fit_super_learner_cv(tr, sel, V3.LABEL, tr.fold.to_numpy())
    joblib.dump(bundle, OUT / "lvef_clinical_sl.joblib")
    six = joblib.load(V3.V3 / "20_lvef_clinical" / "lvef_clinical_sl.joblib")
    s05 = S.v1_features()                                                     # age, sex, Hb (g/L), creatinine, sodium, atrial fibrillation/flutter
    # validation set: recalibration and stacking
    v = pd.read_csv(V3.S18 / "validation_predictions.csv.gz").merge(ids[ids.split.eq("validation")][["subject_id", "hadm_id"]], on="subject_id", how="left", validate="one_to_one")
    v = v.merge(cand, on="subject_id", how="left", validate="one_to_one", suffixes=("", "_c"))
    if not (v.hadm_id == v.hadm_id_c).all():
        raise RuntimeError("validation ECG admission differs from the clinical-variable admission")
    v["clinical"] = K.sl_predict(bundle, v)
    recal = K.fit_logistic([K.lg(v.clinical)], v.label)
    stack = K.fit_logistic([K.lg(v.ecg_v3), K.lg(v.clinical)], v.label)
    summary["lvef_clinical"] = {"variables": sel, "train_patients": len(tr), "train_events": int(tr[V3.LABEL].sum()),
                                "train_missing": tr[sel].isna().mean().round(4).to_dict(),
                                "sl_weights": dict(zip(bundle["base_names"], np.round(bundle["weights"], 4).tolist())),
                                "train_oof_auroc": auc(tr[V3.LABEL].to_numpy(int), bundle["oof"]),
                                "validation_n": len(v), "validation_auroc": auc(v.label, v.clinical), "recalibration": recal, "stack": stack}
    # MIMIC-Inpatient test set
    t = pd.read_csv(PRED3 / "lvef_test_index.csv.gz")
    x = t[["subject_id"]].merge(ids[ids.split.eq("test")][["subject_id", "hadm_id"]], on="subject_id", how="left", validate="one_to_one")
    x = x.merge(cand, on="subject_id", how="left", validate="one_to_one", suffixes=("", "_c")).merge(s05, on="subject_id", how="left", suffixes=("", "_six"))
    if not (x.hadm_id == x.hadm_id_c).all():
        raise RuntimeError("test ECG admission differs from the clinical-variable admission")
    t["clinical"] = K.sl_predict(bundle, x)
    t["clinical_recal"] = K.apply_logistic(recal, [K.lg(t.clinical)])
    t["clin_ecg"] = K.apply_logistic(stack, [K.lg(t.ecg_v3), K.lg(t.clinical)])
    t["clinical6"] = K.sl_predict(six, pd.DataFrame({c: x[f"{c}_six"] for c in C.FEATURES}))
    save(t, PRED3 / "lvef_test_index.csv.gz")
    summary["lvef_clinical"]["mimic_test_missing"] = x[sel].isna().mean().round(4).to_dict()
    d = t.assign(ecg=t.ecg_v3)
    rows = evaluate("lvef", "test", d, ["ecg", "clinical", "clin_ecg", "clinical6", "age_sex"],
                    [("ecg", "clinical"), ("clin_ecg", "ecg"), ("clinical", "age_sex"), ("clinical", "clinical6"), ("ecg", "clinical6")])
    summary["lvef_clinical"]["calibration_test"] = K.calibration(d.label.astype(int).to_numpy(), d.clinical_recal.to_numpy(float))
    return rows


# ---------------------------------------------------------------- (c) mortality clinical model: robustness of its composition
def mortality_screened(summary: dict) -> list:
    selected = json.loads((S24 / "selected.json").read_text())
    cand = pd.read_csv(S23 / "mimic_candidates.csv.gz").drop(columns=["hadm_id"])
    names = [c for c in cand.columns if c != "subject_id"]
    folds = pd.read_csv(V.S08 / "folds.csv.gz")
    fm = dict(zip(folds.subject_id, folds.fold))
    cache, rows = NoCache(), []

    def features(base: pd.DataFrame, key: str, table: pd.DataFrame) -> pd.DataFrame:
        return base.drop(columns=[c for c in names if c in base.columns]).merge(table, on=key, how="left", validate="one_to_one")

    for t in MORT:
        sel = selected[t]["model"]
        tr = features(S.mortality_mimic("train", t, cache), "subject_id", cand)
        G.assert_trainable("mortality", tr.subject_id, "screened mortality clinical training rows")
        tr["fold"] = tr.subject_id.map(fm)
        bundle = K.fit_super_learner_cv(tr, sel, t, tr.fold.to_numpy())
        joblib.dump(bundle, OUT / f"{t}_clinical_screened_sl.joblib")
        val = pd.read_csv(V.S22 / f"validation_{t}.csv.gz", usecols=["subject_id", "label", "ecg_v2"])
        v = features(S.mortality_mimic("validation", t, cache).drop(columns=["label"]), "subject_id", cand).merge(val, on="subject_id", how="inner", validate="one_to_one")
        v["clin_s"] = K.sl_predict(bundle, v)
        stack = K.fit_logistic([K.lg(v.ecg_v2), K.lg(v.clin_s)], v.label)
        summary[f"screened_{t}"] = {"variables": sel, "train_patients": len(tr), "train_events": int(tr[t].sum()),
                                    "sl_weights": dict(zip(bundle["base_names"], np.round(bundle["weights"], 4).tolist())),
                                    "train_oof_auroc": auc(tr[t].to_numpy(int), bundle["oof"]), "validation_auroc": auc(v.label, v.clin_s), "stack": stack}
        for s in ("test", "ed_fresh"):
            p = pd.read_csv(PRED2 / f"{t}_{s}.csv.gz", low_memory=False)
            d = p[["subject_id", "label", "ecg_v2", "clin_clin_e", "fusion_v2"]].merge(cand, on="subject_id", how="left", validate="one_to_one")
            d["clin_s"] = K.sl_predict(bundle, d)
            d["fusion_s"] = K.apply_logistic(stack, [K.lg(d.ecg_v2), K.lg(d.clin_s)])
            rows += evaluate(t, s, d, ["clin_s", "fusion_s", "clin_clin_e", "fusion_v2"], [("fusion_s", "clin_s"), ("clin_s", "clin_clin_e"), ("fusion_v2", "clin_clin_e")])
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    coefs = conventional_lvef(summary) + conventional_mortality(summary)
    pd.DataFrame(coefs).to_csv(FIG / "conventional_ecg_coefficients.csv", index=False)
    lv = pd.DataFrame(lvef_clinical(summary))
    lv.to_csv(OUT / "lvef_clinical.csv", index=False)
    lv.to_csv(FIG / "lvef_clinical.csv", index=False)
    ms = pd.DataFrame(mortality_screened(summary))
    ms.to_csv(OUT / "mortality_screened_clinical.csv", index=False)
    ms.to_csv(FIG / "mortality_screened_clinical.csv", index=False)
    write_json(OUT / "summary.json", summary)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    print(lv.round(3).to_string())
    print(ms.round(3).to_string())
    print(json.dumps({k: v for k, v in summary.items() if k.startswith(("lvef_clinical", "screened"))}, indent=1, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main()
