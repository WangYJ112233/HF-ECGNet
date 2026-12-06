#!/usr/bin/env python3
"""Step 36. Comparisons in patients with an NT-proBNP measurement (Figure S5).

NT-proBNP: in MIMIC-IV, blood NT-proBNP (d_labitems 50963; label and blood specimen checked), first value during the index admission; MIMIC has no BNP.
           The model input is the natural logarithm; in the validation and evaluation sets, values outside the range of the
           training set are clipped to the limits of that range.
Death (90 days, 365 days): two clinical Super Learners are refitted in the patients of the mortality training set with NT-proBNP (same learners and
      folds as the main analysis):
      the 15 variables of the clinical model (config_core.CLIN_E); the 15 variables + log NT-proBNP. Clinical + NT-proBNP + ECG model: the logits of
      HF-ECGNet-Mort and of the latter are stacked in the validation set (patients with NT-proBNP), as in the main analysis.
      Evaluation: MIMIC-Inpatient and MIMIC-ED test sets.
LVEF<50%: log NT-proBNP alone (logistic); HF-ECGNet-EF alone (the ensemble of the main analysis); the two combined (logistic: logit of HF-ECGNet-EF
      + log NT-proBNP).
      The two logistic models are fitted on the heart-failure index pairs with NT-proBNP in the HF-ECGNet-EF training set, with out-of-fold
      predictions for HF-ECGNet-EF (average of the fold models of the two seeds of the final configuration).
      The combined model is recalibrated (logistic) in the validation set (patients with NT-proBNP). Evaluation: MIMIC-Inpatient test set;
      LVEF≤40% is a secondary cut-off.
      The ECGs of the MIMIC-Return-visit test set are not within the index admission and the set is not evaluated. EchoNext has no laboratory values.
      NT-proBNP + conventional ECG model: all inputs of the conventional ECG model (age, sex, 7 machine measurements, with splines and sin/cos as
      in step 25; 30 categories of machine diagnostic statements) plus log NT-proBNP (linear term, clipped as above), logistic; fitted on the same
      training rows (heart-failure index pairs with NT-proBNP) and, like the conventional ECG model, not recalibrated.
      Evaluated in the MIMIC-Inpatient test set; the ROC curve points are also written (figures/data/ntprobnp_roc.csv).
Statistics: 2,000 outcome-stratified bootstrap resamples per set (same seed as the main analysis); 95% CIs of AUROC, AUPRC and the paired differences.
out: outputs/3_ef/36_ntprobnp/ (intermediate tables with IDs stay on the local machine); figures/data/ntprobnp.csv, ntprobnp_counts.csv (aggregates only)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
import config_core as V  # noqa: E402
from lib.rawio import mimic_clinical, mimic_clinical_chunks  # noqa: E402
from lib.core import combine as K  # noqa: E402
from lib.core import sets as S  # noqa: E402
from lib.core.stats import auc, auprc, paired_delta, strat_indices  # noqa: E402
from hflib import select as SEL  # noqa: E402
from hflib import statements as ST  # noqa: E402
from hflib.common import suppress, write_json  # noqa: E402

OUT = V3.V3 / "36_ntprobnp"
FIG = C.ROOT / "figures" / "data"
ITEM = 50963
MORT = ("mortality_90d", "mortality_365d")
MORT_PRED = V.S22 / "predictions"


class NoCache:
    """The table builders in sets.py only need row numbers and QC; here the rows are taken from the main-analysis prediction tables, without reading waveforms."""

    def rows(self, paths):
        return np.full(len(paths), -1, dtype=np.int64)

    def passes(self, paths):
        return np.ones(len(paths), dtype=bool)


# ---------------------------------------------------------------- NT-proBNP
def mimic_ntprobnp() -> pd.DataFrame:
    path = OUT / "ntprobnp_mimic.csv.gz"
    if path.exists():
        return pd.read_csv(path)
    items = mimic_clinical("hosp/d_labitems.csv.gz")
    it = items[items.itemid.eq(ITEM)]
    if len(it) != 1 or it.fluid.iloc[0] != "Blood" or "ntprobnp" not in it.label.iloc[0].lower().replace("-", "").replace(" ", ""):
        raise RuntimeError("itemid 50963 is not blood NT-proBNP")
    hf = pd.read_csv(C.S01 / "mimic_hf_clinical.csv.gz", usecols=["subject_id", "hadm_id"])
    hadm = set(hf.hadm_id.astype("int64"))
    pieces = []
    for chunk in mimic_clinical_chunks("hosp/labevents.csv.gz", 2_000_000, usecols=["subject_id", "hadm_id", "itemid", "charttime", "valuenum"],
                                       low_memory=False):
        chunk = chunk[chunk.itemid.eq(ITEM) & chunk.hadm_id.isin(hadm)].dropna(subset=["valuenum"])
        if len(chunk):
            pieces.append(chunk)
    lab = pd.concat(pieces, ignore_index=True)
    lab = lab[lab.valuenum > 0]
    lab["charttime"] = pd.to_datetime(lab.charttime)
    lab["hadm_id"] = lab.hadm_id.astype("int64")
    first = lab.sort_values(["hadm_id", "charttime", "valuenum"]).groupby("hadm_id", as_index=False).first()
    out = hf.merge(first[["hadm_id", "valuenum"]], on="hadm_id", how="inner").rename(columns={"valuenum": "ntprobnp"})[["subject_id", "ntprobnp"]]
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, compression="gzip")
    return out


def add_log(d: pd.DataFrame, rng: tuple | None = None) -> pd.DataFrame:
    d = d[d.ntprobnp.notna()].copy()
    v = d.ntprobnp.to_numpy(float)
    if rng is not None:
        v = np.clip(v, *rng)
    d["log_ntprobnp"] = np.log(v)
    return d.reset_index(drop=True)


# ---------------------------------------------------------------- statistics
def ci(y, p, idx, f):
    v = np.array([f(y[i], p[i]) for i in idx])
    return [float(x) for x in np.quantile(v, [.025, .975])]


def evaluate(task, s, d, models, contrasts, label="label"):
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


# ---------------------------------------------------------------- mortality
def mortality(nt: pd.DataFrame, summary: dict) -> list:
    cache = NoCache()
    folds = pd.read_csv(V.S08 / "folds.csv.gz")
    fm = dict(zip(folds.subject_id, folds.fold))
    cols15, cols16 = list(V.CLIN_E), list(V.CLIN_E) + ["log_ntprobnp"]
    rows = []
    for task in MORT:
        tr = add_log(S.mortality_mimic("train", task, cache).merge(nt, on="subject_id", how="left"))
        rng = (float(tr.ntprobnp.min()), float(tr.ntprobnp.max()))
        tr["fold"] = tr.subject_id.map(fm)
        if tr.fold.isna().any():
            raise RuntimeError("training patient without a fold")
        b15 = K.fit_super_learner_cv(tr, cols15, task, tr.fold.to_numpy())
        b16 = K.fit_super_learner_cv(tr, cols16, task, tr.fold.to_numpy())
        joblib.dump({"clin15": b15, "clin16": b16, "range": rng}, OUT / f"{task}_clinical.joblib")
        val = pd.read_csv(V.S22 / f"validation_{task}.csv.gz", usecols=["subject_id", "label", "ecg_v2"])
        v = S.mortality_mimic("validation", task, cache).drop(columns=["label"]).merge(val, on="subject_id", how="inner", validate="one_to_one")
        v = add_log(v.merge(nt, on="subject_id", how="left"), rng)
        v["clin16"] = K.sl_predict(b16, v)
        stack = K.fit_logistic([K.lg(v.ecg_v2), K.lg(v.clin16)], v.label)
        summary[task] = {"train_n": len(tr), "train_events": int(tr[task].sum()), "range": rng, "validation_n": len(v),
                         "validation_events": int(v.label.sum()), "stack": stack,
                         "sl_weights_15": dict(zip(b15["base_names"], np.round(b15["weights"], 4).tolist())),
                         "sl_weights_16": dict(zip(b16["base_names"], np.round(b16["weights"], 4).tolist()))}
        for s in ("test", "ed_fresh"):
            pred = pd.read_csv(MORT_PRED / f"{task}_{s}.csv.gz", low_memory=False)
            f = (S.mortality_mimic("test", task, cache) if s == "test" else S.ed_fresh(task, cache)).drop(columns=["label"])
            d = pred[["subject_id", "label", "ecg_v2"]].merge(f, on="subject_id", how="left", validate="one_to_one").merge(nt, on="subject_id", how="left")
            summary.setdefault("counts", []).append({"task": task, "set": s, "evaluated": len(d), "with_ntprobnp": int(d.ntprobnp.notna().sum())})
            d = add_log(d, rng)
            d["clin15"], d["clin16"] = K.sl_predict(b15, d), K.sl_predict(b16, d)
            d["fusion16"] = K.apply_logistic(stack, [K.lg(d.ecg_v2), K.lg(d.clin16)])
            rows += evaluate(task, s, d, ["clin15", "clin16", "fusion16", "ecg_v2"],
                             [("clin16", "clin15"), ("fusion16", "clin16"), ("fusion16", "clin15")])
    return rows


# ---------------------------------------------------------------- LVEF
def oof_ensemble(cfg: dict) -> pd.DataFrame:
    parts = []
    for seed in (1, 2):
        for f in range(V3.N_FOLDS):
            parts.append(pd.read_csv(SEL.job_dir(cfg, seed, f) / "oof.csv.gz", usecols=["subject_id", "p"]).assign(seed=seed))
    o = pd.concat(parts).groupby("subject_id", as_index=False).agg(ecg_v3=("p", "mean"), k=("seed", "size"))
    if not o.k.eq(2).all():
        raise RuntimeError("OOF prediction missing for one seed")
    return o.drop(columns="k")


FLAGS = [f"flag_{k}" for k in ST.CATEGORIES]
CONV_NT = ["age", "sex_male"] + list(V.CONV_ECG) + FLAGS + ["log_ntprobnp"]


def conventional_inputs(d: pd.DataFrame) -> pd.DataFrame:
    """Attach the machine measurements and diagnostic statement categories by study_id (statement table cached by step 25; computed here for missing ECGs)."""
    mm = pd.read_csv(V3.S16 / "clinical" / "machine_v3.csv.gz")
    fpath = V3.V3 / "25_comparators" / "statement_flags.csv.gz"
    fl = pd.read_csv(fpath) if fpath.exists() else pd.DataFrame(columns=["study_id"] + FLAGS)
    need = set(map(int, d.study_id)) - set(fl.study_id)
    if need:
        fl = pd.concat([fl, ST.flags(ST.read_reports(need))], ignore_index=True)
    d = d.merge(mm, on="study_id", how="left").merge(fl[["study_id"] + FLAGS], on="study_id", how="left", validate="many_to_one")
    if d[FLAGS].isna().any().any():
        raise RuntimeError("an ECG has no machine statements row")
    return d


def fit_nt_conventional(tr: pd.DataFrame):
    prep = K.RCSPrep(CONV_NT)
    prep.BINARY = ("sex_male", "log_ntprobnp")        # log NT-proBNP enters as a linear term only, as in the NT-proBNP-alone model
    model = K.Pipeline([("prep", prep), ("scale", K.StandardScaler()), ("lr", K.LogisticRegression(C=1.0, max_iter=5000))])
    return model.fit(tr[CONV_NT], tr[V3.LABEL].astype(int))


def lvef(nt: pd.DataFrame, summary: dict) -> list:
    dec = json.loads((V3.S17 / "decisions_ef.json").read_text())
    tr = pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["subject_id", V3.LABEL]).merge(oof_ensemble(dec["final"]), on="subject_id", how="inner")
    tr = add_log(tr.merge(nt, on="subject_id", how="left"))
    rng = (float(tr.ntprobnp.min()), float(tr.ntprobnp.max()))
    y = tr[V3.LABEL].astype(int)
    m_nt = K.fit_logistic([tr.log_ntprobnp], y)
    m_comb = K.fit_logistic([K.lg(tr.ecg_v3), tr.log_ntprobnp], y)
    # NT-proBNP + conventional ECG model (same training rows; age is the age at the ECG, as in the conventional ECG model)
    tc = pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["subject_id", "study_id", V3.LABEL]).merge(nt, on="subject_id", how="inner")
    tc = tc.merge(pd.read_csv(V3.S13 / "pool_24h.csv.gz", usecols=["study_id", "age_at_ecg", "gender"]).drop_duplicates("study_id"), on="study_id", how="left")
    tc = add_log(conventional_inputs(tc.rename(columns={"age_at_ecg": "age"}).assign(sex_male=lambda d: d.gender.eq("M").astype(float))))
    tc = tc[tc.subject_id.isin(set(tr.subject_id))].reset_index(drop=True)      # same training rows as the NT-proBNP model and the NT-proBNP + ECG model
    m_ntconv = fit_nt_conventional(tc)
    joblib.dump(m_ntconv, OUT / "lvef_nt_conventional.joblib")
    summary["lvef_nt_conventional"] = {"train_n": len(tc), "train_events": int(tc[V3.LABEL].sum()), "inputs": len(CONV_NT)}
    v = add_log(pd.read_csv(V3.S18 / "validation_predictions.csv.gz").merge(nt, on="subject_id", how="left"), rng)
    v["comb_raw"] = K.apply_logistic(m_comb, [K.lg(v.ecg_v3), v.log_ntprobnp])
    recal = K.fit_logistic([K.lg(v.comb_raw)], v.label)
    summary["lvef"] = {"train_n": len(tr), "train_events": int(y.sum()), "range": rng, "ntprobnp_model": m_nt, "combined_model": m_comb,
                       "validation_n": len(v), "validation_events": int(v.label.sum()), "recalibration": recal,
                       "train_oof_auroc": {"ntprobnp": auc(y, tr.log_ntprobnp), "ecg": auc(y, tr.ecg_v3),
                                           "combined": auc(y, K.apply_logistic(m_comb, [K.lg(tr.ecg_v3), tr.log_ntprobnp]))}}
    ti = pd.read_csv(V3.S19 / "predictions" / "lvef_test_index.csv.gz", usecols=["subject_id", "label", "label40", "ecg_v3", "age", "sex_male", "conv_full"])
    ids = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", usecols=["subject_id", "study_id", "split"])
    ti = conventional_inputs(ti.merge(ids[ids.split.eq("test")][["subject_id", "study_id"]], on="subject_id", how="left", validate="one_to_one"))
    s = "test"
    d = ti.merge(nt, on="subject_id", how="left")
    d = d[d.label.notna()]
    summary.setdefault("counts", []).append({"task": "lvef", "set": s, "evaluated": len(d), "with_ntprobnp": int(d.ntprobnp.notna().sum())})
    d = add_log(d, rng)
    d["ntprobnp_model"] = K.apply_logistic(m_nt, [d.log_ntprobnp])
    d["combined"] = K.apply_logistic(recal, [K.lg(K.apply_logistic(m_comb, [K.lg(d.ecg_v3), d.log_ntprobnp]))])
    d["nt_conv"] = m_ntconv.predict_proba(d[CONV_NT])[:, 1]
    models = ["ntprobnp_model", "conv_full", "nt_conv", "ecg_v3", "combined"]
    con = [("ecg_v3", "ntprobnp_model"), ("combined", "ntprobnp_model"), ("combined", "ecg_v3"),
           ("ecg_v3", "nt_conv"), ("combined", "nt_conv"), ("nt_conv", "ntprobnp_model"), ("nt_conv", "conv_full")]
    roc = []
    for mname in models:
        fpr, tpr, _ = roc_curve(d.label.astype(int), d[mname])
        roc.append(pd.DataFrame({"model": mname, "fpr": fpr, "tpr": tpr}))
    pd.concat(roc).to_csv(FIG / "ntprobnp_roc.csv", index=False)
    rows = evaluate("lvef", s, d, models, con)
    rows += evaluate("lvef40", s, d, models, con, label="label40")
    c = K.calibration(d.label.astype(int), d.combined)
    summary["lvef_calibration_combined"] = [{"set": s, **{k: c[k] for k in c}}]
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nt = mimic_ntprobnp()
    summary = {"mimic_index_admissions_with_ntprobnp": len(nt),
               "mimic_ntprobnp_quantiles": np.round(np.percentile(nt.ntprobnp, [25, 50, 75]), 0).tolist()}
    rows = lvef(nt, summary) + mortality(nt, summary)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "ntprobnp.csv", index=False)
    res.to_csv(FIG / "ntprobnp.csv", index=False)
    counts = pd.DataFrame(summary["counts"])
    counts.assign(with_ntprobnp=counts.with_ntprobnp.map(suppress)).to_csv(FIG / "ntprobnp_counts.csv", index=False)
    write_json(OUT / "summary.json", summary)
    pd.set_option("display.width", 220)
    print(json.dumps({k: v for k, v in summary.items() if k != "counts"}, indent=1, default=str))
    print(counts.to_string(index=False))
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
