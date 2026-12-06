#!/usr/bin/env python3
"""Step 27. Statistical analysis of the mortality endpoints: AUROC/AUPRC, paired differences, Holm adjustment, calibration, decision curves,
operating points, survival curves, sensitivity analyses and subgroups.

Sets: MIMIC-Inpatient test set and MIMIC-ED test set (90-day and 365-day death).
2,000 outcome-stratified patient-level bootstrap resamples per set, with resampling indices shared by all models within a set (paired), seed 20260806.
Model columns as in step 22: ecg_v2 = HF-ECGNet-Mort, fusion_v2 = clinical + ECG model, clin_clin_e = clinical model.
Primary contrasts: clinical + ECG model minus clinical model (fusion_v2 - clin_clin_e) for 90-day and 365-day death in the MIMIC-Inpatient
test set and the MIMIC-ED test set, Holm-adjusted within one family. The adjusted P values in the paper were computed over six contrasts,
two of which come from an external hospital cohort that is not part of this release, so the adjusted P values from this code are computed
over four.
out: outputs/2_core/27_mortality_statistics/{performance, contrasts, fixed_sequence, calibration, calibration_deciles, operating_points,
     decision_curve, km, sensitivity, strata}.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C
import config_core as V
from lib.core.combine import calibration
from lib.core import stats as S
from lib.core.stats import auc, auprc, strat_indices
from lib.core.survival import km, logrank, net_benefit

P = V.S22 / "predictions"
OUT = V.S27
MORT = ("mortality_90d", "mortality_365d")
SETS = [(t, s) for t in MORT for s in ("test", "ed_fresh")]
MORT_CONTRASTS = [("fusion_v2", "clin_clin_e"), ("ecg_v2", "age_sex_v2"),
                  ("ecg_v2", "conv_full"), ("ecg_v2", "conv_meas"), ("conv_full", "conv_meas"), ("fusion_v2_convex", "fusion_v2")] + \
                 [(f"fusion_{v}", f"clin_{v}") for v in ("v1_six", "effect_v1", "clin_e_alb", "clin_e_strict", "clin_e_prior")]
SCORES = ("ecg", "fusion", "clin", "conv", "age_sex", "clinical")
MIN_N = 100


def load(task, s):
    path = P / f"{task}_{s}.csv.gz"
    return pd.read_csv(path, low_memory=False) if path.exists() else None


def model_cols(d):
    return [c for c in d.columns if c.startswith(SCORES) and c != "ecg_v2_recal"]


def evaluate_set(task, s, d, label="label", reps=V.BOOT_REPS, seed=C.SEED, contrasts=None, tag=None):
    d = d[d[label].notna()].reset_index(drop=True)
    y = d[label].to_numpy(int)
    tag = tag or s
    if len(y) < MIN_N or y.sum() < 10 or (len(y) - y.sum()) < 10:
        return [{"task": task, "set": tag, "n": len(y), "note": "too few to analyse"}], [], None
    idx = strat_indices(y, reps, seed)
    models = model_cols(d)
    A, Pr = {}, {}
    for m in models:
        p = d[m].to_numpy(float)
        A[m] = np.array([auc(y[i], p[i]) for i in idx])
        Pr[m] = np.array([auprc(y[i], p[i]) for i in idx])
    perf = []
    for m in models:
        p = d[m].to_numpy(float)
        perf.append({"task": task, "set": tag, "model": m, "n": len(y), "events": int(y.sum()), "event_rate": float(y.mean()),
                     "auroc": auc(y, p), "auroc_ci_low": float(np.quantile(A[m], .025)), "auroc_ci_high": float(np.quantile(A[m], .975)),
                     "auprc": auprc(y, p), "auprc_ci_low": float(np.quantile(Pr[m], .025)), "auprc_ci_high": float(np.quantile(Pr[m], .975))})
    con = []
    for a, b in (contrasts or MORT_CONTRASTS):
        if a in A and b in A:
            dd = A[a] - A[b]
            con.append({"task": task, "set": tag, "contrast": f"{a}_minus_{b}",
                        "delta": auc(y, d[a]) - auc(y, d[b]), "ci_low": float(np.quantile(dd, .025)), "ci_high": float(np.quantile(dd, .975)),
                        "p_boot": float(min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean())))})
    return perf, con, idx


def fixed_sequence(con: pd.DataFrame) -> pd.DataFrame:
    seq = {"Mortality": [("mortality_365d", "test", "fusion_v2_minus_clin_clin_e"), ("mortality_90d", "test", "fusion_v2_minus_clin_clin_e"),
                         ("mortality_365d", "ed_fresh", "fusion_v2_minus_clin_clin_e"), ("mortality_90d", "ed_fresh", "fusion_v2_minus_clin_clin_e")]}
    rows = []
    for family, items in seq.items():                       # every item in the family is tested; P values are Holm-adjusted
        fam = []
        for k, (task, s, c) in enumerate(items, 1):
            r = con[(con.task == task) & (con.set == s) & (con.contrast == c)].iloc[0]
            fam.append({"family": family, "order": k, "task": task, "set": s, "contrast": c, "delta": r.delta,
                        "ci_low": r.ci_low, "ci_high": r.ci_high, "p_boot": r.p_boot})
        rows += S.primary_family(fam)
    return pd.DataFrame(rows)


def calib_rows(task, s, d):
    out, dec = [], []
    for m in [c for c in ("ecg_v2", "ecg_v2_recal", "fusion_v2", "clin_clin_e") if c in d]:
        x = d[d.label.notna()]
        if len(x) < MIN_N:
            continue
        y, p = x.label.to_numpy(int), x[m].to_numpy(float)
        out.append({"task": task, "set": s, "model": m, **calibration(y, p), "mean_predicted": float(p.mean()), "observed": float(y.mean())})
        q = pd.qcut(p, 10, labels=False, duplicates="drop")
        for k in np.unique(q):
            sel = q == k
            n, e = int(sel.sum()), int(y[sel].sum())
            z, phat = 1.96, e / n
            centre = (phat + z * z / (2 * n)) / (1 + z * z / n)
            half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            dec.append({"task": task, "set": s, "model": m, "decile": int(k) + 1, "n": n, "predicted": float(p[sel].mean()), "observed": phat,
                        "low": centre - half, "high": centre + half})
    return out, dec


def operating(task, s, d, idx, spec, boot):
    rows = []
    key = task
    th = spec[key]["thresholds"]
    x = d[d.label.notna()].reset_index(drop=True)
    if idx is None:
        return rows
    y = x.label.to_numpy(int)
    for model, rules in th.items():
        if model not in x:
            continue
        p = x[model].to_numpy(float)
        for rule, t in rules.items():
            pos = p >= t
            tp, fp, fn, tn = (pos & (y == 1)).sum(), (pos & (y == 0)).sum(), (~pos & (y == 1)).sum(), (~pos & (y == 0)).sum()
            se_b = [((p[i] >= t) & (y[i] == 1)).sum() / max((y[i] == 1).sum(), 1) for i in idx]
            sp_b = [((p[i] < t) & (y[i] == 0)).sum() / max((y[i] == 0).sum(), 1) for i in idx]
            draws = boot[(boot.task == key) & (boot.model == model) & (boot.rule == rule)].threshold.to_numpy()
            se_t = [((p >= u) & (y == 1)).sum() / (y == 1).sum() for u in draws]
            sp_t = [((p < u) & (y == 0)).sum() / (y == 0).sum() for u in draws]
            rows.append({"task": task, "set": s, "model": model, "rule": rule, "threshold": t,
                         "threshold_low": float(np.quantile(draws, .025)), "threshold_high": float(np.quantile(draws, .975)),
                         "sensitivity": tp / (tp + fn), "sens_ci_low": float(np.quantile(se_b, .025)), "sens_ci_high": float(np.quantile(se_b, .975)),
                         "specificity": tn / (tn + fp), "spec_ci_low": float(np.quantile(sp_b, .025)), "spec_ci_high": float(np.quantile(sp_b, .975)),
                         "ppv": tp / (tp + fp) if tp + fp else np.nan, "npv": tn / (tn + fn) if tn + fn else np.nan,
                         "sens_threshold_range_low": float(np.quantile(se_t, .025)), "sens_threshold_range_high": float(np.quantile(se_t, .975)),
                         "spec_threshold_range_low": float(np.quantile(sp_t, .025)), "spec_threshold_range_high": float(np.quantile(sp_t, .975))})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = json.loads((V.S22 / "specification.json").read_text())
    boot = pd.read_csv(V.S22 / "threshold_bootstrap.csv.gz")
    perf, con, cal, dec, ops, sens, strata = [], [], [], [], [], [], []
    tables = {}

    def one(task, s):
        d = load(task, s)
        if d is None:
            return task, s, None, ([], [], None)
        return task, s, d, evaluate_set(task, s, d)

    results = Parallel(n_jobs=6)(delayed(one)(t, s) for t, s in SETS)
    for task, s, d, (p, c, idx) in results:
        if d is None:
            continue
        tables[(task, s)] = d
        perf += p
        con += c
        a, b = calib_rows(task, s, d)
        cal += a
        dec += b
        ops += operating(task, s, d, idx, spec, boot)
        print(task, s, "done", flush=True)
    perf, con = pd.DataFrame(perf), pd.DataFrame(con)
    perf.to_csv(OUT / "performance.csv", index=False)
    con.to_csv(OUT / "contrasts.csv", index=False)
    fixed_sequence(con).to_csv(OUT / "fixed_sequence.csv", index=False)
    pd.DataFrame(cal).to_csv(OUT / "calibration.csv", index=False)
    pd.DataFrame(dec).to_csv(OUT / "calibration_deciles.csv", index=False)
    pd.DataFrame(ops).to_csv(OUT / "operating_points.csv", index=False)

    # decision curves (every mortality evaluation set, thresholds 5%-60%) and KM by validation tertiles
    dc, kmr = [], []
    for task in MORT:
        for s in ("test", "ed_fresh"):
            if (task, s) not in tables:
                continue
            d = tables[(task, s)]
            for m in ("fusion_v2", "clin_clin_e"):
                dc.append(net_benefit(d.label, d[m], np.round(np.arange(0.05, 0.61, 0.01), 2)).assign(task=task, set=s, model=m))
        if task != "mortality_365d":
            continue
        cuts = spec[task]["fusion_tertile_cuts"]
        for s in ("test", "ed_fresh"):
            if (task, s) not in tables:
                continue
            d = tables[(task, s)]
            time_ = np.minimum(d.days_ecg_to_death.fillna(np.inf), d.days_ecg_to_followup_end).clip(upper=365)
            event = d.days_ecg_to_death.notna() & d.days_ecg_to_death.le(365) & d.days_ecg_to_death.le(d.days_ecg_to_followup_end.fillna(np.inf))
            g = np.digitize(d.fusion_v2, cuts)
            p_lr = logrank(time_, event, g)
            for k in range(3):
                curve, n = km(time_[g == k], event[g == k])
                kmr.append(curve.assign(task=task, set=s, tertile=k + 1, n=n, logrank_p=p_lr))
    if dc:
        pd.concat(dc).to_csv(OUT / "decision_curve.csv", index=False)
    if kmr:
        pd.concat(kmr).to_csv(OUT / "km.csv", index=False)

    # sensitivity analyses and subgroups
    def add(rows, name, task, s, d, label="label", models=("ecg_v2", "fusion_v2", "clin_clin_e", "conv_full")):
        d = d[d[label].notna()]
        y = d[label].to_numpy(int)
        if len(y) < MIN_N or y.sum() < 10:
            rows.append({"analysis": name, "task": task, "set": s, "n": len(y), "note": "too few"})
            return
        idx = strat_indices(y, V.BOOT_REPS, C.SEED)
        for m in [m for m in models if m in d]:
            p = d[m].to_numpy(float)
            A = np.array([auc(y[i], p[i]) for i in idx])
            rows.append({"analysis": name, "task": task, "set": s, "model": m, "n": len(y), "events": int(y.sum()),
                         "auroc": auc(y, p), "ci_low": float(np.quantile(A, .025)), "ci_high": float(np.quantile(A, .975))})
    for task in MORT:
        if (task, "test") in tables:
            t = tables[(task, "test")]
            add(sens, "S6 excluding post-discharge baselines", task, "test", t[~t.post_discharge_baseline.astype(bool)])
            for flag in ("admitted_for_hf", "ef_unknown", "icu_at_ecg"):
                for val in (True, False):
                    add(strata, f"{flag}={val}", task, "test", t[t[flag].astype(bool) == val])
        if (task, "ed_fresh") in tables:
            t = tables[(task, "ed_fresh")]
            for flag in ("admitted_for_hf", "ef_unknown"):
                for val in (True, False):
                    add(strata, f"{flag}={val}", task, "ed_fresh", t[t[flag].astype(bool) == val])
    if ("mortality_365d", "test") in tables:
        for s in ("test", "ed_fresh"):
            if ("mortality_365d", s) in tables:
                add(sens, "S9 365-d death after discharge (discharged alive)", "mortality_365d", s, tables[("mortality_365d", s)], label="pd365")
    pd.DataFrame(sens).to_csv(OUT / "sensitivity.csv", index=False)
    pd.DataFrame(strata).to_csv(OUT / "strata.csv", index=False)
    print(perf[perf.model.isin(["ecg_v2", "conv_full", "fusion_v2", "clin_clin_e"])][
        ["task", "set", "model", "n", "events", "auroc", "auroc_ci_low", "auroc_ci_high"]].round(3).to_string(index=False))
    print(fixed_sequence(con).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
