#!/usr/bin/env python3
"""Step 30. Plot data for the paper (LVEF part).

Reads the HF-ECGNet-EF predictions of Step 19 and the model specification file written by Step 18 (recalibration parameters, thresholds), and computes every
LVEF analysis shown in the paper with the same functions and parameters as Steps 27/28:
  performance (with flags for LVEF≤35% and ≤45%), contrasts, fixed_sequence (1 primary comparison), calibration, calibration_deciles, operating_points,
  casemix, sensitivity (S3 index-stay / TTE), strata, roc_curves, decision_curve, table1, datasets, training_history, and the model-development record
  from training-set out-of-fold predictions (development_ef.csv, decisions_ef.json).
bootstrap: 2,000 outcome-stratified replicates per set, indices shared by the models within a set, seed 20260806 (lib.core.stats).
Writing: in the files written to figures/data by Step 28 only the LVEF rows are replaced; the other rows (mortality) are kept verbatim as the text in the file,
and the column structure of the file is retained.
Model columns: ecg_v3 = HF-ECGNet-EF (recalibrated: ecg_v3_recal), reg_v3 (HF-ECGNet-EF regression head), conv_full = conventional ECG model,
       conv_meas = conventional ECG model without diagnostic statements,
       conv_reduced (conventional ECG model used for EchoNext), age_sex_v3 = age–sex model (all comparator models are fitted on the HF-ECGNet-EF training set).
Set names: test, hf_fresh (MIMIC-Inpatient and MIMIC-Return-visit test sets), s_new (subset of the MIMIC-Inpatient test set, defined in step 13),
       echonext_test, echonext_fresh.
Aggregates only; rows with fewer than 10 patients are not exported; no identifier column is written.
out: figures/data/*.csv (LVEF rows), figures/data/{development_ef.csv, decisions_ef.json}; outputs/3_ef/30_paper_data/summary.json
"""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
import config_core as V  # noqa: E402
from lib.core.combine import calibration  # noqa: E402
from lib.core import spectrum as SP  # noqa: E402
from lib.core.stats import auc, auprc, strat_indices  # noqa: E402
from lib.core.survival import net_benefit, weighted_auc  # noqa: E402
from hflib import select as SEL  # noqa: E402
from hflib.common import write_json  # noqa: E402

PRED = V3.S19 / "predictions"
FIG = C.FIG_DATA
OUT = V3.V3 / "30_paper_data"
SEED, REPS, MIN_N = C.SEED, V3.BOOT_REPS, 100
LVEF_TASKS = {"lvef", "lvef40", "lvef35", "lvef45", "LVEF"}
NO_ID = {"subject_id", "study_id", "hadm_id", "ecg_path", "path", "ecg_key", "patient_key", "measurement_id"}
MODELS = ["ecg_v3", "reg_v3", "conv_full", "conv_meas", "conv_reduced", "age_sex_v3"]   # conv_full and conv_meas are written by Step 25
CONTRASTS = [("ecg_v3", "conv_full"), ("ecg_v3", "conv_meas"), ("conv_full", "conv_meas"), ("ecg_v3", "conv_reduced"), ("ecg_v3", "age_sex_v3"), ("reg_v3", "ecg_v3")]
SEQUENCE = [("lvef", "test", "ecg_v3_minus_conv_full")]


# ---------------------------------------------------------------- tables
def sets() -> dict:
    echo = pd.read_csv(V.S07 / "echo_v2.csv.gz", usecols=["measurement_id", "lvef", "lvef_upper"])
    ids = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", usecols=["subject_id", "measurement_id", "split"])
    fu_ids = pd.read_csv(V3.S13 / "hf_followup_eval_ids.csv.gz", usecols=["subject_id", "measurement_id", "split"])

    def mimic(name, ids_):
        d = pd.read_csv(PRED / f"lvef_{name}.csv.gz").rename(columns={"age_sex": "age_sex_v3"})
        d = d.merge(ids_[ids_.split.eq("test")][["subject_id", "measurement_id"]], on="subject_id", how="left", validate="one_to_one")
        return d.merge(echo, on="measurement_id", how="left", validate="many_to_one")

    ti, fu = mimic("test_index", ids), mimic("test_hf_followup", fu_ids)
    et = pd.read_csv(PRED / "lvef_echonext_test.csv.gz").rename(columns={"age_sex": "age_sex_v3"})
    ef = pd.read_csv(PRED / "lvef_echonext_fresh.csv.gz").rename(columns={"age_sex": "age_sex_v3"})
    return {"test": ti, "s_new": ti[ti.s_new], "hf_fresh": fu, "echonext_test": et, "echonext_fresh": ef}


# ---------------------------------------------------------------- statistics (same algorithms as step 27)
def evaluate(task, s, d, label="label"):
    d = d[d[label].notna()].reset_index(drop=True)
    y = d[label].to_numpy(int)
    if len(y) < MIN_N or y.sum() < 10 or (len(y) - y.sum()) < 10:
        return [], [], None, d
    idx = strat_indices(y, REPS, SEED)
    models = [m for m in MODELS if m in d and d[m].notna().all()]
    A, P, perf, con = {}, {}, [], []
    for m in models:
        p = d[m].to_numpy(float)
        A[m] = np.array([auc(y[i], p[i]) for i in idx])
        P[m] = np.array([auprc(y[i], p[i]) for i in idx])
        perf.append({"task": task, "set": s, "model": m, "n": len(y), "events": int(y.sum()), "event_rate": float(y.mean()),
                     "auroc": auc(y, p), "auroc_ci_low": float(np.quantile(A[m], .025)), "auroc_ci_high": float(np.quantile(A[m], .975)),
                     "auprc": auprc(y, p), "auprc_ci_low": float(np.quantile(P[m], .025)), "auprc_ci_high": float(np.quantile(P[m], .975))})
    for a, b in CONTRASTS:
        if a in A and b in A:
            dd = A[a] - A[b]
            con.append({"task": task, "set": s, "contrast": f"{a}_minus_{b}", "delta": auc(y, d[a]) - auc(y, d[b]),
                        "ci_low": float(np.quantile(dd, .025)), "ci_high": float(np.quantile(dd, .975)),
                        "p_boot": float(min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean())))})
    return perf, con, idx, d


def fixed_sequence(con: pd.DataFrame) -> pd.DataFrame:
    from lib.core.stats import primary_family
    rows = []                                               # Primary comparison (only one for LVEF)
    for k, (task, s, c) in enumerate(SEQUENCE, 1):
        r = con[(con.task == task) & (con.set == s) & (con.contrast == c)].iloc[0]
        rows.append({"family": "LVEF", "order": k, "task": task, "set": s, "contrast": c, "delta": r.delta, "ci_low": r.ci_low, "ci_high": r.ci_high,
                     "p_boot": r.p_boot})
    return pd.DataFrame(primary_family(rows))


def calib_rows(s, d):
    out, dec = [], []
    for m in [c for c in ("ecg_v3", "ecg_v3_recal") if c in d]:
        x = d[d.label.notna()]
        y, p = x.label.to_numpy(int), x[m].to_numpy(float)
        out.append({"task": "lvef", "set": s, "model": m, **calibration(y, p), "mean_predicted": float(p.mean()), "observed": float(y.mean())})
        q = pd.qcut(p, 10, labels=False, duplicates="drop")
        for k in np.unique(q):
            sel = q == k
            n, e = int(sel.sum()), int(y[sel].sum())
            z, phat = 1.96, e / n
            centre = (phat + z * z / (2 * n)) / (1 + z * z / n)
            half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            dec.append({"task": "lvef", "set": s, "model": m, "decile": int(k) + 1, "n": n, "predicted": float(p[sel].mean()), "observed": phat,
                        "low": centre - half, "high": centre + half})
    return out, dec


def operating(s, d, idx, spec, boot):
    rows = []
    y = d.label.to_numpy(int)
    p = d.ecg_v3_recal.to_numpy(float)
    for rule, t in spec["thresholds"].items():
        pos = p >= t
        tp, fp, fn, tn = (pos & (y == 1)).sum(), (pos & (y == 0)).sum(), (~pos & (y == 1)).sum(), (~pos & (y == 0)).sum()
        se_b = [((p[i] >= t) & (y[i] == 1)).sum() / max((y[i] == 1).sum(), 1) for i in idx]
        sp_b = [((p[i] < t) & (y[i] == 0)).sum() / max((y[i] == 0).sum(), 1) for i in idx]
        draws = boot[rule].to_numpy()
        se_t = [((p >= u) & (y == 1)).sum() / (y == 1).sum() for u in draws]
        sp_t = [((p < u) & (y == 0)).sum() / (y == 0).sum() for u in draws]
        rows.append({"task": "lvef", "set": s, "model": "ecg_v3_recal", "rule": rule, "threshold": t,
                     "threshold_low": float(np.quantile(draws, .025)), "threshold_high": float(np.quantile(draws, .975)),
                     "sensitivity": tp / (tp + fn), "sens_ci_low": float(np.quantile(se_b, .025)), "sens_ci_high": float(np.quantile(se_b, .975)),
                     "specificity": tn / (tn + fp), "spec_ci_low": float(np.quantile(sp_b, .025)), "spec_ci_high": float(np.quantile(sp_b, .975)),
                     "ppv": tp / (tp + fp) if tp + fp else np.nan, "npv": tn / (tn + fn) if tn + fn else np.nan,
                     "sens_threshold_range_low": float(np.quantile(se_t, .025)), "sens_threshold_range_high": float(np.quantile(se_t, .975)),
                     "spec_threshold_range_low": float(np.quantile(sp_t, .025)), "spec_threshold_range_high": float(np.quantile(sp_t, .975))})
    return rows


def band(d) -> pd.Series:
    return SP.band(d)


def add(rows, name, s, d, models=("ecg_v3", "conv_full")):
    d = d[d.label.notna()]
    y = d.label.to_numpy(int)
    if len(y) < MIN_N or y.sum() < 10 or (len(y) - y.sum()) < 10:
        return
    idx = strat_indices(y, REPS, SEED)
    for m in [m for m in models if m in d]:
        p = d[m].to_numpy(float)
        A = np.array([auc(y[i], p[i]) for i in idx])
        rows.append({"analysis": name, "task": "lvef", "set": s, "model": m, "n": len(y), "events": int(y.sum()), "auroc": auc(y, p),
                     "ci_low": float(np.quantile(A, .025)), "ci_high": float(np.quantile(A, .975))})


def table1(s, d) -> dict:
    age = d.age.dropna()
    row = {"task": "lvef", "set": s, "n": len(d), "events": int(d.label.sum()), "event_rate": d.label.mean(), "age_median": age.median(),
           "age_q1": age.quantile(.25), "age_q3": age.quantile(.75), "male_pct": 100 * d.sex_male.mean()}
    ef = pd.to_numeric(d["lvef_v2"], errors="coerce").dropna()
    row.update(lvef_median=ef.median(), lvef_q1=ef.quantile(.25), lvef_q3=ef.quantile(.75))
    return row


def roc_points(y, p, n=200):
    fpr, tpr, _ = roc_curve(y, p)
    grid = np.linspace(0, 1, n)
    return pd.DataFrame({"fpr": grid, "tpr": np.interp(grid, fpr, tpr)})


# ---------------------------------------------------------------- text-level merge
def replace_rows(name: str, new: pd.DataFrame, is_lvef) -> dict:
    """figures/data/<name>: keeps the original text of the header and of the non-LVEF rows, and replaces the LVEF rows with new (in the original column order;
    missing columns are left empty). When the file does not exist, new is written directly."""
    path = FIG / name
    if not path.exists():
        new.to_csv(path, index=False, lineterminator="\n")
        return {"file": name, "lvef_rows": len(new), "kept_rows": 0}
    lines = path.read_text().splitlines(keepends=True)
    header = next(csv.reader([lines[0]]))
    keep = [ln for ln in lines[1:] if not is_lvef(dict(zip(header, next(csv.reader([ln])))))]
    bad = set(new.columns) - set(header)
    if bad:
        raise RuntimeError(f"{name}: new columns {bad} not in the existing schema")
    if set(new.columns) & NO_ID:
        raise RuntimeError(f"{name}: identifier column")
    buf = io.StringIO()
    new.reindex(columns=header).to_csv(buf, index=False, header=False, lineterminator="\n")
    path.write_text(lines[0] + buf.getvalue() + "".join(keep))
    return {"file": name, "lvef_rows": len(new), "kept_rows": len(keep)}


def by_task(r):
    return r.get("task") in LVEF_TASKS


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = json.loads((V3.S18 / "specification_ef.json").read_text())
    boot = pd.read_csv(V3.S18 / "threshold_bootstrap.csv.gz")
    tabs = sets()
    perf, con, cal, dec, ops, sens, strata, rocs, t1 = [], [], [], [], [], [], [], [], []
    evald = {}
    for s, d in tabs.items():
        p, c, idx, dd = evaluate("lvef", s, d)
        perf += p
        con += c
        evald[s] = dd
        a, b = calib_rows(s, dd)
        cal += a
        dec += b
        ops += operating(s, dd, idx, spec, boot)
    for s in ("test", "s_new", "hf_fresh", "echonext_test", "echonext_fresh"):
        for task, col in (("lvef40", "label40"), ("lvef35", "label35")):          # Secondary cut-offs
            p, c, _, _ = evaluate(task, s, tabs[s], label=col)
            perf += p
            con += c
    for s in ("echonext_test", "echonext_fresh"):
        p, c, _, _ = evaluate("lvef45", s, tabs[s], label="label45")
        perf += p
        con += c
    perf, con = pd.DataFrame(perf), pd.DataFrame(con)
    seq = fixed_sequence(con)

    # case-mix: MIMIC-Inpatient test set reweighted to the EchoNext train/val LVEF bands (same as step 27)
    t, e = evald["test"], evald["echonext_fresh"]
    bt, be = band(t), band(e)
    target = be.value_counts(normalize=True)
    w = bt.map(target / bt.value_counts(normalize=True)).to_numpy(float)
    cm = pd.DataFrame([{"model": m, "auroc_unweighted": auc(t.label, t[m]), "auroc_casemix_standardised": weighted_auc(t.label, t[m], w)}
                       for m in ("ecg_v3", "conv_full", "conv_reduced")]).assign(
        target_bands=json.dumps(target.round(4).to_dict()), source_bands=json.dumps(bt.value_counts(normalize=True).round(4).to_dict()))

    # sensitivity and strata (flags carried by the step-19 predictions)
    t = evald["test"]
    add(sens, "S3 index-stay echo only", "test", t[t.within_index_stay.astype(bool)])
    add(sens, "S3 TTE only", "test", t[t.tte.astype(bool)])
    for flag in ("admitted_for_hf", "ef_unknown", "icu_at_ecg"):
        for val in (True, False):
            add(strata, f"{flag}={val}", "test", t[t[flag].astype(bool) == val])
    f = evald["hf_fresh"]
    for flag in ("ef_unknown", "icu_at_ecg"):
        for val in (True, False):
            add(strata, f"{flag}={val}", "hf_fresh", f[f[flag].astype(bool) == val])

    # ROC curves and Table 1
    for s in ("test", "hf_fresh", "echonext_fresh", "echonext_test"):
        d = evald[s]
        t1.append(table1(s, d))
        for m in [m for m in ("ecg_v3", "conv_full", "conv_reduced", "age_sex_v3") if m in d and d[m].notna().all()]:
            rocs.append(roc_points(d.label.astype(int), d[m]).assign(task="lvef", set=s, model=m))
    t1 = pd.DataFrame(t1)

    # decision curves for LVEF <50% (echocardiography after a positive ECG): recalibrated HF-ECGNet-EF, thresholds 5%-60%
    dca = pd.concat([net_benefit(evald[s].label.astype(int), evald[s].ecg_v3_recal, np.round(np.arange(0.05, 0.61, 0.01), 2))
                     .assign(task="lvef", set=s, model="ecg_v3_recal") for s in ("test", "hf_fresh")])

    # dataset counts
    counts = json.loads((V3.S13 / "counts.json").read_text())
    w_ = spec["config"]["W"]
    ds = [{"task": "LVEF", "set": "Training pool (ECGs)", "n": counts["pools"][w_]["ecgs"]},
          {"task": "LVEF", "set": "Training pool (patients)", "n": counts["pools"][w_]["patients"]},
          {"task": "LVEF", "set": "MIMIC validation", "n": spec["validation"]["n"], "events": spec["validation"]["events"]}]
    ds += [{"task": r.task, "set": r.set, "n": int(r.n), "events": int(r.events)} for r in perf[perf.model.eq("ecg_v3")].drop_duplicates(["task", "set"]).itertuples()]
    ds = pd.DataFrame(ds)

    # development (training-set OOF only)
    dev = pd.read_csv(V3.S26 / "development.csv")
    decisions = json.loads((V3.S17 / "decisions_ef.json").read_text())
    stage_con = []
    for st in decisions["stages"]:
        for cname, c in zip(st["candidates"][1:], st.get("contrasts_vs_first") or [st["contrast"]]):
            stage_con.append({"stage": st["stage"], "contrast": f"{cname} - {st['candidates'][0]}", **c})
    dev = dev.merge(pd.DataFrame(stage_con).assign(candidate=lambda x: x.contrast.str.split(" - ").str[0])[["stage", "candidate", "delta", "ci_low", "ci_high"]],
                    on=["stage", "candidate"], how="left")

    # ---- write (LVEF rows only)
    log = [replace_rows("performance.csv", perf, by_task), replace_rows("contrasts.csv", con, by_task),
           replace_rows("fixed_sequence.csv", seq, lambda r: r.get("family") == "LVEF"),
           replace_rows("calibration.csv", pd.DataFrame(cal), by_task), replace_rows("calibration_deciles.csv", pd.DataFrame(dec), by_task),
           replace_rows("operating_points.csv", pd.DataFrame(ops), by_task), replace_rows("casemix.csv", cm, lambda r: True),
           replace_rows("sensitivity.csv", pd.DataFrame(sens), by_task), replace_rows("strata.csv", pd.DataFrame(strata), by_task),
           replace_rows("roc_curves.csv", pd.concat(rocs), by_task), replace_rows("table1.csv", t1, by_task),
           replace_rows("datasets.csv", ds, by_task), replace_rows("decision_curve.csv", dca, by_task)]
    dev.to_csv(FIG / "development_ef.csv", index=False)
    (FIG / "decisions_ef.json").write_text(json.dumps({k: decisions[k] for k in ("final", "final_name", "rules")}, indent=1))
    small = [f for f in ("performance.csv", "table1.csv", "datasets.csv", "sensitivity.csv", "strata.csv")
             if (pd.to_numeric(pd.read_csv(FIG / f).n, errors="coerce") < 10).any()]
    if small:
        raise RuntimeError(f"cells under 10 in {small}")
    write_json(OUT / "summary.json", {"files": log, "lvef_sequence": seq.to_dict("records"), "table1_lvef": t1.round(4).to_dict("records")})
    print(perf[perf.model.isin(["ecg_v3", "conv_full"])][["task", "set", "model", "n", "events", "auroc", "auroc_ci_low", "auroc_ci_high"]]
          .round(3).to_string(index=False))
    print(seq.round(3).to_string(index=False))
    print(t1.round(1).to_string(index=False))
    print(pd.DataFrame(sens + strata).round(3).to_string(index=False))
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
