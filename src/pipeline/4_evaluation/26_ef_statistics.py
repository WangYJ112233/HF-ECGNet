#!/usr/bin/env python3
"""Step 26. Statistics for HF-ECGNet-EF: AUROC/AUPRC, paired differences, primary contrast, calibration, operating points and secondary cut-offs.

Bootstrap: 2,000 outcome-stratified patient-level resamples per set, with indices shared by all models within a set (paired), seed 20260806.
Primary contrast: HF-ECGNet-EF − conventional ECG model (ecg_v3 − conv_full), MIMIC-Inpatient test set (95% CI and two-sided P from the paired
bootstrap).
Set names: MIMIC-IV test (v3) is the MIMIC-Inpatient test set, and S-NEW and S-NEW (broad) are its subsets flagged s_new and s_new_broad (step 13);
      MIMIC-IV HF follow-up test (v3) is the MIMIC-Return-visit test set; EchoNext test is also evaluated with the official <=45% flag as the label;
      EchoNext train/val is the part of EchoNext usable for external validation.
Model columns: ecg_v3 = HF-ECGNet-EF; reg_v3 = probability derived from the regression output; conv_full = conventional ECG model;
      conv_meas = conventional ECG model without diagnostic statements;
      conv_reduced = conventional ECG model with age, sex and 4 measurements (used for EchoNext); age_sex = age–sex model.
Aggregates only; cells with fewer than 10 patients or 10 events are not exported.
out: outputs/3_ef/26_statistics/*.csv, outputs/3_ef/figure_data/*.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
from lib.metrics import binary_metrics  # noqa: E402
from lib.core import combine as K  # noqa: E402
from lib.core.stats import auc, auprc, paired_delta, primary_family, strat_indices  # noqa: E402

PRED = V3.S19 / "predictions"
OUT = V3.S26
FIG = V3.V3 / "figure_data"


def ok(y) -> bool:
    y = np.asarray(y, int)
    return len(y) >= 10 and y.sum() >= 10 and (len(y) - y.sum()) >= 10


def ci(y, p, idx, f):
    v = np.array([f(y[i], p[i]) for i in idx])
    lo, hi = np.quantile(v, [.025, .975])
    return float(lo), float(hi)


def sets() -> dict:
    ti = pd.read_csv(PRED / "lvef_test_index.csv.gz")
    fu = pd.read_csv(PRED / "lvef_test_hf_followup.csv.gz")
    et = pd.read_csv(PRED / "lvef_echonext_test.csv.gz")
    ef = pd.read_csv(PRED / "lvef_echonext_fresh.csv.gz")
    e45 = et.copy()
    e45["label"] = e45.label45
    return {
        "MIMIC-IV test (v3)": ti, "S-NEW": ti[ti.s_new], "S-NEW (broad)": ti[ti.s_new_broad],
        "MIMIC-IV HF follow-up test (v3)": fu,
        "EchoNext test": et[et.label.notna()], "EchoNext test (<=45% flag)": e45[e45.label.notna()], "EchoNext train/val": ef[ef.label.notna()],
    }


MODELS = ["ecg_v3", "reg_v3", "conv_full", "conv_meas", "conv_reduced", "age_sex"]   # conv_full and conv_meas are written by step 25
CONTRASTS = [("ecg_v3", "conv_full"), ("ecg_v3", "conv_meas"), ("conv_full", "conv_meas"), ("ecg_v3", "conv_reduced"), ("ecg_v3", "age_sex"), ("reg_v3", "ecg_v3")]
SEQUENCE = [("MIMIC-IV test (v3)", "ecg_v3", "conv_full")]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    spec = json.loads((V3.S18 / "specification_ef.json").read_text())
    rows, crow, cal, opt, l35 = [], [], [], [], []
    for name, t in sets().items():
        t = t[t.label.notna()].reset_index(drop=True)              # reports indeterminate for the primary endpoint are excluded
        y = t.label.astype(int).to_numpy()
        if not ok(y):
            continue
        idx = strat_indices(y, V3.BOOT_REPS, V3.BOOT_SEED)
        for mname in MODELS:
            if mname not in t or t[mname].isna().any():
                continue
            p = t[mname].to_numpy(float)
            a_lo, a_hi = ci(y, p, idx, auc)
            r_lo, r_hi = ci(y, p, idx, auprc)
            rows.append({"set": name, "model": mname, "n": len(y), "events": int(y.sum()), "auroc": auc(y, p), "auroc_ci_low": a_lo,
                         "auroc_ci_high": a_hi, "auprc": auprc(y, p), "auprc_ci_low": r_lo, "auprc_ci_high": r_hi})
        for a, b in CONTRASTS:
            if a in t and b in t and not t[a].isna().any() and not t[b].isna().any():
                d = paired_delta(y, t[a].to_numpy(float), t[b].to_numpy(float), idx)
                crow.append({"set": name, "contrast": f"{a} - {b}", "delta": d["delta"], "ci_low": d["ci_low"], "ci_high": d["ci_high"], "p_boot": d["p_boot"], "n": len(y)})
        if "ecg_v3_recal" in t and name not in ("EchoNext test (<=45% flag)",):
            c = K.calibration(y, t.ecg_v3_recal.to_numpy(float))
            cal.append({"set": name, "n": len(y), **c})
            for rule, thr in spec["thresholds"].items():
                bm = binary_metrics(y, t.ecg_v3_recal.to_numpy(float), thr)
                opt.append({"set": name, "rule": rule, **{k: bm[k] for k in ("threshold", "sensitivity", "specificity", "ppv", "npv")}})
        for col, cut in (("label40", "LVEF<=40%"), ("label35", "LVEF<=35%")):   # secondary cut-offs; reports indeterminate at the cut-off are not counted
            if col in t and name not in ("EchoNext test (<=45% flag)",):
                t35 = t[t[col].notna()]
                if ok(t35[col]):
                    y35 = t35[col].astype(int).to_numpy()
                    i35 = strat_indices(y35, V3.BOOT_REPS, V3.BOOT_SEED)
                    lo, hi = ci(y35, t35.ecg_v3.to_numpy(float), i35, auc)
                    l35.append({"cutoff": cut, "set": name, "n": len(y35), "events": int(y35.sum()), "auroc_v3": auc(y35, t35.ecg_v3),
                                "auroc_v3_ci_low": lo, "auroc_v3_ci_high": hi})
    auroc, contrasts = pd.DataFrame(rows), pd.DataFrame(crow)
    seq = []                                                 # primary contrast (a single item; primary_family still gives the Holm columns, in the same format as the mortality family)
    for i, (s, a, b) in enumerate(SEQUENCE, 1):
        r = contrasts[(contrasts.set.eq(s)) & contrasts.contrast.eq(f"{a} - {b}")].iloc[0]
        seq.append({"order": i, "set": s, "contrast": f"{a} - {b}", "delta": r.delta, "ci_low": r.ci_low, "ci_high": r.ci_high, "p_boot": r.p_boot})
    seq = primary_family(seq)
    # development (training-set OOF only)
    dec = json.loads((V3.S17 / "decisions_ef.json").read_text())
    dev = []
    for st in dec["stages"]:
        for cname, a in zip(st["candidates"], st["oof_auroc"]):
            dev.append({"stage": st["stage"], "rule": st["rule"], "candidate": cname, "oof_auroc": a, "chosen": cname == st["chosen"]})
    auroc.to_csv(OUT / "auroc_auprc.csv", index=False)
    contrasts.to_csv(OUT / "contrasts.csv", index=False)
    pd.DataFrame(seq).to_csv(OUT / "fixed_sequence.csv", index=False)
    pd.DataFrame(cal).to_csv(OUT / "calibration.csv", index=False)
    pd.DataFrame(opt).to_csv(OUT / "operating_points.csv", index=False)
    pd.DataFrame(l35).to_csv(OUT / "secondary_cutoffs.csv", index=False)
    pd.DataFrame(dev).to_csv(OUT / "development.csv", index=False)
    auroc.to_csv(FIG / "v3_auroc.csv", index=False)
    contrasts.to_csv(FIG / "v3_contrasts.csv", index=False)
    pd.DataFrame(dev).to_csv(FIG / "v3_development.csv", index=False)
    print(auroc.round(3).to_string(index=False))
    print(contrasts.round(3).to_string(index=False))
    print(pd.DataFrame(seq).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
