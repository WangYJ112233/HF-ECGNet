#!/usr/bin/env python3
"""Step 48. Paired ΔAUROC in the subgroup and sensitivity analyses (Figure S4).

LVEF<50%: HF-ECGNet-EF (ecg_v3) minus the conventional ECG model (conv_full), subsets and resampling as in step 30;
death (90 days, 365 days): clinical + ECG model (fusion_v2) minus clinical model (clin_clin_e), subsets and resampling as in step 27.
2,000 outcome-stratified bootstrap resamples per subset (strat_indices, seed 20260806), shared by the two models.
Post-discharge death (patients discharged alive, counted from the time of discharge): the 365-day label pd365 comes from the prediction tables;
the 90-day label pd90 is computed in this step by the same rule (empty for in-hospital deaths),
and its AUROC rows (same format as the sensitivity analyses of step 27) are written to figures/data/sensitivity.csv.
No model is fitted; the AUROCs of the two models are first checked against figures/data/strata.csv and sensitivity.csv, then the differences are
written. Aggregates only.
out: figures/data/subgroup_contrasts.csv
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # src/
sys.path.insert(0, str(HERE.parents[1]))
import config as C  # noqa: E402
import config_core as V  # noqa: E402
import config_ef as V3  # noqa: E402
from lib.core.stats import auc, strat_indices  # noqa: E402


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S30 = _module(C.step_path("30_ef_figure_data"), "s30")
S27 = _module(C.step_path("27_mortality_statistics"), "s27")
FIG = C.FIG_DATA
MIN_N = 100
SENS_MODELS = ("ecg_v2", "fusion_v2", "clin_clin_e", "conv_full")


def post_discharge(t: pd.DataFrame, horizon: int) -> np.ndarray:
    """Death within horizon days after discharge among patients discharged alive; empty for in-hospital deaths (same rule as pd365)."""
    best = pd.read_csv(C.S02 / "mimic_clinical_best_ecg.csv.gz", usecols=["subject_id", "dischtime", "deathtime", "dod"], low_memory=False).set_index("subject_id")
    b = best.loc[t.subject_id]
    disch, inhosp = pd.to_datetime(b.dischtime, format="mixed").to_numpy(), b.deathtime.notna().to_numpy()
    dod = (pd.to_datetime(b.dod, format="mixed").dt.normalize() + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)).to_numpy()
    days = (dod - disch) / np.timedelta64(1, "D")
    y = np.where(np.isnan(days), 0.0, (days <= horizon).astype(float))
    y[inhosp | (days < 0)] = np.nan
    return y


def sens_rows(rows, name, task, s, d, label):
    """AUROC and 95% CI of each model (same resampling as contrast)."""
    d = d[d[label].notna()]
    y = d[label].to_numpy(int)
    if len(y) < MIN_N or y.sum() < 10 or (len(y) - y.sum()) < 10:
        return
    idx = strat_indices(y, V.BOOT_REPS, C.SEED)
    for m in [m for m in SENS_MODELS if m in d]:
        p = d[m].to_numpy(float)
        a = np.array([auc(y[i], p[i]) for i in idx])
        rows.append({"analysis": name, "task": task, "set": s, "model": m, "n": len(y), "events": int(y.sum()),
                     "auroc": auc(y, p), "ci_low": float(np.quantile(a, .025)), "ci_high": float(np.quantile(a, .975))})


def contrast(rows, name, task, s, d, new, ref, reps, label="label"):
    d = d[d[label].notna()]
    y = d[label].to_numpy(int)
    if len(y) < MIN_N or y.sum() < 10 or (len(y) - y.sum()) < 10 or new not in d or ref not in d:
        return
    idx = strat_indices(y, reps, C.SEED)
    a, b = d[new].to_numpy(float), d[ref].to_numpy(float)
    dd = np.array([auc(y[i], a[i]) - auc(y[i], b[i]) for i in idx])
    rows.append({"analysis": name, "task": task, "set": s, "model": new, "reference": ref, "n": len(y), "events": int(y.sum()),
                 "auroc_model": auc(y, a), "auroc_reference": auc(y, b), "delta": auc(y, a) - auc(y, b),
                 "ci_low": float(np.quantile(dd, .025)), "ci_high": float(np.quantile(dd, .975))})


def main() -> None:
    rows = []
    # LVEF (same subsets as step 30)
    tabs = S30.sets()
    t = tabs["test"]
    contrast(rows, "S3 index-stay echo only", "lvef", "test", t[t.within_index_stay.astype(bool)], "ecg_v3", "conv_full", V3.BOOT_REPS)
    contrast(rows, "S3 TTE only", "lvef", "test", t[t.tte.astype(bool)], "ecg_v3", "conv_full", V3.BOOT_REPS)
    for flag in ("admitted_for_hf", "ef_unknown", "icu_at_ecg"):
        for val in (True, False):
            contrast(rows, f"{flag}={val}", "lvef", "test", t[t[flag].astype(bool) == val], "ecg_v3", "conv_full", V3.BOOT_REPS)
    f = tabs["hf_fresh"]
    for flag in ("ef_unknown", "icu_at_ecg"):
        for val in (True, False):
            contrast(rows, f"{flag}={val}", "lvef", "hf_fresh", f[f[flag].astype(bool) == val], "ecg_v3", "conv_full", V3.BOOT_REPS)
    # death (same subsets as step 27)
    for task in S27.MORT:
        t = S27.load(task, "test")
        contrast(rows, "S6 excluding post-discharge baselines", task, "test", t[~t.post_discharge_baseline.astype(bool)], "fusion_v2", "clin_clin_e", V.BOOT_REPS)
        for flag in ("admitted_for_hf", "ef_unknown", "icu_at_ecg"):
            for val in (True, False):
                contrast(rows, f"{flag}={val}", task, "test", t[t[flag].astype(bool) == val], "fusion_v2", "clin_clin_e", V.BOOT_REPS)
        t = S27.load(task, "ed_fresh")
        for flag in ("admitted_for_hf", "ef_unknown"):
            for val in (True, False):
                contrast(rows, f"{flag}={val}", task, "ed_fresh", t[t[flag].astype(bool) == val], "fusion_v2", "clin_clin_e", V.BOOT_REPS)
    for s in ("test", "ed_fresh"):
        contrast(rows, "S9 365-d death after discharge (discharged alive)", "mortality_365d", s, S27.load("mortality_365d", s), "fusion_v2", "clin_clin_e", V.BOOT_REPS, label="pd365")
    name90, sens90 = "S9 90-d death after discharge (discharged alive)", []
    for s in ("test", "ed_fresh"):
        t = S27.load("mortality_90d", s)
        t = t.assign(pd90=post_discharge(t, 90))
        sens_rows(sens90, name90, "mortality_90d", s, t, "pd90")
        contrast(rows, name90, "mortality_90d", s, t, "fusion_v2", "clin_clin_e", V.BOOT_REPS, label="pd90")
    sens = pd.read_csv(FIG / "sensitivity.csv")
    pd.concat([sens[sens.analysis.ne(name90)], pd.DataFrame(sens90)], ignore_index=True).to_csv(FIG / "sensitivity.csv", index=False)
    out = pd.DataFrame(rows)
    # the AUROCs must reproduce figures/data/strata.csv and sensitivity.csv
    ref = pd.concat([pd.read_csv(FIG / "strata.csv"), pd.read_csv(FIG / "sensitivity.csv")])
    ref = ref[ref.model.notna()].set_index(["analysis", "task", "set", "model"]).auroc
    for _, r in out.iterrows():
        for m, col in ((r.model, "auroc_model"), (r.reference, "auroc_reference")):
            k = (r.analysis, r.task, r.set, m)
            if k not in ref.index or abs(ref[k] - r[col]) > 1e-9:
                raise RuntimeError(f"AUROC does not reproduce {k}: {r[col]} vs {ref.get(k)}")
    out.to_csv(FIG / "subgroup_contrasts.csv", index=False)
    print(out[["analysis", "task", "set", "n", "auroc_reference", "auroc_model", "delta", "ci_low", "ci_high"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
