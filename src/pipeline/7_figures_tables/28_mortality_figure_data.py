#!/usr/bin/env python3
"""Step 28. Plot data for the mortality analysis (aggregates only; cells with fewer than 10 patients are not exported).

Taken from the statistical outputs of Step 27 and the predictions and parameters of Step 22; no estimate is recomputed. The LVEF rows are written to the same
files by Step 30.
table1.csv is the descriptive summary of each evaluation set.
out: figures/data/*.csv (the plotting scripts read only from here)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C
import config_core as V

OUT = C.FIG_DATA
NOT_MODELS = {"ecg_key"}  # identifier column that step 27 picks up when it selects model columns by the prefix "ecg"; not a model, not exported


def exported(d: pd.DataFrame) -> pd.DataFrame:
    keep = pd.Series(True, index=d.index)
    if "model" in d:
        keep &= ~d.model.isin(NOT_MODELS)
    if "n" in d:  # Rows with fewer than 10 patients are not exported
        keep &= ~(pd.to_numeric(d.n, errors="coerce") < 10)
    return d[keep]


def table1(task: str, s: str, d: pd.DataFrame) -> dict:
    """Descriptive summary of an evaluation set (aggregates only)."""
    age = d.age.dropna()
    row = {"task": task, "set": s, "n": len(d), "events": int(d.label.sum()), "event_rate": d.label.mean(),
           "age_median": age.median(), "age_q1": age.quantile(.25), "age_q3": age.quantile(.75), "male_pct": 100 * d.sex_male.mean()}
    if "lvef_v2" in d:
        ef = pd.to_numeric(d.lvef_v2, errors="coerce").dropna()
        row.update(lvef_median=ef.median(), lvef_q1=ef.quantile(.25), lvef_q3=ef.quantile(.75))
    return row


TABLE1_COLUMNS = ["task", "set", "n", "events", "event_rate", "age_median", "age_q1", "age_q3", "male_pct", "lvef_median", "lvef_q1", "lvef_q3"]


def roc_points(y, p, n=200):
    fpr, tpr, _ = roc_curve(y, p)
    grid = np.linspace(0, 1, n)
    return pd.DataFrame({"fpr": grid, "tpr": np.interp(grid, fpr, tpr)})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ("performance", "contrasts", "fixed_sequence", "calibration", "calibration_deciles", "operating_points",
              "decision_curve", "km", "sensitivity", "strata"):
        exported(pd.read_csv(V.S27 / f"{f}.csv")).to_csv(OUT / f"{f}.csv", index=False)
    rocs, t1 = [], []
    for task in ("mortality_365d", "mortality_90d"):
        for s in ("test", "ed_fresh"):
            d = pd.read_csv(V.S22 / "predictions" / f"{task}_{s}.csv.gz", low_memory=False)
            d = d[d.label.notna()]
            t1.append(table1(task, s, d))
            for m in [m for m in ("fusion_v2", "clin_clin_e", "ecg_v2") if m in d]:
                rocs.append(roc_points(d.label.astype(int), d[m]).assign(task=task, set=s, model=m))
    pd.concat(rocs).to_csv(OUT / "roc_curves.csv", index=False)
    t1 = pd.DataFrame(t1).reindex(columns=TABLE1_COLUMNS)                 # The LVEF columns are filled into the LVEF rows by Step 30
    t1 = t1[t1.n.ge(10)]
    t1["events"] = t1.events.where(t1.events.ge(10))
    t1.to_csv(OUT / "table1.csv", index=False)
    counts = json.loads((V.S07 / "counts.json").read_text())
    rows = [{"task": "mortality", "set": "Training (ECGs)", "n": counts["mortality_multi_ecg"]["ecgs"]},
            {"task": "mortality", "set": "Training (patients)", "n": counts["mortality_multi_ecg"]["patients"]}]
    spec = json.loads((V.S22 / "specification.json").read_text())
    for t in ("mortality_90d", "mortality_365d"):
        rows.append({"task": t, "set": "MIMIC validation", "n": spec[t]["validation_n"], "events": spec[t]["validation_events"]})
    pf = pd.read_csv(V.S27 / "performance.csv")
    ev = pf[pf.model.eq("ecg_v2")][["task", "set", "n", "events"]].drop_duplicates(["task", "set"])
    for r in ev.itertuples():
        rows.append({"task": r.task, "set": r.set, "n": int(r.n), "events": None if pd.isna(r.events) else int(r.events)})
    flow = exported(pd.DataFrame(rows))
    flow["events"] = flow.events.where(flow.events.isna() | flow.events.ge(10))
    flow["n"] = flow.n.where(flow.n.ge(10))
    flow.to_csv(OUT / "datasets.csv", index=False)
    print("figure data written", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
