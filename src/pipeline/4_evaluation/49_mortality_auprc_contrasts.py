#!/usr/bin/env python3
"""Step 49. Death: paired ΔAUPRC of the clinical + ECG model minus the clinical model (Table S9).

Models: clinical + ECG model (fusion_v2) and clinical model (clin_clin_e); tasks: 90-day and 365-day mortality;
sets: MIMIC-Inpatient test set, MIMIC-ED test set.
Predictions and labels come from load() of step 27; resampling as in step 27: 2,000 outcome-stratified bootstrap resamples (strat_indices,
seed 20260806), shared by the two models, percentile CIs.
No model is fitted; the AUPRC point estimates and CIs of the two models are first checked against figures/data/performance.csv, then the
differences are written. Aggregates only.
out: figures/data/mortality_auprc_contrasts.csv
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
from lib.core.stats import auprc, strat_indices  # noqa: E402

spec = importlib.util.spec_from_file_location("s27", C.step_path("27_mortality_statistics"))
S27 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S27)
FIG = C.FIG_DATA
NEW, REF = "fusion_v2", "clin_clin_e"


def main() -> None:
    perf = pd.read_csv(FIG / "performance.csv").set_index(["task", "set", "model"])
    rows = []
    for task in S27.MORT:
        for s in ("test", "ed_fresh"):
            d = S27.load(task, s)
            d = d[d.label.notna()].reset_index(drop=True)
            y = d.label.to_numpy(int)
            idx = strat_indices(y, V.BOOT_REPS, C.SEED)
            a, b = d[NEW].to_numpy(float), d[REF].to_numpy(float)
            ba = np.array([auprc(y[i], a[i]) for i in idx]); bb = np.array([auprc(y[i], b[i]) for i in idx])
            for m, p, bs in ((NEW, a, ba), (REF, b, bb)):     # must reproduce figures/data/performance.csv
                r = perf.loc[(task, s, m)]
                got = (auprc(y, p), np.quantile(bs, .025), np.quantile(bs, .975))
                if max(abs(got[0] - r.auprc), abs(got[1] - r.auprc_ci_low), abs(got[2] - r.auprc_ci_high)) > 1e-9:
                    raise RuntimeError(f"AUPRC does not reproduce {task} {s} {m}: {got} vs {r.auprc, r.auprc_ci_low, r.auprc_ci_high}")
            dd = ba - bb
            rows.append({"task": task, "set": s, "model": NEW, "reference": REF, "n": len(y), "events": int(y.sum()),
                         "auprc_model": auprc(y, a), "auprc_reference": auprc(y, b), "delta": auprc(y, a) - auprc(y, b),
                         "ci_low": float(np.quantile(dd, .025)), "ci_high": float(np.quantile(dd, .975))})
    out = pd.DataFrame(rows)
    out.to_csv(FIG / "mortality_auprc_contrasts.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
