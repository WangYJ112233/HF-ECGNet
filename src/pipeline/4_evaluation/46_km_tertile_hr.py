#!/usr/bin/env python3
"""Step 46. Hazard ratios between the three groups of the 365-day survival curves (Figure 5C).

Groups, time and events are exactly those of the KM curves of step 27: the prediction of the clinical + ECG model is split at the validation-set
tertile cut-offs into low, intermediate and high groups,
and follow-up is truncated at 365 days.
One Cox regression per set (MIMIC-Inpatient test set, MIMIC-ED test set), with the three groups as a categorical variable and
the low-risk group as reference; no further adjustment (the model that defines the groups already contains the clinical variables).
Summary statistics only.
out: outputs/2_core/46_km_tertile_hr/km_tertile_hr.csv; figures/data/km_tertile_hr.csv
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C  # noqa: E402
import config_core as V  # noqa: E402

OUT = V.V2 / "46_km_tertile_hr"
PRED = C.ROOT / "outputs" / "2_core" / "22_mortality_evaluation" / "predictions"
FIG = C.ROOT / "figures" / "data"


def main() -> None:
    from lifelines import CoxPHFitter
    OUT.mkdir(parents=True, exist_ok=True)
    cuts = json.loads((V.S22 / "specification.json").read_text())["mortality_365d"]["fusion_tertile_cuts"]
    km = pd.read_csv(FIG / "km.csv").groupby(["set", "tertile"]).n.first()
    rows = []
    for s in ("test", "ed_fresh"):
        d = pd.read_csv(PRED / f"mortality_365d_{s}.csv.gz", usecols=["days_ecg_to_death", "days_ecg_to_followup_end", "fusion_v2"])
        time_ = np.minimum(d.days_ecg_to_death.fillna(np.inf), d.days_ecg_to_followup_end).clip(upper=365)
        event = d.days_ecg_to_death.notna() & d.days_ecg_to_death.le(365) & d.days_ecg_to_death.le(d.days_ecg_to_followup_end.fillna(np.inf))
        g = np.digitize(d.fusion_v2, cuts)
        for k in range(3):
            if int((g == k).sum()) != int(km[(s, k + 1)]):
                raise RuntimeError(f"{s}: tertile {k + 1} size differs from km.csv")
        t = pd.DataFrame({"time": time_.to_numpy(float), "event": event.to_numpy(int), "middle": (g == 1).astype(float), "high": (g == 2).astype(float)})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = CoxPHFitter().fit(t, "time", "event")
        for grp in ("middle", "high"):
            r = m.summary.loc[grp]
            rows.append({"set": s, "group": grp, "n": int((g == (1 if grp == "middle" else 2)).sum()), "n_low": int((g == 0).sum()),
                         "hr": float(np.exp(r["coef"])), "hr_ci_low": float(np.exp(r["coef lower 95%"])), "hr_ci_high": float(np.exp(r["coef upper 95%"]))})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "km_tertile_hr.csv", index=False)
    out.to_csv(FIG / "km_tertile_hr.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
