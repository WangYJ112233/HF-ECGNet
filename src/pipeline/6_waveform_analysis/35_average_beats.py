#!/usr/bin/env python3
"""Step 35. Average beats by classification result.

The 12-lead median beat of each ECG in the MIMIC-Inpatient test set (z-scores, from 300 ms before to 500 ms after the R peak; delineation
from step 33, beats.py) is assigned to one of four groups, true positive, false negative, false positive and true negative, at the 90% sensitivity
threshold (step 18, recalibrated probability 0.242) and averaged sample by sample; age, sex, conventional measurements and machine diagnostic
statement flags (regexes of step 34) are also compared across the four groups. Only the step 19 predictions are read; the model is not called.
out: outputs/3_ef/35_average_beats/; figures/data/{average_beats,error_groups}.csv (aggregates only; cells with fewer than 10 patients are not exported).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
from hflib import beats as B  # noqa: E402
from hflib.cache import SupCache  # noqa: E402
from hflib.common import write_json  # noqa: E402
from hflib.lock import load_spec  # noqa: E402

OUT = V3.V3 / "35_average_beats"
FIG = C.ROOT / "figures" / "data"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
GROUPS = {"TP": "True positive", "FN": "False negative", "FP": "False positive", "TN": "True negative"}


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S33 = _module(V3.C.step_path("33_shapley"), "s33")
S34 = _module(V3.C.step_path("34_known_findings"), "s34")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = load_spec()
    cache = SupCache(spec["config"]["prep"])
    t = S33.mimic_test(cache)
    dl = np.load(V3.V3 / "33_shapley" / "delineation.npz")
    mb, nbeat = dl["median_beat"], dl["n_full_beats"]
    if len(mb) != len(t):
        raise RuntimeError("delineation rows do not match the test table")
    for k in range(5):                                                  # row-order check: recompute the first 5 ECGs
        d = B.delineate(np.asarray(cache.array[t.row[k]], dtype=np.float32), t.loc[k, S33.MACHINE_COLS].to_dict())
        if not np.allclose(d["median_beat"], mb[k], equal_nan=True, atol=1e-4):
            raise RuntimeError("delineation.npz is not aligned with the test table")
    pred = pd.read_csv(V3.S19 / "predictions" / "lvef_test_index.csv.gz", usecols=["subject_id", "ecg_v3_recal", "age", "sex_male"])
    t = t.merge(pred, on="subject_id", how="left", validate="one_to_one")
    thr = spec["thresholds"]["sens90"]
    pos = t.ecg_v3_recal.to_numpy() >= thr
    y = t.label.to_numpy().astype(int) == 1
    grp = np.select([y & pos, y & ~pos, ~y & pos, ~y & ~pos], list(GROUPS), "")
    ok = nbeat > 0
    ms = (np.arange(B.PRE + B.POST) - B.PRE) / B.MS
    beats = []
    for g, lab in GROUPS.items():
        sel = (grp == g) & ok
        if sel.sum() < 10:
            continue
        x = mb[sel].astype(np.float64)
        mean, se = x.mean(axis=0), x.std(axis=0, ddof=1) / np.sqrt(sel.sum())
        for j, lead in enumerate(LEADS):
            beats.append(pd.DataFrame({"group": lab, "lead": lead, "time_ms": ms, "mean": mean[j], "se": se[j], "n": int(sel.sum())}))
    beats = pd.concat(beats, ignore_index=True)

    mm = pd.read_csv(V3.S16 / "clinical" / "machine_v3.csv.gz")
    t = t.merge(mm, on="study_id", how="left", validate="many_to_one").merge(S34.machine_reports(t.study_id), on="study_id", how="left", validate="one_to_one")
    rows = []
    for g, lab in GROUPS.items():
        sel = grp == g
        n = int(sel.sum())
        rows.append({"group": lab, "variable": "n", "kind": "count", "value": n if n >= 10 else np.nan})
        for c, name in (("age", "Age"), ("ecg_HR", "Heart rate"), ("ecg_QRS", "QRS duration"), ("ecg_QTc", "QTc (Bazett)"), ("ecg_PR", "PR interval")):
            v = t.loc[sel, c].dropna()
            rows.append({"group": lab, "variable": name, "kind": "median", "value": float(v.median()) if len(v) >= 10 else np.nan,
                         "q25": float(v.quantile(.25)) if len(v) >= 10 else np.nan, "q75": float(v.quantile(.75)) if len(v) >= 10 else np.nan})
        for c, name in [("sex_male", "Male sex")] + [(f"flag_{k}", v[0]) for k, v in S34.FLAGS.items()]:
            k = int(t.loc[sel, c].sum())
            rows.append({"group": lab, "variable": name, "kind": "percent", "count": k if k >= 10 else np.nan,
                         "value": 100 * k / n if (k >= 10 and n >= 10) else np.nan})
    err = pd.DataFrame(rows)
    small = lambda k: k if k >= 10 else "<10"  # noqa: E731
    summary = {"threshold_sens90": thr, "groups": {GROUPS[g]: small(int((grp == g).sum())) for g in GROUPS},
               "ecgs_without_full_beat": small(int((~ok).sum()))}
    beats.to_csv(OUT / "average_beats.csv", index=False)
    err.to_csv(OUT / "error_groups.csv", index=False)
    write_json(OUT / "summary.json", summary)
    beats.to_csv(FIG / "average_beats.csv", index=False)
    err.to_csv(FIG / "error_groups.csv", index=False)
    print(summary)
    print(err.pivot_table(index="variable", columns="group", values="value", sort=False).round(1).to_string())


if __name__ == "__main__":
    main()
