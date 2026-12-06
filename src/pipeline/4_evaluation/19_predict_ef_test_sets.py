#!/usr/bin/env python3
"""Step 19. HF-ECGNet-EF predictions in the test sets and the external validation set.

Models: the HF-ECGNet-EF ensemble members, recalibration parameters and comparator models in the step 18 specification_ef.json (age–sex model,
      the measurements-only version of the conventional ECG model, conv_meas, and conv_reduced used for EchoNext).
Sets: MIMIC-Inpatient test set (test_index: heart-failure index pairs of the test-set patients; the s_new and s_new_broad subset flags come from
      the step 13 test_subsets.csv.gz),
      MIMIC-Return-visit test set (test_hf_followup), EchoNext test, and the part of EchoNext train/val usable for external validation (step 12 cache).
Labels: label = LVEF<50% (hflib.labels; label is empty for indeterminate reports, which are excluded from the statistics); label40 and label35 are
      secondary cut-offs; EchoNext also has label45, the official ≤45% flag.
Prediction columns: ecg_v3 is the HF-ECGNet-EF ensemble probability and ecg_v3_recal the recalibrated probability; reg_v3 and reg_v3_recal are
      the LVEF<50% probabilities derived from the regression output. --only <set,...> rewrites the prediction tables of the named sets only.
out: outputs/3_ef/19_predictions/{predictions/*.csv.gz, evaluation_log.json}
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
import config_core as V  # noqa: E402
from lib.core import combine as K  # noqa: E402
from hflib import labels as LAB  # noqa: E402
from hflib.cache import SupCache  # noqa: E402
from hflib.common import write_json  # noqa: E402
from hflib.train import predict  # noqa: E402

OUT = V3.S19
PRED = OUT / "predictions"
LOCK = V3.S18


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


LOCKMOD = _load_module(V3.C.step_path("18_ef_recalibration"), "s18")
U12 = _load_module(C.step_path("12_echonext_preprocessing"), "step12")   # only the EchoNext row-table and cache functions are called


# ---------------------------------------------------------------- specification and models
def load_spec() -> dict:
    return json.loads((LOCK / "specification_ef.json").read_text())


class Models:
    def __init__(self, spec, device):
        self.spec, self.device = spec, device
        self.v3 = LOCKMOD.load_states([C.ROOT / p for p in spec["members"]])
        self.comp = {k: joblib.load(C.ROOT / p) for k, p in spec["comparators"].items()}

    def score_v3(self, array, rows) -> dict:
        p, mu = predict(self.v3, array, rows, self.device)
        pe = p.mean(axis=1)
        out = {"ecg_v3": pe, "ecg_v3_recal": K.apply_logistic(self.spec["recalibration"], [K.lg(pe)])}
        if mu is not None:
            sigma = np.asarray(self.spec["regression"]["sigma_members"])
            preg = LOCKMOD.reg_prob(mu, sigma)
            out["reg_v3"] = preg
            out["reg_v3_recal"] = K.apply_logistic(self.spec["regression"]["recalibration"], [K.lg(preg)])
        return out


def comparators(m: Models, t: pd.DataFrame, full: bool) -> dict:
    out = {"age_sex": m.comp["lvef_age_sex"].predict_proba(t[["age", "sex_male"]])[:, 1]}
    out["conv_reduced"] = m.comp["lvef_conventional_reduced"].predict_proba(t[["age", "sex_male"] + V.CONV_ECG_REDUCED])[:, 1]
    if full:
        out["conv_meas"] = m.comp["lvef_conventional_full"].predict_proba(t[["age", "sex_male"] + V.CONV_ECG])[:, 1]   # measurements only; the model with diagnostic statements (conv_full) is added in step 25
    return out


# ---------------------------------------------------------------- set tables (with labels)
def echo_labels(d: pd.DataFrame) -> pd.DataFrame:
    d = d.merge(LAB.echo(), on="measurement_id", how="left", validate="many_to_one")
    d["label"], d["label40"], d["label35"] = d[V3.LABEL], d.y40, d.y35
    return d


def machine(d: pd.DataFrame) -> pd.DataFrame:
    mm = pd.read_csv(V3.S16 / "clinical" / "machine_v3.csv.gz")
    return d.merge(mm, on="study_id", how="left", validate="many_to_one")


def mimic_table(which: str, cache: SupCache) -> pd.DataFrame:
    if which == "test_index":
        d = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz")
        d = d[d.split.eq("test")].copy()
        d["age"], path = pd.to_numeric(d.admission_age), "ecg_path"
    else:
        d = pd.read_csv(V3.S13 / "hf_followup_eval_ids.csv.gz")
        d = d[d.split.eq("test")].copy()
        d["age"], path = d.age_at_ecg, "path"
        d["ecg_path"] = d.path
    d["sex_male"] = d.gender.eq("M").astype(float)
    sub = pd.read_csv(V3.S13 / "test_subsets.csv.gz")
    sub = sub[sub.set.eq(which)].drop(columns="set")
    d = d.merge(sub, on="subject_id", how="left", validate="one_to_one")
    d = d[cache.passes(d[path])].copy()
    d["row"] = cache.rows(d[path])
    return machine(d).reset_index(drop=True)


def score_mimic(m: Models, d: pd.DataFrame, cache: SupCache) -> pd.DataFrame:
    keep = ["subject_id", "label", "label40", "label35", "lvef_v2", "kind", "test_type", "age", "sex_male", "s_new", "s_new_broad"]
    out = d[[c for c in keep if c in d]].copy()
    for k, v in m.score_v3(cache.array, d.row.to_numpy()).items():
        out[k] = v
    for k, v in comparators(m, d, True).items():
        out[k] = v
    for c in ("within_index_stay", "tte", "admitted_for_hf", "ef_unknown", "icu_at_ecg"):
        if c in d:
            out[c] = d[c].to_numpy()
    return out


def score_echonext(m: Models, t: pd.DataFrame, caches: dict) -> pd.DataFrame:
    t = U12.echonext_labels(t).rename(columns={"label": "label40"})
    t["label"] = LAB.numeric_lt50(t.lvef_v2)
    out = t[["ecg_key", "label", "label40", "label35", "label45", "lvef_v2", "age", "sex_male"]].copy()
    cols = {}
    for c, g in t.groupby("cache"):
        sc = m.score_v3(caches[c], g.row.to_numpy())
        for k, v in sc.items():
            cols.setdefault(k, pd.Series(np.nan, index=t.index))
            cols[k].loc[g.index] = v
    for k, v in cols.items():
        out[k] = v.to_numpy()
    for k, v in comparators(m, t, False).items():
        out[k] = v
    return out


# ---------------------------------------------------------------- runs
def jobs(m: Models, prep: str):
    cache = SupCache(prep)
    tables, caches = U12.echonext_caches(U12.echonext_meta(), V.S12 / "cache")
    return [
        ("lvef_test_index", lambda: score_mimic(m, echo_labels(mimic_table("test_index", cache)), cache)),
        ("lvef_test_hf_followup", lambda: score_mimic(m, echo_labels(mimic_table("test_hf_followup", cache)), cache)),
        ("lvef_echonext_test", lambda: score_echonext(m, tables["echonext_test"], caches)),
        ("lvef_echonext_fresh", lambda: score_echonext(m, tables["echonext_fresh"], caches)),
    ]


def main() -> None:
    PRED.mkdir(parents=True, exist_ok=True)
    spec = load_spec()
    m = Models(spec, torch.device("cuda"))
    only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None   # recompute the named sets only; the other prediction tables are left unchanged
    log_path = OUT / "evaluation_log.json"
    written = json.loads(log_path.read_text())["sets"] if only and log_path.exists() else {}
    for name, f in jobs(m, spec["config"]["prep"]):
        if only and name not in only:
            continue
        t = f()
        nonfinite = int((~np.isfinite(t.filter(like="ecg_v3").to_numpy(float))).sum())
        if nonfinite:
            raise RuntimeError(f"{name}: {nonfinite} non-finite predictions")
        t.to_csv(PRED / f"{name}.csv.gz", index=False, compression="gzip")
        written[name] = {"rows": len(t), "label_determinable": int(t.label.notna().sum())}
        print(name, written[name], flush=True)
    write_json(log_path, {"time": dt.datetime.now().isoformat(), "label": V3.LABEL, "config": spec["config_name"], "sets": written})


if __name__ == "__main__":
    main()
