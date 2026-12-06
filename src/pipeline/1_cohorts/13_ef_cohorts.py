#!/usr/bin/env python3
"""Step 13. Dataset splits, training pools and evaluation sets for HF-ECGNet-EF.

1. Splits: patients with a heart-failure code (step-01 cohort) are split 70/15/15 by sha256(subject_id, config_ef.SPLIT_SALT); all patients
   without a heart-failure code are train.
2. Training pools (W ∈ 24h/7d/14d): all ECG–echocardiogram pairs of train patients; each ECG takes the nearest echocardiogram within the
   window that is classifiable for LVEF<50%; age ≥18; with the standardised interval [lo, hi] for interval-censored regression.
3. Evaluation sets (IDs): heart-failure index pairs and heart-failure follow-up pairs (their test parts are the MIMIC-Inpatient test set and
   the MIMIC-Return-visit test set, respectively), built with the same rules as step 07 (by calling the step-07 functions), except that
   pairs are picked only among echocardiograms classifiable for LVEF<50%; the same code is first run with ≤40% classifiability and must
   reproduce lvef_index_v2 and hf_fresh of step 07 case by case (study ID and echocardiogram ID); otherwise the step stops. Split as in item 1.
   The heart-failure index pairs of the train part are the out-of-fold evaluation rows (with labels); for validation/test only IDs and
   measurement_id are written.
4. Subset flags: s_new (test heart-failure index patients who are in neither the LVEF-EVAL nor the MORT-EVAL list of the step-08
   heldout_registry), s_new_broad (those not in the LVEF-EVAL list); the MIMIC-Return-visit test set is flagged in the same way.
5. Pretraining table: all MIMIC-IV-ECG records of train patients (age ≥18); 2% of patients, chosen by hash, are set aside for monitoring only.
6. Guard: the training pools, out-of-fold rows and pretraining table are disjoint from the validation/test patients of this step.
out: outputs/3_ef/13_cohorts/
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402  (also adds src/ to sys.path)
import config as C  # noqa: E402
import config_core as V  # noqa: E402
from lib.rawio import mimic_clinical, mimic_ecg_csv  # noqa: E402
from hflib import labels as LAB  # noqa: E402
from hflib.common import assert_trainable, fold_of, hash_unit, sha256_ids, split_of, step_module, suppress, write_json  # noqa: E402

OUT = V3.S13
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def gz(df, name):
    df.to_csv(OUT / name, index=False, compression="gzip")


def intervals(kind, lvef, upper) -> tuple[np.ndarray, np.ndarray]:
    """Report → LVEF interval (original units). Point value v: v±2.5 if a multiple of 5, otherwise v±0.5; range [a,b]; '>a' → [a,∞); '<b' → (−∞,b]."""
    kind = np.asarray(kind)
    a, b = np.asarray(lvef, float), np.asarray(upper, float)
    lo, hi = np.full(len(kind), np.nan), np.full(len(kind), np.nan)
    pt = kind == "point"
    half = np.where(np.isclose(np.mod(a, 5.0), 0.0), V3.POINT_HALF_WIDTH_5, V3.POINT_HALF_WIDTH_OTHER)
    lo[pt], hi[pt] = (a - half)[pt], (a + half)[pt]
    rg = kind == "range"
    lo[rg], hi[rg] = a[rg], b[rg]
    gt = kind == "greater_than"
    lo[gt], hi[gt] = a[gt], np.inf
    lt = kind == "less_than"
    lo[lt], hi[lt] = -np.inf, b[lt]
    return lo, hi


def standardise(v):
    return (np.asarray(v, float) - V3.REG_CENTER) / V3.REG_SCALE


def pairs(ecg: pd.DataFrame, echo: pd.DataFrame, hours: float) -> pd.DataFrame:
    common = np.intersect1d(ecg.subject_id.unique(), echo.subject_id.unique())
    a_all, b_all = ecg[ecg.subject_id.isin(common)], echo[echo.subject_id.isin(common)]
    pieces = []
    for chunk in np.array_split(common, 60):
        m = a_all[a_all.subject_id.isin(chunk)].merge(b_all[b_all.subject_id.isin(chunk)], on="subject_id")
        m["interval_h"] = ((m.measurement_datetime - m.ecg_time).dt.total_seconds() / 3600).abs()
        pieces.append(m[m.interval_h <= hours])
    p = pd.concat(pieces, ignore_index=True)
    return p.sort_values(["study_id", "interval_h", "measurement_id"]).drop_duplicates("study_id").reset_index(drop=True)


class EvalSets:
    """Heart-failure index pairs and heart-failure follow-up pairs (the source of the MIMIC-Return-visit test set): same rules and functions as step 07,
    with only "classifiable" redefined by the given label column."""

    def __init__(self, ecg: pd.DataFrame):
        self.s40 = step_module("07_cohorts_and_labels")
        self.ecg = ecg[["subject_id", "study_id", "ecg_time", "path", "age_at_ecg", "gender"]]
        self.clinical = pd.read_csv(C.S01 / "mimic_hf_clinical.csv.gz", parse_dates=["admittime", "dischtime", "deathtime", "dod"], low_memory=False)
        cand = pd.read_csv(C.S02 / "mimic_ecg_candidates.csv.gz", usecols=["subject_id", "index_hadm_id", "study_id", "ecg_time", "path"],
                           parse_dates=["ecg_time"], low_memory=False)
        self.cand = cand.rename(columns={"index_hadm_id": "hadm_id", "path": "ecg_path"})[["subject_id", "hadm_id", "study_id", "ecg_time", "ecg_path"]] \
            .drop_duplicates(["subject_id", "hadm_id", "study_id", "ecg_time"])
        v1_pre = pd.read_csv(C.S04 / "phenotype_mimic.precheck.csv.gz", usecols=["subject_id"], low_memory=False)
        self.v1_ids = set(v1_pre.subject_id)
        self.icu = mimic_clinical("icu/icustays.csv.gz", usecols=["subject_id", "intime", "outtime"], parse_dates=["intime", "outtime"])
        self._hf_adm = None

    def build(self, echo: pd.DataFrame, label: str):
        m = self.s40
        hf_ids = set(self.clinical.subject_id)
        ok = echo[echo[label].notna()]
        cols = ["subject_id", "measurement_id", "measurement_datetime", "test_type", "lvef", "lvef_upper", "kind", "lvef_v2", "y50", "y40", "y35"]
        idx = m.index_pairs(self.clinical, self.cand, ok[ok.subject_id.isin(hf_ids)][cols])
        idx["within_index_stay"] = idx.measurement_datetime.between(idx.admittime, idx.dischtime)
        idx["tte"] = idx.test_type.eq("tte")
        idx["admitted_for_hf"] = idx.hadm_id.isin(m.admitted_for_hf(set(idx.hadm_id.astype("int64"))))
        idx["ef_unknown"] = m.ef_unknown(idx, "ecg_time", ok)
        idx["icu_at_ecg"] = m.icu_at(idx, "ecg_time", self.icu)
        allp = pairs(self.ecg, ok[["subject_id", "measurement_id", "measurement_datetime"]], V.PAIR_HOURS)
        allp = allp[allp.age_at_ecg.ge(18) & allp.subject_id.isin(hf_ids)]
        first_hf = dict(zip(self.clinical.subject_id, self.clinical.admittime))
        fresh = allp[~allp.subject_id.isin(self.v1_ids | set(idx.subject_id))]
        fresh = fresh[fresh.ecg_time >= fresh.subject_id.map(first_hf)]
        fu = fresh.sort_values(["subject_id", "ecg_time", "interval_h", "measurement_id"]).drop_duplicates("subject_id")
        fu = fu[["subject_id", "study_id", "path", "ecg_time", "measurement_id", "interval_h", "age_at_ecg", "gender"]].copy()
        fu["icu_at_ecg"] = m.icu_at(fu, "ecg_time", self.icu)
        fu["ef_unknown"] = m.ef_unknown(fu, "ecg_time", ok)
        return idx.reset_index(drop=True), fu.reset_index(drop=True)

    @staticmethod
    def check_reproduces_step07(idx: pd.DataFrame, fu: pd.DataFrame) -> None:
        for name, new, key in (("lvef_index_v2", idx, ["subject_id", "study_id", "measurement_id"]),
                               ("hf_fresh", fu, ["subject_id", "study_id", "measurement_id"])):
            old = pd.read_csv(V.S07 / f"{name}.csv.gz", usecols=key + (["ef_unknown", "icu_at_ecg"] if name == "hf_fresh" else
                              ["within_index_stay", "tte", "admitted_for_hf", "ef_unknown", "icu_at_ecg"]))
            a = new[old.columns].sort_values("subject_id").reset_index(drop=True)
            b = old.sort_values("subject_id").reset_index(drop=True)
            if not (len(a) == len(b) and (a[key].astype("int64").to_numpy() == b[key].astype("int64").to_numpy()).all()
                    and all((a[c].astype(bool).to_numpy() == b[c].astype(bool).to_numpy()).all() for c in old.columns if c not in key)):
                raise RuntimeError(f"rebuilt {name} (<=40% determinable) does not reproduce step 07")
        log("evaluation sets: <=40% rebuild reproduces step 07 exactly", len(idx), len(fu))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    counts = {}
    hf_ids = np.sort(pd.read_csv(C.S01 / "mimic_hf_clinical.csv.gz", usecols=["subject_id"]).subject_id.unique())
    split = pd.DataFrame({"subject_id": hf_ids, "split": split_of(hf_ids)})
    gz(split, "split_hf_coded.csv.gz")
    held = split[split.split.ne("train")]
    gz(held[["subject_id", "split"]], "heldout_v3.csv.gz")
    counts["hf_coded_split"] = split.split.value_counts().to_dict()
    log("split", counts["hf_coded_split"])
    smap = dict(zip(split.subject_id, split.split))

    ecg = pd.concat(mimic_ecg_csv("record_list.csv", chunksize=500_000, usecols=["subject_id", "study_id", "ecg_time", "path"],
                                  parse_dates=["ecg_time"]), ignore_index=True)
    pt = mimic_clinical("hosp/patients.csv.gz", usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    ecg = ecg.merge(pt, on="subject_id", how="left")
    ecg["age_at_ecg"] = ecg.anchor_age + (ecg.ecg_time.dt.year - ecg.anchor_year)
    ecg = ecg.drop(columns=["anchor_age", "anchor_year"])
    ecg["split"] = ecg.subject_id.map(smap).fillna("train")
    ecg["hf_coded"] = ecg.subject_id.isin(set(hf_ids))

    # ---------- 5. pretraining table (also excludes the held-out patients of the mortality model: mortality validation/test and the
    # MIMIC-ED test set; both models share these pretraining weights)
    mort = pd.read_csv(C.S04 / "mortality_mimic.csv.gz", usecols=["subject_id", "split"])
    mort_held = set(mort.subject_id[mort.split.ne("train")]) | set(pd.read_csv(V.S07 / "ed_fresh.csv.gz", usecols=["subject_id"]).subject_id)
    reg0 = pd.read_csv(V.S08 / "heldout_registry.csv.gz", dtype={"id": str})
    # mortality evaluation patients in the held-out registry (including those not in the mortality cohort because of QC etc.)
    mort_held |= {int(i) for i in reg0.id[reg0.scope.eq("MORT-EVAL")]}
    gz(pd.DataFrame({"subject_id": sorted(mort_held)}), "heldout_mortality.csv.gz")
    counts["mortality_heldout"] = {"patients": len(mort_held), "not_in_v3_heldout": len(mort_held - set(held.subject_id))}
    pre = ecg[ecg.split.eq("train") & ecg.age_at_ecg.ge(18) & ~ecg.subject_id.isin(mort_held)][["subject_id", "study_id", "path"]].copy()
    pids = pre.subject_id.unique()
    mon = dict(zip(pids, hash_unit(pids, V3.MONITOR_SALT) < V3.MONITOR_FRACTION))
    pre["monitor"] = pre.subject_id.map(mon)
    assert_trainable(pre.subject_id.unique(), "pretraining table")
    gz(pre, "pretrain_records.csv.gz")
    counts["pretrain"] = {"ecgs": len(pre), "patients": int(len(pids)), "monitor_ecgs": int(pre.monitor.sum())}
    log("pretrain", counts["pretrain"])

    # ---------- 2. training pools
    echo = LAB.build_echo()
    gz(echo[["measurement_id", "y50", "y40", "y35", "lvef_v2", "kind", "test_type"]], "echo_v3.csv.gz")
    echo["measurement_datetime"] = pd.to_datetime(echo.measurement_datetime)
    echo_all = echo.copy()
    counts["echo_labels"] = {"reports": len(echo), "y50_determinable": int(echo.y50.notna().sum()), "y40_determinable": int(echo.y40.notna().sum())}
    echo = echo[echo[V3.LABEL].notna()][["subject_id", "measurement_id", "measurement_datetime", "test_type", "kind", "lvef", "lvef_upper", "lvef_v2", "y50", "y40", "y35"]]
    tr_ecg = ecg[ecg.split.eq("train") & ecg.age_at_ecg.ge(18)][["subject_id", "study_id", "ecg_time", "path", "age_at_ecg", "gender", "hf_coded"]]
    tr_echo = echo[~echo.subject_id.isin(set(held.subject_id))]
    counts["pools"] = {}
    for w, hours in V3.WINDOWS.items():
        p = pairs(tr_ecg, tr_echo, hours)
        lo, hi = intervals(p.kind, p.lvef, p.lvef_upper)
        if np.isnan(lo).any() or np.isnan(hi).any() or (lo >= hi).any():
            raise RuntimeError("Invalid LVEF interval")
        bad = ((p[V3.LABEL] == 1) & (lo >= V3.EF_CUTOFF + 2.5 + 1e-9)) | ((p[V3.LABEL] == 0) & (hi <= V3.EF_CUTOFF - 2.5 - 1e-9))
        if bad.any():
            raise RuntimeError("LVEF interval contradicts the binary label")
        p["lo"], p["hi"] = standardise(lo), standardise(hi)
        p = p.rename(columns={"path": "ecg_path"})[["subject_id", "study_id", "ecg_path", "ecg_time", "measurement_id", "interval_h", "kind",
                                                     "lvef_v2", "y50", "y40", "y35", "lo", "hi", "hf_coded", "age_at_ecg", "gender"]]
        assert_trainable(p.subject_id.unique(), f"pool {w}")
        gz(p, f"pool_{w}.csv.gz")
        n = p.groupby("subject_id").size()
        counts["pools"][w] = {"ecgs": len(p), "patients": int(len(n)), "hf_coded_patients": int(p[p.hf_coded].subject_id.nunique()),
                              "ecg_prevalence": round(float(p[V3.LABEL].mean()), 4), "ecgs_per_patient_mean": round(float(n.mean()), 2),
                              "sum_min_n_4": int(np.minimum(n, V3.K_MULTI).sum())}
        log("pool", w, counts["pools"][w])

    # ---------- 3. evaluation sets (pairs picked by LVEF<50% classifiability; step 07 is first reproduced with ≤40%)
    ev = EvalSets(ecg)
    i40, f40 = ev.build(echo_all, "y40")
    ev.check_reproduces_step07(i40, f40)
    idx, fu = ev.build(echo_all, V3.LABEL)
    old = pd.read_csv(V.S07 / "lvef_index_v2.csv.gz", usecols=["subject_id", "study_id", "measurement_id", "split"])
    idx["v2_split"], idx["split"] = idx.subject_id.map(dict(zip(old.subject_id, old.split))), idx.subject_id.map(smap)
    if idx.split.isna().any():
        raise RuntimeError("HF index patient without a v3 split")
    if idx[V3.LABEL].isna().any():
        raise RuntimeError("index pair without a determinable LVEF<50% label")
    o = old.set_index("subject_id")
    same = idx.subject_id.map(o.study_id).eq(idx.study_id) & idx.subject_id.map(o.measurement_id).eq(idx.measurement_id)
    counts["index_pairs_vs_le40_pairing"] = {"patients": len(idx), "same_pair": int(same.sum()),
                                             "new_patients": suppress(int((~idx.subject_id.isin(o.index)).sum())),
                                             "dropped_patients": suppress(len(set(o.index) - set(idx.subject_id)))}
    log("index pairs vs <=40% pairing", counts["index_pairs_vs_le40_pairing"])
    oof = idx[idx.split.eq("train") & idx[V3.LABEL].notna()].copy()
    oof["fold"] = fold_of(oof.subject_id)
    assert_trainable(oof.subject_id, "OOF rows")
    gz(oof[["subject_id", "study_id", "ecg_path", "measurement_id", "y50", "y40", "y35", "fold", "admission_age", "gender"]], "oof_rows.csv.gz")
    id_cols = ["subject_id", "hadm_id", "study_id", "ecg_path", "ecg_time", "measurement_id", "ecg_ef_interval_hours", "within_index_stay", "tte",
               "admitted_for_hf", "ef_unknown", "icu_at_ecg", "admission_age", "gender", "v2_split", "split"]
    gz(idx[idx.split.ne("train")][id_cols], "index_eval_ids.csv.gz")       # no labels
    fu["split"] = fu.subject_id.map(smap)
    gz(fu[fu.split.ne("train")], "hf_followup_eval_ids.csv.gz")           # hf_fresh itself has no labels
    counts["index_by_split"] = idx.split.value_counts().to_dict()
    counts["hf_followup_by_split"] = fu.split.value_counts().to_dict()

    # ---------- 4. subsets (ID only)
    reg = pd.read_csv(V.S08 / "heldout_registry.csv.gz", dtype={"id": str})
    lev = {int(i) for i in reg.id[reg.scope.eq("LVEF-EVAL")]}
    mev = {int(i) for i in reg.id[reg.scope.eq("MORT-EVAL")]}
    t = idx[idx.split.eq("test")]
    sub = pd.DataFrame({"subject_id": t.subject_id, "set": "test_index"})
    sub["s_new"] = ~sub.subject_id.isin(lev | mev)
    sub["s_new_broad"] = ~sub.subject_id.isin(lev)
    tf = fu[fu.split.eq("test")]
    sub2 = pd.DataFrame({"subject_id": tf.subject_id, "set": "test_hf_followup", "s_new": ~tf.subject_id.isin(lev | mev),
                         "s_new_broad": ~tf.subject_id.isin(lev)})
    subsets = pd.concat([sub, sub2], ignore_index=True)
    gz(subsets, "test_subsets.csv.gz")
    counts["subsets"] = {s: {c: int(g[c].sum()) for c in ("s_new", "s_new_broad")} for s, g in subsets.groupby("set")}
    counts["v2_split_of_v3_test_index"] = {k: suppress(v) for k, v in t.v2_split.value_counts().items()}
    counts["id_digests"] = {"split": sha256_ids(f"{a}:{b}" for a, b in zip(split.subject_id, split.split)),
                            "pretrain": sha256_ids(pre.study_id), "oof": sha256_ids(oof.subject_id)}
    log("subsets", counts["subsets"])
    write_json(OUT / "counts.json", counts)


if __name__ == "__main__":
    main()
