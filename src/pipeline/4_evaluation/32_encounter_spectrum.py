#!/usr/bin/env python3
"""Step 32. Performance of HF-ECGNet-EF across encounter populations (Table S5, Figure 2F).

Pairing: the same rule as the training pool (for each ECG, the nearest echocardiogram within ±24 h with determinable LVEF<50%, age ≥18, any
     admission, any diagnosis); checked first: the same rule, applied to the training-set patients, reproduces the ±24 h training pool of
     step 13 record by record (study IDs and echocardiogram IDs).
Patients: only the validation- and test-set patients of HF-ECGNet-EF (not used in training; the heldout_v3 list of step 13). All of them have a
     heart-failure code, so they are stratified by encounter (whether the admission containing the ECG carries a heart-failure code, outside
     any admission, before the first heart-failure admission).
Waveforms: the same decoding (−32768 treated as missing) and preprocessing as the model; ECGs already in the supervised cache of step 14 are read
     directly, the others are decoded and quality-controlled by the same procedure into this step's own cache.
Model: the HF-ECGNet-EF ensemble in the step 18 specification_ef.json (raw ensemble probability); for ECGs already scored in step 19, the recomputed
     probability must agree with step 19 (tolerance 1e-3).
Statistics: ECG level, cluster bootstrap by patient (stratified by whether the patient has any positive); patient level, the ECG with the shortest
     interval per patient (stratified by outcome); 2,000 resamples each, seed 20260806;
     case-mix standardization: reweighting by LVEF band (<30/30–39/40–49/≥50) to the band distribution of the paired pool used to train
     HF-ECGNet-EF (pool_<W>, ±7 d) and of the patients without a heart-failure code within it.
out: outputs/3_ef/32_spectrum/{performance.csv, lvef_distribution.csv, casemix.csv, summary.json, cache/};
     figures/data/{spectrum_performance.csv, spectrum_lvef.csv} (written in full, with the columns fixed to FIG_COLUMNS)
Aggregates only; cells <10 are not exported.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
import config_core as V  # noqa: E402
from lib.rawio import mimic_clinical, mimic_ecg_csv  # noqa: E402
from lib.core import spectrum as SP  # noqa: E402
from lib.core.stats import auc, auprc, strat_indices  # noqa: E402
from lib.core.survival import weighted_auc  # noqa: E402
from hflib.cache import SupCache  # noqa: E402
from hflib.common import heldout, suppress, write_json  # noqa: E402
from hflib import labels as LAB  # noqa: E402
from hflib.lock import load_spec  # noqa: E402
from hflib.train import predict  # noqa: E402

OUT = V3.V3 / "32_spectrum"
SEED, REPS = C.SEED, V3.BOOT_REPS
BANDS = ["<30", "30-39", "40-49", ">=50"]
T0 = time.time()


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m          # the process pool must be able to find the worker function by name
    spec.loader.exec_module(m)
    return m


S13 = _module(V3.C.step_path("13_ef_cohorts"), "s13")                  # pairs (the same function as the training pool)
S14 = _module(V3.C.step_path("14_ef_cache"), "s14")                    # build (decoding, QC, preprocessing)


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def all_pairs() -> pd.DataFrame:
    echo = LAB.build_echo()
    echo["measurement_datetime"] = pd.to_datetime(echo.measurement_datetime)
    echo = echo[echo[V3.LABEL].notna()][["subject_id", "measurement_id", "measurement_datetime", "test_type", "kind", "lvef", "lvef_upper", "lvef_v2", "y50", "y40", "y35"]]
    ecg = pd.concat(mimic_ecg_csv("record_list.csv", chunksize=500_000, usecols=["subject_id", "study_id", "ecg_time", "path"],
                                  parse_dates=["ecg_time"]), ignore_index=True)
    pt = mimic_clinical("hosp/patients.csv.gz", usecols=["subject_id", "anchor_age", "anchor_year"])
    ecg = ecg.merge(pt, on="subject_id", how="left")
    ecg["age_at_ecg"] = ecg.anchor_age + (ecg.ecg_time.dt.year - ecg.anchor_year)
    ecg = ecg[ecg.age_at_ecg.ge(18)][["subject_id", "study_id", "ecg_time", "path", "age_at_ecg"]]
    return S13.pairs(ecg, echo, V3.EVAL_PAIR_HOURS)


def cluster_indices(groups: np.ndarray, y: np.ndarray, reps: int, seed: int):
    """Cluster bootstrap by patient, stratified by whether the patient has any positive (defined in this module for use by the worker processes)."""
    codes, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    ptr = np.r_[0, np.cumsum(np.bincount(inv))]
    anypos = np.bincount(inv, weights=y) > 0
    rng = np.random.default_rng(seed)
    pos_p, neg_p = np.flatnonzero(anypos), np.flatnonzero(~anypos)
    out = []
    for _ in range(reps):
        pick = np.concatenate([rng.choice(neg_p, len(neg_p)), rng.choice(pos_p, len(pos_p))])
        out.append(np.concatenate([order[ptr[p]:ptr[p + 1]] for p in pick]))
    return out


def one_per_patient(d: pd.DataFrame) -> pd.DataFrame:
    return d.sort_values(["subject_id", "interval_h", "ecg_time", "study_id"]).drop_duplicates("subject_id")


def summarise(name, level, d, idx) -> dict:
    y, p = d.label.to_numpy(int), d.ecg_v3.to_numpy(float)
    row = {"stratum": name, "level": level, "n_ecgs": suppress(len(d)), "n_patients": suppress(d.subject_id.nunique()),
           "events": suppress(int(y.sum())), "event_rate": float(y.mean())}
    if len(d) < 100 or y.sum() < 10 or (1 - y).sum() < 10:
        return row | {"note": "too few to analyse"}
    A = np.array([auc(y[i], p[i]) for i in idx])
    P = np.array([auprc(y[i], p[i]) for i in idx])
    v = pd.to_numeric(d.lvef_v2, errors="coerce")
    return row | {"auroc": auc(y, p), "auroc_ci_low": float(np.quantile(A, .025)), "auroc_ci_high": float(np.quantile(A, .975)),
                  "auprc": auprc(y, p), "auprc_ci_low": float(np.quantile(P, .025)), "auprc_ci_high": float(np.quantile(P, .975)),
                  "lvef_median": float(v.median()), "lvef_q1": float(v.quantile(.25)), "lvef_q3": float(v.quantile(.75)),
                  "lvef_numeric_n": suppress(int(v.notna().sum()))}


FIG_COLUMNS = {"spectrum_performance.csv": ["stratum", "level", "n_ecgs", "n_patients", "events", "event_rate", "auroc", "auroc_ci_low", "auroc_ci_high",
                                            "auprc", "auprc_ci_low", "auprc_ci_high", "lvef_median", "lvef_q1", "lvef_q3", "lvef_numeric_n"],
               "spectrum_lvef.csv": ["stratum", "band", "n", "share", "target", "auroc_standardised", "ci_low", "ci_high"]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    spec = load_spec()
    held = heldout()
    allp = all_pairs()
    pool = pd.read_csv(V3.S13 / "pool_24h.csv.gz", usecols=["subject_id", "study_id", "measurement_id"])
    split = pd.read_csv(V3.S13 / "split_hf_coded.csv.gz")
    mine = allp[~allp.subject_id.isin(held)][["subject_id", "study_id", "measurement_id"]]
    a, b = mine.sort_values("study_id").to_numpy(np.int64), pool.sort_values("study_id").to_numpy(np.int64)
    if a.shape != b.shape or not (a == b).all():
        raise RuntimeError("re-derived pairing does not reproduce the v3 ±24 h training pool")
    log("pairs", len(allp), "v3 ±24 h training pool reproduced:", len(pool))
    d = allp[allp.subject_id.isin(held)].copy()
    train_ids = set(pd.read_csv(V3.S13 / f"pool_{spec['config']['W']}.csv.gz", usecols=["subject_id"]).subject_id)
    if set(d.subject_id) & train_ids:
        raise RuntimeError("evaluation pairs contain training patients")
    hf_ids = set(split.subject_id)
    held_not_hf = len(set(d.subject_id) - hf_ids)
    fu = set(pd.read_csv(V3.S13 / "hf_followup_eval_ids.csv.gz", usecols=["subject_id"]).subject_id)
    sp = dict(zip(split.subject_id, split.split))
    d["source"] = np.where(d.subject_id.isin(fu), "hf_followup", d.subject_id.map(sp).fillna("other"))
    d = SP.encounter(d)
    d["band"] = SP.band(d).to_numpy()
    d["label"] = d[V3.LABEL].astype(int)
    log("held-out pairs", len(d), "patients", d.subject_id.nunique(), "without HF code:", held_not_hf)

    # ---- waveforms (the model's decoder and preprocessing) and QC
    cache = SupCache(spec["config"]["prep"])
    paths = d.path.astype(str).to_numpy()
    in61 = np.array([p in cache.row for p in paths])
    missing = sorted(set(paths[~in61]))
    (OUT / "cache").mkdir(exist_ok=True)
    prep = spec["config"]["prep"]
    arr_path, idx_path = OUT / "cache" / f"spectrum_{prep}.npy", OUT / "cache" / f"spectrum_index_{prep}.csv.gz"
    if arr_path.exists() and idx_path.exists() and set(pd.read_csv(idx_path).path.astype(str)) == set(missing):
        idx2 = pd.read_csv(idx_path)
    else:
        for p in (arr_path, idx_path):
            p.unlink(missing_ok=True)
        idx2, _ = S14.build(missing, [spec["config"]["prep"]], [arr_path])
        idx2.to_csv(idx_path, index=False, compression="gzip")
    arr2 = np.load(arr_path, mmap_mode="r")
    row2, qc2 = dict(zip(idx2.path.astype(str), idx2.cache_row)), dict(zip(idx2.path.astype(str), idx2.qc_pass))
    d["qc_pass"] = [cache.qc[p] if p in cache.row else bool(qc2[p]) for p in paths]
    n_before = len(d)
    d = d[d.qc_pass].reset_index(drop=True)
    log("in step-14 cache", int(in61.sum()), "decoded here", len(missing), "QC excluded", n_before - len(d))

    # ---- HF-ECGNet-EF ensemble (members listed in specification_ef.json)
    states = [torch.load(C.ROOT / p, map_location="cpu", weights_only=False)["state_dict"] for p in spec["members"]]
    device = torch.device("cuda")
    paths = d.path.astype(str).to_numpy()
    a = np.array([p in cache.row for p in paths])
    prob = np.empty(len(d))
    prob[a] = predict(states, cache.array, cache.rows(paths[a]), device)[0].mean(axis=1)
    if (~a).any():
        prob[~a] = predict(states, arr2, np.array([row2[p] for p in paths[~a]], dtype=np.int64), device)[0].mean(axis=1)
    d["ecg_v3"] = prob
    drift = {}
    for name, f, col in (("test_index", "index_eval_ids", "ecg_path"), ("test_hf_followup", "hf_followup_eval_ids", "path")):
        ids = pd.read_csv(V3.S13 / f"{f}.csv.gz", usecols=["subject_id", "study_id", "split"])
        pred = pd.read_csv(V3.S19 / "predictions" / f"lvef_{name}.csv.gz", usecols=["subject_id", "ecg_v3"])
        ref = pred.merge(ids[ids.split.eq("test")], on="subject_id")
        r = dict(zip(ref.study_id, ref.ecg_v3))
        hit = d.study_id.isin(r)
        diff = np.abs(d.loc[hit, "ecg_v3"].to_numpy() - d.loc[hit, "study_id"].map(r).to_numpy())
        drift[name] = {"matched_ecgs": int(hit.sum()), "max_abs_diff": float(diff.max())}
        if diff.max() > 1e-3:
            raise RuntimeError(f"{name}: recomputed probabilities differ from step 19 by {diff.max():.2e}")
    log("step-19 agreement", drift)

    # ---- strata
    strata = {"all": d.index == d.index, "hf_admission": d.encounter.eq("hf_admission"),
              "no_hf_code_at_encounter": ~d.encounter.eq("hf_admission"), "non_hf_admission": d.encounter.eq("non_hf_admission"),
              "no_admission": d.encounter.eq("no_admission"), "before_first_hf_admission": d.before_first_hf.astype(bool),
              "source_validation": d.source.eq("validation"), "source_test": d.source.eq("test"), "source_hf_followup": d.source.eq("hf_followup")}

    def run(name, mask):
        x = d[mask].reset_index(drop=True)
        if len(x) < 100:
            return [{"stratum": name, "level": "ecg", "n_ecgs": suppress(len(x)), "note": "too few to analyse"}]
        u = one_per_patient(x).reset_index(drop=True)
        return [summarise(name, "ecg", x, cluster_indices(x.subject_id.to_numpy(), x.label.to_numpy(), REPS, SEED)),
                summarise(name, "patient", u, strat_indices(u.label.to_numpy(), REPS, SEED))]

    perf = pd.DataFrame([r for rows in Parallel(n_jobs=6)(delayed(run)(k, m) for k, m in strata.items()) for r in rows])
    perf.to_csv(OUT / "performance.csv", index=False)

    # ---- LVEF distribution and case-mix standardisation
    dist = []
    for name, mask in strata.items():
        x = d[mask]
        for b_ in BANDS:
            k = int(x.band.eq(b_).sum())
            dist.append({"stratum": name, "band": b_, "n": suppress(k), "share": k / max(int(x.band.notna().sum()), 1) if k >= 10 else np.nan})
    tp = pd.read_csv(V3.S13 / f"pool_{spec['config']['W']}.csv.gz", usecols=["subject_id", "measurement_id", "kind", "lvef_v2", V3.LABEL, "hf_coded"])
    echo = pd.read_csv(V.S07 / "echo_v2.csv.gz", usecols=["measurement_id", "lvef", "lvef_upper"])
    tp = tp.merge(echo, on="measurement_id", how="left", validate="many_to_one")
    tp["band"] = SP.band(tp).to_numpy()
    targets = {"training_pool_all": tp, "training_pool_no_hf_code": tp[~tp.hf_coded.astype(bool)]}
    for name, x in targets.items():
        for b_ in BANDS:
            k = int(x.band.eq(b_).sum())
            dist.append({"stratum": name, "band": b_, "n": suppress(k), "share": k / int(x.band.notna().sum())})
    dist = pd.DataFrame(dist)
    dist.to_csv(OUT / "lvef_distribution.csv", index=False)
    x = d[d.band.notna()].reset_index(drop=True)
    idx = cluster_indices(x.subject_id.to_numpy(), x.label.to_numpy(), REPS, SEED)
    src = x.band.value_counts(normalize=True)
    cm = []
    for name, t in targets.items():
        tgt = t.band.value_counts(normalize=True)
        w = x.band.map(tgt / src).to_numpy(float)
        y, p = x.label.to_numpy(int), x.ecg_v3.to_numpy(float)
        draws = np.array(Parallel(n_jobs=12)(delayed(weighted_auc)(y[i], p[i], w[i]) for i in idx))
        cm.append({"target": name, "target_event_rate": float(t[V3.LABEL].mean()), "auroc_unweighted": auc(y, p), "auroc_standardised": weighted_auc(y, p, w),
                   "ci_low": float(np.quantile(draws, .025)), "ci_high": float(np.quantile(draws, .975)), "n_ecgs": len(x),
                   "target_bands": json.dumps(tgt.reindex(BANDS).round(4).to_dict()), "source_bands": json.dumps(src.reindex(BANDS).round(4).to_dict())})
    cm = pd.DataFrame(cm)
    cm.to_csv(OUT / "casemix.csv", index=False)
    summary = {"pairs_all_adults": len(allp), "v3_pool_24h_reproduced": len(pool), "heldout_patients_without_hf_code": held_not_hf,
               "qc_excluded": n_before - len(d), "evaluated_ecgs": len(d), "evaluated_patients": int(d.subject_id.nunique()),
               "decoded_outside_step14_cache": len(missing), "step19_agreement": drift,
               "training_pool": {"window": spec["config"]["W"], "event_rate_all": float(tp[V3.LABEL].mean()),
                                 "event_rate_no_hf_code": float(tp[~tp.hf_coded.astype(bool)][V3.LABEL].mean())},
               "encounter_counts": {k: suppress(v) for k, v in d.encounter.value_counts().items()}, "seconds": round(time.time() - T0)}
    write_json(OUT / "summary.json", summary)
    for name, new in (("spectrum_performance.csv", perf),
                      ("spectrum_lvef.csv", pd.concat([dist, cm.assign(stratum="casemix")[["stratum", "target", "auroc_standardised", "ci_low", "ci_high"]]],
                                                      ignore_index=True))):
        header = FIG_COLUMNS[name]
        if set(new.columns) - set(header):
            raise RuntimeError(f"{name}: unexpected columns {set(new.columns) - set(header)}")
        C.FIG_DATA.mkdir(parents=True, exist_ok=True)
        new.reindex(columns=header).to_csv(C.FIG_DATA / name, index=False)
    print(perf[["stratum", "level", "n_ecgs", "n_patients", "events", "event_rate", "auroc", "auroc_ci_low", "auroc_ci_high"]].round(3).to_string(index=False))
    print(cm[["target", "target_event_rate", "auroc_unweighted", "auroc_standardised", "ci_low", "ci_high"]].round(3).to_string(index=False))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
