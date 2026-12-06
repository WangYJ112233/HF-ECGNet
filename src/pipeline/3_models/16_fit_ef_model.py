#!/usr/bin/env python3
"""Step 16. Cross-validated training of HF-ECGNet-EF and the comparator models (training set only).

Usage:
  16_fit_ef_model.py --stage k     candidates of stage k of the selection rule (step 17 must have decided all earlier stages), seed 1, 5 folds;
                                   finished jobs (with meta.json) are skipped
  16_fit_ef_model.py --final       seed 2 of the final configuration (step 17 must have decided all stages)
  16_fit_ef_model.py --rescore-oof scores the current step-13 out-of-fold rows with the saved model.pt of each fold and rewrites oof.csv.gz
                                   (no training); predictions for rows shared with the existing file must agree (difference ≤1e-4)
  16_fit_ef_model.py --clinical    comparator models (CPU): 7-item and 4-item conventional ECG models (±24 h training pool, weighted by
                                   1/number of ECGs per patient), age–sex model (heart-failure index pairs of the training set)
out: outputs/3_ef/16_fit/<config>/seed<s>/fold<f>/{model.pt, oof.csv.gz, history.csv, meta.json}; 16_fit/clinical/
"""
from __future__ import annotations

import json
import sys
import time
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
from hflib import select as SEL  # noqa: E402
from hflib.cache import SupCache  # noqa: E402
from hflib.common import assert_trainable, fold_of, step_module, wait_gpu_free, write_json  # noqa: E402
from hflib.train import csr, predict, run_seed, train_v3  # noqa: E402


def tables(cfg: dict, cache: SupCache):
    pool = pd.read_csv(V3.S13 / f"pool_{cfg['W']}.csv.gz", usecols=["subject_id", "ecg_path", V3.LABEL, "lo", "hi"])
    pool = pool[cache.passes(pool.ecg_path)].copy()
    pool["fold"], pool["row"] = fold_of(pool.subject_id), cache.rows(pool.ecg_path)
    oof = pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["subject_id", "ecg_path", V3.LABEL, "fold"])
    oof = oof[cache.passes(oof.ecg_path)].copy()
    oof["row"] = cache.rows(oof.ecg_path)
    assert_trainable(pool.subject_id.unique(), "pool")
    assert_trainable(oof.subject_id, "OOF rows")
    if not set(oof.subject_id) <= set(pool.subject_id):
        missing = len(set(oof.subject_id) - set(pool.subject_id))
        print(f"note: {missing} OOF patients have no pool ECG in window {cfg['W']}", flush=True)
    return pool, oof


def run_job(cfg: dict, seed: int, fold: int, device) -> None:
    d = SEL.job_dir(cfg, seed, fold)
    if (d / "meta.json").exists():
        return
    wait_gpu_free()
    d.mkdir(parents=True, exist_ok=True)
    cache = SupCache(cfg["prep"])
    pool, oof = tables(cfg, cache)
    tr = pool[pool.fold.ne(fold)]
    labels = np.column_stack([tr[V3.LABEL].to_numpy(float), tr.lo.to_numpy(float), tr.hi.to_numpy(float)]).astype(np.float32)
    ptr, rows, y, _ = csr(tr.subject_id.to_numpy(), tr.row.to_numpy(), labels)
    init = None
    if cfg["pre"]:
        pre = V3.S15 / f"pretrain_{cfg['prep']}" / "model.pt"
        init = torch.load(pre, map_location="cpu", weights_only=False)["state_dict"]
    started = time.time()
    state, history, meta = train_v3(cache.array, ptr, rows, y, cfg["E"], cfg["K"], bool(cfg["reg"]), run_seed(V3.config_name(cfg), seed, fold),
                                    device, init_state=init)
    ev = oof[oof.fold.eq(fold)]
    p, mu = predict([state], cache.array, ev.row.to_numpy(), device)
    out = pd.DataFrame({"subject_id": ev.subject_id.to_numpy(), "y": ev[V3.LABEL].astype(int).to_numpy(), "p": p[:, 0],
                        "mu": mu[:, 0] if mu is not None else np.nan, "fold": fold})
    torch.save({"state_dict": state, "config": cfg, "seed": seed, "fold": fold}, d / "model.pt")
    out.to_csv(d / "oof.csv.gz", index=False, compression="gzip")
    pd.DataFrame(history).to_csv(d / "history.csv", index=False)
    meta.update({"config": cfg, "name": V3.config_name(cfg), "seed": seed, "fold": fold, "train_ecgs": len(tr), "train_patients": int(len(ptr) - 1),
                 "oof_rows": len(out), "wall_seconds": round(time.time() - started, 1), "pretrained_init": bool(init is not None)})
    write_json(d / "meta.json", meta)
    print(json.dumps({k: meta[k] for k in ("name", "seed", "fold", "train_ecgs", "train_patients", "ecg_passes", "wall_seconds")}), flush=True)


def decisions() -> dict:
    p = V3.S17 / "decisions_ef.json"
    if not p.exists():
        return SEL.decide()
    return json.loads(p.read_text())


def stage(k: int, device) -> None:
    d = SEL.decide()           # fixed rule of step 17: all earlier stages must be complete
    if not d["complete"] and d["next_stage"] < k:
        raise SystemExit(f"stage {d['next_stage']} is not complete")
    if d["complete"] or d["next_stage"] > k:
        print(f"stage {k} already decided", flush=True)
        return
    incumbent = d["incumbent"]
    for cfg in SEL.candidates(k, incumbent):
        if cfg["pre"] and not (V3.S15 / f"pretrain_{cfg['prep']}" / "model.pt").exists():
            raise SystemExit(f"pretrained weights for prep '{cfg['prep']}' are missing (step 15)")
        for f in range(V3.N_FOLDS):
            run_job(cfg, 1, f, device)


def final(device) -> None:
    d = SEL.decide()
    if not d["complete"]:
        raise SystemExit("selection incomplete")
    for f in range(V3.N_FOLDS):
        run_job(d["final"], 2, f, device)


def clinical() -> None:
    out = V3.S16 / "clinical"
    out.mkdir(parents=True, exist_ok=True)
    s42 = step_module("09_clinical_variables")
    pool = pd.read_csv(V3.S13 / "pool_24h.csv.gz", usecols=["subject_id", "study_id", V3.LABEL, "age_at_ecg", "gender"])
    ev_ids = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", usecols=["study_id"])
    fu_ids = pd.read_csv(V3.S13 / "hf_followup_eval_ids.csv.gz", usecols=["study_id"])
    oof = pd.read_csv(V3.S13 / "oof_rows.csv.gz")
    ids = set(pool.study_id) | set(ev_ids.study_id) | set(fu_ids.study_id) | set(oof.study_id)
    mm_path = out / "machine_v3.csv.gz"
    if not mm_path.exists():
        s42.machine(ids).to_csv(mm_path, index=False, compression="gzip")
    mm = pd.read_csv(mm_path)
    assert_trainable(pool.subject_id.unique(), "comparator pool")
    assert_trainable(oof.subject_id, "comparator OOF rows")
    pool = pool.merge(mm, on="study_id", how="left").rename(columns={"age_at_ecg": "age"})
    pool["sex_male"] = pool.gender.eq("M").astype(float)
    w = 1.0 / pool.groupby("subject_id").subject_id.transform("size").to_numpy()
    summary = {"pool_ecgs": len(pool), "pool_patients": int(pool.subject_id.nunique()), "machine_found": int(mm.study_id.isin(pool.study_id).sum())}
    for variant, cols in (("full", V.CONV_ECG), ("reduced", V.CONV_ECG_REDUCED)):
        joblib.dump(K.fit_conventional(pool, ["age", "sex_male"] + cols, V3.LABEL, w), out / f"lvef_conventional_{variant}.joblib")
    o = oof.assign(age=pd.to_numeric(oof.admission_age), sex_male=oof.gender.eq("M").astype(float))
    joblib.dump(K.fit_age_sex(o, V3.LABEL), out / "lvef_age_sex.joblib")
    summary["age_sex_rows"] = len(o)
    write_json(out / "summary.json", summary)
    print(summary, flush=True)


def rescore_oof(device) -> None:
    wait_gpu_free()
    models = sorted(V3.S16.glob("*/seed*/fold*/model.pt"))
    caches, report = {}, []
    for mp in models:
        ck = torch.load(mp, map_location="cpu", weights_only=False)
        cfg, seed, fold = ck["config"], ck["seed"], ck["fold"]
        d = SEL.job_dir(cfg, seed, fold)
        if d != mp.parent:
            raise RuntimeError(f"{mp}: stored config does not map to its directory")
        cache = caches.setdefault(cfg["prep"], SupCache(cfg["prep"]))
        _, oof = tables(cfg, cache)
        ev = oof[oof.fold.eq(fold)]
        p, mu = predict([ck["state_dict"]], cache.array, ev.row.to_numpy(), device)
        out = pd.DataFrame({"subject_id": ev.subject_id.to_numpy(), "y": ev[V3.LABEL].astype(int).to_numpy(), "p": p[:, 0],
                            "mu": mu[:, 0] if mu is not None else np.nan, "fold": fold})
        old = pd.read_csv(d / "oof.csv.gz")
        m = old.merge(out, on="subject_id", suffixes=("_old", ""), validate="one_to_one")
        drift = float(np.abs(m.p_old - m.p).max())
        if drift > 1e-4 or (m.y_old != m.y).any():
            raise RuntimeError(f"{d}: rescored OOF differs from the saved predictions (max |dp| {drift:.2e})")
        out.to_csv(d / "oof.csv.gz", index=False, compression="gzip")
        meta = json.loads((d / "meta.json").read_text())
        meta["oof_rows"] = len(out)
        write_json(d / "meta.json", meta)
        report.append({"job": str(d.relative_to(V3.S16)), "old_rows": len(old), "new_rows": len(out), "added": int(len(out) - len(m)),
                       "removed": int(len(old) - len(m)), "max_abs_drift": drift})
    r = pd.DataFrame(report)
    r.to_csv(V3.S16 / "rescore_oof.csv", index=False)
    print(r.to_string(index=False), flush=True)


def main() -> None:
    a = sys.argv[1:]
    if "--clinical" in a:
        return clinical()
    device = torch.device("cuda")
    if "--rescore-oof" in a:
        return rescore_oof(device)
    if "--final" in a:
        return final(device)
    stage(int(a[a.index("--stage") + 1]), device)


if __name__ == "__main__":
    main()
