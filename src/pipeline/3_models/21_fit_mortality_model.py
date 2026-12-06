#!/usr/bin/env python3
"""Step 21. Training of HF-ECGNet-Mort: waveform cache, selection of the training configuration and final ensemble (mortality training set only).

Key methods:
  Decoding       the WFDB missing-sample marker (−32768) is treated as missing (hflib.decode; z-scores use valid samples only, missing
                 points are filled with 0); records without missing samples are bit-identical to the step-10 cache. Which ECGs enter the
                 cohort is decided by the step-10 QC result (qc_pass_v2).
  Initialisation self-supervised pretrained weights can be used (step 15; the pretraining table excludes the mortality validation and
                 test set patients and the MIMIC-ED test set patients).
  Sampling       the multi-ECG training table allows up to 4 ECGs per patient per epoch (same sampling as HF-ECGNet-EF).
Candidates (judged only on the 5-fold out-of-fold AUROC in the training set, averaged over 90 and 365 days; the rule is in decide(), shared
with step 22):
  Stage 1 training table and sampling: base (1 baseline ECG per patient) | multi_k1 (all ECGs within 72 h of admission, 1 per patient per
          epoch) | multi_k4 (up to 4 per patient per epoch)
  Stage 2 preprocessing: unified preprocessing uni | standard preprocessing std (uni is listed first: it is adopted if within ≤0.003 of
          std; same rule as stage 4 of HF-ECGNet-EF)
  Stage 3 initialisation: from scratch | pretrained weights (step 15, the set matching the selected preprocessing)
  Stage 4 training budget E ∈ {2, 4, 8, 16, 32} patient epochs
Usage:
  21_fit_mortality_model.py --cache          builds the caches (CPU; both std and uni, with the same row numbers)
  21_fit_mortality_model.py --stage k        candidates of stage k (seed 1, two endpoints × 5 folds; finished ones are skipped)
  21_fit_mortality_model.py --final          seed 2 of the final configuration
out: outputs/2_core/21_mort/{mort_std.npy, mort_uni.npy, mort_index.csv.gz, fit/<task>/<config>/seed<s>/fold<f>/{model.pt, oof.csv.gz, history.csv, meta.json}}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))            # src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C  # noqa: E402
import config_core as V  # noqa: E402
import config_ef as V3  # noqa: E402
from lib.core.common import write_json  # noqa: E402
from lib.core.guard import assert_trainable  # noqa: E402
from lib.core.stats import auc  # noqa: E402
from hflib.common import step_module, wait_gpu_free  # noqa: E402
from hflib.train import csr, predict, run_seed, train_v3  # noqa: E402

OUT = V.V2 / "21_mort"
FIT = OUT / "fit"
MORT = ("mortality_90d", "mortality_365d")
BASE = {"table": "base", "K": 1, "prep": "std", "pre": 0, "E": 8}
E_GRID = (2, 4, 8, 16, 32)     # stage-4 candidates for the training budget (patient epochs)
SEEDS = (1, 2)
TIE_MARGIN = 0.003
STAGES = (1, 2, 3, 4)


def pretrained(prep: str) -> Path:
    return V3.S15 / f"pretrain_{prep}" / "model.pt"


def name(cfg: dict) -> str:
    prep = "" if cfg.get("prep", "std") == "std" else f"_{cfg['prep']}"      # std carries no tag (e.g. base_K1_pre0_E8)
    return f"{cfg['table']}_K{cfg['K']}{prep}_pre{cfg['pre']}_E{cfg['E']}"


def job_dir(task: str, cfg: dict, seed: int, fold: int) -> Path:
    return FIT / task / name(cfg) / f"seed{seed}" / f"fold{fold}"


# ---------------------------------------------------------------- cache
class MortCache:
    """Mortality-cohort waveforms decoded with missing-sample handling; rows points to this step's cache, passes uses the step-10 QC result (qc_pass_v2)."""

    def __init__(self, prep: str = "std"):
        self.prep = prep
        self.array = np.load(OUT / f"mort_{prep}.npy", mmap_mode="r")
        idx = pd.read_csv(OUT / "mort_index.csv.gz")
        self.row = dict(zip(idx.path.astype(str), idx.cache_row))
        self.qc = dict(zip(idx.path.astype(str), idx.qc_pass_v2.astype(bool)))

    def rows(self, paths) -> np.ndarray:
        return np.asarray([self.row[str(p)] for p in paths], dtype=np.int64)

    def passes(self, paths) -> np.ndarray:
        return np.asarray([self.qc.get(str(p), False) for p in paths], dtype=bool)


def build_cache() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    keys = set(pd.read_csv(C.S04 / "mortality_mimic.csv.gz", usecols=["path"]).path.astype(str))
    keys |= set(pd.read_csv(V.S07 / "mortality_multi_ecg.csv.gz", usecols=["path"]).path.astype(str))
    keys |= set(pd.read_csv(V.S07 / "ed_fresh.csv.gz", usecols=["path"]).path.astype(str))
    keys = sorted(keys)
    print(f"mortality records {len(keys):,}", flush=True)
    s61 = step_module("14_ef_cache")
    sys.modules[s61.__name__] = s61                                   # multiprocessing refers to the decode function by module name
    if (OUT / "mort_index.csv.gz").exists():                          # std already built: add uni only (same records, same row numbers)
        old_idx = pd.read_csv(OUT / "mort_index.csv.gz")
        if old_idx.path.astype(str).tolist() != keys:
            raise RuntimeError("mortality record list changed since the std cache was built")
        if not (OUT / "mort_uni.npy").exists():
            idx, secs = s61.build(keys, ["uni"], [OUT / "mort_uni.npy"])
            if not (idx.n_missing.to_numpy() == old_idx.n_missing.to_numpy()).all():
                raise RuntimeError("uni cache rows do not match the std cache")
            print({"uni_cache_records": len(idx), "seconds": secs}, flush=True)
        return
    idx, secs = s61.build(keys, ["std", "uni"], [OUT / "mort_std.npy", OUT / "mort_uni.npy"])
    v2 = pd.read_csv(V.S10 / "mimic_v2_index.csv.gz").rename(columns={"cache_row": "cache_row_v2", "qc_pass": "qc_pass_v2"})
    idx = idx.rename(columns={"qc_pass": "qc_pass_fixed"}).merge(v2[["path", "cache_row_v2", "qc_pass_v2"]], on="path", how="left", validate="one_to_one")
    if idx.qc_pass_v2.isna().any():
        raise RuntimeError("a mortality ECG is missing from the step-41 cache index")
    new, old = np.load(OUT / "mort_std.npy", mmap_mode="r"), np.load(V.S10 / "mimic_v2_float16.npy", mmap_mode="r")
    clean = idx[idx.n_missing.eq(0)]
    check = clean.sample(n=min(1000, len(clean)), random_state=V3.BOOT_SEED)
    for r, r2 in zip(check.cache_row, check.cache_row_v2):
        if not np.array_equal(new[r], old[int(r2)]):
            raise RuntimeError("corrected cache differs from the step-41 cache on a record without missing samples")
    idx.to_csv(OUT / "mort_index.csv.gz", index=False, compression="gzip")
    wm = idx[idx.n_missing.gt(0)]
    summary = {"records": len(idx), "records_with_missing_samples": len(wm), "of_which_in_cohort_qc_pass": int(wm.qc_pass_v2.sum()),
               "qc_would_change_with_fixed_decoding": int((wm.qc_pass_v2 != wm.qc_pass_fixed).sum()),
               "bitwise_checked_without_missing": len(check), "seconds": secs}
    write_json(OUT / "cache_summary.json", summary)
    print(summary, flush=True)


# ---------------------------------------------------------------- tables (training set only)
def tables(cache: MortCache, task: str):
    fm = pd.read_csv(V.S08 / "folds.csv.gz")
    fm = dict(zip(fm.subject_id, fm.fold))
    base = pd.read_csv(C.S04 / "mortality_mimic.csv.gz", usecols=["subject_id", "path", "split", task])
    base = base[base.split.eq("train") & base[task].notna()].copy()
    multi = pd.read_csv(V.S07 / "mortality_multi_ecg.csv.gz", usecols=["subject_id", "path", task])
    multi = multi[multi.subject_id.isin(set(base.subject_id)) & multi[task].notna() & cache.passes(multi.path)].copy()
    for t in (base, multi):
        t["row"], t["fold"], t["y"] = cache.rows(t.path), t.subject_id.map(fm), t[task].astype(int)
        if t.fold.isna().any():
            raise RuntimeError("mortality patient without a fold")
        assert_trainable("mortality", t.subject_id.unique())
    return base, multi


def run_job(task: str, cfg: dict, seed: int, fold: int, caches: dict, tabs: dict, device) -> None:
    d = job_dir(task, cfg, seed, fold)
    if (d / "meta.json").exists():
        return
    wait_gpu_free()
    d.mkdir(parents=True, exist_ok=True)
    base, multi = tabs[task]
    train = (base if cfg["table"] == "base" else multi)
    train = train[train.fold.ne(fold)]
    ev = base[base.fold.eq(fold)]
    labels = train.y.to_numpy(np.float32)[:, None]
    ptr, rows, y, _ = csr(train.subject_id.to_numpy(), train.row.to_numpy(), labels)
    cache = caches[cfg["prep"]]
    init = torch.load(pretrained(cfg["prep"]), map_location="cpu", weights_only=False)["state_dict"] if cfg["pre"] else None
    started = time.time()
    state, history, meta = train_v3(cache.array, ptr, rows, y, cfg["E"], cfg["K"], False, run_seed("mort", task, name(cfg), seed, fold), device, init_state=init)
    p, _ = predict([state], cache.array, ev.row.to_numpy(), device)
    pd.DataFrame({"subject_id": ev.subject_id.to_numpy(), "y": ev.y.to_numpy(), "p": p[:, 0], "fold": fold}).to_csv(d / "oof.csv.gz", index=False, compression="gzip")
    pd.DataFrame(history).to_csv(d / "history.csv", index=False)
    torch.save({"state_dict": state, "config": cfg, "task": task, "seed": seed, "fold": fold}, d / "model.pt")
    meta.update({"task": task, "config": cfg, "name": name(cfg), "seed": seed, "fold": fold, "train_ecgs": len(train),
                 "train_patients": int(train.subject_id.nunique()), "oof_patients": len(ev), "oof_auroc_fold": auc(ev.y.to_numpy(), p[:, 0]),
                 "wall_seconds": round(time.time() - started, 1), "pretrained_init": bool(init is not None)})
    write_json(d / "meta.json", meta)
    print(json.dumps({k: meta[k] for k in ("task", "name", "seed", "fold", "train_ecgs", "ecg_passes", "oof_auroc_fold", "wall_seconds")}), flush=True)


# ---------------------------------------------------------------- selection (shared with step 22)
def candidates(stage: int, incumbent: dict) -> list[dict]:
    if stage == 1:
        return [dict(BASE), {**BASE, "table": "multi"}, {**BASE, "table": "multi", "K": 4}]
    if stage == 2:
        return [{**incumbent, "prep": "uni"}, incumbent]
    if stage == 3:
        return [incumbent, {**incumbent, "pre": 1}]
    if stage == 4:
        return [{**incumbent, "E": e} for e in E_GRID]
    raise ValueError(stage)


def oof_table(task: str, cfg: dict, seed: int = 1):
    parts = [job_dir(task, cfg, seed, f) for f in range(V.N_FOLDS)]
    if not all((p / "meta.json").exists() for p in parts):
        return None
    t = pd.concat([pd.read_csv(p / "oof.csv.gz") for p in parts], ignore_index=True).sort_values("subject_id").reset_index(drop=True)
    if not t.subject_id.is_unique:
        raise RuntimeError("OOF rows duplicated")
    return t


def score(cfg: dict):
    """Mean of the 90-day and 365-day out-of-fold AUROCs; returns None if either endpoint is unfinished."""
    ts = [oof_table(t, cfg) for t in MORT]
    if any(t is None for t in ts):
        return None
    return float(np.mean([auc(t.y, t.p) for t in ts])), [auc(t.y, t.p) for t in ts]


def decide() -> dict:
    """At each stage, take the candidate with the highest out-of-fold AUROC; among candidates within ≤0.003 of the highest, take the first listed
    (the simpler/cheaper one)."""
    out = {"rule": f"highest mean OOF AUROC of the two horizons; among candidates within {TIE_MARGIN} of the best, the first listed", "stages": [], "complete": False}
    incumbent = dict(BASE)
    for stage in STAGES:
        cands = candidates(stage, incumbent)
        scores = [score(c) for c in cands]
        if any(s is None for s in scores):
            out["next_stage"], out["incumbent"] = stage, incumbent
            return out
        means = [s[0] for s in scores]
        pick = [i for i, m in enumerate(means) if m >= max(means) - TIE_MARGIN][0]
        out["stages"].append({"stage": stage, "candidates": [name(c) for c in cands], "oof_auroc_mean": means,
                              "oof_auroc_90d": [s[1][0] for s in scores], "oof_auroc_365d": [s[1][1] for s in scores], "chosen": name(cands[pick])})
        incumbent = cands[pick]
    out["complete"], out["final"], out["final_name"] = True, incumbent, name(incumbent)
    return out


def main() -> None:
    a = sys.argv[1:]
    if "--cache" in a:
        return build_cache()
    device = torch.device("cuda")
    caches = {p: MortCache(p) for p in ("std", "uni")}
    tabs = {t: tables(caches["std"], t) for t in MORT}                # row numbers and QC results are identical in the two caches
    d = decide()
    if "--final" in a:
        if not d["complete"]:
            raise SystemExit("selection incomplete")
        jobs = [(t, d["final"], 2, f) for t in MORT for f in range(V.N_FOLDS)]
    else:
        k = int(a[a.index("--stage") + 1])
        if d["complete"] or d.get("next_stage", 99) > k:
            print(f"stage {k} already decided", flush=True)
            return
        if d["next_stage"] < k:
            raise SystemExit(f"stage {d['next_stage']} is not complete")
        jobs = [(t, c, 1, f) for c in candidates(k, d["incumbent"]) for t in MORT for f in range(V.N_FOLDS)]
        for c in {name(c): c for _, c, _, _ in jobs}.values():
            if c["pre"] and not pretrained(c["prep"]).exists():
                raise SystemExit(f"pretrained weights are missing (step 15, {c['prep']})")
    for task, cfg, seed, fold in jobs:
        run_job(task, cfg, seed, fold, caches, tabs, device)
        torch.cuda.empty_cache()
    print(json.dumps(decide(), indent=1), flush=True)


if __name__ == "__main__":
    main()
