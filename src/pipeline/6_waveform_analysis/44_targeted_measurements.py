#!/usr/bin/env python3
"""Step 44. Additional waveform measurements.

Results of step 43: about 70% of the beat detail that the network uses beyond the coarse shape lies below 15 Hz; the 40 ms time window with the
largest contribution is at QRS onset, followed by the P-wave segment and the ST segment after the QRS.
At these locations the 98 measurements include only P-wave amplitude, T-wave amplitude and time, and ST-segment level. Here 8 more are added
for each lead (96 in total; baseline and QRS onset and offset as in step 40):
  QRS onset: q_rel  depth of the negative wave before the R wave (Q wave) / QRS peak-to-peak amplitude; q_dur  Q-wave duration (ms).
             Both are missing in leads without an R wave.
  P wave:    p_time time from the P-wave peak to QRS onset (ms); p_area mean of 200–50 ms before QRS onset / QRS peak-to-peak amplitude;
             p_opp  largest deflection opposite to the main direction of the P wave / QRS peak-to-peak amplitude (biphasic P wave).
  ST-T:      st_slope change from 20 ms to 80 ms after QRS offset / QRS peak-to-peak amplitude; t_area mean of 40–320 ms after QRS offset /
             QRS peak-to-peak amplitude; t_width time during which the T wave exceeds half of its peak (ms).
Tests:
1. Proportion of the network output explained (training-set out-of-fold rows, 5-fold cross-fitted XGBoost regression, as in step 43):
   the 98 measurements; the 98 plus each group in turn; the 98 plus all 96.
2. Discrimination of LVEF<50%: XGBoost fitted on the training pool only (same parameters as step 40); AUROC on the MIMIC-Inpatient test set,
   the MIMIC-Return-visit test set and the EchoNext test set, with paired differences against the 98-measurement model and HF-ECGNet-EF
   (2,000 outcome-stratified bootstrap replicates).
out: outputs/3_ef/44_targeted_measurements/; figures/data/{targeted_r2,targeted_performance}.csv (aggregates only)
"""
from __future__ import annotations

import importlib.util
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
from lib.core.stats import auc, paired_delta, strat_indices  # noqa: E402
from hflib.common import write_json  # noqa: E402

S38, S40 = V3.V3 / "38_median_beats", V3.V3 / "40_beat_features"
OUT = V3.V3 / "44_targeted_measurements"
FIG = C.ROOT / "figures" / "data"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
GROUPS = {"QRS onset (Q wave)": ["q_rel", "q_dur"], "P wave": ["p_time", "p_area", "p_opp"], "ST-T shape": ["st_slope", "t_area", "t_width"]}
PER_LEAD = [f for g in GROUPS.values() for f in g]
EXTRA = [f"{f}_{l}" for f in PER_LEAD for l in LEADS]


def step(name: str):
    spec = importlib.util.spec_from_file_location(name, C.step_path(name))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


F40 = step("40_beat_features")
NAMES = F40.NAMES


def measure_extra(mb: np.ndarray) -> np.ndarray:
    """mb: [12,400]. Returns the 96 measurements (in the order of EXTRA)."""
    out = np.full(len(EXTRA), np.nan, dtype=np.float32)
    if not np.isfinite(mb).all():
        return out
    mb = mb.astype(np.float32)
    on, off = F40.qrs_bounds(mb)
    x = mb - np.median(mb[:, max(on - 20, 0):max(on - 5, 1)], axis=1)[:, None]
    q = x[:, on:off + 1]
    pp = q.max(1) - q.min(1)
    pp = np.where(pp > 1e-3, pp, np.nan)
    f = {}
    # ---- Q wave: negative wave before the R-wave peak
    rpk = q.argmax(1)
    has_r = q.max(1) >= .05 * np.nan_to_num(pp, nan=np.inf)
    depth, dur = np.full(12, np.nan, dtype=np.float32), np.full(12, np.nan, dtype=np.float32)
    for j in range(12):
        if has_r[j]:
            pre = q[j, :rpk[j] + 1]
            neg = np.flatnonzero(pre < -.02 * pp[j])
            depth[j] = max(0.0, -float(pre.min())) / pp[j]
            dur[j] = (neg[-1] + 1) * 2.0 if len(neg) else 0.0
    f["q_rel"], f["q_dur"] = depth, dur
    # ---- P wave
    p0, p1 = max(on - 100, 0), max(on - 25, 1)
    pw = x[:, p0:p1]
    pi = np.abs(pw).argmax(1)
    main = pw[np.arange(12), pi]
    f["p_time"] = (on - (p0 + pi)) * 2.0
    f["p_area"] = pw.mean(1) / pp
    f["p_opp"] = np.where(main >= 0, pw.min(1), pw.max(1)) / pp
    # ---- ST-T
    f["st_slope"] = (x[:, min(off + 40, 399)] - x[:, min(off + 10, 399)]) / pp
    t0, t1 = min(off + 20, 398), min(off + 160, 399)
    tw = x[:, t0:t1]
    tp = tw[np.arange(12), np.abs(tw).argmax(1)]
    f["t_area"] = tw.mean(1) / pp
    f["t_width"] = ((tw * np.sign(tp)[:, None]) >= .5 * np.abs(tp)[:, None]).sum(1) * 2.0
    for i, name in enumerate(PER_LEAD):
        out[i * 12:(i + 1) * 12] = f[name]
    return out


def _work(beats):
    return np.stack([measure_extra(b) for b in beats])


def features(name: str) -> np.ndarray:
    path = OUT / f"extra_{name}.npy"
    if path.exists():
        return np.load(path)
    beats = np.load(S38 / f"{name}.npy", mmap_mode="r")
    chunks = [np.asarray(beats[i:i + 2000], dtype=np.float32) for i in range(0, len(beats), 2000)]
    with mp.Pool(20) as pool:
        f = np.concatenate(pool.map(_work, chunks))
    np.save(path, f)
    return f


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sets = ("mimic", "echonext_test")
    extra = {s: features(s) for s in sets}                                 # finish the measurements before importing XGBoost
    S43 = step("43_beyond_measurements")
    S42 = S43.S42
    from xgboost import XGBClassifier
    feat = {s: np.load(S40 / f"features_{s}.npy") for s in sets}
    cols = {g: [EXTRA.index(f"{f}_{l}") for f in fs for l in LEADS] for g, fs in GROUPS.items()}
    variants = {"98 measurements": [], **{f"98 + {g} ({len(c)})": c for g, c in cols.items()}, f"98 + all {len(EXTRA)} added": list(range(len(EXTRA)))}
    summary = {"added": len(EXTRA), "groups": {g: len(c) for g, c in cols.items()}}

    # ---- 1. proportion of the network output explained (training-set out-of-fold rows)
    mi = pd.read_csv(S38 / "mimic_index.csv.gz").assign(path=lambda d: d.path.astype(str))
    dec = json.loads((V3.S17 / "decisions_ef.json").read_text())
    oof = pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["subject_id", "ecg_path"]).rename(columns={"ecg_path": "path"})
    oof = oof.assign(path=oof.path.astype(str)).merge(S43.S39M.oof_logit(dec["final"]), on="subject_id").merge(mi[mi.n_beats.ge(3)][["path", "beat_row"]], on="path")
    rows, l = oof.beat_row.to_numpy(), oof.logit.to_numpy()
    r2 = [{"measurements": v, "n_measurements": 98 + len(c), "r2_network_output": S43.r2(l, S43.cross_fit(np.column_stack([feat["mimic"][rows], extra["mimic"][rows][:, c]]), l))} for v, c in variants.items()]
    pd.DataFrame(r2).to_csv(FIG / "targeted_r2.csv", index=False)
    summary["oof_ecgs"] = len(oof)

    # ---- 2. discrimination of LVEF<50% (fitted on the training pool only)
    pool = pd.read_csv(V3.S13 / "pool_7d.csv.gz", usecols=["subject_id", "ecg_path", V3.LABEL]).rename(columns={"ecg_path": "path"})
    pool = pool.assign(path=pool.path.astype(str)).merge(mi[mi.n_beats.ge(3)][["path", "beat_row"]], on="path")
    pr, yp = pool.beat_row.to_numpy(), pool[V3.LABEL].astype(int).to_numpy()
    wp = (1.0 / pool.groupby("subject_id").subject_id.transform("size")).to_numpy()
    kw = dict(n_estimators=600, max_depth=4, learning_rate=.05, subsample=.8, colsample_bytree=.8, min_child_weight=5, tree_method="hist", n_jobs=16,
              random_state=V3.BOOT_SEED, eval_metric="logloss")
    models = {v: XGBClassifier(**kw).fit(np.column_stack([feat["mimic"][pr], extra["mimic"][pr][:, c]]), yp, sample_weight=wp) for v, c in variants.items()}
    summary["train_pool"] = {"ecgs": len(pool), "patients": int(pool.subject_id.nunique())}
    thr = json.loads((V3.S18 / "specification_ef.json").read_text())["thresholds"]["sens90"]
    perf = []
    for s, d in S42.eval_tables(thr).items():
        src = d.source.iloc[0]
        y, net = d.label.astype(int).to_numpy(), d.score.to_numpy(float)
        idx = strat_indices(y, V3.BOOT_REPS, V3.BOOT_SEED)
        P = {v: m.predict_proba(np.column_stack([feat[src][d.beat_row.to_numpy()], extra[src][d.beat_row.to_numpy()][:, variants[v]]]))[:, 1] for v, m in models.items()}
        base = P["98 measurements"]
        for v, p in P.items():
            a = np.array([auc(y[i], p[i]) for i in idx])
            r = {"set": s, "measurements": v, "n": len(y), "events": int(y.sum()), "auroc": auc(y, p), "auroc_ci_low": float(np.quantile(a, .025)), "auroc_ci_high": float(np.quantile(a, .975))}
            dn = paired_delta(y, net, p, idx)
            r.update({"network_minus_model": dn["delta"], "network_ci_low": dn["ci_low"], "network_ci_high": dn["ci_high"]})
            if v != "98 measurements":
                db = paired_delta(y, p, base, idx)
                r.update({"gain_over_98": db["delta"], "gain_ci_low": db["ci_low"], "gain_ci_high": db["ci_high"]})
            perf.append(r)
        perf.append({"set": s, "measurements": "HF-ECGNet-EF", "n": len(y), "events": int(y.sum()), "auroc": auc(y, net)})
    pd.DataFrame(perf).to_csv(FIG / "targeted_performance.csv", index=False)
    write_json(OUT / "summary.json", summary)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(json.dumps(summary, indent=1))
    print(pd.DataFrame(r2).round(3).to_string(index=False))
    print(pd.DataFrame(perf).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
