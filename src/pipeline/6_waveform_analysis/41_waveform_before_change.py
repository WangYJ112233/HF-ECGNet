#!/usr/bin/env python3
"""Step 41. Waveform before a change in LVEF category (Figure 4E, Table S6C).

Links the waveform measurements of step 40 (median beat of each ECG, 98 measurements) to the follow-up echocardiograms of step 37:
1. Population and events as in the main analysis of step 37: patients with at least one determinable echocardiogram more than 30 days after the index ECG;
   first later LVEF<50% in those with index LVEF≥50% (decline), first later LVEF≥50% in those with index LVEF<50% (recovery).
   Set: the MIMIC-Inpatient and MIMIC-Return-visit test sets combined (the pooled MIMIC-IV set).
2. Indices built from the waveform measurements (fitted on the training pool only, as in step 40): XGBoost on all 98 measurements and XGBoost on
   the 5 most important; compared with HF-ECGNet-EF and the conventional ECG model (MIMIC-IV): AUROC and adjusted hazard ratio per 1 SD
   (age, sex, index LVEF band). Each index is taken as a logit and standardised by the SD among patients of the same index LVEF category in that set.
3. Single measurements (clipped to the 1st–99th percentile of the training pool, then standardised by the training-pool SD):
   adjusted hazard ratio per 1 SD (pooled MIMIC-IV set; Benjamini–Hochberg correction);
   Spearman correlation between the log hazard ratios of the 98 measurements and "the standardised difference between LVEF<50% and ≥50% in the
   training pool" (whether the waveform of those who later decline is simply a milder form of the low-LVEF waveform).
4. Group means of the median beat: among those with index LVEF≥50%, the group that later declined and the group that did not (pooled MIMIC-IV set),
   with the mean of LVEF<50% in the training pool as reference.
out: outputs/3_ef/41_waveform_before_change/; figures/data/{prechange_indices,prechange_features,prechange_beats}.csv (aggregates only)
"""
from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
from lib.core.stats import auc, strat_indices  # noqa: E402
from hflib.common import write_json  # noqa: E402

HERE = Path(__file__).resolve().parent
S38, S39, S40 = V3.V3 / "38_median_beats", V3.V3 / "39_beat_autoencoder", V3.V3 / "40_beat_features"
OUT = V3.V3 / "41_waveform_before_change"
FIG = C.ROOT / "figures" / "data"
PRED = V3.S19 / "predictions"
SHOW_LEADS = ["I", "aVL", "V1", "V3", "V4", "V6"]


def step(name: str):
    spec = importlib.util.spec_from_file_location(name, C.step_path(name))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S37, F40 = step("37_output_and_lvef_change"), step("40_beat_features")
NAMES = F40.NAMES
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731


def beat_rows() -> dict:
    """Median-beat row number of the index patients of each set (pid → beat_row)."""
    mi = pd.read_csv(S38 / "mimic_index.csv.gz").assign(path=lambda d: d.path.astype(str))
    out = {}
    for name, ids, pcol in (("test", "index_eval_ids", "ecg_path"), ("hf_fresh", "hf_followup_eval_ids", "path")):
        e = pd.read_csv(V3.S13 / f"{ids}.csv.gz", usecols=["subject_id", pcol]).rename(columns={pcol: "path", "subject_id": "pid"})
        out[name] = e.assign(path=e.path.astype(str)).merge(mi[["path", "beat_row"]], on="path")[["pid", "beat_row"]]
    return out


def cox_hr(d: pd.DataFrame, x: np.ndarray) -> dict:
    from lifelines import CoxPHFitter
    t = d[["time", "event", "age", "sex_male", "lvef_low_band"]].astype(float).assign(x=x)
    t = t.loc[:, t.nunique() > 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = CoxPHFitter(penalizer=1e-4).fit(t, "time", "event")
    s = m.summary.loc["x"]
    return {"hr": float(np.exp(s["coef"])), "ci_low": float(np.exp(s["coef lower 95%"])), "ci_high": float(np.exp(s["coef upper 95%"])), "p": float(s["p"]), "coef": float(s["coef"])}


def cox_coef(time: np.ndarray, event: np.ndarray, X: np.ndarray, iters: int = 30) -> np.ndarray:
    """Cox regression coefficients (Efron handling of tied events, Newton–Raphson). Used for the bootstrap; point estimates still come from lifelines (cox_hr)."""
    o = np.argsort(time, kind="stable")
    t, e, X = time[o], event[o].astype(bool), X[o]
    n, k = X.shape
    first = np.searchsorted(t, t, side="left")            # start of the risk set at each row's time
    ev = np.flatnonzero(e)
    ut, inv, cnt = np.unique(t[ev], return_inverse=True, return_counts=True)
    start = np.searchsorted(t, ut, side="left")
    rank = np.zeros(len(ev), dtype=int)                    # rank of the event among those at the same time (Efron's l)
    for g in range(len(ut)):
        rank[inv == g] = np.arange(cnt[g])
    frac = rank / cnt[inv]
    b = np.zeros(k)
    for _ in range(iters):
        w = np.exp(np.clip(X @ b, -50, 50))
        wX = w[:, None] * X
        wXX = wX[:, :, None] * X[:, None, :]
        rs_w, rs_x, rs_xx = np.cumsum(w[::-1])[::-1], np.cumsum(wX[::-1], 0)[::-1], np.cumsum(wXX[::-1], 0)[::-1]
        tw = np.bincount(inv, weights=w[ev], minlength=len(ut))
        tx = np.stack([np.bincount(inv, weights=wX[ev, j], minlength=len(ut)) for j in range(k)], 1)
        txx = np.stack([np.stack([np.bincount(inv, weights=wXX[ev, i, j], minlength=len(ut)) for j in range(k)], 1) for i in range(k)], 1)
        s0 = start[inv]
        phi = rs_w[s0] - frac * tw[inv]
        Z = rs_x[s0] - frac[:, None] * tx[inv]
        ZZ = rs_xx[s0] - frac[:, None, None] * txx[inv]
        grad = X[ev].sum(0) - (Z / phi[:, None]).sum(0)
        hess = -((ZZ / phi[:, None, None]).sum(0) - np.einsum("ni,nj->ij", Z / phi[:, None], Z / phi[:, None]))
        step = np.linalg.solve(hess, grad)
        b = b - step
        if np.abs(step).max() < 1e-7:
            break
    return b


def rho_boot(d: pd.DataFrame, Z: np.ndarray, cross_map: dict, feats: list, reps: int, seed: int) -> np.ndarray:
    """Resamples patients stratified by outcome, refits the Cox regression of each measurement (same adjustment variables as above) and
    recomputes the Spearman correlation between the log hazard ratios and the cross-sectional differences (training pool, fixed)."""
    cov = d[["age", "sex_male", "lvef_low_band"]].astype(float).to_numpy()
    tt, ee = d.time.to_numpy(float), d.event.to_numpy(int)
    cols = [NAMES.index(f) for f in feats]
    x_cross = np.array([cross_map[f] for f in feats])
    out = np.full(reps, np.nan)
    for r, i in enumerate(strat_indices(ee, reps, seed)):
        c = cov[i]
        c = c[:, c.std(0) > 0]
        coefs = np.array([cox_coef(tt[i], ee[i], np.column_stack([c, Z[i, j]]))[-1] if Z[i, j].std() > 1e-9 else np.nan for j in cols])
        out[r] = spearmanr(coefs, x_cross, nan_policy="omit").statistic
    return out


def bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    feat = {"mimic": np.load(S40 / "features_mimic.npy")}
    mi = pd.read_csv(S38 / "mimic_index.csv.gz").assign(path=lambda d: d.path.astype(str))
    summary = {}

    # ---- training pool: standardisation parameters and waveform indices (same fit as step 40)
    pool = pd.read_csv(V3.S13 / "pool_7d.csv.gz", usecols=["subject_id", "ecg_path", V3.LABEL]).rename(columns={"ecg_path": "path"})
    pool = pool.assign(path=pool.path.astype(str)).merge(mi[mi.n_beats.ge(3)][["path", "beat_row"]], on="path")
    Xp, yp = feat["mimic"][pool.beat_row.to_numpy()], pool[V3.LABEL].astype(int).to_numpy()
    wp = (1.0 / pool.groupby("subject_id").subject_id.transform("size")).to_numpy()
    med = np.nanmedian(Xp, axis=0)
    q01, q99 = np.nanquantile(Xp, .01, axis=0), np.nanquantile(Xp, .99, axis=0)
    win = lambda X: np.clip(np.where(np.isfinite(X), X, med), q01, q99)  # noqa: E731  missing values take the training-pool median; clipped to the 1st–99th percentile of the training pool
    sd = win(Xp).std(axis=0)
    std = lambda X: (win(X) - med) / np.where(sd > 1e-9, sd, 1.0)  # noqa: E731
    Zp = std(Xp)
    cross = np.array([np.average(Zp[yp == 1, j], weights=wp[yp == 1]) - np.average(Zp[yp == 0, j], weights=wp[yp == 0]) for j in range(len(NAMES))])
    import xgboost
    from xgboost import XGBClassifier
    kw = dict(n_estimators=600, max_depth=4, learning_rate=.05, subsample=.8, colsample_bytree=.8, min_child_weight=5, tree_method="hist", n_jobs=16,
              random_state=V3.BOOT_SEED, eval_metric="logloss")
    xgb = XGBClassifier(**kw).fit(Xp, yp, sample_weight=wp)
    rng = np.random.default_rng(V3.BOOT_SEED)
    sv = xgb.get_booster().predict(xgboost.DMatrix(Xp[rng.choice(len(Xp), 20000, replace=False)]), pred_contribs=True)[:, :-1]
    order = np.argsort(-np.abs(sv).mean(0))
    top5 = XGBClassifier(**kw).fit(Xp[:, order[:5]], yp, sample_weight=wp)
    summary["top5"] = [NAMES[j] for j in order[:5]]

    # ---- follow-up table (definitions of step 37) + waveform
    thr = json.loads((V3.S18 / "specification_ef.json").read_text())["thresholds"]["sens90"]
    mb, mecho = S37.mimic_tables()
    rows_of = beat_rows()
    conv = pd.concat([pd.read_csv(PRED / f"{f}.csv.gz", usecols=["subject_id", "conv_full"]).assign(set=s) for s, f in (("test", "lvef_test_index"), ("hf_fresh", "lvef_test_hf_followup"))])
    tabs = {}
    for s in ("test", "hf_fresh"):
        t = S37.followup_table(mb[s], mecho, S37.WASHOUT_DAYS, 0.0).merge(rows_of[s], on="pid", how="inner", validate="one_to_one")
        X = feat["mimic"][t.beat_row.to_numpy()]
        t["m98"], t["m5"] = xgb.predict_proba(X)[:, 1], top5.predict_proba(X[:, order[:5]])[:, 1]
        t = t.merge(conv[conv.set.eq(s)].rename(columns={"subject_id": "pid"})[["pid", "conv_full"]], on="pid", how="left")
        tabs[s] = (t, std(X))
    tabs["pooled"] = (pd.concat([tabs["test"][0], tabs["hf_fresh"][0]], ignore_index=True), np.concatenate([tabs["test"][1], tabs["hf_fresh"][1]]))

    models = {"score": "HF-ECGNet-EF", "m98": "All 98 waveform measurements", "m5": "Five most important measurements", "conv_full": "Conventional ECG model"}
    idx_rows, feat_rows = [], []
    for direction, lab in S37.DIRECTIONS:
        sign = 1 if direction == "decline" else -1
        t, Z = tabs["pooled"]
        keep = (t.label.eq(lab) & t.time.notna()).to_numpy()
        d, Zs = t[keep].reset_index(drop=True), Z[keep]
        band = S37.band_of(d.lvef)
        d["lvef_low_band"] = (band.isin(["50-54"]) if lab == 0 else band.isin(["<30"])).astype(int)
        y = d.event.to_numpy(int)
        if y.sum() < 10 or (len(y) - y.sum()) < 10:
            continue
        bi = strat_indices(y, V3.BOOT_REPS, V3.BOOT_SEED)
        for col, name in models.items():
            if col not in d or d[col].isna().any():
                continue
            v = logit(d[col].to_numpy(float))
            v = (v - v.mean()) / v.std()
            a = auc(y, sign * v)
            bs = np.array([auc(y[i], sign * v[i]) for i in bi])
            c = cox_hr(d, v)
            idx_rows.append({"direction": direction, "set": "pooled", "model": name, "n": len(d), "events": int(y.sum()), "auroc": a,
                             "auroc_ci_low": float(np.quantile(bs, .025)), "auroc_ci_high": float(np.quantile(bs, .975)),
                             "hr_per_sd": c["hr"], "hr_ci_low": c["ci_low"], "hr_ci_high": c["ci_high"], "p": c["p"]})
        f = pd.DataFrame([{"feature": NAMES[j], **cox_hr(d, Zs[:, j])} for j in range(len(NAMES)) if np.std(Zs[:, j]) > 1e-9])
        f = f.assign(direction=direction, q=lambda x: bh(x.p.to_numpy()))
        f["cross_sectional_difference"] = f.feature.map(dict(zip(NAMES, cross)))
        feat_rows.append(f)
        r = spearmanr(f.coef, f.cross_sectional_difference).statistic
        chk = np.array([cox_coef(d.time.to_numpy(float), d.event.to_numpy(int), np.column_stack([d[["age", "sex_male", "lvef_low_band"]].astype(float).to_numpy(), Zs[:, NAMES.index(ft)]]))[-1]
                        for ft in f.feature])
        if np.abs(chk - f.coef.to_numpy()).max() > .01:
            raise RuntimeError("bootstrap Cox does not reproduce the lifelines estimates")
        rb = rho_boot(d, Zs, dict(zip(NAMES, cross)), list(f.feature), V3.BOOT_REPS, V3.BOOT_SEED)
        f["spearman"], f["spearman_ci_low"], f["spearman_ci_high"] = r, float(np.nanquantile(rb, .025)), float(np.nanquantile(rb, .975))
        e = {"features": len(f), "q_below_0_05": int((f.q < .05).sum()), "p_below_0_05": int((f.p < .05).sum()), "spearman_with_cross_sectional_difference": float(r),
             "spearman_ci": [float(np.nanquantile(rb, .025)), float(np.nanquantile(rb, .975))], "bootstrap_reps": int(np.isfinite(rb).sum()),
             "max_abs_diff_bootstrap_cox_vs_lifelines": float(np.abs(chk - f.coef.to_numpy()).max())}
        summary[direction] = e
    idx = pd.DataFrame(idx_rows)
    fr = pd.concat(feat_rows, ignore_index=True).sort_values(["direction", "p"])

    # ---- group means of the median beat (pooled MIMIC-IV set, index LVEF≥50%)
    beats = np.load(S38 / "mimic.npy", mmap_mode="r")
    t = tabs["pooled"][0]
    t = t[t.label.eq(0) & t.time.notna()]
    groups = {"Later LVEF <50%": t[t.event.eq(1)].beat_row.to_numpy(), "LVEF stayed ≥50%": t[t.event.eq(0)].beat_row.to_numpy()}
    ref = pool[pool[V3.LABEL].eq(1)].beat_row.to_numpy()
    groups["Training pool, LVEF <50% (reference)"] = np.sort(rng.choice(ref, min(len(ref), 5000), replace=False))
    tms = (np.arange(400) - F40.R0) * 2.0
    brow = []
    for g, r in groups.items():
        x = np.asarray(beats[np.sort(r)], dtype=np.float32)
        x = x[np.isfinite(x).all(axis=(1, 2))]
        m, se = x.mean(0), x.std(0) / np.sqrt(len(x))
        for lead in SHOW_LEADS:
            j = F40.LEADS.index(lead)
            brow.append(pd.DataFrame({"group": g, "n": len(x), "lead": lead, "time_ms": tms, "mean": m[j], "se": se[j]}))
    bt = pd.concat(brow, ignore_index=True)

    for name, d in (("prechange_indices", idx), ("prechange_features", fr), ("prechange_beats", bt)):
        d.to_csv(OUT / f"{name}.csv", index=False)
        d.to_csv(FIG / f"{name}.csv", index=False)
    write_json(OUT / "summary.json", summary)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(json.dumps(summary, indent=1))
    print(idx.round(3).to_string(index=False))
    print(fr.groupby("direction").head(15).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
