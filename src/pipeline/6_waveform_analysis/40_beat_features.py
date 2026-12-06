#!/usr/bin/env python3
"""Step 40. The 98 waveform measurements on the median beat and the waveform-measurement models (Figure 4D, Table S8).

1. Measurements (12-lead median beat of each ECG, step 38; all are within-lead ratios or times and do not depend on amplitude units):
   QRS onset and offset: spatial velocity Σ|Δx| with each lead normalised by its QRS peak-to-peak amplitude; from the maximum, search in both directions
   for the point where it stays below the threshold for 12 consecutive ms; the threshold is 5% of the maximum and no less than 1.8 times the
   background level away from the QRS (parameters set by agreement with the machine QRS duration on validation-set ECGs, without looking at labels).
   Each lead (baseline = median of 40–10 ms before QRS onset):
     r_frac   R/(R+|S|): the largest positive amplitude within the QRS as a share of the sum of the positive and negative amplitudes
     t_rel    T wave (the point of largest deviation from baseline within 40–320 ms after QRS offset, signed) / QRS peak-to-peak amplitude
     st_rel   ST segment (mean of 20–60 ms after QRS offset) / QRS peak-to-peak amplitude
     p_rel    P wave (the point of largest deviation from baseline within 200–50 ms before QRS onset, signed) / QRS peak-to-peak amplitude
     r_time   time from QRS onset to the R-wave peak (ms; missing in leads whose R wave is below 5% of the peak-to-peak amplitude)
     t_time   time from QRS onset to the T-wave peak (ms)
     notch    number of slope sign changes within the QRS
     area     net area within the QRS / (peak-to-peak amplitude × QRS duration)
   All leads: QRS duration (ms), heart rate (/min). 98 measurements in total.
2. Selection (training set only):
   (a) Morph ranking: the same measurements are taken on the 5 morphed beats of step 39 and ranked by "change between the 5th- and 95th-percentile
       beats ÷ SD of the feature in the training set"; the top 5 are taken in order, skipping any with |Spearman|>0.8 against a feature already selected.
   (b) Importance ranking: mean absolute TreeSHAP value, in the training pool, of the XGBoost on all 98 measurements.
3. Models (all fitted on the training pool, ±7 days, each patient weighted by 1/number of ECGs): logistic regression on the 5 measurements of (a);
   XGBoost on all 98 measurements; XGBoost refitted on each of the top 1, 3, 5, 10, 20 and 40 measurements by (b); logistic regression on the
   24 latent factors of the VAE.
4. Evaluation: AUROC (2,000 outcome-stratified bootstrap replicates) on the MIMIC-Inpatient test set, the MIMIC-Return-visit test set,
   the EchoNext test set and EchoNext train/val, with the paired difference against HF-ECGNet-EF;
   R² of the HF-ECGNet-EF output (logit) linearly explained by each index and by all measurements.
out: outputs/3_ef/40_beat_features/; figures/data/{beat_feature_ranking,beat_index_performance}.csv (aggregates only)
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
from lib.core.stats import auc, paired_delta, strat_indices  # noqa: E402
from hflib.common import write_json  # noqa: E402

S38, S39 = V3.V3 / "38_median_beats", V3.V3 / "39_beat_autoencoder"
OUT = V3.V3 / "40_beat_features"
FIG = C.ROOT / "figures" / "data"
PRED = V3.S19 / "predictions"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
PER_LEAD = ["r_frac", "t_rel", "st_rel", "p_rel", "r_time", "t_time", "notch", "area"]
NAMES = [f"{f}_{l}" for f in PER_LEAD for l in LEADS] + ["qrs_dur", "heart_rate"]
R0, K_TOP, MAX_CORR = 150, 5, 0.8
K_GRID = (1, 3, 5, 10, 20, 40)


def qrs_bounds(mb: np.ndarray) -> tuple[int, int]:
    """QRS onset and offset (sample indices). mb: [12,400], float32, no missing values."""
    w = mb[:, R0 - 30:R0 + 35]
    pp0 = w.max(1) - w.min(1)
    sv = uniform_filter1d(np.abs(np.diff(mb / np.where(pp0 > 1e-3, pp0, 1.0)[:, None], axis=1)).sum(0), 5)
    k = R0 - 20 + int(np.argmax(sv[R0 - 20:R0 + 21]))
    thr = max(.05 * sv[k], 1.8 * np.median(np.r_[sv[:60], sv[330:]]))      # 5% of the maximum, and no less than 1.8 times the background level away from the QRS
    on = k
    while on > R0 - 75 and not (sv[on - 6:on] < thr).all():
        on -= 1
    off = k
    while off < R0 + 100 and not (sv[off:off + 6] < thr).all():
        off += 1
    return on, off


def measure(mb: np.ndarray, rr_ms: float) -> np.ndarray:
    """mb: [12,400] (R peak at sample 150, 2 ms per sample). Returns the 98 measurements (in the order of NAMES)."""
    out = np.full(len(NAMES), np.nan, dtype=np.float32)
    if not np.isfinite(mb).all():
        return out
    mb = mb.astype(np.float32)
    on, off = qrs_bounds(mb)
    base = np.median(mb[:, max(on - 20, 0):max(on - 5, 1)], axis=1)
    x = mb - base[:, None]
    q = x[:, on:off + 1]
    pp = q.max(1) - q.min(1)
    pp = np.where(pp > 1e-3, pp, np.nan)
    r, s = np.maximum(q.max(1), 0), np.maximum(-q.min(1), 0)
    f = {"r_frac": r / np.where(r + s > 1e-6, r + s, np.nan)}
    t0, t1 = min(off + 20, 398), min(off + 160, 399)
    tw = x[:, t0:t1]
    ti = np.abs(tw).argmax(1)
    f["t_rel"] = tw[np.arange(12), ti] / pp
    f["st_rel"] = x[:, min(off + 10, 398):min(off + 30, 399)].mean(1) / pp
    p0, p1 = max(on - 100, 0), max(on - 25, 1)
    pw = x[:, p0:p1]
    f["p_rel"] = pw[np.arange(12), np.abs(pw).argmax(1)] / pp
    f["r_time"] = np.where(r >= .05 * np.nan_to_num(pp, nan=np.inf), q.argmax(1) * 2.0, np.nan)   # leads without an R wave are not counted
    f["t_time"] = (t0 + ti - on) * 2.0
    d = np.sign(np.diff(q, axis=1))
    d[np.abs(np.diff(q, axis=1)) < .02 * pp[:, None]] = 0
    f["notch"] = np.array([int((np.diff(v[v != 0]) != 0).sum()) for v in d], dtype=np.float32)
    f["area"] = q.sum(1) / (pp * max(off - on + 1, 1))
    for i, name in enumerate(PER_LEAD):
        out[i * 12:(i + 1) * 12] = f[name]
    out[-2] = (off - on) * 2.0
    out[-1] = 60000.0 / rr_ms if np.isfinite(rr_ms) and rr_ms > 0 else np.nan
    return out


def _work(args):
    beats, rr = args
    return np.stack([measure(b, r) for b, r in zip(beats, rr)])


def features(name: str) -> np.ndarray:
    path = OUT / f"features_{name}.npy"
    if path.exists():
        return np.load(path)
    beats = np.load(S38 / f"{name}.npy", mmap_mode="r")
    idx = pd.read_csv(S38 / f"{name}_index.csv.gz")
    chunks = [(np.asarray(beats[i:i + 2000], dtype=np.float32), idx.rr_ms.to_numpy()[i:i + 2000]) for i in range(0, len(idx), 2000)]
    with mp.Pool(20) as pool:
        f = np.concatenate(pool.map(_work, chunks))
    np.save(path, f)
    return f


def ci(y, p, idx):
    v = np.array([auc(y[i], p[i]) for i in idx])
    return [float(x) for x in np.quantile(v, [.025, .975])]


def eval_sets(feat: dict, lat: dict) -> dict:
    """Each evaluation set: features, latent factors, labels and HF-ECGNet-EF probability."""
    mi = pd.read_csv(S38 / "mimic_index.csv.gz").assign(path=lambda d: d.path.astype(str))
    out = {}
    for name, ids, pcol, pred in (("test", "index_eval_ids", "ecg_path", "lvef_test_index"), ("hf_fresh", "hf_followup_eval_ids", "path", "lvef_test_hf_followup")):
        e = pd.read_csv(V3.S13 / f"{ids}.csv.gz", usecols=["subject_id", pcol, "split"]).rename(columns={pcol: "path"})
        d = pd.read_csv(PRED / f"{pred}.csv.gz", usecols=["subject_id", "label", "label40", "ecg_v3", "conv_full"])
        d = d[d.label.notna()].merge(e[e.split.eq("test")].assign(path=lambda t: t.path.astype(str)), on="subject_id").merge(mi[["path", "beat_row", "n_beats"]], on="path")
        out[name] = (d, feat["mimic"][d.beat_row.to_numpy()], lat["mimic"][d.beat_row.to_numpy()])
    d = pd.read_csv(PRED / "lvef_echonext_test.csv.gz", usecols=["label", "label40", "ecg_v3"])
    if len(d) != len(feat["echonext_test"]):
        raise RuntimeError("EchoNext test rows do not match the cache")
    d = d.assign(beat_row=np.arange(len(d)), n_beats=pd.read_csv(S38 / "echonext_test_index.csv.gz").n_beats.to_numpy())
    keep = d.label.notna().to_numpy()
    out["echonext_test"] = (d[keep].reset_index(drop=True), feat["echonext_test"][keep], lat["echonext_test"][keep])
    d = pd.read_csv(PRED / "lvef_echonext_fresh.csv.gz", usecols=["label", "label40", "ecg_v3"])
    f = np.concatenate([feat["echonext_train"], feat["echonext_val"]])
    z = np.concatenate([lat["echonext_train"], lat["echonext_val"]])
    if len(d) != len(f):
        raise RuntimeError("EchoNext train/val rows do not match the caches")
    keep = d.label.notna().to_numpy()
    out["echonext_fresh"] = (d[keep].reset_index(drop=True), f[keep], z[keep])
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    feat = {s: features(s) for s in ("mimic", "echonext_test", "echonext_train", "echonext_val")}
    lat = {s: np.load(S39 / f"latents_{s}.npy") for s in feat}
    mi = pd.read_csv(S38 / "mimic_index.csv.gz").assign(path=lambda d: d.path.astype(str))
    summary = {"n_features": len(NAMES)}

    # ---- training tables
    pool = pd.read_csv(V3.S13 / "pool_7d.csv.gz", usecols=["subject_id", "ecg_path", V3.LABEL]).rename(columns={"ecg_path": "path"})
    pool = pool.assign(path=pool.path.astype(str)).merge(mi[mi.n_beats.ge(3)][["path", "beat_row"]], on="path")
    Xp, yp = feat["mimic"][pool.beat_row.to_numpy()], pool[V3.LABEL].astype(int).to_numpy()
    wp = (1.0 / pool.groupby("subject_id").subject_id.transform("size")).to_numpy()
    med = np.nanmedian(Xp, axis=0)
    sd = np.nanstd(Xp, axis=0)
    fill = lambda X: np.where(np.isfinite(X), X, med)  # noqa: E731
    summary["train_pool"] = {"ecgs": len(pool), "patients": int(pool.subject_id.nunique()), "events_ecg": int(yp.sum())}

    # ---- QRS duration against the machine measurement (MIMIC-Inpatient test set)
    mm = pd.read_csv(V3.S16 / "clinical" / "machine_v3.csv.gz", usecols=["study_id", "ecg_QRS", "ecg_HR"])
    te = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", usecols=["study_id", "ecg_path", "split"]).rename(columns={"ecg_path": "path"})
    te = te[te.split.eq("test")].assign(path=lambda d: d.path.astype(str)).merge(mi[["path", "beat_row"]], on="path").merge(mm, on="study_id")
    q = feat["mimic"][te.beat_row.to_numpy()]
    okq = np.isfinite(q[:, -2]) & te.ecg_QRS.notna().to_numpy()
    summary["delineation_check"] = {"n": int(okq.sum()), "qrs_spearman_vs_machine": float(spearmanr(q[okq, -2], te.ecg_QRS[okq]).statistic),
                                    "qrs_median_abs_diff_ms": float(np.median(np.abs(q[okq, -2] - te.ecg_QRS[okq]))),
                                    "hr_spearman_vs_machine": float(spearmanr(q[okq, -1], te.ecg_HR[okq], nan_policy="omit").statistic)}

    # ---- ranking by change along the morph
    morph = np.load(S39 / "morph_beats.npy")
    fm = np.stack([measure(b, 800.0) for b in morph])
    change = (fm[-1] - fm[0]) / np.where(sd > 1e-9, sd, np.nan)
    rank = pd.DataFrame({"feature": NAMES, "p5": fm[0], "p50": fm[2], "p95": fm[-1], "train_sd": sd, "standardised_change": change})
    rank = rank[rank.feature.ne("heart_rate")]                                # the heart rate of the morphed beats is fixed
    rank["abs_change"] = rank.standardised_change.abs()
    rank = rank.sort_values("abs_change", ascending=False).reset_index(drop=True)
    sub = np.random.default_rng(V3.BOOT_SEED).choice(len(Xp), min(len(Xp), 20000), replace=False)
    Xs = fill(Xp[sub])
    chosen = []
    for f_ in rank.feature:
        j = NAMES.index(f_)
        if not np.isfinite(change[j]):
            continue
        if all(abs(spearmanr(Xs[:, j], Xs[:, NAMES.index(c)]).statistic) <= MAX_CORR for c in chosen):
            chosen.append(f_)
        if len(chosen) == K_TOP:
            break
    rank["selected"] = rank.feature.isin(chosen)
    cols = [NAMES.index(c) for c in chosen]
    summary["selected"] = chosen

    # ---- models (training pool only)
    index_model = make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=5000)).fit(fill(Xp)[:, cols], yp, logisticregression__sample_weight=wp)
    lr = index_model[-1]
    summary["index_model"] = {"features": chosen, "coef_per_sd": dict(zip(chosen, np.round(lr.coef_[0], 4).tolist())), "intercept": float(lr.intercept_[0]),
                              "feature_mean": dict(zip(chosen, np.round(index_model[0].mean_, 4).tolist())), "feature_sd": dict(zip(chosen, np.round(index_model[0].scale_, 4).tolist()))}
    from xgboost import XGBClassifier
    xgb = XGBClassifier(n_estimators=600, max_depth=4, learning_rate=.05, subsample=.8, colsample_bytree=.8, min_child_weight=5, tree_method="hist",
                        n_jobs=16, random_state=V3.BOOT_SEED, eval_metric="logloss").fit(Xp, yp, sample_weight=wp)
    lat_model = make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=5000)).fit(lat["mimic"][pool.beat_row.to_numpy()], yp, logisticregression__sample_weight=wp)

    # ---- (b) how many measurements are needed: XGBoost on the k most important ones (TreeSHAP in the training pool)
    rng = np.random.default_rng(V3.BOOT_SEED)
    import xgboost
    sv = xgb.get_booster().predict(xgboost.DMatrix(Xp[rng.choice(len(Xp), 20000, replace=False)]), pred_contribs=True)[:, :-1]   # TreeSHAP
    imp_all = pd.DataFrame({"feature": NAMES, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp = imp_all.head(15)
    order = [NAMES.index(f_) for f_ in imp_all.feature]
    k_models = {}
    for k in K_GRID:
        k_models[k] = XGBClassifier(n_estimators=600, max_depth=4, learning_rate=.05, subsample=.8, colsample_bytree=.8, min_child_weight=5, tree_method="hist",
                                    n_jobs=16, random_state=V3.BOOT_SEED, eval_metric="logloss").fit(Xp[:, order[:k]], yp, sample_weight=wp)
    summary["top_by_importance"] = imp_all.feature.head(20).tolist()

    # ---- evaluation
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    rows, single = [], []
    for s, (d, X, Z) in eval_sets(feat, lat).items():
        y = d.label.astype(int).to_numpy()
        idx = strat_indices(y, V3.BOOT_REPS, V3.BOOT_SEED)
        P = {"HF-ECGNet-EF": d.ecg_v3.to_numpy(float), "Morph-ranked index (5 measurements)": index_model.predict_proba(fill(X)[:, cols])[:, 1],
             "All 98 measurements (XGBoost)": xgb.predict_proba(X)[:, 1], "VAE latent factors (24, logistic)": lat_model.predict_proba(Z)[:, 1]}
        for k, km_ in k_models.items():
            P[f"Top {k} measurement{'s' if k > 1 else ''} (XGBoost)"] = km_.predict_proba(X[:, order[:k]])[:, 1]
        if "conv_full" in d:
            P["Conventional ECG model"] = d.conv_full.to_numpy(float)
        for mname, p in P.items():
            lo, hi = ci(y, p, idx)
            r = {"set": s, "model": mname, "n": len(y), "events": int(y.sum()), "auroc": auc(y, p), "auroc_ci_low": lo, "auroc_ci_high": hi}
            if mname != "HF-ECGNet-EF":
                dd = paired_delta(y, P["HF-ECGNet-EF"], p, idx)
                r.update({"delta_vs_network": dd["delta"], "delta_ci_low": dd["ci_low"], "delta_ci_high": dd["ci_high"],
                          "r2_network_logit": float(np.corrcoef(lg(p), lg(P["HF-ECGNet-EF"]))[0, 1] ** 2)})
            y40 = d.label40.to_numpy(float)
            k40 = np.isfinite(y40)
            r["auroc_le40"] = auc(y40[k40].astype(int), p[k40])
            rows.append(r)
        top = list(dict.fromkeys(chosen + imp.feature.tolist()))
        for c in top:
            j = NAMES.index(c)
            v = fill(X)[:, j]
            a = auc(y, v)
            single.append({"set": s, "feature": c, "morph_ranked": c in chosen, "importance_rank": imp_all.feature.tolist().index(c) + 1,
                           "auroc": max(a, 1 - a), "higher_in_low_ef": bool(a >= .5),
                           "spearman_network_logit": float(spearmanr(v, lg(P["HF-ECGNet-EF"])).statistic)})
    perf = pd.DataFrame(rows)
    rank.to_csv(OUT / "feature_ranking.csv", index=False)
    rank.head(30).to_csv(FIG / "beat_feature_ranking.csv", index=False)
    perf.to_csv(OUT / "index_performance.csv", index=False)
    perf.to_csv(FIG / "beat_index_performance.csv", index=False)
    imp.to_csv(OUT / "xgb_importance.csv", index=False)
    imp.to_csv(FIG / "beat_feature_importance.csv", index=False)
    pd.DataFrame(single).to_csv(OUT / "single_features.csv", index=False)
    pd.DataFrame(single).to_csv(FIG / "beat_single_features.csv", index=False)
    write_json(OUT / "summary.json", summary)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(json.dumps(summary, indent=1))
    print(rank.head(15).round(3).to_string(index=False))
    print(perf.round(3).to_string(index=False))
    print(imp.round(3).to_string(index=False))
    sg = pd.DataFrame(single)
    print(sg.pivot_table(index="feature", columns="set", values="auroc", sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
