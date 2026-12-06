#!/usr/bin/env python3
"""Step 45. ECG recovery score and later LVEF recovery (Figure 3D–E, Figure 4F, Table S7).

Population and events as in steps 37 and 42: screen-positive (recalibrated probability ≥ the validation-set 90% sensitivity threshold), index LVEF<50%,
and at least one determinable echocardiogram more than 30 days after the index ECG;
event = first later LVEF≥50%. Two cohorts:
  training patients (HF-ECGNet-EF from out-of-fold predictions; later recovery took no part in fitting any model), and the MIMIC-Inpatient and
  MIMIC-Return-visit test sets combined.
All Cox regressions are adjusted for age, sex and whether the index LVEF is <30%.
1. Dependence of the subtype findings on the method and the number of classes: k-means, Ward hierarchical clustering and Gaussian mixture models ×
   2–7 classes (18 specifications in total), all fitted only on the latent factors of the screen-positive training-set ECGs, without labels;
   the "wide-QRS classes" are set by rule (median QRS duration of the class in the training set ≥120 ms). For each specification, in the training
   cohort and in the test cohort: likelihood-ratio test of recovery across classes, and HR of the wide-QRS classes combined versus the remaining classes.
   In addition, the 5-class k-means is reclustered 200 times on resamples with replacement of the training-set ECGs, to see the distribution of this HR.
   Recovery in each of the 5 subtypes of the main analysis (step 42) in the training cohort.
2. Conventional markers (no subtyping involved): QRS duration (per 10 ms; ≥120 ms), heart rate (per 10 beats/min), machine-interpreted LBBB, RBBB and
   atrial fibrillation/flutter (MIMIC-IV).
3. ECG recovery score: in the training cohort, the linear predictor of a ridge-penalised Cox regression with the 24 latent factors (standardised as
   in step 42) as covariates;
   the penalty is chosen by the 5-fold cross-validated C-index in the training cohort (same folds as HF-ECGNet-EF training). The training cohort uses
   the cross-fitted score; the test sets use the score fitted on the whole training cohort.
   Metrics: HR per 1 SD; HR and likelihood-ratio test after the HF-ECGNet-EF probability, QRS duration, QRS duration and heart rate, QRS duration and
   bundle branch block statements, or finer index LVEF bands (<30, 30–39, 40–49, no numeric value) are added to the model; HR when the event is
   defined as a category change with an LVEF rise of at least 10 percentage points;
   C-index and its differences from QRS duration and from the HF-ECGNet-EF probability (2,000 bootstrap replicates); cumulative recovery by groups
   at the training-set tertile cut-points (only the HR is reported for a cohort in which any group has fewer than 10 events);
   mutual adjustment with the 5 subtypes; HR of later decline in screen-positive patients with index LVEF≥50%.
4. Waveform corresponding to the score: on the screen-positive training-set ECGs, the conditional mean line of the latent factors on the score is
   decoded into beats at the 5th, 25th, 50th, 75th and 95th percentiles of the score;
   Spearman correlation of the score with the 98 measurements.
out: outputs/3_ef/45_recovery_score/; figures/data/{recovery_grid,recovery_subtypes_training,recovery_markers,recovery_index,recovery_km,recovery_beats,recovery_measurements}.csv (aggregates only)
"""
from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
from hflib.common import suppress, write_json  # noqa: E402

S38, S39, S40 = V3.V3 / "38_median_beats", V3.V3 / "39_beat_autoencoder", V3.V3 / "40_beat_features"
OUT = V3.V3 / "45_recovery_score"
FIG = C.ROOT / "figures" / "data"
ALGORITHMS = {"kmeans": "k-means", "ward": "Ward hierarchical", "gmm": "Gaussian mixture"}
K_GRID = (2, 3, 4, 5, 6, 7)
WIDE_MS = 120.0                               # "wide-QRS class": median QRS duration of the class in the training set ≥120 ms
N_RECLUSTER = 200
PEN_GRID = (.003, .01, .03, .1, .3, 1.0)
LEVELS = (5, 25, 50, 75, 95)
COV = ["age", "sex_male", "lvef_low_band"]
MIN_CELL, SEED = 10, 20260806
COHORTS = {"training": "Training patients (out-of-fold)", "pooled": "MIMIC-IV test sets"}


def step(name: str):
    spec = importlib.util.spec_from_file_location(name, C.step_path(name))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S42 = step("42_waveform_subtypes")
S34, S37, S39M = S42.S34, S42.S37, S42.S39M
NAMES, QRS, HR = S42.NAMES, S42.QRS, S42.HR


# ---------------------------------------------------------------- Cox helpers
def cox(d: pd.DataFrame, extra: dict | None = None, cov=COV):
    from lifelines import CoxPHFitter
    x = d[["time", "event", *cov]].astype(float).assign(**(extra or {}))
    x = x.loc[:, x.nunique() > 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CoxPHFitter(penalizer=1e-4).fit(x, "time", "event")


def hr_of(m, name: str, prefix: str = "hr") -> dict:
    s = m.summary.loc[name]
    return {prefix: float(np.exp(s["coef"])), f"{prefix}_ci_low": float(np.exp(s["coef lower 95%"])), f"{prefix}_ci_high": float(np.exp(s["coef upper 95%"])), f"{prefix}_p": float(s["p"])}


def lr_p(m1, m0, df: int) -> float:
    return float(chi2.sf(2 * (m1.log_likelihood_ - m0.log_likelihood_), df))


def exposure(d: pd.DataFrame, x: np.ndarray, binary: bool = False) -> dict | None:
    """Adjusted HR of a single marker; not estimated for a binary marker when either group has fewer than 10 patients or no events."""
    x = np.asarray(x, float)
    if binary:
        a, b = x == 1, x == 0
        if min(a.sum(), b.sum()) < MIN_CELL or min(d.event[a].sum(), d.event[b].sum()) < 1:
            return None
    return hr_of(cox(d, {"x": x}), "x")


def cindex(t, e, v) -> float:
    from lifelines.utils import concordance_index
    return float(concordance_index(t, -np.asarray(v), e))                 # the higher the marker, the earlier the recovery


# ---------------------------------------------------------------- cohorts
def with_followup(base: pd.DataFrame, echo: pd.DataFrame) -> pd.DataFrame:
    """Follow-up table of step 37, with the event and time for "category change with a change of at least 10 percentage points" added (event10, time10)."""
    t10 = S37.followup_table(base, echo, S37.WASHOUT_DAYS, S37.MIN_CHANGE)[["pid", "event", "time"]].rename(columns={"event": "event10", "time": "time10"})
    return S37.followup_table(base, echo).merge(t10, on="pid", validate="one_to_one")


def cohorts(thr: float, a: float, b: float, lat: dict, feat: dict) -> tuple[dict, pd.DataFrame]:
    """Screen-positive patients of each cohort with a determinable echocardiogram after 30 days (both index categories kept): time, event, label,
    covariates, score, median-beat row number. Also returns all screen-positive training-set ECGs."""
    mi = pd.read_csv(S38 / "mimic_index.csv.gz").assign(path=lambda d: d.path.astype(str))
    dec = json.loads((V3.S17 / "decisions_ef.json").read_text())
    oof = pd.read_csv(V3.S13 / "oof_rows.csv.gz").rename(columns={"ecg_path": "path"})
    pool = pd.read_csv(V3.S13 / "pool_7d.csv.gz", usecols=["study_id", "measurement_id", "ecg_time", "lvef_v2", "age_at_ecg"], parse_dates=["ecg_time"])
    o = oof.assign(path=oof.path.astype(str)).merge(pool, on=["study_id", "measurement_id"], validate="one_to_one").merge(S39M.oof_logit(dec["final"]), on="subject_id")
    o = o.merge(mi[mi.n_beats.ge(3)][["path", "beat_row"]], on="path")
    o["score"] = S42.expit(a + b * o.logit)
    pos = o[o.score >= thr].reset_index(drop=True)
    mb, mecho = S37.mimic_tables()
    pos = pos.merge(mecho[["eid", "lo", "hi"]].rename(columns={"eid": "measurement_id"}), on="measurement_id", how="left", validate="one_to_one")   # LVEF values of the index echocardiogram (%)
    base = pd.DataFrame({"pid": pos.subject_id, "t0": pos.ecg_time, "label": pos.y50.astype(int), "score": pos.score, "age": pos.age_at_ecg, "sex_male": pos.gender.eq("M").astype(int),
                         "lvef": pos.lvef_v2, "lo0": pos.lo, "hi0": pos.hi, "eid0": pos.measurement_id, "set": "training"})
    out = {"training": with_followup(base, mecho).assign(beat_row=pos.beat_row.to_numpy(), study_id=pos.study_id.to_numpy(), fold=pos.fold.to_numpy(), source="mimic")}
    tabs = S42.eval_tables(thr)
    parts = []
    for s in ("test", "hf_fresh"):
        d = tabs[s]
        d = d[d.positive.eq(1).to_numpy() & np.isfinite(lat[d.source.iloc[0]][d.beat_row.to_numpy()]).all(1)]
        parts.append(d[["pid", "beat_row", "source", "study_id"]].merge(with_followup(mb[s], mecho), on="pid", validate="one_to_one"))
    out["pooled"] = pd.concat(parts, ignore_index=True)
    for s, d in out.items():
        d = d[d.time.notna()].reset_index(drop=True)
        band = S37.band_of(d.lvef)
        d["lvef_low_band"] = np.where(d.label.eq(1), band.isin(["<30"]), band.isin(["50-54"])).astype(int)
        d["qrs"] = feat[d.source.iloc[0]][d.beat_row.to_numpy(), QRS]
        d["heart_rate"] = feat[d.source.iloc[0]][d.beat_row.to_numpy(), HR]
        out[s] = d
    return out, pos


# ---------------------------------------------------------------- 1. clustering specifications
def clustering(alg: str, k: int, Zs: np.ndarray, seed: int = SEED, n_init: int = 20):
    """Returns assign(Zs_new) → class number. For Ward, assignment is to the nearest of the class centres."""
    if alg == "gmm":
        g = GaussianMixture(k, covariance_type="full", n_init=3, random_state=seed).fit(Zs)
        return g.predict
    if alg == "kmeans":
        cen = KMeans(k, n_init=n_init, random_state=seed).fit(Zs).cluster_centers_
    else:
        lab = AgglomerativeClustering(k, linkage="ward").fit(Zs).labels_
        cen = np.stack([Zs[lab == c].mean(0) for c in range(k)])
    return lambda Z: ((Z[:, None, :] - cen[None, :, :]) ** 2).sum(-1).argmin(1)


def wide_vs_rest(d: pd.DataFrame, sub: np.ndarray, wide_classes: list, k: int) -> dict:
    r = {}
    ok = [c for c in range(k) if (sub == c).sum() >= MIN_CELL and d.event[sub == c].sum() >= 1 and (sub == c).sum() - d.event[sub == c].sum() >= 1]
    if len(ok) >= 2:
        use = np.isin(sub, ok)
        dd = d[use].reset_index(drop=True)
        m1 = cox(dd, {f"s{c}": (sub[use] == c).astype(float) for c in ok[1:]})
        r["lr_p"] = lr_p(m1, cox(dd), len(ok) - 1)
    w = np.isin(sub, wide_classes)
    r.update({"wide_n": int(w.sum()), "rest_n": int((~w).sum())})
    e = exposure(d, w.astype(float), binary=True)
    if e is not None:
        r.update({"wide_events": int(d.event[w].sum()) if d.event[w].sum() >= MIN_CELL else np.nan, "rest_events": int(d.event[~w].sum()), **e})
    return r


def specification_grid(Zs: np.ndarray, qrs_tr: np.ndarray, rec: dict, lat_std) -> tuple[pd.DataFrame, dict]:
    rows = []
    for alg in ALGORITHMS:
        for k in K_GRID:
            assign = clustering(alg, k, Zs)
            tl = assign(Zs)
            med = np.array([np.nanmedian(qrs_tr[tl == c]) if (tl == c).any() else np.nan for c in range(k)])
            wide = [c for c in range(k) if med[c] >= WIDE_MS]
            for s in ("training", "pooled"):
                d = rec[s]
                r = {"algorithm": ALGORITHMS[alg], "k": k, "cohort": COHORTS[s], "n": len(d), "events": int(d.event.sum()), "wide_classes": len(wide),
                     "wide_share_training_ecgs": float(np.isin(tl, wide).mean())}
                if wide and len(wide) < k:
                    r.update(wide_vs_rest(d, assign(lat_std(d)), wide, k))
                rows.append(r)
    # 5-class k-means reclustered on resamples of the training-set ECGs
    rng = np.random.default_rng(SEED)
    boot = {s: [] for s in ("training", "pooled")}
    for r_ in range(N_RECLUSTER):
        i = rng.choice(len(Zs), len(Zs))
        assign = clustering("kmeans", S42.K_MAIN, Zs[i], seed=r_, n_init=5)
        tl = assign(Zs)
        wide = [c for c in range(S42.K_MAIN) if (tl == c).any() and np.nanmedian(qrs_tr[tl == c]) >= WIDE_MS]
        for s in boot:
            if wide and len(wide) < S42.K_MAIN:
                e = exposure(rec[s], np.isin(assign(lat_std(rec[s])), wide).astype(float), binary=True)
                if e is not None:
                    boot[s].append((e["hr"], e["hr_ci_high"]))
    info = {}
    for s, v in boot.items():
        v = np.array(v)
        info[s] = {"reclusterings": N_RECLUSTER, "with_estimate": len(v), "hr_median": float(np.median(v[:, 0])), "hr_q2_5": float(np.quantile(v[:, 0], .025)),
                   "hr_q97_5": float(np.quantile(v[:, 0], .975)), "share_hr_below_1": float((v[:, 0] < 1).mean()), "share_ci_below_1": float((v[:, 1] < 1).mean())}
    return pd.DataFrame(rows), info


# ---------------------------------------------------------------- 3. ECG recovery score
def ridge_cox(Z: np.ndarray, t, e, pen: float) -> np.ndarray:
    from lifelines import CoxPHFitter
    d = pd.DataFrame(Z, columns=[f"z{i}" for i in range(Z.shape[1])]).assign(time=np.asarray(t), event=np.asarray(e))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CoxPHFitter(penalizer=pen).fit(d, "time", "event").params_.to_numpy()


def km_rows(d: pd.DataFrame, group: np.ndarray, labels: list, key: dict, km: list) -> list:
    from lifelines import KaplanMeierFitter
    grid = np.arange(0, 3.01, .05)
    rows = []
    for c, lab in enumerate(labels):
        g = d[group == c]
        r = {**key, "group": lab, "n": len(g)}
        if len(g) >= MIN_CELL:
            r["events"] = int(g.event.sum()) if g.event.sum() >= MIN_CELL else np.nan
            r["events_lt10"] = bool(g.event.sum() < MIN_CELL)
            kf = KaplanMeierFitter().fit(g.time / 365.25, g.event)
            ci_ = kf.confidence_interval_survival_function_.reindex(grid, method="ffill")
            if (g.time / 365.25 >= 2).sum() >= MIN_CELL:
                r.update({"cum_incidence_2y": float(1 - kf.survival_function_at_times(2).iloc[0]), "cum_incidence_2y_ci_low": float(1 - ci_.iloc[40, 1]), "cum_incidence_2y_ci_high": float(1 - ci_.iloc[40, 0])})
            for tt, sv, lo_, hi_ in zip(grid, kf.survival_function_at_times(grid).to_numpy(), ci_.iloc[:, 0].to_numpy(), ci_.iloc[:, 1].to_numpy()):
                n_ = int((g.time / 365.25 >= tt).sum())
                if n_ >= MIN_CELL:
                    km.append({**key, "group": lab, "years": float(tt), "cum_incidence": float(1 - sv), "ci_low": float(1 - hi_) if np.isfinite(hi_) else np.nan,
                               "ci_high": float(1 - lo_) if np.isfinite(lo_) else np.nan, "at_risk": n_})
        rows.append(r)
    return rows


def boot_c(d: pd.DataFrame, cols: dict, reps: int = V3.BOOT_REPS) -> dict:
    """Bootstrap of the C-index and of the pairwise differences (patients resampled)."""
    t, e = d.time.to_numpy(), d.event.to_numpy()
    rng = np.random.default_rng(V3.BOOT_SEED)
    names = list(cols)
    bs = np.empty((reps, len(names)))
    for r in range(reps):
        i = rng.integers(0, len(d), len(d))
        bs[r] = [cindex(t[i], e[i], cols[n][i]) for n in names]
    out = {}
    for j, n in enumerate(names):
        out[n] = {"c_index": cindex(t, e, cols[n]), "ci_low": float(np.quantile(bs[:, j], .025)), "ci_high": float(np.quantile(bs[:, j], .975))}
        if j:
            dlt = bs[:, 0] - bs[:, j]
            out[n].update({"index_minus_this": out[names[0]]["c_index"] - out[n]["c_index"], "delta_ci_low": float(np.quantile(dlt, .025)), "delta_ci_high": float(np.quantile(dlt, .975))})
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = json.loads((V3.S18 / "specification_ef.json").read_text())
    thr, a, b = spec["thresholds"]["sens90"], spec["recalibration"]["intercept"], spec["recalibration"]["coef"][0]
    lat = {"mimic": np.load(S39 / "latents_mimic.npy")}
    feat = {"mimic": np.load(S40 / "features_mimic.npy")}
    coh, pos = cohorts(thr, a, b, lat, feat)
    Ztr = lat["mimic"][pos.beat_row.to_numpy()]
    mu, sd = Ztr.mean(0), Ztr.std(0)
    Zs, qrs_tr = (Ztr - mu) / sd, feat["mimic"][pos.beat_row.to_numpy(), QRS]
    lat_std = lambda d: (lat[d.source.iloc[0]][d.beat_row.to_numpy()] - mu) / sd  # noqa: E731
    rec = {s: d[d.label.eq(1)].reset_index(drop=True) for s, d in coh.items()}
    dcl = {s: d[d.label.eq(0)].reset_index(drop=True) for s, d in coh.items()}
    summary = {"threshold_sens90": thr, "training_screen_positive_ecgs": len(pos),
               "cohorts": {s: {"patients": len(d), "recovered": suppress(d.event.sum()), "median_followup_days": float(d.time.median())} for s, d in rec.items()}}

    # ---- 1. method × number of classes; reclustering; the 5 subtypes in the training cohort
    grid, summary["recluster_k5"] = specification_grid(Zs, qrs_tr, rec, lat_std)
    grid.to_csv(FIG / "recovery_grid.csv", index=False)
    g_ = grid[grid.hr.notna()]
    summary["grid"] = {COHORTS[s]: {"specifications_with_wide_class": int(g_.cohort.eq(COHORTS[s]).sum()), "hr_min": float(g_[g_.cohort.eq(COHORTS[s])].hr.min()),
                                    "hr_max": float(g_[g_.cohort.eq(COHORTS[s])].hr.max()), "ci_below_1": int((g_[g_.cohort.eq(COHORTS[s])].hr_ci_high < 1).sum())} for s in ("training", "pooled")}
    main_model = S42.Subtyping(Ztr, qrs_tr, S42.K_MAIN)
    names5 = S42.SUBTYPE_NAMES[S42.K_MAIN]
    sub = {s: main_model.assign(lat[d.source.iloc[0]][d.beat_row.to_numpy()]) for s, d in rec.items()}
    ref = int(np.bincount(main_model.train_labels).argmax())
    r5, info5 = S42.followup_by_subtype(rec["training"].assign(sub=sub["training"]), sub["training"], rec["training"].qrs.to_numpy(), S42.K_MAIN, names5, ref, "recovery", 1,
                                         {"k": S42.K_MAIN, "set": "training"}, None)
    pd.DataFrame(r5).to_csv(FIG / "recovery_subtypes_training.csv", index=False)
    summary["k5_training_recovery"] = info5

    # ---- 2. conventional markers
    flags = S34.machine_reports(pd.concat([rec["training"].study_id, rec["pooled"].study_id]))
    markers = []
    for s, d in rec.items():
        q = np.nan_to_num(d.qrs.to_numpy(), nan=np.nanmedian(qrs_tr))
        items = [("QRS duration, per 10 ms", q / 10, False), ("QRS duration >=120 ms", (q >= WIDE_MS).astype(float), True),
                 ("Heart rate, per 10/min", np.nan_to_num(d.heart_rate.to_numpy(), nan=np.nanmedian(d.heart_rate)) / 10, False)]
        f = d[["study_id"]].merge(flags, on="study_id", how="left")
        items += [(f"{S34.FLAGS[k_][0]} (machine statement)", f[f"flag_{k_}"].fillna(0).to_numpy(float), True) for k_ in ("lbbb", "rbbb", "af")]
        for name, x, binary in items:
            r = {"cohort": COHORTS[s], "marker": name, "n": len(d), "events": int(d.event.sum())}
            if binary:
                r["with_marker"] = int(x.sum()) if x.sum() >= MIN_CELL else np.nan
            r.update(exposure(d, x, binary) or {})
            markers.append(r)

    # ---- 3. ECG recovery score
    tr = rec["training"]
    Zt, t_, e_ = lat_std(tr), tr.time.to_numpy(), tr.event.to_numpy()
    cv = {}
    for pen in PEN_GRID:
        lp = np.zeros(len(tr))
        for f in sorted(tr.fold.unique()):
            te = tr.fold.eq(f).to_numpy()
            lp[te] = Zt[te] @ ridge_cox(Zt[~te], t_[~te], e_[~te], pen)
        cv[pen] = (cindex(t_, e_, lp), lp)
    pen = max(cv, key=lambda p: cv[p][0])
    beta = ridge_cox(Zt, t_, e_, pen)
    full = Zt @ beta
    m_, s_ = float(full.mean()), float(full.std())
    index = {"training": (cv[pen][1] - cv[pen][1].mean()) / cv[pen][1].std()}                 # training cohort: cross-fitted
    index["pooled"] = (lat_std(rec["pooled"]) @ beta - m_) / s_
    cuts = {"training": np.quantile(index["training"], [1 / 3, 2 / 3]), "other": np.quantile((full - m_) / s_, [1 / 3, 2 / 3])}
    summary["index"] = {"penalizer": pen, "cv_c_index": {str(p): v[0] for p, v in cv.items()}, "coefficients": beta.tolist(), "training_mean": m_, "training_sd": s_,
                        "tertile_cuts": cuts["other"].tolist()}
    np.save(OUT / "index_coefficients.npy", np.concatenate([beta, [m_, s_]]))
    idx_rows, km, tert_rows = [], [], []
    labels = ["Lowest third", "Middle third", "Highest third"]
    for s, d in rec.items():
        x = index[s]
        q = np.nan_to_num(d.qrs.to_numpy(), nan=np.nanmedian(qrs_tr)) / 10
        sc = d.score.to_numpy() * 10
        r = {"cohort": COHORTS[s], "n": len(d), "events": int(d.event.sum()), **hr_of(cox(d, {"x": x}), "x")}
        band = S37.band_of(d.lvef)
        adj = {"score": {"extra": sc}, "qrs": {"extra": q}, "qrs_rate": {"extra": q, "rate": np.nan_to_num(d.heart_rate.to_numpy(), nan=np.nanmedian(d.heart_rate)) / 10},
               "lvef_bands": {"lvef_30_39": band.eq("30-39").to_numpy(float), "lvef_no_value": band.isna().to_numpy(float)}}
        f = d[["study_id"]].merge(flags, on="study_id", how="left")
        adj["qrs_bbb"] = {"extra": q, "lbbb": f.flag_lbbb.fillna(0).to_numpy(float), "rbbb": f.flag_rbbb.fillna(0).to_numpy(float)}
        for tag, extra in adj.items():
            m1 = cox(d, {"x": x, **extra})
            r.update(hr_of(m1, "x", f"hr_adj_{tag}"))
            r[f"lr_p_adj_{tag}"] = lr_p(m1, cox(d, extra), 1)
        r.update({f"{tag}_adjusted_for_index_{k_}": v for tag in ("score", "qrs") for k_, v in hr_of(cox(d, {"x": x, **adj[tag]}), "extra").items()})
        if d.event10.sum() >= MIN_CELL:                                    # event defined as a category change with an LVEF rise of at least 10 percentage points
            r.update({"events_change10": int(d.event10.sum()), **hr_of(cox(d.assign(time=d.time10, event=d.event10), {"x": x}), "x", "hr_change10")})
        cc = boot_c(d, {"index": x, "qrs": -q, "score": -sc})
        r.update({"c_index": cc["index"]["c_index"], "c_index_ci_low": cc["index"]["ci_low"], "c_index_ci_high": cc["index"]["ci_high"]})
        for n_ in ("qrs", "score"):
            r.update({f"c_{n_}": cc[n_]["c_index"], f"c_index_minus_{n_}": cc[n_]["index_minus_this"], f"c_index_minus_{n_}_ci_low": cc[n_]["delta_ci_low"], f"c_index_minus_{n_}_ci_high": cc[n_]["delta_ci_high"]})
        # mutual adjustment with the 5 subtypes
        ok = [c for c in range(S42.K_MAIN) if (sub[s] == c).sum() >= MIN_CELL and d.event[sub[s] == c].sum() >= 1]
        if len(ok) >= 2:
            dm = {f"s{c}": (sub[s] == c).astype(float) for c in ok[1:]}
            use = np.isin(sub[s], ok)
            du, dmu = d[use].reset_index(drop=True), {k_: v[use] for k_, v in dm.items()}
            both = cox(du, {"x": x[use], **dmu})
            r.update({**hr_of(both, "x", "hr_adj_subtype"), "lr_p_index_beyond_subtype": lr_p(both, cox(du, dmu), 1), "lr_p_subtype_beyond_index": lr_p(both, cox(du, {"x": x[use]}), len(dm))})
        # tertiles
        grp = np.digitize(x, cuts["training" if s == "training" else "other"])
        km_s: list = []
        tr_ = km_rows(d, grp, labels, {"cohort": COHORTS[s]}, km_s)
        if any(row.get("events_lt10") for row in tr_):                     # a group has fewer than 10 events: per group, this cohort exports only the number of patients and the HR, not event counts, cumulative incidence or curves
            tr_ = [{"cohort": row["cohort"], "group": row["group"], "n": row["n"], "events_lt10": True} for row in tr_]
        else:
            km += km_s
        if min((grp == 0).sum(), (grp == 2).sum()) >= MIN_CELL and min(d.event[grp == 0].sum(), d.event[grp == 2].sum()) >= 1:
            mt = cox(d, {"mid": (grp == 1).astype(float), "high": (grp == 2).astype(float)})
            for row, nm in zip(tr_[1:], ("mid", "high")):
                if row["n"] >= MIN_CELL and d.event[grp == labels.index(row["group"])].sum() >= 1:
                    row.update(hr_of(mt, nm))
        tert_rows += tr_
        # later decline in screen-positive patients with index LVEF≥50%
        dd = dcl[s]
        if dd.event.sum() >= MIN_CELL and (len(dd) - dd.event.sum()) >= MIN_CELL:
            xd = (lat_std(dd) @ beta - m_) / s_
            r.update({"decline_n": len(dd), "decline_events": int(dd.event.sum()), **hr_of(cox(dd, {"x": xd}), "x", "decline_hr")})
        idx_rows.append(r)
    pd.DataFrame(markers).to_csv(FIG / "recovery_markers.csv", index=False)
    pd.concat([pd.DataFrame(idx_rows).assign(table="index"), pd.DataFrame(tert_rows).assign(table="thirds")], ignore_index=True).to_csv(FIG / "recovery_index.csv", index=False)
    pd.DataFrame(km).to_csv(FIG / "recovery_km.csv", index=False)

    # ---- 4. waveform corresponding to the score (screen-positive training-set ECGs)
    import torch
    ck = torch.load(S39 / "vae.pt", map_location="cpu", weights_only=False)
    vae = S39M.VAE(ck["latent"])
    vae.load_state_dict(ck["state_dict"])
    vae.eval()
    ix = (Zs @ beta - m_) / s_
    slope = ((Ztr - Ztr.mean(0)) * (ix - ix.mean())[:, None]).mean(0) / ix.var()
    lv = np.percentile(ix, LEVELS)
    morph = S39M.decode(vae, Ztr.mean(0)[None, :] + (lv - ix.mean())[:, None] * slope[None, :], torch.device("cpu"))
    t_ms = (np.arange(morph.shape[2]) - S39M.R0) * 2
    pd.DataFrame([{"level": f"P{p}", "index": float(v), "lead": S42.LEADS[j], "time_ms": int(t), "value": float(y)}
                  for p, v, mb in zip(LEVELS, lv, morph) for j in range(12) for t, y in zip(t_ms, mb[j])]).to_csv(FIG / "recovery_beats.csv", index=False)
    Xtr = feat["mimic"][pos.beat_row.to_numpy()]
    rho = [{"measurement": NAMES[j], "spearman": float(spearmanr(ix, Xtr[:, j], nan_policy="omit").statistic)} for j in range(len(NAMES)) if np.nanstd(Xtr[:, j]) > 1e-9]
    meas = pd.DataFrame(rho).assign(abs=lambda d: d.spearman.abs()).sort_values("abs", ascending=False).drop(columns="abs")
    meas.to_csv(FIG / "recovery_measurements.csv", index=False)
    summary["index"]["spearman_with_score_training_ecgs"] = float(spearmanr(ix, pos.score).statistic)
    summary["index"]["mean_by_subtype_training_ecgs"] = {names5[c]: float(ix[main_model.train_labels == c].mean()) for c in range(S42.K_MAIN)}
    summary["index"]["top_measurements"] = meas.head(10).to_dict("records")
    write_json(OUT / "summary.json", summary)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.max_rows", 200)
    print(json.dumps(summary, indent=1, default=float))
    print(grid.round(3).to_string(index=False))
    print(pd.DataFrame(r5).drop(columns=["name"]).round(3).to_string(index=False))
    print(pd.DataFrame(markers).round(3).to_string(index=False))
    print(pd.DataFrame(idx_rows).round(3).T.to_string())
    print(pd.DataFrame(tert_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
