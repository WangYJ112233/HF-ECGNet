#!/usr/bin/env python3
"""Step 42. Waveform subtypes of ECGs classified as positive.

1. Subtyping (training set only, without any labels): for ECGs that are screen-positive by the training-set out-of-fold predictions (recalibrated
   probability ≥ the validation-set 90% sensitivity threshold), the 24 latent factors of the median beat in the β-VAE of step 39 are standardised by
   the mean and SD of these ECGs and clustered by k-means (20 random starts). For each k = 2–7, the silhouette coefficient and the bootstrap stability
   are reported (100 resamples with replacement, each reclustered; adjusted Rand index against the original partition over all ECGs);
   the main analysis uses 5 classes, and results for 3 classes are also given. Classes are numbered in ascending order of median QRS duration in the training set.
2. Assignment: screen-positive ECGs of the MIMIC-Inpatient test set, the MIMIC-Return-visit test set and the EchoNext test set go to the nearest class centre.
3. Description of each subtype: number of patients, age, sex, QRS duration and heart rate (measurements of step 40), HF-ECGNet-EF probability,
   proportions with LVEF<50% and ≤40% (Wilson 95% CI), median LVEF; machine interpretation statements in MIMIC-IV (as defined in step 34);
   365-day all-cause death (MIMIC-Inpatient test set).
   The difference between subtypes in the proportion with LVEF<50% is tested with the χ² test; whether subtype carries information beyond the
   HF-ECGNet-EF probability is tested with the likelihood-ratio test of a logistic regression.
4. Later LVEF change (definitions of step 37: echocardiograms more than 30 days after the index ECG, category change): recovery in screen-positive
   patients with index LVEF<50%, decline in screen-positive patients with index LVEF≥50%; for each subtype, the number of events, the Kaplan–Meier
   cumulative incidence and the Cox HR with the largest subtype as reference (adjusted for age, sex and index LVEF band), the overall likelihood-ratio
   test for subtype, and the likelihood-ratio test for subtype after the HF-ECGNet-EF probability or QRS duration is added to the model;
   the wide-QRS subtypes are also combined and compared with the narrow-QRS subtypes. The MIMIC-Inpatient and MIMIC-Return-visit test sets are pooled;
   cells with fewer than 10 patients are not reported.
out: outputs/3_ef/42_waveform_subtypes/; figures/data/{subtype_stability,subtype_beats,subtype_summary,subtype_flags,subtype_followup,subtype_km}.csv (aggregates only)
"""
from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, chi2_contingency
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
from hflib.common import suppress, write_json  # noqa: E402

S38, S39, S40 = V3.V3 / "38_median_beats", V3.V3 / "39_beat_autoencoder", V3.V3 / "40_beat_features"
OUT = V3.V3 / "42_waveform_subtypes"
FIG = C.ROOT / "figures" / "data"
PRED = V3.S19 / "predictions"
K_MAIN, K_ALT, K_GRID = 5, 3, (2, 3, 4, 5, 6, 7)
N_STABILITY, N_INIT, SEED = 100, 20, 20260806
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
MIN_CELL = 10
# names of the 5 classes (numbered in ascending order of median QRS duration in the training set;
# set from each class's average beat and machine interpretation statements)
SUBTYPE_NAMES = {5: ["Narrow QRS, horizontal axis", "Narrow QRS, normal axis", "Wide QRS, right bundle branch block pattern",
                     "Wide QRS, left axis, QS in precordial leads", "Wide QRS, left axis, left bundle branch block-like"],
                 3: ["Narrow QRS, horizontal axis", "Intermediate QRS, normal axis", "Wide QRS, left axis"]}
WIDE = {5: (2, 3, 4), 3: (2,)}                # the wide-QRS subtypes (0-based numbering), for the combined "wide versus narrow" comparison


def step(name: str):
    spec = importlib.util.spec_from_file_location(name, C.step_path(name))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S34, S37, S39M, S41 = step("34_known_findings"), step("37_output_and_lvef_change"), step("39_beat_autoencoder"), step("41_waveform_before_change")
NAMES = S41.NAMES
QRS, HR = NAMES.index("qrs_dur"), NAMES.index("heart_rate")
expit = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    z, p = 1.959964, k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(c - h), float(c + h)


class Subtyping:
    """Standardisation + k-means; classes are renumbered in ascending order of median QRS duration in the training set."""

    def __init__(self, Z: np.ndarray, qrs: np.ndarray, k: int):
        self.mu, self.sd, self.k = Z.mean(0), Z.std(0), k
        km = KMeans(k, n_init=N_INIT, random_state=SEED).fit(self.scale(Z))
        order = np.argsort([np.nanmedian(qrs[km.labels_ == c]) for c in range(k)])
        self.centres = km.cluster_centers_[order]
        self.train_labels = self.assign(Z)

    def scale(self, Z):
        return (Z - self.mu) / self.sd

    def assign(self, Z):
        d = ((self.scale(Z)[:, None, :] - self.centres[None, :, :]) ** 2).sum(-1)
        return d.argmin(1)


def stability(Z: np.ndarray) -> pd.DataFrame:
    Zs = (Z - Z.mean(0)) / Z.std(0)
    rng = np.random.default_rng(SEED)
    rows = []
    for k in K_GRID:
        km = KMeans(k, n_init=N_INIT, random_state=SEED).fit(Zs)
        ari = []
        for r in range(N_STABILITY):
            i = rng.choice(len(Zs), len(Zs))
            ari.append(adjusted_rand_score(km.labels_, KMeans(k, n_init=5, random_state=r).fit(Zs[i]).predict(Zs)))
        rows.append({"k": k, "silhouette": float(silhouette_score(Zs, km.labels_)), "stability_ari_mean": float(np.mean(ari)),
                     "stability_ari_q10": float(np.quantile(ari, .1)), "smallest_class": int(np.bincount(km.labels_).min())})
    return pd.DataFrame(rows)


def eval_tables(thr: float) -> dict:
    """All ECGs of each evaluation set: pid, label, label40, lvef, score, age, sex_male, median-beat row number, and the source of the latent factors
    and of the 98 measurements."""
    rows_of = S41.beat_rows()
    out = {}
    for name, f, ids in (("test", "lvef_test_index", "index_eval_ids"), ("hf_fresh", "lvef_test_hf_followup", "hf_followup_eval_ids")):
        d = pd.read_csv(PRED / f"{f}.csv.gz", usecols=["subject_id", "label", "label40", "lvef_v2", "age", "sex_male", "ecg_v3_recal"])
        d = d[d.label.notna()].rename(columns={"subject_id": "pid", "lvef_v2": "lvef", "ecg_v3_recal": "score"})
        sid = pd.read_csv(V3.S13 / f"{ids}.csv.gz", usecols=["subject_id", "study_id"]).rename(columns={"subject_id": "pid"})
        out[name] = d.merge(rows_of[name], on="pid", validate="one_to_one").merge(sid, on="pid", validate="one_to_one").assign(source="mimic")
    d = pd.read_csv(PRED / "lvef_echonext_test.csv.gz", usecols=["label", "label40", "lvef_v2", "age", "sex_male", "ecg_v3_recal"])
    d = d.rename(columns={"lvef_v2": "lvef", "ecg_v3_recal": "score"}).assign(beat_row=np.arange(len(d)), pid=np.arange(len(d)), source="echonext_test")
    out["echonext_test"] = d[d.label.notna()]
    for s in out:
        out[s] = out[s].assign(set=s, positive=lambda t: (t.score >= thr).astype(int)).reset_index(drop=True)
    return out


def describe(d: pd.DataFrame, sub: np.ndarray, X: np.ndarray, k: int, names: list, death: pd.Series | None) -> list:
    rows = []
    for c in range(k):
        m = sub == c
        g, n = d[m], int(m.sum())
        r = {"subtype": c + 1, "name": names[c], "n": n, "share": n / len(d)}
        if n >= MIN_CELL:
            y, y40 = g.label.astype(int), g.label40.dropna().astype(int)
            lo, hi = wilson(int(y.sum()), n)
            l4, h4 = wilson(int(y40.sum()), len(y40))
            r.update({"age_median": float(g.age.median()), "male": float(g.sex_male.mean()), "qrs_median_ms": float(np.nanmedian(X[m, QRS])),
                      "heart_rate_median": float(np.nanmedian(X[m, HR])), "score_median": float(g.score.median()),
                      "lvef_lt50": float(y.mean()), "lvef_lt50_ci_low": lo, "lvef_lt50_ci_high": hi,
                      "lvef_le40": float(y40.mean()) if len(y40) else np.nan, "lvef_le40_ci_low": l4, "lvef_le40_ci_high": h4,
                      "lvef_median": float(g.lvef.median()), "lvef_q25": float(g.lvef.quantile(.25)), "lvef_q75": float(g.lvef.quantile(.75))})
            if death is not None:
                dd = death.reindex(g.pid).dropna()
                if len(dd) >= MIN_CELL and dd.sum() >= MIN_CELL:                 # cells with fewer than 10 deaths are not exported
                    dl, dh = wilson(int(dd.sum()), len(dd))
                    r.update({"death_n": len(dd), "death_365d": float(dd.mean()), "death_ci_low": dl, "death_ci_high": dh})
        rows.append(r)
    return rows


def heterogeneity(d: pd.DataFrame, sub: np.ndarray, k: int) -> dict:
    """χ² test of the proportion with LVEF<50% between subtypes; likelihood-ratio test for subtype beyond the probability (logit)."""
    from sklearn.linear_model import LogisticRegression
    y = d.label.astype(int).to_numpy()
    tab = np.array([[int(((sub == c) & (y == v)).sum()) for v in (0, 1)] for c in range(k)])
    tab = tab[tab.sum(1) > 0]
    out = {"chi2_p": float(chi2_contingency(tab)[1])}
    lg = np.log(np.clip(d.score, 1e-6, 1 - 1e-6) / (1 - np.clip(d.score, 1e-6, 1 - 1e-6))).to_numpy()[:, None]
    D = np.column_stack([(sub == c).astype(float) for c in range(1, k) if (sub == c).sum() > 0])

    def loglik(X):
        p = LogisticRegression(C=1e8, max_iter=5000).fit(X, y).predict_proba(X)[:, 1]
        return float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())

    out["lr_p_beyond_score"] = float(chi2.sf(2 * (loglik(np.column_stack([lg, D])) - loglik(lg)), D.shape[1]))
    return out


def followup_by_subtype(t: pd.DataFrame, sub: np.ndarray, qrs: np.ndarray, k: int, names: list, ref: int, direction: str, lab: int, key: dict, km: list | None) -> tuple[list, dict]:
    """Screen-positive patients with index category lab and an echocardiogram after 30 days: events, cumulative incidence and HR against the
    reference subtype, for each subtype."""
    from lifelines import CoxPHFitter, KaplanMeierFitter
    keep = (t.label.eq(lab) & t.time.notna()).to_numpy()
    d, s = t[keep].reset_index(drop=True), sub[keep]
    band = S37.band_of(d.lvef)
    d["lvef_low_band"] = (band.isin(["50-54"]) if lab == 0 else band.isin(["<30"])).astype(int)
    rows, info = [], {"n": len(d), "events": int(d.event.sum())}
    ok = [c for c in range(k) if (s == c).sum() >= MIN_CELL and d.event[s == c].sum() >= 1 and (s == c).sum() - d.event[s == c].sum() >= 1]
    hr = {}
    if d.event.sum() >= MIN_CELL and ref in ok and len(ok) >= 2:
        x = d[["time", "event", "age", "sex_male", "lvef_low_band"]].astype(float)
        use = np.isin(s, ok)
        x = x[use].reset_index(drop=True)
        x = x.loc[:, x.nunique() > 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m0 = CoxPHFitter(penalizer=1e-4).fit(x, "time", "event")
            for c in ok:
                if c != ref:
                    x[f"s{c}"] = (s[use] == c).astype(float)
            m1 = CoxPHFitter(penalizer=1e-4).fit(x, "time", "event")
        info["lr_p"] = float(chi2.sf(2 * (m1.log_likelihood_ - m0.log_likelihood_), len(ok) - 1))
        info["subtypes_in_model"] = [c + 1 for c in ok]
        for c in ok:
            if c != ref:
                r_ = m1.summary.loc[f"s{c}"]
                hr[c] = (float(np.exp(r_["coef"])), float(np.exp(r_["coef lower 95%"])), float(np.exp(r_["coef upper 95%"])), float(r_["p"]))
        # whether subtype carries information beyond the HF-ECGNet-EF probability and beyond QRS duration
        dummies = [c_ for c_ in x.columns if c_.startswith("s")]
        for tag, extra in (("score", d.score.to_numpy()[use] * 10), ("qrs", np.nan_to_num(qrs[keep][use], nan=np.nanmedian(qrs)) / 10)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                xa = x.assign(extra=extra)
                ma = CoxPHFitter(penalizer=1e-4).fit(xa, "time", "event")
                mb = CoxPHFitter(penalizer=1e-4).fit(xa.drop(columns=dummies), "time", "event")
            info[f"lr_p_beyond_{tag}"] = float(chi2.sf(2 * (ma.log_likelihood_ - mb.log_likelihood_), len(dummies)))
            e_ = ma.summary.loc["extra"]
            info[f"hr_{tag}_adjusted_for_subtype"] = [float(np.exp(e_["coef"])), float(np.exp(e_["coef lower 95%"])), float(np.exp(e_["coef upper 95%"]))]
    # wide-QRS subtypes combined versus narrow-QRS subtypes
    wide = np.isin(s, WIDE[k])
    info["wide"] = {"n": int(wide.sum()), "narrow_n": int((~wide).sum())}
    if min(wide.sum(), (~wide).sum()) >= MIN_CELL:
        ew, en = int(d.event[wide].sum()), int(d.event[~wide].sum())
        if min(ew, en) >= MIN_CELL:                                         # if either group has fewer than 10 events, neither event count is exported (it could be derived from the total)
            info["wide"].update({"events": ew, "narrow_events": en})
        if min(d.event[wide].sum(), d.event[~wide].sum()) >= 1:
            xw = d[["time", "event", "age", "sex_male", "lvef_low_band"]].astype(float).assign(wide=wide.astype(float))
            xw = xw.loc[:, xw.nunique() > 1]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w_ = CoxPHFitter(penalizer=1e-4).fit(xw, "time", "event").summary.loc["wide"]
            info["wide"].update({"hr": float(np.exp(w_["coef"])), "hr_ci_low": float(np.exp(w_["coef lower 95%"])), "hr_ci_high": float(np.exp(w_["coef upper 95%"])), "p": float(w_["p"])})
    grid = np.arange(0, 3.01, .05)
    for c in range(k):
        g = d[s == c]
        r = {**key, "direction": direction, "subtype": c + 1, "name": names[c], "n": len(g), "reference": c == ref}
        if len(g) >= MIN_CELL:
            r["events"] = int(g.event.sum()) if g.event.sum() >= MIN_CELL else np.nan      # event counts below 10 are not exported
            r["events_lt10"] = bool(g.event.sum() < MIN_CELL)
            kf = KaplanMeierFitter().fit(g.time / 365.25, g.event)
            ci_ = kf.confidence_interval_survival_function_.reindex(grid, method="ffill")
            for yr in (1, 2):
                if (g.time / 365.25 >= yr).sum() >= MIN_CELL:
                    r[f"cum_incidence_{yr}y"] = float(1 - kf.survival_function_at_times(yr).iloc[0])
                    r[f"cum_incidence_{yr}y_ci_low"] = float(1 - ci_.iloc[int(round(yr / .05)), 1])
                    r[f"cum_incidence_{yr}y_ci_high"] = float(1 - ci_.iloc[int(round(yr / .05)), 0])
            if c in hr:
                r.update({"hr": hr[c][0], "hr_ci_low": hr[c][1], "hr_ci_high": hr[c][2], "hr_p": hr[c][3]})
            if km is not None:
                surv = kf.survival_function_at_times(grid).to_numpy()
                for tt, sv, lo_, hi_ in zip(grid, surv, ci_.iloc[:, 0].to_numpy(), ci_.iloc[:, 1].to_numpy()):
                    n_ = int((g.time / 365.25 >= tt).sum())
                    if n_ >= MIN_CELL:
                        km.append({**key, "direction": direction, "subtype": c + 1, "name": names[c], "years": float(tt), "cum_incidence": float(1 - sv),
                                   "ci_low": float(1 - hi_) if np.isfinite(hi_) else np.nan, "ci_high": float(1 - lo_) if np.isfinite(lo_) else np.nan, "at_risk": n_})
        rows.append(r)
    return rows, info


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = json.loads((V3.S18 / "specification_ef.json").read_text())
    thr, a, b = spec["thresholds"]["sens90"], spec["recalibration"]["intercept"], spec["recalibration"]["coef"][0]
    lat = {s: np.load(S39 / f"latents_{s}.npy") for s in ("mimic", "echonext_test")}
    feat = {s: np.load(S40 / f"features_{s}.npy") for s in ("mimic", "echonext_test")}
    mi = pd.read_csv(S38 / "mimic_index.csv.gz").assign(path=lambda d: d.path.astype(str))
    summary = {"threshold_sens90": thr, "k_main": K_MAIN, "k_alternative": K_ALT}

    # ---- training-set ECGs that are screen-positive out of fold
    dec = json.loads((V3.S17 / "decisions_ef.json").read_text())
    oof = pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["subject_id", "ecg_path", V3.LABEL]).rename(columns={"ecg_path": "path"})
    oof = oof.assign(path=oof.path.astype(str)).merge(S39M.oof_logit(dec["final"]), on="subject_id").merge(mi[mi.n_beats.ge(3)][["path", "beat_row"]], on="path")
    oof["score"] = expit(a + b * oof.logit)
    pos = oof[oof.score >= thr].reset_index(drop=True)
    Ztr, Xtr = lat["mimic"][pos.beat_row.to_numpy()], feat["mimic"][pos.beat_row.to_numpy()]
    summary["training"] = {"oof_ecgs": len(oof), "screen_positive": len(pos), "lvef_lt50_among_positive": float(pos[V3.LABEL].mean())}
    stab = stability(Ztr)
    stab.to_csv(FIG / "subtype_stability.csv", index=False)
    summary["stability"] = stab.to_dict("records")
    models = {k: Subtyping(Ztr, Xtr[:, QRS], k) for k in (K_MAIN, K_ALT)}
    summary["agreement_k5_k3_ari"] = float(adjusted_rand_score(models[K_MAIN].train_labels, models[K_ALT].train_labels))

    # ---- average beat of each subtype (positive training-set ECGs)
    beats = np.load(S38 / "mimic.npy", mmap_mode="r")
    o = np.argsort(pos.beat_row.to_numpy())
    B = np.empty((len(pos), 12, beats.shape[2]), dtype=np.float32)
    B[o] = np.asarray(beats[pos.beat_row.to_numpy()[o]], dtype=np.float32)
    t_ms = (np.arange(B.shape[2]) - S39M.R0) * 2
    rows = []
    for k, m in models.items():
        for c in range(k):
            mb = np.nanmean(B[m.train_labels == c], axis=0)
            q1, q3 = np.nanquantile(B[m.train_labels == c], [.25, .75], axis=0)
            rows += [{"k": k, "subtype": c + 1, "name": SUBTYPE_NAMES[k][c], "n": int((m.train_labels == c).sum()), "lead": LEADS[j], "time_ms": int(t), "mean": float(v), "q25": float(l_), "q75": float(h_)}
                     for j in range(12) for t, v, l_, h_ in zip(t_ms[::2], mb[j, ::2], q1[j, ::2], q3[j, ::2])]
    pd.DataFrame(rows).to_csv(FIG / "subtype_beats.csv", index=False)

    # ---- evaluation sets
    tabs = eval_tables(thr)
    death = {"test": pd.read_csv(C.S04 / "mortality_mimic.csv.gz", usecols=["subject_id", "mortality_365d"], low_memory=False).drop_duplicates("subject_id").set_index("subject_id").mortality_365d}
    flags = S34.machine_reports(pd.concat([tabs["test"].study_id, tabs["hf_fresh"].study_id]))
    mb_, mecho = S37.mimic_tables()
    fu = {"test": S37.followup_table(mb_["test"], mecho), "hf_fresh": S37.followup_table(mb_["hf_fresh"], mecho)}
    desc, flag_rows, fu_rows, km = [], [], [], []
    summary["sets"], summary["followup"] = {}, {}
    for k, m in models.items():
        names = SUBTYPE_NAMES[k]
        ref = int(np.bincount(m.train_labels).argmax())
        # training set
        tr = pos.rename(columns={V3.LABEL: "label"}).assign(label40=np.nan, lvef=np.nan, age=np.nan, sex_male=np.nan, pid=pos.subject_id)
        for r in describe(tr, m.train_labels, Xtr, k, names, None):
            desc.append({"k": k, "set": "training", **{kk: vv for kk, vv in r.items() if kk in ("subtype", "name", "n", "share", "qrs_median_ms", "heart_rate_median", "score_median", "lvef_lt50", "lvef_lt50_ci_low", "lvef_lt50_ci_high")}})
        assigned = {}
        for s, d in tabs.items():
            src = d.source.iloc[0]
            Z, X = lat[src][d.beat_row.to_numpy()], feat[src][d.beat_row.to_numpy()]
            keep = d.positive.eq(1).to_numpy() & np.isfinite(Z).all(1)
            dp, sub = d[keep].reset_index(drop=True), m.assign(Z[keep])
            assigned[s] = dp.assign(sub=sub, qrs=X[keep][:, QRS])
            for r in describe(dp, sub, X[keep], k, names, death.get(s)):
                desc.append({"k": k, "set": s, **r})
            summary["sets"].setdefault(str(k), {})[s] = {"ecgs": len(d), "screen_positive": int(d.positive.sum()), "typed": len(dp), **heterogeneity(dp, sub, k)}
        pooled = pd.concat([assigned["test"], assigned["hf_fresh"]], ignore_index=True)
        for r in describe(pooled, pooled["sub"].to_numpy(), np.concatenate([feat["mimic"][assigned[s].beat_row.to_numpy()] for s in ("test", "hf_fresh")]), k, names, None):
            desc.append({"k": k, "set": "pooled", **r})
        summary["sets"][str(k)]["pooled"] = {"typed": len(pooled), **heterogeneity(pooled, pooled["sub"].to_numpy(), k)}
        # machine interpretation statements (MIMIC-Inpatient and MIMIC-Return-visit test sets pooled)
        fl = pooled.merge(flags, on="study_id", how="left").merge(pd.read_csv(V3.S16 / "clinical" / "machine_v3.csv.gz", usecols=["study_id", "ecg_qrs_axis"]).drop_duplicates("study_id"), on="study_id", how="left")
        for c in range(k):
            g = fl[fl["sub"].eq(c)]
            if len(g) >= MIN_CELL:
                for key_, (lab_, _) in S34.FLAGS.items():
                    flag_rows.append({"k": k, "subtype": c + 1, "name": names[c], "n": len(g), "finding": lab_, "share": float(g[f"flag_{key_}"].fillna(0).mean())})
                flag_rows.append({"k": k, "subtype": c + 1, "name": names[c], "n": len(g), "finding": "QRS duration >=120 ms (machine)", "share": float(g.qrs_raw.ge(120).mean())})
                flag_rows.append({"k": k, "subtype": c + 1, "name": names[c], "n": len(g), "finding": "Heart rate >=100/min (machine)", "share": float(g.hr_raw.ge(100).mean())})
                flag_rows.append({"k": k, "subtype": c + 1, "name": names[c], "n": len(g), "finding": "QRS axis left of -30 degrees (machine)", "share": float(g.ecg_qrs_axis.lt(-30).mean())})
        # later LVEF change
        t = pd.concat([assigned[p][["pid", "sub", "qrs"]].merge(fu[p], on="pid", how="inner", validate="one_to_one") for p in ("test", "hf_fresh")], ignore_index=True)
        for direction, lab in S37.DIRECTIONS:
            r_, info = followup_by_subtype(t, t["sub"].to_numpy(), t["qrs"].to_numpy(), k, names, ref, direction, lab, {"k": k, "set": "pooled"}, km if k == K_MAIN else None)
            fu_rows += r_
            summary["followup"][f"k{k}_pooled_{direction}"] = info
    pd.DataFrame(desc).to_csv(FIG / "subtype_summary.csv", index=False)
    pd.DataFrame(flag_rows).to_csv(FIG / "subtype_flags.csv", index=False)
    pd.DataFrame(fu_rows).to_csv(FIG / "subtype_followup.csv", index=False)
    pd.DataFrame(km).to_csv(FIG / "subtype_km.csv", index=False)
    write_json(OUT / "summary.json", summary)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 200)
    print(json.dumps(summary, indent=1, default=float))
    D = pd.DataFrame(desc)
    print(D[D.k.eq(K_MAIN)].drop(columns=["k", "name"]).round(3).to_string(index=False))
    F_ = pd.DataFrame(flag_rows)
    print(F_[F_.k.eq(K_MAIN)].pivot_table(index="finding", columns="subtype", values="share", sort=False).round(2).to_string())
    print(pd.DataFrame(fu_rows).drop(columns=["name"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
