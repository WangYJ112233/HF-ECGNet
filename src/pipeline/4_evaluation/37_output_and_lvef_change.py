#!/usr/bin/env python3
"""Step 37. Relation of the HF-ECGNet-EF output to LVEF and NT-proBNP, and to later change in LVEF (Figure 3A–C, Table S6).

1. Dose-response: distribution of the recalibrated probability by LVEF band (<30, 30–39, 40–49, 50–54, ≥55) and Spearman correlation with LVEF
   (MIMIC-Inpatient test set, MIMIC-Return-visit test set, EchoNext test set); Spearman correlation with log NT-proBNP and the partial
   correlation within LVEF bands (patients with NT-proBNP in the MIMIC-Inpatient test set; values from step 36).
2. Later change in LVEF:
   - Index LVEF≥50%: first echocardiogram with LVEF<50% more than 30 days after the index ECG (reports with determinable LVEF<50%).
   - Index LVEF<50%: first echocardiogram with LVEF≥50% after 30 days.
   Only patients with at least one determinable echocardiogram after 30 days are included (the index echocardiogram itself does not count);
   follow-up ends at the last determinable echocardiogram.
   Measures: AUROC (whether the event occurs later); Kaplan–Meier cumulative incidence and log-rank test for screen-positive versus screen-negative
   patients, split at the validation-set 90%-sensitivity threshold;
   HR from Cox regression (screen-positive; per 0.1 probability), adjusted for age, sex and index LVEF band.
   Sets: MIMIC-Inpatient test set (heart-failure index pairs), MIMIC-Return-visit test set, and the two pooled.
   EchoNext has no repeat echocardiograms.
   Robustness: start times of 0, 14, 30, 60, 90 and 180 days; event defined as a category change with a change of at least 10 percentage points
   (bounds are used for qualitative reports, taking the smallest possible change).
3. Discrimination of 365-day all-cause death (patients of the MIMIC-Inpatient test set with both an LVEF label and a death label).
Reads the step 19 predictions only and calls no model. Bootstrap: 2,000 outcome-stratified resamples, same seed as the main analysis.
out: outputs/3_ef/37_output_and_lvef_change/; figures/data/{biomarker_bands,biomarker_followup,biomarker_km,biomarker_sensitivity}.csv (aggregates only)
"""
from __future__ import annotations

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
import config_core as V  # noqa: E402
from lib.core.stats import auc, strat_indices  # noqa: E402
from hflib.common import suppress, write_json  # noqa: E402

OUT = V3.V3 / "37_output_and_lvef_change"
FIG = C.ROOT / "figures" / "data"
PRED = V3.S19 / "predictions"
WASHOUT_DAYS = 30                       # main analysis: echocardiograms more than 30 days after the index ECG
WASHOUT_GRID = (0, 14, 30, 60, 90, 180)
MIN_CHANGE = 10.0                       # LVEF change of at least 10 percentage points
BANDS = [(-np.inf, 30, "<30"), (30, 40, "30-39"), (40, 50, "40-49"), (50, 55, "50-54"), (55, np.inf, ">=55")]


def band_of(v):
    out = pd.Series(pd.NA, index=v.index, dtype="object")
    for lo, hi, name in BANDS:
        out[(v >= lo) & (v < hi)] = name
    return out


def ci_boot(y, p, f=auc):
    idx = strat_indices(y, V3.BOOT_REPS, V3.BOOT_SEED)
    v = np.array([f(y[i], p[i]) for i in idx])
    return [float(x) for x in np.quantile(v, [.025, .975])]


def spearman_ci(a, b, reps=2000, seed=V3.BOOT_SEED):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    r = spearmanr(a, b).statistic
    bs = [spearmanr(a[i], b[i]).statistic for i in (rng.integers(0, len(a), len(a)) for _ in range(reps))]
    return float(r), [float(x) for x in np.quantile(bs, [.025, .975])]


# ---------------------------------------------------------------- 1. dose-response
def dose_response(summary: dict) -> pd.DataFrame:
    sets = {}
    for name, f in (("test", "lvef_test_index"), ("hf_fresh", "lvef_test_hf_followup"), ("echonext_test", "lvef_echonext_test")):
        d = pd.read_csv(PRED / f"{f}.csv.gz")
        sets[name] = d[d.label.notna()].assign(lvef=d.lvef_v2, score=d.ecg_v3_recal)
    rows = []
    for s, d in sets.items():
        d = d[d.lvef.notna()]
        r, ci = spearman_ci(d.lvef, d.score)
        summary.setdefault("spearman_lvef", {})[s] = {"n": len(d), "rho": r, "ci": ci}
        d = d.assign(band=band_of(d.lvef))
        for _, _, b in BANDS:
            g = d[d.band == b]
            if len(g) >= 10:
                q = np.quantile(g.score, [.1, .25, .5, .75, .9])
                rows.append({"set": s, "band": b, "n": len(g), "q10": q[0], "q25": q[1], "median": q[2], "q75": q[3], "q90": q[4], "mean": float(g.score.mean())})
    # NT-proBNP
    nt_path = V3.V3 / "36_ntprobnp" / "ntprobnp_mimic.csv.gz"
    if nt_path.exists():
        nt = pd.read_csv(nt_path)
        d = sets["test"].merge(nt, on="subject_id", how="inner")
        d = d[(d.ntprobnp > 0)].copy()
        r, ci = spearman_ci(np.log(d.ntprobnp), d.score)
        d["band"] = band_of(d.lvef).fillna(d.label.map({1.0: "<50 (no value)", 0.0: ">=50 (no value)"}))
        # partial correlation: both variables ranked and centred within LVEF bands
        rk = lambda v: v.groupby(d.band).rank() - v.groupby(d.band).rank().groupby(d.band).transform("mean")  # noqa: E731
        pr, pci = spearman_ci(rk(np.log(d.ntprobnp)), rk(d.score))
        summary["spearman_ntprobnp"] = {"test": {"n": len(d), "rho": r, "ci": ci, "rho_within_lvef_band": pr, "ci_within_lvef_band": pci}}
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. later LVEF
def mimic_tables() -> tuple[dict, pd.DataFrame]:
    """Index tables of the MIMIC-Inpatient test set (test) and the MIMIC-Return-visit test set (hf_fresh) (pid, t0, label, score, age, sex_male, lvef,
    lo0, hi0) and all determinable echocardiograms (pid, time, y50, lo, hi).

    lo / hi: the LVEF value; identical for point values and ranges (midpoint); ">X%" has only lo = X and "<X%" has only hi = X.
    """
    echo = pd.read_csv(V.S07 / "echo_v2.csv.gz", usecols=["subject_id", "measurement_id", "measurement_datetime", "lvef", "lvef_upper", "kind"], parse_dates=["measurement_datetime"])
    echo = echo.merge(pd.read_csv(V3.S13 / "echo_v3.csv.gz", usecols=["measurement_id", "y50", "lvef_v2"]), on="measurement_id")
    echo = echo[echo.y50.notna()]
    echo["lo"] = echo.lvef_v2.fillna(echo.lvef.where(echo.kind.eq("greater_than")))
    echo["hi"] = echo.lvef_v2.fillna(echo.lvef_upper.where(echo.kind.eq("less_than")))
    echo = echo.rename(columns={"subject_id": "pid", "measurement_datetime": "time", "measurement_id": "eid"})
    base = {}
    for name, f, ids in (("test", "lvef_test_index", "index_eval_ids"), ("hf_fresh", "lvef_test_hf_followup", "hf_followup_eval_ids")):
        p = pd.read_csv(PRED / f"{f}.csv.gz")
        p = p[p.label.notna()]
        t0 = pd.read_csv(V3.S13 / f"{ids}.csv.gz", usecols=["subject_id", "ecg_time", "measurement_id"], parse_dates=["ecg_time"]).rename(columns={"ecg_time": "t0"})
        d = p.merge(t0, on="subject_id", how="left", validate="one_to_one").merge(echo[["eid", "lo", "hi"]].rename(columns={"eid": "measurement_id", "lo": "lo0", "hi": "hi0"}), on="measurement_id", how="left")
        base[name] = pd.DataFrame({"pid": d.subject_id, "t0": d.t0, "label": d.label.astype(int), "score": d.ecg_v3_recal, "age": d.age, "sex_male": d.sex_male,
                                   "lvef": d.lvef_v2, "lo0": d.lo0, "hi0": d.hi0, "eid0": d.measurement_id, "set": name})
    return base, echo[["pid", "eid", "time", "y50", "lo", "hi"]]


def followup_table(base: pd.DataFrame, echo: pd.DataFrame, washout: float = WASHOUT_DAYS, min_change: float = 0.0) -> pd.DataFrame:
    """Per index patient: whether there is a determinable echocardiogram more than washout days after the index ECG (excluding the index
    echocardiogram), the event (LVEF category opposite to the index; with min_change>0 the change must also be at least that large) and the time.

    The change is taken at its smallest possible value: decline = index lo − follow-up hi, recovery = follow-up lo − index hi; a missing bound
    (qualitative reports for which the size of the change cannot be determined) is not counted as an event.
    """
    e = base[["pid", "t0", "label", "lo0", "hi0", "eid0"]].merge(echo, on="pid")
    e["days"] = (e.time - e.t0).dt.total_seconds() / 86400
    e = e[(e.days > washout) & e.eid.ne(e.eid0)]                          # the index echocardiogram itself is not a follow-up
    ev = e.y50.astype(int).ne(e.label)
    if min_change > 0:
        change = np.where(e.label.eq(0), e.lo0 - e.hi, e.lo - e.hi0)
        ev &= change >= min_change                                       # comparisons with NaN are False
    e = e.assign(event=ev.astype(int)).sort_values("days")
    g = e.groupby("pid")
    first = e[e.event.eq(1)].groupby("pid").days.first()
    fu = pd.DataFrame({"last": g.days.last(), "n_echo": g.size()})
    fu["event"] = fu.index.isin(first.index).astype(int)
    fu["time"] = first.reindex(fu.index).fillna(fu["last"])
    return base.merge(fu[["event", "time", "n_echo"]], left_on="pid", right_index=True, how="left")


def cox(d: pd.DataFrame, expo: str) -> dict:
    from lifelines import CoxPHFitter
    x = d[["time", "event", expo, "age", "sex_male", "lvef_low_band"]].astype(float)
    x = x.loc[:, x.nunique() > 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = CoxPHFitter().fit(x, "time", "event")
    s = m.summary.loc[expo]
    return {"hr": float(np.exp(s["coef"])), "ci_low": float(np.exp(s["coef lower 95%"])), "ci_high": float(np.exp(s["coef upper 95%"])), "p": float(s["p"])}


DIRECTIONS = (("decline", 0), ("recovery", 1))


def analyse(tab: pd.DataFrame, direction: str, lab: int, thr: float, km: list | None = None, key: dict | None = None) -> dict | None:
    """All measures for one set and one direction; returns None with fewer than 10 events or non-events."""
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    base = tab[tab.label.eq(lab)]
    d = base[base.time.notna()].copy()
    d["positive"] = (d.score >= thr).astype(int)
    d["per_0_1"] = d.score * 10
    band = band_of(d.lvef)
    d["lvef_low_band"] = (band.isin(["50-54"]) if lab == 0 else band.isin(["<30"])).astype(int)   # index LVEF next to the cut-off / in the lowest band
    y, p = d.event.to_numpy(int), d.score.to_numpy(float)
    if y.sum() < 10 or (len(y) - y.sum()) < 10:
        return None
    sign = 1 if direction == "decline" else -1                           # recovery: the lower the score, the more likely the recovery
    lo, hi = ci_boot(y, sign * p)
    pos, neg = d[d.positive.eq(1)], d[d.positive.eq(0)]
    r = {"direction": direction, "index_patients": len(base), "with_followup_echo": len(d), "events": int(y.sum()),
         "median_followup_days": float(d.time.median()), "auroc": auc(y, sign * p), "auroc_ci_low": lo, "auroc_ci_high": hi,
         "positive_n": len(pos), "event_rate_positive": float(pos.event.mean()) if len(pos) >= 10 else np.nan,
         "event_rate_negative": float(neg.event.mean()) if len(neg) >= 10 else np.nan}
    c = cox(d, "per_0_1")
    r.update({"hr_per_0_1": c["hr"], "hr_per_0_1_ci_low": c["ci_low"], "hr_per_0_1_ci_high": c["ci_high"], "hr_per_0_1_p": c["p"]})
    if len(pos) >= 10 and len(neg) >= 10 and min(pos.event.sum(), neg.event.sum()) >= 1:
        c = cox(d, "positive")
        r.update({"hr_positive": c["hr"], "hr_positive_ci_low": c["ci_low"], "hr_positive_ci_high": c["ci_high"], "hr_positive_p": c["p"]})
        r["logrank_p"] = float(logrank_test(pos.time, neg.time, pos.event, neg.event).p_value)
        if km is not None:
            grid = np.arange(0, 5.01, .05)
            for g, gl in ((pos, "Screen positive"), (neg, "Screen negative")):
                k = KaplanMeierFitter().fit(g.time / 365.25, g.event)
                surv = k.survival_function_at_times(grid).to_numpy()
                ci_ = k.confidence_interval_survival_function_.reindex(grid, method="ffill")
                at_risk = [int((g.time / 365.25 >= t).sum()) for t in grid]
                for t, sv, lo_, hi_, n_ in zip(grid, surv, ci_.iloc[:, 0].to_numpy(), ci_.iloc[:, 1].to_numpy(), at_risk):
                    if n_ >= 10:
                        km.append({**(key or {}), "direction": direction, "group": gl, "years": float(t), "cum_incidence": float(1 - sv),
                                   "ci_low": float(1 - hi_) if np.isfinite(hi_) else np.nan, "ci_high": float(1 - lo_) if np.isfinite(lo_) else np.nan, "at_risk": n_})
    return r


def followup(summary: dict):
    """Main analysis (30 days, change of LVEF category), events with a change of at least 10 percentage points, and results for different washout periods."""
    thr = json.loads((V3.S18 / "specification_ef.json").read_text())["thresholds"]["sens90"]
    mb, mecho = mimic_tables()
    sources = {"test": (mb["test"], mecho), "hf_fresh": (mb["hf_fresh"], mecho)}

    def tables(washout, min_change):
        t = {s: followup_table(b, e, washout, min_change) for s, (b, e) in sources.items()}
        t["pooled"] = pd.concat([t["test"], t["hf_fresh"]], ignore_index=True)
        return t

    rows, km, sens = [], [], []
    for definition, mc in (("category", 0.0), ("category_change10", MIN_CHANGE)):
        for w in WASHOUT_GRID:
            tabs = tables(w, mc)
            main = w == WASHOUT_DAYS
            for direction, lab in DIRECTIONS:
                for s in ("test", "hf_fresh", "pooled"):
                    key = {"definition": definition, "set": s}
                    r = analyse(tabs[s], direction, lab, thr, km if main else None, key)
                    if r is None:
                        continue
                    if main:
                        rows.append({**key, **r})
                    if s == "pooled":
                        sens.append({**key, "washout_days": w, **r})
    # time from the index ECG to the first later echocardiogram (no washout, index echocardiogram excluded), and how many of the later
    # echocardiograms within 30 days in the MIMIC-Inpatient test set were done before discharge from the index admission
    x = pd.concat([mb["test"], mb["hf_fresh"]])[["pid", "t0", "set", "eid0"]].merge(mecho, on="pid")
    x["days"] = (x.time - x.t0).dt.total_seconds() / 86400
    first = x[(x.days > 0) & x.eid.ne(x.eid0)].groupby(["set", "pid"]).days.min()
    summary["first_later_echo"] = {"pooled": {"patients_with_later_echo": len(first), "first_within_14d": int((first <= 14).sum()),
                                              "first_within_30d": int((first <= 30).sum()), "first_within_90d": int((first <= 90).sum())}}
    ids = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", usecols=["subject_id", "hadm_id"])
    dis = pd.read_csv(C.S01 / "mimic_hf_clinical.csv.gz", usecols=["hadm_id", "dischtime"], parse_dates=["dischtime"], low_memory=False).drop_duplicates("hadm_id")
    x = mb["test"][["pid", "t0", "eid0"]].merge(ids.merge(dis, on="hadm_id", how="left"), left_on="pid", right_on="subject_id").merge(mecho, on="pid")
    x["days"] = (x.time - x.t0).dt.total_seconds() / 86400
    x = x[(x.days > 0) & (x.days <= 30) & x.eid.ne(x.eid0)]
    summary["first_later_echo"]["test_echoes_within_30d"] = {"echoes": len(x), "before_index_discharge": int((x.time <= x.dischtime).sum())}
    summary["threshold_sens90"] = thr
    summary["washout_days"], summary["washout_grid"], summary["min_change_points"] = WASHOUT_DAYS, list(WASHOUT_GRID), MIN_CHANGE
    return pd.DataFrame(rows), pd.DataFrame(km), pd.DataFrame(sens)


def death(summary: dict) -> None:
    """Discrimination of 365-day all-cause death by the HF-ECGNet-EF output (patients with both an LVEF label and a death label)."""
    ti = pd.read_csv(PRED / "lvef_test_index.csv.gz", usecols=["subject_id", "label", "ecg_v3"])
    m = pd.read_csv(C.S04 / "mortality_mimic.csv.gz", usecols=["subject_id", "mortality_365d"], low_memory=False)
    d = ti[ti.label.notna()].merge(m, on="subject_id")
    d = d[d.mortality_365d.notna()]
    y, p = d.mortality_365d.astype(int).to_numpy(), d.ecg_v3.to_numpy(float)
    summary["death_365d"] = {"test": {"n": len(d), "deaths": int(y.sum()), "auroc": auc(y, p), "ci": ci_boot(y, p)}}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    death(summary)
    bands = dose_response(summary)
    fu, km, sens = followup(summary)
    for name, d in (("biomarker_bands", bands), ("biomarker_followup", fu), ("biomarker_km", km), ("biomarker_sensitivity", sens)):
        d.to_csv(OUT / f"{name}.csv", index=False)
        d.to_csv(FIG / f"{name}.csv", index=False)
    write_json(OUT / "summary.json", summary)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(json.dumps(summary, indent=1))
    print(bands.round(3).to_string(index=False))
    print(fu.round(3).T.to_string())
    print(sens[["definition", "set", "washout_days", "direction", "with_followup_echo", "events", "auroc", "event_rate_positive", "event_rate_negative",
                "hr_positive", "hr_positive_ci_low", "hr_positive_ci_high", "hr_per_0_1", "hr_per_0_1_ci_low", "hr_per_0_1_ci_high"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
