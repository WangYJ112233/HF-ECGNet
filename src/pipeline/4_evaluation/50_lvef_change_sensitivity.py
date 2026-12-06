#!/usr/bin/env python3
"""Step 50. Later change in LVEF: sensitivity analyses for competing risk, interval censoring and follow-up echocardiograms.

Main analysis (step 37): MIMIC-Inpatient and MIMIC-Return-visit test sets pooled; first LVEF<50% (decline) or ≥50% (recovery)
more than 30 days after the baseline ECG;
the Cox model is adjusted for age, sex and baseline LVEF band (decline: 50–54%; recovery: <30%); ECG positive = recalibrated probability ≥ the
validation-set 90%-sensitivity threshold.
This step reuses the table builders of step 37; it reads only the predictions and the echocardiogram timeline and calls no model.

1. Competing risk: patients without an LVEF event are followed to death or to the end of death-record coverage (365 days after the last discharge),
   or to the last echocardiogram if that is later; death before the event is the competing event. Fine–Gray model (R survival::finegray + coxph).
2. Interval censoring: the event interval is (last earlier echocardiogram without the event, echocardiogram showing the event]; patients without an
   event are right-censored at the last echocardiogram;
   proportional hazards model with a piecewise-constant baseline hazard (breakpoints 0.5, 1, 2 and 4 years; lifelines
   CoxPHFitter.fit_interval_censoring); the 95% CI is the Wald interval of the model.
3. Follow-up echocardiograms are ordered on clinical need:
   a. baseline characteristics of patients with and without a follow-up echocardiogram; inverse probability weighting (logistic model for the
      probability of having a follow-up echocardiogram after 30 days, with covariates age, sex, baseline LVEF band,
      coronary artery disease, hypertension, diabetes, atrial fibrillation/flutter, chronic kidney disease, the ECG result and the test set;
      weights truncated at the 1st/99th percentiles), weighted Cox, robust standard errors;
   b. follow-up frequency: follow-up echocardiograms per person-year (number of echocardiograms more than 30 days after the baseline ECG /
      person-years from 30 days to the end of follow-up) and days to the first follow-up echocardiogram;
   c. first follow-up echocardiogram only: logistic regression with the outcome that the LVEF category has changed at the first follow-up
      echocardiogram, adjusted for age, sex, baseline LVEF band and log(days to that echocardiogram);
   d. the main Cox model further adjusted for a visible ECG abnormality (machine-read LBBB, RBBB, atrial fibrillation/flutter, left ventricular
      hypertrophy, infarction, low voltage or pacing, or QRS≥120 ms, or heart rate≥100 beats/min).
A direction with fewer than 10 events or non-events is not reported. Summary statistics only (the patient-level analysis table is kept
under outputs only while R reads it).
out: outputs/3_ef/50_lvef_change_sensitivity/{results.csv, characteristics.csv, frequency.csv, deaths.csv, summary.json}
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # src/
sys.path.insert(0, str(HERE.parents[1]))
import config as C  # noqa: E402
import config_ef as V3  # noqa: E402
from hflib.common import write_json  # noqa: E402


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S37 = _module(C.step_path("37_output_and_lvef_change"), "s37")
S34 = _module(C.step_path("34_known_findings"), "s34")
S23 = _module(C.step_path("23_clinical_candidates"), "s23")
OUT = V3.V3 / "50_lvef_change_sensitivity"
RSCRIPT = C.RSCRIPT
WASHOUT = S37.WASHOUT_DAYS
COMORB = ["CAD", "Hypertension", "Diabetes", "AF_AFL", "CKD"]
MIN_CELL = 10
IC_BREAKS = [0.5, 1, 2, 4]                                          # breakpoints (years) of the piecewise-constant baseline hazard of the interval-censoring model


# ---------------------------------------------------------------- tables
def death_coverage() -> pd.DataFrame:
    """Time of death (NaT if none) and end of death-record coverage for each patient."""
    m = pd.read_csv(C.S01 / "mimic_hf_clinical.csv.gz", usecols=["subject_id", "dod", "deathtime", "last_seen_dischtime"], low_memory=False)
    death = pd.to_datetime(m.deathtime, errors="coerce").combine_first(pd.to_datetime(m.dod, errors="coerce").dt.normalize() + pd.Timedelta(hours=23, minutes=59))
    cov = pd.to_datetime(m.last_seen_dischtime, errors="coerce") + pd.Timedelta(days=365)
    return pd.DataFrame({"pid": m.subject_id.astype("int64"), "death": death, "coverage_end": cov})


def covariates(base: pd.DataFrame) -> pd.DataFrame:
    """Comorbidities and the visible-ECG-abnormality flag."""
    hf = pd.read_csv(C.S01 / "mimic_hf_clinical.csv.gz", usecols=["subject_id", "hadm_id", "comorbidity_af"], low_memory=False).rename(columns={"subject_id": "pid"})
    x = base[["pid"]].merge(hf, on="pid", how="left")
    fl = S23.icd_flags(x.rename(columns={"pid": "subject_id"})[["subject_id", "hadm_id"]])
    out = pd.DataFrame({"pid": x.pid, "CAD": fl.CAD.to_numpy(), "Hypertension": fl.Hypertension.to_numpy(), "Diabetes": fl.Diabetes.to_numpy(),
                        "AF_AFL": x.comorbidity_af.fillna(False).astype(float).to_numpy(), "CKD": fl.CKD.to_numpy()})
    ids = pd.concat([pd.read_csv(V3.S13 / f"{f}.csv.gz", usecols=["subject_id", "study_id"]) for f in ("index_eval_ids", "hf_followup_eval_ids")])
    ids = ids.drop_duplicates("subject_id").rename(columns={"subject_id": "pid"})
    st = base[["pid"]].merge(ids, on="pid", how="left")
    mr = S34.machine_reports(st.study_id.astype("int64"))
    mr = st.merge(mr.drop_duplicates("study_id"), on="study_id", how="left")
    major = mr[[f"flag_{k}" for k in S34.MAJOR]].fillna(0).astype(bool).any(axis=1) | mr.qrs_raw.ge(120) | mr.hr_raw.ge(100)
    out["abnormal"] = major.astype(float).to_numpy()
    return out


def build(summary: dict) -> dict:
    thr = json.loads((V3.S18 / "specification_ef.json").read_text())["thresholds"]["sens90"]
    mb, mecho = S37.mimic_tables()
    b, e = pd.concat([mb["test"], mb["hf_fresh"]], ignore_index=True), mecho
    t = S37.followup_table(b, e, WASHOUT, 0.0)                        # same events and times as the main analysis
    # days of all later echocardiograms (index echocardiogram excluded): interval lower bounds, echo frequency and first follow-up echo
    x = b[["pid", "t0", "label", "eid0"]].merge(e, on="pid")
    x["days"] = (x.time - x.t0).dt.total_seconds() / 86400
    x = x[(x.days > 0) & x.eid.ne(x.eid0)].sort_values(["pid", "days"])
    x["changed"] = x.y50.astype(int).ne(x.label).astype(int)
    after = x[x.days > WASHOUT]
    first = after.groupby("pid").head(1).set_index("pid")
    t = t.merge(first[["days", "changed"]].rename(columns={"days": "first_days", "changed": "first_changed"}), left_on="pid", right_index=True, how="left")
    t = t.merge(after.groupby("pid").size().rename("n_after"), left_on="pid", right_index=True, how="left")
    # interval lower bound: the last echocardiogram without the event before the one that showed it (any time > 0); 0 if there is none
    ev = t[t.event.eq(1)][["pid", "time"]].rename(columns={"time": "ev_day"})
    lo = x.merge(ev, on="pid")
    lo = lo[(lo.days < lo.ev_day) & lo.changed.eq(0)].groupby("pid").days.max()
    t["ic_lower"] = np.where(t.event.eq(1), t.pid.map(lo).fillna(0.0), t.time)
    t["ic_upper"] = np.where(t.event.eq(1), t.time, np.inf)
    # death and end of coverage (days)
    t = t.merge(death_coverage(), on="pid", how="left")
    t["death_day"] = (t.death - t.t0).dt.total_seconds() / 86400
    t["cov_day"] = (t.coverage_end - t.t0).dt.total_seconds() / 86400
    t = t.merge(covariates(t), on="pid", how="left")
    t["positive"] = (t.score >= thr).astype(int)
    t["per_0_1"] = t.score * 10
    t["has_fu"] = t.time.notna().astype(int)
    t["band"] = S37.band_of(t.lvef)
    t["is_hf_fresh"] = t.set.eq("hf_fresh").astype(float)
    summary["threshold"] = thr
    return {"pooled": t}


def direction_table(t: pd.DataFrame, lab: int) -> pd.DataFrame:
    d = t[t.label.eq(lab)].copy()
    d["lvef_low_band"] = (d.band.isin(["50-54"]) if lab == 0 else d.band.isin(["<30"])).astype(int)
    return d


# ---------------------------------------------------------------- models
def logit_fit(X: np.ndarray, y: np.ndarray, iters: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Unpenalized logistic regression (Newton–Raphson); returns the coefficients and the covariance matrix (inverse Hessian); X already contains the intercept column."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        H = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-X @ b))
    return b, np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))


def cox(d: pd.DataFrame, expo: str, extra: tuple = (), weights: str | None = None) -> dict | None:
    from lifelines import CoxPHFitter
    cols = ["time", "event", expo, "age", "sex_male", "lvef_low_band", *extra] + ([weights] if weights else [])
    x = d[cols].dropna().astype(float)
    x = x.loc[:, (x.nunique() > 1) | x.columns.isin(["time", "event"])]
    if expo not in x:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = CoxPHFitter().fit(x, "time", "event", weights_col=weights, robust=bool(weights))
    s = m.summary.loc[expo]
    return {"est": float(np.exp(s["coef"])), "lo": float(np.exp(s["coef lower 95%"])), "hi": float(np.exp(s["coef upper 95%"])), "n": len(x), "events": int(x.event.sum())}


def cox_ic(d: pd.DataFrame, expo: str) -> dict | None:
    from lifelines import CoxPHFitter
    x = d[["ic_lower", "ic_upper", "event", expo, "age", "sex_male", "lvef_low_band"]].dropna(subset=["ic_lower", expo, "age", "sex_male"]).astype(float)
    x["ic_lower"] = x.ic_lower.clip(lower=0.5) / 365.25              # years; half a day when the lower bound of the interval is 0
    x["ic_upper"] = x.ic_upper / 365.25
    x["age"] = x.age - x.age.mean()
    x = x.drop(columns="event")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = CoxPHFitter(baseline_estimation_method="piecewise", breakpoints=IC_BREAKS).fit_interval_censoring(x, "ic_lower", "ic_upper")
    s = m.summary.loc[("beta_", expo)]                               # model with a piecewise-constant baseline: the coefficients are under beta_
    return {"est": float(np.exp(s["coef"])), "lo": float(np.exp(s["coef lower 95%"])), "hi": float(np.exp(s["coef upper 95%"])), "n": len(x),
            "events": int(np.isfinite(x.ic_upper).sum())}


def logistic(d: pd.DataFrame, expo: str) -> dict | None:
    x = d[["first_changed", expo, "age", "sex_male", "lvef_low_band", "first_days"]].dropna().astype(float)
    x["log_days"] = np.log(x.pop("first_days"))
    y = x.pop("first_changed").to_numpy()
    if y.sum() < MIN_CELL or (len(y) - y.sum()) < MIN_CELL:
        return None
    x = x.loc[:, x.nunique() > 1]
    b, cov = logit_fit(np.column_stack([np.ones(len(x)), x.to_numpy()]), y)
    j = 1 + list(x.columns).index(expo); se = np.sqrt(cov[j, j])
    return {"est": float(np.exp(b[j])), "lo": float(np.exp(b[j] - 1.96 * se)), "hi": float(np.exp(b[j] + 1.96 * se)), "n": len(y), "events": int(y.sum())}


def ipw(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Estimate the probability of a follow-up echocardiogram after 30 days and return the patients with follow-up, with weights."""
    X = pd.get_dummies(d.band.fillna("missing"), prefix="band", drop_first=True).astype(float)
    cols = ["age", "sex_male", "positive", *COMORB, "is_hf_fresh"]
    X = pd.concat([d[cols].astype(float).reset_index(drop=True), X.reset_index(drop=True)], axis=1)
    X = X.loc[:, X.nunique() > 1]
    ok = X.notna().all(axis=1).to_numpy()
    Z = np.column_stack([np.ones(ok.sum()), X[ok].to_numpy()])
    b, _ = logit_fit(Z, d.has_fu.to_numpy()[ok].astype(float))
    p = np.full(len(d), np.nan)
    p[ok] = 1 / (1 + np.exp(-Z @ b))
    w = 1 / p
    fu = d.has_fu.eq(1).to_numpy() & ok
    lo, hi = np.nanquantile(w[fu], [.01, .99])
    out = d.assign(w=np.clip(w, lo, hi))
    return out[fu], {"ps_min": float(np.nanmin(p[ok])), "ps_max": float(np.nanmax(p[ok])), "w_trunc": [float(lo), float(hi)]}


def finegray(d: pd.DataFrame, tag: str) -> pd.DataFrame:
    """Write the competing-risk analysis table and call R (survival::finegray)."""
    f = d.copy()
    end = np.fmax(f.time, np.fmin(f.death_day.fillna(np.inf), f.cov_day))          # end of follow-up: death or end of coverage, or the last echocardiogram if later
    died = f.death_day.notna() & (f.death_day <= f.cov_day.fillna(np.inf))
    f["fg_status"] = np.where(f.event.eq(1), 1, np.where(died & (f.death_day >= f.time), 2, 0))
    f["fg_time"] = np.where(f.event.eq(1), f.time, np.where(f.fg_status.eq(2), f.death_day, end))
    f = f[np.isfinite(f.fg_time) & (f.fg_time > 0)]
    path = OUT / f"fg_{tag}.csv"
    f[["fg_time", "fg_status", "positive", "per_0_1", "age", "sex_male", "lvef_low_band"]].to_csv(path, index=False)
    res = subprocess.run([RSCRIPT, str(HERE / "50b_finegray.R"), str(path)], capture_output=True, text=True)
    if res.returncode:
        raise RuntimeError(res.stderr[-2000:])
    out = pd.read_csv(OUT / f"fg_{tag}_result.csv")
    path.unlink()                                                                    # the patient-level table is deleted once it has been used
    return out, f


# ---------------------------------------------------------------- run
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary, rows, chars, freq, deaths = {}, [], [], [], []
    tabs = build(summary)
    for s, t in tabs.items():
        for direction, lab in S37.DIRECTIONS:
            dall = direction_table(t, lab)
            d = dall[dall.has_fu.eq(1)]
            key = {"set": s, "direction": direction}
            if d.event.sum() < MIN_CELL or (len(d) - d.event.sum()) < MIN_CELL:
                summary.setdefault("not_reported", []).append(key)
                continue

            def add(analysis, expo, r):
                if r is not None:
                    rows.append({**key, "analysis": analysis, "exposure": expo, **r})
            for expo in ("positive", "per_0_1"):
                add("Main (Cox)", expo, cox(d, expo))
                add("Interval-censored PH", expo, cox_ic(d, expo))
                add("Adjusted for visible ECG abnormality", expo, cox(d, expo, extra=("abnormal",)))
                add("First follow-up echo only (logistic, OR)", expo, logistic(d, expo))
            dw, info = ipw(dall)
            summary.setdefault("ipw", {})[f"{s}_{direction}"] = info
            for expo in ("positive", "per_0_1"):
                add("Inverse probability of a follow-up echo (weighted Cox)", expo, cox(dw, expo, weights="w"))
            fg, f = finegray(d, f"{s}_{direction}")
            for _, r in fg.iterrows():
                add("Fine–Gray (death as competing event)", r.exposure, {"est": r.est, "lo": r.lo, "hi": r.hi, "n": int(r.n), "events": int(r.events)})
            # deaths before the event
            for g, gl in ((1, "ECG positive"), (0, "ECG negative")):
                ff = f[f.positive.eq(g)]
                deaths.append({**key, "group": gl, "patients": len(ff), "events": int(ff.fg_status.eq(1).sum()), "deaths_before_event": int(ff.fg_status.eq(2).sum()),
                               "median_followup_years": float(np.median(ff.fg_time) / 365.25)})
            # baseline characteristics of patients with and without a follow-up echocardiogram
            for h, hl in ((1, "With follow-up echo"), (0, "Without follow-up echo")):
                g = dall[dall.has_fu.eq(h)]
                r = {**key, "group": hl, "n": len(g), "age_median": float(g.age.median()), "male_pct": 100 * float(g.sex_male.mean()),
                     "ecg_positive_pct": 100 * float(g.positive.mean())}
                for k in COMORB:
                    r[f"{k}_pct"] = 100 * float(g[k].mean())
                for b_ in ("<30", "30-39", "40-49", "50-54", ">=55"):
                    r[f"band_{b_}_pct"] = 100 * float(g.band.eq(b_).mean())
                chars.append(r)
            # follow-up frequency and time to the first follow-up echocardiogram
            for g, gl in ((1, "ECG positive"), (0, "ECG negative")):
                ff = d[d.positive.eq(g)]
                end = np.fmax(ff.time, np.fmin(ff.death_day.fillna(np.inf), ff.cov_day))
                py = (np.clip(end - WASHOUT, 0, None)).sum() / 365.25
                q = np.quantile(ff.first_days, [.25, .5, .75])
                freq.append({**key, "group": gl, "patients": len(ff), "echoes_after_30d": int(ff.n_after.sum()), "person_years": float(py),
                             "echoes_per_person_year": float(ff.n_after.sum() / py) if py > 0 else np.nan,
                             "days_to_first_q25": q[0], "days_to_first_median": q[1], "days_to_first_q75": q[2]})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(chars).to_csv(OUT / "characteristics.csv", index=False)
    pd.DataFrame(freq).to_csv(OUT / "frequency.csv", index=False)
    pd.DataFrame(deaths).to_csv(OUT / "deaths.csv", index=False)
    write_json(OUT / "summary.json", summary)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
    print(pd.DataFrame(deaths).round(2).to_string(index=False))
    print(pd.DataFrame(freq).round(2).to_string(index=False))
    print(pd.DataFrame(chars).round(1).to_string(index=False))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
