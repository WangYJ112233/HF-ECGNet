#!/usr/bin/env python3
"""Step 22. Evaluation of HF-ECGNet-Mort: fit the combination parameters and thresholds on the validation set, then score the test sets.

Prerequisite: the training-scheme selection and the final ensemble of step 21 are complete (5 folds × seeds {1,2}, 10 members per endpoint).
1. Write the result of the training-scheme selection (outputs/2_core/21_mort/decisions_mort.json; figure data figures/data/development_mort.csv).
2. MIMIC-IV validation set: ensemble probability → logistic recalibration of the ECG; the clinical + ECG model is a logit stacking of the clinical
   model and the ECG (the main analysis uses the 15-variable clinical model; the variable sets of step 11 are also included); convex combination
   weights; thresholds (Youden / 90% sensitivity / 90% specificity, plus 1,000 outcome-stratified resamples); tertile cut-offs of the
   clinical + ECG model output.
3. Each set (MIMIC-Inpatient test set, MIMIC-ED test set): predictions of HF-ECGNet-Mort, the clinical models, the age-sex model, the
   conventional ECG model with machine measurements only (conv_meas) and the clinical + ECG models. The conventional ECG model that also
   uses machine diagnostic statements (conv_full) is added to the prediction tables by step 25.
out: outputs/2_core/22_mortality_evaluation/{specification.json, validation_<endpoint>.csv.gz, threshold_bootstrap.csv.gz,
     predictions/<endpoint>_<set>.csv.gz, summary.json}
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C  # noqa: E402
import config_core as V  # noqa: E402
from lib.inference import fuse  # noqa: E402
from lib.core import combine as K  # noqa: E402
from lib.core import sets as S  # noqa: E402
from lib.core.common import load_step, write_json  # noqa: E402
from lib.core.stats import auc  # noqa: E402
from hflib.train import predict  # noqa: E402

M21 = load_step("21_fit_mortality_model")
MORT = M21.MORT
OUT = V.S22
PRED = OUT / "predictions"
CLIN = V.S11 / "clinical"
VARIANTS_ALL = ("clin_e", "v1_six", "effect_v1", "clin_e_alb", "clin_e_strict", "clin_e_prior")
RULES = ("youden", "sens90", "spec90")
KEEP = ["subject_id", "label", "days_ecg_to_death", "days_ecg_to_followup_end", "age", "sex_male",
        "admitted_for_hf", "ef_unknown", "icu_at_ecg", "post_discharge_baseline", "pd365"]


def members(task: str, cfg: dict) -> list[Path]:
    paths = [M21.job_dir(task, cfg, s, f) / "model.pt" for s in M21.SEEDS for f in range(V.N_FOLDS)]
    if not all(p.exists() for p in paths):
        raise SystemExit(f"{task}: final ensemble incomplete (run 21 --final)")
    return paths


def ecg(states, array, rows, device) -> np.ndarray:
    return predict(states, array, np.asarray(rows), device)[0].mean(axis=1)


def post_discharge(t: pd.DataFrame) -> pd.Series:
    """Death within 365 days after discharge among patients alive at discharge (MIMIC); empty for in-hospital deaths."""
    best = pd.read_csv(C.S02 / "mimic_clinical_best_ecg.csv.gz", usecols=["subject_id", "dischtime", "deathtime", "dod"], low_memory=False).set_index("subject_id")
    b = best.loc[t.subject_id]
    disch, inhosp = pd.to_datetime(b.dischtime, format="mixed").to_numpy(), b.deathtime.notna().to_numpy()
    dod = (pd.to_datetime(b.dod, format="mixed").dt.normalize() + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)).to_numpy()
    days = (dod - disch) / np.timedelta64(1, "D")
    y = np.where(np.isnan(days), 0.0, (days <= 365).astype(float))
    y[inhosp | (days < 0)] = np.nan
    return pd.Series(y, index=t.index)


def comparators(task: str, t: pd.DataFrame, variants, measurements: bool) -> pd.DataFrame:
    out = pd.DataFrame(index=t.index)
    out["age_sex_v2"] = joblib.load(CLIN / f"{task}_age_sex.joblib").predict_proba(t[["age", "sex_male"]])[:, 1]
    if measurements:
        out["conv_meas"] = joblib.load(CLIN / f"{task}_conventional_full.joblib").predict_proba(t[["age", "sex_male"] + V.CONV_ECG])[:, 1]
    for name in variants:
        out[f"clin_{name}"] = K.sl_predict(joblib.load(CLIN / f"{task}_{name}_sl.joblib"), t)
    return out


def combined(p: np.ndarray, clin: pd.DataFrame, sp: dict, variants) -> pd.DataFrame:
    """From the ECG probability p (ecg_v2 = HF-ECGNet-Mort) and the clinical-model predictions: recalibrated ECG probability, each
    clinical + ECG model (fusion_v2 = primary analysis) and the convex combination."""
    out = pd.DataFrame(index=clin.index)
    out["ecg_v2"] = p
    out["ecg_v2_recal"] = K.apply_logistic(sp["ecg_recalibration"], [K.lg(p)])
    for name in variants:
        out[f"fusion_{name}"] = K.apply_logistic(sp["stackers"][name], [K.lg(p), K.lg(clin[f"clin_{name}"])])
    out["fusion_v2"] = out["fusion_clin_e"]
    out["fusion_v2_convex"] = fuse(p, clin.clin_clin_e.to_numpy(), sp["convex_weight"])
    return out


def write_development(d: dict) -> None:
    """Figure data for the training-scheme selection (out-of-fold AUROC aggregates only): figures/data/development_mort.csv."""
    rows = [{"stage": st["stage"], "candidate": c, "oof_auroc_mean": m, "oof_auroc_90d": a, "oof_auroc_365d": b, "chosen": c == st["chosen"]}
            for st in d["stages"] for c, m, a, b in zip(st["candidates"], st["oof_auroc_mean"], st["oof_auroc_90d"], st["oof_auroc_365d"])]
    C.FIG_DATA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(C.FIG_DATA / "development_mort.csv", index=False)


def save(d: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name.replace(".csv.gz", ".partial.csv.gz"))
    d.to_csv(tmp, index=False, compression="gzip")
    tmp.rename(path)


def main() -> None:
    d = M21.decide()
    if not d["complete"]:
        raise SystemExit("selection incomplete")
    write_json(M21.OUT / "decisions_mort.json", d)
    write_development(d)
    cfg = d["final"]
    device = torch.device("cuda")
    cache = M21.MortCache(cfg["prep"])
    PRED.mkdir(parents=True, exist_ok=True)
    spec = {"ensembles": {}, "mortality_model": {"step": "21_fit_mortality_model", "config": cfg, "config_name": d["final_name"],
                                                 "pretrained_init": bool(cfg["pre"]), "preprocessing": cfg["prep"]}}
    boot_rows, summary, ens = [], {"config": d["final_name"], "selection": d["stages"], "validation": {}, "sets": {}}, {}
    # ---------------- validation set: combination parameters and thresholds
    for t in MORT:
        paths = members(t, cfg)
        ens[t] = [torch.load(p, map_location="cpu", weights_only=False)["state_dict"] for p in paths]
        v = S.mortality_mimic("validation", t, cache)
        v["ecg_v2"] = ecg(ens[t], cache.array, v.row.to_numpy(), device)
        clin = comparators(t, v, VARIANTS_ALL, measurements=False)
        recal = K.fit_logistic([K.lg(v.ecg_v2)], v.label)
        stacks = {name: K.fit_logistic([K.lg(v.ecg_v2), K.lg(clin[f"clin_{name}"])], v.label) for name in VARIANTS_ALL}
        v = pd.concat([v, clin.drop(columns=["age_sex_v2"])], axis=1)
        v["fusion_v2"] = K.apply_logistic(stacks["clin_e"], [K.lg(v.ecg_v2), K.lg(v.clin_clin_e)])
        th = {}
        for model in ("ecg_v2", "fusion_v2"):
            point, draws = K.thresholds(v.label, v[model], RULES, reps=V.THRESH_REPS)
            th[model] = point
            boot_rows += [{"task": t, "model": model, "rule": r, "rep": i, "threshold": x} for r in RULES for i, x in enumerate(draws[r])]
        spec[t] = {"ecg_recalibration": recal, "stackers": stacks, "convex_weight": K.convex_weight(v.label, v.ecg_v2, v.clin_clin_e), "thresholds": th,
                   "fusion_tertile_cuts": np.quantile(v.fusion_v2, [1 / 3, 2 / 3]).tolist(), "validation_n": len(v), "validation_events": int(v.label.sum())}
        spec["ensembles"][f"{t}_v2"] = [os.path.relpath(p, C.ROOT) for p in paths]
        v[["subject_id", "label", "ecg_v2", "fusion_v2"] + [f"clin_{n}" for n in VARIANTS_ALL]].to_csv(OUT / f"validation_{t}.csv.gz", index=False, compression="gzip")
        summary["validation"][t] = {"n": len(v), "events": int(v.label.sum()), **{m: auc(v.label, v[m]) for m in ("ecg_v2", "clin_clin_e", "fusion_v2")}}
        print(t, "validation", json.dumps(summary["validation"][t]), flush=True)
    write_json(OUT / "specification.json", spec)
    pd.DataFrame(boot_rows).to_csv(OUT / "threshold_bootstrap.csv.gz", index=False, compression="gzip")
    # ---------------- predictions for each set
    strata = pd.read_csv(V.S07 / "mortality_strata.csv.gz").drop(columns=["split", "hadm_id"])
    for t in MORT:
        sp = spec[t]
        for s in ("test", "ed_fresh"):
            name = f"{t}_{s}"
            tab = S.mortality_mimic("test", t, cache) if s == "test" else S.ed_fresh(t, cache)
            if s == "test":
                tab = tab.merge(strata, on="subject_id", how="left", validate="one_to_one")
            tab = tab.assign(pd365=post_discharge(tab).to_numpy())
            clin = comparators(t, tab, VARIANTS_ALL, measurements=True)
            main_ = combined(ecg(ens[t], cache.array, tab.row.to_numpy(), device), clin, sp, VARIANTS_ALL)
            scored = pd.concat([main_[["ecg_v2", "ecg_v2_recal"]], clin, main_.drop(columns=["ecg_v2", "ecg_v2_recal"])], axis=1)
            if scored.isna().any().any():
                raise RuntimeError(f"{name}: missing predictions in {scored.columns[scored.isna().any()].tolist()}")
            keep = [c for c in KEEP if c in tab]
            res = pd.concat([tab[keep].reset_index(drop=True), scored.reset_index(drop=True)], axis=1)
            save(res, PRED / f"{name}.csv.gz")
            y = res.label.to_numpy(int)
            summary["sets"][name] = {"n": len(res), "events": int(y.sum()), "ecg": auc(y, res.ecg_v2), "clinical": auc(y, res.clin_clin_e), "fusion": auc(y, res.fusion_v2)}
            print(name, json.dumps(summary["sets"][name]), flush=True)
    write_json(OUT / "summary.json", summary)


if __name__ == "__main__":
    main()
