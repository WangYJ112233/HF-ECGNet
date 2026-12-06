#!/usr/bin/env python3
"""Step 18. Recalibration of HF-ECGNet-EF and the 90%-sensitivity threshold, fitted on the validation set.

Prerequisites: decisions_ef.json is complete; all 5 folds × seeds {1,2} of the final configuration are finished.
Fitted on the validation set (heart-failure index pairs of validation): ECG recalibration a + b·logit p; recalibration of the
regression-head P(LVEF<50) (if the auxiliary objective is adopted);
thresholds: Youden and 90% sensitivity (on recalibrated probabilities) + 1,000 outcome-stratified resamples.
out: outputs/3_ef/18_recalibration/{specification_ef.json, threshold_bootstrap.csv.gz, validation_summary.json, validation_predictions.csv.gz}
Can be rerun (overwrites existing outputs).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
import config_core as V  # noqa: E402
from lib.metrics import sensitivity_threshold, youden  # noqa: E402
from lib.core import combine as K  # noqa: E402
from lib.core.stats import auc, auprc  # noqa: E402
from hflib import labels as LAB  # noqa: E402
from hflib import select as SEL  # noqa: E402
from hflib.cache import SupCache  # noqa: E402
from hflib.common import sha256_file, write_json  # noqa: E402
from hflib.train import predict  # noqa: E402

RULES = {"youden": youden, "sens90": sensitivity_threshold}


def members(cfg) -> list[Path]:
    return [SEL.job_dir(cfg, s, f) / "model.pt" for s in V3.SEEDS for f in range(V3.N_FOLDS)]


def load_states(paths):
    return [torch.load(p, map_location="cpu", weights_only=False)["state_dict"] for p in paths]


def reg_prob(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Regression-head P(LVEF<cutoff): mean over members of Φ((z_cut − μ)/σ) (cutoff V3.EF_CUTOFF=50)."""
    z40 = (V3.EF_CUTOFF - V3.REG_CENTER) / V3.REG_SCALE
    return norm.cdf((z40 - mu) / sigma[None, :]).mean(axis=1)


def validation_table(cache) -> pd.DataFrame:
    d = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz")
    d = d[d.split.eq("validation")]
    d = d[cache.passes(d.ecg_path)].copy()
    d = d.merge(LAB.echo(), on="measurement_id", how="left", validate="many_to_one")
    d = d[d[V3.LABEL].notna()].copy()                              # reports indeterminate for the primary endpoint are excluded
    d["row"], d["label"] = cache.rows(d.ecg_path), d[V3.LABEL].astype(int)
    return d.reset_index(drop=True)


def thresholds(y, p, reps=V3.THRESH_REPS):
    rng = np.random.default_rng(V3.BOOT_SEED)
    neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    point = {r: float(f(y, p)) for r, f in RULES.items()}
    draws = {r: [] for r in RULES}
    for _ in range(reps):
        i = np.concatenate([rng.choice(neg, len(neg)), rng.choice(pos, len(pos))])
        for r, f in RULES.items():
            draws[r].append(float(f(y[i], p[i])))
    return point, draws


def main() -> None:
    V3.S18.mkdir(parents=True, exist_ok=True)
    dpath = V3.S17 / "decisions_ef.json"
    d = json.loads(dpath.read_text())
    if not d.get("complete") or SEL.dumps(SEL.decide()) != dpath.read_text():
        raise SystemExit("decisions incomplete or not reproducible")
    cfg = d["final"]
    paths = members(cfg)
    if not all(p.exists() for p in paths):
        raise SystemExit("final ensemble incomplete (run 16 --final)")
    cache = SupCache(cfg["prep"])
    states = load_states(paths)
    v = validation_table(cache)
    device = torch.device("cuda")
    p, mu = predict(states, cache.array, v.row.to_numpy(), device)
    pe = p.mean(axis=1)
    y = v.label.to_numpy()
    recal = K.fit_logistic([K.lg(pe)], y)
    pr = K.apply_logistic(recal, [K.lg(pe)])
    spec = {"label": V3.LABEL, "ef_cutoff": V3.EF_CUTOFF, "config": cfg, "config_name": d["final_name"], "members": [str(p.relative_to(C.ROOT)) for p in paths],
            "recalibration": recal, "validation": {"n": int(len(y)), "events": int(y.sum()), "auroc_raw": auc(y, pe), "auprc_raw": auprc(y, pe)}}
    if cfg["reg"]:
        sigma = np.array([float(np.exp(s["log_sigma"])) for s in states])
        preg = reg_prob(mu, sigma)
        spec["regression"] = {"sigma_members": sigma.tolist(), "recalibration": K.fit_logistic([K.lg(preg)], y),
                              "validation_auroc": auc(y, preg)}
    point, draws = thresholds(y, pr)
    spec["thresholds"] = point
    spec["threshold_bootstrap_range"] = {r: [float(np.quantile(v_, .025)), float(np.quantile(v_, .975))] for r, v_ in draws.items()}
    pd.DataFrame(draws).to_csv(V3.S18 / "threshold_bootstrap.csv.gz", index=False, compression="gzip")
    pd.DataFrame({"subject_id": v.subject_id.to_numpy(), "label": y, "label40": v.y40.to_numpy(), "ecg_v3": pe, "ecg_v3_recal": pr}).to_csv(
        V3.S18 / "validation_predictions.csv.gz", index=False, compression="gzip")   # for the validation-set recalibration in step 36 (NT-proBNP)
    clin = V3.S16 / "clinical"
    spec["comparators"] = {k: str((clin / f"{k}.joblib").relative_to(C.ROOT)) for k in ("lvef_conventional_full", "lvef_conventional_reduced", "lvef_age_sex")}
    sp = V3.S18 / "specification_ef.json"
    sp.write_text(json.dumps(spec, indent=2))
    write_json(V3.S18 / "validation_summary.json", {**spec["validation"], "auroc_recal": auc(y, pr), "thresholds": point,
                                                    "threshold_range": spec["threshold_bootstrap_range"], "recalibration": recal})
    print(json.dumps(spec["validation"]), json.dumps(point), flush=True)


if __name__ == "__main__":
    main()
