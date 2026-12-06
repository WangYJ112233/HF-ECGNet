#!/usr/bin/env python3
"""Step 31. Waveform attribution for HF-ECGNet-EF.

Methods and parameters are the same as in step 29 (HF-ECGNet-Mort), whose functions are called here; the model is the HF-ECGNet-EF ensemble
(10 members, classification-head logit; the model specification file is written by step 18) and the endpoint is LVEF <50%:
A Representative case: the 1 outcome-positive case of the MIMIC-Inpatient test set whose ensemble probability is closest to the median among
  the positives; Integrated Gradients, zero baseline, 1,024 steps, computed for each member separately, absolute values averaged across members,
  Gaussian smoothing with σ=12 samples (24 ms).
D Lead attribution share; E Lead occlusion: for every ECG, each lead is set to zero in turn and the ensemble probability recomputed; fall in AUROC
  (2,000 outcome-stratified paired bootstrap replicates, seed 20260806).
Checks: completeness error; Spearman correlation between the attribution after weight randomisation (all parameters of each member redrawn from
  the initialisation) and the original attribution.
The mortality rows of the figure data are written by step 29; this step replaces only the rows with task=lvef.
out: outputs/3_ef/31_ef_attribution/{cases.npz, cases.json, lead_share.csv, lead_occlusion.csv, sanity.csv}
     the task=lvef rows of figures/data/{attribution_cases.csv, attribution_leads.csv, lead_occlusion.csv}
Prints aggregates only; no identifiers are output.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
from lib.core.stats import auc, strat_indices  # noqa: E402
from hflib.cache import SupCache  # noqa: E402
from hflib.common import write_json  # noqa: E402
from hflib.lock import load_spec  # noqa: E402
from hflib.model import HFECGNetV3, build_from_state  # noqa: E402
from hflib.train import predict  # noqa: E402

OUT = V3.V3 / "31_ef_attribution"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SHOW = ["II", "V1"]
STEPS, SIGMA, SEED = 1024, 12, 20260806   # with 1,024 steps the completeness error is below 5% (same as step 29)


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S29 = _module(C.step_path("29_mortality_attribution"), "s29")      # integrated_gradients, case_attribution (same implementation)
P30 = _module(V3.C.step_path("30_ef_figure_data"), "p30")                   # replace_rows (line-by-line text merge)


def test_table(cache: SupCache) -> pd.DataFrame:
    pred = pd.read_csv(V3.S19 / "predictions" / "lvef_test_index.csv.gz", usecols=["subject_id", "label", "ecg_v3"])
    pred = pred[pred.label.notna()].reset_index(drop=True)
    ids = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", usecols=["subject_id", "ecg_path", "split"])
    t = pred.merge(ids[ids.split.eq("test")], on="subject_id", how="left", validate="one_to_one")
    if t.ecg_path.isna().any() or not cache.passes(t.ecg_path).all():
        raise RuntimeError("test predictions do not map to cached ECGs")
    t["row"] = cache.rows(t.ecg_path)
    return t


def main() -> None:
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    spec = load_spec()
    cache = SupCache(spec["config"]["prep"])
    t = test_table(cache)
    rows, y = t.row.to_numpy(), t.label.to_numpy().astype(int)
    states = [torch.load(C.ROOT / p, map_location="cpu", weights_only=False)["state_dict"] for p in spec["members"]]
    base = predict(states, cache.array, rows, device)[0].mean(axis=1)
    drift = float(np.abs(base - t.ecg_v3.to_numpy()).max())
    if drift > 1e-3:
        raise RuntimeError(f"recomputed probabilities differ from step 19 by {drift:.2e}")
    # ---- lead occlusion
    idx = strat_indices(y, V3.BOOT_REPS, SEED)
    a0 = auc(y, base)
    intact = np.clip(np.asarray(cache.array[rows], dtype=np.float32), -12, 12)
    occl = []
    for j, lead in enumerate(LEADS):
        arr = intact.copy()
        arr[:, j, :] = 0.0
        p = predict(states, arr, np.arange(len(rows)), device)[0].mean(axis=1)
        d = np.array([auc(y[i], base[i]) - auc(y[i], p[i]) for i in idx])
        lo, hi = np.quantile(d, [.025, .975])
        occl.append({"task": "lvef", "lead": lead, "n": len(y), "events": int(y.sum()), "auroc_intact": a0, "auroc_masked": auc(y, p),
                     "delta": a0 - auc(y, p), "ci_low": float(lo), "ci_high": float(hi)})
        print(f"occlude {lead}: ΔAUROC {a0 - auc(y, p):+.4f} ({lo:+.4f}, {hi:+.4f})", flush=True)
    del intact
    # ---- representative case
    pos = np.flatnonzero(y == 1)
    med = float(np.median(base[pos]))
    k = pos[np.argmin(np.abs(base[pos] - med))]
    wave = np.clip(np.asarray(cache.array[rows[k]], dtype=np.float32), -12, 12)
    x = torch.from_numpy(wave).unsqueeze(0).to(device)
    models = [build_from_state(s, V3.RECIPE["dropout"]).to(device).eval() for s in states]
    att, err = S29.case_attribution(models, x)
    rand_models = []
    for i in range(len(models)):
        torch.manual_seed(SEED + i)
        rand_models.append(HFECGNetV3(dropout=V3.RECIPE["dropout"], reg=True).to(device).eval())
    rand, _ = S29.case_attribution(rand_models, x)
    sm = gaussian_filter1d(att, sigma=SIGMA, axis=1, mode="nearest")
    sanity = {"task": "lvef", "spearman_randomized_raw": float(spearmanr(att.ravel(), rand.ravel()).statistic),
              "spearman_randomized_smoothed": float(spearmanr(sm.ravel(), gaussian_filter1d(rand, sigma=SIGMA, axis=1, mode="nearest").ravel()).statistic),
              "max_completeness_rel_error": err}
    lead_att, lead_rand = att.sum(axis=1) / att.sum(), rand.sum(axis=1) / rand.sum()
    sanity["spearman_randomized_lead_share"] = float(spearmanr(lead_att, lead_rand).statistic)
    case = {"task": "lvef", "predicted_risk": float(base[k]), "positive_median": med, "max_completeness_rel_error": err, "drift_vs_step19": drift}
    share = pd.DataFrame([{"task": "lvef", "lead": lead, "share": float(lead_att[j]), "share_randomized": float(lead_rand[j])} for j, lead in enumerate(LEADS)])
    scale = sm.max()
    trace = pd.concat([pd.DataFrame({"task": "lvef", "lead": lead, "time_s": np.arange(wave.shape[1]) / 500.0, "signal": wave[LEADS.index(lead)],
                                     "attribution": sm[LEADS.index(lead)] / scale}) for lead in SHOW])
    if err > 0.05:
        raise RuntimeError(f"integrated-gradients completeness error {err:.3f} > 5%")
    np.savez_compressed(OUT / "cases.npz", lvef_wave=wave, lvef_attribution=sm)
    (OUT / "cases.json").write_text(json.dumps([case], indent=2))
    share.to_csv(OUT / "lead_share.csv", index=False)
    pd.DataFrame(occl).to_csv(OUT / "lead_occlusion.csv", index=False)
    pd.DataFrame([sanity]).to_csv(OUT / "sanity.csv", index=False)
    by = lambda r: r.get("task") == "lvef"  # noqa: E731
    log = [P30.replace_rows("lead_occlusion.csv", pd.DataFrame(occl), by),
           P30.replace_rows("attribution_leads.csv", share.assign(predicted_risk=case["predicted_risk"]), by),
           P30.replace_rows("attribution_cases.csv", trace, by)]
    write_json(OUT / "summary.json", {"case": case, "sanity": sanity, "figure_data": log})
    print(json.dumps(case), json.dumps(sanity), flush=True)
    print(pd.DataFrame(occl).sort_values("delta", ascending=False)[["lead", "delta", "ci_low", "ci_high"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
