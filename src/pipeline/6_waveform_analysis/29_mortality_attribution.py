#!/usr/bin/env python3
"""Step 29. Waveform attribution for HF-ECGNet-Mort (Integrated Gradients and lead occlusion).

Model: the HF-ECGNet-Mort ensemble recorded in step 22 (10 members per endpoint).
A–C Representative cases: for each endpoint, the 1 outcome-positive case of the MIMIC-Inpatient test set whose ensemble probability is closest to
    the median among the positives. Integrated Gradients: zero baseline (a flat line on the z-score scale), 1,024 steps, computed on the logit
    of each member separately, absolute values averaged across members, then Gaussian smoothing with σ=12 samples (24 ms).
D Lead attribution share: for the same case, each lead's sum of absolute attributions as a share of the 12-lead total.
E Lead occlusion: for every ECG of the MIMIC-Inpatient test set, each lead is set to zero in turn and the ensemble probability recomputed;
    the fall in AUROC is reported (2,000 outcome-stratified paired bootstrap replicates, seed 20260806).
Checks: (1) completeness error |ΣIG − (f(x) − f(0))| / |f(x) − f(0)|; (2) Spearman correlation between the attribution after weight randomisation
    (all parameters of each member redrawn from the initialisation) and the original attribution (Adebayo 2018). The higher the correlation,
    the more the attribution map reflects the input waveform itself rather than what the model has learned.
    The recomputed ensemble probabilities must agree with the step 22 predictions (tolerance 1e-3).
integrated_gradients and case_attribution of this step are also used by step 31 (HF-ECGNet-EF).
out: outputs/2_core/29_attribution/{cases.npz, cases.json, lead_share.csv, lead_occlusion.csv, sanity.csv}
     figures/data/{attribution_cases.csv (leads II and V1 of the 3 cases; individual-level data, not distributed), attribution_leads.csv, lead_occlusion.csv}
Prints aggregates only; no subject_id is output.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C
import config_core as V
import config_ef as V3
from lib.model_definitions import HFECGNet
from lib.core import sets as S
from lib.core.common import load_step
from lib.core.stats import auc, strat_indices
from lib.core.training import predict

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SHOW = ["II", "V1"]
TASKS = {"mortality_90d": "mortality_90d_v2", "mortality_365d": "mortality_365d_v2"}
STEPS, SIGMA, SEED = 1024, 12, 20260806   # with 1,024 steps the completeness error is below 5% for every endpoint


def load_spec() -> dict:
    return json.loads((V.S22 / "specification.json").read_text())


def members(spec, name, device) -> list:
    out = []
    for p in spec["ensembles"][name]:
        m = HFECGNet(dropout=V3.RECIPE["dropout"])
        m.load_state_dict(torch.load(C.ROOT / p, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        out.append(m.to(device).eval())
    return out


def randomized(n, device) -> list:
    out = []
    for k in range(n):
        torch.manual_seed(SEED + k)
        out.append(HFECGNet(dropout=V3.RECIPE["dropout"]).to(device).eval())
    return out


def integrated_gradients(model, x, steps=STEPS, batch=16):
    """x: [1,12,T], zero baseline. Returns IG [12,T] and f(x) − f(0) (logit)."""
    acc = torch.zeros_like(x)
    alphas = torch.linspace(1 / steps, 1, steps, device=x.device)
    for s in range(0, steps, batch):
        a = alphas[s:s + batch].view(-1, 1, 1)
        z = (a * x).detach().requires_grad_(True)
        acc += torch.autograd.grad(model(z).sum(), z)[0].sum(0, keepdim=True)
    with torch.no_grad():
        gap = float(model(x).item() - model(torch.zeros_like(x)).item())
    return (x * acc / steps)[0].detach().cpu().numpy(), gap


def case_attribution(models, x):
    maps, errs = [], []
    for m in models:
        ig, gap = integrated_gradients(m, x)
        errs.append(abs(float(ig.sum()) - gap) / max(abs(gap), 1e-6))
        maps.append(np.abs(ig))
    return np.mean(maps, axis=0), max(errs)


def test_table(task, cache) -> pd.DataFrame:
    t = S.mortality_mimic("test", task, cache)
    pred = pd.read_csv(V.S22 / "predictions" / f"{task}_test.csv.gz", usecols=["subject_id", "label", "ecg_v2"])
    if len(pred) != len(t) or not (pred.subject_id.to_numpy() == t.subject_id.to_numpy()).all() or not (pred.label.to_numpy() == t.label.to_numpy()).all():
        raise RuntimeError(f"{task}: test table does not align with the step-26 predictions")
    return t.assign(ecg_v2=pred.ecg_v2.to_numpy())


def main() -> None:
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    device = torch.device("cuda")
    V.S29.mkdir(parents=True, exist_ok=True)
    C.FIG_DATA.mkdir(parents=True, exist_ok=True)
    spec = load_spec()
    cache = load_step("21_fit_mortality_model").MortCache(spec["mortality_model"]["preprocessing"])   # waveform cache of step 21
    waves, cases, share_rows, occl_rows, sanity_rows, trace_rows = {}, [], [], [], [], []
    for task, ens in TASKS.items():
        t = test_table(task, cache)
        rows = t.row.to_numpy()
        # ---- ensemble probabilities agree with step 22 (float16 inference, tolerance 1e-3)
        states = [torch.load(C.ROOT / p, map_location="cpu", weights_only=False)["state_dict"] for p in spec["ensembles"][ens]]
        base = predict(states, cache.array, rows, device).mean(axis=1)
        drift = float(np.abs(base - t.ecg_v2.to_numpy()).max())
        if drift > 1e-3:
            raise RuntimeError(f"{task}: recomputed probabilities differ from step 22 by {drift:.2e}")
        y = t.label.to_numpy().astype(int)
        # ---- E lead occlusion (ΔAUROC = intact − occluded)
        idx = strat_indices(y, V.BOOT_REPS, SEED)
        a0 = auc(y, base)
        intact = np.clip(np.asarray(cache.array[rows], dtype=np.float32), -12, 12)  # copy only the rows of this set
        for j, lead in enumerate(LEADS):
            arr = intact.copy()
            arr[:, j, :] = 0.0
            p = predict(states, arr, np.arange(len(rows)), device).mean(axis=1)
            d = np.array([auc(y[i], base[i]) - auc(y[i], p[i]) for i in idx])
            lo, hi = np.quantile(d, [.025, .975])
            occl_rows.append({"task": task, "lead": lead, "n": len(y), "events": int(y.sum()), "auroc_intact": a0, "auroc_masked": auc(y, p),
                              "delta": a0 - auc(y, p), "ci_low": float(lo), "ci_high": float(hi)})
            print(f"{task} occlude {lead}: ΔAUROC {a0 - auc(y, p):+.4f} ({lo:+.4f}, {hi:+.4f})", flush=True)
        # ---- A–C representative cases
        pos = np.flatnonzero(y == 1)
        med = float(np.median(base[pos]))
        k = pos[np.argmin(np.abs(base[pos] - med))]
        wave = np.clip(np.asarray(cache.array[rows[k]], dtype=np.float32), -12, 12)
        x = torch.from_numpy(wave).unsqueeze(0).to(device)
        models = members(spec, ens, device)
        att, err = case_attribution(models, x)
        rand, _ = case_attribution(randomized(len(models), device), x)
        del models
        sm = gaussian_filter1d(att, sigma=SIGMA, axis=1, mode="nearest")
        rho_raw = float(spearmanr(att.ravel(), rand.ravel()).statistic)
        rho_sm = float(spearmanr(sm.ravel(), gaussian_filter1d(rand, sigma=SIGMA, axis=1, mode="nearest").ravel()).statistic)
        lead_att = att.sum(axis=1) / att.sum()
        lead_rand = rand.sum(axis=1) / rand.sum()
        rho_lead = float(spearmanr(lead_att, lead_rand).statistic)
        waves[task] = (wave, sm)
        cases.append({"task": task, "predicted_risk": float(base[k]), "positive_median": med, "max_completeness_rel_error": err})
        sanity_rows.append({"task": task, "spearman_randomized_raw": rho_raw, "spearman_randomized_smoothed": rho_sm,
                            "spearman_randomized_lead_share": rho_lead, "max_completeness_rel_error": err})
        share_rows += [{"task": task, "lead": lead, "share": float(lead_att[j]), "share_randomized": float(lead_rand[j])} for j, lead in enumerate(LEADS)]
        scale = sm.max()
        for lead in SHOW:
            j = LEADS.index(lead)
            trace_rows.append(pd.DataFrame({"task": task, "lead": lead, "time_s": np.arange(wave.shape[1]) / 500.0,
                                            "signal": wave[j], "attribution": sm[j] / scale}))
        print(task, json.dumps(cases[-1]), json.dumps(sanity_rows[-1]), flush=True)
        torch.cuda.empty_cache()
    np.savez_compressed(V.S29 / "cases.npz", **{f"{k}_wave": v[0] for k, v in waves.items()}, **{f"{k}_attribution": v[1] for k, v in waves.items()})
    (V.S29 / "cases.json").write_text(json.dumps(cases, indent=2))
    for name, rows_ in (("lead_share", share_rows), ("lead_occlusion", occl_rows), ("sanity", sanity_rows)):
        pd.DataFrame(rows_).to_csv(V.S29 / f"{name}.csv", index=False)
    pd.DataFrame(occl_rows).to_csv(C.FIG_DATA / "lead_occlusion.csv", index=False)
    pd.DataFrame(share_rows).merge(pd.DataFrame(cases)[["task", "predicted_risk"]], on="task").to_csv(C.FIG_DATA / "attribution_leads.csv", index=False)
    pd.concat(trace_rows).to_csv(C.FIG_DATA / "attribution_cases.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
