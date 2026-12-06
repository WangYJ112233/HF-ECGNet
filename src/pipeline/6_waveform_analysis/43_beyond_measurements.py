#!/usr/bin/env python3
"""Step 43. Information used by HF-ECGNet-EF beyond the waveform measurements.

1. How much the measurements explain (training-set out-of-fold rows, 5-fold cross-fitted XGBoost regression, target = out-of-fold logit):
   the 98 measurements; the 24 VAE latent factors; both combined; plus 72 "detail energy" features (root mean square of the 15–40 Hz and >40 Hz
   components within the P, QRS and ST-T segments of each lead ÷ QRS peak-to-peak amplitude).
   Residual = out-of-fold logit − cross-fitted prediction from the 98 measurements. Whether the residual can be explained by the latent factors
   (ridge regression, XGBoost) or by the first 200 principal components of the median beat (ridge regression).
   Morphing along the residual direction: conditional mean line of the latent factors on the residual, decoded at the 5th–95th percentiles of the
   residual; the size of the latent displacement is compared with that of the step 39 morphing along the network-output direction.
2. Adding the detail back: for each ECG, the median beat b, its VAE reconstruction v (the "coarse shape" that the 24 latent factors can express)
   and the detail e = b − v.
   e is split into 3 blocks in each of three ways: wave segment (before QRS onset, QRS complex, after QRS offset; onset and offset as measured in step 40),
   frequency band (<15 Hz, 15–40 Hz, >40 Hz; 4th-order zero-phase Butterworth) and lead group (limb leads, V1–V3, V4–V6).
   The 8 combinations of each split (v plus some of the blocks) are tiled to 10 s at each ECG's own heart rate and fed to HF-ECGNet-EF, 20 inputs in total.
   In addition, a single small block of detail is added back: one 40 ms time window relative to the R peak (20 windows) or a single lead (12 leads),
   to see how much this block alone restores.
   Metrics: squared correlation R² with the output (logit) for the full 10-s ECG, and AUROC for LVEF<50%;
   the contribution of each block is its Shapley value among 3 players (exact, from the 8 combinations), also expressed as a share of the
   "coarse shape → full median beat" gap.
   Sets: MIMIC-Inpatient test set, MIMIC-Return-visit test set and EchoNext test set. 2,000 outcome-stratified bootstrap replicates.
3. Three layers of information: the part explained by the 98 measurements, f (given by the regression fitted on the training-set out-of-fold rows);
   the part of the median beat beyond the measurements (median-beat output − f); and the part beyond the median beat (full-ECG output − median-beat output).
   The three sum to the logit of the full ECG.
   Logistic regression of LVEF<50% on the parts (entered together, OR per 1 SD) and Cox regression of later LVEF decline (definitions of step 37).
   Size of the part beyond the median beat by machine-interpreted atrial fibrillation/flutter, ventricular premature beats and pacing (MIMIC-IV).
out: outputs/3_ef/43_beyond_measurements/{cache/, logits_*.npz, summary.json};
     figures/data/{beyond_training,beyond_layers,beyond_shapley,beyond_profile,beyond_components,beyond_rhythm}.csv (aggregates only)
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
from lib.core.stats import auc, strat_indices  # noqa: E402
from hflib.common import write_json  # noqa: E402
from hflib.model import build_from_state  # noqa: E402

S38, S39, S40 = V3.V3 / "38_median_beats", V3.V3 / "39_beat_autoencoder", V3.V3 / "40_beat_features"
OUT = V3.V3 / "43_beyond_measurements"
FIG = C.ROOT / "figures" / "data"
SEED = V3.BOOT_SEED
SETS = ("test", "hf_fresh", "echonext_test")
INDEX_OF = {"mimic": "mimic", "echonext_test": "echonext_test"}
FAMILIES = {"segment": ["Before the QRS (P wave, PR segment)", "QRS complex", "After the QRS (ST-T)"],
            "band": ["<15 Hz", "15-40 Hz", ">40 Hz"],
            "leads": ["Limb leads", "V1-V3", "V4-V6"]}
LEAD_GROUPS = (slice(0, 6), slice(6, 9), slice(9, 12))
COMBOS = list(itertools.product((0, 1), repeat=3))
XGB = dict(n_estimators=600, max_depth=4, learning_rate=.03, subsample=.8, colsample_bytree=.8, min_child_weight=5, tree_method="hist", n_jobs=16, random_state=SEED)


def step(name: str):
    spec = importlib.util.spec_from_file_location(name, C.step_path(name))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S34, S37, S39M, F40, S42 = step("34_known_findings"), step("37_output_and_lvef_change"), step("39_beat_autoencoder"), step("40_beat_features"), step("42_waveform_subtypes")
NAMES, R0 = F40.NAMES, F40.R0
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
r2 = lambda y, f: float(1 - ((y - f) ** 2).sum() / ((y - y.mean()) ** 2).sum())  # noqa: E731
lowpass = lambda x, fc: sosfiltfilt(butter(4, fc, fs=500, output="sos"), x, axis=-1)  # noqa: E731


def split_bands(e: np.ndarray) -> list:
    lo, mid = lowpass(e, 15), lowpass(e, 40)
    return [lo.astype(np.float32), (mid - lo).astype(np.float32), (e - mid).astype(np.float32)]


def detail_energy(B: np.ndarray) -> np.ndarray:
    """The 72 detail-energy features: root mean square of the 15–40 Hz and >40 Hz components within 250–60 ms before, 60 ms before to 70 ms after,
    and 70–420 ms after the R peak ÷ QRS peak-to-peak amplitude."""
    t = (np.arange(B.shape[2]) - R0) * 2
    w = B[:, :, R0 - 30:R0 + 35]
    pp = w.max(2) - w.min(2)
    pp = np.where(pp > 1e-3, pp, np.nan)
    _, mid, high = split_bands(B)
    return np.concatenate([np.sqrt((bv[:, :, (t >= a) & (t < b)] ** 2).mean(2)) / pp for bv in (mid, high) for a, b in ((-250, -60), (-60, 70), (70, 420))], axis=1)


def cross_fit(F: np.ndarray, target: np.ndarray, kind: str = "xgb") -> np.ndarray:
    from xgboost import XGBRegressor
    out = np.zeros(len(target))
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(F):
        if kind == "xgb":
            out[te] = XGBRegressor(**XGB).fit(F[tr], target[tr]).predict(F[te])
        elif kind == "ridge":
            out[te] = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(F[tr], target[tr]).predict(F[te])
        else:                                                              # principal components are fitted within the training folds
            pca = PCA(200, random_state=SEED).fit(F[tr])
            out[te] = RidgeCV(alphas=np.logspace(-1, 4, 11)).fit(pca.transform(F[tr]), target[tr]).predict(pca.transform(F[te]))
    return out


def training_part(summary: dict):
    """Training-set out-of-fold rows: proportion of the network output explained by the measurements, the latent factors and so on; morphing along
    the residual direction. Returns the measurements → logit regression fitted on all out-of-fold rows."""
    from xgboost import XGBRegressor
    lat, feat = np.load(S39 / "latents_mimic.npy"), np.load(S40 / "features_mimic.npy")
    mi = pd.read_csv(S38 / "mimic_index.csv.gz").assign(path=lambda d: d.path.astype(str))
    dec = json.loads((V3.S17 / "decisions_ef.json").read_text())
    oof = pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["subject_id", "ecg_path", V3.LABEL]).rename(columns={"ecg_path": "path"})
    oof = oof.assign(path=oof.path.astype(str)).merge(S39M.oof_logit(dec["final"]), on="subject_id").merge(mi[mi.n_beats.ge(3)][["path", "beat_row"]], on="path")
    rows = oof.beat_row.to_numpy()
    X, Z, l, y = feat[rows], lat[rows], oof.logit.to_numpy(), oof[V3.LABEL].astype(int).to_numpy()
    beats = np.load(S38 / "mimic.npy", mmap_mode="r")
    o = np.argsort(rows)
    B = np.empty((len(rows), 12, beats.shape[2]), dtype=np.float32)
    B[o] = np.asarray(beats[rows[o]], dtype=np.float32)
    D = detail_energy(B)
    f = cross_fit(X, l)
    res = l - f
    tab = [("Network output", "98 waveform measurements", r2(l, f)),
           ("Network output", "24 latent factors of the median beat", r2(l, cross_fit(Z, l))),
           ("Network output", "98 measurements + 24 latent factors", r2(l, cross_fit(np.column_stack([X, Z]), l))),
           ("Network output", "98 measurements + 72 fine-detail energies", r2(l, cross_fit(np.column_stack([X, D]), l))),
           ("Residual beyond the 98 measurements", "24 latent factors (ridge)", r2(res, cross_fit(Z, res, "ridge"))),
           ("Residual beyond the 98 measurements", "24 latent factors (XGBoost)", r2(res, cross_fit(Z, res))),
           ("Residual beyond the 98 measurements", "200 principal components of the median beat (ridge)", r2(res, cross_fit(B.reshape(len(B), -1), res, "pca"))),
           ("Residual beyond the 98 measurements", "72 fine-detail energies (XGBoost)", r2(res, cross_fit(D, res)))]
    pd.DataFrame(tab, columns=["target", "predictors", "r2_cross_fitted"]).to_csv(FIG / "beyond_training.csv", index=False)
    # displacement in latent space along the residual direction and along the network-output direction (5th to 95th percentile)
    zc = Z - Z.mean(0)
    slope = lambda t: (zc * (t - t.mean())[:, None]).mean(0) / t.var()  # noqa: E731
    span = lambda t: float(np.linalg.norm(slope(t) * (np.percentile(t, 95) - np.percentile(t, 5))))  # noqa: E731
    sr, sl = slope(res), slope(l)
    summary["training"] = {"oof_ecgs": len(oof), "residual_sd": float(res.std()), "logit_sd": float(l.std()),
                           "auroc_network": auc(y, l), "auroc_measurement_part": auc(y, f), "auroc_residual": auc(y, res),
                           "latent_shift_p5_p95_residual": span(res), "latent_shift_p5_p95_network": span(l),
                           "cosine_residual_vs_network_direction": float(sr @ sl / np.linalg.norm(sr) / np.linalg.norm(sl)),
                           "r2": {f"{a} ~ {b}": float(c) for a, b, c in tab}}
    return XGBRegressor(**XGB).fit(X, l)


GPU_IDLE_S = 120                              # start only after the GPU has been idle for this long (gives way to the follow-on steps of other jobs)


def gpu_free() -> bool:
    """No other compute job is on the GPU (apart from the remote-desktop daemon and this process)."""
    lines = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()
    return not [ln for ln in lines if ln and "gnome-remote-desktop" not in ln and not ln.startswith(f"{os.getpid()},")]


def wait_for_gpu(max_wait_s: int = 12 * 3600) -> None:
    """Waits until the GPU has been idle for GPU_IDLE_S consecutive seconds. Call before importing XGBoost: XGBoost creates a GPU context as soon as it fits."""
    t0, free_since = time.time(), None
    while True:
        free_since = (free_since or time.time()) if gpu_free() else None
        if free_since and time.time() - free_since >= GPU_IDLE_S:
            print(time.strftime("%H:%M:%S"), "GPU free", flush=True)
            return
        if time.time() - t0 > max_wait_s:
            raise SystemExit("GPU busy for too long")
        time.sleep(20)


class Scorer:
    """The 10 members of HF-ECGNet-EF (same half-precision inference as step 19)."""

    def __init__(self, device):
        spec = json.loads((V3.S18 / "specification_ef.json").read_text())
        self.device = device
        self.models = [build_from_state(torch.load(C.ROOT / p, map_location="cpu", weights_only=False)["state_dict"], V3.RECIPE["dropout"]).to(device).eval() for p in spec["members"]]

    @torch.no_grad()
    def __call__(self, arr: np.ndarray, batch: int = 256) -> np.ndarray:
        p = np.zeros((len(arr), len(self.models)))
        for st in range(0, len(arr), batch):
            x = torch.from_numpy(np.clip(arr[st:st + batch], -12, 12)).to(self.device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                for j, m in enumerate(self.models):
                    p[st:st + batch, j] = torch.sigmoid(m.forward_all(x)[0].float()).cpu().numpy()
        return p.mean(1)


WINDOW = 20                                   # time window: 20 samples = 40 ms
N_WINDOWS = 400 // WINDOW
PROFILES = [("time", i) for i in range(N_WINDOWS)] + [("lead", j) for j in range(12)]


def variants() -> list:
    """The 20 inputs: (family, combo); the coarse shape and the full median beat are each computed once (family = "all")."""
    v = [("all", (0, 0, 0)), ("all", (1, 1, 1))]
    return v + [(f, c) for f in FAMILIES for c in COMBOS if c not in ((0, 0, 0), (1, 1, 1))]


def prepare(d: pd.DataFrame, vae) -> dict:
    """One set: median beats b, VAE reconstructions v, and the detail blocks of each split."""
    src = d.source.iloc[0]
    idx = pd.read_csv(S38 / f"{INDEX_OF[src]}_index.csv.gz")
    rows = d.beat_row.to_numpy()
    ok = idx.n_beats.to_numpy()[rows] >= 3
    rows = rows[ok]
    o = np.argsort(rows)
    beats = np.load(S38 / f"{INDEX_OF[src]}.npy", mmap_mode="r")
    b = np.empty((len(rows), 12, beats.shape[2]), dtype=np.float32)
    b[o] = np.asarray(beats[rows[o]], dtype=np.float32)
    v = S39M.decode(vae, np.load(S39 / f"latents_{src}.npy")[rows], torch.device("cpu")).astype(np.float32)
    e = b - v
    bounds = np.array([F40.qrs_bounds(x) for x in b])
    t = np.arange(b.shape[2])[None, :]
    seg = [(t < bounds[:, :1]), (t >= bounds[:, :1]) & (t <= bounds[:, 1:]), (t > bounds[:, 1:])]
    parts = {"segment": [e * m[:, None, :] for m in seg], "band": split_bands(e), "leads": []}
    for g in LEAD_GROUPS:
        x = np.zeros_like(e)
        x[:, g] = e[:, g]
        parts["leads"].append(x)
    return {"b": b, "v": v, "parts": parts, "rr": idx.rr_ms.to_numpy()[rows],
            "meta": {"keep": ok, "beat_row": rows, "recon_r": S39M.recon_corr(b, v), "qrs_on": bounds[:, 0], "qrs_off": bounds[:, 1]}}


def build_input(P: dict, key: str) -> np.ndarray:
    fam, i = key.rsplit("_", 1)
    b, v = P["b"], P["v"]
    if fam in ("time", "lead"):                                            # add back the detail of a single time window or a single lead
        x, i = v.copy(), int(i)
        if fam == "time":
            x[:, :, i * WINDOW:(i + 1) * WINDOW] = b[:, :, i * WINDOW:(i + 1) * WINDOW]
        else:
            x[:, i] = b[:, i]
        return x
    combo = tuple(int(c) for c in i)
    return b if combo == (1, 1, 1) else v if combo == (0, 0, 0) else v + sum(p for p, c in zip(P["parts"][fam], combo) if c)


def add_back(tabs: dict) -> dict:
    """Network logit of every input for each ECG of each set; cached item by item in cache/<set>__<input>.npy, so an interrupted run can be resumed."""
    if all((OUT / f"logits_{s}.npz").exists() for s in SETS):
        return {s: dict(np.load(OUT / f"logits_{s}.npz")) for s in SETS}
    cache = OUT / "cache"
    cache.mkdir(exist_ok=True)
    keys = [f"{f}_{''.join(map(str, c))}" for f, c in variants()] + [f"{kind}_{i}" for kind, i in PROFILES]
    ck = torch.load(S39 / "vae.pt", map_location="cpu")
    vae = S39M.VAE(ck["latent"]).eval()
    vae.load_state_dict(ck["state_dict"])
    scorer, out, t0 = Scorer(torch.device("cuda")), {}, time.time()
    for s in SETS:
        P = prepare(tabs[s], vae)
        res = dict(P["meta"])
        for k in keys:
            f = cache / f"{s}__{k}.npy"
            if not f.exists():
                np.save(f, logit(scorer(S39M.tile(build_input(P, k), P["rr"]))))
            res[k] = np.load(f)
        print(time.strftime("%H:%M:%S"), s, len(keys), "inputs", f"{time.time() - t0:.0f}s", flush=True)
        np.savez(OUT / f"logits_{s}.npz", **res)
        out[s] = res
    return out


def shapley(v: dict) -> list:
    """Shapley values of 3 players; v: combination (a,b,c) → metric."""
    phi = []
    for i in range(3):
        j, k = [x for x in range(3) if x != i]

        def val(si, sj, sk):
            c = [0, 0, 0]
            c[i], c[j], c[k] = si, sj, sk
            return v[tuple(c)]
        phi.append((val(1, 0, 0) - val(0, 0, 0)) / 3 + (val(1, 1, 0) - val(0, 1, 0)) / 6 + (val(1, 0, 1) - val(0, 0, 1)) / 6 + (val(1, 1, 1) - val(0, 1, 1)) / 3)
    return phi


def metric_table(L: dict, full: np.ndarray, y: np.ndarray, idx) -> dict:
    """R² (against the full-ECG logit) and AUROC of each input: point estimates and bootstrap replicates."""
    keys = [f"{f}_{''.join(map(str, c))}" for f, c in variants()]
    out = {}
    for k in keys:
        x = L[k]
        out[k] = {"r2": float(np.corrcoef(x, full)[0, 1] ** 2), "auroc": auc(y, x),
                  "r2_b": np.array([np.corrcoef(x[i], full[i])[0, 1] ** 2 for i in idx]), "auroc_b": np.array([auc(y[i], x[i]) for i in idx])}
    return out


def ci(v) -> tuple[float, float]:
    return tuple(float(x) for x in np.quantile(v, [.025, .975]))


def analyse(tabs: dict, L: dict, fmodel, summary: dict) -> None:
    feat = {s: np.load(S40 / f"features_{s}.npy") for s in ("mimic", "echonext_test")}
    layers, shap, comps, profile, per = [], [], [], [], {}
    for s in SETS:
        d = tabs[s][L[s]["keep"]].reset_index(drop=True)
        if not np.array_equal(d.beat_row.to_numpy(), L[s]["beat_row"]):
            raise RuntimeError(f"{s}: rows do not match the cached logits")
        y, full = d.label.astype(int).to_numpy(), logit(d.score.to_numpy(float))
        f = fmodel.predict(feat[d.source.iloc[0]][d.beat_row.to_numpy()])
        idx = strat_indices(y, V3.BOOT_REPS, SEED)
        M = metric_table(L[s], full, y, idx)
        beat, coarse = L[s]["all_111"], L[s]["all_000"]
        per[s] = d.assign(f=f, d_beat=beat - f, d_rhythm=full - beat, beat=beat, coarse=coarse, full=full)
        # ---- layers
        for name, x in (("98 waveform measurements", f), ("Median beat, coarse shape (24 latent factors)", coarse), ("Median beat", beat), ("Full 10-s ECG", full)):
            a = np.array([auc(y[i], x[i]) for i in idx])
            r = np.array([np.corrcoef(x[i], full[i])[0, 1] ** 2 for i in idx])
            layers.append({"set": s, "input": name, "n": len(y), "events": int(y.sum()), "auroc": auc(y, x), "auroc_ci_low": ci(a)[0], "auroc_ci_high": ci(a)[1],
                           "r2_full_ecg": float(np.corrcoef(x, full)[0, 1] ** 2), "r2_ci_low": ci(r)[0], "r2_ci_high": ci(r)[1]})
        # ---- Shapley value of each block of detail
        for fam, names in FAMILIES.items():
            key = lambda c: f"{'all' if c in ((0, 0, 0), (1, 1, 1)) else fam}_{''.join(map(str, c))}"  # noqa: E731
            for metric in ("r2", "auroc"):
                phi = shapley({c: M[key(c)][metric] for c in COMBOS})
                gap = M["all_111"][metric] - M["all_000"][metric]
                pb = np.array([shapley({c: M[key(c)][f"{metric}_b"][r_] for c in COMBOS}) for r_ in range(len(idx))])
                gb = M["all_111"][f"{metric}_b"] - M["all_000"][f"{metric}_b"]
                for i, nm in enumerate(names):
                    lo, hi = ci(pb[:, i])
                    slo, shi = ci(pb[:, i] / gb)
                    shap.append({"set": s, "family": fam, "part": nm, "metric": metric, "coarse": M["all_000"][metric], "median_beat": M["all_111"][metric], "gap": gap,
                                 "only_this_part": M[key(tuple(int(j == i) for j in range(3)))][metric], "without_this_part": M[key(tuple(int(j != i) for j in range(3)))][metric],
                                 "shapley": phi[i], "shapley_ci_low": lo, "shapley_ci_high": hi, "share": phi[i] / gap, "share_ci_low": slo, "share_ci_high": shi})
        # ---- a single small block of detail added back
        r0, a0 = np.corrcoef(coarse, full)[0, 1] ** 2, auc(y, coarse)
        r0b = np.array([np.corrcoef(coarse[i], full[i])[0, 1] ** 2 for i in idx[:500]])
        for kind, i in PROFILES:
            x = L[s][f"{kind}_{i}"]
            g = np.array([np.corrcoef(x[j], full[j])[0, 1] ** 2 for j in idx[:500]]) - r0b
            profile.append({"set": s, "kind": kind, "part": (i * WINDOW - R0) * 2 if kind == "time" else S39M.LEADS[i], "order": i,
                            "r2_gain": float(np.corrcoef(x, full)[0, 1] ** 2 - r0), "r2_gain_ci_low": ci(g)[0], "r2_gain_ci_high": ci(g)[1], "auroc_gain": auc(y, x) - a0,
                            "gap_r2": float(np.corrcoef(beat, full)[0, 1] ** 2 - r0), "gap_auroc": auc(y, beat) - a0})
        # ---- the three parts against LVEF<50%
        Xc = np.column_stack([f, beat - f, full - beat])
        sd = Xc.std(0)
        coef = LogisticRegression(C=1e8, max_iter=5000).fit(Xc / sd, y).coef_[0]
        cb = np.array([LogisticRegression(C=1e8, max_iter=5000).fit(Xc[i] / sd, y[i]).coef_[0] for i in idx[:500]])
        for j, nm in enumerate(("Explained by the 98 measurements", "Median beat beyond the measurements", "Beyond the median beat")):
            comps.append({"set": s, "outcome": "LVEF <50%", "component": nm, "n": len(y), "events": int(y.sum()), "sd_logit": float(sd[j]),
                          "share_of_variance": float(np.cov(Xc[:, j], full)[0, 1] / full.var(ddof=1)),
                          "estimate": float(np.exp(coef[j])), "ci_low": float(np.exp(np.quantile(cb[:, j], .025))), "ci_high": float(np.exp(np.quantile(cb[:, j], .975))), "measure": "OR per SD"})
    # ---- the three parts against later LVEF decline (follow-up table of step 37)
    from lifelines import CoxPHFitter
    mb, mecho = S37.mimic_tables()
    fu = {"test": S37.followup_table(mb["test"], mecho), "hf_fresh": S37.followup_table(mb["hf_fresh"], mecho)}
    t = pd.concat([per[p][["pid", "f", "d_beat", "d_rhythm"]].merge(fu[p], on="pid", how="inner", validate="one_to_one") for p in ("test", "hf_fresh")], ignore_index=True)
    t = t[t.label.eq(0) & t.time.notna()].reset_index(drop=True)
    if t.event.sum() >= 10:
        t["lvef_low_band"] = S37.band_of(t.lvef).isin(["50-54"]).astype(int)
        x = t[["time", "event", "age", "sex_male", "lvef_low_band"]].astype(float)
        cols = ["f", "d_beat", "d_rhythm"]
        sds = t[cols].std().to_numpy()
        for c_, sd_ in zip(cols, sds):
            x[c_] = t[c_] / sd_
        x = x.loc[:, x.nunique() > 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = CoxPHFitter(penalizer=1e-4).fit(x, "time", "event")
        for c_, sd_, nm in zip(cols, sds, ("Explained by the 98 measurements", "Median beat beyond the measurements", "Beyond the median beat")):
            r_ = m.summary.loc[c_]
            comps.append({"set": "pooled", "outcome": "Later LVEF <50%", "component": nm, "n": len(t), "events": int(t.event.sum()), "sd_logit": float(sd_),
                          "estimate": float(np.exp(r_["coef"])), "ci_low": float(np.exp(r_["coef lower 95%"])), "ci_high": float(np.exp(r_["coef upper 95%"])), "measure": "HR per SD"})
    # ---- the part beyond the median beat and rhythm (MIMIC-Inpatient and MIMIC-Return-visit test sets pooled)
    pooled = pd.concat([per["test"], per["hf_fresh"]], ignore_index=True)
    fl = pooled.merge(S34.machine_reports(pooled.study_id), on="study_id", how="left")
    groups = {"Atrial fibrillation/flutter": fl.flag_af.eq(1), "Ventricular premature beats": fl.flag_pvc.eq(1), "Paced rhythm": fl.flag_paced.eq(1)}
    groups["None of the three"] = ~(groups["Atrial fibrillation/flutter"] | groups["Ventricular premature beats"] | groups["Paced rhythm"])
    rhythm = []
    for nm, m in groups.items():
        g = fl[m.to_numpy()]
        y = g.label.astype(int).to_numpy()
        if len(g) < 10 or min(y.sum(), len(y) - y.sum()) < 10:
            continue
        idx = strat_indices(y, V3.BOOT_REPS, SEED)
        dl = np.array([auc(y[i], g.full.to_numpy()[i]) - auc(y[i], g.beat.to_numpy()[i]) for i in idx])
        rhythm.append({"group": nm, "n": len(g), "events": int(y.sum()), "sd_beyond_beat": float(g.d_rhythm.std()), "r2_beat_vs_full": float(np.corrcoef(g.beat, g.full)[0, 1] ** 2),
                       "auroc_median_beat": auc(y, g.beat.to_numpy()), "auroc_full_ecg": auc(y, g.full.to_numpy()),
                       "delta": auc(y, g.full.to_numpy()) - auc(y, g.beat.to_numpy()), "delta_ci_low": ci(dl)[0], "delta_ci_high": ci(dl)[1]})
    pd.DataFrame(layers).to_csv(FIG / "beyond_layers.csv", index=False)
    pd.DataFrame(shap).to_csv(FIG / "beyond_shapley.csv", index=False)
    pd.DataFrame(comps).to_csv(FIG / "beyond_components.csv", index=False)
    pd.DataFrame(rhythm).to_csv(FIG / "beyond_rhythm.csv", index=False)
    pd.DataFrame(profile).to_csv(FIG / "beyond_profile.csv", index=False)
    summary["sets"] = {s: {"ecgs": int(len(tabs[s])), "with_median_beat": int(L[s]["keep"].sum()), "recon_r_median": float(np.median(L[s]["recon_r"]))} for s in SETS}
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 300)
    print(pd.DataFrame(layers).round(3).to_string(index=False))
    print(pd.DataFrame(shap).drop(columns=["shapley_ci_low", "shapley_ci_high"]).round(3).to_string(index=False))
    print(pd.DataFrame(comps).round(3).to_string(index=False))
    print(pd.DataFrame(rhythm).round(3).to_string(index=False))
    pr = pd.DataFrame(profile)
    print(pr[pr.set.isin(["test", "echonext_test"])].round(4).to_string(index=False))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not all((OUT / f"logits_{s}.npz").exists() for s in SETS):
        wait_for_gpu()
    summary = {}
    fmodel = training_part(summary)
    print(json.dumps(summary, indent=1, default=float), flush=True)
    thr = json.loads((V3.S18 / "specification_ef.json").read_text())["thresholds"]["sens90"]
    tabs = S42.eval_tables(thr)
    L = add_back(tabs)
    analyse(tabs, L, fmodel, summary)
    write_json(OUT / "summary.json", summary)


if __name__ == "__main__":
    main()
