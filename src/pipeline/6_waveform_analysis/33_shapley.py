#!/usr/bin/env python3
"""Step 33. Exact Shapley decomposition across leads and wave segments (Figure 4A–B).

Model: the HF-ECGNet-EF ensemble (10 members, classification head; the model specification file is written by step 18), using the trained weights directly.
Occlusion = setting to zero on the z-score scale (equal to the lead mean); value function: globally the AUROC of the ensemble probability,
per ECG the logit of the ensemble probability.
(a) Leads: 7 players (limb-lead group, V1–V6), exact enumeration of 128 coalitions; MIMIC-Inpatient test set and EchoNext test set (LVEF<50%).
    In the MIMIC-Inpatient test set, per-ECG Shapley values are also computed and compared with a weight-randomised network.
(b) Wave segments: 10 players ({limb, V1–V3, V4–V6} × {P, QRS, ST-T} + remaining time), exact enumeration of 1,024 coalitions; MIMIC-Inpatient test set only.
    Sensitivity: 4 players (P, QRS, ST-T, remaining; leads not separated), with two kinds of occlusion, zeroing and linear interpolation.
95% CI: 2,000 outcome-stratified bootstrap replicates (seed 20260806), with the AUROC of every coalition recomputed in each replicate.
Intermediate results (the predictions of each coalition) are stored in outputs/3_ef/33_shapley/coalitions/ and read directly when present
(an interrupted run can be resumed without changing the results).
out: outputs/3_ef/33_shapley/; figures/data/shapley_{leads,phases,phase4,local}.csv, delineation_qc.csv (aggregates only).
Prints aggregates only; no identifiers are output.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
import config_core as V  # noqa: E402
from lib.core.stats import strat_indices  # noqa: E402
from hflib import beats as B  # noqa: E402
from hflib.cache import SupCache  # noqa: E402
from hflib.common import write_json  # noqa: E402
from hflib.lock import load_spec  # noqa: E402
from hflib.model import HFECGNetV3, build_from_state  # noqa: E402
from hflib.shapley import auroc_rows, leave_one_out, shapley, weights_matrix  # noqa: E402

OUT = V3.V3 / "33_shapley"
COAL = OUT / "coalitions"
FIG = C.ROOT / "figures" / "data"
SEED, REPS = 20260806, 2000
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_PLAYERS = ["Limb leads", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_MAP = np.array([0] * 6 + [1, 2, 3, 4, 5, 6])
GROUPS = ["Limb leads", "V1-V3", "V4-V6"]
GROUP_OF_LEAD = np.array([0] * 6 + [1] * 3 + [2] * 3)
PHASES = ["P wave", "QRS complex", "ST-T segment"]
PHASE_PLAYERS = [f"{g}|{p}" for g in GROUPS for p in PHASES] + ["All leads|Remaining time"]
PHASE4_PLAYERS = ["P wave", "QRS complex", "ST-T segment", "Remaining time"]
MACHINE_COLS = ["p_onset", "p_end", "qrs_onset", "qrs_end", "t_end"]
ECG_BATCH, CHUNK = 4, 64


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- data
def mimic_test(cache: SupCache) -> pd.DataFrame:
    pred = pd.read_csv(V3.S19 / "predictions" / "lvef_test_index.csv.gz", usecols=["subject_id", "label", "ecg_v3"])
    pred = pred[pred.label.notna()].reset_index(drop=True)            # reports with an indeterminate primary endpoint are excluded
    ids = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", usecols=["subject_id", "study_id", "ecg_path", "split"])
    t = pred.merge(ids[ids.split.eq("test")], on="subject_id", how="left", validate="one_to_one")
    if t.ecg_path.isna().any() or not cache.passes(t.ecg_path).all():
        raise RuntimeError("test predictions do not map to cached ECGs")
    t["row"] = cache.rows(t.ecg_path)
    with zipfile.ZipFile(C.ROOT / "raw" / "mimic_iv_ecg.zip") as z:
        name = [n for n in z.namelist() if n.endswith("/machine_measurements.csv")][0]
        with z.open(name) as f:
            mm = pd.concat([c[c.study_id.isin(set(t.study_id))] for c in pd.read_csv(f, usecols=["study_id"] + MACHINE_COLS, chunksize=200_000)])
    return t.merge(mm, on="study_id", how="left", validate="one_to_one")


def echonext_test() -> tuple[np.ndarray, pd.DataFrame]:
    U12 = _module(C.step_path("12_echonext_preprocessing"), "step12")
    tables, caches = U12.echonext_caches(U12.echonext_meta(), V.S12 / "cache")
    t = tables["echonext_test"][["ecg_key", "row", "cache"]]
    pred = pd.read_csv(V3.S19 / "predictions" / "lvef_echonext_test.csv.gz", usecols=["ecg_key", "label", "ecg_v3"])
    t = t.merge(pred, on="ecg_key", how="inner", validate="one_to_one")
    t = t[t.label.notna()].copy()
    if not t.cache.eq("test").all():
        raise RuntimeError("EchoNext test rows outside the test cache")
    t["label"] = t.label.astype(int)
    return caches["test"], t[["label", "row", "ecg_v3"]].reset_index(drop=True)


# ---------------------------------------------------------------- model
RANDOMIZED_PREFIXES = ("transformer.", "cls_token", "position", "norm.", "head.", "reg_head.", "log_sigma")


class Ensemble:
    def __init__(self, models):
        self.models = models

    @torch.no_grad()
    def prob(self, x: torch.Tensor) -> torch.Tensor:
        p = torch.zeros(x.shape[0], device=x.device, dtype=torch.float64)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            for m in self.models:
                p += torch.sigmoid(m.forward_all(x)[0].float()).double()
        return p / len(self.models)


def player_codes(kind: str, labels: torch.Tensor | None, b: int, device) -> torch.Tensor:
    """Returns the player codes, [b, 12, T]."""
    if kind == "leads":
        return torch.as_tensor(LEAD_MAP, device=device).view(1, 12, 1).expand(b, 12, B.T)
    lab = labels.long()[:, None, :].expand(b, 12, B.T)
    if kind == "phases":
        g = torch.as_tensor(GROUP_OF_LEAD, device=device).view(1, 12, 1)
        return torch.where(lab == B.OTHER, torch.full_like(lab, 9), 3 * g + lab - 1)
    if kind == "phase4":
        return torch.where(lab == B.OTHER, torch.full_like(lab, 3), lab - 1)
    raise ValueError(kind)


def interpolate(x: np.ndarray, present: np.ndarray) -> np.ndarray:
    """x: [12, T]; present: [T] boolean. Occluded samples are linearly interpolated from the present samples of the same lead; 0 when all are occluded."""
    if present.all():
        return x
    if not present.any():
        return np.zeros_like(x)
    t = np.arange(x.shape[1])
    return np.stack([np.interp(t, t[present], x[l, present]) for l in range(x.shape[0])]).astype(np.float32)


def coalition_probs(ens: Ensemble, array, rows, kind: str, n: int, device, labels=None, interp=False, tag="") -> np.ndarray:
    path = COAL / f"{tag}.npy"
    if path.exists():
        P = np.load(path)
        if P.shape == (2 ** n, len(rows)):
            print(f"{tag}: loaded {P.shape}", flush=True)
            return P
    codes = torch.arange(2 ** n, device=device)
    P = np.zeros((2 ** n, len(rows)), dtype=np.float64)
    for k, start in enumerate(range(0, len(rows), ECG_BATCH)):
        sl = slice(start, start + ECG_BATCH)
        xb = np.clip(np.asarray(array[rows[sl]], dtype=np.float32), -12, 12)
        b = len(xb)
        lab = None if labels is None else torch.from_numpy(np.asarray(labels[sl])).to(device)
        if interp:
            pc = player_codes(kind, lab, b, device)[:, 0, :].cpu().numpy()            # [b, T], leads not separated
            for c0 in range(0, 2 ** n, CHUNK):
                cs = range(c0, min(c0 + CHUNK, 2 ** n))
                xin = np.stack([interpolate(xb[j], ((c >> pc[j]) & 1).astype(bool)) for c in cs for j in range(b)])
                P[c0:c0 + len(cs), sl] = ens.prob(torch.from_numpy(xin).to(device)).view(len(cs), b).cpu().numpy()
        else:
            x = torch.from_numpy(xb).to(device)
            pc = player_codes(kind, lab, b, device)
            for c0 in range(0, 2 ** n, CHUNK):
                cc = codes[c0:c0 + CHUNK]
                present = ((cc.view(-1, 1, 1, 1) >> pc.unsqueeze(0)) & 1).to(x.dtype)     # [C, b, 12, T]
                xin = (x.unsqueeze(0) * present).reshape(-1, 12, B.T)
                P[c0:c0 + len(cc), sl] = ens.prob(xin).view(len(cc), b).cpu().numpy()
        if k % 100 == 0:
            print(f"{tag}: {min(start + ECG_BATCH, len(rows))}/{len(rows)}", flush=True)
    COAL.mkdir(parents=True, exist_ok=True)
    np.save(path, P)
    return P


# ---------------------------------------------------------------- summaries
def global_table(P: np.ndarray, y: np.ndarray, players: list[str], set_name: str) -> pd.DataFrame:
    # the input of the empty coalition is the same for every ECG (all zero or all interpolated), so the outputs differ only by the floating-point
    # noise of different batch sizes (under mixed precision the last, incomplete batch differs from the others by at most about 2e-5; tolerance 1e-4);
    # this noise is kept out of the ranking, so the AUROC of the empty coalition is exactly 0.5
    if np.ptp(P[0]) > 1e-4:
        raise RuntimeError("empty-coalition outputs differ between ECGs")
    P = P.copy()
    P[0] = P[0].mean()
    W = weights_matrix(len(players))
    v = auroc_rows(P, y)
    phi = W @ v
    boots = np.stack([W @ auroc_rows(P[:, i], y[i]) for i in strat_indices(y, REPS, SEED)])
    lo, hi = np.quantile(boots, [.025, .975], axis=0)
    share = phi / phi.sum()
    sb = boots / boots.sum(axis=1, keepdims=True)
    slo, shi = np.quantile(sb, [.025, .975], axis=0)
    full = 2 ** len(players) - 1
    alone = np.array([v[1 << i] for i in range(len(players))])
    loo = np.array([leave_one_out(v, i) for i in range(len(players))])
    return pd.DataFrame({"set": set_name, "player": players, "phi": phi, "ci_low": lo, "ci_high": hi, "share": share, "share_ci_low": slo,
                         "share_ci_high": shi, "auroc_alone": alone, "leave_one_out": loo, "auroc_full": v[full], "auroc_empty": v[0],
                         "n": len(y), "events": int(y.sum())})


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def local_table(phi: np.ndarray, y: np.ndarray, players: list[str]) -> pd.DataFrame:
    out = []
    for grp, sel in (("All", np.ones_like(y, bool)), ("LVEF <50%", y == 1), ("LVEF >=50%", y == 0)):
        for i, pl in enumerate(players):
            v = phi[i, sel]
            q = np.quantile(v, [.05, .25, .5, .75, .95])
            out.append({"player": pl, "group": grp, "n": int(sel.sum()), "mean": v.mean(), "mean_abs": np.abs(v).mean(),
                        "q05": q[0], "q25": q[1], "q50": q[2], "q75": q[3], "q95": q[4]})
    return pd.DataFrame(out)


def _delineate(args):
    x, m = args
    d = B.delineate(x, m)
    return d


def delineation(cache: SupCache, t: pd.DataFrame) -> dict:
    path = OUT / "delineation.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    recs = t[MACHINE_COLS].to_dict("records")
    with Pool(16) as pool:
        res = pool.map(_delineate, [(np.asarray(cache.array[r], dtype=np.float32), m) for r, m in zip(t.row, recs)], chunksize=8)
    out = {"labels": np.stack([d["labels"] for d in res]), "median_beat": np.stack([d["median_beat"] for d in res]).astype(np.float32),
           "r_lead": np.array([d["lead"] for d in res]), "n_full_beats": np.array([d["n_full_beats"] for d in res]),
           "r_peaks": np.concatenate([d["r"] for d in res]), "r_count": np.array([len(d["r"]) for d in res])}
    for k in ("qrs", "p", "t", "no_beats"):
        out[f"fallback_{k}"] = np.array([bool(d[f"fallback_{k}"]) for d in res])
    np.savez_compressed(path, **out)
    return out


def main() -> None:
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    spec = load_spec()
    cache = SupCache(spec["config"]["prep"])
    states = [torch.load(C.ROOT / p, map_location="cpu", weights_only=False)["state_dict"] for p in spec["members"]]
    ens = Ensemble([build_from_state(s, V3.RECIPE["dropout"]).to(device).eval() for s in states])
    summary = {"label": V3.LABEL}

    # ---- MIMIC-Inpatient test set
    t = mimic_test(cache)
    y = t.label.to_numpy().astype(int)
    rows = t.row.to_numpy()
    dl = delineation(cache, t)
    qc = {"n": len(t), "fallback_p": float(dl["fallback_p"].mean()), "fallback_qrs": float(dl["fallback_qrs"].mean()),
          "fallback_t": float(dl["fallback_t"].mean()), "no_beats": float(dl["fallback_no_beats"].mean()),
          "r_lead_II": float(np.mean(dl["r_lead"] == 1)), "median_full_beats": float(np.median(dl["n_full_beats"]))}
    frac = np.stack([(dl["labels"] == k).mean(axis=1) for k in range(4)])
    for k, name in enumerate(["other", "p", "qrs", "stt"]):
        qc[f"time_fraction_{name}"] = float(frac[k].mean())
    summary["delineation"] = qc
    print("delineation", json.dumps(qc), flush=True)

    tables, locals_, drift = [], [], {}
    P = coalition_probs(ens, cache.array, rows, "leads", 7, device, tag="mimic_leads")
    drift["mimic"] = float(np.abs(P[-1] - t.ecg_v3.to_numpy()).max())
    tables.append(global_table(P, y, LEAD_PLAYERS, "MIMIC-IV test"))
    L = logit(P)
    phi_local = shapley(L)
    summary["local_efficiency_max_error"] = float(np.abs(phi_local.sum(axis=0) - (L[-1] - L[0])).max())
    loc = local_table(phi_local, y, LEAD_PLAYERS)
    occl = pd.read_csv(V3.V3 / "31_ef_attribution" / "lead_occlusion.csv")
    step31 = dict(zip(occl.lead, occl.auroc_masked))
    v = auroc_rows(P, y)
    summary["leave_one_out_vs_step31_max_abs_diff"] = float(max(abs(v[(2 ** 7 - 1) & ~(1 << i)] - step31[LEAD_PLAYERS[i]]) for i in range(1, 7)))

    # ---- weight-randomisation check (per-ECG Shapley values)
    # cascading randomisation: the trained convolutional part is kept, the Transformer and the output head are replaced by random initialisation;
    # a network with all weights randomised outputs the same constant for every input (logit SD about 5e-8) and cannot be used
    rand = []
    for i, s in enumerate(states):
        torch.manual_seed(SEED + i)
        fresh = HFECGNetV3(dropout=V3.RECIPE["dropout"], reg=True).state_dict()
        m = HFECGNetV3(dropout=V3.RECIPE["dropout"], reg=True)
        m.load_state_dict({k: (fresh[k] if k.startswith(RANDOMIZED_PREFIXES) else v) for k, v in s.items()}, strict=True)
        rand.append(m.to(device).eval())
    Pr = coalition_probs(Ensemble(rand), cache.array, rows, "leads", 7, device, tag="mimic_leads_cascade_randomized")
    if np.std(Pr[-1]) < 1e-4:
        raise RuntimeError("randomized network output is degenerate")
    phi_rand = shapley(logit(Pr))
    ma, mr = np.abs(phi_local).mean(axis=1), np.abs(phi_rand).mean(axis=1)
    summary["randomization"] = {"spearman_local": float(spearmanr(phi_local.ravel(), phi_rand.ravel()).statistic),
                                "spearman_mean_abs_by_player": float(spearmanr(ma, mr).statistic),
                                "randomization": "cascade: transformer and heads re-initialized, convolutional layers kept",
                                "randomized_sd_prob_full": float(np.std(Pr[-1])),
                                "randomized_auroc_full": float(auroc_rows(Pr[-1:], y)[0]),
                                "randomized_sum_phi_auroc": float((weights_matrix(7) @ auroc_rows(Pr, y)).sum())}
    del rand
    torch.cuda.empty_cache()
    print("randomization", json.dumps(summary["randomization"]), flush=True)

    # ---- wave segments
    P10 = coalition_probs(ens, cache.array, rows, "phases", 10, device, labels=dl["labels"], tag="mimic_phases")
    drift["mimic_phases"] = float(np.abs(P10[-1] - t.ecg_v3.to_numpy()).max())
    ph = global_table(P10, y, PHASE_PLAYERS, "MIMIC-IV test")
    ph[["group", "phase"]] = ph.player.str.split("|", expand=True)
    p4 = []
    for mode, interp in (("zero", False), ("interpolation", True)):
        P4 = coalition_probs(ens, cache.array, rows, "phase4", 4, device, labels=dl["labels"], interp=interp, tag=f"mimic_phase4_{mode}")
        p4.append(global_table(P4, y, PHASE4_PLAYERS, "MIMIC-IV test").assign(masking=mode))
    p4 = pd.concat(p4, ignore_index=True)

    # ---- EchoNext test set (leads)
    array, d = echonext_test()
    Pe = coalition_probs(ens, array, d.row.to_numpy(), "leads", 7, device, tag="echonext_leads")
    drift["EchoNext test"] = float(np.abs(Pe[-1] - d.ecg_v3.to_numpy()).max())
    tables.append(global_table(Pe, d.label.to_numpy().astype(int), LEAD_PLAYERS, "EchoNext test"))
    summary["drift_vs_step19"] = drift
    if max(drift.values()) > 1e-3:
        raise RuntimeError(f"full-coalition probabilities differ from step 19: {drift}")
    if summary["local_efficiency_max_error"] > 1e-6:
        raise RuntimeError("local Shapley values do not sum to v(N) - v(empty)")

    leads = pd.concat(tables, ignore_index=True)
    leads.to_csv(OUT / "shapley_leads.csv", index=False)
    ph.to_csv(OUT / "shapley_phases.csv", index=False)
    p4.to_csv(OUT / "shapley_phase4.csv", index=False)
    loc.to_csv(OUT / "shapley_local.csv", index=False)
    pd.DataFrame([qc]).to_csv(OUT / "delineation_qc.csv", index=False)
    for name, df in (("shapley_leads.csv", leads), ("shapley_phases.csv", ph), ("shapley_phase4.csv", p4), ("shapley_local.csv", loc),
                     ("delineation_qc.csv", pd.DataFrame([qc]))):
        if "events" in df and (df.events < 10).any():
            raise RuntimeError(f"{name}: fewer than 10 events")
        df.to_csv(FIG / name, index=False)
    for s, g in leads.groupby("set", sort=False):
        summary[f"sum_phi_{s}"] = float(g.phi.sum())
    write_json(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=1), flush=True)
    show = ["set", "player", "phi", "ci_low", "ci_high", "share", "leave_one_out", "auroc_alone"]
    print(leads[show].round(4).to_string(index=False))
    print(ph[["group", "phase", "phi", "ci_low", "ci_high", "share"]].round(4).to_string(index=False))
    print(p4[["masking", "player", "phi", "ci_low", "ci_high", "share"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
