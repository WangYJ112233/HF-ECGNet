"""Sequential selection of the HF-ECGNet-EF configuration: candidates and rules of each stage (shared by Step 16, which generates the training jobs,
and Step 17, which selects the configuration). Reads out-of-fold predictions only.

Stage 1 training-pool window W (24h/7d/14d, rule R-W); 2 ECGs per patient per epoch K (R-ADD); 3 interval-censored regression head (R-ADD);
4 unified preprocessing (non-inferiority, R-NI); 5 pretrained initialization (R-ADD); 6 training epochs E (R-E).
R-W, R-E: among the candidates whose out-of-fold AUROC is no lower than the best value − TIE_MARGIN, take the first in order (windows from narrow to wide,
epochs from few to many).
R-ADD, R-NI: the second candidate (the current configuration plus one component, or switched to unified preprocessing) is adopted when its paired AUROC
difference from the current configuration is ≥ TIE_MARGIN (R-ADD) or ≥ NI_MARGIN (R-NI).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config_ef as V3
from lib.core.stats import auc, paired_delta, strat_indices

WINDOW_ORDER = ("24h", "7d", "14d")  # From narrow to wide


def with_(cfg: dict, **kw) -> dict:
    out = dict(cfg)
    out.update(kw)
    return out


def candidates(stage: int, incumbent: dict) -> list[dict]:
    if stage == 1:
        return [with_(V3.BASE, W=w) for w in WINDOW_ORDER]
    if stage == 2:
        return [incumbent, with_(incumbent, K=V3.K_MULTI)]
    if stage == 3:
        return [incumbent, with_(incumbent, reg=1)]
    if stage == 4:
        return [incumbent, with_(incumbent, prep="uni")]
    if stage == 5:
        return [incumbent, with_(incumbent, pre=1)]
    if stage == 6:
        return [with_(incumbent, E=e) for e in V3.E_GRID]
    raise ValueError(stage)


def job_dir(cfg: dict, seed: int, fold: int):
    return V3.S16 / V3.config_name(cfg) / f"seed{seed}" / f"fold{fold}"


def oof_table(cfg: dict, seed: int = 1) -> pd.DataFrame | None:
    parts = []
    for f in range(V3.N_FOLDS):
        p = job_dir(cfg, seed, f) / "oof.csv.gz"
        if not (job_dir(cfg, seed, f) / "meta.json").exists():
            return None
        parts.append(pd.read_csv(p))
    t = pd.concat(parts, ignore_index=True).sort_values("subject_id").reset_index(drop=True)
    if not t.subject_id.is_unique:
        raise RuntimeError("OOF rows duplicated")
    return t


def compare(a: pd.DataFrame, b: pd.DataFrame, idx) -> dict:
    """a − b, on the same out-of-fold rows."""
    if not (a.subject_id.to_numpy() == b.subject_id.to_numpy()).all() or not (a.y.to_numpy() == b.y.to_numpy()).all():
        raise RuntimeError("OOF rows differ between configurations")
    d = paired_delta(a.y.to_numpy(), a.p.to_numpy(), b.p.to_numpy(), idx)
    return {"delta": d["delta"], "ci_low": d["ci_low"], "ci_high": d["ci_high"]}


def decide() -> dict:
    """Select stage by stage by rule from the existing out-of-fold predictions; when the out-of-fold predictions of a stage are incomplete, return the completed
    stages and the next stage. Returns a JSON-serializable dictionary."""
    out = {"rules": {"tie_margin": V3.TIE_MARGIN, "ni_margin": V3.NI_MARGIN, "boot_reps": V3.BOOT_REPS, "seed": V3.BOOT_SEED},
           "stages": [], "complete": False}
    incumbent, idx = dict(V3.BASE), None
    for stage in V3.STAGES:
        cands = candidates(stage, incumbent)
        tables = [oof_table(c) for c in cands]
        if any(t is None for t in tables):
            out["next_stage"], out["incumbent"] = stage, incumbent
            return out
        if idx is None:
            idx = strat_indices(tables[0].y.to_numpy(), V3.BOOT_REPS, V3.BOOT_SEED)
        aucs = [auc(t.y, t.p) for t in tables]
        rec = {"stage": stage, "candidates": [V3.config_name(c) for c in cands], "oof_auroc": aucs, "n_rows": int(len(tables[0])),
               "events": int(tables[0].y.sum())}
        if stage in (1, 6):
            best = max(aucs)
            ok = [i for i, a in enumerate(aucs) if a >= best - V3.TIE_MARGIN]
            pick = ok[0]                                    # Candidates are already sorted "from narrow to wide / from few to many"
            rec["rule"] = "R-W" if stage == 1 else "R-E"
            rec["contrasts_vs_first"] = [compare(t, tables[0], idx) for t in tables[1:]]
        else:
            c = compare(tables[1], tables[0], idx)
            rec["contrast"] = c
            margin = V3.NI_MARGIN if stage == 4 else V3.TIE_MARGIN
            rec["rule"] = "R-NI" if stage == 4 else "R-ADD"
            pick = 1 if c["delta"] >= margin else 0
        rec["chosen"] = V3.config_name(cands[pick])
        if "mu" in tables[pick] and tables[pick].mu.notna().all():
            rec["chosen_regression_head_oof_auroc"] = auc(tables[pick].y, -tables[pick].mu)
        incumbent = cands[pick]
        out["stages"].append(rec)
    out["complete"], out["final"], out["final_name"] = True, incumbent, V3.config_name(incumbent)
    return out


def dumps(d: dict) -> str:
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return float(np.round(o, 12))
        if isinstance(o, np.integer):
            return int(o)
        return o
    return json.dumps(clean(d), indent=2, sort_keys=True)
