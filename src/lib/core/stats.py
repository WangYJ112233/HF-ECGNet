"""Statistical utilities: fast AUROC, outcome-stratified paired bootstrap, Holm correction."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score


def auc(y, p) -> float:
    y = np.asarray(y, int)
    r = rankdata(p)
    npos = y.sum()
    nneg = len(y) - npos
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def auprc(y, p) -> float:
    return float(average_precision_score(np.asarray(y, int), p))


def strat_indices(y, reps: int, seed: int):
    y = np.asarray(y, int)
    rng = np.random.default_rng(seed)
    neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    return [np.concatenate([rng.choice(neg, len(neg), replace=True), rng.choice(pos, len(pos), replace=True)]) for _ in range(reps)]


def paired_delta(y, a, b, indices) -> dict:
    y, a, b = np.asarray(y, int), np.asarray(a, float), np.asarray(b, float)
    d = np.array([auc(y[i], a[i]) - auc(y[i], b[i]) for i in indices])
    est = auc(y, a) - auc(y, b)
    lo, hi = np.quantile(d, [.025, .975])
    return {"delta": est, "ci_low": float(lo), "ci_high": float(hi), "p_boot": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), "draws": d}


def holm(p) -> np.ndarray:
    """Holm–Bonferroni adjusted P values (made monotone, capped at 1)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order]).clip(max=1.0)
    out = np.empty(m)
    out[order] = adj
    return out


def primary_family(rows: list[dict]) -> list[dict]:
    """Primary comparison family: every item is formally tested (two-sided α=0.05; the unadjusted P and the within-family Holm-adjusted P
    are reported), with no sequential hierarchical testing."""
    adj = holm([r["p_boot"] for r in rows])
    for r, a in zip(rows, adj):
        r["tested"] = True
        r["significant"] = bool(r["ci_low"] > 0 or r["ci_high"] < 0)
        r["p_holm"] = float(a)
        r["significant_holm"] = bool(a < 0.05)
        r["note"] = ""
    return rows
