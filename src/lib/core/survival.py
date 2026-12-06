"""KM curves, log-rank test, weighted AUROC and decision curves (used by Step 27)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2


def km(time, event, horizon=365.0):
    t, e = np.asarray(time, float), np.asarray(event, bool)
    order = np.argsort(t)
    t, e = t[order], e[order]
    times, surv, s = [0.0], [1.0], 1.0
    at_risk = len(t)
    for u in np.unique(t[e & (t <= horizon)]):
        d = int(((t == u) & e).sum())
        n = int((t >= u).sum())
        s *= 1 - d / n
        times.append(float(u))
        surv.append(s)
    return pd.DataFrame({"time": times, "survival": surv}), at_risk


def logrank(time, event, group) -> float:
    t, e, g = np.asarray(time, float), np.asarray(event, bool), np.asarray(group)
    levels = np.unique(g)
    obs, exp, var = np.zeros(len(levels)), np.zeros(len(levels)), np.zeros((len(levels), len(levels)))
    for u in np.unique(t[e]):
        at = t >= u
        n = at.sum()
        d = ((t == u) & e).sum()
        ni = np.array([(at & (g == k)).sum() for k in levels])
        di = np.array([((t == u) & e & (g == k)).sum() for k in levels])
        obs += di
        exp += d * ni / n
        if n > 1:
            var += d * (n - d) / (n - 1) * (np.diag(ni / n) - np.outer(ni, ni) / n ** 2)
    o_e = (obs - exp)[:-1]
    stat = float(o_e @ np.linalg.pinv(var[:-1, :-1]) @ o_e)
    return float(chi2.sf(stat, len(levels) - 1))


def weighted_auc(y, p, w) -> float:
    """Weighted Mann–Whitney: Σ_{i∈+, j∈−} w_i w_j [I(p_i>p_j)+½I(p_i=p_j)] / (Σw_+ Σw_−)."""
    y, p, w = np.asarray(y, int), np.asarray(p, float), np.asarray(w, float)
    order = np.argsort(p, kind="mergesort")
    p, y, w = p[order], y[order], w[order]
    total, cum_neg = 0.0, 0.0
    i = 0
    while i < len(p):
        j = i
        while j < len(p) and p[j] == p[i]:
            j += 1
        wn = w[i:j][y[i:j] == 0].sum()
        wp = w[i:j][y[i:j] == 1].sum()
        total += wp * (cum_neg + 0.5 * wn)
        cum_neg += wn
        i = j
    return float(total / (w[y == 1].sum() * w[y == 0].sum()))


def net_benefit(y, p, thresholds) -> pd.DataFrame:
    y, p = np.asarray(y, int), np.asarray(p, float)
    n = len(y)
    rows = []
    for pt in thresholds:
        pos = p >= pt
        tp, fp = (pos & (y == 1)).sum(), (pos & (y == 0)).sum()
        rows.append({"threshold": pt, "net_benefit": tp / n - fp / n * pt / (1 - pt), "treat_all": y.mean() - (1 - y.mean()) * pt / (1 - pt)})
    return pd.DataFrame(rows)
