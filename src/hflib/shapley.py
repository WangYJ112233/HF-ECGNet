"""Exact Shapley values (Step 33). Coalition encoding: bit i set to 1 means player i is present (not occluded). Pure numpy, can be tested on its own."""
from __future__ import annotations

from math import factorial

import numpy as np
from scipy.stats import rankdata


def weights_matrix(n: int) -> np.ndarray:
    """Returns [n, 2^n]: φ = W @ v (v is the value of each coalition). φ_i = Σ_{S∌i} |S|!(n−|S|−1)!/n! · (v(S∪{i}) − v(S))."""
    codes = np.arange(2 ** n)
    size = np.array([bin(c).count("1") for c in codes])
    w = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)])
    W = np.zeros((n, 2 ** n))
    for i in range(n):
        has = (codes >> i) & 1 == 1
        W[i, has] += w[size[has] - 1]
        W[i, ~has] -= w[size[~has]]
    return W


def shapley(values: np.ndarray, W: np.ndarray | None = None) -> np.ndarray:
    """values: [2^n, ...]. Returns [n, ...]."""
    n = int(np.log2(values.shape[0]))
    if 2 ** n != values.shape[0]:
        raise ValueError("values must have 2^n rows")
    W = weights_matrix(n) if W is None else W
    return np.tensordot(W, values, axes=(1, 0))


def auroc_rows(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """P: [K, N], one set of predictions per row; y: [N] 0/1. Returns the AUROC of each row (ties get the average rank, same as lib.core.stats.auc)."""
    y = np.asarray(y, int)
    r = rankdata(P, axis=1)
    npos = y.sum()
    nneg = len(y) - npos
    return (r[:, y == 1].sum(axis=1) - npos * (npos + 1) / 2) / (npos * nneg)


def leave_one_out(values: np.ndarray, i: int) -> float:
    """Value with all present minus the value with only i removed (corresponds to the single-lead occlusion of Step 31)."""
    n = int(np.log2(values.shape[0]))
    full = 2 ** n - 1
    return float(values[full] - values[full & ~(1 << i)])
