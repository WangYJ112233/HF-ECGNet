"""Interval-aware LVEF labels (MIMIC echocardiogram reports).

MIMIC echocardiographic LVEF is stored as lvef (lower bound) + lvef_upper (upper bound):
  point value      lvef=a, upper missing or =a        → use a
  closed interval  lvef=a < upper=b < 100             → use the midpoint (a+b)/2
  '>a%'            lvef=a, upper=100                  → negative when a ≥ cut-off; otherwise indeterminate
  '<b%'            lvef missing, upper=b              → positive when b ≤ cut-off; otherwise indeterminate
  other (upper<lower, upper>100, value out of range)  → indeterminate
Indeterminate reports do not enter any pairing. lvef_label_v1 looks only at the lower bound lvef (NaN for '<b%');
Step 07 uses it to store the separate y40_v1 column.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def classify(lvef, upper) -> pd.Series:
    a, b = pd.to_numeric(pd.Series(lvef), errors="coerce"), pd.to_numeric(pd.Series(upper), errors="coerce")
    kind = pd.Series("indeterminate", index=a.index, dtype="object")
    point = a.notna() & (b.isna() | (b == a)) & a.between(5, 100)
    closed = a.notna() & b.notna() & (a < b) & (b < 100) & a.between(5, 100)
    greater = a.notna() & (b == 100) & (a < 100) & a.between(5, 100)
    less = a.isna() & b.notna() & (b > 0) & (b <= 100)
    kind[point], kind[closed], kind[greater], kind[less] = "point", "range", "greater_than", "less_than"
    return kind


def value_v2(lvef, upper) -> pd.Series:
    """Point value or interval midpoint; NaN for '>a%', '<b%' and indeterminate."""
    a, b = pd.to_numeric(pd.Series(lvef), errors="coerce"), pd.to_numeric(pd.Series(upper), errors="coerce")
    kind = classify(lvef, upper)
    v = pd.Series(np.nan, index=a.index)
    v[kind.eq("point")] = a[kind.eq("point")]
    v[kind.eq("range")] = ((a + b) / 2)[kind.eq("range")]
    return v


def lvef_label_v2(lvef, upper, cutoff: float = 40.0) -> pd.Series:
    """1 = LVEF≤cutoff, 0 = >cutoff, NaN = indeterminate."""
    a, b = pd.to_numeric(pd.Series(lvef), errors="coerce"), pd.to_numeric(pd.Series(upper), errors="coerce")
    kind = classify(lvef, upper)
    v = value_v2(lvef, upper)
    y = pd.Series(np.nan, index=a.index, dtype="float64")
    numeric = kind.isin(["point", "range"])
    y[numeric] = (v[numeric] <= cutoff).astype(float)
    y[kind.eq("greater_than") & (a >= cutoff)] = 0.0
    y[kind.eq("less_than") & (b <= cutoff)] = 1.0
    return y


def lvef_label_v1(lvef) -> pd.Series:
    """Lower bound only: when lvef ∈ [5,100], ≤40 is positive; NaN for '<b%' (lvef missing)."""
    a = pd.to_numeric(pd.Series(lvef), errors="coerce")
    y = pd.Series(np.nan, index=a.index, dtype="float64")
    ok = a.between(5, 100)
    y[ok] = (a[ok] <= 40).astype(float)
    return y
