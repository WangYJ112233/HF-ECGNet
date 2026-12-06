"""LVEF labels (interval-aware). Primary endpoint: LVEF<50% (HFrEF in the 2026 ESC guideline; 50 excluded). ≤40% and ≤35% are secondary cut-offs
(y40 and y35 in lib.core.labels).

Rules (same as lib.core.labels, except that the cut-off is 50 and 50 is excluded):
  point value or interval midpoint v: v <50 → 1; v ≥50 → 0 (e.g. 45–50% is recorded as 47.5 → 1; 50–55% as 52.5 → 0; point value 50 → 0)
  '<b%': b ≤50 → 1, otherwise indeterminate; '>a%': a ≥50 → 0, otherwise indeterminate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config_core as V
import config_ef as V3


def y_lt50(kind, lvef, upper, value) -> np.ndarray:
    """kind/lvef/upper/value: kind, lvef, lvef_upper, lvef_v2 of echo_v2. Returns 1/0/NaN."""
    k, a, b, v = (pd.Series(np.asarray(x)) for x in (kind, lvef, upper, value))
    a, b, v = (pd.to_numeric(x, errors="coerce") for x in (a, b, v))
    y = pd.Series(np.nan, index=k.index)
    num = k.isin(["point", "range"]) & v.notna()
    y[num] = (v[num] < V3.EF_CUTOFF).astype(float)
    y[k.eq("greater_than") & (a >= V3.EF_CUTOFF)] = 0.0
    y[k.eq("less_than") & (b <= V3.EF_CUTOFF)] = 1.0
    return y.to_numpy()


def numeric_lt50(ef) -> np.ndarray:
    """Numeric LVEF (EchoNext)."""
    v = pd.to_numeric(pd.Series(np.asarray(ef)), errors="coerce")
    return (v < V3.EF_CUTOFF).astype(float).where(v.notna()).to_numpy()


def build_echo() -> pd.DataFrame:
    """Label table of all echocardiogram reports: y50 (primary), y40, y35 (secondary)."""
    e = pd.read_csv(V.S07 / "echo_v2.csv.gz", low_memory=False)
    e["y50"] = y_lt50(e.kind, e.lvef, e.lvef_upper, e.lvef_v2)
    both = e.y50.notna() & e.y40.notna()
    if ((e.y40[both] == 1) & (e.y50[both] == 0)).any():
        raise RuntimeError("a report is LVEF<=40% but not LVEF<50%")
    return e


def echo(columns=("measurement_id", "y50", "y40", "y35", "lvef_v2", "kind", "test_type")) -> pd.DataFrame:
    return pd.read_csv(V3.S13 / "echo_v3.csv.gz", usecols=list(columns), low_memory=False)
