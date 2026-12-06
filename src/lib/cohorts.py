"""Two definitions of the MIMIC-IV analysis cohorts.

primary (main analysis): haemoglobin, creatinine and sodium from blood items only; the death registry is treated as covering
  up to 1 year after the last discharge, and patients without a death record inside that period count as alive.
locked (alternative definition, used to stratify the data split in step 03): the *_legacy laboratory columns; a negative
  mortality label requires a hospital contact after the end of the time window.
"""
from __future__ import annotations

import pandas as pd

import config as C

LEGACY_LABS = {"Hb": "Hb_legacy", "Cr": "Cr_legacy", "Na": "Na_legacy"}
DEFINITIONS = ("primary", "locked")


def load(stem: str, definition: str = "primary") -> pd.DataFrame:
    """stem: phenotype|mortality (MIMIC-IV)."""
    if definition not in DEFINITIONS:
        raise ValueError(definition)
    d = pd.read_csv(C.S04 / f"{stem}_mimic.csv.gz", low_memory=False)
    if definition == "locked":
        for new, old in LEGACY_LABS.items():
            d[new] = d[old]
        if stem == "mortality":
            for h in C.HORIZONS:
                if f"mortality_{h}d_locked" in d:
                    d[f"mortality_{h}d"] = d[f"mortality_{h}d_locked"]
            d["days_ecg_to_followup_end"] = d["days_ecg_to_last_followup"]
    return d


def evaluable(task: str, split: str, definition: str = "primary") -> pd.DataFrame:
    """split: train|validation|test; keeps the patients with a label for this endpoint, in file order."""
    info = C.TASKS[task]
    d = load(info["stem"], definition)
    d = d[d.split.eq(split)]
    return d[d[info["target"]].notna()].copy()
