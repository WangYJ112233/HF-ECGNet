"""Held-out patient guard: any training, tuning or fold table that contains patients within the held-out scope of the task raises an error.

Scopes (the scope column of heldout_registry.csv.gz):
      LVEF-EVAL (LVEF validation and test sets; patients in the heart failure index pairing of Step 07 who are not in the Step 04 cohort and are
      assigned by hash to validation/new_test; MIMIC-Return-visit test set);
      MORT-EVAL (mortality validation and test sets, MIMIC-ED test set); NEVER-TRAIN (all EchoNext patients).
LVEF training excludes LVEF-EVAL and NEVER-TRAIN; mortality training excludes MORT-EVAL and NEVER-TRAIN.
"""
from __future__ import annotations

import pandas as pd

import config_core as V

SCOPES = {"lvef": ("LVEF-EVAL", "NEVER-TRAIN"), "mortality": ("MORT-EVAL", "NEVER-TRAIN")}


def registry() -> pd.DataFrame:
    return pd.read_csv(V.S08 / "heldout_registry.csv.gz", dtype={"id": str})


def forbidden(task: str) -> set[str]:
    r = registry()
    return set(r.loc[r.scope.isin(SCOPES[task]), "id"])


def assert_trainable(task: str, ids, what: str = "training table") -> None:
    bad = set(map(str, ids)) & forbidden(task)
    if bad:
        raise RuntimeError(f"{what} for {task} contains {len(bad)} held-out patients")
