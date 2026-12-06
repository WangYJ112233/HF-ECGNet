#!/usr/bin/env python3
"""Step 24. Variable screening for the clinical models (five methods, training set only; Figure S3).

Candidate variables: the variables of the step 23 candidate pool that are marked as kept in candidates.csv.
Methods (hflib/screening.py): LASSO, elastic net, random-forest Boruta, XGBoost SHAP recursive elimination, linear support vector machine
      recursive elimination;
      variables selected by at least three of the five methods enter the clinical model.
LVEF<50%: heart-failure baseline pairs of the training-set patients (the selection rows of step 13, one row per patient, with the same 5 folds).
Death (90 days, 365 days; robustness analysis of the composition of the clinical model): mortality training set, with the 5 folds of step 08;
      screened separately for each endpoint;
      the EFFECT-HF variables (config_core.EFFECT_V1) are kept whatever the screening result.
The screening data must not contain validation or test patients (asserted); EchoNext is not read.
out: outputs/3_ef/24_clinical_screening/{<endpoint>_screening.csv, <endpoint>_log.json, selected.json}; figures/data/clinical_screening.csv
     (aggregates only)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
import config_core as V  # noqa: E402
from lib.core import guard as G  # noqa: E402
from lib.core import sets as S  # noqa: E402
from hflib import screening as SC  # noqa: E402
from hflib.common import assert_trainable, write_json  # noqa: E402

OUT = V3.V3 / "24_clinical_screening"
S23 = V3.V3 / "23_clinical_candidates"
FIG = C.ROOT / "figures" / "data"
MORT = ("mortality_365d", "mortality_90d")


class NoCache:
    def rows(self, paths):
        return np.full(len(paths), -1, dtype=np.int64)

    def passes(self, paths):
        return np.ones(len(paths), dtype=bool)


def candidates() -> tuple[pd.DataFrame, list]:
    meta = pd.read_csv(S23 / "candidates.csv")
    kept = meta[meta.kept].variable.tolist()
    return pd.read_csv(S23 / "mimic_candidates.csv.gz", usecols=["subject_id"] + kept), kept


def lvef_training(cand: pd.DataFrame, kept: list) -> pd.DataFrame:
    tr = pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["subject_id", V3.LABEL, "fold"]).merge(cand, on="subject_id", how="left", validate="one_to_one")
    assert_trainable(tr.subject_id, "LVEF screening rows")
    held = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", usecols=["subject_id", "split"])
    if set(tr.subject_id) & set(held[held.split.isin(["validation", "test"])].subject_id):
        raise RuntimeError("LVEF screening rows contain validation or test patients")
    return tr


def mortality_training(task: str, cand: pd.DataFrame, kept: list) -> pd.DataFrame:
    tr = S.mortality_mimic("train", task, NoCache())[["subject_id", task]].merge(cand, on="subject_id", how="left", validate="one_to_one")
    G.assert_trainable("mortality", tr.subject_id, "mortality screening rows")
    folds = pd.read_csv(V.S08 / "folds.csv.gz")
    tr["fold"] = tr.subject_id.map(dict(zip(folds.subject_id, folds.fold)))
    if tr.fold.isna().any():
        raise RuntimeError("training patient without a fold")
    return tr


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cand, kept = candidates()
    selected, fig = {}, []
    jobs = [("lvef", V3.LABEL, lvef_training(cand, kept), [])] + [(t, t, mortality_training(t, cand, kept), list(V.EFFECT_V1)) for t in MORT]
    for name, target, tr, forced in jobs:
        print(f"{name}: {len(tr)} patients, {int(tr[target].sum())} events, {len(kept)} candidates", flush=True)
        table, logs = SC.screen(tr[kept], tr[target].to_numpy(int), tr.fold.to_numpy())
        table["forced"] = table.variable.isin(forced).astype(int)
        table["in_model"] = ((table.selected == 1) | (table.forced == 1)).astype(int)
        table.to_csv(OUT / f"{name}_screening.csv", index=False)
        write_json(OUT / f"{name}_log.json", logs)
        selected[name] = {"patients": len(tr), "events": int(tr[target].sum()), "candidates": len(kept),
                          "screened": table[table.selected.eq(1)].variable.tolist(), "forced": forced, "model": table[table.in_model.eq(1)].variable.tolist(),
                          "per_method": {m: int(table[m].sum()) for m in SC.METHODS}}
        fig.append(table.assign(endpoint=name))
        print(table.to_string(index=False), flush=True)
    write_json(OUT / "selected.json", selected)
    pd.concat(fig, ignore_index=True).to_csv(FIG / "clinical_screening.csv", index=False)
    print({k: v["model"] for k, v in selected.items()})


if __name__ == "__main__":
    main()
