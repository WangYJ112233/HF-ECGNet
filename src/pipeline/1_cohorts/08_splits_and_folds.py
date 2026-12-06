#!/usr/bin/env python3
"""Step 08. Held-out patient registry, cross-validation folds and dataset splits (IDs only; no outcome is read).

heldout_registry.csv.gz: scope x id (LVEF-EVAL: LVEF validation/test patients and hf_fresh; MORT-EVAL: mortality
validation/test patients and ed_fresh; NEVER-TRAIN: all EchoNext patients); digests.json records its SHA-256.
folds.csv.gz: fold = sha256(subject_id,'v2-fold') mod 5, shared by the LVEF and mortality tasks and by all models.
Checks: patients of the step-04 LVEF cohort have the same split in step 07 as in step 04; the LVEF training pool
and the mortality training table do not overlap their held-out scopes; no EchoNext key is in any training index.
out: outputs/2_core/08_registry/{heldout_registry.csv.gz, folds.csv.gz, digests.json}
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C
import config_core as V
from lib.core.common import fold_of, sha256_file, sha256_ids, write_json
from lib.core.guard import assert_trainable

ECHONEXT_NAME = "echonext-a-dataset-for-detecting-echocardiogram-confirmed-structural-heart-disease-from-ecgs-1.1.1"


def main() -> None:
    V.S08.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(V.S07 / "lvef_index_v2.csv.gz", usecols=["subject_id", "split", "in_v1"])
    v1 = pd.read_csv(C.S04 / "phenotype_mimic.precheck.csv.gz", usecols=["subject_id", "split"])
    inherited = idx[idx.in_v1].merge(v1, on="subject_id", suffixes=("", "_v1"))
    if not inherited.split.eq(inherited.split_v1).all():
        raise RuntimeError("v2 split differs from v1 split for a v1 patient")
    hf_fresh = pd.read_csv(V.S07 / "hf_fresh.csv.gz", usecols=["subject_id"])
    ed_fresh = pd.read_csv(V.S07 / "ed_fresh.csv.gz", usecols=["subject_id"])
    mort = pd.read_csv(C.S04 / "mortality_mimic.precheck.csv.gz", usecols=["subject_id", "split"])
    lvef_eval = set(v1.subject_id[v1.split.isin(["validation", "test"])]) | set(idx.subject_id[idx.split.isin(["validation", "new_test"])]) | set(hf_fresh.subject_id)
    mort_eval = set(mort.subject_id[mort.split.isin(["validation", "test"])]) | set(ed_fresh.subject_id)
    with zipfile.ZipFile(C.ECHONEXT_ZIP) as archive:
        meta = pd.read_csv(io.BytesIO(archive.read(f"{ECHONEXT_NAME}/echonext_metadata_100k.csv")), usecols=["patient_key"])
    never = {f"echonext:{k}" for k in meta.patient_key.astype(str)}
    reg = pd.concat([pd.DataFrame({"scope": "LVEF-EVAL", "id": sorted(map(str, lvef_eval))}),
                     pd.DataFrame({"scope": "MORT-EVAL", "id": sorted(map(str, mort_eval))}),
                     pd.DataFrame({"scope": "NEVER-TRAIN", "id": sorted(never)})], ignore_index=True)
    path = V.S08 / "heldout_registry.csv.gz"
    reg.to_csv(path, index=False, compression="gzip")

    pool = pd.read_csv(V.S07 / "lvef_pool.csv.gz", usecols=["subject_id"])
    mort_train = mort.subject_id[mort.split.eq("train")]
    multi = pd.read_csv(V.S07 / "mortality_multi_ecg.csv.gz", usecols=["subject_id"])
    assert_trainable("lvef", pool.subject_id.unique(), "LVEF pool")
    assert_trainable("mortality", mort_train, "mortality train")
    assert_trainable("mortality", multi.subject_id.unique(), "mortality multi-ECG")
    subjects = sorted(set(pool.subject_id) | set(mort_train))
    folds = pd.DataFrame({"subject_id": subjects, "fold": fold_of(subjects)})
    folds.to_csv(V.S08 / "folds.csv.gz", index=False, compression="gzip")
    digests = {"heldout_registry_sha256": sha256_file(path), "folds_ids_sha256": sha256_ids(f"{a}:{b}" for a, b in zip(folds.subject_id, folds.fold)),
               "scope_sizes": reg.scope.value_counts().to_dict(), "fold_sizes": folds.fold.value_counts().sort_index().to_dict(),
               "id_lists_sha256": {name: sha256_ids(pd.read_csv(V.S07 / f, usecols=[col])[col])
                                   for name, f, col in [("lvef_index_v2", "lvef_index_v2.csv.gz", "subject_id"), ("lvef_pool", "lvef_pool.csv.gz", "study_id"),
                                                        ("hf_fresh", "hf_fresh.csv.gz", "subject_id"), ("ed_fresh", "ed_fresh.csv.gz", "subject_id"),
                                                        ("mortality_multi_ecg", "mortality_multi_ecg.csv.gz", "study_id"),
                                                        ("echonext_fresh", "echonext_fresh_ids.csv.gz", "ecg_key")]}}
    write_json(V.S08 / "digests.json", digests)
    print(digests, flush=True)


if __name__ == "__main__":
    main()
