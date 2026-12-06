#!/usr/bin/env python3
"""Step 15. Self-supervised masked-reconstruction pretraining (waveforms only, no labels).

Data: QC-passed records of the step-14 pretraining cache (step 13 has already excluded the LVEF and mortality validation and test set
patients and the MIMIC-ED test set patients); 2% of patients, chosen by hash, are used only to monitor the reconstruction loss.
Preprocessing: the preprocessing selected at stage 4 of the step-17 selection rule (std or uni); it must match the cache.
Objective: masked reconstruction (50% of the time axis, 256 ms segments, all 12 leads masked together); same recipe as supervised training,
fixed at 8 epochs, no selection of any kind.
out: outputs/3_ef/15_pretrain/pretrain_<prep>/{model.pt, history.csv, meta.json}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
from hflib import select as SEL  # noqa: E402
from hflib.common import assert_trainable, wait_gpu_free, write_json  # noqa: E402
from hflib.train import pretrain, run_seed  # noqa: E402


def main() -> None:
    if "--prep" in sys.argv:                                         # explicit preprocessing (used when HF-ECGNet-Mort selected a different preprocessing from EF)
        prep = sys.argv[sys.argv.index("--prep") + 1]
    else:
        d = SEL.decide()
        done = {s["stage"]: s for s in d["stages"]}
        if 4 not in done:
            raise SystemExit("stage 4 (preprocessing) is not decided yet")
        prep = "uni" if done[4]["chosen"].split("_")[3] == "uni" else "std"
    idx = pd.read_csv(V3.S14 / f"pretrain_index_{prep}.csv.gz")
    if not idx.prep.eq(prep).all():
        raise SystemExit(f"pretraining cache index does not match '{prep}'")
    out = V3.S15 / f"pretrain_{prep}"
    if (out / "meta.json").exists():
        print("pretraining already done", flush=True)
        return
    wait_gpu_free()
    out.mkdir(parents=True, exist_ok=True)
    rec = pd.read_csv(V3.S13 / "pretrain_records.csv.gz")
    assert_trainable(rec.subject_id.unique(), "pretraining records")
    rec = rec.drop_duplicates("path").merge(idx[["path", "cache_row", "qc_pass"]], on="path", how="inner")
    rec = rec[rec.qc_pass]
    rows, mon = rec.loc[~rec.monitor, "cache_row"].to_numpy(np.int64), rec.loc[rec.monitor, "cache_row"].to_numpy(np.int64)
    array = np.load(V3.S14 / f"pretrain_{prep}.npy", mmap_mode="r")
    log = lambda *a: print(*a, flush=True)  # noqa: E731
    state, history, meta = pretrain(array, rows, mon[:4000], run_seed("pretrain", prep), torch.device("cuda"), log=log)
    torch.save({"state_dict": state, "prep": prep}, out / "model.pt")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    meta.update({"prep": prep, "patients": int(rec.loc[~rec.monitor, "subject_id"].nunique()), "pretrain": V3.PRETRAIN})
    write_json(out / "meta.json", meta)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
