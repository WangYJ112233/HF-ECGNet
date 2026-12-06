#!/usr/bin/env python3
"""Step 05. Outcome-blind waveform quality control; writes the analysis cohorts.

Metrics are computed on the raw physical signal (WFDB decoded to mV), then the fixed rules in
lib/waveform_qc.py are applied (without reference to outcomes or model performance).
out: outputs/1_cohort/05_waveform_qc/{waveform_quality_metrics,waveform_quality_audit,patient_task_qc_flags}.csv.gz, qc_flow.csv
     outputs/1_cohort/04_cohorts/{phenotype,mortality}_mimic.csv.gz  <- the only cohort tables used downstream
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config as C
from lib.model_definitions import read_wfdb_fmt16_millivolts
from lib.waveform_qc import inspect_waveform, LEADS, RHYTHM_LEADS


def mimic_header(path: str) -> str:
    """Map a relative path in record_list to the .hea file inside the zip."""
    value = str(path)
    return f"{C.MIMIC_ECG_DATASET}/{value}.hea"


def registry() -> pd.DataFrame:
    pm = pd.read_csv(C.S04 / "phenotype_mimic.precheck.csv.gz", usecols=["subject_id", "ecg_path"])
    mm = pd.read_csv(C.S04 / "mortality_mimic.precheck.csv.gz", usecols=["subject_id", "path"])
    frames = [
        pm.rename(columns={"subject_id": "patient_id", "ecg_path": "record_key"}).assign(cohort="MIMIC", task="phenotype"),
        mm.rename(columns={"subject_id": "patient_id", "path": "record_key"}).assign(cohort="MIMIC", task="mortality"),
    ]
    mapping = pd.concat(frames, ignore_index=True)
    mapping["patient_id"] = mapping.patient_id.astype(str)
    mapping["record_key"] = mapping.record_key.astype(str).str.replace(r"\.hea$", "", regex=True)
    if mapping.duplicated(["cohort", "task", "patient_id"]).any():
        raise ValueError("Expected one ECG per patient within each cohort/task")
    return mapping


def _mimic_metric(key: str) -> dict:
    try:
        wave = read_wfdb_fmt16_millivolts(mimic_header(key), zip_path=C.MIMIC_ECG_ZIP)
        return inspect_waveform("MIMIC", key, wave)
    except Exception as error:
        return {"cohort": "MIMIC", "record_key": key, "decoder_success": False, "shape_valid": False,
                "finite_values": False, "decoder_error": f"{type(error).__name__}: {error}"}


def compute_metrics(mapping: pd.DataFrame) -> pd.DataFrame:
    output = C.S05 / "waveform_quality_metrics.csv.gz"
    if output.exists():  # waveform metrics depend only on the raw waveforms: reuse the table and compute only the records it lacks; delete the file to start over
        table = pd.read_csv(output, low_memory=False)
        missing = mapping[~mapping.record_key.astype(str).isin(set(table.record_key.astype(str)))].drop_duplicates("record_key")
        if len(missing):
            rows = []
            mk = sorted(missing.loc[missing.cohort.eq("MIMIC"), "record_key"])
            if mk:
                with mp.get_context("fork").Pool(14) as pool:
                    rows += list(pool.imap_unordered(_mimic_metric, mk, chunksize=32))
            table = pd.concat([table, pd.DataFrame(rows)], ignore_index=True)
            table.to_csv(output, index=False, compression="gzip")
            print(f"QC metrics added for {len(rows)} records", flush=True)
        return table
    started = time.time()
    keys = sorted(mapping.loc[mapping.cohort.eq("MIMIC"), "record_key"].unique())
    rows = []
    with mp.get_context("fork").Pool(14) as pool:
        for number, row in enumerate(pool.imap_unordered(_mimic_metric, keys, chunksize=32), 1):
            rows.append(row)
            if number % 2500 == 0:
                print(f"MIMIC QC {number:,}/{len(keys):,} {time.time()-started:.0f}s", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(output, index=False, compression="gzip")
    return table


def apply_rules(data: pd.DataFrame) -> pd.DataFrame:
    structural, signal = [], []
    for lead in LEADS:
        s = data[f"{lead}_std_mv"].between(0.01, 5.0) & data[f"{lead}_robust_range_mv"].between(0.05, 10.0) \
            & data[f"{lead}_flat_fraction"].le(0.98)
        q = s & data[f"{lead}_baseline_ratio"].le(0.75) & data[f"{lead}_high_frequency_ratio"].le(0.50) \
            & data[f"{lead}_line_ratio"].le(0.30) & data[f"{lead}_qrs_ratio"].ge(0.03)
        structural.append(s)
        signal.append(q)
    n_structural = np.column_stack(structural).sum(axis=1)
    n_signal = np.column_stack(signal).sum(axis=1)
    rhythm = np.column_stack([signal[i] for i in RHYTHM_LEADS]).any(axis=1)
    data = data.copy()
    data["n_signal_quality_valid_leads"] = n_signal
    data["fail_decoder_structure"] = ~(data.decoder_success.fillna(False).astype(bool)
                                       & data.shape_valid.fillna(False).astype(bool) & data.finite_values.fillna(False).astype(bool))
    data["fail_fewer_than_10_structural_leads"] = n_structural < 10
    data["fail_extreme_amplitude"] = data.whole_record_extreme_abs_gt5mv_fraction.gt(0.01)
    data["fail_fewer_than_8_quality_leads"] = n_signal < 8
    data["fail_no_quality_rhythm_lead"] = ~rhythm
    data["fail_qrs_count"] = ~data.qrs_peak_count.between(3, 40)
    data["fail_incoherent_qrs_and_multilead_noise"] = data.qrs_median_template_correlation.lt(0.20) & (n_signal < 10)
    failures = [c for c in data.columns if c.startswith("fail_")]
    data["waveform_valid_qc_v2"] = ~data[failures].any(axis=1)
    data["waveform_qc_v2_failure_reasons"] = data[failures].apply(
        lambda row: ";".join(c.removeprefix("fail_") for c in failures if bool(row[c])), axis=1)
    return data


def main() -> None:
    C.S05.mkdir(parents=True, exist_ok=True)
    mapping = registry()
    audit = apply_rules(compute_metrics(mapping))
    audit.to_csv(C.S05 / "waveform_quality_audit.csv.gz", index=False, compression="gzip")
    flags = mapping.merge(audit[["cohort", "record_key", "waveform_valid_qc_v2", "waveform_qc_v2_failure_reasons"]],
                          on=["cohort", "record_key"], how="left", validate="many_to_one")
    if flags.waveform_valid_qc_v2.isna().any():
        raise ValueError("Missing QC flags")
    flags.to_csv(C.S05 / "patient_task_qc_flags.csv.gz", index=False, compression="gzip")

    flow = []
    for cohort, task, name, identity in [("MIMIC", "phenotype", "phenotype_mimic", "subject_id"),
                                         ("MIMIC", "mortality", "mortality_mimic", "subject_id")]:
        table = pd.read_csv(C.S04 / f"{name}.precheck.csv.gz", low_memory=False)
        subset = flags[(flags.cohort == cohort) & (flags.task == task)]
        keys = table[identity].astype(str).map(dict(zip(subset.patient_id, subset.waveform_valid_qc_v2)))
        if keys.isna().any():
            raise ValueError(f"Unmapped QC flags: {name}")
        kept = table[keys.astype(bool).to_numpy()].copy()
        kept.to_csv(C.S04 / f"{name}.csv.gz", index=False, compression="gzip")
        flow.append({"cohort": cohort, "task": task, "before_qc": len(table), "after_qc": len(kept),
                     "excluded": len(table) - len(kept), "excluded_rate": 1 - len(kept) / len(table)})
    pd.DataFrame(flow).to_csv(C.S05 / "qc_flow.csv", index=False)
    print(pd.DataFrame(flow).to_string(index=False))
    rules = {"version": "2.0", "outcome_blind": True, "p_wave_visibility_used": False,
             "structural": "at least 10/12 leads with SD 0.01-5 mV, p1-p99 range 0.05-10 mV, flat fraction <=0.98",
             "amplitude": "whole-record |amplitude|>5 mV fraction <=0.01",
             "multilead_signal": "at least 8/12 leads pass baseline<=0.75, high-frequency<=0.50, line<=0.30, QRS-band>=0.03",
             "rhythm_lead": "at least one of II/V1/V5 passes signal criteria",
             "qrs": "3-40 detected complexes; template correlation <0.20 fails only with fewer than 10 good leads"}
    (C.S05 / "qc_rules.json").write_text(json.dumps(rules, indent=2))


if __name__ == "__main__":
    main()
