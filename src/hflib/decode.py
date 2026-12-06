"""Waveform decoding and preprocessing for HF-ECGNet-EF.

Decoding: WFDB format 16 marks missing samples with −32768, recorded here as NaN. lib.model_definitions.read_wfdb_fmt16_millivolts does not recognize this
    marker and converts it to about −163.84 mV; for records without missing samples the two give bit-identical decoded results (checked by a regression test).
QC: missing points are first filled with the median of the valid samples of that lead, then the metrics of lib.waveform_qc and the rules of Step 05 are applied.
Standard preprocessing (std): without missing samples, standardize_per_lead is called directly; with missing samples, the mean and standard deviation use
    valid samples only, missing points are set to 0 on the z-score scale, and values are clipped to ±12.
Unified preprocessing (uni, the official EchoNext pipeline): take every other sample of 500 Hz to get 250 Hz → medfilt(51) then medfilt(151) gives the baseline,
    which is subtracted → resample_poly(2,1, kaiser 5.0, constant) back to 500 Hz → z-score as above; missing points (500 Hz positions) are set to 0 last.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import medfilt, resample_poly

import config as C
import config_ef as V3
import lib.model_definitions as MD
from lib.model_definitions import standardize_per_lead

MISSING = -32768
T = C.N_SAMPLES


def decode_bytes(header_text: str, dat: bytes, target_samples: int = T) -> np.ndarray:
    """Header checks, physical unit conversion, lead reordering and length handling are the same as in read_wfdb_fmt16_millivolts; −32768 → NaN.
    Returns [12, T] float32 (mV)."""
    lines = [ln.strip() for ln in header_text.splitlines() if ln.strip() and not ln.startswith("#")]
    first = lines[0].split()
    n_signals, rate, n = int(first[1]), float(first[2].split("/")[0]), int(first[3])
    if n_signals != 12 or rate != 500.0:
        raise ValueError(f"Expected 12 leads at 500 Hz, got {n_signals} at {rate}")
    gains, baselines, mults, leads = [], [], [], []
    for line in lines[1:1 + n_signals]:
        parts = line.split()
        fmt = parts[1].split("x")[0].split(":")[0].split("+")[0]
        if fmt != "16":
            raise ValueError(f"Only WFDB format 16 is supported, got {parts[1]!r}")
        g, b, m = MD.parse_gain_baseline_unit(parts[2], float(parts[4]))
        gains.append(g); baselines.append(b); mults.append(m); leads.append(parts[-1])
    if len(set(leads)) != 12 or set(leads) != set(MD.MODEL_LEAD_ORDER):
        raise ValueError(f"Unexpected leads {leads}")
    raw = np.frombuffer(dat, dtype="<i2")
    if raw.size < n * n_signals:
        raise ValueError("Truncated WFDB file")
    raw = raw[:n * n_signals].reshape(n, n_signals)
    missing = raw == MISSING
    raw = raw.astype("float32")
    physical = ((raw - np.asarray(baselines, dtype="float32")[None, :]) / np.asarray(gains, dtype="float32")[None, :]) \
        * np.asarray(mults, dtype="float32")[None, :]
    physical[missing] = np.nan
    lookup = {lead: i for i, lead in enumerate(leads)}
    out = np.stack([physical[:, lookup[lead]] for lead in MD.MODEL_LEAD_ORDER], axis=0)
    if n < target_samples:
        out = np.pad(out, ((0, 0), (0, target_samples - n)))
    elif n > target_samples:
        s = (n - target_samples) // 2
        out = out[:, s:s + target_samples]
    return out.astype("float32", copy=False)


def fill_for_qc(x: np.ndarray) -> np.ndarray:
    """Missing points are filled with the median of the valid samples of that lead; a lead that is entirely missing is filled with 0."""
    if not np.isnan(x).any():
        return x
    x = x.copy()
    for j in range(x.shape[0]):
        bad = np.isnan(x[j])
        if bad.any():
            ok = ~bad
            x[j, bad] = np.median(x[j, ok]) if ok.any() else 0.0
    return x


def zscore(x: np.ndarray, missing: np.ndarray | None = None) -> np.ndarray:
    """missing: boolean mask of the same shape as x (missing points). Without missing samples, standardize_per_lead is called directly."""
    if missing is None or not missing.any():
        return standardize_per_lead(x)
    x = np.asarray(x, dtype="float32").copy()
    x[missing] = np.nan
    mean = np.nanmean(x, axis=1, keepdims=True)
    std = np.nanstd(x, axis=1, keepdims=True)
    mean = np.where(np.isfinite(mean), mean, 0).astype("float32")
    std = np.where(np.isfinite(std), std, 0).astype("float32")
    z = (x - mean) / np.maximum(std, np.float32(1e-6))
    z = np.clip(z, -12.0, 12.0)
    z[missing] = 0.0
    return z.astype("float32", copy=False)


def unified(x_filled: np.ndarray) -> np.ndarray:
    """Filtering part of the unified preprocessing (without the z-score): the input is the filled 500 Hz [12,T], the output is 500 Hz [12,T]."""
    k1, k2 = V3.MEDIAN_KERNELS_250HZ
    x = np.asarray(x_filled, dtype=np.float64)[:, ::2]
    base = np.stack([medfilt(medfilt(lead, k1), k2) for lead in x])
    y = resample_poly(x - base, V3.RESAMPLE["up"], V3.RESAMPLE["down"], axis=1, window=V3.RESAMPLE["window"], padtype=V3.RESAMPLE["padtype"])
    return y[:, :T].astype("float32")


def preprocess(x_mv: np.ndarray, prep: str) -> np.ndarray:
    """x_mv: decoded waveform (may contain NaN). prep: std | uni. Returns z-scored float32 [12,T]."""
    missing = np.isnan(x_mv)
    if prep == "std":
        return zscore(x_mv if not missing.any() else fill_for_qc(x_mv), missing)
    if prep == "uni":
        return zscore(unified(fill_for_qc(x_mv)), missing)
    raise ValueError(prep)


def decode_key(reader, key: str) -> np.ndarray:
    """reader: lib.core.data.CompactZip. key: path in record_list (without extension)."""
    hea = reader.read(f"{C.MIMIC_ECG_DATASET}/{key}.hea").decode("utf-8")
    first = [ln for ln in hea.splitlines() if ln.strip() and not ln.startswith("#")][1].split()[0]
    folder = key.rsplit("/", 1)[0]
    dat = reader.read(f"{C.MIMIC_ECG_DATASET}/{folder}/{first}")
    return decode_bytes(hea, dat)
