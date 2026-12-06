"""Shared by Steps 33 and 35: R peaks, beat segment labels and the median beat (input: z-scored cached waveform from Step 14, [12, 5000], 500 Hz).

Methods:
- R peaks: detected by neurokit2 in lead II (ecg_clean + ecg_peaks); with fewer than 3 peaks, lead V5 and then lead I are used instead.
- Median beat: from 300 ms before to 500 ms after each R peak (400 points); pointwise median over the beats whose window lies entirely within the record.
- QRS onset: on the 12-lead spatial velocity Σ|Δx| of the median beat, the start of the window that has the machine QRS duration, contains the R peak
  and has the largest energy (offset δ relative to the R peak; one value per ECG, used for all beats).
- The other boundaries are placed relative to the QRS onset from the machine measurements (p_onset, p_end, qrs_onset, qrs_end, t_end in
  machine_measurements.csv; same template time axis, ms); when machine values are missing or out of range, fixed offsets are used
  (relative to the R peak: P −220 to −120 ms, QRS −40 to +50 ms, T-wave end +380 ms).
- Labels: 0 other, 1 P wave, 2 QRS complex, 3 ST-T segment (QRS end to T-wave end); ST-T is painted first, then P, then QRS (QRS takes priority on overlap).
  One virtual beat is added at each end of the record by extrapolating the median RR.
"""
from __future__ import annotations

import warnings

import numpy as np

FS = 500
MS = FS / 1000.0
T = 5000
PRE, POST = int(300 * MS), int(500 * MS)          # Median-beat window: 150 + 250 = 400 points
R_LEADS = (1, 10, 0)                              # II, V5, I
FALLBACK_MS = {"p_on": -220, "p_off": -120, "qrs_on": -40, "qrs_off": 50, "t_off": 380}
OTHER, P, QRS, STT = 0, 1, 2, 3


def r_peaks(x: np.ndarray) -> tuple[np.ndarray, int]:
    import neurokit2 as nk
    for lead in R_LEADS:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clean = nk.ecg_clean(np.asarray(x[lead], float), sampling_rate=FS)
                r = np.asarray(nk.ecg_peaks(clean, sampling_rate=FS)[1]["ECG_R_Peaks"], dtype=np.int64)
        except Exception:
            r = np.zeros(0, dtype=np.int64)
        if len(r) >= 3:
            return r, lead
    return r, -1


def median_beat(x: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, int]:
    full = [k for k in r if k - PRE >= 0 and k + POST <= x.shape[1]]
    if not full:
        return np.full((x.shape[0], PRE + POST), np.nan, dtype=np.float32), 0
    seg = np.stack([x[:, k - PRE:k + POST] for k in full])
    return np.median(seg, axis=0).astype(np.float32), len(full)


def machine_intervals(m: dict) -> dict:
    """m: p_onset, p_end, qrs_onset, qrs_end, t_end from machine_measurements (ms, may be missing). Returns offsets relative to the QRS onset (ms) or NaN."""
    g = {k: float(m.get(k)) if m.get(k) is not None and np.isfinite(float(m.get(k))) else np.nan for k in ("p_onset", "p_end", "qrs_onset", "qrs_end", "t_end")}
    pr, pdur = g["qrs_onset"] - g["p_onset"], g["p_end"] - g["p_onset"]
    qrs, qt = g["qrs_end"] - g["qrs_onset"], g["t_end"] - g["qrs_onset"]
    ok_p = 50 <= pr <= 600 and 20 <= pdur <= 250 and g["p_end"] <= g["qrs_onset"]
    return {"p_on": -pr if ok_p else np.nan, "p_off": (g["p_end"] - g["qrs_onset"]) if ok_p else np.nan,
            "qrs_dur": qrs if 40 <= qrs <= 250 else np.nan, "qt": qt if 200 <= qt <= 750 else np.nan}


def qrs_onset_offset(mb: np.ndarray, qrs_ms: float) -> float:
    """Offset of the QRS onset relative to the R peak on the median beat (points)."""
    if not np.isfinite(qrs_ms) or not np.isfinite(mb).all():
        return np.nan
    d = int(round(qrs_ms * MS))
    sv = np.abs(np.diff(mb, axis=1)).sum(axis=0)                 # Length 399; sv[t] corresponds to t→t+1
    c = np.cumsum(np.concatenate([[0.0], sv]))
    starts = np.arange(max(PRE - d, 0), PRE + 1)                 # Window [s, s+d] contains the R peak (index PRE)
    starts = starts[starts + d <= len(sv)]
    if not len(starts):
        return np.nan
    energy = c[starts + d] - c[starts]
    return float(starts[int(np.argmax(energy))] - PRE)


def phase_labels(r: np.ndarray, mb: np.ndarray, m: dict) -> tuple[np.ndarray, dict]:
    """Returns the [T] int8 segment labels and the parts that used fixed offsets (qrs, p, t)."""
    lab = np.zeros(T, dtype=np.int8)
    iv = machine_intervals(m)
    used = {"qrs": False, "p": False, "t": False}
    if len(r) < 2:
        return lab, {"qrs": True, "p": True, "t": True, "no_beats": True}
    delta = qrs_onset_offset(mb, iv["qrs_dur"])
    if np.isfinite(delta):
        on, off = delta, delta + iv["qrs_dur"] * MS
    else:
        on, off, used["qrs"] = FALLBACK_MS["qrs_on"] * MS, FALLBACK_MS["qrs_off"] * MS, True
    if np.isfinite(iv["p_on"]):
        p_on, p_off = on + iv["p_on"] * MS, on + iv["p_off"] * MS
    else:
        p_on, p_off, used["p"] = FALLBACK_MS["p_on"] * MS, FALLBACK_MS["p_off"] * MS, True
    if np.isfinite(iv["qt"]):
        t_off = on + iv["qt"] * MS
    else:
        t_off, used["t"] = FALLBACK_MS["t_off"] * MS, True
    rr = float(np.median(np.diff(r)))
    beats = np.concatenate([[r[0] - rr], r, [r[-1] + rr]])
    spans = {STT: (off, t_off), P: (p_on, p_off), QRS: (on, off)}
    for code in (STT, P, QRS):                                   # The painting order sets the priority on overlap
        a, b = spans[code]
        for k in beats:
            lo, hi = int(round(k + a)), int(round(k + b))
            lo, hi = max(lo, 0), min(hi, T - 1)
            if hi >= lo:
                lab[lo:hi + 1] = code
    used["no_beats"] = False
    return lab, used


def delineate(x: np.ndarray, m: dict) -> dict:
    """x: [12, T] z-scored waveform; m: machine measurements of this ECG."""
    x = np.asarray(x, dtype=np.float64)
    r, lead = r_peaks(x)
    mb, n_full = median_beat(x, r)
    lab, used = phase_labels(r, mb, m)
    return {"r": r, "lead": lead, "median_beat": mb, "n_full_beats": n_full, "labels": lab, **{f"fallback_{k}": v for k, v in used.items()}}
