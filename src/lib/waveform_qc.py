"""Waveform quality control metrics: use only the waveform in physical units (mV), without reading EF or mortality labels; the decision rules are in Step 05."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

FS = 500
N_SAMPLES = 5000
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
RHYTHM_LEADS = [1, 6, 10]  # II, V1, V5; P waves not required

QRS_SOS = butter(3, [5.0, 20.0], btype="bandpass", fs=FS, output="sos")
FREQ = np.fft.rfftfreq(N_SAMPLES, d=1.0 / FS)
WINDOW = np.hanning(N_SAMPLES).astype("float32")
# The frequency-band thresholds are for quality assessment of the raw waveform; the spectral analysis here is not training waveform preprocessing.
FREQ_MASKS = {
    "den": (FREQ >= 0.1) & (FREQ <= 100.0),
    "diagnostic": (FREQ >= 0.1) & (FREQ <= 40.0),
    "baseline": (FREQ >= 0.1) & (FREQ < 0.7),
    "qrs": (FREQ >= 5.0) & (FREQ <= 20.0),
    "high": (FREQ > 40.0) & (FREQ <= 100.0),
    "line": ((FREQ >= 49.0) & (FREQ <= 51.0)) | ((FREQ >= 59.0) & (FREQ <= 61.0)),
}


def _ratios(waveform_mv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    centered = waveform_mv - waveform_mv.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centered * WINDOW[None, :], axis=1)
    power = np.square(np.abs(spectrum), dtype="float64")
    eps = np.finfo("float64").eps
    den = power[:, FREQ_MASKS["den"]].sum(axis=1) + eps
    diagnostic = power[:, FREQ_MASKS["diagnostic"]].sum(axis=1) + eps
    # Wander/QRS use the 0.1–40 Hz energy as denominator; high-frequency/powerline use the 0.1–100 Hz energy.
    baseline = power[:, FREQ_MASKS["baseline"]].sum(axis=1) / diagnostic
    qrs = power[:, FREQ_MASKS["qrs"]].sum(axis=1) / diagnostic
    high = power[:, FREQ_MASKS["high"]].sum(axis=1) / den
    line = power[:, FREQ_MASKS["line"]].sum(axis=1) / den
    return baseline, qrs, high, line


# Among II/V1/V5, pick the lead with the highest QRS energy ratio, detect energy peaks, and measure consistency by correlation with the beat template.
def _qrs_metrics(waveform_mv: np.ndarray, qrs_ratio: np.ndarray) -> dict:
    candidates = np.asarray(RHYTHM_LEADS, dtype=int)
    lead = int(candidates[np.argmax(qrs_ratio[candidates])])
    filtered = sosfiltfilt(QRS_SOS, waveform_mv[lead]).astype("float64")
    scale = np.median(np.abs(filtered - np.median(filtered))) * 1.4826
    if not np.isfinite(scale) or scale < 1e-6:
        return {"qrs_best_lead": LEADS[lead], "qrs_peak_count": 0,
                "qrs_median_template_correlation": 0.0, "qrs_peak_prominence_ratio": 0.0}
    z = filtered / scale
    # Square the standardized band-pass signal and apply a 50-point (100 ms) moving average to build the QRS detection energy envelope.
    energy = np.convolve(z * z, np.ones(50, dtype="float64") / 50.0, mode="same")
    median = float(np.median(energy))
    mad = float(np.median(np.abs(energy - median)) * 1.4826)
    height = max(float(np.quantile(energy, 0.75)), median + 1.5 * mad)
    prominence = max(0.5 * mad, 0.05)
    peaks, properties = find_peaks(
        energy, distance=int(0.25 * FS), height=height, prominence=prominence
    )
    peaks = peaks[(peaks >= 150) & (peaks < N_SAMPLES - 200)]
    if len(peaks) == 0:
        return {"qrs_best_lead": LEADS[lead], "qrs_peak_count": 0,
                "qrs_median_template_correlation": 0.0, "qrs_peak_prominence_ratio": 0.0}
    # Take 150 points before and 200 points after each detected peak; compare with the median beat template after mean removal and unit-norm scaling.
    beats = np.stack([filtered[p - 150:p + 200] for p in peaks])
    beats = beats - beats.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(beats, axis=1, keepdims=True)
    beats = beats / np.maximum(norms, 1e-8)
    template = np.median(beats, axis=0)
    template = template / max(float(np.linalg.norm(template)), 1e-8)
    correlations = beats @ template
    prominences = properties.get("prominences", np.asarray([], dtype=float))
    return {
        "qrs_best_lead": LEADS[lead],
        "qrs_peak_count": int(len(peaks)),
        "qrs_median_template_correlation": float(np.median(correlations)),
        "qrs_peak_prominence_ratio": float(np.median(prominences) / max(median, 1e-8))
        if len(prominences) else 0.0,
    }


# Check the [12,5000] shape, finite values, amplitude and spectral/QRS metrics; anomalies are written to the audit dictionary for later exclusion.
def inspect_waveform(cohort: str, record_key: str, waveform: np.ndarray) -> dict:
    result = {
        "cohort": cohort, "record_key": record_key, "decoder_success": True,
        "shape_valid": False, "finite_values": False, "decoder_error": "",
    }
    try:
        x = np.asarray(waveform, dtype="float32")
        result["shape_valid"] = x.shape == (12, N_SAMPLES)
        result["finite_values"] = bool(np.isfinite(x).all())
        if not result["shape_valid"] or not result["finite_values"]:
            return result
        lead_std = x.std(axis=1)
        robust_range = np.percentile(x, 99, axis=1) - np.percentile(x, 1, axis=1)
        flat_fraction = (np.abs(np.diff(x, axis=1)) < 1e-7).mean(axis=1)
        extreme_fraction = (np.abs(x) > 5.0).mean(axis=1)
        baseline, qrs, high, line = _ratios(x)
        result.update({
            "min_lead_std_mv": float(lead_std.min()),
            "max_lead_std_mv": float(lead_std.max()),
            "min_lead_p99_p1_mv": float(robust_range.min()),
            "max_lead_p99_p1_mv": float(robust_range.max()),
            "max_lead_flat_diff_fraction": float(flat_fraction.max()),
            "max_lead_extreme_abs_gt5mv_fraction": float(extreme_fraction.max()),
            "whole_record_extreme_abs_gt5mv_fraction": float((np.abs(x) > 5.0).mean()),
            "median_baseline_power_ratio": float(np.median(baseline)),
            "max_baseline_power_ratio": float(np.max(baseline)),
            "median_qrs_power_ratio": float(np.median(qrs)),
            "min_qrs_power_ratio": float(np.min(qrs)),
            "median_high_frequency_power_ratio": float(np.median(high)),
            "max_high_frequency_power_ratio": float(np.max(high)),
            "median_line_power_ratio": float(np.median(line)),
            "max_line_power_ratio": float(np.max(line)),
        })
        for index, lead in enumerate(LEADS):
            result[f"{lead}_std_mv"] = float(lead_std[index])
            result[f"{lead}_robust_range_mv"] = float(robust_range[index])
            result[f"{lead}_flat_fraction"] = float(flat_fraction[index])
            result[f"{lead}_baseline_ratio"] = float(baseline[index])
            result[f"{lead}_qrs_ratio"] = float(qrs[index])
            result[f"{lead}_high_frequency_ratio"] = float(high[index])
            result[f"{lead}_line_ratio"] = float(line[index])
        result.update(_qrs_metrics(x, qrs))
        return result
    except Exception as error:
        result["decoder_success"] = False
        result["decoder_error"] = f"{type(error).__name__}: {error}"
        return result


