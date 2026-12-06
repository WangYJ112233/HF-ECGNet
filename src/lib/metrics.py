"""Discrimination and operating-point metrics; thresholds are always derived from the MIMIC validation set and never re-selected in external cohorts."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score, roc_curve


def youden(y, p) -> float:
    fpr, tpr, t = roc_curve(y, p)
    keep = np.isfinite(t) & (t >= 0) & (t <= 1)
    return float(t[keep][np.argmax(tpr[keep] - fpr[keep])])


def sensitivity_threshold(y, p, target: float = 0.90) -> float:
    """Highest threshold t such that sensitivity is ≥ target when p≥t is called positive (operating point for screening).
    Called only on the MIMIC validation set."""
    fpr, tpr, t = roc_curve(y, p, drop_intermediate=False)
    keep = np.isfinite(t) & (tpr >= target)
    return float(t[keep].max())


def specificity_threshold(y, p, target: float = 0.90) -> float:
    """Lowest threshold t such that specificity is ≥ target when p≥t is called positive (operating point for confirmation/high-risk identification).
    Called only on the MIMIC validation set."""
    fpr, tpr, t = roc_curve(y, p, drop_intermediate=False)
    keep = np.isfinite(t) & (1 - fpr >= target)
    return float(t[keep].min())


def binary_metrics(y, p, threshold) -> dict:
    y, p = np.asarray(y, int), np.asarray(p, float)
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel()
    return {"n": len(y), "events": int(y.sum()), "event_rate": float(y.mean()),
            "auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)),
            "threshold": float(threshold), "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "ppv": tp / (tp + fp) if tp + fp else np.nan, "npv": tn / (tn + fn) if tn + fn else np.nan,
            "brier": float(brier_score_loss(y, p)), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
