"""Weighted combination of an ECG probability and a clinical-model probability on the log-odds scale."""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

EPS = 1e-6


def fuse(p_ecg, p_clinical, w):
    return expit(w * logit(np.clip(p_ecg, EPS, 1 - EPS)) + (1 - w) * logit(np.clip(p_clinical, EPS, 1 - EPS)))
