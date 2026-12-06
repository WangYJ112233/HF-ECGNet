"""Constants for the MIMIC-IV cohorts, data splits, comparator model variables and mortality analysis."""
from __future__ import annotations

import config as C

ROOT = C.ROOT
V2 = C.OUT / "2_core"
S07 = V2 / "07_cohorts"              # All ECG–echocardiogram pairs, LVEF labels, IDs and counts of each cohort
S08 = V2 / "08_registry"             # Held-out patient list, cross-validation folds and dataset splits
S09 = V2 / "09_clinical"             # Variables of the comparator models (laboratory tests, comorbidities, machine measurements)
S10 = V2 / "10_cache"                # Waveform quality control and float16 waveform cache
S11 = V2 / "11_fit"                  # Comparator models for the mortality endpoints
S12 = V2 / "12_echonext"             # EchoNext waveform cache
S22 = V2 / "22_mortality_evaluation"  # HF-ECGNet-Mort combination parameters, thresholds and predictions for each set
S27 = V2 / "27_mortality_statistics"
S29 = V2 / "29_attribution"          # Waveform attribution of HF-ECGNet-Mort

# ---------- Splits and folds (use only the hash of subject_id, no outcome) ----------
FOLD_SALT = "v2-fold"
SPLIT_SALT = "v2-split"
N_FOLDS = 5
NEWCOMER_SPLIT = (0.70, 0.85)        # u<0.70 train; <0.85 validation; otherwise new_test

# ---------- ECG–echocardiogram pairing ----------
PAIR_HOURS = 24.0                    # |ECG−echocardiogram| ≤24 hours
ECHO_WINDOW_DAYS = 365               # Heart failure index pairing: echocardiogram within [admission − 365 days, discharge]

MORT_MULTI_HOURS = 72                # Mortality training: all ECGs within 72 hours in the admission that contains the baseline ECG

# ---------- Variables of the comparator models ----------
LAB_ITEMS = {  # Blood items; consistent with BLOOD_RULE of Step 01 (fluid=Blood, label is exactly the analyte)
    "Hb": [50811, 51222, 51640], "Cr": [50912, 52024, 52546], "Na": [50824, 50983, 52455, 52623],
    "BUN": [51006, 52647], "K": [50971, 52610, 50822, 52452], "Cl": [50902, 52535, 50806, 52434],
    "Glucose": [50931, 52569, 50809, 52027], "WBC": [51301, 51300, 51755, 51756], "PLT": [51265, 53189],
    "Albumin": [50862, 53085]}
LAB_RANGES = {"Hb": (1, 25), "Cr": (0.05, 30), "Na": (90, 190), "BUN": (1, 300), "K": (1, 12), "Cl": (50, 150),
              "Glucose": (10, 2500), "WBC": (0.05, 500), "PLT": (1, 2500), "Albumin": (0.5, 7)}
COMORBIDITIES = ("Stroke", "COPD", "Cancer")
EFFECT_V1 = ["age", "sex_male", "Na", "BUN", "Hb", "Cr", "AF_AFL", "Stroke", "COPD", "Cancer"]
CLIN_E = EFFECT_V1 + ["K", "Cl", "Glucose", "WBC", "PLT"]
CLIN_E_ALB = CLIN_E + ["Albumin"]    # Supplementary analysis: main-analysis variables plus albumin
CONV_ECG = ["ecg_HR", "ecg_PR", "ecg_QRS", "ecg_QTc", "ecg_p_axis", "ecg_qrs_axis", "ecg_t_axis"]
CONV_ECG_REDUCED = ["ecg_HR", "ecg_PR", "ecg_QRS", "ecg_QTc"]   # EchoNext has only these four (QTc formula unknown)


# ---------- Statistics ----------
BOOT_REPS = 2000                     # Number of bootstrap replicates
THRESH_REPS = 1000                   # Number of threshold resamples
