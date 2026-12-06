"""All constants of HF-ECGNet-EF (modules, columns and directories are tagged v3 in the code). The primary endpoint is LVEF<50%.
Constants for the MIMIC-IV cohorts and splits are imported from config_core.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
import config as C  # noqa: E402
import config_core as V  # noqa: E402

ROOT = C.ROOT
V3 = C.OUT / "3_ef"
S13 = V3 / "13_cohorts"      # Splits, training pool, IDs of the evaluation sets and subsets
S14 = V3 / "14_cache"        # WFDB decoding (−32768 recorded as missing), QC, two preprocessing caches, pretraining cache
S15 = V3 / "15_pretrain"     # Self-supervised pretraining
S16 = V3 / "16_fit"          # Fold models of the sequential selection and comparator models
S17 = V3 / "17_selection"       # Stage-by-stage configuration selection by rule
S18 = V3 / "18_recalibration"         # Validation-set recalibration, thresholds and manifest
S19 = V3 / "19_predictions"      # Predictions for each evaluation set
S26 = V3 / "26_statistics"
LOGS = V3 / "logs"
PROTOCOL = V3 / "protocol_ef.md"

# ---------- Splits (use only the hash of the ID) ----------
SPLIT_SALT = "v3-split|20261112"
FOLD_SALT = "v3-fold|20261112"
MONITOR_SALT = "v3-pretrain-monitor|20261112"
SPLIT_CUTS = (0.70, 0.85)    # u<0.70 train; <0.85 validation; otherwise test (patients with a heart failure code only)
N_FOLDS = 5
MONITOR_FRACTION = 0.02      # Hash slice of the pretraining patients used only to monitor the reconstruction loss

# ---------- Training-pool windows (maximum interval between ECG and echocardiogram) ----------
WINDOWS = {"24h": 24.0, "7d": 168.0, "14d": 336.0}
EVAL_PAIR_HOURS = 24.0       # ECG–echocardiogram interval of the evaluation sets is ±24 h

# ---------- Candidates and rules ----------
K_MULTI = 4                  # Stage 2 candidate: maximum number of ECGs drawn per patient per epoch
E_BASE = 8
E_GRID = (2, 4, 8, 16)       # Stage 6 candidates: number of training epochs
SEEDS = (1, 2)               # Seed 2 is used only for the final configuration
TORCH_SEED_BASE = 20261112
TIE_MARGIN = 0.003           # AUROC difference treated as a tie by rules R-W (window) and R-E (epochs); adoption margin of rule R-ADD (adding a component)
NI_MARGIN = -0.003           # Rule R-NI: non-inferiority margin for unified preprocessing
BASE = {"W": "24h", "K": 1, "reg": 0, "prep": "std", "pre": 0, "E": E_BASE}
STAGES = (1, 2, 3, 4, 5, 6)

# ---------- Interval-censored regression ----------
REG_CENTER, REG_SCALE = 55.0, 13.0     # Numeric LVEF of training patients: mean 55.1, standard deviation 13.1
REG_LAMBDA = 1.0
POINT_HALF_WIDTH_5 = 2.5               # Point value is a multiple of 5: reporting precision 5%
POINT_HALF_WIDTH_OTHER = 0.5           # Other integer point values
EF_CUTOFF = 50.0                       # Primary endpoint LVEF<50% (50 excluded)
LABEL = "y50"                          # Binary label column for training and evaluation (hflib.labels); y40 and y35 are secondary cut-offs

# ---------- Unified preprocessing (following the official EchoNext code) ----------
MEDIAN_KERNELS_250HZ = (51, 151)       # 0.2 s and 0.6 s
RESAMPLE = {"up": 2, "down": 1, "window": ("kaiser", 5.0), "padtype": "constant"}

# ---------- Masked-reconstruction pretraining ----------
PRETRAIN = {"mask_ratio": 0.5, "span": 128, "epochs": 8, "token_samples": 32}

# ---------- Training recipe (same for HF-ECGNet-EF and HF-ECGNet-Mort) ----------
RECIPE = {
    "architecture": "HF-ECGNet (unchanged)", "optimizer": "AdamW", "lr": 2e-4, "weight_decay": 1e-2, "dropout": .35,
    "batch_size": 64, "amp": "float16", "grad_clip": 1.0, "loss": "unweighted BCE",
    "schedule": "1 patient-epoch linear warm-up, then cosine to 0 over the remaining budget",
    "ema": "decay_t = min(0.999, (1+t)/(10+t)); parameters and buffers averaged; EMA weights are the final model",
    "early_stopping": None, "epoch_selection": None,
    "augmentation": "circular shift U{-100..100} samples; baseline wander (per-lead amplitude U(0,.04), f U(.05,.5) Hz, phase U(0,2pi)); "
                    "Gaussian noise SD .008; p=.05 one lead zeroed; clip +-12; no gain after z-scoring; applied on GPU",
    "sampling": "patient-level: one uniformly drawn eligible ECG per patient per epoch",
    "cudnn": "deterministic (G0: deterministic 0.545 vs benchmark 0.479 ms/ECG-pass, ratio 1.14 < 1.5)",
}
BATCH = RECIPE["batch_size"]

# ---------- Statistics ----------
BOOT_REPS = 2000
THRESH_REPS = 1000
BOOT_SEED = 20260806
PYTHON = C.PYTHON
RSCRIPT = C.RSCRIPT


def config_name(cfg: dict) -> str:
    return f"W{cfg['W']}_K{cfg['K']}_reg{cfg['reg']}_{cfg['prep']}_pre{cfg['pre']}_E{cfg['E']}"
