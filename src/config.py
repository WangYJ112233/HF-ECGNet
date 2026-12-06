"""Global configuration: raw data locations, output directories and global constants. All scripts take their paths from here.

The data root is given by the environment variable HFECGNET_DATA_ROOT (this code directory when unset); it should contain raw/ (raw data, see README),
models/, outputs/ and figures/; the last three are created by the pipeline.
"""
import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent                      # The src/ directory containing this file
PIPELINE = SRC / "pipeline"                                 # Step scripts of the seven parts: pipeline/<part>/<number>_<name>.py
ROOT = Path(os.environ.get("HFECGNET_DATA_ROOT", SRC.parent)).resolve()
RAW = ROOT / "raw"  # Directory of symbolic links; see README for the real file locations
MODELS = ROOT / "models"
REFERENCE = ROOT / "reference"
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
FIG_MAIN = FIG / "main"      # Paper figures (PNG + PDF)
FIG_DATA = FIG / "data"      # Aggregated data for plotting

# Raw inputs (read-only)
MIMIC_CLINICAL_ZIP = RAW / "mimic_iv_3.1_clinical.zip"
MIMIC_ECG_ZIP = RAW / "mimic_iv_ecg.zip"
MIMIC_ECHO_CSV = RAW / "mimic_iv_echo_structured_measurement.csv.gz"
ECHONEXT_ZIP = RAW / "echonext_1.1.1.zip"

MIMIC_CLINICAL_PREFIX = "mimic-iv-3.1"
MIMIC_ECG_DATASET = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0"

# Output directory of each stage
S01 = OUT / "1_cohort" / "01_mimic_clinical"
S02 = OUT / "1_cohort" / "02_mimic_ecg_echo_pairs"
S03 = OUT / "1_cohort" / "03_mortality_outcomes"
S04 = OUT / "1_cohort" / "04_cohorts"
S05 = OUT / "1_cohort" / "05_waveform_qc"
S06 = OUT / "1_cohort" / "06_waveform_cache"
AUDIT = OUT / "1_cohort" / "audit"  # Lead-order audit of Step 06
LOGS = OUT / "logs"

SEED = 20260806
SEEDS = [2026, 2027, 2028]
HORIZONS = (30, 60, 90, 365)
# MIMIC-IV 3.1 documentation: out-of-hospital dates of death are covered up to 1 year after the last discharge; later deaths are censored
MIMIC_DOD_COVERAGE_DAYS = 365
FS = 500
N_SAMPLES = 5000
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FEATURES = ["age", "sex_male", "Hb", "Cr", "Na", "AF_AFL"]
TASKS = {
    "phenotype_ef40": {"target": "hf_ef40", "stem": "phenotype", "label": "LVEF<=40%"},
    "mortality_90d": {"target": "mortality_90d", "stem": "mortality", "label": "90-day mortality"},
    "mortality_365d": {"target": "mortality_365d", "stem": "mortality", "label": "365-day mortality"},
}
ID_MIMIC = "subject_id"
PYTHON = os.environ.get("HFECGNET_PYTHON", sys.executable)
RSCRIPT = os.environ.get("HFECGNET_RSCRIPT", "Rscript")


def step_path(stem: str) -> Path:
    """Find a step script by file name (without .py) in the part directories under pipeline/."""
    path, = PIPELINE.glob(f"*/{stem}.py")
    return path
