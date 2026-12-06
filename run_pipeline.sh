#!/usr/bin/env bash
# Run the whole analysis from the raw data. Steps run in numerical order; steps marked GPU need CUDA.
# Usage:
#   export HFECGNET_DATA_ROOT=/path/to/data_root     # contains raw/ (see README); outputs/ and figures/ are created by the pipeline
#   bash run_pipeline.sh [first step to run, default 1]
# Optional: HFECGNET_PYTHON and HFECGNET_RSCRIPT select the Python and Rscript executables (default: python and Rscript on PATH).
# The caches of step 10 (MIMIC-IV waveforms) and step 14 (HF-ECGNet-EF waveforms) are built once: when they exist, step 10 is skipped
# and step 14 only checks the existing cache.
set -euo pipefail
cd "$(dirname "$0")"
PY=${HFECGNET_PYTHON:-python}
RS=${HFECGNET_RSCRIPT:-Rscript}
ROOT=${HFECGNET_DATA_ROOT:-$(pwd)}
OUT="$ROOT/outputs"
LOG="$OUT/logs"
mkdir -p "$LOG"
FROM=$(printf "%02d" "$((10#${1:-1}))")                      # first step, zero-padded
FORCE=0                                                       # 1 = run regardless of the first step (for groups of alternating steps)
go() { [[ "${1:0:2}" > "$FROM" || "${1:0:2}" == "$FROM" ]]; }   # step number is not below the first step
script() { ls src/pipeline/*/"$1".py; }                       # find the part folder of a step by its file name
step() {  # step <script name> [arguments]
  [[ $FORCE == 1 ]] || go "$1" || return 0
  local tag="${*:2}"; tag=${tag//--/}; tag=${tag// /_}
  local log="$LOG/$1${tag:+_$tag}.log"
  echo "$(date '+%F %T') $1 ${*:2}" | tee -a "$LOG/run.out"
  "$PY" -B "$(script "$1")" "${@:2}" > "$log" 2>&1 || { echo "FAILED: $1, see $log"; exit 1; }
}

# ---- Parts 1 and 2: cohorts, ECG-echocardiogram pairing, LVEF labels, mortality outcomes, data splits, clinical variables,
#      waveform quality control and caches
for s in 01_mimic_clinical 02_mimic_ecg_echo_pairs 03_mortality_outcomes 04_build_cohorts 05_waveform_qc 06_waveform_cache \
         07_cohorts_and_labels 08_splits_and_folds 09_clinical_variables; do
  step "$s"
done
if [ -f "$OUT/2_core/10_cache/mimic_v2_float16.npy" ]; then
  { go 10 && echo "$(date '+%F %T') 10_qc_and_cache: output exists, skipped" | tee -a "$LOG/run.out"; } || true
else
  step 10_qc_and_cache
fi
step 11_fit_mortality_comparators                             # comparator models for death (CPU)
step 12_echonext_preprocessing                                # EchoNext waveform cache

# ---- HF-ECGNet-EF: splits, caches, stepwise selection of the training configuration, pretraining, final ensemble,
#      recalibration and predictions
step 13_ef_cohorts
if [ -f "$OUT/3_ef/14_cache/sup_index.csv.gz" ]; then step 14_ef_cache --check; else step 14_ef_cache; fi
if go 17; then                                                # steps 14-17 alternate; the whole group is re-run when the first step falls inside it
  FORCE=1
  step 16_fit_ef_model --clinical
  for k in 1 2 3 4; do step 16_fit_ef_model --stage "$k"; step 17_ef_model_selection; done
  prep=$("$PY" -B -c "import json,os;d=json.load(open(os.path.join('$OUT','3_ef','17_selection','decisions_ef.json')));print([x for x in d['stages'] if x['stage']==4][0]['chosen'].split('_')[3])")
  step 14_ef_cache --pretrain "$prep"                         # pretraining cache with the preprocessing chosen at stage 4 (skipped if present)
  step 15_pretrain                                            # GPU
  for k in 5 6; do step 16_fit_ef_model --stage "$k"; step 17_ef_model_selection; done
  step 16_fit_ef_model --final                                # GPU
  step 17_ef_model_selection --verify
  FORCE=0
fi
for s in 18_ef_recalibration 19_predict_ef_test_sets 20_lvef_clinical_models; do step "$s"; done

# ---- HF-ECGNet-Mort: cache, selection of the training configuration, final ensemble (GPU) and evaluation
step 21_fit_mortality_model --cache
for k in 1 2 3 4; do step 21_fit_mortality_model --stage "$k"; done
step 21_fit_mortality_model --final
step 22_evaluate_mortality_model

# ---- Comparator models: candidate variables, variable screening, conventional ECG and clinical models
#      (adds the comparator columns to the prediction tables of steps 19 and 22)
for s in 23_clinical_candidates 24_clinical_screening 25_comparators; do step "$s"; done

# ---- Part 4: statistics and plot data; part 6: waveform analyses
for s in 26_ef_statistics 27_mortality_statistics 28_mortality_figure_data 29_mortality_attribution 30_ef_figure_data 31_ef_attribution; do step "$s"; done
for s in 32_encounter_spectrum 33_shapley 34_known_findings 35_average_beats 36_ntprobnp 37_output_and_lvef_change \
         38_median_beats 39_beat_autoencoder 40_beat_features 41_waveform_before_change 42_waveform_subtypes 43_beyond_measurements \
         44_targeted_measurements 45_recovery_score 46_km_tertile_hr 47_table1 48_subgroup_contrasts 49_mortality_auprc_contrasts \
         50_lvef_change_sensitivity 51_demographic_subgroups; do
  step "$s"
done

# ---- Part 7: figures and tables
echo "$(date '+%F %T') figures and tables" | tee -a "$LOG/run.out"
"$RS" src/pipeline/7_figures_tables/52_draw_paper_figures.R main > "$LOG/52_figures_main.log" 2>&1
"$RS" src/pipeline/7_figures_tables/53_draw_paper_supplement_1.R > "$LOG/53_figures_supplement_1.log" 2>&1
"$RS" src/pipeline/7_figures_tables/54_draw_paper_supplement_2.R > "$LOG/54_figures_supplement_2.log" 2>&1
"$PY" -B src/pipeline/7_figures_tables/55_make_table1.py --write > "$LOG/55_tables.log" 2>&1
"$PY" -B src/pipeline/7_figures_tables/56_make_comparator_tables.py > "$LOG/56_tables.log" 2>&1
echo "$(date '+%F %T') tests" | tee -a "$LOG/run.out"
"$PY" -B -m unittest discover -s tests 2>&1 | tail -3 | tee "$LOG/tests.log"
