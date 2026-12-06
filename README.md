# HF-ECGNet analysis code

Analysis code for the paper *Artificial Intelligence–Enhanced Electrocardiography to Detect Reduced Ejection Fraction and Predict Its
Trajectory and Prognosis in Heart Failure*. HF-ECGNet-EF identifies a left ventricular ejection fraction (LVEF) below 50% from a single
12-lead ECG; HF-ECGNet-Mort predicts all-cause death within 90 and 365 days.

The code covers every analysis based on the public data sets (MIMIC-IV and EchoNext), from the raw data to the cohorts, models,
predictions, statistics, figures and tables. It contains no data, no model weights and no patient-level results.

The paper also reports an external validation in a hospital cohort from China. That cohort and the code that handles it are not part of
this release, so figures and tables produced by this code contain the MIMIC-IV and EchoNext results only (see "Scope").

## Layout

| Part | Folder | Content |
|---|---|---|
| 1 | `src/pipeline/1_cohorts/` | Cohorts from MIMIC-IV, MIMIC-IV-ECG and MIMIC-IV-ECHO; ECG–echocardiogram pairing and LVEF labels (including interval and one-sided reports); mortality outcomes; data splits; clinical variables |
| 2 | `src/pipeline/2_qc_preprocessing/` | Outcome-blind waveform quality control; preprocessing (down-sampling, two-stage median-filter baseline removal, resampling, per-lead z-score) and model-input caches |
| 3 | `src/pipeline/3_models/` | HF-ECGNet architecture (`src/hflib/model.py`), self-supervised masked-reconstruction pretraining, supervised training, rule-based selection of the training configuration, ensembles of 10 networks, recalibration on the validation set; comparator models for the mortality endpoints |
| 4 | `src/pipeline/4_evaluation/` | Predictions in the test sets and in EchoNext; discrimination (AUROC/AUPRC), calibration, decision curves, operating points and bootstrap; conventional ECG models, clinical models and NT-proBNP as comparators; subgroup and sensitivity analyses; later change in LVEF; all-cause death |
| 5 | `src/pipeline/5_echonext/` | EchoNext: alignment check of the metadata, waveform preprocessing and caches (step 12); HF-ECGNet-EF predictions and statistics in EchoNext are steps 19 and 26 |
| 6 | `src/pipeline/6_waveform_analysis/` | Waveform attribution; Shapley decomposition across leads and wave segments; surrogate model; median beats, variational autoencoder and typical beats; 98 waveform measurements; waveform before a change in LVEF; ECG recovery score |
| 7 | `src/pipeline/7_figures_tables/` | Plot data (aggregates only), Table 1 and supplementary tables, all main and supplementary figures (R) |

Other folders:

- `src/config.py`, `src/config_core.py`, `src/config_ef.py`: paths and global constants (random seeds, salts for splits and folds, bootstrap
  repetitions, cut-offs, training recipe). Every script takes its paths from these files.
- `src/lib/`, `src/lib/core/`, `src/hflib/`: shared functions (data access, waveform quality control, network and training, comparator
  models and stacking, statistics, survival analysis, grouping of machine diagnostic statements, Shapley values).
- `tests/`: regression tests for the label rules, data splits, statistical functions and the consistency of generated outputs (tests that
  need outputs are skipped when the outputs do not exist).
- `environment/`: Python and R packages with versions.
- `run_pipeline.sh`: runs every step in order.

## Data

| Data | Access | File name under `raw/` |
|---|---|---|
| MIMIC-IV 3.1 (hosp and icu modules) | PhysioNet, credentialed access and data use agreement | `mimic_iv_3.1_clinical.zip` |
| MIMIC-IV-ECG 1.0 | PhysioNet, open access | `mimic_iv_ecg.zip` |
| MIMIC-IV-ECHO (structured measurements) | PhysioNet, credentialed access and data use agreement | `mimic_iv_echo_structured_measurement.csv.gz` |
| EchoNext 1.1.1 | PhysioNet, registration and data use agreement | `echonext_1.1.1.zip` |

Layout of the data root:

```
<data root>/
  raw/        raw data (table above)
  outputs/    outputs of the steps: 1_cohort/, 2_core/, 3_ef/, logs/, tables/
  figures/    data/ (aggregate plot data) and paper/ (figures)
```

## Environment

- Python 3.10; packages and versions in `environment/requirements.txt`. GPU steps use PyTorch with CUDA; the analyses were run on one
  NVIDIA RTX 4080.
- R 4.5.2; packages and versions in `environment/R_packages.txt` (figures and the Fine–Gray model).

## Running

```bash
export HFECGNET_DATA_ROOT=/path/to/data_root   # data root
export HFECGNET_PYTHON=python                   # optional, default: python
export HFECGNET_RSCRIPT=Rscript                 # optional, default: Rscript
bash run_pipeline.sh            # all steps
bash run_pipeline.sh 19         # start at step 19
```

A single step: `python src/pipeline/<part>/<number>_<name>.py [arguments]`. Each step reads only the outputs of earlier steps; the
docstring at the top of each script lists its inputs and outputs. Steps can be re-run and overwrite their outputs. When the outputs of
step 10 (MIMIC-IV waveform cache) or step 14 (HF-ECGNet-EF waveform cache) already exist, `run_pipeline.sh` skips step 10 and only checks
the existing cache in step 14; delete the output folder to rebuild a cache.

## Steps

The numbers give the order of execution. Steps 14–17 alternate (training and the stepwise selection of the training configuration), as
written in `run_pipeline.sh`. The column "GPU" marks the steps that need a GPU.

| Step | Script | Content | GPU | In the paper |
|---|---|---|---|---|
| 01 | `1_cohorts/01_mimic_clinical.py` | MIMIC-IV heart-failure admission cohort and clinical variables |  | Methods |
| 02 | `1_cohorts/02_mimic_ecg_echo_pairs.py` | Pairing of MIMIC-IV ECGs with echocardiographic LVEF (no more than 24 hours apart) |  | Methods |
| 03 | `1_cohorts/03_mortality_outcomes.py` | All-cause mortality outcomes with the baseline ECG as time zero |  | Methods |
| 04 | `1_cohorts/04_build_cohorts.py` | Build the analysis cohorts (before quality control) with harmonised clinical variables and units |  | Methods |
| 05 | `2_qc_preprocessing/05_waveform_qc.py` | Outcome-blind waveform quality control; writes the analysis cohorts |  | Supplementary Methods |
| 06 | `2_qc_preprocessing/06_waveform_cache.py` | Model-input caches (float16, [N, 12, 5000], standard lead order) and lead-order check |  | Supplementary Methods |
| 07 | `1_cohorts/07_cohorts_and_labels.py` | LVEF labels (including the handling of interval reports), all ECG–echocardiogram pairs and heart-failure baseline pairs |  | Supplementary Methods |
| 08 | `1_cohorts/08_splits_and_folds.py` | Held-out patient registry, cross-validation folds and dataset splits (IDs only; no outcome is read) |  | Supplementary Methods |
| 09 | `1_cohorts/09_clinical_variables.py` | Variables for the comparator models: clinical variables and routine machine ECG measurements (no outcome is read) |  | Supplementary Methods |
| 10 | `2_qc_preprocessing/10_qc_and_cache.py` | Waveform quality control and cache (without reading outcomes) |  | Supplementary Methods |
| 11 | `3_models/11_fit_mortality_comparators.py` | Comparator models for the mortality endpoints (mortality training set only; CPU) |  | Figure 5, Table S9 |
| 12 | `5_echonext/12_echonext_preprocessing.py` | EchoNext preprocessing and waveform cache |  | Supplementary Methods |
| 13 | `1_cohorts/13_ef_cohorts.py` | Dataset splits, training pools and evaluation sets for HF-ECGNet-EF |  | Supplementary Methods |
| 14 | `2_qc_preprocessing/14_ef_cache.py` | Waveform caches for HF-ECGNet-EF (supervised and pretraining caches) |  | Supplementary Methods |
| 15 | `3_models/15_pretrain.py` | Self-supervised masked-reconstruction pretraining (waveforms only, no labels) | yes | Methods, Supplementary Methods |
| 16 | `3_models/16_fit_ef_model.py` | Cross-validated training of HF-ECGNet-EF and the comparator models (training set only) | yes | Table S1 |
| 17 | `3_models/17_ef_model_selection.py` | Selection of the HF-ECGNet-EF training configuration on out-of-fold predictions by a fixed rule |  | Table S1 |
| 18 | `3_models/18_ef_recalibration.py` | Recalibration of HF-ECGNet-EF and the 90%-sensitivity threshold, fitted on the validation set | yes | Methods |
| 19 | `4_evaluation/19_predict_ef_test_sets.py` | HF-ECGNet-EF predictions in the test sets and the external validation set | yes | Figure 2, Table S4 |
| 20 | `4_evaluation/20_lvef_clinical_models.py` | LVEF clinical model with 6 variables |  | Table S4C |
| 21 | `3_models/21_fit_mortality_model.py` | Training of HF-ECGNet-Mort: waveform cache, selection of the training configuration and final ensemble (mortality training set only) | yes | Table S1, Figure 5 |
| 22 | `4_evaluation/22_evaluate_mortality_model.py` | Evaluation of HF-ECGNet-Mort: fit the combination parameters and thresholds on the validation set, then score the test sets | yes | Figure 5 |
| 23 | `1_cohorts/23_clinical_candidates.py` | Candidate variables for the clinical models (no outcome is read) |  | — |
| 24 | `4_evaluation/24_clinical_screening.py` | Variable screening for the clinical models |  | Figure S3 |
| 25 | `4_evaluation/25_comparators.py` | Comparator models: conventional ECG model, clinical model and their combinations with the ECG |  | Figure 2B, Table S2, Table S4 |
| 26 | `4_evaluation/26_ef_statistics.py` | Statistics for HF-ECGNet-EF: AUROC/AUPRC, paired differences, primary contrast, calibration, operating points and secondary cut-offs |  | Figure 2, Table S4 |
| 27 | `4_evaluation/27_mortality_statistics.py` | Statistical analysis of the mortality endpoints: AUROC/AUPRC, paired differences, Holm adjustment, calibration, decision curves, operating points, survival curves, sensitivity analyses and subgroups |  | Figure 5, Table S9 |
| 28 | `7_figures_tables/28_mortality_figure_data.py` | Plot data for the mortality analysis (aggregates only; cells with fewer than 10 patients are not exported) |  | Figure 5, Table S9 |
| 29 | `6_waveform_analysis/29_mortality_attribution.py` | Waveform attribution for HF-ECGNet-Mort (Integrated Gradients and lead occlusion) | yes | — |
| 30 | `7_figures_tables/30_ef_figure_data.py` | Plot data for the paper (LVEF part) |  | Figure 2, Figure 3 |
| 31 | `6_waveform_analysis/31_ef_attribution.py` | Waveform attribution for HF-ECGNet-EF | yes | — |
| 32 | `4_evaluation/32_encounter_spectrum.py` | Performance of HF-ECGNet-EF across encounter populations | yes | Table S5, Figure 2F |
| 33 | `6_waveform_analysis/33_shapley.py` | Exact Shapley decomposition across leads and wave segments | yes | Figure 4A–B |
| 34 | `6_waveform_analysis/34_known_findings.py` | HF-ECGNet-EF and known ECG findings: surrogate model and subgroups by machine interpretation |  | Figure 2D, Figure S6 |
| 35 | `6_waveform_analysis/35_average_beats.py` | Average beats by classification result |  | — |
| 36 | `4_evaluation/36_ntprobnp.py` | Comparisons in patients with an NT-proBNP measurement |  | Figure S5 |
| 37 | `4_evaluation/37_output_and_lvef_change.py` | Relation of the HF-ECGNet-EF output to LVEF and NT-proBNP, and to later change in LVEF |  | Figure 3A–C, Table S6 |
| 38 | `6_waveform_analysis/38_median_beats.py` | 12-lead median beats of each set |  | — |
| 39 | `6_waveform_analysis/39_beat_autoencoder.py` | Variational autoencoder of median beats and typical beats along the HF-ECGNet-EF output | yes | Figure 4C |
| 40 | `6_waveform_analysis/40_beat_features.py` | The 98 waveform measurements on the median beat and the waveform-measurement models |  | Figure 4D, Table S8 |
| 41 | `6_waveform_analysis/41_waveform_before_change.py` | Waveform before a change in LVEF category |  | Figure 4E, Table S6C |
| 42 | `6_waveform_analysis/42_waveform_subtypes.py` | Waveform subtypes of ECGs classified as positive |  | — |
| 43 | `6_waveform_analysis/43_beyond_measurements.py` | Information used by HF-ECGNet-EF beyond the waveform measurements | yes | — |
| 44 | `6_waveform_analysis/44_targeted_measurements.py` | Additional waveform measurements |  | — |
| 45 | `6_waveform_analysis/45_recovery_score.py` | ECG recovery score and later LVEF recovery |  | Figure 3D–E, Figure 4F, Table S7 |
| 46 | `4_evaluation/46_km_tertile_hr.py` | Hazard ratios between the three groups of the 365-day survival curves |  | Figure 5C |
| 47 | `7_figures_tables/47_table1.py` | Table 1 and baseline characteristics of the mortality analysis populations |  | Table 1, Table S3 |
| 48 | `4_evaluation/48_subgroup_contrasts.py` | Paired ΔAUROC in the subgroup and sensitivity analyses |  | Figure S4 |
| 49 | `4_evaluation/49_mortality_auprc_contrasts.py` | Death: paired ΔAUPRC of the clinical + ECG model minus the clinical model |  | Table S9 |
| 50 | `4_evaluation/50_lvef_change_sensitivity.py` | Later change in LVEF: sensitivity analyses for competing risk, interval censoring and follow-up echocardiograms |  | — |
| 51 | `4_evaluation/51_demographic_subgroups.py` | Sex, age and race subgroups and calibration by sex |  | Figure S4A |
| 50b | `4_evaluation/50b_finegray.R` | Fine–Gray model called by step 50 (R) |  | — |
| 52 | `7_figures_tables/52_draw_paper_figures.R` | Main figures (style in `paper_style.R`; supplementary figures are drawn by steps 53 and 54) |  | Figures 1–5 |
| 53 | `7_figures_tables/53_draw_paper_supplement_1.R` | Supplementary figures, part 1 |  | Figures S2, S4, S5 |
| 54 | `7_figures_tables/54_draw_paper_supplement_2.R` | Supplementary figures, part 2 |  | Figures S3, S6, S7 |
| 55 | `7_figures_tables/55_make_table1.py` | Markdown of Table 1 and Table S3 |  | Table 1, Table S3 |
| 56 | `7_figures_tables/56_make_comparator_tables.py` | Markdown of the comparator-model tables, from the outputs of step 25 |  | Table S2, Table S4A, Table S4C |

Steps marked "—" are used by other steps or support statements in the text; their results are not shown as a separate figure or table.
The numbers in Tables S1 and S5–S9 are taken from the output files of the steps listed for them.

## Model columns in the prediction tables

| Column | Model |
|---|---|
| `ecg_v3` (`ecg_v3_recal`) | HF-ECGNet-EF (probability after recalibration on the validation set) |
| `ecg_v2` (`ecg_v2_recal`) | HF-ECGNet-Mort, in the mortality prediction tables |
| `clin_clin_e` | Clinical model for death (15 variables) |
| `fusion_v2` | Clinical + ECG model for death (stacking of HF-ECGNet-Mort and the clinical model) |
| `clinical`, `clin_ecg` | Clinical model and clinical + ECG model for LVEF |
| `conv_full`, `conv_meas`, `conv_reduced` | Conventional ECG model with machine diagnostic statements; with measurements only; with the 4 measurements available in EchoNext |
| `age_sex`, `age_sex_v2` | Age–sex model (LVEF, death) |

The column names are fixed names in the data; the statistics and figure scripts read the tables by these names.

## File names of the supplementary figures

| Paper | File name | Drawn by |
|---|---|---|
| Figure S2 | `figure_s2_architecture_labels` | step 53 |
| Figure S3 | `figure_s3_clinical_variables` | step 54 |
| Figure S4 | `figure_s4_subgroups_sensitivity` | step 53 |
| Figure S5 | `figure_s5_ntprobnp` | step 53 |
| Figure S6 | `figure_s6_known_findings` | step 54 |
| Figure S7 | `figure_s7_mortality` | step 54 |

Figure S1 of the paper (the web page) is not produced by this code. The other supplementary figure files are not shown in the paper.

## Scope

- The external hospital cohort reported in the paper is not part of this release. Panels, rows and columns for that cohort are therefore
  absent from the figures and tables produced by this code; everything shown for MIMIC-IV and EchoNext is computed as in the paper.
- The paper compares HF-ECGNet-EF with EchoNext-Mini (Figure 2B, Table S4B) using the official EchoNext-Mini weights published with the
  EchoNext data set (repository PierreElias/IntroECG). That comparison is not part of this release; the HF-ECGNet-EF predictions it uses
  are those of step 19.
- The primary contrasts for death (clinical + ECG model minus clinical model) were Holm-adjusted in the paper over six contrasts, two of
  which come from the external cohort. This code adjusts over the four MIMIC-IV contrasts, so its adjusted P values differ from the paper.
- The candidate variables of the clinical models (step 23) are a fixed list; it was fixed as the variables recorded in both MIMIC-IV and
  the external cohort.
- Results that depend on model fitting (network training, tree-based learners) are reproducible up to the numerical differences between
  hardware and library builds.

## Outputs and privacy

- `figures/data/` holds aggregates only (points of ROC curves, group counts, statistics); cells with fewer than 10 patients are not
  exported. The figure scripts read these files; a few supplementary panels also read the prediction tables to draw distributions.
- Patient-level files (prediction tables, caches) are written under `outputs/` only and must not be redistributed.

## License and citation

The code is released under the MIT License (see `LICENSE`). The data sets are governed by their own data use agreements and are not
covered by this license.

Repository: https://github.com/WangYJ112233/HF-ECGNet

Citation: to be added on publication.
