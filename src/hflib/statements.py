"""Grouping of the MIMIC-IV-ECG machine diagnostic statements (report_0–report_17 in machine_measurements.csv) into categories.

Categories follow the primary categories of the AHA/ACCF/HRS list of ECG diagnostic statements (Mason et al., Circulation 2007); one 0/1 indicator per category.
Not included: overall interpretations (normal / abnormal / borderline ECG), technical notes (leads unsuitable for analysis, age not entered, etc.) and
"sinus rhythm" (normal rhythm, used as the reference).
The regular expressions of the 7 categories that define the "no major abnormality" subgroup (LBBB, RBBB, atrial fibrillation/flutter, left ventricular hypertrophy,
infarct, low voltage, pacing) are verbatim the same as the definitions in Step 34.
"""
from __future__ import annotations

import zipfile

import pandas as pd

import config as C

REPORT = [f"report_{i}" for i in range(18)]
# Key: (English display name, category in the list, regular expression)
CATEGORIES = {
    "lbbb": ("LBBB", "Intraventricular conduction", r"left bundle branch block|lbbb"),
    "rbbb": ("RBBB", "Intraventricular conduction", r"right bundle branch block|rbbb"),
    "af": ("Atrial fibrillation/flutter", "Supraventricular arrhythmia", r"atrial fibrillation|atrial flutter"),
    "lvh": ("LVH", "Chamber hypertrophy or enlargement", r"left ventricular hypertrophy|lvh"),
    "infarct": ("Infarct statement", "Myocardial infarction", r"infarct"),
    "lowvolt": ("Low QRS voltage", "Axis and voltage", r"low voltage|low qrs voltage"),
    "paced": ("Paced rhythm", "Pacemaker", r"pac(?:ed|ing)|pacemaker"),
    "st_t": ("ST-T changes", "ST segment and T wave", r"st-t|st changes|t wave|st depression|st elevation|st elev|st junctional|repol|t abnormalit|t changes|abnormal t,|abnrm t|t abnrm|st depr|myocardial ischemia|injury"),
    "pvc": ("Ventricular premature beats", "Ventricular arrhythmia", r"premature ventricular|ventricular premature|pvc|ventricular bigeminy|ventricular trigeminy|ventricular couplet|premature complexes, vent"),
    "lae": ("Left atrial abnormality", "Chamber hypertrophy or enlargement", r"left atrial (?:abnormality|enlargement)|biatrial|\blae\b"),
    "ivcd": ("IV conduction delay", "Intraventricular conduction", r"iv conduction defect|i\.v\. conduction|intraventricular conduction|ivcd|prolonged qrs duration"),
    "prwp": ("Poor R-wave progression", "Myocardial infarction", r"poor r wave progression"),
    "sinus_tachy": ("Sinus tachycardia", "Sinus node rhythm", r"sinus tachycardia"),
    "sinus_brady": ("Sinus bradycardia", "Sinus node rhythm", r"sinus bradycardia"),
    "sinus_arrhythmia": ("Sinus arrhythmia", "Sinus node rhythm", r"sinus arrhythmia"),
    "pac": ("Atrial premature beats", "Supraventricular arrhythmia", r"pac\(s\)|\bpacs\b|premature atrial|atrial premature|premature supraventricular|supraventricular premature|supraventricular bigeminy|supraventricular complexes|vent & supraven"),
    "sv_rhythm": ("Other supraventricular rhythm", "Supraventricular arrhythmia",
                  r"ectopic atrial|junctional|supraventricular (?:rhythm|tachycardia)|atrial tachycardia|atrial rhythm|wandering"),
    "v_rhythm": ("Ventricular rhythm", "Ventricular arrhythmia", r"idioventricular|ventricular tachycardia|ventricular rhythm"),
    "avb1": ("First-degree AV block or long PR", "Atrioventricular conduction", r"1st degree a-v block|first degree|prolonged pr"),
    "avb_high": ("Second- or third-degree AV block", "Atrioventricular conduction",
                 r"2nd degree|second degree|3rd degree|third degree|complete a-v block|complete heart block|mobitz|wenckebach|a-v dissociation|2:1 a-v block|high degree"),
    "short_pr": ("Short PR or pre-excitation", "Atrioventricular conduction", r"short pr|pre-excitation|preexcitation|wolff|wpw"),
    "fascicular": ("Fascicular block", "Intraventricular conduction", r"fascicular block|hemiblock"),
    "rsr": ("rSr' in V1", "Intraventricular conduction", r"rsr'"),
    "lad": ("Left axis deviation", "Axis and voltage", r"left axis deviation|leftward axis"),
    "rad": ("Right axis deviation", "Axis and voltage", r"right axis deviation|rightward axis"),
    "axis_ind": ("Indeterminate axis", "Axis and voltage", r"indeterminate (?:frontal qrs )?axis"),
    "rvh": ("RVH", "Chamber hypertrophy or enlargement", r"right ventricular hypertrophy|rvh"),
    "rae": ("Right atrial abnormality", "Chamber hypertrophy or enlargement", r"right atrial (?:abnormality|enlargement)|biatrial|\brae\b"),
    "long_qt": ("Prolonged QT", "ST segment and T wave", r"prolonged qt|long qt"),
    "r_transition": ("Early R-wave transition", "Myocardial infarction", r"early transition"),
}
SUBGROUP12 = ["lbbb", "rbbb", "af", "lvh", "infarct", "lowvolt", "paced", "st_t", "pvc", "lae", "ivcd", "prwp"]
NOT_FINDINGS = (r"^(summary: )?(abnormal|normal|borderline|otherwise normal) ecg|^normal ecg|report made without|data quality|unsuitable for analysis|age not entered|"
                r"no further analysis|^sinus rhythm$|^probable sinus rhythm$|^\*+|^-+|leads are also involved|undetermined rhythm|^$")


def read_reports(study_ids, extra=()) -> pd.DataFrame:
    keep = set(map(int, study_ids))
    with zipfile.ZipFile(C.ROOT / "raw" / "mimic_iv_ecg.zip") as z:
        name = [n for n in z.namelist() if n.endswith("/machine_measurements.csv")][0]
        with z.open(name) as f:
            m = pd.concat([c[c.study_id.isin(keep)] for c in pd.read_csv(f, usecols=["study_id"] + list(extra) + REPORT, chunksize=200_000, low_memory=False)])
    return m.drop_duplicates("study_id").reset_index(drop=True)


def flags(reports: pd.DataFrame, keys=None) -> pd.DataFrame:
    text = reports[REPORT].fillna("").astype(str).agg(" | ".join, axis=1).str.lower()
    out = pd.DataFrame({"study_id": reports.study_id.to_numpy()})
    for k in (keys or CATEGORIES):
        out[f"flag_{k}"] = text.str.contains(CATEGORIES[k][2], regex=True).astype(int).to_numpy()
    return out
