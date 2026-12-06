#!/usr/bin/env python3
"""Markdown of Table 1 (LVEF analysis populations) and Table S3 (mortality analysis populations), taken from figures/data/table1_lvef.csv and
table1_mortality.csv (Step 47, aggregates only).
Usage: python 55_make_table1.py → prints the two tables; with --write, also writes outputs/tables/table1.md and table_s3.md."""
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # src/
import config as C  # noqa: E402

DATA = C.FIG_DATA
GROUPS = [
    ("Demographics", [("Age, y, median (IQR)", "Age, y", ""), ("Men, n (%)", "Men", ""), ("Race, n (%)", "Race", None),
                      ("Body-mass index, kg/m², median (IQR)‡", "BMI, kg/m²", "")]),
    ("Encounter", [("Admitted for heart failure, n (%)", "Admitted for heart failure", ""), ("In the ICU at the ECG, n (%)", "In the ICU at the ECG", ""),
                   ("LVEF unknown at the encounter, n (%)§", "LVEF unknown at the encounter", "")]),
    ("Comorbidities, n (%)", [(v, v, "") for v in ("Coronary artery disease", "Hypertension", "Diabetes", "Atrial fibrillation or flutter", "Chronic kidney disease",
                                                    "Stroke", "Chronic obstructive pulmonary disease", "Cancer")]),
    ("Laboratory values, first in the admission, median (IQR)", [("Haemoglobin, g/dL", "Haemoglobin, g/dL", ""), ("Creatinine, mg/dL", "Creatinine, mg/dL", ""),
                                                                ("Urea nitrogen, mg/dL", "Urea nitrogen, mg/dL", ""), ("Sodium, mmol/L", "Sodium, mmol/L", ""),
                                                                ("Potassium, mmol/L", "Potassium, mmol/L", ""), ("NT-proBNP measured, n (%)", "NT-proBNP measured", ""),
                                                                ("NT-proBNP, pg/mL, if measured", "NT-proBNP, pg/mL (if measured)", "")]),
    ("ECG, median beat, median (IQR)", [("Heart rate, /min", "Heart rate, /min", ""), ("QRS duration, ms", "QRS duration, ms", "")]),
]
ECHO = ("Echocardiography", [("LVEF, %, median (IQR)*", "LVEF, %", ""), ("LVEF band, n (%)*", "LVEF band", None)])


def wide(path):
    t = pd.read_csv(path, keep_default_na=False, dtype=str)
    sets = list(dict.fromkeys(t.set))
    return t, sets


def cell(t, s, var, level):
    r = t[(t.set == s) & (t.variable == var) & (t.level == level)]
    return r.value.iloc[0] if len(r) else "—"


def build(path, outcome_rows, echo=True, head_labels=None):
    t, sets = wide(path)
    cols = [head_labels.get(s, s) for s in sets] if head_labels else sets
    lines = ["| Characteristic | " + " | ".join(cols) + " |", "|---" * (len(sets) + 1) + "|",
             "| Patients, n | " + " | ".join(cell(t, s, "n", "") for s in sets) + " |"]
    groups = GROUPS + ([ECHO] if echo else []) + [("Outcome, n (%)", outcome_rows)]
    for g, items in groups:
        lines.append(f"| **{g}** |" + " |" * len(sets))
        for lab, var, level in items:
            if level is None:
                levels = list(dict.fromkeys(t[(t.variable == var) & (t.level != "")].level))
                if not levels:
                    lines.append(f"| &emsp;{lab} | " + " | ".join("—" for _ in sets) + " |"); continue
                lines.append(f"| &emsp;{lab} |" + " |" * len(sets))
                for lv in levels:
                    lines.append(f"| &emsp;&emsp;{lv} | " + " | ".join(cell(t, s, var, lv) if cell(t, s, var, lv) not in ("", "nan") else "—" for s in sets) + " |")
            else:
                lines.append(f"| &emsp;{lab} | " + " | ".join(cell(t, s, var, level) for s in sets) + " |")
    return "\n".join(lines), t, sets


def miss_range(t, var, sets):
    v = pd.to_numeric(t[(t.variable == var) & t.set.isin(sets)].missing_pct, errors="coerce").dropna()
    return f"{v.min():.0f}%–{v.max():.0f}%" if len(v) else ""


def main():
    lab_l = {"MIMIC-IV training set": "MIMIC-IV training set", "MIMIC-IV validation set": "MIMIC-IV validation set", "EchoNext test": "EchoNext test†"}
    t1, tl, sl = build(DATA / "table1_lvef.csv", [("LVEF <50%", "LVEF <50%", "")], True, lab_l)
    mimic = [s for s in sl if s.startswith("MIMIC")]
    foot1 = ("ICU indicates intensive care unit; IQR, interquartile range; LVEF, left ventricular ejection fraction; NT-proBNP, N-terminal pro-B-type natriuretic peptide. The public EchoNext data have no race, encounter, comorbidity or laboratory data; —, not available. Cells with fewer than 10 patients are shown as <10. "
             f"\\*In MIMIC-IV, the point value or the midpoint of the reported interval is used; one-sided reports (such as \">55%\") have no numeric value and are not counted (LVEF missing in {miss_range(tl, 'LVEF, %', mimic)} across the MIMIC-IV columns); bands include the lower bound and exclude the upper bound. "
             "†Number of ECGs; EchoNext train/val: 27,486 ECGs, 6,379 (23.2%) with LVEF<50%, age 65 (53–76) years, 50.9% men, LVEF 57.5% (51.5–62.5). "
             f"‡Missing in {miss_range(tl, 'BMI, kg/m²', mimic)} across the MIMIC-IV columns; laboratory values are missing in at most {pd.to_numeric(tl[tl.variable.isin(['Haemoglobin, g/dL','Creatinine, mg/dL','Urea nitrogen, mg/dL','Sodium, mmol/L','Potassium, mmol/L']) & tl.set.isin(mimic)].missing_pct, errors='coerce').max():.0f}%. §No echocardiogram with a determinable LVEF within 1–365 days before the ECG. "
             "The ECGs of the MIMIC-Return-visit test set are not necessarily within an admission; comorbidities and laboratory values are taken from the records of the index admission. Baseline characteristics of the mortality analysis populations are in Table S3.")
    lab_m = {}
    t5, tm, sm = build(DATA / "table1_mortality.csv", [("Death within 90 days", "Death within 90 days", ""), ("Death within 365 days¶", "Death within 365 days (evaluable)", "")], False, lab_m)
    mm = [s for s in sm if s.startswith("MIMIC")]
    foot5 = ("Format as in Table 1 of the main text. The MIMIC-IV columns are patients whose baseline ECG passed quality control and whose 90-day outcome was evaluable; 11,299 patients of the training set were used for supervised training (ECG within 72 hours of admission) (Figure 1A of the main text). —, not available; cells with fewer than 10 patients are shown as <10. "
             f"‡BMI missing in {miss_range(tm, 'BMI, kg/m²', mm)} across the MIMIC-IV columns. §No echocardiogram in which LVEF<50% is determinable within 1–365 days before the ECG. "
             "¶The denominator is the patients evaluable at 365 days: MIMIC-IV training set 11,213, validation set 2,398, MIMIC-Inpatient test set 2,400 and MIMIC-ED test set 4,174. "
             "ECG values are measurements on the median beat of the baseline ECG.")
    if "--write" not in sys.argv:
        print(t1, "\n\n", foot1, "\n\n", t5, "\n\n", foot5)
        return
    out = C.OUT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / "table1.md").write_text("**Table 1** Baseline characteristics of the evaluation cohorts (LVEF analysis populations)\n\n" + t1 + "\n\n" + foot1 + "\n")
    (out / "table_s3.md").write_text("**Table S3** Baseline characteristics of the mortality analysis populations\n\n" + t5 + "\n\n" + foot5 + "\n")
    print("written")


if __name__ == "__main__":
    main()
