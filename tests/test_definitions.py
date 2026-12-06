"""Regression tests for the cohort and label definitions: mortality label rule, blood laboratory rule, cohort invariants and threshold rules.

Unit tests use synthetic data only; data tests read outputs/1_cohort and require Steps 01–06 of run_pipeline.sh to have been run first.
Run: python -B -m unittest discover -s tests
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "src"  # src/
sys.path.insert(0, str(ROOT))
import config as C
from lib import cohorts as K


def module(name):
    path, = (ROOT / "pipeline").glob(f"*/{name}.py")  # scripts are grouped by stage under pipeline/<stage>/
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class MortalityLabelRule(unittest.TestCase):
    """Mortality label in the main analysis: the death registry is taken to cover up to 1 year after the last discharge, and patients without a
    death record count as alive before the end of coverage."""

    def setUp(self):
        self.m = module("03_mortality_outcomes")
        # 0 died within the window; 1 died outside the window; 2 no death record, last discharge 10 days after the ECG;
        # 3 no death record, last discharge 400 days after the ECG;
        # 4 died before the ECG; 5 no death record, last discharge 300 days before the ECG (the ECG is an outpatient ECG after discharge)
        self.to_death = pd.Series([30.0, 200.0, np.nan, np.nan, -2.0, np.nan])
        self.to_end = pd.Series([30.0, 200.0, 10.0, 400.0, 0.0, -300.0])
        self.known = self.to_death.notna()

    def test_primary_mimic_rule(self):
        labels = self.m.horizon_labels(self.to_death, self.to_end + C.MIMIC_DOD_COVERAGE_DAYS, self.known)
        self.assertEqual(labels[90].tolist()[:4], [1.0, 0.0, 0.0, 0.0])
        self.assertTrue(np.isnan(labels[90][4]))      # death before the ECG: not evaluable
        self.assertEqual(labels[30][5], 0.0)            # end of coverage = -300+365 = 65 days; the 30-day window is covered
        self.assertTrue(np.isnan(labels[90][5]))        # 65 days < 90 days: not evaluable
        self.assertEqual(labels[365].tolist()[:4], [1.0, 1.0, 0.0, 0.0])

    def test_locked_rule_requires_later_contact(self):
        labels = self.m.horizon_labels(self.to_death, self.to_end, self.known)
        self.assertTrue(np.isnan(labels[90][2]))        # locked definition: not evaluable without a readmission after discharge
        self.assertEqual(labels[90][3], 0.0)

    def test_deaths_never_depend_on_followup(self):
        for end in (self.to_end, self.to_end + 365):
            labels = self.m.horizon_labels(self.to_death, end, self.known)
            self.assertEqual((labels[90][0], labels[365][1]), (1.0, 1.0))


class BloodLabRule(unittest.TestCase):
    """In MIMIC, Hb, creatinine and sodium are taken from blood items only."""

    def test_rule_on_synthetic_items(self):
        m = module("01_mimic_clinical")
        items = pd.read_csv(C.S01 / "selected_lab_items.csv")
        chosen = m.blood_items(items)
        self.assertNotIn(50852, chosen["hemoglobin"])   # % Hemoglobin A1c
        self.assertNotIn(51082, chosen["creatinine"])   # Creatinine, Urine
        self.assertNotIn(51100, chosen["sodium"])       # Sodium, Urine
        self.assertIn(52024, chosen["creatinine"])      # Creatinine, Whole Blood

    def test_cohort_lab_values_are_physiological(self):
        for stem in ("phenotype", "mortality"):
            d = K.load(stem)
            for var, (low, high) in {"Hb": (30, 250), "Cr": (0.05, 30), "Na": (90, 190)}.items():
                v = d[var].dropna()
                self.assertGreater(v.between(low, high).mean(), 0.999, f"{stem} {var}")
            # the loosely matched *_legacy columns include non-blood items, e.g. %HbA1c×10 appearing as an "Hb" of 40–150
            self.assertGreater(int((d.Hb_legacy.notna() & (d.Hb_legacy != d.Hb)).sum()), 0)


class CohortInvariants(unittest.TestCase):
    def test_label_correction_only_adds_survivors(self):
        d = pd.read_csv(C.S04 / "mortality_mimic.csv.gz", low_memory=False)
        for h in (90, 365):
            new, old = d[f"mortality_{h}d"], d[f"mortality_{h}d_locked"]
            both = new.notna() & old.notna()
            self.assertEqual(int((new[both] != old[both]).sum()), 0, "no label flips")
            self.assertTrue((old.notna() <= new.notna()).all(), "every locked-evaluable patient stays evaluable")
            self.assertEqual(int(new.sum()), int(old.sum()), "events unchanged")
            added = new.notna() & old.isna()
            self.assertTrue(d.loc[added, "days_ecg_to_death"].isna().all(), "added patients have no death record")
            self.assertTrue((new[added] == 0).all())

    def test_split_isolation_and_shared_split(self):
        for stem in ("phenotype", "mortality"):
            d = pd.read_csv(C.S04 / f"{stem}_mimic.csv.gz", low_memory=False)
            self.assertFalse(d.subject_id.duplicated().any())
            self.assertEqual(set(d.split), {"train", "validation", "test"})

    def test_locked_view_reproduces_earlier_population(self):
        # number of evaluable patients per endpoint under the locked definition (the cohort table has only the 90/365-day labels);
        # Hb in the locked view is Hb_legacy
        for task, n in {"mortality_90d": 11273, "mortality_365d": 10472}.items():
            k = sum(len(K.evaluable(task, s, "locked")) for s in ("train", "validation", "test"))
            self.assertEqual(k, n)
        d = K.load("mortality", "locked")
        pd.testing.assert_series_equal(d.Hb, d.Hb_legacy, check_names=False)


class ThresholdRules(unittest.TestCase):
    """Threshold rules (used by Step 22 on the MIMIC-IV validation set)."""

    def test_threshold_rules_on_synthetic_scores(self):
        from lib.metrics import sensitivity_threshold, specificity_threshold
        y = np.array([0] * 10 + [1] * 10)
        p = np.linspace(0.01, 0.99, 20)
        t = sensitivity_threshold(y, p, .9)
        self.assertGreaterEqual(((p >= t) & (y == 1)).sum() / 10, .9)
        self.assertLess(((p >= np.nextafter(t, 1)) & (y == 1)).sum() / 10, .9)  # already the highest threshold that meets the condition
        t = specificity_threshold(y, p, .9)
        self.assertGreaterEqual(((p < t) & (y == 0)).sum() / 10, .9)


if __name__ == "__main__":
    unittest.main()
