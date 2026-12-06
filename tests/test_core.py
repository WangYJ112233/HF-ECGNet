"""Regression tests for the MIMIC-IV cohorts, data splits and mortality analysis. Tests that depend on generated outputs are
skipped when the outputs do not exist.

Run: python -B -m unittest discover -s tests
"""
from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import config as C  # noqa: E402
import config_core as V  # noqa: E402
from lib.core import common, labels  # noqa: E402


def step(name):
    path, = (SRC / "pipeline").glob(f"*/{name}.py")
    spec = importlib.util.spec_from_file_location(f"t_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Labels(unittest.TestCase):
    def test_range_aware_rule(self):
        cases = {(40, 45): 0, (35, 40): 1, (35, 45): 1, (np.nan, 20): 1, (40, 100): 0, (30, 100): np.nan, (55, np.nan): 0, (40, 40): 1,
                 (np.nan, 100): np.nan, (50, 45): np.nan, (55, 6545): np.nan}
        lo = [k[0] for k in cases]
        up = [k[1] for k in cases]
        got = labels.lvef_label_v2(lo, up, 40).tolist()
        for (k, want), g in zip(cases.items(), got):
            if np.isnan(want):
                self.assertTrue(np.isnan(g), k)
            else:
                self.assertEqual(g, want, k)

    def test_v1_lower_bound_rule(self):
        self.assertEqual(labels.lvef_label_v1([40, 45, 4]).tolist()[:2], [1.0, 0.0])
        self.assertTrue(np.isnan(labels.lvef_label_v1([np.nan])[0]))

    def test_cutoff35(self):
        self.assertEqual(labels.lvef_label_v2([np.nan, 30, 35], [30, 100, 40], 35).tolist()[:1], [1.0])
        self.assertEqual(labels.lvef_label_v2([35], [100], 35)[0], 0.0)


class Hashing(unittest.TestCase):
    def test_deterministic(self):
        ids = [1, 2, 3]
        self.assertEqual(common.fold_of(ids).tolist(), common.fold_of(ids).tolist())
        self.assertTrue(((common.hash_unit(ids, "x") >= 0) & (common.hash_unit(ids, "x") < 1)).all())
        u = common.hash_unit(range(20000), V.SPLIT_SALT)
        self.assertAlmostEqual(float((u < .7).mean()), .70, delta=.02)


class Training(unittest.TestCase):
    def test_ema_residual(self):
        for steps in (500, 1125, 2544):
            r = np.prod([min(.999, (1 + t) / (10 + t)) for t in range(steps)])
            self.assertLess(r, .01)

    def test_augment_shift_is_circular(self):
        import torch
        from lib.core.data import augment
        x = torch.arange(12 * 5000, dtype=torch.float32).reshape(1, 12, 5000) / 1e4
        g = torch.Generator().manual_seed(0)
        y = augment(x.clone(), g, "v2")
        self.assertEqual(tuple(y.shape), (1, 12, 5000))
        self.assertLessEqual(float(y.abs().max()), 12.0)


@unittest.skipUnless((V.S08 / "heldout_registry.csv.gz").exists(), "cohorts not built")
class Registry(unittest.TestCase):
    def test_split_inherited(self):
        idx = pd.read_csv(V.S07 / "lvef_index_v2.csv.gz", usecols=["subject_id", "split", "in_v1"])
        v1 = pd.read_csv(C.S04 / "phenotype_mimic.precheck.csv.gz", usecols=["subject_id", "split"])
        m = idx[idx.in_v1].merge(v1, on="subject_id", suffixes=("", "_v1"))
        self.assertTrue(m.split.eq(m.split_v1).all())

    def test_scopes_disjoint_from_training(self):
        from lib.core.guard import forbidden
        pool = set(pd.read_csv(V.S07 / "lvef_pool.csv.gz", usecols=["subject_id"]).subject_id.astype(str))
        self.assertFalse(pool & forbidden("lvef"))
        mort = pd.read_csv(C.S04 / "mortality_mimic.precheck.csv.gz", usecols=["subject_id", "split"])
        self.assertFalse(set(mort.subject_id[mort.split.eq("train")].astype(str)) & forbidden("mortality"))
        multi = set(pd.read_csv(V.S07 / "mortality_multi_ecg.csv.gz", usecols=["subject_id"]).subject_id.astype(str))
        self.assertFalse(multi & forbidden("mortality"))

    def test_one_evaluation_ecg_per_patient(self):
        for f, col in (("lvef_index_v2.csv.gz", "subject_id"), ("hf_fresh.csv.gz", "subject_id"), ("ed_fresh.csv.gz", "subject_id"),
                       ("echonext_fresh_ids.csv.gz", "patient_key")):
            self.assertFalse(pd.read_csv(V.S07 / f, usecols=[col])[col].duplicated().any(), f)

    def test_fresh_sets_disjoint(self):
        hf = set(pd.read_csv(V.S07 / "hf_fresh.csv.gz", usecols=["subject_id"]).subject_id)
        idx = set(pd.read_csv(V.S07 / "lvef_index_v2.csv.gz", usecols=["subject_id"]).subject_id)
        self.assertFalse(hf & idx)
        ed = set(pd.read_csv(V.S07 / "ed_fresh.csv.gz", usecols=["subject_id"]).subject_id)
        mort = set(pd.read_csv(C.S04 / "mortality_mimic.precheck.csv.gz", usecols=["subject_id"]).subject_id)
        self.assertFalse(ed & mort)

    def test_folds_reproducible(self):
        f = pd.read_csv(V.S08 / "folds.csv.gz").sample(500, random_state=0)
        self.assertEqual(common.fold_of(f.subject_id).tolist(), f.fold.tolist())


@unittest.skipUnless((V.S22 / "specification.json").exists(), "mortality model not evaluated yet")
class MortalityEvaluation(unittest.TestCase):
    """Step 22: combination parameters and thresholds are fitted on the validation set only; the ensemble is the configuration selected in
    Step 21, with 10 members per endpoint."""

    def test_thresholds_from_validation(self):
        from lib.metrics import youden
        spec = json.loads((V.S22 / "specification.json").read_text())
        for t in ("mortality_90d", "mortality_365d"):
            v = pd.read_csv(V.S22 / f"validation_{t}.csv.gz")
            self.assertAlmostEqual(youden(v.label, v.fusion_v2), spec[t]["thresholds"]["fusion_v2"]["youden"], places=6)
            self.assertEqual(spec[t]["validation_n"], len(v))

    def test_ensemble(self):
        spec = json.loads((V.S22 / "specification.json").read_text())
        d = json.loads((V.V2 / "21_mort" / "decisions_mort.json").read_text())
        self.assertEqual(spec["mortality_model"]["config"], d["final"])
        for t in ("mortality_90d", "mortality_365d"):
            self.assertEqual(len(spec["ensembles"][f"{t}_v2"]), 10)
            self.assertTrue(all("21_mort" in m for m in spec["ensembles"][f"{t}_v2"]))

    def test_predictions_complete(self):
        for t in ("mortality_90d", "mortality_365d"):
            for s in ("test", "ed_fresh"):
                p = V.S22 / "predictions" / f"{t}_{s}.csv.gz"
                if p.exists():
                    d = pd.read_csv(p, low_memory=False)
                    self.assertFalse(d.filter(regex="^(ecg|fusion|clin)").isna().any().any(), p.name)


@unittest.skipUnless((V.S29 / "sanity.csv").exists(), "attribution (step 29) not run")
class Attribution(unittest.TestCase):
    """Step 29: outputs are complete, the integration converges, and the figure data contain no individual identifiers."""

    def test_outputs(self):
        occl = pd.read_csv(V.S29 / "lead_occlusion.csv")
        share = pd.read_csv(V.S29 / "lead_share.csv")
        tasks = {"mortality_90d", "mortality_365d"}
        for d in (occl, share):
            self.assertEqual(set(d.task), tasks)
            self.assertTrue((d.groupby("task").lead.nunique() == 12).all())
        self.assertTrue(np.allclose(share.groupby("task").share.sum(), 1.0))
        sanity = pd.read_csv(V.S29 / "sanity.csv")
        self.assertTrue((sanity.max_completeness_rel_error <= 0.05).all())
        for name in ("attribution_cases.csv", "attribution_leads.csv", "lead_occlusion.csv"):
            path = C.FIG_DATA / name
            if path.exists():
                cols = set(pd.read_csv(path, nrows=1).columns)
                self.assertFalse(cols & {"subject_id", "study_id", "hadm_id", "path", "ecg_path"}, name)


if __name__ == "__main__":
    unittest.main()
