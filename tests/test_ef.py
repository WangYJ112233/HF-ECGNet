"""Regression tests for HF-ECGNet-EF (primary endpoint LVEF<50%). Tests that depend on outputs/3_ef are skipped when the corresponding outputs
do not exist.

Run: python -B -m unittest discover -s tests
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import config as C  # noqa: E402
import config_ef as V3  # noqa: E402
import config_core as V  # noqa: E402
from hflib import common, decode, select  # noqa: E402


def step(name):
    spec = importlib.util.spec_from_file_location(f"t3_{name}", C.step_path(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def need(*paths):
    missing = [p for p in paths if not Path(p).exists()]
    return unittest.skipIf(bool(missing), f"missing {missing[:1]}")


class Decoder(unittest.TestCase):
    """−32768 is treated as missing; with no missing values the result is bit-for-bit identical to read_wfdb_fmt16_millivolts decoding followed
    by standardize_per_lead."""

    def _record(self, values):
        n = values.shape[0]
        leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        hea = f"rec 12 500 {n}\n" + "".join(f"rec.dat 16 200/mV 16 0 0 0 0 {lead}\n" for lead in leads)
        return hea, values.astype("<i2").tobytes()

    def test_missing_marker(self):
        rng = np.random.default_rng(0)
        v = rng.integers(-300, 300, size=(5000, 12))
        v[100:140, 3] = decode.MISSING
        hea, dat = self._record(v)
        x = decode.decode_bytes(hea, dat)
        self.assertEqual(int(np.isnan(x).sum()), 40)
        self.assertTrue(np.isnan(x[3, 100:140]).all())
        z = decode.preprocess(x, "std")
        self.assertTrue(np.isfinite(z).all())
        self.assertTrue((z[3, 100:140] == 0).all())
        self.assertLess(abs(float(z[3, ~np.isnan(x[3])].std()) - 1.0), 1e-3)   # missing samples no longer dominate the scale of that lead
        u = decode.preprocess(x, "uni")
        self.assertTrue(np.isfinite(u).all() and (u[3, 100:140] == 0).all())

    def test_identical_to_v2_without_missing(self):
        from lib.model_definitions import standardize_per_lead
        v = np.random.default_rng(1).integers(-500, 500, size=(5000, 12))
        hea, dat = self._record(v)
        x = decode.decode_bytes(hea, dat)
        expect = (v.astype("float32") / np.float32(200)).T
        self.assertTrue(np.array_equal(x, expect))
        self.assertTrue(np.array_equal(decode.preprocess(x, "std"), standardize_per_lead(x)))

    def test_qc_fill_uses_lead_median(self):
        x = np.ones((12, 5000), np.float32)
        x[0, :10] = np.nan
        self.assertTrue((decode.fill_for_qc(x)[0, :10] == 1).all())

    def test_unified_matches_echonext_pipeline(self):
        from scipy.signal import medfilt
        x = np.random.default_rng(2).standard_normal((12, 5000)).astype(np.float32).cumsum(axis=1)
        y = decode.unified(x)
        x250 = x.astype(float)[:, ::2]
        base = np.stack([medfilt(medfilt(lead, 51), 151) for lead in x250])
        self.assertEqual(y.shape, (12, 5000))
        self.assertLess(float(np.abs(y[:, ::2] - (x250 - base)).max()), 0.05 * float(np.abs(x250 - base).max()))


class Split(unittest.TestCase):
    def test_hash_split_is_id_only_and_stable(self):
        ids = np.arange(1, 20001)
        a, b = common.split_of(ids), common.split_of(ids[::-1])[::-1]
        self.assertTrue((a == b).all())
        share = pd.Series(a).value_counts(normalize=True)
        self.assertAlmostEqual(share["train"], .70, delta=.02)
        self.assertAlmostEqual(share["test"], .15, delta=.02)
        self.assertNotIn("labels", inspect.signature(common.split_of).parameters)

    def test_constants(self):
        self.assertEqual(V3.SPLIT_SALT, "v3-split|20261112")
        self.assertEqual(V3.BASE, {"W": "24h", "K": 1, "reg": 0, "prep": "std", "pre": 0, "E": 8})
        self.assertEqual(V3.E_GRID, (2, 4, 8, 16))


@need(V3.S13 / "counts.json")
class Cohorts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.held = common.heldout()

    def test_split_reproduces(self):
        s = pd.read_csv(V3.S13 / "split_hf_coded.csv.gz")
        self.assertTrue((common.split_of(s.subject_id) == s.split.to_numpy()).all())

    def test_training_tables_exclude_heldout(self):
        for f in ["pool_24h", "pool_7d", "pool_14d", "oof_rows", "pretrain_records"]:
            ids = set(pd.read_csv(V3.S13 / f"{f}.csv.gz", usecols=["subject_id"]).subject_id)
            self.assertFalse(ids & self.held, f)

    def test_pools_nested_and_windowed(self):
        p24 = pd.read_csv(V3.S13 / "pool_24h.csv.gz", usecols=["study_id", "interval_h"])
        p14 = pd.read_csv(V3.S13 / "pool_14d.csv.gz", usecols=["study_id", "interval_h"])
        self.assertTrue(set(p24.study_id) <= set(p14.study_id))
        self.assertLessEqual(p24.interval_h.max(), 24.0)
        self.assertLessEqual(p14.interval_h.max(), 336.0)
        self.assertTrue(p14.study_id.is_unique)

    def test_intervals_consistent_with_label(self):
        p = pd.read_csv(V3.S13 / "pool_24h.csv.gz", usecols=[V3.LABEL, "y40", "lo", "hi"])
        z = (V3.EF_CUTOFF - V3.REG_CENTER) / V3.REG_SCALE
        self.assertTrue((p.lo < p.hi).all())
        self.assertTrue(p[V3.LABEL].isin([0, 1]).all())
        self.assertTrue((p.lo[p[V3.LABEL].eq(1)] < z).all())
        self.assertTrue((p.hi[p[V3.LABEL].eq(0)] > z).all())
        self.assertTrue((p[V3.LABEL][p.y40.eq(1)] == 1).all())           # ≤40% is necessarily <50%

    def test_label_rule(self):
        from hflib import labels as LAB
        y = LAB.y_lt50(["point", "point", "point", "range", "range", "range", "less_than", "less_than", "greater_than", "greater_than"],
                       [49, 50, 55, 45, 50, 40, np.nan, np.nan, 55, 40], [np.nan, np.nan, np.nan, 50, 55, 45, 50, 60, np.nan, np.nan],
                       [49, 50, 55, 47.5, 52.5, 42.5, np.nan, np.nan, np.nan, np.nan])
        self.assertEqual(y[:7].tolist(), [1, 0, 0, 1, 0, 1, 1])
        self.assertTrue(np.isnan(y[7]) and y[8] == 0 and np.isnan(y[9]))
        self.assertEqual(LAB.numeric_lt50([49.9, 50, np.nan])[:2].tolist(), [1, 0])

    def test_interval_rule(self):
        m = step("13_ef_cohorts")
        lo, hi = m.intervals(["point", "point", "range", "greater_than", "less_than"], [55, 37, 35, 55, np.nan], [np.nan, np.nan, 40, 100, 30])
        self.assertEqual(lo[:3].tolist(), [52.5, 36.5, 35])
        self.assertEqual(hi[:3].tolist(), [57.5, 37.5, 40])
        self.assertTrue(np.isinf(hi[3]) and np.isinf(lo[4]) and hi[4] == 30 and lo[3] == 55)

    def test_eval_ids_have_no_labels(self):
        for f in ["index_eval_ids", "hf_followup_eval_ids"]:
            cols = set(pd.read_csv(V3.S13 / f"{f}.csv.gz", nrows=1).columns)
            self.assertFalse(cols & {"y50", "y40", "y35", "lvef", "lvef_v2", "label"}, f)

    def test_subsets(self):
        sub = pd.read_csv(V3.S13 / "test_subsets.csv.gz")
        reg = pd.read_csv(V.S08 / "heldout_registry.csv.gz", dtype={"id": str})
        v2_eval = {int(i) for i in reg.id[reg.scope.isin(["LVEF-EVAL", "MORT-EVAL"])]}
        lev = {int(i) for i in reg.id[reg.scope.eq("LVEF-EVAL")]}
        new = set(sub.subject_id[sub.s_new])
        self.assertFalse(new & v2_eval)
        self.assertFalse(set(sub.subject_id[sub.s_new_broad]) & lev)
        self.assertFalse(set(sub.subject_id) - self.held)
        self.assertFalse(set(sub.columns) & {"s_v2"})                     # the subset table has no s_v2 column


@need(V3.S14 / "summary_supervised.json")
class Cache(unittest.TestCase):
    def test_cache_shapes_and_qc(self):
        idx = pd.read_csv(V3.S14 / "sup_index.csv.gz")
        for p in ("std", "uni"):
            a = np.load(V3.S14 / f"sup_{p}.npy", mmap_mode="r")
            self.assertEqual(a.shape, (len(idx), 12, 5000))
            x = np.asarray(a[:64], np.float32)
            self.assertTrue(np.isfinite(x).all())
        s = json.loads((V3.S14 / "summary_supervised.json").read_text())
        self.assertGreater(s["records_with_missing_samples"], 0)
        self.assertEqual(s["v2_cache_rows_checked_bitwise"], 500)


class Training(unittest.TestCase):
    def test_no_validation_arguments(self):
        from hflib import train
        for f in (train.train_v3, train.pretrain):
            names = set(inspect.signature(f).parameters)
            self.assertFalse({n for n in names if "val" in n or "test" in n})

    def test_multi_sampling(self):
        from hflib.train import multi_batches
        ptr, rows = np.array([0, 3, 4, 9]), np.arange(9)
        b, _, per = multi_batches(ptr, rows, np.zeros((9, 3), np.float32), 1, 4, 1, np.random.default_rng(0))
        got = np.concatenate(b)
        self.assertEqual(per, 8)
        self.assertEqual(len(set(got)), 8)
        self.assertEqual(int(np.isin(got, np.arange(4, 9)).sum()), 4)
        b1, _, per1 = multi_batches(ptr, rows, np.zeros((9, 3), np.float32), 1, 1, 1, np.random.default_rng(0))
        self.assertEqual(per1, 3)

    def test_interval_nll(self):
        import torch
        from scipy.stats import norm
        from hflib.train import interval_nll
        lo = torch.tensor([-1.0, 5.0, -float("inf"), 1.0])
        hi = torch.tensor([1.0, 6.0, -3.0, float("inf")])
        got = interval_nll(torch.zeros(4), torch.zeros(()), lo, hi).item()
        p = [norm.cdf(1) - norm.cdf(-1), norm.sf(5) - norm.sf(6), norm.cdf(-3), norm.sf(1)]
        self.assertAlmostEqual(got, float(-np.mean(np.log(p))), places=3)

    def test_interval_nll_gradients_finite_with_infinite_bounds(self):
        """±∞ bounds must not produce NaN gradients (otherwise mixed-precision training silently skips the optimizer step)."""
        import torch
        from hflib.train import interval_nll
        mu = torch.tensor([0.0, 0.0, 0.3], requires_grad=True)
        ls = torch.zeros((), requires_grad=True)
        lo = torch.tensor([-float("inf"), 1.0, 5.0])
        hi = torch.tensor([0.0, float("inf"), 6.0])
        interval_nll(mu, ls, lo, hi).backward()
        self.assertTrue(torch.isfinite(mu.grad).all() and torch.isfinite(ls.grad))
        self.assertGreater(float(mu.grad[0]), 0)
        self.assertLess(float(mu.grad[1]), 0)

    def test_model_equals_v2_without_extras(self):
        import torch
        from lib.model_definitions import HFECGNet
        from hflib.model import HFECGNetV3
        torch.manual_seed(0)
        a, b = HFECGNet(dropout=.35).eval(), HFECGNetV3(dropout=.35).eval()
        b.load_state_dict(a.state_dict(), strict=True)
        x = torch.randn(2, 12, 5000)
        with torch.no_grad():
            self.assertTrue(torch.allclose(a(x), b(x), atol=1e-6))
            self.assertEqual(tuple(HFECGNetV3(mae=True).eval().reconstruct(x).shape), (2, 12, 5000))

    def test_span_mask(self):
        import torch
        from hflib.train import span_mask
        g = torch.Generator()
        g.manual_seed(0)
        m = span_mask(64, 5000, torch.device("cpu"), g)
        frac = m.float().mean().item()
        self.assertAlmostEqual(frac, 0.5, delta=0.06)


class Rules(unittest.TestCase):
    def test_candidate_sequence(self):
        inc = dict(V3.BASE, W="14d")
        self.assertEqual([c["W"] for c in select.candidates(1, inc)], ["24h", "7d", "14d"])
        self.assertEqual(select.candidates(2, inc)[1]["K"], 4)
        self.assertEqual(select.candidates(4, inc)[1]["prep"], "uni")
        self.assertEqual([c["E"] for c in select.candidates(6, inc)], [2, 4, 8, 16])


@need(V3.S17 / "decisions_ef.json")
class Decisions(unittest.TestCase):
    def test_recomputes(self):
        self.assertEqual(select.dumps(select.decide()), (V3.S17 / "decisions_ef.json").read_text())

    def test_rules_applied(self):
        d = json.loads((V3.S17 / "decisions_ef.json").read_text())
        for s in d["stages"]:
            a = s["oof_auroc"]
            if s["stage"] in (1, 6):
                ok = [i for i, x in enumerate(a) if x >= max(a) - V3.TIE_MARGIN]
                self.assertEqual(s["chosen"], s["candidates"][ok[0]])
            else:
                m = V3.NI_MARGIN if s["stage"] == 4 else V3.TIE_MARGIN
                self.assertEqual(s["chosen"], s["candidates"][1 if s["contrast"]["delta"] >= m else 0])


@need(V3.S18 / "specification_ef.json")
class Specification(unittest.TestCase):
    def test_specification(self):
        spec = json.loads((V3.S18 / "specification_ef.json").read_text())
        self.assertEqual(len(spec["members"]), 10)
        self.assertEqual((spec["label"], spec["ef_cutoff"]), (V3.LABEL, V3.EF_CUTOFF))
        d = json.loads((V3.S17 / "decisions_ef.json").read_text())
        self.assertEqual(spec["config"], d["final"])

    def test_fit_reads_validation_only(self):
        src = C.step_path("18_ef_recalibration").read_text()
        self.assertIn('d.split.eq("validation")', src)
        self.assertNotIn('"test"', src)


def pred(name):
    """Step 19 prediction table; rows whose label cannot be determined (unclear whether <50% or not) are excluded from evaluation."""
    t = pd.read_csv(V3.S19 / "predictions" / f"{name}.csv.gz")
    return t[t.label.notna()].reset_index(drop=True)


@need(V3.S19 / "predictions" / "lvef_test_index.csv.gz")
class Unblind(unittest.TestCase):
    def test_predictions(self):
        p = V3.S19 / "predictions"
        ti = pd.read_csv(p / "lvef_test_index.csv.gz")
        self.assertTrue(ti.subject_id.is_unique)
        self.assertFalse(ti.filter(like="v2_").columns.tolist() + ti.filter(regex="^ecg_v2").columns.tolist())   # the prediction table has HF-ECGNet-EF columns only, none starting with v2_ or ecg_v2
        self.assertFalse(set(ti.subject_id) - common.heldout())
        fu = pd.read_csv(p / "lvef_test_hf_followup.csv.gz")
        self.assertFalse(set(fu.subject_id) & set(ti.subject_id))
        for f in ("lvef_echonext_test", "lvef_echonext_fresh"):
            self.assertFalse(pd.read_csv(p / f"{f}.csv.gz", nrows=1).filter(regex="^ecg_v2").columns.tolist(), f)


@need(V3.S26 / "auroc_auprc.csv")
class Statistics(unittest.TestCase):
    def test_no_small_cells_and_summary_matches(self):
        a = pd.read_csv(V3.S26 / "auroc_auprc.csv")
        self.assertTrue((a.n >= 10).all() and (a.events >= 10).all())
        fig = pd.read_csv(V3.V3 / "figure_data" / "v3_auroc.csv")
        self.assertFalse({"subject_id", "ecg_key"} & set(fig.columns))


FIGDATA = V3.ROOT / "figures" / "data"
NO_ID = {"subject_id", "study_id", "hadm_id", "path", "ecg_path", "ecg_key", "patient_key", "measurement_id"}
SET_MAP = {"MIMIC-IV test (v3)": "test", "S-NEW": "s_new", "MIMIC-IV HF follow-up test (v3)": "hf_fresh",
           "EchoNext test": "echonext_test", "EchoNext train/val": "echonext_fresh"}


@need(V3.V3 / "30_paper_data" / "summary.json")
class PaperData(unittest.TestCase):
    """Steps 30–32: the LVEF part of the paper figure data comes from HF-ECGNet-EF (ecg_v3 columns) and agrees with the Step 19 predictions and
    the Step 26 statistics; mortality rows and identifiers."""

    def test_matches_step26(self):
        fig = pd.read_csv(FIGDATA / "performance.csv")
        s67 = pd.read_csv(V3.S26 / "auroc_auprc.csv")
        names = {"age_sex": "age_sex_v3"}
        for _, r in s67[s67.set.isin(SET_MAP)].iterrows():
            f = fig[(fig.task == "lvef") & (fig.set == SET_MAP[r.set]) & (fig.model == names.get(r.model, r.model))]
            self.assertEqual(len(f), 1, (r.set, r.model))
            for c in ("n", "events", "auroc", "auroc_ci_low", "auroc_ci_high", "auprc"):
                self.assertAlmostEqual(float(f.iloc[0][c]), float(r[c]), places=10, msg=(r.set, r.model, c))
        seq = pd.read_csv(FIGDATA / "fixed_sequence.csv")
        seq = seq[seq.family == "LVEF"].sort_values("order")
        s = pd.read_csv(V3.S26 / "fixed_sequence.csv").sort_values("order")
        self.assertTrue(np.allclose(seq.delta.to_numpy(), s.delta.to_numpy()))
        self.assertTrue(np.allclose(seq.ci_low.to_numpy(), s.ci_low.to_numpy()))

    def test_matches_step19_predictions(self):
        from lib.core.stats import auc
        fig = pd.read_csv(FIGDATA / "performance.csv")
        get = lambda s, m: float(fig[(fig.task == "lvef") & (fig.set == s) & (fig.model == m)].auroc.iloc[0])  # noqa: E731
        p = V3.S19 / "predictions"
        ti = pred("lvef_test_index")
        self.assertAlmostEqual(get("test", "ecg_v3"), auc(ti.label, ti.ecg_v3), places=12)
        et = pd.read_csv(p / "lvef_echonext_test.csv.gz")
        et = et[et.label.notna()]
        self.assertAlmostEqual(get("echonext_test", "ecg_v3"), auc(et.label, et.ecg_v3), places=12)
        # the LVEF rows contain no ecg_v2 model and no s_v2 set
        lv = fig.task.isin(["lvef", "lvef40", "lvef35", "lvef45"])
        self.assertFalse((lv & (fig.model.eq("ecg_v2") | fig.set.eq("s_v2"))).any())
        con = pd.read_csv(FIGDATA / "contrasts.csv")
        self.assertFalse((con.task.isin(["lvef", "lvef40", "lvef35", "lvef45"]) & con.contrast.str.contains("ecg_v2")).any())
        seq = pd.read_csv(FIGDATA / "fixed_sequence.csv")
        self.assertEqual(seq[seq.family.eq("LVEF")].contrast.tolist(), ["ecg_v3_minus_conv_full"])
        t1 = pd.read_csv(FIGDATA / "table1.csv")
        r = t1[(t1.task == "lvef") & (t1.set == "test")].iloc[0]
        self.assertEqual((int(r.n), int(r.events)), (len(ti), int(ti.label.sum())))

    def test_no_identifiers_or_small_cells(self):
        for f in FIGDATA.glob("*.csv"):
            cols = set(pd.read_csv(f, nrows=1).columns)
            self.assertFalse(cols & NO_ID, f.name)
        for f in ("performance.csv", "table1.csv", "datasets.csv", "sensitivity.csv", "strata.csv", "lead_occlusion.csv",
                  "shapley_leads.csv", "shapley_phases.csv", "shapley_phase4.csv", "shapley_local.csv", "finding_subgroups.csv",
                  "surrogate_dependence.csv", "average_beats.csv", "error_groups.csv", "ntprobnp.csv",
                  "biomarker_bands.csv", "biomarker_followup.csv", "beat_index_performance.csv"):
            if not (FIGDATA / f).exists():
                continue
            d = pd.read_csv(FIGDATA / f)
            for c in [c for c in ("n", "events", "n_ecgs", "n_patients", "count") if c in d]:
                v = pd.to_numeric(d[c], errors="coerce")
                self.assertFalse(((v > 0) & (v < 10)).any(), f"{f}:{c}")

    def test_mortality_tables_have_comparator_columns(self):
        """Step 22 writes the predictions of each model and step 25 adds the conventional ECG model with machine diagnostic statements (conv_full); every table has both conventional ECG models."""
        for f in sorted((V.S22 / "predictions").glob("mortality_*.csv.gz")):
            n = pd.read_csv(f, low_memory=False)
            self.assertTrue({"conv_full", "conv_meas"} <= set(n.columns), f.name)
            self.assertFalse(n.filter(regex="^(ecg|fusion)").isna().any().any(), f.name)

    @unittest.skipUnless((V3.V3 / "31_ef_attribution" / "sanity.csv").exists(), "step 31 not run")
    def test_attribution(self):
        s = pd.read_csv(V3.V3 / "31_ef_attribution" / "sanity.csv")
        self.assertTrue((s.max_completeness_rel_error <= 0.05).all())
        occl = pd.read_csv(FIGDATA / "lead_occlusion.csv")
        mine = pd.read_csv(V3.V3 / "31_ef_attribution" / "lead_occlusion.csv")
        lv = occl[occl.task == "lvef"].reset_index(drop=True)
        self.assertEqual(len(lv), 12)
        self.assertTrue(np.allclose(lv.delta.to_numpy(), mine.delta.to_numpy()))
        ti = pred("lvef_test_index")
        self.assertEqual(int(lv.n.iloc[0]), len(ti))

    @unittest.skipUnless((V3.V3 / "32_spectrum" / "summary.json").exists(), "step 32 not run")
    def test_spectrum(self):
        s = json.loads((V3.V3 / "32_spectrum" / "summary.json").read_text())
        counts = json.loads((V3.S13 / "counts.json").read_text())
        self.assertEqual(s["v3_pool_24h_reproduced"], counts["pools"]["24h"]["ecgs"])
        self.assertEqual(s["heldout_patients_without_hf_code"], 0)
        self.assertTrue(all(v["max_abs_diff"] <= 1e-3 for v in s["step19_agreement"].values()))
        perf = pd.read_csv(FIGDATA / "spectrum_performance.csv")
        allp = perf[(perf.stratum == "all") & (perf.level == "ecg")].iloc[0]
        self.assertEqual(int(allp.n_ecgs), s["evaluated_ecgs"])


class Interpretability(unittest.TestCase):
    """Steps 33–35: exact Shapley values, phase labels, agreement with the Step 19 predictions and the Step 31 occlusion, randomization test,
    no small cells in the figure data."""

    def test_exact_shapley_toy_games(self):
        from hflib.shapley import leave_one_out, shapley
        a = np.array([1.0, 2.0, 3.0, -0.5])
        additive = np.array([sum(a[i] for i in range(4) if c >> i & 1) for c in range(16)])
        self.assertTrue(np.allclose(shapley(additive), a))
        glove = np.array([1.0 if (c & 1) and (c & 6) else 0.0 for c in range(8)])
        self.assertTrue(np.allclose(shapley(glove), [2 / 3, 1 / 6, 1 / 6]))
        rng = np.random.default_rng(0)
        v = rng.normal(size=(2 ** 7, 5))
        self.assertTrue(np.allclose(shapley(v).sum(axis=0), v[-1] - v[0]))
        self.assertAlmostEqual(leave_one_out(glove, 1), 0.0)            # redundant player: removing one loses nothing, yet Shapley still assigns it 1/6

    def test_phase_labels(self):
        from hflib import beats as B
        r = np.arange(250, 5000, 400)
        mb = np.zeros((12, B.PRE + B.POST))
        mb[:, B.PRE - 20:B.PRE + 25] = np.hanning(45)                  # QRS energy concentrated from 40 ms before to 50 ms after the R peak
        m = {"p_onset": 100, "p_end": 210, "qrs_onset": 260, "qrs_end": 350, "t_end": 640}
        lab, used = B.phase_labels(r, mb, m)
        self.assertFalse(any(used[k] for k in ("qrs", "p", "t")))
        k = r[3]
        self.assertEqual(lab[k], B.QRS)
        self.assertEqual(lab[k + int(150 * B.MS)], B.STT)
        self.assertEqual(lab[k - int(120 * B.MS)], B.P)
        self.assertGreater(np.mean(lab == B.OTHER), 0)
        lab2, used2 = B.phase_labels(r, mb, {"p_onset": 29999, "p_end": 29999, "qrs_onset": 260, "qrs_end": 350, "t_end": 640})
        self.assertTrue(used2["p"])
        self.assertEqual(lab2[k - int(150 * B.MS)], B.P)                # fixed offsets: 220 to 120 ms before the R peak

    @unittest.skipUnless((V3.V3 / "33_shapley" / "summary.json").exists(), "step 33 not run")
    def test_step33(self):
        from lib.core.stats import auc
        s = json.loads((V3.V3 / "33_shapley" / "summary.json").read_text())
        self.assertLessEqual(max(s["drift_vs_step19"].values()), 1e-3)
        self.assertLessEqual(s["local_efficiency_max_error"], 1e-6)
        self.assertLessEqual(s["leave_one_out_vs_step31_max_abs_diff"], 2e-3)
        leads = pd.read_csv(FIGDATA / "shapley_leads.csv")
        pd.testing.assert_frame_equal(leads, pd.read_csv(V3.V3 / "33_shapley" / "shapley_leads.csv"))
        r = s["randomization"]
        self.assertTrue(r["randomization"].startswith("cascade"))
        self.assertGreater(r["randomized_sd_prob_full"], 1e-4)
        self.assertLess(r["spearman_local"], 0.5)
        for _, g in leads.groupby("set"):
            self.assertEqual(len(g), 7)
            self.assertAlmostEqual(g.phi.sum(), g.auroc_full.iloc[0] - g.auroc_empty.iloc[0], places=10)
            self.assertAlmostEqual(g.auroc_empty.iloc[0], 0.5, places=12)
        ti = pred("lvef_test_index")
        m = leads[leads.set == "MIMIC-IV test"]
        self.assertLess(abs(m.auroc_full.iloc[0] - auc(ti.label, ti.ecg_v3)), 1e-3)
        ph = pd.read_csv(FIGDATA / "shapley_phases.csv")
        self.assertEqual(len(ph), 10)
        self.assertAlmostEqual(ph.phi.sum(), ph.auroc_full.iloc[0] - ph.auroc_empty.iloc[0], places=10)

    @unittest.skipUnless((V3.V3 / "34_known_findings" / "summary.json").exists(), "step 34 not run")
    def test_step34(self):
        from lib.core.stats import auc
        s = json.loads((V3.V3 / "34_known_findings" / "summary.json").read_text())
        self.assertEqual(s["no_major_check"]["no_major_n"], 264)
        self.assertLessEqual(s["surrogate"]["treeshap_additivity_max_error"], 1e-3)
        self.assertEqual(s["surrogate"]["xgb_params"]["max_depth"], 4)
        sub = pd.read_csv(FIGDATA / "finding_subgroups.csv")
        ti = pred("lvef_test_index")
        r = sub[sub.group == "all"].iloc[0]
        self.assertAlmostEqual(r.auroc_v3, auc(ti.label, ti.ecg_v3), places=10)
        self.assertAlmostEqual(r.auroc_conv, auc(ti.label, ti.conv_full), places=10)

    @unittest.skipUnless((V3.V3 / "25_comparators" / "summary.json").exists(), "step 25 not run")
    def test_lvef_clinical(self):
        """The paper figure data for the LVEF clinical model are written by Step 25; the differences agree with the respective AUROCs; the model
        with only 6 variables (Step 20) is listed as clinical6."""
        from lib.core.stats import auc
        r = pd.read_csv(FIGDATA / "lvef_clinical.csv")
        pd.testing.assert_frame_equal(r, pd.read_csv(V3.V3 / "25_comparators" / "lvef_clinical.csv"))
        ti = pred("lvef_test_index")
        m = r[(r.set == "test") & (r.kind == "auroc")].set_index("model")
        self.assertAlmostEqual(m.loc["ecg", "auroc"], auc(ti.label, ti.ecg_v3), places=10)
        self.assertAlmostEqual(m.loc["clinical", "auroc"], auc(ti.label, ti.clinical), places=10)
        self.assertAlmostEqual(m.loc["clinical6", "auroc"], auc(ti.label, ti.clinical6), places=10)
        self.assertAlmostEqual(m.loc["age_sex", "auroc"], auc(ti.label, ti.age_sex), places=10)
        self.assertEqual(int(m.loc["ecg", "n"]), len(ti))
        for name, g in r.groupby("set"):
            a = g[g.kind == "auroc"].set_index("model").auroc
            d = g[g.kind == "delta"].set_index("model").delta
            self.assertAlmostEqual(d["ecg - clinical"], a["ecg"] - a["clinical"], places=10)
            self.assertAlmostEqual(d["clin_ecg - ecg"], a["clin_ecg"] - a["ecg"], places=10)
        s = json.loads((V3.V3 / "25_comparators" / "summary.json").read_text())["lvef_clinical"]
        self.assertEqual(s["train_patients"], len(pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["subject_id"])))
        if (V3.V3 / "20_lvef_clinical" / "lvef_clinical.csv").exists():      # Step 20's own evaluation agrees with the clinical6 written by Step 25
            six = pd.read_csv(V3.V3 / "20_lvef_clinical" / "lvef_clinical.csv")
            v = six[(six.set == "MIMIC-IV test") & (six.model == "Clinical (6 variables)") & (six.kind == "auroc")].auroc.iloc[0]
            self.assertAlmostEqual(m.loc["clinical6", "auroc"], v, places=10)

    @unittest.skipUnless((V3.V3 / "35_average_beats" / "summary.json").exists(), "step 35 not run")
    def test_step35(self):
        s = json.loads((V3.V3 / "35_average_beats" / "summary.json").read_text())
        spec = json.loads((V3.S18 / "specification_ef.json").read_text())
        self.assertEqual(s["threshold_sens90"], spec["thresholds"]["sens90"])
        ti = pred("lvef_test_index")
        counts = [v for v in s["groups"].values()]
        if all(isinstance(v, int) for v in counts):
            self.assertEqual(sum(counts), len(ti))
        b = pd.read_csv(FIGDATA / "average_beats.csv")
        self.assertTrue((b.n >= 10).all())
        self.assertEqual(b.lead.nunique(), 12)


if __name__ == "__main__":
    unittest.main()


@need(V3.V3 / "36_ntprobnp" / "summary.json")
class DecisionCurves(unittest.TestCase):
    """Decision curves cover every evaluation set: death (clinical + ECG model and clinical model, 2 sets x 2 horizons) and LVEF (recalibrated HF-ECGNet-EF, 2 sets); thresholds 5%-60%."""

    def test_coverage(self):
        d = pd.read_csv(FIGDATA / "decision_curve.csv")
        grid = np.round(np.arange(0.05, 0.61, 0.01), 2)
        m = d[d.task.str.startswith("mortality")]
        self.assertEqual(set(m.model), {"fusion_v2", "clin_clin_e"})
        self.assertEqual(set(zip(m.task, m.set)), {(t, s) for t in ("mortality_90d", "mortality_365d") for s in ("test", "ed_fresh")})
        lv = d[d.task.eq("lvef")]
        self.assertEqual(set(lv.model), {"ecg_v3_recal"})
        self.assertEqual(set(lv.set), {"test", "hf_fresh"})
        for _, g in d.groupby(["task", "set", "model"]):
            np.testing.assert_allclose(np.sort(g.threshold.to_numpy()), grid)

    def test_treat_all_matches_prevalence(self):
        d = pd.read_csv(FIGDATA / "decision_curve.csv")
        perf = pd.read_csv(FIGDATA / "performance.csv")
        for (task, s), g in d.groupby(["task", "set"]):
            r = perf[(perf.task == task) & (perf.set == s)].iloc[0]
            prev = r.events / r.n
            np.testing.assert_allclose(g.treat_all, prev - (1 - prev) * g.threshold / (1 - g.threshold), atol=1e-9)

    def test_lvef_recomputes(self):
        from lib.core.survival import net_benefit
        d = pd.read_csv(FIGDATA / "decision_curve.csv")
        t = pred("lvef_test_index")
        ref = net_benefit(t.label.astype(int), t.ecg_v3_recal, np.round(np.arange(0.05, 0.61, 0.01), 2))
        got = d[(d.task == "lvef") & (d.set == "test")].sort_values("threshold")
        np.testing.assert_allclose(got.net_benefit.to_numpy(), ref.net_benefit.to_numpy(), atol=1e-12)


class NTproBNP(unittest.TestCase):
    """Step 36: only patients with NT-proBNP are used; all fitting uses the MIMIC training and validation sets only; the figure data contain
    aggregates only."""

    def test_results(self):
        r = pd.read_csv(FIGDATA / "ntprobnp.csv")
        self.assertEqual(set(r.task), {"lvef", "lvef40", "mortality_90d", "mortality_365d"})
        self.assertEqual(set(r[r.task.str.startswith("mortality")].set), {"test", "ed_fresh"})
        self.assertEqual(set(r[r.task.str.startswith("lvef")].set), {"test"})
        a = r[r.kind.eq("auroc")]
        self.assertTrue(((a.auroc > .5) & (a.auroc_ci_low <= a.auroc) & (a.auroc <= a.auroc_ci_high)).all())
        self.assertTrue((a.n >= 10).all() and (a.events >= 10).all())
        self.assertFalse(set(r.columns) & NO_ID)

    def test_complete_cases_and_ecg_column(self):
        """On the MIMIC-IV test subset with NT-proBNP, the AUROC of HF-ECGNet-EF equals the AUROC of the Step 19 predictions on the same subset."""
        from lib.core.stats import auc
        nt = pd.read_csv(V3.V3 / "36_ntprobnp" / "ntprobnp_mimic.csv.gz")
        self.assertTrue((nt.ntprobnp > 0).all() and nt.subject_id.is_unique)
        ti = pred("lvef_test_index").merge(nt, on="subject_id", how="inner")
        r = pd.read_csv(FIGDATA / "ntprobnp.csv")
        row = r[(r.task == "lvef") & (r.set == "test") & (r.model == "ecg_v3")].iloc[0]
        self.assertEqual(int(row.n), len(ti))
        self.assertAlmostEqual(float(row.auroc), auc(ti.label, ti.ecg_v3), places=10)
        s = json.loads((V3.V3 / "36_ntprobnp" / "summary.json").read_text())
        self.assertTrue(set(s["lvef"]) >= {"train_n", "validation_n", "combined_model", "recalibration"})


@need(V3.V3 / "37_output_and_lvef_change" / "summary.json")
class ScoreBiomarker(unittest.TestCase):
    """Step 37: subsequent LVEF change uses only echocardiograms after the index ECG other than the index echocardiogram; the magnitude of change
    is taken as the smallest possible value; the figure data contain aggregates only."""

    def test_followup(self):
        f = pd.read_csv(FIGDATA / "biomarker_followup.csv")
        self.assertEqual(set(f.direction), {"decline", "recovery"})
        self.assertEqual(set(f.definition), {"category", "category_change10"})
        self.assertTrue((f.with_followup_echo <= f.index_patients).all() and (f.events <= f.with_followup_echo).all())
        self.assertTrue((f.events >= 10).all())
        keys = ["index_patients", "with_followup_echo", "events"]
        for _, g in f.groupby("definition"):
            pooled = g[g.set.eq("pooled")].set_index("direction")
            parts = g[g.set.isin(["test", "hf_fresh"])].groupby("direction")[keys].sum()
            self.assertTrue((pooled[keys].loc[parts.index] == parts).all().all())
        ti = pred("lvef_test_index")
        main = f[f.definition.eq("category")]
        self.assertEqual(int(main[(main.set == "test") & (main.direction == "decline")].index_patients.iloc[0]), int((ti.label == 0).sum()))
        # requiring a change of ≥10 percentage points leaves the population unchanged and can only reduce the events
        m = main.merge(f[f.definition.eq("category_change10")], on=["set", "direction"], suffixes=("", "_10"))
        self.assertTrue((m.with_followup_echo == m.with_followup_echo_10).all() and (m.events_10 <= m.events).all())
        k = pd.read_csv(FIGDATA / "biomarker_km.csv")
        self.assertTrue((k.at_risk >= 10).all() and k.cum_incidence.between(0, 1).all())

    def test_sensitivity(self):
        x = pd.read_csv(FIGDATA / "biomarker_sensitivity.csv")
        f = pd.read_csv(FIGDATA / "biomarker_followup.csv")
        self.assertTrue((x.events >= 10).all() and ((x.with_followup_echo - x.events) >= 10).all())
        # the later the start time, the smaller the population and the fewer the events; the 30-day row agrees with the main analysis
        for _, g in x.groupby(["definition", "set", "direction"]):
            g = g.sort_values("washout_days")
            self.assertTrue(g.with_followup_echo.is_monotonic_decreasing and g.events.is_monotonic_decreasing)
        m = x[x.washout_days.eq(30)].merge(f, on=["definition", "set", "direction"], suffixes=("", "_main"))
        self.assertTrue(len(m) and np.allclose(m.hr_per_0_1, m.hr_per_0_1_main) and (m.events == m.events_main).all())

    def test_followup_table_rules(self):
        m = step("37_output_and_lvef_change")
        t0 = pd.Timestamp("2020-01-01")
        base = pd.DataFrame({"pid": [1, 2, 3], "t0": t0, "label": [0, 0, 1], "lo0": [55.0, 60.0, 35.0], "hi0": [np.nan, 60.0, 35.0], "eid0": [10, 20, 30]})
        echo = pd.DataFrame({"pid": [1, 1, 1, 2, 2, 3, 3], "eid": [10, 11, 12, 21, 22, 31, 32],
                             "time": [t0 + pd.Timedelta(days=d) for d in (40, 20, 100, 50, 400, 45, 90)],
                             "y50": [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0], "lo": [40.0, 30.0, np.nan, 52.0, 60.0, 30.0, 50.0], "hi": [40.0, 30.0, 48.0, 52.0, np.nan, 30.0, np.nan]})
        echo.loc[3, "y50"] = 0.0                                             # patient 2, day 50: still ≥50%
        t = m.followup_table(base, echo, 30, 0.0).set_index("pid")
        self.assertEqual((t.loc[1, "event"], round(t.loc[1, "time"])), (1, 100))   # day 40 is the index echocardiogram itself and day 20 is within the washout period; neither counts
        self.assertEqual((t.loc[2, "event"], round(t.loc[2, "time"])), (0, 400))
        self.assertEqual((t.loc[3, "event"], round(t.loc[3, "time"])), (1, 90))
        t10 = m.followup_table(base, echo, 30, 10.0).set_index("pid")
        self.assertEqual(t10.loc[1, "event"], 0)                             # ">55%" → "<48%": minimum change 7 percentage points
        self.assertEqual(t10.loc[3, "event"], 1)                             # 35% → ">50%": at least 15 percentage points
        self.assertEqual(m.followup_table(base, echo, 0, 0.0).set_index("pid").loc[1, "time"].round(), 20)


@need(V3.V3 / "41_waveform_before_change" / "summary.json")
class WaveformBeforeChange(unittest.TestCase):
    """Step 41: population and events as in Step 37; the AUROC in the HF-ECGNet-EF row agrees with Step 37; the figure data contain aggregates only."""

    def test_consistent_with_step_78(self):
        ix = pd.read_csv(FIGDATA / "prechange_indices.csv")
        f = pd.read_csv(FIGDATA / "biomarker_followup.csv")
        f = f[f.definition.eq("category")]
        m = ix[ix.model.eq("HF-ECGNet-EF")].merge(f, on=["set", "direction"], suffixes=("", "_78"))
        self.assertEqual(len(m), 2)
        self.assertTrue((m.n == m.with_followup_echo).all() and (m.events == m.events_78).all())
        self.assertTrue(np.allclose(m.auroc, m.auroc_78, atol=1e-9))
        self.assertTrue((ix.events >= 10).all())

    def test_features(self):
        fe = pd.read_csv(FIGDATA / "prechange_features.csv")
        names = set(step("40_beat_features").NAMES)
        self.assertTrue(set(fe.feature) <= names and fe.groupby("direction").feature.nunique().eq(98).all())
        self.assertTrue((fe.q >= fe.p - 1e-12).all() and fe.hr.between(.2, 5).all())
        b = pd.read_csv(FIGDATA / "prechange_beats.csv")
        self.assertTrue((b.n >= 10).all() and b.groupby(["group", "lead"]).size().eq(400).all())


@need(V3.V3 / "42_waveform_subtypes" / "summary.json")
class WaveformSubtypes(unittest.TestCase):
    """Step 42: subtyping uses only positive ECGs of the training set and no labels; assignment rules; the figure data contain aggregates only
    and small cells are not exported."""

    @classmethod
    def setUpClass(cls):
        cls.m = step("42_waveform_subtypes")
        cls.su = pd.read_csv(FIGDATA / "subtype_summary.csv")
        cls.summary = json.loads((V3.V3 / "42_waveform_subtypes" / "summary.json").read_text())

    def test_subtyping_rules(self):
        m = self.m
        rng = np.random.default_rng(0)
        centres = np.array([[0, 0], [8, 0], [0, 8]], dtype=float)
        Z = np.concatenate([c + rng.normal(size=(200, 2)) for c in centres])
        qrs = np.repeat([150.0, 90.0, 120.0], 200)                         # the first cluster has the widest QRS and should be ordered last
        t = m.Subtyping(Z, qrs, 3)
        self.assertEqual(np.bincount(t.train_labels).tolist(), [200, 200, 200])
        self.assertTrue((t.train_labels[:200] == 2).all() and (t.train_labels[200:400] == 0).all())
        self.assertEqual(t.assign(np.array([[8.2, -.3], [0.1, 7.9]])).tolist(), [0, 1])
        lo, hi = m.wilson(50, 100)
        self.assertAlmostEqual(lo, .4038, places=3)
        self.assertAlmostEqual(hi, .5962, places=3)

    def test_training_only_and_counts(self):
        tr = self.su[self.su.set.eq("training") & self.su.k.eq(5)]
        self.assertEqual(int(tr.n.sum()), self.summary["training"]["screen_positive"])
        self.assertTrue(tr.qrs_median_ms.is_monotonic_increasing)
        oof = pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["subject_id"])
        self.assertFalse(set(oof.subject_id.astype(int)) & common.heldout())               # the out-of-fold rows used for subtyping contain no validation or test set patients
        for s, n in (("test", "lvef_test_index"), ("hf_fresh", "lvef_test_hf_followup")):
            d = pd.read_csv(V3.S19 / "predictions" / f"{n}.csv.gz", usecols=["label", "ecg_v3_recal"])
            pos = int((d[d.label.notna()].ecg_v3_recal >= self.summary["threshold_sens90"]).sum())
            self.assertEqual(int(self.su[self.su.set.eq(s) & self.su.k.eq(5)].n.sum()), pos)

    def test_aggregates_only(self):
        fu = pd.read_csv(FIGDATA / "subtype_followup.csv")
        self.assertTrue((fu.events.dropna() >= 10).all())
        self.assertTrue(fu[fu.n < 10][["events", "hr", "cum_incidence_1y"]].isna().all().all())
        km = pd.read_csv(FIGDATA / "subtype_km.csv")
        self.assertTrue((km.at_risk >= 10).all())
        self.assertTrue(self.su[self.su.n < 10][["lvef_lt50", "death_365d"]].isna().all().all())
        fl = pd.read_csv(FIGDATA / "subtype_flags.csv")
        self.assertTrue((fl.n >= 10).all() and fl.share.between(0, 1).all())
        rbbb = fl[fl.k.eq(5) & fl.finding.eq("RBBB")].set_index("subtype").share
        self.assertEqual(int(rbbb.idxmax()), 3)                             # subtype 3 has right bundle branch block morphology


@need(V3.V3 / "43_beyond_measurements" / "summary.json")
class BeyondMeasurements(unittest.TestCase):
    """Step 43: properties of the Shapley values and of the frequency-band decomposition; the median beat and full ECG rows agree with Steps 39
    and 20; the shares of the blocks sum to 1."""

    @classmethod
    def setUpClass(cls):
        cls.m = step("43_beyond_measurements")

    def test_shapley_and_bands(self):
        m = self.m
        add = {c: sum(a * b for a, b in zip(c, (1.0, 2.0, 3.0))) for c in m.COMBOS}
        self.assertTrue(np.allclose(m.shapley(add), [1, 2, 3]))
        rng = np.random.default_rng(0)
        game = {c: float(rng.normal()) for c in m.COMBOS}
        self.assertAlmostEqual(sum(m.shapley(game)), game[(1, 1, 1)] - game[(0, 0, 0)], places=10)
        e = rng.normal(size=(3, 12, 400)).astype(np.float32)
        self.assertLess(np.abs(sum(m.split_bands(e)) - e).max(), 1e-5)
        self.assertEqual(len(m.variants()), 20)
        P = {"b": np.ones((2, 12, 400), dtype=np.float32), "v": np.zeros((2, 12, 400), dtype=np.float32), "parts": {"leads": [np.full((2, 12, 400), k, dtype=np.float32) for k in (1, 2, 4)]}}
        self.assertTrue((m.build_input(P, "all_111") == 1).all() and (m.build_input(P, "all_000") == 0).all())
        self.assertTrue((m.build_input(P, "leads_101") == 5).all())
        x = m.build_input(P, "time_3")
        self.assertTrue((x[:, :, 60:80] == 1).all() and x.sum() == 2 * 12 * 20)
        x = m.build_input(P, "lead_11")
        self.assertTrue((x[:, 11] == 1).all() and x.sum() == 2 * 400)

    def test_layers_consistent_with_other_steps(self):
        ly = pd.read_csv(FIGDATA / "beyond_layers.csv")
        ck = pd.read_csv(FIGDATA / "morph_checks.csv")
        fid = ck[ck.input.eq("median beat tiled at own heart rate")].iloc[0]
        t = ly[ly.set.eq("test")].set_index("input")
        self.assertEqual(int(t.n.iloc[0]), int(fid.n))
        self.assertAlmostEqual(t.loc["Median beat", "auroc"], fid.auroc, delta=2e-3)
        self.assertAlmostEqual(t.loc["Full 10-s ECG", "auroc"], fid.auroc_full_ecg, places=9)
        self.assertAlmostEqual(t.loc["Median beat", "r2_full_ecg"], fid.pearson_logit ** 2, delta=5e-3)
        w = ly.pivot(index="set", columns="input", values="auroc")
        self.assertTrue((w["Median beat"] > w["Median beat, coarse shape (24 latent factors)"]).all())

    def test_shares_and_cache(self):
        sh = pd.read_csv(FIGDATA / "beyond_shapley.csv")
        self.assertTrue(np.allclose(sh.groupby(["set", "family", "metric"]).share.sum(), 1.0, atol=1e-9))
        self.assertEqual(len(sh), 3 * 3 * 3 * 2)
        pf = pd.read_csv(FIGDATA / "beyond_profile.csv")
        self.assertEqual(pf.groupby("set").size().tolist(), [32] * 3)
        for s in self.m.SETS:
            z = np.load(V3.V3 / "43_beyond_measurements" / f"logits_{s}.npz")
            self.assertEqual(len(z["all_111"]), int(z["keep"].sum()), s)
            self.assertTrue(np.isfinite(z["segment_010"]).all() and (z["qrs_off"] >= z["qrs_on"]).all(), s)
        cp = pd.read_csv(FIGDATA / "beyond_components.csv")
        self.assertTrue((cp.events >= 10).all() and cp.estimate.between(.3, 30).all())


@need(V3.V3 / "44_targeted_measurements" / "summary.json")
class TargetedMeasurements(unittest.TestCase):
    """Step 44: values of the supplementary measurements on a synthetic beat; the 98-item row agrees with Step 40; models are fitted on the
    training pool only."""

    def test_measure_on_synthetic_beat(self):
        m = step("44_targeted_measurements")
        t = (np.arange(400) - 150) * 2.0
        qrs = 1.0 * np.exp(-.5 * (t / 10) ** 2)
        pw = .12 * np.exp(-.5 * ((t + 160) / 18) ** 2)
        tw = .3 * np.exp(-.5 * ((t - 250) / 40) ** 2)
        beat = np.tile(qrs + pw + tw, (12, 1)).astype(np.float32)
        beat[1] = (qrs - .25 * np.exp(-.5 * ((t + 26) / 6) ** 2) + pw + tw).astype(np.float32)   # add a Q wave to lead II
        f = dict(zip(m.EXTRA, m.measure_extra(beat)))
        self.assertLess(f["q_rel_I"], .03)
        self.assertGreater(f["q_rel_II"], .1)
        self.assertGreater(f["q_dur_II"], f["q_dur_I"])
        self.assertTrue(90 <= f["p_time_I"] <= 150, f["p_time_I"])
        self.assertGreater(f["p_area_I"], 0)
        self.assertTrue(60 <= f["t_width_I"] <= 130, f["t_width_I"])
        self.assertGreater(f["t_area_I"], 0)
        self.assertEqual(len(m.EXTRA), 96)
        self.assertTrue(np.isnan(m.measure_extra(np.full((12, 400), np.nan, dtype=np.float32))).all())

    def test_consistent_with_step_81(self):
        tp = pd.read_csv(FIGDATA / "targeted_performance.csv")
        b = pd.read_csv(FIGDATA / "beat_index_performance.csv")
        for s in ("test", "hf_fresh", "echonext_test"):
            a = tp[tp.set.eq(s)].set_index("measurements").auroc
            r = b[b.set.eq(s)].set_index("model").auroc
            self.assertAlmostEqual(a["98 measurements"], r["All 98 measurements (XGBoost)"], places=6)
            self.assertAlmostEqual(a["HF-ECGNet-EF"], r["HF-ECGNet-EF"], places=9)
        s = json.loads((V3.V3 / "44_targeted_measurements" / "summary.json").read_text())
        s81 = json.loads((V3.V3 / "40_beat_features" / "summary.json").read_text())
        self.assertEqual(s["train_pool"]["ecgs"], s81["train_pool"]["ecgs"])
        self.assertEqual(s["added"], 96)


@need(V3.V3 / "45_recovery_score" / "summary.json")
class RecoveryWaveform(unittest.TestCase):
    """Step 45: cluster assignment rules; event definitions; training set patients include no held-out patients; the figure data contain
    aggregates only."""

    @classmethod
    def setUpClass(cls):
        cls.m = step("45_recovery_score")
        cls.summary = json.loads((V3.V3 / "45_recovery_score" / "summary.json").read_text())

    def test_clustering_on_synthetic_data(self):
        rng = np.random.default_rng(0)
        Z = np.concatenate([c + rng.normal(size=(150, 2)) for c in ([0, 0], [9, 0], [0, 9])])
        for alg in self.m.ALGORITHMS:
            lab = self.m.clustering(alg, 3, Z)(Z)
            self.assertEqual(sorted(np.bincount(lab).tolist()), [150, 150, 150], alg)
            self.assertEqual(len({lab[0], lab[150], lab[300]}), 3, alg)
        self.assertEqual(len(self.m.ALGORITHMS) * len(self.m.K_GRID), 18)

    def test_event_definitions(self):
        t0 = pd.Timestamp("2020-01-01")
        base = pd.DataFrame({"pid": [1, 2, 3], "t0": t0, "label": 1, "lo0": [48.0, 30.0, 35.0], "hi0": [48.0, 30.0, 35.0], "eid0": [10, 20, 30]})
        echo = pd.DataFrame({"pid": [1, 2, 3], "eid": [11, 21, 31], "time": t0 + pd.Timedelta(days=100), "y50": [0.0, 0.0, 1.0], "lo": [51.0, 55.0, 38.0], "hi": [51.0, 55.0, 38.0]})
        f = self.m.with_followup(base, echo).set_index("pid")
        self.assertEqual(f.event.tolist(), [1, 1, 0])                      # 48→51 and 30→55 are both category changes
        self.assertEqual(f.event10.tolist(), [0, 1, 0])                    # only 30→55 rises by at least 10 percentage points
        self.assertTrue((f.event10 <= f.event).all())

    def test_training_patients_and_counts(self):
        oof = pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["subject_id"])
        self.assertFalse(set(oof.subject_id.astype(int)) & common.heldout())               # training set patients include no validation or test set patients
        ix = pd.read_csv(FIGDATA / "recovery_index.csv")
        i = ix[ix.table.eq("index")].set_index("cohort")
        for s, name in self.m.COHORTS.items():
            self.assertEqual(int(i.n[name]), self.summary["cohorts"][s]["patients"])
        s83 = json.loads((V3.V3 / "42_waveform_subtypes" / "summary.json").read_text())
        self.assertEqual(int(i.n["MIMIC-IV test sets"]), s83["followup"]["k5_pooled_recovery"]["n"])
        self.assertEqual(int(i.events["MIMIC-IV test sets"]), s83["followup"]["k5_pooled_recovery"]["events"])
        g = pd.read_csv(FIGDATA / "recovery_grid.csv")
        k5 = g[g.algorithm.eq("k-means") & g.k.eq(5) & g.cohort.eq("MIMIC-IV test sets")].iloc[0]
        self.assertAlmostEqual(k5.hr, s83["followup"]["k5_pooled_recovery"]["wide"]["hr"], places=6)   # the rule-defined wide QRS cluster agrees with Step 42
        self.assertEqual(len(np.load(V3.V3 / "45_recovery_score" / "index_coefficients.npy")), 26)

    def test_aggregates_only(self):
        ix = pd.read_csv(FIGDATA / "recovery_index.csv")
        th = ix[ix.table.eq("thirds")]
        self.assertTrue((th.events.dropna() >= 10).all())
        for _, g in th.groupby("cohort"):
            if g.events_lt10.astype(bool).any():
                self.assertTrue(g[["events", "cum_incidence_2y"]].isna().all().all())
        km = pd.read_csv(FIGDATA / "recovery_km.csv")
        self.assertTrue((km.at_risk >= 10).all())
        self.assertFalse(set(km.cohort) & set(th[th.events_lt10.astype(bool)].cohort))
        g = pd.read_csv(FIGDATA / "recovery_grid.csv")
        self.assertTrue((g.wide_events.dropna() >= 10).all() and (g.wide_n.dropna() >= 10).all())
        mk = pd.read_csv(FIGDATA / "recovery_markers.csv")
        self.assertTrue((mk.with_marker.dropna() >= 10).all())
        tr = pd.read_csv(FIGDATA / "recovery_subtypes_training.csv")
        self.assertTrue((tr.events.dropna() >= 10).all())


@need(V3.V3 / "40_beat_features" / "summary.json")
class BeatFeatures(unittest.TestCase):
    """Steps 38–40: definitions of the waveform measurements; models are fitted on the training pool only; the network column agrees with the
    Step 19 predictions."""

    @classmethod
    def setUpClass(cls):
        cls.m = step("40_beat_features")

    def test_measure_on_synthetic_beat(self):
        m = self.m
        t = (np.arange(400) - 150) * 2.0                                   # ms, relative to the R peak
        r = 1.0 * np.exp(-.5 * (t / 12) ** 2) - .5 * np.exp(-.5 * ((t - 30) / 10) ** 2)   # R wave 1.0, S wave 0.5
        tw = .3 * np.exp(-.5 * ((t - 250) / 40) ** 2)
        beat = np.tile(r + tw, (12, 1)).astype(np.float32)
        beat[0] = (r - tw).astype(np.float32)                              # inverted T wave in lead I
        f = dict(zip(m.NAMES, m.measure(beat, 800.0)))
        self.assertAlmostEqual(f["heart_rate"], 75.0, places=3)
        self.assertTrue(60 <= f["qrs_dur"] <= 130, f["qrs_dur"])
        self.assertAlmostEqual(f["r_frac_II"], 1.0 / 1.5, delta=.06)
        self.assertGreater(f["t_rel_II"], .1)
        self.assertLess(f["t_rel_I"], -.1)
        self.assertTrue(np.isnan(m.measure(np.full((12, 400), np.nan, dtype=np.float32), 800.0)).all())

    def test_training_data_and_network_column(self):
        idx = pd.read_csv(V3.V3 / "38_median_beats" / "mimic_index.csv.gz")
        self.assertTrue(idx.path.is_unique)
        s = json.loads((V3.V3 / "39_beat_autoencoder" / "summary.json").read_text())
        ev = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", usecols=["ecg_path"])
        held = idx.path.astype(str).isin(set(ev.ecg_path.astype(str)) | set(pd.read_csv(V3.S13 / "hf_followup_eval_ids.csv.gz", usecols=["path"]).path.astype(str)))
        self.assertEqual(int(s["train_beats"]), int((~held & idx.n_beats.ge(3)).sum()))     # the autoencoder does not use beats from the validation or test sets
        p = pd.read_csv(FIGDATA / "beat_index_performance.csv")
        s67 = pd.read_csv(V3.S26 / "auroc_auprc.csv")
        for a, b in (("test", "MIMIC-IV test (v3)"), ("echonext_test", "EchoNext test")):
            got = float(p[(p.set == a) & (p.model == "HF-ECGNet-EF")].auroc.iloc[0])
            want = float(s67[(s67.set == b) & (s67.model == "ecg_v3")].auroc.iloc[0])
            self.assertAlmostEqual(got, want, places=10, msg=a)
        c = pd.read_csv(FIGDATA / "morph_checks.csv")
        mp_ = c[c.check.eq("morph")].probability.to_numpy()
        self.assertTrue((np.diff(mp_) > 0).all())                            # typical beats fed back to the network: the output rises monotonically


class Comparators(unittest.TestCase):
    """Steps 23–25: candidate variables and screening for the clinical model use the training set only; statement categories of the conventional
    ECG model; on synthetic data the screening method recovers the variables that carry signal."""
    S23, S24, S25 = V3.V3 / "23_clinical_candidates", V3.V3 / "24_clinical_screening", V3.V3 / "25_comparators"

    def test_statement_categories(self):
        from hflib import statements as ST
        self.assertEqual(len(ST.CATEGORIES), 30)
        self.assertTrue(set(ST.SUBGROUP12) <= set(ST.CATEGORIES))
        rep = pd.DataFrame({"study_id": [1, 2, 3], **{c: pd.Series([None] * 3, dtype=object) for c in ST.REPORT}})
        rep.loc[0, "report_0"], rep.loc[0, "report_1"] = "Sinus rhythm", "Left bundle branch block"
        rep.loc[1, "report_0"], rep.loc[1, "report_1"] = "Atrial fibrillation with PVC(s)", "Nonspecific T abnrm, anterolateral leads"
        rep.loc[2, "report_0"] = "Normal ECG"
        f = ST.flags(rep).set_index("study_id")
        self.assertEqual((f.loc[1, "flag_lbbb"], f.loc[1, "flag_af"]), (1, 0))
        self.assertEqual((f.loc[2, "flag_af"], f.loc[2, "flag_pvc"], f.loc[2, "flag_st_t"], f.loc[2, "flag_pac"]), (1, 1, 1, 0))
        self.assertEqual(int(f.loc[3].sum()), 0)

    def test_screening_recovers_signal(self):
        from hflib import screening as SC
        rng = np.random.default_rng(0)
        n = 1500
        X = pd.DataFrame(rng.normal(size=(n, 8)), columns=[f"x{i}" for i in range(8)])
        y = (rng.random(n) < 1 / (1 + np.exp(-(1.2 * X.x0 - 1.0 * X.x1)))).astype(int)
        folds = np.arange(n) % 5
        for f in (SC.lasso, SC.xgb_shap, SC.svm_rfe):
            sel, _ = f(X, y, folds)
            self.assertTrue({"x0", "x1"} <= set(sel), f.__name__)
            self.assertLess(len(sel), 8, f.__name__)

    @need(S23 / "candidates.csv", S24 / "selected.json", V3.S13 / "index_eval_ids.csv.gz")
    def test_candidates_and_screening_rows(self):
        cand = pd.read_csv(self.S23 / "candidates.csv")
        kept = cand[cand.kept]
        self.assertTrue((kept[["missing_mimic_lvef_train", "missing_mimic_mortality_train"]].max(axis=1) <= 0.30).all())
        self.assertTrue((cand[~cand.kept][["missing_mimic_lvef_train", "missing_mimic_mortality_train"]].max(axis=1) > 0.30).all())
        sel = json.loads((self.S24 / "selected.json").read_text())
        for name in ("lvef", "mortality_365d", "mortality_90d"):
            t = pd.read_csv(self.S24 / f"{name}_screening.csv")
            self.assertEqual(sorted(t.variable), sorted(kept.variable))
            self.assertTrue(((t.votes >= 3) == (t.selected == 1)).all())
            self.assertEqual(sorted(sel[name]["model"]), sorted(t[t.in_model.eq(1)].variable))
        self.assertTrue(set(V.EFFECT_V1) <= set(sel["mortality_365d"]["model"]))
        # screening rows = the selection rows of the training set, with no validation or test set patients
        oof = pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["subject_id"])
        held = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", usecols=["subject_id", "split"])
        self.assertEqual(sel["lvef"]["patients"], len(oof))
        self.assertFalse(set(oof.subject_id) & set(held[held.split.isin(["validation", "test"])].subject_id))
        common.assert_trainable(oof.subject_id, "screening rows")

    @need(S25 / "summary.json", V3.S19 / "predictions" / "lvef_test_index.csv.gz")
    def test_comparator_columns(self):
        s = json.loads((self.S25 / "summary.json").read_text())
        self.assertEqual(s["conventional_lvef"]["statement_categories"], 30)
        self.assertEqual(s["conventional_lvef"]["inputs"], 2 + len(V.CONV_ECG) + 30)
        t = pd.read_csv(V3.S19 / "predictions" / "lvef_test_index.csv.gz")
        for c in ("conv_full", "conv_meas", "clinical", "clinical_recal", "clin_ecg", "clinical6"):
            self.assertIn(c, t.columns)
            self.assertTrue(t[c].between(0, 1).all(), c)
        fig = pd.read_csv(V3.ROOT / "figures" / "data" / "lvef_clinical.csv")
        self.assertFalse({"subject_id", "hadm_id"} & set(fig.columns))
        self.assertTrue((fig.n >= 10).all())
