"""Unit tests for Layer-1 Universal Feature Library (min_features=0) & Scenario-Adaptive Diagnostics Library."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from chrono_harness.business_layer import BusinessProfileConfig
from chrono_harness.diagnostics_library import (
    PageHinkleyDriftDetector,
    ScenarioAdaptiveDiagnosticsSelector,
)
from chrono_harness.feature_library import (
    ZeroFloorCausalFeatureSelector,
    compile_tsfresh_sparse_params,
    extract_catch22_causal,
    extract_tsfresh_window,
)
from chrono_harness.phase4_hybrid import ChronoHarnessEngine


class TestFeatureAndDiagnosticsLibraries(unittest.TestCase):
    def setUp(self) -> None:
        self.exp_dir = Path(__file__).resolve().parents[1]
        self.hf_prof = BusinessProfileConfig.from_json(self.exp_dir / "ontologies" / "hf_energy_nwp_ontology.json")

    def test_zero_floor_selector_returns_zero_on_pure_noise(self) -> None:
        rng = np.random.default_rng(10)
        X = rng.normal(0, 1, size=(600, 35))
        y_noise = rng.normal(0, 1, size=600)
        names = [f"f_{i}" for i in range(35)]
        sel = ZeroFloorCausalFeatureSelector(max_features=16, fdr_q=0.05, min_abs_rho=0.08)
        rep = sel.fit_select(X, y_noise, names)
        # Critical requirement: NO lower bound -> pure noise must select 0 features!
        self.assertEqual(len(rep.selected_indices), 0)

    def test_zero_floor_selector_recovers_signal_and_prunes_duplicates(self) -> None:
        rng = np.random.default_rng(21)
        N = 720
        s1 = rng.normal(0, 1, size=N)
        s2 = rng.uniform(-2, 2, size=N)
        s1_dup = s1 * 1.001 + rng.normal(0, 0.01, size=N)  # collinear duplicate of s1
        noise = rng.normal(0, 1, size=(N, 25))
        X = np.column_stack([s1, s1_dup, s2, noise])
        y = 1.8 * s1 - 1.2 * s2 + rng.normal(0, 0.3, size=N)
        names = ["sig1", "sig1_dup", "sig2"] + [f"noise_{i}" for i in range(25)]

        sel = ZeroFloorCausalFeatureSelector(max_features=16, fdr_q=0.05, min_abs_rho=0.08, max_corr=0.90)
        rep = sel.fit_select(X, y, names)
        self.assertGreaterEqual(len(rep.selected_indices), 2)
        self.assertLessEqual(len(rep.selected_indices), 4)
        self.assertIn("sig2", rep.selected_names)
        # Collinear duplicate should be pruned (at most one of sig1 / sig1_dup kept)
        self.assertEqual(int("sig1" in rep.selected_names) + int("sig1_dup" in rep.selected_names), 1)

    def test_catch22_and_tsfresh_discover_then_compile(self) -> None:
        rng = np.random.default_rng(33)
        ctxs = [np.sin(np.linspace(0, 14 * np.pi, 168)) + rng.normal(0, 0.1, 168) for _ in range(6)]
        c22_vals, c22_names = extract_catch22_causal(ctxs[0], window=168)
        self.assertEqual(len(c22_vals), 22)
        self.assertEqual(len(c22_names), 22)

        # Discovery with MinimalFCParameters
        X_disc, cols_disc = extract_tsfresh_window(ctxs, fc_parameters=None, window=168)
        self.assertGreaterEqual(X_disc.shape[1], 5)
        # Compile ONLY 2 selected columns -> sparse online serving computes ONLY those 2!
        chosen = cols_disc[:2]
        sparse_params = compile_tsfresh_sparse_params(chosen)
        self.assertGreater(len(sparse_params), 0)
        X_sparse, cols_sparse = extract_tsfresh_window(ctxs[:2], fc_parameters=sparse_params, window=168)
        self.assertEqual(X_sparse.shape, (2, 2))
        self.assertEqual(set(cols_sparse), set(chosen))

    def test_scenario_adaptive_diagnostics_ontology_mask_and_self_benchmark(self) -> None:
        rng = np.random.default_rng(42)
        sel = ScenarioAdaptiveDiagnosticsSelector(max_clean_fpr=0.05)

        # 1. Solar (night_zero=True) must prune Probe1_BlockStep and Ruptures_Pelt
        solar_phys = self.hf_prof.ontology.asset_physics["Solar"]
        solar_adm = sel._ontology_admissible_names(solar_phys)
        self.assertNotIn("Probe1_BlockStep", solar_adm)
        self.assertNotIn("Ruptures_Pelt", solar_adm)

        # 2. Load (non_negative=True, night_zero=False) self-benchmarks on clean + synthetic faults
        load_phys = self.hf_prof.ontology.asset_physics["Load"]
        t = np.arange(168, dtype=np.float64)
        base_wave = 50.0 + 10.0 * np.sin(2.0 * np.pi * t / 24.0)
        clean_ctxs = [base_wave + rng.normal(0, 0.5, 168) for _ in range(45)]
        res = sel.select_for_scenario(clean_ctxs, load_phys, mase_denom=2.0)
        self.assertGreaterEqual(len(res.selected_detectors), 1)
        self.assertLessEqual(len(res.selected_detectors), 2)

        # 3. Streaming Page-Hinkley catches mean shift
        ph = PageHinkleyDriftDetector(delta=0.05, threshold=5.0, min_instances=15)
        triggered = False
        for i in range(45):
            if ph.update(0.5 if i < 25 else 2.5):
                triggered = True
        self.assertTrue(triggered)

    def test_end_to_end_auto_feature_and_adaptive_diag_zero_leakage(self) -> None:
        rng = np.random.default_rng(77)
        N, H = 55, 24
        origins = np.array([np.datetime64("2024-01-01") + np.timedelta64(i, "D") for i in range(N)])
        targets = (5.0 + rng.normal(0, 0.4, (N, H))).astype(np.float32)
        ds1 = SimpleNamespace(
            name="Liander_Wind_Dronten",
            unit="p.u.",
            non_negative=True,
            origins=origins,
            contexts=[np.full(168, 5.0, dtype=np.float64) + rng.normal(0, 0.1, 168) for _ in range(N)],
            targets=targets.copy(),
            observed_targets=targets.copy(),
            valid_mask=np.ones(N, dtype=bool),
            seasonal_naive=np.full((N, H), 5.0, dtype=np.float32),
            mase_denom=0.5,
            maturity_lag_days=3,
        )
        targets_mut = targets.copy()
        targets_mut[38:] += 80.0
        ds2 = SimpleNamespace(**{**ds1.__dict__, "targets": targets_mut, "observed_targets": targets_mut.copy()})

        p_base = np.full((N, H), 5.0, dtype=np.float32)
        q_base = np.stack([p_base - 0.5, p_base, p_base + 0.5], axis=1)
        bb = {"C2": (p_base, q_base), "T30": (p_base + 0.1, q_base + 0.1)}
        nwp = [{"wind_speed_80m": rng.uniform(3.0, 12.0, H).astype(np.float32)} for _ in range(N)]

        eng = ChronoHarnessEngine(self.hf_prof)
        r1 = eng.run(ds1, "Wind", bb, exogenous_dicts=nwp, exogenous_keys=["wind_speed_80m"], use_auto_feature_selection=True, use_adaptive_diagnostics=True)
        r2 = eng.run(ds2, "Wind", bb, exogenous_dicts=nwp, exogenous_keys=["wind_speed_80m"], use_auto_feature_selection=True, use_adaptive_diagnostics=True)
        np.testing.assert_allclose(r1["pred_pt"][:41], r2["pred_pt"][:41], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
