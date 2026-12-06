"""Unit tests for TSFMForwardFeatureSelector (min_features=0) & Graded Anomaly Triage."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from chrono_harness.business_layer import BusinessProfileConfig
from chrono_harness.phase4_hybrid import ChronoHarnessEngine
from chrono_harness.tsfm_forward_selector import (
    TSFMForwardFeatureSelector,
    build_candidate_units,
)


class TestTSFMForwardSelector(unittest.TestCase):
    def test_zero_floor_returns_empty_when_all_features_hurt(self) -> None:
        rng = np.random.default_rng(11)
        y_cal = rng.normal(10.0, 1.0, size=(21, 24))
        units = build_candidate_units(["bad_nwp", "hour_sin", "hour_cos"])

        def mock_predict(idxs, keys):
            # Univariate error = 1.0; adding ANY feature makes error worse (1.3)!
            err = 1.0 if len(keys) == 0 else 1.3
            return y_cal + err

        sel = TSFMForwardFeatureSelector(min_marginal_gain=0.003, min_step_gain=0.002)
        tr = sel.select(24, list(range(21)), y_cal, units, mock_predict)
        self.assertEqual(tr.selected_units, [])
        self.assertEqual(tr.selected_keys, [])
        self.assertAlmostEqual(tr.rel_gain_pct, 0.0, places=5)

    def test_greedy_forward_picks_helpful_and_drops_harmful_and_redundant(self) -> None:
        y_cal = np.zeros((21, 24), dtype=np.float64)
        units = build_candidate_units(["wind_80m", "wind_dup", "cloud_good", "noise_bad", "hour_sin"])

        def mock_predict(idxs, keys):
            s = set(keys)
            # Base MAE = 2.0; wind_80m cuts error by 0.8; wind_dup is redundant with wind_80m;
            # cloud_good cuts error by 0.3; noise_bad adds +0.4; calendar adds +0.2
            err = 2.0
            if "wind_80m" in s or "wind_dup" in s:
                err -= 0.8
            if "cloud_good" in s:
                err -= 0.3
            if "noise_bad" in s:
                err += 0.4
            if "hour_sin" in s:
                err += 0.2
            return np.full((len(idxs), 24), err, dtype=np.float64)

        sel = TSFMForwardFeatureSelector(min_marginal_gain=0.003, min_step_gain=0.002)
        tr = sel.select(24, list(range(21)), y_cal, units, mock_predict)
        self.assertEqual(len(tr.selected_units), 2)
        self.assertIn("cloud_good", tr.selected_units)
        # Exactly one of wind_80m / wind_dup picked, noise_bad & calendar_group rejected
        self.assertEqual(int("wind_80m" in tr.selected_units) + int("wind_dup" in tr.selected_units), 1)
        self.assertNotIn("noise_bad", tr.selected_units)
        self.assertNotIn("calendar_group", tr.selected_units)
        self.assertGreater(tr.rel_gain_pct, 50.0)

    def test_graded_triage_preserves_residual_inference_on_shield_training_only(self) -> None:
        exp_dir = Path(__file__).resolve().parents[1]
        prof = BusinessProfileConfig.from_json(exp_dir / "ontologies" / "hf_energy_nwp_ontology.json")
        eng = ChronoHarnessEngine(prof)

        rng = np.random.default_rng(5)
        N, H = 45, 24
        origins = np.array([np.datetime64("2024-01-01") + np.timedelta64(i, "D") for i in range(N)])
        targets = (5.0 + rng.normal(0, 0.2, (N, H))).astype(np.float32)
        ds = SimpleNamespace(
            name="Liander_Solar_Westwoud",
            unit="p.u.",
            non_negative=True,
            origins=origins,
            contexts=[np.full(168, 5.0, dtype=np.float64) + rng.normal(0, 0.05, 168) for _ in range(N)],
            targets=targets,
            observed_targets=targets.copy(),
            valid_mask=np.ones(N, dtype=bool),
            seasonal_naive=np.full((N, H), 5.0, dtype=np.float32),
            mase_denom=0.5,
            maturity_lag_days=3,
        )
        p_base = np.full((N, H), 5.0, dtype=np.float32)
        q_base = np.stack([p_base - 0.5, p_base, p_base + 0.5], axis=1)
        bb = {"C2": (p_base, q_base), "T30": (p_base + 0.1, q_base + 0.1)}
        out = eng.run(ds, "Solar", bb, use_adaptive_diagnostics=True)
        # On clean solar data, PyOD_ECOD only shields training -> hard spike_days MUST be 0!
        self.assertEqual(out["spike_days"], 0)


if __name__ == "__main__":
    unittest.main()
