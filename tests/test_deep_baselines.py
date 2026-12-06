"""Unit & causal invariance tests for Tier 2 Deep Learning baselines (DLinear, PatchTST, iTransformer, TiDE)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from chrono_harness.deep_baselines import run_deep_baseline_full_y1, run_deep_baseline_rolling
from tsfm_eval.data_loader import EnergyDataset


def _make_synthetic_dataset(n_days: int = 30, non_negative: bool = True) -> tuple[EnergyDataset, list[dict[str, np.ndarray]]]:
    rng = np.random.default_rng(7)
    origins = pd.date_range("2024-01-10", periods=n_days, freq="1D", tz="UTC")
    contexts = [np.abs(np.sin(np.linspace(0, 14 * np.pi, 168)) + 1.5 + 0.1 * rng.standard_normal(168)).astype(np.float32) for _ in range(n_days)]
    targets = np.stack([np.abs(np.sin(np.linspace(0, 2 * np.pi, 24)) + 1.5 + 0.1 * rng.standard_normal(24)).astype(np.float32) for _ in range(n_days)], axis=0)
    sn = targets.copy()
    valid_mask = np.ones(n_days, dtype=bool)
    ds = EnergyDataset(
        name="SynTest",
        unit="MW",
        non_negative=non_negative,
        origins=origins,
        contexts=contexts,
        targets=targets,
        observed_targets=targets.copy(),
        seasonal_naive=sn,
        valid_mask=valid_mask,
        mase_denom=0.5,
    )
    cov_list = [
        {
            "ghi": rng.normal(0.0, 1.0, 51).astype(np.float32),
            "temp": rng.normal(10.0, 3.0, 51).astype(np.float32),
            "hour_sin": np.sin(np.linspace(0, 2 * np.pi, 51)).astype(np.float32),
        }
        for _ in range(n_days)
    ]
    return ds, cov_list


class TestDeepBaselines(unittest.TestCase):
    def test_shapes_monotonic_and_nonneg(self) -> None:
        ds, cov_list = _make_synthetic_dataset(n_days=25, non_negative=True)
        for model_name in ["DLinear", "PatchTST", "iTransformer", "TiDE"]:
            for has_exog in [True, False]:
                with self.subTest(model=model_name, has_exog=has_exog):
                    pts, qs, elapsed = run_deep_baseline_rolling(
                        model_name, ds, cov_list, has_exog=has_exog, init_epochs=3, update_epochs=2, retrain_every=10, device="cpu"
                    )
                    self.assertEqual(pts.shape, (25, 24))
                    self.assertEqual(qs.shape, (25, 9, 24))
                    self.assertGreaterEqual(elapsed, 0.0)
                    self.assertTrue(np.all(np.isfinite(pts)))
                    self.assertTrue(np.all(np.isfinite(qs)))
                    self.assertTrue(np.all(pts >= 0.0))
                    self.assertTrue(np.all(qs >= 0.0))
                    self.assertTrue(np.all(np.diff(qs, axis=1) >= -1e-6))

    def test_strict_causal_invariance(self) -> None:
        for model_name in ["DLinear", "PatchTST", "iTransformer", "TiDE"]:
            with self.subTest(model=model_name):
                ds1, cov1 = _make_synthetic_dataset(n_days=25, non_negative=False)
                ds2, cov2 = _make_synthetic_dataset(n_days=25, non_negative=False)
                ds2.targets[15:] = 9999.0
                pts1, qs1, _ = run_deep_baseline_rolling(
                    model_name, ds1, cov1, has_exog=True, init_epochs=3, update_epochs=2, retrain_every=10, device="cpu"
                )
                pts2, qs2, _ = run_deep_baseline_rolling(
                    model_name, ds2, cov2, has_exog=True, init_epochs=3, update_epochs=2, retrain_every=10, device="cpu"
                )
                np.testing.assert_allclose(pts1[:16], pts2[:16], atol=1e-6)
                np.testing.assert_allclose(qs1[:16], qs2[:16], atol=1e-6)

    def test_full_y1_split_and_causal_invariance(self) -> None:
        for model_name in ["DLinear", "PatchTST", "iTransformer", "TiDE"]:
            with self.subTest(model=model_name):
                ds1, cov1 = _make_synthetic_dataset(n_days=60, non_negative=True)
                ds2, cov2 = _make_synthetic_dataset(n_days=60, non_negative=True)
                ds2.targets[40:] = 9999.0
                pts1, qs1, _ = run_deep_baseline_full_y1(
                    model_name, ds1, cov1, split_day=40, max_epochs=8, patience=4, device="cpu"
                )
                pts2, qs2, _ = run_deep_baseline_full_y1(
                    model_name, ds2, cov2, split_day=40, max_epochs=8, patience=4, device="cpu"
                )
                self.assertTrue(np.all(np.isfinite(pts1[40:])))
                self.assertTrue(np.all(np.isfinite(qs1[40:])))
                self.assertTrue(np.all(pts1[40:] >= 0.0))
                self.assertTrue(np.all(np.diff(qs1[40:], axis=1) >= -1e-6))
                np.testing.assert_allclose(pts1[40:], pts2[40:], atol=1e-6)
                np.testing.assert_allclose(qs1[40:], qs2[40:], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
