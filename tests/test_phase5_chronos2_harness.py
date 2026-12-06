"""Unit tests for Phase 5 Single-TSFM (Chronos-2 Only) Unified Operational Harness (Directions A, B, C, D)."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from chrono_harness.business_layer import BusinessProfileConfig
from chrono_harness.phase5_chronos2_harness import (
    MultiplicativeAsymmetricTailACI,
    Phase5Chronos2Harness,
)
from chrono_harness.tsfm_forward_selector import (
    TSFMForwardFeatureSelector,
    augment_cov_list_with_derived_features,
    build_candidate_units,
)


class TestPhase5Chronos2Harness(unittest.TestCase):
    def setUp(self) -> None:
        self.exp_dir = Path(__file__).resolve().parents[1]
        self.hf_prof = BusinessProfileConfig.from_json(self.exp_dir / "ontologies" / "hf_energy_nwp_ontology.json")

    def test_direction_a_bidirectional_and_derived_features(self) -> None:
        cov_list = [{"wind_speed_80m": np.linspace(2.0, 12.0, 100, dtype=np.float32)}]
        aug = augment_cov_list_with_derived_features(cov_list, self.hf_prof.get_feature_transforms("Wind"))
        self.assertIn("derived_tr_0", aug[0])  # v^2
        self.assertIn("derived_tr_1", aug[0])  # v^3

        # Bidirectional backward elimination drops a noisy channel from AllFeats
        y_cal = np.zeros((21, 24), dtype=np.float64)
        units = build_candidate_units(["good_a", "good_b", "bad_noise"])

        def mock_pred(idxs, keys):
            s = set(keys)
            # Only the JOINT pair (good_a + good_b) has low error (0.5); individually each is 1.9 vs null 2.0!
            if "good_a" in s and "good_b" in s:
                err = 0.5 + (0.6 if "bad_noise" in s else 0.0)
            else:
                err = 2.0 + (0.3 if "bad_noise" in s else 0.0)
            return np.full((len(idxs), 24), err, dtype=np.float64)

        sel = TSFMForwardFeatureSelector(min_marginal_gain=0.01, min_step_gain=0.01)
        tr = sel.select(38, list(range(21)), y_cal, units, mock_pred)
        # Backward elimination from AllFeats finds {good_a, good_b} and drops bad_noise!
        self.assertEqual(set(tr.selected_units), {"good_a", "good_b"})

    def test_direction_b_multiplicative_tail_aci_shrinks_overwide_intervals(self) -> None:
        cal = MultiplicativeAsymmetricTailACI(mase_denom=0.1, target_alpha=0.20, lr_scale=0.15)
        pt = np.full(24, 0.5, dtype=np.float32)
        # Overly wide raw interval [0.0, 1.0] where true y is tightly in [0.46, 0.54] -> 100% raw coverage
        q_raw = np.stack([np.zeros(24), pt, np.ones(24)], axis=0).astype(np.float32)
        for _ in range(40):
            q_cal = cal.calibrate(pt, q_raw, non_negative=True)
            y = np.full(24, 0.50, dtype=np.float32)
            cal.update(y, q_cal)
        # Multiplicative scale must shrink significantly below 0.5 to tighten overly wide intervals!
        self.assertLess(cal.s_lo, 0.5)
        self.assertLess(cal.s_hi, 0.5)
        self.assertLess(float(q_cal[-1, 0] - q_cal[0, 0]), 0.45)

    def test_direction_b_live_reinfer_and_zero_future_leakage(self) -> None:
        rng = np.random.default_rng(17)
        N, H = 55, 24
        origins = np.array([np.datetime64("2024-01-01") + np.timedelta64(i, "D") for i in range(N)])
        targets = (10.0 + rng.normal(0, 0.4, (N, H))).astype(np.float32)
        ctxs = [np.full(168, 10.0, dtype=np.float64) + rng.normal(0, 0.2, 168) for _ in range(N)]
        # Inject an obvious sensor freeze on day 35 context
        ctxs[35][-24:] = 10.0

        ds1 = SimpleNamespace(
            name="Liander_Wind_Opmeer",
            unit="p.u.",
            non_negative=True,
            origins=origins,
            contexts=ctxs,
            targets=targets.copy(),
            observed_targets=targets.copy(),
            valid_mask=np.ones(N, dtype=bool),
            seasonal_naive=np.full((N, H), 10.0, dtype=np.float32),
            mase_denom=0.5,
            maturity_lag_days=3,
        )
        targets_mut = targets.copy()
        targets_mut[38:] += 99.0
        ds2 = SimpleNamespace(**{**ds1.__dict__, "targets": targets_mut, "observed_targets": targets_mut.copy()})

        p_all = np.full((N, H), 10.0, dtype=np.float32)
        q_all = np.stack([p_all - 1.0, p_all, p_all + 1.0], axis=1)
        p_sel = np.full((N, H), 10.05, dtype=np.float32)
        q_sel = np.stack([p_sel - 1.0, p_sel, p_sel + 1.0], axis=1)

        def mock_live_reinfer(_t, _clean_ctx):
            return np.full(H, 10.0, dtype=np.float32), np.stack([np.full(H, 9.0), np.full(H, 10.0), np.full(H, 11.0)], axis=0).astype(np.float32)

        h = Phase5Chronos2Harness(self.hf_prof, use_laya=False)
        r1 = h.run(ds1, "Wind", (p_all, q_all), (p_sel, q_sel), live_reinfer_fn=mock_live_reinfer)
        r2 = h.run(ds2, "Wind", (p_all, q_all), (p_sel, q_sel), live_reinfer_fn=mock_live_reinfer)

        self.assertGreaterEqual(r1["live_reinfer_calls"], 1)
        np.testing.assert_allclose(r1["pred_pt"][:41], r2["pred_pt"][:41], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
