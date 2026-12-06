"""Unit tests for Phase 4: Ontology-Guided Multi-Scale TS-RAG + Hybrid Residual Expert (Directions 1–5)."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from chrono_harness.fook_ontology import DomainOntologyConfig
from chrono_harness.phase4_hybrid import (
    AsymmetricTailACI,
    HorizonAwareBackbonePool,
    OntologyGuidedResidualExpert,
    OntologyMultiScaleMemory,
    run_phase4_hybrid_loop,
    run_standalone_gbdt_baseline,
)


class TestPhase4Hybrid(unittest.TestCase):
    def setUp(self) -> None:
        self.exp_dir = Path(__file__).resolve().parents[1]
        self.hf_ont = DomainOntologyConfig.from_json(self.exp_dir / "ontologies" / "hf_energy_nwp_ontology.json")
        self.opsd_ont = DomainOntologyConfig.from_json(self.exp_dir / "ontologies" / "power_grid_ontology.json")

    def test_pillar4_ontology_similarity_dimensions(self) -> None:
        load_dims = self.hf_ont.get_similarity_spec("Load")["active_dims"]
        solar_dims = self.hf_ont.get_similarity_spec("Solar")["active_dims"]
        wind_dims = self.hf_ont.get_similarity_spec("Wind")["active_dims"]

        self.assertIn("weekly_same_dow", load_dims)
        self.assertIn("yearly_cross_year", load_dims)
        self.assertNotIn("weekly_same_dow", solar_dims)
        self.assertIn("weather_analog_day", solar_dims)
        self.assertNotIn("weekly_same_dow", wind_dims)
        self.assertNotIn("yearly_cross_year", wind_dims)
        self.assertEqual(wind_dims, ["intra_day_recent", "weather_analog_day"])

    def test_d2_horizon_aware_backbone_pool(self) -> None:
        rng = np.random.default_rng(7)
        pool = HorizonAwareBackbonePool(["M0", "M1"], mase_denom=1.0, use_horizon_weights=True)
        # M0 is accurate at night (0..10), terrible midday/evening (11..23); M1 is opposite
        for d in range(45):
            y = np.ones(24, dtype=np.float32) * 10.0 + rng.normal(0, 0.1, 24).astype(np.float32)
            m0 = y.copy()
            m0[11:] += 4.0
            m1 = y.copy()
            m1[:11] += 4.0
            q0 = np.stack([m0 - 1, m0, m0 + 1], axis=0)
            q1 = np.stack([m1 - 1, m1, m1 + 1], axis=0)
            cands = pool.combine(d, [m0, m1], [q0, q1])
            if d >= 35:
                mae_hor = float(np.mean(np.abs(y - cands["BB_Horizon_Pool"][0])))
                mae_glob = float(np.mean(np.abs(y - cands["BB_Global_Pool"][0])))
                self.assertLess(mae_hor, mae_glob)
            pool.update(d, [m0, m1], y)

    def test_d3_multiscale_memory_weather_analog_and_graceful_fallback(self) -> None:
        # 1. Without NWP keys, weather_analog_day is gracefully omitted
        mem_no_nwp = OntologyMultiScaleMemory("Wind", self.hf_ont, mase_denom=0.1, available_nwp_keys=[])
        self.assertNotIn("weather_analog_day", mem_no_nwp.active_dims)

        # 2. With NWP keys, weather_analog_day activates and retrieves matching regime residual
        mem = OntologyMultiScaleMemory("Wind", self.hf_ont, mase_denom=1.0, available_nwp_keys=["wind_speed_80m"])
        self.assertIn("weather_analog_day", mem.active_dims)
        base_dt = np.datetime64("2024-01-01")
        for d in range(40):
            dt = base_dt + np.timedelta64(d, "D")
            high_wind = (d % 2 == 0)
            ws = np.full(24, 14.0 if high_wind else 4.0, dtype=np.float32)
            anc = np.full(24, 0.5, dtype=np.float32)
            # Systematic positive bias on high wind, negative on low wind
            y = anc + (0.25 if high_wind else -0.25)
            mem.query(d, dt, anc, {"wind_speed_80m": ws})
            mem.update(d, dt, anc, y, {"wind_speed_80m": ws}, is_clean=True)

        comb, rag, dim_map = mem.query(41, base_dt + np.timedelta64(41, "D"), np.full(24, 0.5), {"wind_speed_80m": np.full(24, 14.0)})
        self.assertGreater(float(np.mean(dim_map["weather_analog_day"])), 0.15)
        self.assertGreater(rag.shape[1], 0)

    def test_d1_residual_expert_cold_start_and_nonlinear_gain(self) -> None:
        rng = np.random.default_rng(123)
        expert = OntologyGuidedResidualExpert("Wind", mase_denom=1.0, nwp_keys=["wind_speed_80m"], min_matured_days=21, retrain_every=7)
        base_dt = np.datetime64("2024-01-01")
        oos_base_errs, oos_exp_errs = [], []

        for d in range(85):
            dt = base_dt + np.timedelta64(d, "D")
            ws = rng.uniform(2.0, 15.0, size=24).astype(np.float32)
            ctx = np.ones(168, dtype=np.float64) * 5.0
            anc = np.full(24, 5.0, dtype=np.float32)
            q = np.stack([anc - 1, anc, anc + 1], axis=0)
            # True nonlinear cubic wind residual
            true_res = 0.002 * (ws.astype(np.float64) ** 3) - 1.5
            y = (anc.astype(np.float64) + true_res + rng.normal(0, 0.08, 24)).astype(np.float32)
            X = expert.build_features(dt, ctx, anc, q, [anc, anc], {"wind_speed_80m": ws}, np.zeros((24, 0)))
            shrunk_res, _ = expert.predict(d, X)
            if d < 21:
                self.assertEqual(float(np.max(np.abs(shrunk_res))), 0.0)
            if d >= 55:
                oos_base_errs.append(float(np.mean(np.abs(y - anc))))
                oos_exp_errs.append(float(np.mean(np.abs(y - (anc + shrunk_res)))))
            expert.update(d, X, anc, y, is_clean=True)

        self.assertGreater(expert.alpha, 0.3)
        self.assertLess(float(np.mean(oos_exp_errs)), 0.5 * float(np.mean(oos_base_errs)))

    def test_d5_asymmetric_tail_aci(self) -> None:
        cal = AsymmetricTailACI(mase_denom=1.0, target_alpha=0.20, gamma=0.10, asymmetric=True)
        pt = np.full(24, 5.0, dtype=np.float32)
        q_raw = np.stack([pt - 0.5, pt, pt + 0.5], axis=0)
        # Skewed errors: frequent upper violations, zero lower violations
        for _ in range(25):
            q_cal = cal.calibrate(pt, q_raw, non_negative=True)
            y = np.full(24, 6.5, dtype=np.float32)
            cal.update(y, q_cal)
        self.assertGreater(cal.pad_hi, cal.pad_lo)
        self.assertLess(cal.pad_lo, 0.0)

    def test_phase4_end_to_end_zero_future_leakage(self) -> None:
        rng = np.random.default_rng(99)
        N, H = 60, 24
        origins = np.array([np.datetime64("2024-01-01") + np.timedelta64(i, "D") for i in range(N)])
        targets = (5.0 + rng.normal(0, 0.5, (N, H))).astype(np.float32)
        contexts = [np.full(168, 5.0, dtype=np.float64) for _ in range(N)]
        sn = np.full((N, H), 5.0, dtype=np.float32)
        ds1 = SimpleNamespace(
            name="Liander_Wind_Dronten",
            unit="p.u.",
            non_negative=True,
            origins=origins,
            contexts=contexts,
            targets=targets.copy(),
            observed_targets=targets.copy(),
            valid_mask=np.ones(N, dtype=bool),
            seasonal_naive=sn,
            mase_denom=0.5,
            maturity_lag_days=3,
        )
        # Mutate future targets from day 40 onward -> predictions on days 0..42 MUST be bit-for-bit identical!
        targets_mut = targets.copy()
        targets_mut[40:] += 50.0
        ds2 = SimpleNamespace(**{**ds1.__dict__, "targets": targets_mut, "observed_targets": targets_mut.copy()})

        p_base = np.full((N, H), 5.0, dtype=np.float32)
        q_base = np.stack([p_base - 0.5, p_base, p_base + 0.5], axis=1)
        bb = {"C2": (p_base, q_base), "T30": (p_base + 0.1, q_base + 0.1)}
        nwp = [{"wind_speed_80m": rng.uniform(3.0, 12.0, H).astype(np.float32)} for _ in range(N)]

        r1 = run_phase4_hybrid_loop(ds1, "Wind", bb, self.hf_ont, future_nwp_dicts=nwp, nwp_keys=["wind_speed_80m"])
        r2 = run_phase4_hybrid_loop(ds2, "Wind", bb, self.hf_ont, future_nwp_dicts=nwp, nwp_keys=["wind_speed_80m"])
        np.testing.assert_allclose(r1["pred_pt"][:43], r2["pred_pt"][:43], atol=1e-6)

        # Standalone GBDT baseline also satisfies strict causality
        g1, _ = run_standalone_gbdt_baseline(ds1, "Wind", self.hf_ont, future_nwp_dicts=nwp, nwp_keys=["wind_speed_80m"])
        g2, _ = run_standalone_gbdt_baseline(ds2, "Wind", self.hf_ont, future_nwp_dicts=nwp, nwp_keys=["wind_speed_80m"])
        np.testing.assert_allclose(g1[:43], g2[:43], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
