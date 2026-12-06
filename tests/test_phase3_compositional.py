"""Unit tests for Phase 3 Compositional Pipeline Synthesis, Probe 1 v3, E-Value Risk Envelope, and HF NWP Loader."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chrono_harness.fook_ontology import (
    ASSET_PHYSICS,
    DomainOntologyConfig,
    detect_short_spikes_and_freeze,
    sanitize_short_spikes_and_freeze,
)
from chrono_harness.phase3_compositional import (
    ContextualResidualCorrector,
    EValueRiskEnvelope,
    KernelMultiYearMemory,
)


class TestPhase3Compositional(unittest.TestCase):
    def test_probe1_v3_sensor_freeze_and_short_spike(self) -> None:
        rng = np.random.default_rng(7)
        t = np.arange(336)
        base = 50000.0 + 8000.0 * np.sin(2 * np.pi * t / 24.0) + rng.normal(0, 300, size=336)
        nb = base * 0.8 + rng.normal(0, 200, size=336)

        # Inject 8h F2 sensor freeze at [-30:-22] and 4h short +50% spike at [-10:-6]
        corrupted = base.copy()
        corrupted[-30:-22] = corrupted[-31]
        corrupted[-10:-6] *= 1.50

        frz, spk = detect_short_spikes_and_freeze(corrupted, ASSET_PHYSICS["Load"], mase_denom=2500.0, neighbor_contexts=[nb])
        self.assertGreaterEqual(len(frz), 6, f"Expected F2 freeze detection, got {frz}")
        self.assertGreaterEqual(len(spk), 3, f"Expected <12h short spike detection, got {spk}")

        cleaned = sanitize_short_spikes_and_freeze(corrupted, frz, spk)
        # Cleaned short-spike window should return close to base
        self.assertLess(float(np.mean(np.abs(cleaned[-10:-6] - base[-10:-6]))), 2500.0)

    def test_contextual_residual_strict_oos_gating(self) -> None:
        cr = ContextualResidualCorrector(mase_denom=10.0, min_matured_days=21, enabled=True)
        dt = np.datetime64("2024-06-01T00:00:00")
        anc = np.full(24, 100.0, dtype=np.float32)
        nwp = np.ones((24, 3), dtype=np.float32)
        # Before warmup, residual must be strictly zero
        phi = cr.build_features(dt, anc, [anc, anc], nwp, scale=100.0)
        shr, raw = cr.predict_residual(phi, scale=100.0)
        self.assertEqual(float(np.max(np.abs(shr))), 0.0)

        # Feed 55 days with consistent +12.0 systematic bias -> OOS MAE gate should activate
        for d in range(55):
            d_dt = dt + np.timedelta64(d, "D")
            phi_d = cr.build_features(d_dt, anc, [anc, anc], nwp, scale=100.0)
            _, raw_d = cr.predict_residual(phi_d, scale=100.0)
            y_d = anc + 12.0
            cr.update(phi_d, y_d, anc, raw_d, nwp, scale=100.0)
        self.assertTrue(cr.is_oos_beneficial())
        self.assertGreater(cr.shrinkage, 0.15)

    def test_kernel_multiyear_memory_optimal_shrinkage(self) -> None:
        mem = KernelMultiYearMemory(enabled=True)
        base_dt = np.datetime64("2023-01-01T00:00:00")
        anc = 100.0 + 20.0 * np.sin(2 * np.pi * np.arange(24) / 24.0)
        for d in range(365):
            dt = base_dt + np.timedelta64(d, "D")
            mem.add_matured(d, dt, np.full(24, 15.0), anc, anchor_scale=100.0, is_clean=True)

        # Feed 6 Year-2 weekday days with matching +15.0 residual -> beneficial=True
        for d in range(370, 380):
            dt = base_dt + np.timedelta64(d, "D")
            _, _, raw_rel = mem.query(d, dt, anc, anchor_scale=100.0)
            if np.any(raw_rel != 0.0):
                mem.update_oos_shrinkage(dt, np.full(24, 0.15), raw_rel)
        self.assertTrue(mem.regime_beneficial["weekday"] or mem.regime_beneficial["weekend"])

    def test_e_value_risk_envelope_rollback(self) -> None:
        env = EValueRiskEnvelope(alpha=0.05, eta=2.0, enabled=True)
        triggered = False
        # Feed sustained severe harm -> E-process must cross 1/alpha = 20 and trigger rollback
        for _ in range(15):
            if env.update(err_comp=200.0, err_anchor=100.0, scale=100.0):
                triggered = True
                break
        self.assertTrue(triggered)
        self.assertEqual(env.rollbacks, 1)
        self.assertFalse(env.is_safe_to_compose())

    def test_hf_nwp_ontology_json_load(self) -> None:
        cfg = DomainOntologyConfig.from_json(ROOT / "ontologies" / "hf_energy_nwp_ontology.json")
        self.assertEqual(cfg.name, "hf_public_energy_nwp_ontology")
        self.assertTrue(cfg.asset_physics["Solar"]["night_zero"])
        self.assertIn("Liander_Solar_Westwoud", cfg.spatial_topology)


if __name__ == "__main__":
    unittest.main()
