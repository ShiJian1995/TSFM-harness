"""Unit tests verifying strict Two-Layer Decoupling:
Layer 1 (Immutable Domain-Agnostic ChronoHarnessEngine) <-> Layer 2 (Declarative BusinessProfileConfig).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from chrono_harness.business_layer import (
    BusinessProfileConfig,
    apply_declarative_feature_transforms,
)
from chrono_harness.phase4_hybrid import ChronoHarnessEngine


class TestTwoLayerArchitecture(unittest.TestCase):
    def setUp(self) -> None:
        self.exp_dir = Path(__file__).resolve().parents[1]

    def test_load_energy_business_profiles_from_json(self) -> None:
        prof_hf = BusinessProfileConfig.from_json(self.exp_dir / "ontologies" / "hf_energy_nwp_ontology.json")
        prof_opsd = BusinessProfileConfig.from_json(self.exp_dir / "ontologies" / "power_grid_ontology.json")

        self.assertEqual(prof_hf.horizon_hours, 24)
        self.assertEqual(prof_hf.observation_delay_hours, 27)
        self.assertEqual(prof_hf.get_zero_gate_channels("Solar"), ["shortwave_radiation", "global_horizontal_irradiance", "direct_radiation"])
        self.assertEqual(prof_hf.get_zero_gate_channels("Wind"), [])
        self.assertGreaterEqual(len(prof_hf.get_feature_transforms("Wind")), 5)
        self.assertGreaterEqual(len(prof_hf.get_feature_transforms("Solar")), 4)
        self.assertEqual(prof_opsd.get_feature_transforms("Load"), [])

    def test_declarative_feature_transforms_exact_math(self) -> None:
        exog = {
            "wind_speed_80m": np.full(24, 10.0, dtype=np.float32),
            "wind_speed_10m": np.full(24, 7.0, dtype=np.float32),
            "surface_pressure": np.full(24, 1013.25, dtype=np.float32),
            "wind_direction_10m": np.full(24, 90.0, dtype=np.float32),
        }
        prof = BusinessProfileConfig.from_json(self.exp_dir / "ontologies" / "hf_energy_nwp_ontology.json")
        cols = apply_declarative_feature_transforms(exog, prof.get_feature_transforms("Wind"))
        # Expect: v^2=100, v^3=1000, shear=3, air_density_power=1000, sin(90)=1, cos(90)=0
        self.assertEqual(len(cols), 6)
        self.assertAlmostEqual(float(cols[0][0]), 100.0, places=5)
        self.assertAlmostEqual(float(cols[1][0]), 1000.0, places=5)
        self.assertAlmostEqual(float(cols[2][0]), 3.0, places=5)
        self.assertAlmostEqual(float(cols[3][0]), 1000.0, places=5)
        self.assertAlmostEqual(float(cols[4][0]), 1.0, places=5)
        self.assertAlmostEqual(float(cols[5][0]), 0.0, places=5)

    def test_zero_code_onboarding_brand_new_business_domain(self) -> None:
        """Onboard a brand-new non-energy business ('DistrictHeating') purely via JSON — zero Harness edits."""
        custom_json = {
            "name": "district_heating_business_profile",
            "version": "1.0",
            "calendar_profile": "none",
            "asset_physics": {
                "DistrictHeating": {
                    "non_negative": True,
                    "night_zero": True,
                    "max_hourly_ramp_ratio": 0.50,
                }
            },
            "spatial_topology": {"City_North_Heat": []},
            "similarity_dimensions": {
                "DistrictHeating": {
                    "active_dims": ["intra_day_recent", "weather_analog_day"],
                    "weather_keys": ["ambient_temp_c", "valve_open_flag"],
                    "top_k": 5,
                }
            },
            "input_contract": {
                "horizon_hours": 24,
                "observation_delay_hours": 27,
                "cold_start_days": 7,
                "zero_gate_threshold": 0.5,
                "zero_gate_channels": {
                    "DistrictHeating": ["valve_open_flag"]
                },
            },
            "feature_transforms": {
                "DistrictHeating": [
                    {"op": "hinge_low", "col": "ambient_temp_c", "threshold": 16.0},
                    {"op": "power", "col": "ambient_temp_c", "exp": 2.0, "clamp_nonneg": False},
                ]
            },
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "district_heating.json"
            p.write_text(json.dumps(custom_json), encoding="utf-8")
            profile = BusinessProfileConfig.from_json(p)

        engine = ChronoHarnessEngine(business_profile=profile, use_laya=False)

        rng = np.random.default_rng(7)
        N, H = 55, 24
        origins = np.array([np.datetime64("2025-01-01") + np.timedelta64(i, "D") for i in range(N)])
        exog_list = []
        targets = np.zeros((N, H), dtype=np.float32)
        for i in range(N):
            temp = rng.uniform(-5.0, 20.0, H).astype(np.float32)
            valve = np.ones(H, dtype=np.float32)
            valve[:4] = 0.0  # Custom zero-gate: valve closed hours 0..3 -> output MUST be 0!
            exog_list.append({"ambient_temp_c": temp, "valve_open_flag": valve})
            y = np.maximum(0.0, 16.0 - temp) * 2.0 * valve
            targets[i] = y.astype(np.float32)

        ds = SimpleNamespace(
            name="City_North_Heat",
            unit="MWth",
            non_negative=True,
            origins=origins,
            contexts=[np.ones(168, dtype=np.float64) * 10.0 for _ in range(N)],
            targets=targets,
            observed_targets=targets.copy(),
            valid_mask=np.ones(N, dtype=bool),
            seasonal_naive=np.ones((N, H), dtype=np.float32) * 10.0,
            mase_denom=4.0,
            maturity_lag_days=3,
        )
        p_base = np.ones((N, H), dtype=np.float32) * 10.0
        q_base = np.stack([p_base - 2.0, p_base, p_base + 2.0], axis=1)
        bb = {"ModelA": (p_base, q_base), "ModelB": (p_base + 0.5, q_base + 0.5)}

        out = engine.run(
            ds=ds,
            business_category="DistrictHeating",
            bb_preds_map=bb,
            exogenous_dicts=exog_list,
            exogenous_keys=["ambient_temp_c", "valve_open_flag"],
        )
        # Verify custom Layer-2 zero_gate_channel strictly forced hours 0..3 to 0.0
        self.assertEqual(float(np.max(np.abs(out["pred_pt"][:, :4]))), 0.0)
        self.assertEqual(out["active_dims"], ["intra_day_recent", "weather_analog_day"])
        self.assertGreater(out["expert_fits"], 0)


if __name__ == "__main__":
    unittest.main()
