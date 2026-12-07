"""Unit tests for FOOK Ontology Kernel, Probe 1 v2 L1 Cleaning, Computus Holidays, and Solar.night_zero."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chrono_harness.fook_ontology import (
    ASSET_PHYSICS,
    GRID_TOPOLOGY,
    DomainOntologyConfig,
    FOOKOntologyKernel,
    _is_eu_holiday_or_bridge,
    apply_solar_night_zero,
    compute_night_zero_mask,
    detect_context_block_spikes,
    sanitize_context_blocks,
)
from tsfm_eval.data_loader import build_datasets, load_protocol


class TestFOOKAndL1Cleaning(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.proto = load_protocol(ROOT / "protocol.json")
        src = Path(os.environ.get("OPSD_CSV_PATH") or cls.proto["dataset"]["source_path"])
        ett = Path(os.environ.get("ETTM2_CSV_PATH") or cls.proto["dataset"].get("ettm2_path", ""))
        cls.datasets = build_datasets(cls.proto) if (src.exists() and ett.exists()) else None

    def test_computus_eu_holidays(self) -> None:
        # Ascension Day 2018-05-10, May Day 2019-05-01, Good Friday 2019-04-19, Easter Monday 2019-04-22
        for d_str in ("2018-05-10", "2019-05-01", "2019-04-19", "2019-04-22", "2018-12-25", "2019-01-01"):
            self.assertTrue(_is_eu_holiday_or_bridge(np.datetime64(d_str)), f"Expected holiday: {d_str}")
        # Ordinary workdays
        for d_str in ("2018-03-14", "2019-07-17", "2019-10-09"):
            self.assertFalse(_is_eu_holiday_or_bridge(np.datetime64(d_str)), f"Expected non-holiday: {d_str}")

    def test_probe1_v2_spike_recall_and_zero_clean_fps(self) -> None:
        if self.datasets is None:
            self.skipTest("Optional raw OPSD/ETTm2 CSVs not found; set OPSD_CSV_PATH and ETTM2_CSV_PATH to run.")
        # 1. Verify 6/6 injected spike edge recall on DE_Load_DriftFault
        ds_st = self.datasets["DE_Load_DriftFault"]
        nbs = GRID_TOPOLOGY["DE_Load_DriftFault"]
        flagged_edges = []
        for edge in (62, 122, 242, 362, 482, 602):
            nb_ctxs = [self.datasets[nb].contexts[edge] for nb in nbs]
            fl = detect_context_block_spikes(ds_st.contexts[edge], ASSET_PHYSICS["Load"], ds_st.mase_denom, nb_ctxs)
            if fl:
                flagged_edges.append(edge)
                cleaned = sanitize_context_blocks(ds_st.contexts[edge], fl)
                self.assertEqual(cleaned.shape, ds_st.contexts[edge].shape)
                self.assertTrue(np.all(np.isfinite(cleaned)))
                # Trailing block median should drop substantially after removing +45% spike
                self.assertLess(float(np.median(cleaned[-21:])), float(np.median(ds_st.contexts[edge][-21:])))
        self.assertEqual(len(flagged_edges), 6, f"Expected 6/6 edges, got {flagged_edges}")

        # 2. Verify 0 false positives on clean representative datasets across all 5 categories
        clean_checks = [
            ("DE_Load", "Load"),
            ("DE_Solar", "Solar"),
            ("DK_1_Price", "Price"),
            ("DE_Wind", "Wind"),
            ("ETTm2_OT", "Equipment"),
        ]
        for name, cat in clean_checks:
            ds = self.datasets[name]
            nb_names = [nb for nb in GRID_TOPOLOGY.get(name, []) if nb in self.datasets]
            fp_count = 0
            for t in range(len(ds.contexts)):
                nb_ctxs = [self.datasets[nb].contexts[t] for nb in nb_names]
                fl = detect_context_block_spikes(ds.contexts[t], ASSET_PHYSICS[cat], ds.mase_denom, nb_ctxs)
                if fl:
                    fp_count += 1
            self.assertEqual(fp_count, 0, f"Unexpected {fp_count} FPs on clean dataset {name}")

    def test_solar_night_zero_and_physics_check(self) -> None:
        if self.datasets is None:
            self.skipTest("Optional raw OPSD/ETTm2 CSVs not found; set OPSD_CSV_PATH and ETTM2_CSV_PATH to run.")
        ds = self.datasets["BE_Solar"]
        kernel = FOOKOntologyKernel("BE_Solar", "Solar", use_ontology_mask=True)
        ctx = ds.contexts[10]  # Winter January: clear nighttime zero hours
        night_mask = compute_night_zero_mask(ctx, kernel.physics)
        self.assertTrue(np.any(night_mask), "Expected nighttime zero hours in winter BE_Solar")

        raw_pt = np.full(24, 50.0, dtype=np.float32)
        raw_q = np.tile(np.linspace(10.0, 90.0, 9, dtype=np.float32)[:, None], (1, 24))
        # Before masking, physics check should reject nonzero night values
        ok_before, _ = kernel.check_physics(raw_pt, ctx, night_mask=night_mask)
        self.assertFalse(ok_before)

        masked_pt, masked_q = apply_solar_night_zero(raw_pt, raw_q, night_mask)
        self.assertEqual(float(np.max(np.abs(masked_pt[night_mask]))), 0.0)
        self.assertEqual(float(np.max(np.abs(masked_q[:, night_mask]))), 0.0)
        ok_after, reasons = kernel.check_physics(masked_pt, ctx, night_mask=night_mask)
        self.assertTrue(ok_after, f"Masked Solar forecast failed physics: {reasons}")

    def test_pluggable_domain_ontology_json_and_custom_injection(self) -> None:
        # 1. Load declarative power grid ontology JSON
        cfg = DomainOntologyConfig.from_json(ROOT / "ontologies" / "power_grid_ontology.json")
        self.assertEqual(cfg.name, "european_power_and_energy_ontology")
        self.assertIn("Solar", cfg.asset_physics)
        self.assertIn("DE_Load", cfg.spatial_topology)
        k_solar = FOOKOntologyKernel("DE_Solar", "Solar", ontology_config=cfg)
        self.assertTrue(k_solar.physics["night_zero"])
        self.assertEqual(k_solar.neighbors, ["BE_Solar", "PT_Solar"])

        # 2. Inject a brand-new custom scenario ontology (e.g. Retail Store Demand) without touching core code
        retail_cfg = DomainOntologyConfig(
            name="retail_store_ontology",
            asset_physics={"Store": {"non_negative": True, "night_zero": True, "max_hourly_ramp_ratio": 1.2}},
            spatial_topology={"Store_A": ["Store_B", "Store_C"]},
        )
        k_retail = FOOKOntologyKernel(
            "Store_A",
            "Store",
            ontology_config=retail_cfg,
            calendar_fn=lambda dt: str(dt)[:10] == "2026-11-11",
        )
        self.assertTrue(k_retail.physics["night_zero"])
        self.assertEqual(k_retail.neighbors, ["Store_B", "Store_C"])
        self.assertTrue(k_retail.calendar_fn(np.datetime64("2026-11-11")))
        self.assertFalse(k_retail.calendar_fn(np.datetime64("2026-11-12")))


if __name__ == "__main__":
    unittest.main()
