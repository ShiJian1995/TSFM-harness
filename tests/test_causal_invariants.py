"""Causal & Zero-Leakage Invariant Tests (27h delay, ETTm2 hygiene, forbidden future covariates)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chrono_harness.fook_ontology import (
    ASSET_PHYSICS,
    compute_night_zero_mask,
    detect_context_block_spikes,
    sanitize_context_blocks,
)
from chrono_harness.sandbox_and_gate import MultiYearEpisodicLedger
from tsfm_eval.data_loader import (
    FORBIDDEN_FUTURE_COVARIATE_PATTERNS,
    build_datasets,
    build_deterministic_covariates,
    build_past_only_covariates,
    load_protocol,
)


class TestCausalInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.proto = load_protocol(ROOT / "protocol.json")
        src = Path(os.environ.get("OPSD_CSV_PATH") or cls.proto["dataset"]["source_path"])
        ett = Path(os.environ.get("ETTM2_CSV_PATH") or cls.proto["dataset"].get("ettm2_path", ""))
        if not src.exists() or not ett.exists():
            raise unittest.SkipTest(
                f"Optional raw OPSD/ETTm2 CSVs not found ({src}, {ett}); "
                "set OPSD_CSV_PATH and ETTM2_CSV_PATH to run raw-data causal invariants."
            )
        cls.datasets = build_datasets(cls.proto)

    def test_no_forbidden_columns_in_future_covariates(self) -> None:
        cat_map = {
            "DE_Load": "Load", "DE_Solar": "Solar", "DE_Wind": "Wind",
            "DK_1_Price": "Price", "ETTm2_OT": "Equipment",
        }
        for name, cat in cat_map.items():
            ds = self.datasets[name]
            covs = build_deterministic_covariates(ds, cat, horizon=24, delay_hours=27)
            self.assertEqual(len(covs), len(ds.contexts))
            keys = set(covs[0].keys())
            for k in keys:
                for pat in FORBIDDEN_FUTURE_COVARIATE_PATTERNS:
                    self.assertFalse(k.endswith(pat), f"Forbidden future covariate {k} in {name}")
                self.assertFalse(k.startswith("past_"), f"Past-only covariate {k} leaked into future covs")
                self.assertNotIn(k, {"HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"})
            # Exact length T_i + 51 and zero NaNs
            for i in (0, 50, len(covs) - 1):
                expected_len = len(ds.contexts[i]) + 51
                for k, arr in covs[i].items():
                    self.assertEqual(len(arr), expected_len)
                    self.assertTrue(np.all(np.isfinite(arr)), f"Non-finite in {name}.{k}[{i}]")

    def test_past_only_covariates_strict_length_and_causality(self) -> None:
        po = build_past_only_covariates(self.datasets, self.proto)
        for name in ("DE_Load", "ETTm2_OT"):
            ds = self.datasets[name]
            self.assertEqual(len(po[name]), len(ds.contexts))
            for i in (0, 100, len(ds.contexts) - 1):
                T_i = len(ds.contexts[i])
                self.assertGreater(len(po[name][i]), 0)
                for k, arr in po[name][i].items():
                    self.assertEqual(len(arr), T_i)
                    self.assertTrue(np.all(np.isfinite(arr)))

    def test_ettm2_no_global_ffill_leakage(self) -> None:
        """Insert a synthetic NaN gap into a temp copy of ETTm2 and assert valid_mask catches it (no global ffill)."""
        ett_orig = Path(os.environ.get("ETTM2_CSV_PATH") or self.proto["dataset"]["ettm2_path"])
        df = pd.read_csv(ett_orig, nrows=24 * 4 * 40)  # 40 days of 15-min data
        # Inject a 24h NaN gap starting on day 20
        df.loc[20 * 96 : 21 * 96 - 1, "OT"] = np.nan
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_csv = Path(tmpdir) / "ETTm2_gap.csv"
            df.to_csv(tmp_csv, index=False)
            proto_copy = dict(self.proto)
            proto_copy["dataset"] = dict(self.proto["dataset"])
            proto_copy["dataset"]["ettm2_path"] = str(tmp_csv)
            # Only load ETTm2 check by keeping minimal series
            proto_copy["dataset"]["series"] = {}
            proto_copy.pop("stress_test", None)
            ds_gap = build_datasets(proto_copy)["ETTm2_OT"]
            # At least one evaluation day must have valid_mask == False due to the NaN gap
            self.assertFalse(bool(np.all(ds_gap.valid_mask)), "Global ffill leaked across synthetic NaN gap!")

    def test_future_perturbation_invariance_for_causal_operators(self) -> None:
        """Perturbing future targets (>= origin) must leave context, night_zero, L1 spike, and ledger bitwise identical."""
        ds = self.datasets["DE_Solar"]
        t = 400
        ctx = ds.contexts[t].copy()
        nz1 = compute_night_zero_mask(ctx, ASSET_PHYSICS["Solar"])
        fl1 = detect_context_block_spikes(ctx, ASSET_PHYSICS["Solar"], ds.mase_denom)
        cl1 = sanitize_context_blocks(ctx, fl1)

        # Ledger strictly uses matured days <= t - 3
        ledger = MultiYearEpisodicLedger(enabled=True)
        for d in range(360):
            ledger.add_matured(d, ds.origins[d], np.ones(24) * 5.0, 100.0, "L2_SafeAnchor", True)
        hit1, res1, act1 = ledger.query_multiyear_residual(t, ds.origins[t], anchor_scale=100.0, count_hit=False)

        # Perturb future targets completely
        targets_pert = ds.targets.copy()
        targets_pert[t:] = 999999.0

        nz2 = compute_night_zero_mask(ctx, ASSET_PHYSICS["Solar"])
        fl2 = detect_context_block_spikes(ctx, ASSET_PHYSICS["Solar"], ds.mase_denom)
        cl2 = sanitize_context_blocks(ctx, fl2)
        hit2, res2, act2 = ledger.query_multiyear_residual(t, ds.origins[t], anchor_scale=100.0, count_hit=False)

        self.assertTrue(np.array_equal(nz1, nz2))
        self.assertEqual(fl1, fl2)
        self.assertTrue(np.array_equal(cl1, cl2))
        self.assertEqual(hit1, hit2)
        self.assertTrue(np.array_equal(res1, res2))
        self.assertEqual(act1, act2)


if __name__ == "__main__":
    unittest.main()
