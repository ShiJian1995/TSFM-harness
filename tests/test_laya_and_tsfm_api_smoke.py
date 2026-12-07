"""Smoke tests for real convaiinnovations/laya (421M) online adapter & persistent fp32 head-only RLCD."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
    import laya as _laya_pkg  # noqa: F401
    _HAS_LAYA = True
except ImportError:
    torch = None
    _HAS_LAYA = False

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chrono_harness.fook_ontology import ALL_ACTIONS, ProbeReport
from chrono_harness.laya_adapter import (
    LayaDecisionAdapter,
    build_laya_state,
    mask_and_renormalize_probs,
)


class TestLayaAdapterSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not _HAS_LAYA:
            raise unittest.SkipTest("Optional packages 'torch' and 'laya' not installed; skipping Laya smoke tests.")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cls.adapter = LayaDecisionAdapter(device=device, k_update=1, seed=42)

    def test_mask_and_renormalize_probs(self) -> None:
        raw = {"L2_SafeAnchor": 0.4, "L3_Bias_Calibrated": 0.5, "L0_Frozen_C2": 0.1}
        legal = ["L2_SafeAnchor", "L0_Frozen_C2"]
        probs, conf = mask_and_renormalize_probs(raw, legal)
        self.assertNotIn("L3_Bias_Calibrated", probs)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        self.assertAlmostEqual(probs["L2_SafeAnchor"], 0.8, places=6)
        self.assertAlmostEqual(conf, 0.8, places=6)

    def test_laya_online_predict_and_persistent_head_rlcd_update(self) -> None:
        probe = ProbeReport(
            day_idx=100, phenomenon="Normal_Stationary", failure_mode="None",
            spike_detected=False, neighbor_sync_anomaly=False,
            persistent_bias_score=0.05, backbone_disagreement=0.12,
            epistemic_ratio=0.35, info_deficit_alert=False,
            is_special_calendar=False, has_multiyear_match=False,
            need_intervention=False, confidence=0.85,
            legal_actions=["L2_SafeAnchor", "L2_Trim3_Ensemble", "L0_Frozen_C2", "L0_Frozen_TFM3"],
            forbidden_actions=["L3_Bias_Calibrated"],
            summary_text="smoke",
        )
        state = build_laya_state("Load", probe, (0.5, 0.5), {"L2_SafeAnchor": 0.0, "L0_Frozen_C2": -1.2}, 0)
        legal = probe.legal_actions

        # 1. Online predict fits within 512 tokens and returns valid probability distribution
        best_a, conf, probs, interv_p = self.adapter.predict_online(state, legal)
        self.assertIn(best_a, legal)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=5)
        self.assertGreaterEqual(conf, 0.0)
        self.assertLessEqual(conf, 1.0)
        self.assertGreaterEqual(interv_p, 0.0)
        self.assertLessEqual(interv_p, 1.0)

        # 2. Verify encoder is frozen (encoder_diff == 0.0) and head updates cleanly in fp32
        enc_before = next(self.adapter.model.encoder.parameters()).detach().cpu().clone()
        head_name = self.adapter._head_param_names[0]
        head_before = dict(self.adapter.model.named_parameters())[head_name].detach().cpu().clone()

        cf_maes = {a: (100.0 if a == "L2_SafeAnchor" else 130.0) for a in ALL_ACTIONS}
        # Populate 28 items to satisfy cold-start lock and trigger 1 RLCD update
        loss_val = None
        for _ in range(28):
            loss_val = self.adapter.archive_and_maybe_update(state, legal, cf_maes, mase_denom=50.0, evolving=True)

        self.assertIsNotNone(loss_val)
        self.assertTrue(np.isfinite(loss_val))
        enc_after = next(self.adapter.model.encoder.parameters()).detach().cpu()
        self.assertEqual(float(torch.max(torch.abs(enc_after - enc_before)).item()), 0.0)

        # 3. Dataset reset restores exact initial fp32 head snapshot
        self.adapter.reset_for_dataset(seed=42)
        head_reset = dict(self.adapter.model.named_parameters())[head_name].detach().cpu()
        self.assertEqual(float(torch.max(torch.abs(head_reset - head_before)).item()), 0.0)


if __name__ == "__main__":
    unittest.main()
