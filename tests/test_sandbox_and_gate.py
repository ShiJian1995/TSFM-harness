"""Unit tests for Anchor2_StatGate, Trim3_Strict, Regime-Decoupled pre_release_verify, TailACI_Active, and MultiYear Ledger."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chrono_harness.fook_ontology import FOOKOntologyKernel
from chrono_harness.sandbox_and_gate import (
    CounterfactualShadowSandbox,
    MultiYearEpisodicLedger,
    OnlineConformalCalibrator,
)


class TestSandboxAndGate(unittest.TestCase):
    def test_anchor2_stat_gate_hac_shift(self) -> None:
        ont = FOOKOntologyKernel("FR_Load", "Load")
        sb = CounterfactualShadowSandbox(ont, mase_denom=100.0, non_negative=True)
        # Initially balanced [0.5, 0.5]
        w_c2, w_t30 = sb._anchor2_weights()
        self.assertAlmostEqual(w_c2, 0.5, places=3)
        self.assertAlmostEqual(w_t30, 0.5, places=3)

        # Feed 45 clean days where C2 beats TFM30 by >10% consistently -> |t_HAC| > 3.0 & rel > 4%
        rng = np.random.default_rng(0)
        for _ in range(45):
            e_c2 = 1000.0 + float(rng.normal(0, 15))
            e_t30 = 1150.0 + float(rng.normal(0, 15))
            sb.clean_c2_maes.append(e_c2)
            sb.clean_t30_maes.append(e_t30)
            sb.clean_t25_maes.append(1800.0)
        w_c2_new, w_t30_new = sb._anchor2_weights()
        self.assertAlmostEqual(w_c2_new, 0.85, places=4)
        self.assertAlmostEqual(w_t30_new, 0.15, places=4)
        # Trim3_Strict must reject the -50% weak TFM25
        self.assertFalse(sb._admit_tfm25_strict())

    def test_pre_release_verify_regime_decoupled_multiyear(self) -> None:
        ont = FOOKOntologyKernel("DE_Load", "Load")
        sb = CounterfactualShadowSandbox(ont, mase_denom=100.0, non_negative=True)
        ctx = np.full(168, 50000.0, dtype=np.float32)
        pred = np.full(24, 50000.0, dtype=np.float32)

        # L2_SafeAnchor always passes when physics OK
        rep_anc = sb.pre_release_verify("L2_SafeAnchor", pred, ctx)
        self.assertTrue(rep_anc.passed)

        # L1_MultiYear_Recall on a holiday should pass initial trial even with 0 trailing 28d non-holiday advantage
        hol_dt = np.datetime64("2019-05-01T00:00:00")
        rep_my = sb.pre_release_verify("L1_MultiYear_Recall", pred, ctx, origin_dt64=hol_dt)
        self.assertTrue(rep_my.passed)

        # After repeated negative holiday backward_revise demotions, regime_trust <= 0.30 blocks recall
        for d in range(5):
            sb.ledger.backward_revise(my_mae=2000.0, anchor_mae=1000.0, current_day=400 + d, origin_dt64=hol_dt)
        self.assertLessEqual(sb.ledger.regime_trust["holiday"], 0.30)
        rep_my_blocked = sb.pre_release_verify("L1_MultiYear_Recall", pred, ctx, origin_dt64=hol_dt)
        self.assertFalse(rep_my_blocked.passed)

    def test_tail_aci_active_preserves_interior_and_monotonicity(self) -> None:
        aci = OnlineConformalCalibrator(mase_denom=10.0, enabled=True)
        night_mask = np.zeros(24, dtype=bool)
        night_mask[:8] = True
        active_mask = ~night_mask

        q_base = np.tile(np.linspace(10.0, 90.0, 9, dtype=np.float32)[:, None], (1, 24))
        # Feed 10 days of under-covered active hours so q_pad > 0
        for _ in range(10):
            y = np.full(24, 110.0, dtype=np.float32)
            y[night_mask] = 0.0
            aci.update(y, q_base, active_mask=active_mask)

        q_cal = aci.calibrate_quantiles(q_base, non_negative=True, night_mask=night_mask)
        # Night hours strictly 0
        self.assertEqual(float(np.max(np.abs(q_cal[:, night_mask]))), 0.0)
        # Interior q20..q80 on active hours remain untouched (when q_pad > 0 pushes tails outward)
        self.assertTrue(np.allclose(q_cal[1:8, active_mask], q_base[1:8, active_mask]))
        # Outer tails widened
        self.assertTrue(np.all(q_cal[8, active_mask] > q_base[8, active_mask]))
        # Monotonicity across quantile axis
        self.assertTrue(np.all(np.diff(q_cal, axis=0) >= -1e-6))

    def test_multiyear_recall_hits_no_double_counting(self) -> None:
        ledger = MultiYearEpisodicLedger(enabled=True)
        base_dt = np.datetime64("2018-01-01T00:00:00")
        for d in range(365):
            dt = base_dt + np.timedelta64(d, "D")
            ledger.add_matured(d, dt, np.ones(24) * 10.0, 100.0, "L2_SafeAnchor", True)
        q_dt = base_dt + np.timedelta64(370, "D")
        # Calling preview + candidate query with count_hit=False must NOT increment recall_hits
        hit1, _, _ = ledger.query_multiyear_residual(370, q_dt, anchor_scale=100.0, count_hit=False)
        hit2, _, _ = ledger.query_multiyear_residual(370, q_dt, anchor_scale=100.0, count_hit=False)
        self.assertTrue(hit1 and hit2)
        self.assertEqual(ledger.recall_hits, 0)
        # Recording actual release increments exactly by 1
        ledger.record_release_hit()
        self.assertEqual(ledger.recall_hits, 1)


if __name__ == "__main__":
    unittest.main()
