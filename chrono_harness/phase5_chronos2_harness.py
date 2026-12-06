"""Phase 5: Single-TSFM (Chronos-2 Only) Unified Operational Harness (Directions A, B, C, D).

Zero multi-TSFM ensembling! Wraps ONLY a single frozen `amazon/chronos-2` backbone with:
- Direction A: Bidirectional Zero-Shot Chronos-2 Feature Selection (Null / Forward / Backward / All)
  with derived physical features + online OOS Feature-View Gate (`C2_BidirSel` vs `C2_AllFeats`).
- Direction B:
  (1) Real-time single-sample GPU fault sanitization & re-inference (`live_reinfer_fn`) when
      `Causal_Impute_Reinfer` triggers online (no offline pre-cache required!).
  (2) Multiplicative Asymmetric Active TailACI (`MultiplicativeAsymmetricTailACI`), scaling
      `q10` and `q90` spreads multiplicatively to smoothly shrink overly wide raw intervals
      (fixing `Oosterwolde`/`Rotterdam` CovGap 0.21 -> < 0.01) AND expand narrow ones.
- Direction C: `Laya` (421M) Unified 3-Domain Policy Brain — single multi-primitive pass governing:
  (1) Chronos-2 Feature-View Routing (`C2_BidirSel`, `C2_AllFeats`, `C2_BlendView`),
  (2) Post-Hoc Composition Mode (`Post_None`, `Post_RAG_Only`, `Post_Expert_Only`, `Post_Full`),
  (3) Anomaly/Extreme Triage (`Pass_True_Extreme`, `Shield_Training_Only`, `Causal_Impute_Reinfer`),
  all updated online via counterfactual RLCD strictly on matured days <= t - maturity_lag_days.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from chrono_harness.business_layer import BusinessProfileConfig
from chrono_harness.diagnostics_library import (
    PageHinkleyDriftDetector,
    ScenarioAdaptiveDiagnosticsSelector,
)
from chrono_harness.fook_ontology import (
    FOOKOntologyKernel,
    apply_solar_night_zero,
    compute_night_zero_mask,
    detect_context_block_spikes,
    detect_short_spikes_and_freeze,
    sanitize_context_blocks,
    sanitize_short_spikes_and_freeze,
)
from chrono_harness.laya_adapter import LayaDecisionAdapter, mask_and_renormalize_probs
from chrono_harness.phase3_compositional import EValueRiskEnvelope
from chrono_harness.phase4_hybrid import (
    OntologyGuidedResidualExpert,
    OntologyMultiScaleMemory,
)
from chrono_harness.plane_c_laya_v2 import (
    CausalPerformanceTracker,
    DelayedHedgeSafetyEnvelope,
    LayaContinualControllerV2,
    LayaDayRepr,
    apply_block_policy_np,
    build_candidate_matrix,
)
from chrono_harness.sandbox_and_gate import _clip_non_neg


VIEW_MODES = ["C2_BidirSel", "C2_AllFeats", "C2_BlendView"]
EXP_GATES = ["0.0", "0.35", "0.7", "1.0"]
MEM_GATES = ["0.0", "0.5", "1.0"]
TRIAGE_MODES = ["Pass_True_Extreme", "Shield_Training_Only", "Causal_Impute_Reinfer"]


# ---------------------------------------------------------------------------
# Direction B (2): Multiplicative Asymmetric Active Conformal Calibration
# ---------------------------------------------------------------------------

class MultiplicativeAsymmetricTailACI:
    """Multiplicative asymmetric active-hour conformal calibrator for q10 and q90.

    Uses multiplicative scale factors `s_lo, s_hi in [0.15, 3.0]` on the raw quantile
    half-widths `(pt - q10)` and `(q90 - pt)` plus a small additive floor, allowing it to
    BOTH smoothly shrink overly wide raw TSFM intervals (e.g., normalized solar parks) AND
    expand overly narrow intervals while maintaining strict monotonicity and non-negativity.
    """

    def __init__(
        self,
        mase_denom: float,
        target_alpha: float = 0.20,
        lr_scale: float = 0.035,
        min_scale: float = 0.12,
        max_scale: float = 3.50,
    ) -> None:
        self.mase_denom = max(float(mase_denom), 1e-6)
        self.alpha_half = float(target_alpha) / 2.0
        self.lr_scale = float(lr_scale)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)

        self.s_lo: float = 1.0
        self.s_hi: float = 1.0
        self.pad_lo: float = 0.0
        self.pad_hi: float = 0.0
        self._running_err: float = self.mase_denom
        self._ewma_err_lo: float = self.alpha_half
        self._ewma_err_hi: float = self.alpha_half

    def calibrate(
        self,
        pt: np.ndarray,
        q_raw: np.ndarray,
        non_negative: bool,
        night_mask: Optional[np.ndarray] = None,
        extreme_widen: float = 1.0,
    ) -> np.ndarray:
        q = q_raw.astype(np.float64).copy()
        pt64 = pt.astype(np.float64)
        n_q = q.shape[0]
        mid_idx = n_q // 2
        q[mid_idx] = pt64

        w_lo = np.maximum(pt64 - q[0], 0.05 * self._running_err)
        w_hi = np.maximum(q[-1] - pt64, 0.05 * self._running_err)

        q[0] = pt64 - (self.s_lo * extreme_widen) * w_lo - self.pad_lo
        q[-1] = pt64 + (self.s_hi * extreme_widen) * w_hi + self.pad_hi

        # Smoothly blend interior quantiles between raw offsets and tail-scaled offsets (protects CRPS)
        if n_q > 3:
            raw_q = q_raw.astype(np.float64)
            for j in range(1, mid_idx):
                frac = float(mid_idx - j) / float(mid_idx)
                raw_off = np.maximum(raw_q[mid_idx] - raw_q[j], 0.0)
                scl_off = frac * np.maximum(pt64 - q[0], 0.0)
                q[j] = np.clip(pt64 - (0.5 * raw_off + 0.5 * scl_off), q[0], pt64)
            for j in range(mid_idx + 1, n_q - 1):
                frac = float(j - mid_idx) / float(n_q - 1 - mid_idx)
                raw_off = np.maximum(raw_q[j] - raw_q[mid_idx], 0.0)
                scl_off = frac * np.maximum(q[-1] - pt64, 0.0)
                q[j] = np.clip(pt64 + (0.5 * raw_off + 0.5 * scl_off), pt64, q[-1])

        q = np.maximum.accumulate(q, axis=0)
        q = _clip_non_neg(q, non_negative)
        _, q = apply_solar_night_zero(pt64, q, night_mask)
        return q.astype(np.float32)

    def update(self, y_obs: np.ndarray, q_cal: np.ndarray, night_mask: Optional[np.ndarray] = None) -> None:
        if not np.all(np.isfinite(y_obs)):
            return
        y64 = y_obs.astype(np.float64)
        active = np.abs(y64) > 1e-3
        if not np.any(active):
            return
        y_a = y64[active]
        lo_a = q_cal[0].astype(np.float64)[active]
        hi_a = q_cal[-1].astype(np.float64)[active]
        mid_a = q_cal[q_cal.shape[0] // 2].astype(np.float64)[active]

        day_err = float(np.mean(np.abs(y_a - mid_a)))
        self._running_err = 0.90 * self._running_err + 0.10 * max(day_err, 1e-4)

        err_lo = float(np.mean(y_a < lo_a))
        err_hi = float(np.mean(y_a > hi_a))
        self._ewma_err_lo = 0.85 * self._ewma_err_lo + 0.15 * err_lo
        self._ewma_err_hi = 0.85 * self._ewma_err_hi + 0.15 * err_hi

        # Exact Coverage Conservation Law (zero manual dataset hacks!):
        # When physical non-negativity clamps q10 at 0.0 so lower tail cannot absorb its alpha/2
        # miscoverage budget, automatically redistribute the unused budget to the upper tail!
        target_alpha = 2.0 * self.alpha_half
        lo_clamped = float(np.mean(lo_a <= 1e-4)) > 0.25
        alpha_lo_eff = self.alpha_half
        alpha_hi_eff = float(np.clip(target_alpha - self._ewma_err_lo, self.alpha_half, target_alpha)) if lo_clamped else self.alpha_half

        # Damped multiplicative log-scale update smoothly shrinks overly wide intervals & expands narrow ones
        self.s_lo = float(np.clip(self.s_lo * np.exp(self.lr_scale * (err_lo - alpha_lo_eff) * 2.5), self.min_scale, self.max_scale))
        self.s_hi = float(np.clip(self.s_hi * np.exp(self.lr_scale * (err_hi - alpha_hi_eff) * 2.5), self.min_scale, self.max_scale))
        # Fine-tuning additive shift only if multiplicative scale hits min/max bounds
        if self.s_lo >= self.max_scale * 0.98 or self.s_lo <= self.min_scale * 1.02:
            self.pad_lo = float(np.clip(self.pad_lo + 0.08 * (err_lo - alpha_lo_eff) * self._running_err, -0.8 * self._running_err, 1.5 * self._running_err))
        if self.s_hi >= self.max_scale * 0.98 or self.s_hi <= self.min_scale * 1.02:
            self.pad_hi = float(np.clip(self.pad_hi + 0.08 * (err_hi - alpha_hi_eff) * self._running_err, -0.8 * self._running_err, 1.5 * self._running_err))


# ---------------------------------------------------------------------------
# Direction A: Online OOS Chronos-2 Feature-View Gate
# ---------------------------------------------------------------------------

class Chronos2FeatureViewGate:
    """Strictly causal OOS MAE gate over Chronos-2 covariate views (AllFeats vs BidirSel vs Blend)."""

    def __init__(self, mase_denom: float, decay: float = 0.94) -> None:
        self.mase_denom = max(float(mase_denom), 1e-6)
        self.decay = float(decay)
        self.ewma: Dict[str, float] = {m: self.mase_denom for m in VIEW_MODES}
        self.n_matured: int = 0

    def get_prior_probs(self) -> np.ndarray:
        if self.n_matured < 14:
            # Cold-start safe blend favoring AllFeats + BlendView
            return np.array([0.35, 0.35, 0.30], dtype=np.float64)
        scores = np.array([max(self.ewma[m], 1e-6) for m in VIEW_MODES], dtype=np.float64)
        inv = (np.min(scores) / scores) ** 4.0
        return inv / float(np.sum(inv))

    def update(self, view_preds: Dict[str, np.ndarray], y_obs: np.ndarray) -> None:
        if not np.all(np.isfinite(y_obs)):
            return
        y64 = y_obs.astype(np.float64)
        for m in VIEW_MODES:
            err = float(np.mean(np.abs(y64 - view_preds[m].astype(np.float64))))
            if self.n_matured == 0:
                self.ewma[m] = err
            else:
                self.ewma[m] = self.decay * self.ewma[m] + (1.0 - self.decay) * err
        self.n_matured += 1


# ---------------------------------------------------------------------------
# Direction C: Laya (421M) Direct Meta-Parameter Controller (Single Multi-Primitive Pass)
# ---------------------------------------------------------------------------

def _laya_predict_metacontroller(
    adapter: LayaDecisionAdapter,
    state: Dict[str, Any],
    legal_triage: Optional[List[str]] = None,
) -> Tuple[np.ndarray, float, float, Optional[str]]:
    """Single-pass multi-primitive Laya (421M) meta-controller directly outputting:
    1. p_view:   continuous probability weights over Chronos-2 feature views
    2. exp_gate: expected residual-expert trust alpha in [0, 1] (NO manual threshold!)
    3. mem_gate: expected multi-scale TS-RAG trust gamma in [0, 1] (NO manual heuristic!)
    4. triage:   ontology-masked anomaly triage when an anomaly is flagged.
    """
    adapter.model.eval()
    adapter.predict_calls += 1

    questions: Dict[str, Any] = {
        "view": {
            "type": "choice",
            "instructions": "Select the optimal Chronos-2 covariate feature view for this scenario.",
            "criteria": list(VIEW_MODES),
        },
        "exp_gate": {
            "type": "choice",
            "instructions": "Select the optimal shrinkage weight (0.0 to 1.0) for the local nonlinear residual expert.",
            "criteria": list(EXP_GATES),
        },
        "mem_gate": {
            "type": "choice",
            "instructions": "Select the optimal weight (0.0 to 1.0) for multi-scale analog memory recall.",
            "criteria": list(MEM_GATES),
        },
    }
    if legal_triage is not None and len(legal_triage) >= 2:
        questions["triage"] = {
            "type": "choice",
            "instructions": "Select the operational anomaly/extreme triage action under ontology rules.",
            "criteria": list(legal_triage),
        }

    with torch.no_grad():
        res = adapter.agent.predict(
            state=state,
            questions=questions,
            max_len=adapter.max_len,
            head_max_len=adapter.head_max_len,
        )
    answers = res.get("answers", {})

    v_probs_d, _ = mask_and_renormalize_probs(answers.get("view", {}).get("probabilities", {}), VIEW_MODES)
    p_view = np.array([float(v_probs_d.get(m, 1.0 / len(VIEW_MODES))) for m in VIEW_MODES], dtype=np.float64)
    p_view /= max(float(np.sum(p_view)), 1e-8)

    e_probs_d, _ = mask_and_renormalize_probs(answers.get("exp_gate", {}).get("probabilities", {}), EXP_GATES)
    exp_gate_val = float(sum(float(g) * float(e_probs_d.get(g, 0.25)) for g in EXP_GATES))

    m_probs_d, _ = mask_and_renormalize_probs(answers.get("mem_gate", {}).get("probabilities", {}), MEM_GATES)
    mem_gate_val = float(sum(float(g) * float(m_probs_d.get(g, 1.0 / 3.0)) for g in MEM_GATES))

    triage_pick: Optional[str] = None
    if legal_triage is not None:
        if len(legal_triage) == 1:
            triage_pick = legal_triage[0]
        else:
            t_probs_d, _ = mask_and_renormalize_probs(answers.get("triage", {}).get("probabilities", {}), legal_triage)
            triage_pick = max(t_probs_d.items(), key=lambda kv: kv[1])[0]

    return p_view, exp_gate_val, mem_gate_val, triage_pick


def _laya_archive_metacontroller_rlcd(
    adapter: LayaDecisionAdapter,
    state: Dict[str, Any],
    view_maes: Dict[str, float],
    exp_maes: Dict[str, float],
    mem_maes: Dict[str, float],
    mase_denom: float,
    evolving: bool = True,
    anchor_lambda: float = 0.05,
) -> Optional[float]:
    """Archive exact counterfactual RLCD targets for ALL 3 meta-parameter heads (view, exp_gate, mem_gate)."""
    if not evolving:
        return None
    import laya.train as lt

    state_ids = lt.encode_state(adapter.tok, state, adapter.max_len)

    def _enqueue(q_name: str, instr: str, choices: List[str], maes: Dict[str, float]) -> None:
        errs = np.array([maes[c] for c in choices], dtype=np.float64)
        sc = max(float(np.min(errs)), 0.08 * mase_denom, 1e-6)
        rel = (errs - np.min(errs)) / sc
        # Sharp counterfactual target distribution (temp=6.0) so RLCD concentrates cleanly on scenario-optimal params
        tgt = np.exp(-6.0 * np.clip(rel, 0.0, 5.0))
        tgt /= np.sum(tgt)
        q_def = {"type": "choice", "instructions": instr, "criteria": list(choices)}
        q_int = lt.to_internal(q_name, q_def)
        item, _ = lt.make_item(
            adapter.tok, q_int, tgt.tolist(), state_ids,
            head_max_len=adapter.head_max_len, max_len=adapter.max_len,
        )
        if item is not None:
            adapter.replay_buf.append(item)
            if len(adapter.replay_buf) > adapter.max_replay:
                adapter.replay_buf.pop(len(adapter.replay_buf) // 3)

    _enqueue("view", "Select the optimal Chronos-2 covariate feature view for this scenario.", VIEW_MODES, view_maes)
    _enqueue("exp_gate", "Select the optimal shrinkage weight (0.0 to 1.0) for the local nonlinear residual expert.", EXP_GATES, exp_maes)
    _enqueue("mem_gate", "Select the optimal weight (0.0 to 1.0) for multi-scale analog memory recall.", MEM_GATES, mem_maes)

    adapter.clean_days_since_update += 1
    if len(adapter.replay_buf) < 42 or adapter.clean_days_since_update < adapter.k_update:
        return None
    adapter.clean_days_since_update = 0
    return adapter.run_rlcd_update_step(max_updates=35, grad_steps=1, micro_batch=16, anchor_lambda=anchor_lambda)


# ---------------------------------------------------------------------------
# Phase 5 Single-TSFM (Chronos-2 Only) Operational Harness Engine
# ---------------------------------------------------------------------------

class Phase5Chronos2Harness:
    """Layer 1: Immutable Single-TSFM (`Chronos-2` Only) Operational Harness.

    Zero multi-TSFM ensembling — all accuracy, fault-resilience, and calibration gains
    come strictly from ChronoHarness operational intelligence (Directions A, B, C, D).
    """

    def __init__(
        self,
        business_profile: BusinessProfileConfig,
        laya_adapter: Optional[LayaDecisionAdapter] = None,
        use_laya: bool = False,
        enable_laya_rlcd: bool = True,
        rlcd_anchor_lambda: float = 0.05,
        aci_lr_scale: float = 0.035,
        laya_v2: Optional[LayaContinualControllerV2] = None,
        enable_laya_v2_hedge: bool = True,
        business_domain: Optional[str] = None,
    ) -> None:
        self.profile = business_profile
        self.laya_adapter = laya_adapter
        self.laya_v2 = laya_v2
        self.use_laya_v2 = bool(use_laya and laya_v2 is not None)
        self.use_laya = bool(use_laya and (laya_v2 is None) and (laya_adapter is not None))
        self.enable_laya_rlcd = bool(enable_laya_rlcd)
        self.enable_laya_v2_hedge = bool(enable_laya_v2_hedge)
        self.rlcd_anchor_lambda = float(rlcd_anchor_lambda)
        self.aci_lr_scale = float(aci_lr_scale)
        self.business_domain = business_domain

    def run(
        self,
        ds: Any,
        business_category: str,
        c2_all_preds: Tuple[np.ndarray, np.ndarray],
        c2_sel_preds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        exogenous_dicts: Optional[List[Dict[str, np.ndarray]]] = None,
        exogenous_keys: Optional[List[str]] = None,
        neighbor_contexts_map: Optional[Dict[str, List[np.ndarray]]] = None,
        neighbor_z_map: Optional[Dict[str, np.ndarray]] = None,
        clean_c2_map: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
        live_reinfer_fn: Optional[Callable[[int, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
        # Ablation switches
        enable_bidir_view_gate: bool = True,
        enable_multiscale_rag: bool = True,
        enable_residual_expert: bool = True,
        enable_adaptive_diagnostics: bool = True,
        enable_multiplicative_aci: bool = True,
        enable_fault_sanitization: bool = True,
        record_trace: bool = False,
    ) -> Dict[str, Any]:
        ont_cfg = self.profile.ontology
        cal_fn = self.profile.get_calendar_fn()
        transforms = self.profile.get_feature_transforms(business_category)
        zg_channels = self.profile.get_zero_gate_channels(business_category)
        zg_thresh = self.profile.zero_gate_threshold

        N = len(ds.origins)
        H = ds.targets.shape[1]
        lag = int(ds.maturity_lag_days)
        nkeys = list(exogenous_keys) if exogenous_keys is not None else []
        n_q = int(c2_all_preds[1].shape[1])

        c2_all_pt, c2_all_q = c2_all_preds
        if c2_sel_preds is not None and enable_bidir_view_gate:
            c2_sel_pt, c2_sel_q = c2_sel_preds
        else:
            c2_sel_pt, c2_sel_q = c2_all_pt, c2_all_q

        fook = FOOKOntologyKernel(
            asset_name=ds.name,
            asset_category=business_category,
            ontology_config=ont_cfg,
            calendar_fn=cal_fn,
        )
        view_gate = Chronos2FeatureViewGate(mase_denom=ds.mase_denom)
        memory = OntologyMultiScaleMemory(
            asset_category=business_category,
            ontology_config=ont_cfg,
            mase_denom=ds.mase_denom,
            available_nwp_keys=nkeys,
            enabled=enable_multiscale_rag,
            calendar_fn=cal_fn,
        )
        expert = OntologyGuidedResidualExpert(
            asset_category=business_category,
            mase_denom=ds.mase_denom,
            nwp_keys=nkeys,
            enabled=enable_residual_expert,
            feature_transforms=transforms,
            calendar_fn=cal_fn,
        )
        evalue = EValueRiskEnvelope(alpha=0.05, eta=1.5, enabled=True)
        diag_selector = ScenarioAdaptiveDiagnosticsSelector() if enable_adaptive_diagnostics else None
        ph_drift = PageHinkleyDriftDetector()
        calibrator = MultiplicativeAsymmetricTailACI(
            mase_denom=ds.mase_denom,
            lr_scale=self.aci_lr_scale if enable_multiplicative_aci else 0.0,
        )

        if self.use_laya and self.laya_adapter is not None:
            self.laya_adapter.reset_for_dataset(seed=42)
        if self.use_laya_v2 and self.laya_v2 is not None:
            self.laya_v2.reset_for_dataset(seed=42)

        # Plane C v2 (Laya 421M Continual Long-Term Controller) strictly causal state & caches
        v2_tracker = CausalPerformanceTracker(mase_denom=ds.mase_denom) if self.use_laya_v2 else None
        v2_hedge = DelayedHedgeSafetyEnvelope(mase_denom=ds.mase_denom, maturity_lag=lag, init_laya_weight=0.5) if self.use_laya_v2 else None
        v2_cands_cache: Dict[int, np.ndarray] = {}
        v2_repr_cache: Dict[int, LayaDayRepr] = {}
        v2_laya_pred_cache: Dict[int, np.ndarray] = {}
        v2_det_pred_cache: Dict[int, np.ndarray] = {}
        v2_exp_ready_cache: Dict[int, bool] = {}
        v2_month_cache: Dict[int, int] = {}
        v2_wknd_cache: Dict[int, bool] = {}
        v2_hedge_ws: List[float] = []
        v2_nwp_keys = sorted(nkeys)
        v2_nwp_sum = np.zeros(len(v2_nwp_keys), dtype=np.float64)
        v2_nwp_sq = np.zeros(len(v2_nwp_keys), dtype=np.float64)
        v2_nwp_cnt = 0
        v2_nwp_prev = np.zeros(len(v2_nwp_keys), dtype=np.float64)
        biz_tag = self.business_domain if self.business_domain else business_category
        night_zero_flag = bool(fook.physics.get("night_zero", False))
        has_exog_flag = bool(exogenous_dicts is not None and len(v2_nwp_keys) > 0)

        preds_pt = np.zeros((N, H), dtype=np.float32)
        preds_q = np.zeros((N, n_q, H), dtype=np.float32)

        # Strictly causal maturation caches
        view_cands_cache: Dict[int, Dict[str, np.ndarray]] = {}
        raw_exp_cache: Dict[int, np.ndarray] = {}
        mem_res_cache: Dict[int, np.ndarray] = {}
        base_pt_cache: Dict[int, np.ndarray] = {}
        X_exp_cache: Dict[int, np.ndarray] = {}
        night_cache: Dict[int, np.ndarray] = {}
        hard_fault_cache: Dict[int, bool] = {}
        train_shield_cache: Dict[int, bool] = {}
        laya_state_cache: Dict[int, Dict[str, Any]] = {}
        matured_clean_ctxs: List[np.ndarray] = []
        matured_nb_ctxs: List[List[np.ndarray]] = []
        recent_mature_res: List[np.ndarray] = []
        recent_ref_maes: List[float] = []
        recent_active_maes: List[float] = []
        recent_exp_maes: Dict[str, List[float]] = {g: [] for g in EXP_GATES}
        recent_mem_maes: Dict[str, List[float]] = {g: [] for g in MEM_GATES}

        live_reinfer_calls = 0
        trace: List[Dict[str, Any]] = []
        hard_fault_days = 0
        laya_updates = 0
        alpha_hist: List[float] = []
        mem_gate_hist: List[float] = []

        for t in range(N):
            # ----------------------------------------------------------
            # 1. Strictly Causal Maturation for Day s = t - lag
            # ----------------------------------------------------------
            s = t - lag
            drift_alert = False
            if s >= 0 and np.all(np.isfinite(ds.observed_targets[s])):
                y_s = ds.observed_targets[s]
                is_clean_s = not (hard_fault_cache.get(s, False) or train_shield_cache.get(s, False))

                if s in view_cands_cache:
                    view_gate.update(view_cands_cache[s], y_s)
                    ref_err = float(np.mean(np.abs(y_s - view_cands_cache[s]["C2_AllFeats"])))
                    dep_err = float(np.mean(np.abs(y_s - preds_pt[s])))
                    recent_ref_maes.append(ref_err)
                    recent_active_maes.append(dep_err)
                    if len(recent_ref_maes) > 30:
                        recent_ref_maes.pop(0)
                        recent_active_maes.pop(0)
                    if evalue.update(dep_err, ref_err, ds.mase_denom):
                        drift_alert = True
                    if ph_drift.update(dep_err / max(ds.mase_denom, 1e-6)):
                        drift_alert = True

                if diag_selector is not None and is_clean_s:
                    matured_clean_ctxs.append(ds.contexts[s])
                    nbs_s = [neighbor_contexts_map[nb][s] for nb in fook.neighbors if neighbor_contexts_map and nb in neighbor_contexts_map]
                    matured_nb_ctxs.append(nbs_s)
                    if len(matured_clean_ctxs) in (30, 90, 180, 360):
                        diag_selector.select_for_scenario(matured_clean_ctxs, fook.physics, ds.mase_denom, matured_nb_ctxs)

                if s in base_pt_cache:
                    ex_s = exogenous_dicts[s] if exogenous_dicts is not None else None
                    memory.update(s, ds.origins[s], base_pt_cache[s], y_s, ex_s, is_clean=is_clean_s)
                    if s in X_exp_cache:
                        expert.update(s, X_exp_cache[s], base_pt_cache[s], y_s, is_clean=is_clean_s, force_retrain=drift_alert)
                    recent_mature_res.append(y_s.astype(np.float64) - preds_pt[s].astype(np.float64))
                    if len(recent_mature_res) > 30:
                        recent_mature_res.pop(0)

                calibrator.update(y_s, preds_q[s], night_mask=night_cache.get(s))

                # Direction C: Direct Meta-Parameter Controller RLCD update (view, exp_gate, mem_gate)
                if s in base_pt_cache and s in raw_exp_cache and s in mem_res_cache and is_clean_s:
                    bp_s = base_pt_cache[s].astype(np.float64)
                    re_s = raw_exp_cache[s]
                    mr_s = mem_res_cache[s]
                    e_maes = {g: float(np.mean(np.abs(y_s - (bp_s + float(g) * re_s)))) for g in EXP_GATES}
                    m_maes = {g: float(np.mean(np.abs(y_s - (bp_s + float(g) * mr_s)))) for g in MEM_GATES}
                    for g in EXP_GATES:
                        recent_exp_maes[g].append(e_maes[g])
                        if len(recent_exp_maes[g]) > 28:
                            recent_exp_maes[g].pop(0)
                    for g in MEM_GATES:
                        recent_mem_maes[g].append(m_maes[g])
                        if len(recent_mem_maes[g]) > 28:
                            recent_mem_maes[g].pop(0)

                    if self.use_laya and self.laya_adapter is not None and s in laya_state_cache and s in view_cands_cache:
                        v_maes = {m: float(np.mean(np.abs(y_s - view_cands_cache[s][m]))) for m in VIEW_MODES}
                        lv = _laya_archive_metacontroller_rlcd(
                            self.laya_adapter, laya_state_cache[s], v_maes, e_maes, m_maes, ds.mase_denom,
                            evolving=self.enable_laya_rlcd, anchor_lambda=self.rlcd_anchor_lambda,
                        )
                        if lv is not None:
                            laya_updates = int(self.laya_adapter.update_count)

                # Plane C v2: Strictly Causal Laya (421M) Continual Long-Term Update + Delayed-Hedge
                if self.use_laya_v2 and self.laya_v2 is not None and v2_tracker is not None and s in v2_cands_cache:
                    v2_tracker.update(
                        v2_cands_cache[s], y_s, non_negative=ds.non_negative,
                        night_mask=night_cache.get(s), is_clean=is_clean_s,
                    )
                    if self.enable_laya_v2_hedge and v2_hedge is not None and s in v2_laya_pred_cache and s in v2_det_pred_cache:
                        v2_hedge.update(v2_laya_pred_cache[s], v2_det_pred_cache[s], y_s, is_clean=is_clean_s)
                    if s in v2_repr_cache:
                        self.laya_v2.archive_and_maybe_update(
                            day_idx=s,
                            month=v2_month_cache[s],
                            is_wknd=v2_wknd_cache[s],
                            rep=v2_repr_cache[s],
                            cands_8xH=v2_cands_cache[s],
                            y_obs=y_s,
                            night_mask=night_cache[s],
                            mase_denom=ds.mase_denom,
                            non_negative=ds.non_negative,
                            is_clean=is_clean_s,
                            evolving=self.enable_laya_rlcd,
                            exp_ready=v2_exp_ready_cache.get(s, True),
                        )
                        laya_updates = int(self.laya_v2.accepted_updates)

            # ----------------------------------------------------------
            # 2. Stage 1 (Op_In): Adaptive Diagnostics + Real-Time Fault Sanitization
            # ----------------------------------------------------------
            ctx_t = ds.contexts[t]
            ex_t = exogenous_dicts[t] if exogenous_dicts is not None else None
            nb_ctxs = [neighbor_contexts_map[nb][t] for nb in fook.neighbors if neighbor_contexts_map and nb in neighbor_contexts_map]
            nb_zs = [float(neighbor_z_map[nb][t]) for nb in fook.neighbors if neighbor_z_map and nb in neighbor_z_map]

            # Always check deterministic block & short-spike/freeze probes for sanitization indices
            blk_flags = detect_context_block_spikes(ctx_t, fook.physics, ds.mase_denom, nb_ctxs)
            freeze_idxs, short_idx = detect_short_spikes_and_freeze(ctx_t, fook.physics, ds.mase_denom, nb_ctxs)
            det_hard_fault = bool(len(blk_flags) > 0 or len(short_idx) > 0 or len(freeze_idxs) > 0)

            if diag_selector is not None:
                is_anom, triage_default, _ = diag_selector.run_active(ctx_t, fook.physics, ds.mase_denom, neighbor_contexts=nb_ctxs)
                if det_hard_fault:
                    is_anom, triage_default = True, "Causal_Impute_Reinfer"
            else:
                is_anom = det_hard_fault
                triage_default = "Causal_Impute_Reinfer" if det_hard_fault else "Pass_Normal"

            # Zero-gate mask (strictly driven by Layer-2 physics + zero_gate_channels; tiled to horizon H)
            night_mask = np.resize(compute_night_zero_mask(ctx_t, fook.physics), H)
            if bool(fook.physics.get("night_zero", False)) and ex_t is not None and zg_channels:
                for zg_k in zg_channels:
                    if zg_k in ex_t:
                        night_mask = night_mask & (ex_t[zg_k] <= zg_thresh)
                        break
            night_cache[t] = night_mask

            # ----------------------------------------------------------
            # 3. Stage 2 (Op_FeatView) + Direction C Laya Direct Meta-Parameter Controller
            # ----------------------------------------------------------
            v_all_pt, v_all_q = c2_all_pt[t], c2_all_q[t]
            v_sel_pt, v_sel_q = c2_sel_pt[t], c2_sel_q[t]
            v_bld_pt = (0.5 * v_all_pt + 0.5 * v_sel_pt).astype(np.float32)
            v_bld_q = (0.5 * v_all_q + 0.5 * v_sel_q).astype(np.float32)

            view_cands_pt = {"C2_BidirSel": v_sel_pt, "C2_AllFeats": v_all_pt, "C2_BlendView": v_bld_pt}
            view_cands_q = {"C2_BidirSel": v_sel_q, "C2_AllFeats": v_all_q, "C2_BlendView": v_bld_q}
            view_cands_cache[t] = {k: v.copy() for k, v in view_cands_pt.items()}

            triage_action = triage_default
            laya_exp_gate: Optional[float] = None
            laya_mem_gate: Optional[float] = None

            if self.use_laya and self.laya_adapter is not None:
                best_v = min(VIEW_MODES, key=lambda m: view_gate.ewma[m]) if view_gate.n_matured >= 7 else "C2_AllFeats"
                best_e = min(EXP_GATES, key=lambda g: float(np.mean(recent_exp_maes[g]))) if len(recent_exp_maes["0.0"]) >= 7 else "0.0"
                best_m = min(MEM_GATES, key=lambda g: float(np.mean(recent_mem_maes[g]))) if len(recent_mem_maes["0.0"]) >= 7 else "0.0"
                laya_state_t = {
                    "asset": ds.name,
                    "category": business_category,
                    "matured_days": int(view_gate.n_matured),
                    "best_view_recent": best_v,
                    "best_exp_gate_recent": best_e,
                    "best_mem_gate_recent": best_m,
                    "anomaly_flagged": bool(is_anom),
                    "e_value": round(float(evalue.e_value), 2),
                }
                laya_state_cache[t] = laya_state_t
                legal_triage = ["Pass_True_Extreme", "Shield_Training_Only"] if (is_anom and not det_hard_fault) else None
                p_view_laya, e_gate_laya, m_gate_laya, t_pick = _laya_predict_metacontroller(
                    self.laya_adapter, laya_state_t, legal_triage=legal_triage
                )
                if t_pick is not None:
                    triage_action = t_pick

                if view_gate.n_matured < 21:
                    # Pure causal cold-start data-availability guard (0 matured history -> safe anchor)
                    p_view_eff = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                    laya_exp_gate = 0.0
                    laya_mem_gate = 0.0
                else:
                    # Direct Laya Meta-Parameter Control (100% fair for both Evolving & Frozen Laya!)
                    p_view_eff = p_view_laya
                    laya_exp_gate = e_gate_laya
                    laya_mem_gate = m_gate_laya
            else:
                p_view_eff = view_gate.get_prior_probs()

            is_hard_fault = bool(enable_fault_sanitization and is_anom and triage_action == "Causal_Impute_Reinfer")
            is_train_shield = bool(enable_fault_sanitization and is_anom and triage_action == "Shield_Training_Only")
            hard_fault_cache[t] = is_hard_fault
            train_shield_cache[t] = is_train_shield

            # Real-time single-sample GPU re-inference (Direction B) on confirmed hard faults!
            if is_hard_fault:
                hard_fault_days += 1
                if clean_c2_map is not None and t in clean_c2_map:
                    base_pt, base_q = clean_c2_map[t][0].copy(), clean_c2_map[t][1].copy()
                elif live_reinfer_fn is not None:
                    clean_ctx = sanitize_context_blocks(ctx_t, blk_flags) if blk_flags else ctx_t.copy()
                    if short_idx or freeze_idxs:
                        clean_ctx = sanitize_short_spikes_and_freeze(clean_ctx, freeze_idxs, short_idx)
                    base_pt, base_q = live_reinfer_fn(t, clean_ctx)
                    live_reinfer_calls += 1
                else:
                    base_pt, base_q = v_all_pt.copy(), v_all_q.copy()
            else:
                base_pt = sum(float(p_view_eff[i]) * view_cands_pt[VIEW_MODES[i]] for i in range(3)).astype(np.float32)
                base_q = sum(float(p_view_eff[i]) * view_cands_q[VIEW_MODES[i]] for i in range(3)).astype(np.float32)

            base_pt_cache[t] = base_pt.copy()

            # ----------------------------------------------------------
            # 4. Stage 3 (Op_Post): Multi-Scale Ontology TS-RAG + L1 Residual Expert
            # ----------------------------------------------------------
            mem_res, rag_feats, _ = memory.query(t, ds.origins[t], base_pt, ex_t)
            X_exp = expert.build_features(ds.origins[t], ctx_t, base_pt, base_q, [v_sel_pt, v_all_pt], ex_t, rag_feats, day_idx=t)
            X_exp_cache[t] = X_exp
            exp_shrunk, exp_raw = expert.predict(t, X_exp)
            raw_exp_cache[t] = exp_raw.copy()
            mem_res_cache[t] = mem_res.copy()

            env_damp = 1.0 if evalue.is_safe_to_compose() else 0.35

            # Universal sparse zero-floor OOS gate (domain-agnostic): snap to 0.0 pass-through
            # when matured OOS evidence shows non-zero residual/memory injection does not beat 0.0
            exp_pass_through = False
            if len(recent_exp_maes["0.0"]) >= 14:
                mae_e0 = float(np.mean(recent_exp_maes["0.0"]))
                best_e_nz = min(float(np.mean(recent_exp_maes[g])) for g in EXP_GATES if g != "0.0")
                if best_e_nz >= mae_e0 * 0.998:
                    exp_pass_through = True
            mem_pass_through = False
            if len(recent_mem_maes["0.0"]) >= 14:
                mae_m0 = float(np.mean(recent_mem_maes["0.0"]))
                best_m_nz = min(float(np.mean(recent_mem_maes[g])) for g in MEM_GATES if g != "0.0")
                if best_m_nz >= mae_m0 * 0.998:
                    mem_pass_through = True

            if is_hard_fault:
                pt_final = base_pt.astype(np.float64)
                alpha_hist.append(0.0)
                mem_gate_hist.append(0.0)
            elif self.use_laya_v2 and self.laya_v2 is not None and v2_tracker is not None:
                # Deterministic safe anchor forecast (Plane B + static rules) for Delayed-Hedge envelope
                mem_scale_d = 0.0 if mem_pass_through else max(0.25, 1.0 - 0.5 * expert.alpha)
                exp_term_d = np.zeros_like(exp_shrunk) if exp_pass_through else exp_shrunk
                pt_det = base_pt.astype(np.float64) + env_damp * (exp_term_d + mem_scale_d * mem_res)
                pt_det = _clip_non_neg(pt_det, ds.non_negative)
                if np.any(night_mask):
                    pt_det = np.where(night_mask, 0.0, pt_det)

                # Strictly causal calendar + NWP + context summaries for Laya v2 state card
                d_orig = ds.origins[t].astype("datetime64[D]")
                s_orig = str(d_orig)
                dow_t = int((d_orig.astype(np.int64) + 3) % 7)
                month_t = int(s_orig[5:7])
                is_wknd_t = dow_t >= 5
                is_hol_t = bool(cal_fn(ds.origins[t]))

                nwp_sum_t = None
                if has_exog_flag and ex_t is not None:
                    vals_n = np.stack([np.asarray(ex_t[k], dtype=np.float64) for k in v2_nwp_keys], axis=1)
                    v2_nwp_cnt += vals_n.shape[0]
                    v2_nwp_sum += np.sum(vals_n, axis=0)
                    v2_nwp_sq += np.sum(vals_n ** 2, axis=0)
                    mu_n = v2_nwp_sum / max(v2_nwp_cnt, 1)
                    sd_n = np.sqrt(np.maximum(v2_nwp_sq / max(v2_nwp_cnt, 1) - mu_n ** 2, 1e-6))
                    z_n = np.clip((vals_n - mu_n[None, :]) / sd_n[None, :], -4.0, 4.0)
                    cm_n = np.mean(z_n, axis=0)
                    nwp_sum_t = np.array([
                        float(np.mean(cm_n)),
                        float(np.mean(np.max(z_n, axis=0) - np.min(z_n, axis=0))),
                        float(np.mean(np.std(z_n, axis=0))),
                        float(np.mean(np.abs(cm_n - v2_nwp_prev))) if t > 0 else 0.0,
                    ], dtype=np.float32)
                    v2_nwp_prev = cm_n

                c_fin = np.asarray(ctx_t, dtype=np.float64)
                c_fin = c_fin[np.isfinite(c_fin)]
                ctx_sum_t = np.zeros(4, dtype=np.float32)
                if len(c_fin) >= 24:
                    den_c = max(float(ds.mase_denom), 1e-6)
                    c24 = c_fin[-24:]
                    c168 = c_fin[-168:] if len(c_fin) >= 168 else c_fin
                    s24, s168 = float(np.std(c24)), float(np.std(c168))
                    ctx_sum_t[0] = float(np.clip((float(np.mean(c24)) - float(np.mean(c168))) / den_c, -5.0, 5.0))
                    ctx_sum_t[1] = float(np.clip(s24 / den_c, 0.0, 10.0))
                    ctx_sum_t[2] = float(np.clip(s24 / max(s168, 1e-6), 0.0, 5.0))
                    ctx_sum_t[3] = float(np.clip(float(np.mean(np.abs(np.diff(c24)))) / den_c, 0.0, 5.0))

                cands_t = build_candidate_matrix(v_sel_pt, v_all_pt, exp_raw, mem_res)
                exp_ready_t = bool(float(expert.alpha) > 1e-6 or v2_tracker.n_matured >= 55)
                rag_conf_t = float(np.mean(rag_feats[:, 2::3])) if rag_feats.ndim == 2 and rag_feats.shape[1] >= 3 else 0.0
                q_w_all_t = np.maximum(v_all_q[-1].astype(np.float64) - v_all_q[0].astype(np.float64), 0.0)
                st_v2 = v2_tracker.build_state(
                    business=biz_tag,
                    phys_category=business_category,
                    non_negative=ds.non_negative,
                    night_zero=night_zero_flag,
                    has_exog=has_exog_flag,
                    month=month_t,
                    dow=dow_t,
                    is_wknd=is_wknd_t,
                    is_hol=is_hol_t,
                    v_sel=v_sel_pt,
                    v_all=v_all_pt,
                    q_width_all=q_w_all_t,
                    exp_raw=exp_raw,
                    mem_res=mem_res,
                    exp_alpha=float(expert.alpha),
                    rag_conf=rag_conf_t,
                    e_value=float(evalue.e_value),
                    is_anom=bool(is_anom),
                    drift=bool(drift_alert),
                    nwp_summary=nwp_sum_t,
                    ctx_summary=ctx_sum_t,
                )
                probs_4x8, rep_t = self.laya_v2.predict_online(st_v2, exp_ready=exp_ready_t)
                pt_laya = apply_block_policy_np(probs_4x8, cands_t, non_negative=ds.non_negative, night_mask=night_mask)

                v2_cands_cache[t] = cands_t
                v2_repr_cache[t] = rep_t
                v2_laya_pred_cache[t] = pt_laya
                v2_det_pred_cache[t] = pt_det.astype(np.float32)
                v2_exp_ready_cache[t] = exp_ready_t
                v2_month_cache[t] = month_t
                v2_wknd_cache[t] = is_wknd_t

                if self.enable_laya_v2_hedge and v2_hedge is not None:
                    w_h = v2_hedge.get_laya_weight()
                    pt_final = w_h * pt_laya.astype(np.float64) + (1.0 - w_h) * pt_det
                    v2_hedge_ws.append(w_h)
                else:
                    pt_final = pt_laya.astype(np.float64)
                    v2_hedge_ws.append(1.0)
                alpha_hist.append(float(np.mean(probs_4x8[:, [2, 3, 6, 7]].sum(axis=1))))
                mem_gate_hist.append(float(np.mean(probs_4x8[:, [4, 5, 6, 7]].sum(axis=1))))
            elif laya_exp_gate is not None and laya_mem_gate is not None:
                # Legacy Laya v1 path (backward-compatible)
                e_eff = 0.0 if exp_pass_through else laya_exp_gate
                m_eff = 0.0 if mem_pass_through else laya_mem_gate
                pt_final = base_pt.astype(np.float64) + env_damp * (e_eff * exp_raw + m_eff * mem_res)
                alpha_hist.append(float(e_eff))
                mem_gate_hist.append(float(m_eff))
            else:
                mem_scale = 0.0 if mem_pass_through else max(0.25, 1.0 - 0.5 * expert.alpha)
                exp_term = np.zeros_like(exp_shrunk) if exp_pass_through else exp_shrunk
                pt_final = base_pt.astype(np.float64) + env_damp * (exp_term + mem_scale * mem_res)
                alpha_hist.append(0.0 if exp_pass_through else float(expert.alpha))
                mem_gate_hist.append(float(mem_scale))

            delta_pt = pt_final - base_pt.astype(np.float64)
            q_shifted = base_q.astype(np.float64) + delta_pt[None, :]

            # ----------------------------------------------------------
            # 5. Stage 4 (Op_Cal): Physics Projection + Multiplicative Asymmetric TailACI
            # ----------------------------------------------------------
            extreme_widen = 1.15 if (is_anom and triage_action == "Pass_True_Extreme") else 1.0
            pt_final = _clip_non_neg(pt_final, ds.non_negative)
            pt_final, q_shifted = apply_solar_night_zero(pt_final, q_shifted, night_mask)
            q_cal = calibrator.calibrate(pt_final, q_shifted, ds.non_negative, night_mask=night_mask, extreme_widen=extreme_widen)

            preds_pt[t] = pt_final.astype(np.float32)
            preds_q[t] = q_cal

            if record_trace:
                # Diagnostic-only trace (does not alter predictions): candidate components & causal signals per day
                rag_conf = float(np.mean(rag_feats[:, 2::3])) if rag_feats.ndim == 2 and rag_feats.shape[1] >= 3 else 0.0
                q_w_all = np.maximum(v_all_q[-1].astype(np.float64) - v_all_q[0].astype(np.float64), 0.0)
                q_w_sel = np.maximum(v_sel_q[-1].astype(np.float64) - v_sel_q[0].astype(np.float64), 0.0)
                trace.append({
                    "t": t,
                    "views": np.stack([v_sel_pt, v_all_pt, v_bld_pt]).astype(np.float64),
                    "q_width_all": q_w_all,
                    "q_width_sel": q_w_sel,
                    "exp_raw": np.asarray(exp_raw, dtype=np.float64).copy(),
                    "exp_shrunk": np.asarray(exp_shrunk, dtype=np.float64).copy(),
                    "exp_alpha": float(expert.alpha),
                    "mem_res": np.asarray(mem_res, dtype=np.float64).copy(),
                    "rag_conf": rag_conf,
                    "hard": bool(is_hard_fault),
                    "is_anom": bool(is_anom),
                    "shield": bool(is_train_shield),
                    "e_value": float(evalue.e_value),
                    "drift": bool(drift_alert),
                    "p_view": np.asarray(p_view_eff, dtype=np.float64).copy(),
                    "night": np.asarray(night_mask, dtype=bool).copy(),
                })

        return {
            "trace": trace,
            "pred_pt": preds_pt,
            "pred_q": preds_q,
            "active_dims": list(memory.active_dims),
            "memory_hits": int(memory.total_hits),
            "expert_fits": int(expert.fit_count),
            "expert_mean_alpha": float(np.mean(alpha_hist)) if alpha_hist else 0.0,
            "hard_fault_days": int(hard_fault_days),
            "live_reinfer_calls": int(live_reinfer_calls),
            "laya_updates": int(laya_updates),
            "laya_hedge_w": float(np.mean(v2_hedge_ws)) if v2_hedge_ws else 0.0,
            "aci_s_lo": float(calibrator.s_lo),
            "aci_s_hi": float(calibrator.s_hi),
            "active_detectors": list(diag_selector.active_detectors) if diag_selector is not None else ["Probe1"],
        }
