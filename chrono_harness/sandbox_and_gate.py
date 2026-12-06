"""Counterfactual Shadow Sandbox, Multi-Year Episodic Ledger, and Online Conformal Anti-Regression Gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from chrono_harness.fook_ontology import (
    ALL_ACTIONS,
    FOOKOntologyKernel,
    _is_eu_holiday_or_bridge,
    apply_solar_night_zero,
)


def _clip_non_neg(arr: np.ndarray, non_negative: bool) -> np.ndarray:
    return np.maximum(arr, 0.0) if non_negative else arr


def _day_of_year_and_wknd(origin_dt64: np.datetime64) -> Tuple[int, bool]:
    days_since_epoch = int((origin_dt64 - np.datetime64("1970-01-01T00:00:00")) / np.timedelta64(1, "D"))
    dow = (days_since_epoch + 3) % 7
    doy = int(days_since_epoch % 365)
    return doy, (dow >= 5)


def _regime_key(origin_dt64: np.datetime64) -> str:
    _, is_wknd = _day_of_year_and_wknd(origin_dt64)
    if _is_eu_holiday_or_bridge(origin_dt64):
        return "holiday"
    return "weekend" if is_wknd else "weekday"


class MultiYearEpisodicLedger:
    """Scoped cross-year episodic memory with level-normalized residuals & per-regime backward revision.

    Breaks the 90-day sliding window & 512h single-series context ceiling by archiving
    matured level-normalized residual patterns indexed by (season_doy, weekend, holiday),
    with per-regime trust gating to prevent negative transfer on stochastic regimes (Wind/Price).
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.entries: List[Dict] = []
        self.revoked_count: int = 0
        self.recall_hits: int = 0
        # Per-regime trust scales: holiday vs weekday vs weekend
        self.regime_trust: Dict[str, float] = {
            "holiday": 0.65,
            "weekday": 0.55,
            "weekend": 0.55,
        }
        # Per-regime matured (my_mae, anchor_mae) pairs for decoupled same-regime verification
        self.regime_matured_pairs: Dict[str, List[Tuple[float, float]]] = {
            "holiday": [],
            "weekday": [],
            "weekend": [],
        }

    def add_matured(
        self,
        day_idx: int,
        origin_dt64: np.datetime64,
        residual_24h: np.ndarray,
        anchor_scale: float,
        best_action: str,
        is_clean: bool,
    ) -> None:
        if not self.enabled or not is_clean:
            return
        doy, is_wknd = _day_of_year_and_wknd(origin_dt64)
        is_hol = _is_eu_holiday_or_bridge(origin_dt64)
        rel_res = residual_24h.astype(np.float64) / max(float(anchor_scale), 1e-6)
        self.entries.append({
            "day_idx": day_idx,
            "doy": doy,
            "is_wknd": is_wknd,
            "is_hol": is_hol,
            "rel_res": rel_res.copy(),
            "best_action": best_action,
            "validity": 1.0,
        })

    def record_release_hit(self) -> None:
        """Increment recall_hits strictly once when L1_MultiYear_Recall is actually released."""
        self.recall_hits += 1

    def query_multiyear_residual(
        self,
        current_day: int,
        origin_dt64: np.datetime64,
        anchor_scale: float = 1.0,
        min_age_days: int = 300,
        doy_radius: int = 10,
        count_hit: bool = False,
    ) -> Tuple[bool, np.ndarray, Optional[str]]:
        """Retrieve same-season / same-calendar level-normalized experience from >= 1 year ago."""
        if not self.enabled or current_day < min_age_days or not self.entries:
            return False, np.zeros(24, dtype=np.float64), None

        rkey = _regime_key(origin_dt64)
        trust = self.regime_trust.get(rkey, 0.0)
        if trust <= 0.30:
            return False, np.zeros(24, dtype=np.float64), None

        doy, is_wknd = _day_of_year_and_wknd(origin_dt64)
        is_hol = _is_eu_holiday_or_bridge(origin_dt64)

        matched = []
        weights = []
        action_votes: Dict[str, float] = {}

        for e in self.entries:
            if current_day - e["day_idx"] < min_age_days:
                continue
            if e["validity"] <= 0.1:
                continue
            d_doy = min(abs(doy - e["doy"]), 365 - abs(doy - e["doy"]))
            if is_hol:
                if e["is_hol"] and d_doy <= 10:
                    w = 2.0 * e["validity"] / (1.0 + 0.5 * d_doy)
                    matched.append(e["rel_res"])
                    weights.append(w)
                    action_votes[e["best_action"]] = action_votes.get(e["best_action"], 0.0) + w
            else:
                if (not e["is_hol"]) and (e["is_wknd"] == is_wknd) and (d_doy <= doy_radius):
                    w = e["validity"] / (1.0 + 0.3 * d_doy)
                    matched.append(e["rel_res"])
                    weights.append(w)
                    action_votes[e["best_action"]] = action_votes.get(e["best_action"], 0.0) + w

        if len(matched) < (1 if is_hol else 3):
            return False, np.zeros(24, dtype=np.float64), None

        w_arr = np.array(weights, dtype=np.float64)
        w_arr /= np.sum(w_arr)
        avg_rel_res = np.sum(np.stack(matched, axis=0) * w_arr[:, None], axis=0)
        avg_res = avg_rel_res * max(float(anchor_scale), 1e-6) * trust
        best_hist_action = max(action_votes.items(), key=lambda kv: kv[1])[0] if action_votes else None
        if count_hit:
            self.recall_hits += 1
        return True, avg_res, best_hist_action

    def backward_revise(
        self,
        my_mae: float,
        anchor_mae: float,
        current_day: int,
        origin_dt64: np.datetime64,
    ) -> None:
        """Per-regime backward revision: boost or demote/revoke stale cross-year entries."""
        if not self.enabled:
            return
        rkey = _regime_key(origin_dt64)
        pairs = self.regime_matured_pairs[rkey]
        pairs.append((float(my_mae), float(anchor_mae)))
        if len(pairs) > 60:
            self.regime_matured_pairs[rkey] = pairs[-60:]

        improved = my_mae < anchor_mae
        if improved:
            self.regime_trust[rkey] = min(0.85, self.regime_trust[rkey] + 0.04)
        else:
            self.regime_trust[rkey] = max(0.15, self.regime_trust[rkey] - 0.10)
            doy, is_wknd = _day_of_year_and_wknd(origin_dt64)
            is_hol = _is_eu_holiday_or_bridge(origin_dt64)
            for e in self.entries:
                if current_day - e["day_idx"] >= 300:
                    d_doy = min(abs(doy - e["doy"]), 365 - abs(doy - e["doy"]))
                    same_regime = (e["is_hol"] == is_hol) and (is_hol or e["is_wknd"] == is_wknd)
                    if same_regime and d_doy <= 7:
                        e["validity"] *= 0.65
                        if e["validity"] <= 0.1:
                            self.revoked_count += 1


class OnlineConformalCalibrator:
    """Tail-Only Active-Hour Spread-Normalized Adaptive Conformal Inference (TailACI_Active)."""

    def __init__(
        self,
        mase_denom: float = 1.0,
        target_alpha: float = 0.20,
        gamma: float = 0.04,
        enabled: bool = True,
    ) -> None:
        self.mase_denom = max(float(mase_denom), 1e-6)
        self.target_alpha = target_alpha  # 0.20 -> nominal 80% PI (q10..q90)
        self.alpha_t = target_alpha
        self.gamma = gamma
        self.enabled = enabled
        self.nonconf_scores: List[float] = []
        self.q_pad: float = 0.0

    def update(
        self,
        y_true_24h: np.ndarray,
        q_pred_9x24: np.ndarray,
        active_mask: Optional[np.ndarray] = None,
    ) -> None:
        if not self.enabled:
            return
        if active_mask is not None:
            if not np.any(active_mask):
                return
            y = y_true_24h[active_mask]
            lo = q_pred_9x24[0, active_mask]
            hi = q_pred_9x24[8, active_mask]
        else:
            y = y_true_24h
            lo = q_pred_9x24[0]
            hi = q_pred_9x24[8]

        # Spread-normalized nonconformity score (floor-protected by 0.05 * mase_denom)
        w_spr = np.maximum(hi - lo, 0.05 * self.mase_denom)
        scores = np.maximum(lo - y, y - hi) / w_spr
        miscov = float(np.mean(scores > 0.0))
        self.nonconf_scores.extend(scores.tolist())
        if len(self.nonconf_scores) > 24 * 60:
            self.nonconf_scores = self.nonconf_scores[-24 * 60 :]

        self.alpha_t = float(np.clip(self.alpha_t + self.gamma * (self.target_alpha - miscov), 0.01, 0.50))
        q_level = float(np.clip(1.0 - self.alpha_t, 0.50, 0.99))
        self.q_pad = float(np.quantile(self.nonconf_scores, q_level))

    def calibrate_quantiles(
        self,
        q_pred_9x24: np.ndarray,
        non_negative: bool,
        night_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if not self.enabled or len(self.nonconf_scores) < 24 * 5:
            out = _clip_non_neg(q_pred_9x24, non_negative)
            _, out = apply_solar_night_zero(out[4], out, night_mask)
            return out

        out = q_pred_9x24.copy()
        w_spr = np.maximum(out[8] - out[0], 0.05 * self.mase_denom)
        # Tail-only [q10, q90] adjustment: leaves interior q20..q80 untouched to minimize CRPS tax
        out[0] = out[0] - float(self.q_pad) * w_spr
        out[8] = out[8] + float(self.q_pad) * w_spr
        # Enforce monotonicity across quantile axis in O(Q log Q) vectorized numpy
        out = np.sort(out, axis=0)
        out = _clip_non_neg(out, non_negative)
        _, out = apply_solar_night_zero(out[4], out, night_mask)
        return out


@dataclass
class PreReleaseReport:
    action: str
    passed: bool
    backtest_gain_pct: float
    worst_day_ok: bool
    physics_ok: bool
    failure_reasons: List[str]


class CounterfactualShadowSandbox:
    """Executes governed actions & maintains counterfactual shadow predictions for all actions."""

    def __init__(
        self,
        ontology: FOOKOntologyKernel,
        mase_denom: float,
        non_negative: bool,
        use_multiyear: bool = True,
        use_conformal: bool = True,
    ) -> None:
        self.ontology = ontology
        self.mase_denom = mase_denom
        self.non_negative = non_negative
        self.ledger = MultiYearEpisodicLedger(enabled=use_multiyear)
        self.conformal = OnlineConformalCalibrator(mase_denom=mase_denom, enabled=use_conformal)

        # Conservative Anchor2_StatGate state for [C2, TFM30]
        self.bb_cum_loss = np.array([0.0, 0.0], dtype=np.float64)
        self.bb_decay = 0.985
        self.ema_bias = np.zeros(24, dtype=np.float64)

        # Clean matured daily MAEs for paired Newey-West HAC gate, Trim3_Strict & causal covariate arbitration
        self.clean_c2_maes: List[float] = []
        self.clean_t25_maes: List[float] = []
        self.clean_t30_maes: List[float] = []
        self.clean_c2_cov_maes: List[float] = []
        self.clean_t30_cov_maes: List[float] = []

        # Shadow archive: shadow_preds[action][day_idx] = (point_24h, q_9x24)
        self.shadow_preds: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {a: {} for a in ALL_ACTIONS}
        self.shadow_maes: Dict[str, Dict[int, float]] = {a: {} for a in ALL_ACTIONS}
        self.matured_days: List[int] = []

    def select_causal_backbone_views(
        self,
        c2_pt: np.ndarray, c2_q: np.ndarray,
        tfm30_pt: np.ndarray, tfm30_q: np.ndarray,
        c2_cov_pt: Optional[np.ndarray] = None, c2_cov_q: Optional[np.ndarray] = None,
        tfm30_cov_pt: Optional[np.ndarray] = None, tfm30_cov_q: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Strictly causal per-backbone arbitration between univariate and Cov_DetFuture using <= t-3 matured errors."""
        W = 42
        use_c2_cov = (
            c2_cov_pt is not None
            and c2_cov_q is not None
            and len(self.clean_c2_cov_maes) >= 28
            and float(np.mean(self.clean_c2_cov_maes[-W:])) < 0.975 * float(np.mean(self.clean_c2_maes[-W:]))
        )
        use_t30_cov = (
            tfm30_cov_pt is not None
            and tfm30_cov_q is not None
            and len(self.clean_t30_cov_maes) >= 28
            and float(np.mean(self.clean_t30_cov_maes[-W:])) < 0.975 * float(np.mean(self.clean_t30_maes[-W:]))
        )
        sel_c2_pt, sel_c2_q = (c2_cov_pt, c2_cov_q) if use_c2_cov else (c2_pt, c2_q)
        sel_t30_pt, sel_t30_q = (tfm30_cov_pt, tfm30_cov_q) if use_t30_cov else (tfm30_pt, tfm30_q)
        return sel_c2_pt, sel_c2_q, sel_t30_pt, sel_t30_q

    def _anchor2_weights(self) -> Tuple[float, float]:
        """Anchor2_StatGate: conservative [0.5, 0.5] + slow EWMA + 42d L=3 Newey-West HAC gate."""
        eta = 0.25
        shifted = self.bb_cum_loss - np.min(self.bb_cum_loss)
        w_h = np.exp(-eta * shifted)
        w_h /= np.sum(w_h)
        w = 0.7 * np.array([0.5, 0.5], dtype=np.float64) + 0.3 * w_h

        # 42-day paired Newey-West HAC statistical gate (L=3)
        W = 42
        if len(self.clean_c2_maes) >= W:
            e_c2 = np.array(self.clean_c2_maes[-W:], dtype=np.float64)
            e_t30 = np.array(self.clean_t30_maes[-W:], dtype=np.float64)
            d = e_c2 - e_t30
            d_bar = float(np.mean(d))
            d_c = d - d_bar
            v_hac = float(np.dot(d_c, d_c) / W)
            for lag in (1, 2, 3):
                gamma_l = float(np.dot(d_c[lag:], d_c[:-lag]) / W)
                v_hac += 2.0 * (1.0 - lag / 4.0) * gamma_l
            t_hac = d_bar / np.sqrt(max(v_hac, 1e-12) / W)
            ref_scale = max(float(np.mean(np.minimum(e_c2, e_t30))), self.mase_denom, 1e-6)
            rel_diff = abs(d_bar) / ref_scale
            if abs(t_hac) > 3.0 and rel_diff > 0.04:
                if d_bar < 0.0:
                    w = np.array([0.85, 0.15], dtype=np.float64)
                else:
                    w = np.array([0.15, 0.85], dtype=np.float64)

        return float(w[0]), float(w[1])

    def _dynamic_bb_weights(self) -> np.ndarray:
        """3-element weight vector [w_C2, w_TFM25, w_TFM30] for feature compatibility."""
        w_c2, w_t30 = self._anchor2_weights()
        return np.array([w_c2, 0.0, w_t30], dtype=np.float64)

    def _admit_tfm25_strict(self) -> bool:
        """Trim3_Strict: admit TFM25 only when both recent-28d and cumulative MAE beat min(C2, TFM30)."""
        if len(self.clean_c2_maes) < 28:
            return False
        m28_c2 = float(np.mean(self.clean_c2_maes[-28:]))
        m28_t25 = float(np.mean(self.clean_t25_maes[-28:]))
        m28_t30 = float(np.mean(self.clean_t30_maes[-28:]))
        if m28_t25 > 0.99 * min(m28_c2, m28_t30):
            return False
        cum_c2 = float(np.mean(self.clean_c2_maes))
        cum_t25 = float(np.mean(self.clean_t25_maes))
        cum_t30 = float(np.mean(self.clean_t30_maes))
        return cum_t25 <= 1.00 * min(cum_c2, cum_t30)

    def _postprocess_cand(
        self,
        pt: np.ndarray,
        q: np.ndarray,
        night_mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        pt_c = _clip_non_neg(pt, self.non_negative)
        q_c = _clip_non_neg(q, self.non_negative)
        pt_c, q_c = apply_solar_night_zero(pt_c, q_c, night_mask)
        return pt_c.astype(np.float32), q_c.astype(np.float32)

    def compute_all_shadow_candidates(
        self,
        day_idx: int,
        origin_dt64: np.datetime64,
        c2_pt: np.ndarray, c2_q: np.ndarray,
        tfm25_pt: np.ndarray, tfm25_q: np.ndarray,
        tfm30_pt: np.ndarray, tfm30_q: np.ndarray,
        spike_detected: bool,
        night_mask: Optional[np.ndarray] = None,
        c2_clean_pt: Optional[np.ndarray] = None,
        c2_clean_q: Optional[np.ndarray] = None,
        tfm30_clean_pt: Optional[np.ndarray] = None,
        tfm30_clean_q: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], bool]:
        """Compute & archive all 7 governed atomic actions in one vectorized pass."""
        w_c2, w_t30 = self._anchor2_weights()
        anc_pt = (w_c2 * c2_pt + w_t30 * tfm30_pt).astype(np.float32)
        anc_q = (w_c2 * c2_q + w_t30 * tfm30_q).astype(np.float32)
        anc_pt, anc_q = self._postprocess_cand(anc_pt, anc_q, night_mask)

        # L2_Trim3_Ensemble: strict outlier-trimmed 3-TSFM ensemble
        if self._admit_tfm25_strict():
            trim_pt = (0.38 * c2_pt + 0.24 * tfm25_pt + 0.38 * tfm30_pt).astype(np.float32)
            trim_q = (0.38 * c2_q + 0.24 * tfm25_q + 0.38 * tfm30_q).astype(np.float32)
        else:
            trim_pt, trim_q = anc_pt.copy(), anc_q.copy()

        # L1_Sanitized_Route: real GPU re-inferred cleaned predictions when spike detected
        if spike_detected:
            if c2_clean_pt is not None and tfm30_clean_pt is not None:
                san_pt = (w_c2 * c2_clean_pt + w_t30 * tfm30_clean_pt).astype(np.float32)
                san_q = (w_c2 * c2_clean_q + w_t30 * tfm30_clean_q).astype(np.float32)
            else:
                san_pt = (0.65 * tfm30_pt + 0.35 * np.minimum(c2_pt, tfm30_pt)).astype(np.float32)
                san_q = (0.65 * tfm30_q + 0.35 * np.minimum(c2_q, tfm30_q)).astype(np.float32)
        else:
            san_pt, san_q = anc_pt.copy(), anc_q.copy()

        # L1_MultiYear_Recall: level-normalized cross-year same-regime residual recall (count_hit=False!)
        anc_scale = max(float(np.mean(np.abs(anc_pt))), self.mase_denom, 1e-6)
        has_my, my_res, _ = self.ledger.query_multiyear_residual(
            day_idx, origin_dt64, anchor_scale=anc_scale, count_hit=False
        )
        if has_my:
            my_pt = (anc_pt + my_res.astype(np.float32)).astype(np.float32)
            my_q = (anc_q + my_res.astype(np.float32)[None, :]).astype(np.float32)
        else:
            my_pt, my_q = anc_pt.copy(), anc_q.copy()

        # L3_Bias_Calibrated: conservative EMA bias correction on safe anchor
        cal_pt = (anc_pt + 0.7 * self.ema_bias.astype(np.float32)).astype(np.float32)
        cal_q = (anc_q + 0.7 * self.ema_bias.astype(np.float32)[None, :]).astype(np.float32)

        cands: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            "L0_Frozen_C2": self._postprocess_cand(c2_pt, c2_q, night_mask),
            "L0_Frozen_TFM3": self._postprocess_cand(tfm30_pt, tfm30_q, night_mask),
            "L1_Sanitized_Route": self._postprocess_cand(san_pt, san_q, night_mask),
            "L1_MultiYear_Recall": self._postprocess_cand(my_pt, my_q, night_mask),
            "L2_SafeAnchor": (anc_pt, anc_q),
            "L2_Trim3_Ensemble": self._postprocess_cand(trim_pt, trim_q, night_mask),
            "L3_Bias_Calibrated": self._postprocess_cand(cal_pt, cal_q, night_mask),
        }

        for a, pair in cands.items():
            self.shadow_preds[a][day_idx] = pair

        return cands, has_my

    def pre_release_verify(
        self,
        action: str,
        pred_24h: np.ndarray,
        context: np.ndarray,
        origin_dt64: Optional[np.datetime64] = None,
        night_mask: Optional[np.ndarray] = None,
        spike_detected: bool = False,
        backtest_window: int = 28,
    ) -> PreReleaseReport:
        """Zero-leakage pre-release verification: Physics + Regime-Decoupled / 28d Anchor Backtest."""
        phys_ok, reasons = self.ontology.check_physics(pred_24h, context, night_mask=night_mask)

        # L2_SafeAnchor is the guaranteed safe default
        if action == "L2_SafeAnchor":
            return PreReleaseReport(action, phys_ok, 0.0, True, phys_ok, reasons)

        # L1_Sanitized_Route: pass when Probe 1 confirms active spike (rare unbacktested telemetry event)
        if action == "L1_Sanitized_Route" and spike_detected:
            return PreReleaseReport(action, phys_ok, 0.0, True, phys_ok, reasons)

        # Regime-decoupled verification for L1_MultiYear_Recall
        if action == "L1_MultiYear_Recall":
            if origin_dt64 is None:
                return PreReleaseReport(action, False, -1.0, False, phys_ok, reasons + ["backtest_degraded"])
            rkey = _regime_key(origin_dt64)
            if self.ledger.regime_trust.get(rkey, 0.0) <= 0.30:
                return PreReleaseReport(action, False, -1.0, False, phys_ok, reasons + ["backtest_degraded"])
            pairs = self.ledger.regime_matured_pairs.get(rkey, [])
            if len(pairs) >= 3:
                sub = pairs[-backtest_window:]
                my_errs = np.array([p[0] for p in sub], dtype=np.float64)
                anc_errs = np.array([p[1] for p in sub], dtype=np.float64)
                anc_mean = float(np.mean(anc_errs)) + 1e-6
                gain_pct = float((anc_mean - float(np.mean(my_errs))) / anc_mean * 100.0)
                bt_ok = float(np.mean(my_errs)) <= anc_mean * 1.005
                worst_ok = float(np.max(my_errs)) <= 1.05 * float(np.max(anc_errs))
            else:
                gain_pct = 0.0
                bt_ok = True
                worst_ok = True
            if not bt_ok:
                reasons.append("backtest_degraded")
            if not worst_ok:
                reasons.append("high_worst_day_risk")
            return PreReleaseReport(action, phys_ok and bt_ok and worst_ok, gain_pct, worst_ok, phys_ok, reasons)

        # Regular actions: compare against L2_SafeAnchor over 28d matured clean window
        recent = self.matured_days[-backtest_window:]
        if len(recent) < 14:
            return PreReleaseReport(action, False, -1.0, False, phys_ok, reasons + ["backtest_degraded"])

        c_errs = np.array([self.shadow_maes[action][d] for d in recent], dtype=np.float64)
        ref_errs = np.array([self.shadow_maes["L2_SafeAnchor"][d] for d in recent], dtype=np.float64)

        ref_mean = float(np.mean(ref_errs)) + 1e-6
        gain_pct = float((ref_mean - float(np.mean(c_errs))) / ref_mean * 100.0)
        worst_ok = float(np.max(c_errs)) <= 1.05 * float(np.max(ref_errs))

        if action == "L3_Bias_Calibrated":
            bt_ok = gain_pct >= 1.5
        else:
            bt_ok = gain_pct >= 0.5

        if not bt_ok:
            reasons.append("backtest_degraded")
        if not worst_ok:
            reasons.append("high_worst_day_risk")

        passed = phys_ok and bt_ok and worst_ok
        return PreReleaseReport(action, passed, gain_pct, worst_ok, phys_ok, reasons)

    def settle_matured_day(
        self,
        matured_day: int,
        origin_dt64: np.datetime64,
        y_obs_24h: np.ndarray,
        c2_pt: np.ndarray,
        tfm25_pt: np.ndarray,
        tfm30_pt: np.ndarray,
        released_q_9x24: np.ndarray,
        used_multiyear_recall: bool,
        had_multiyear_match: bool = False,
        active_mask: Optional[np.ndarray] = None,
        c2_cov_pt: Optional[np.ndarray] = None,
        tfm30_cov_pt: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, float], str, bool]:
        """Settle counterfactual errors for all shadow actions once ground-truth matures."""
        maes: Dict[str, float] = {}
        for a in ALL_ACTIONS:
            pt_a, _ = self.shadow_preds[a][matured_day]
            err = float(np.mean(np.abs(y_obs_24h - pt_a)))
            self.shadow_maes[a][matured_day] = err
            maes[a] = err

        self.matured_days.append(matured_day)
        best_action = min(maes.items(), key=lambda kv: kv[1])[0]

        # Check if observed day itself is an isolated telemetry spike before updating weights/memory
        is_clean = True
        if len(self.matured_days) >= 10:
            hist_ref = np.array([self.shadow_maes["L0_Frozen_C2"][d] for d in self.matured_days[-31:-1]])
            med = float(np.median(hist_ref))
            mad = float(np.median(np.abs(hist_ref - med))) + 1e-6
            if maes["L0_Frozen_C2"] > med + 6.0 * mad and maes["L0_Frozen_C2"] > 2.3 * med:
                is_clean = False

        # Update online conformal calibrator on actual released quantiles (active hours only for Solar)
        self.conformal.update(y_obs_24h, released_q_9x24, active_mask=active_mask)

        if is_clean:
            scale = self.mase_denom + 1e-6
            e_c2_raw = float(np.mean(np.abs(y_obs_24h - c2_pt)))
            e_t25_raw = float(np.mean(np.abs(y_obs_24h - tfm25_pt)))
            e_t30_raw = float(np.mean(np.abs(y_obs_24h - tfm30_pt)))
            self.clean_c2_maes.append(e_c2_raw)
            self.clean_t25_maes.append(e_t25_raw)
            self.clean_t30_maes.append(e_t30_raw)
            if c2_cov_pt is not None:
                self.clean_c2_cov_maes.append(float(np.mean(np.abs(y_obs_24h - c2_cov_pt))))
            if tfm30_cov_pt is not None:
                self.clean_t30_cov_maes.append(float(np.mean(np.abs(y_obs_24h - tfm30_cov_pt))))

            # Use active causal views for cumulative backbone loss tracking
            e_c2_eff = min(e_c2_raw, self.clean_c2_cov_maes[-1]) if (
                c2_cov_pt is not None and len(self.clean_c2_cov_maes) >= 14
                and float(np.mean(self.clean_c2_cov_maes[-28:])) < 0.99 * float(np.mean(self.clean_c2_maes[-28:]))
            ) else e_c2_raw
            e_t30_eff = min(e_t30_raw, self.clean_t30_cov_maes[-1]) if (
                tfm30_cov_pt is not None and len(self.clean_t30_cov_maes) >= 14
                and float(np.mean(self.clean_t30_cov_maes[-28:])) < 0.99 * float(np.mean(self.clean_t30_maes[-28:]))
            ) else e_t30_raw
            self.bb_cum_loss = self.bb_decay * self.bb_cum_loss + np.array([e_c2_eff / scale, e_t30_eff / scale])

            # Update EMA bias relative to safe anchor
            anc_pt, _ = self.shadow_preds["L2_SafeAnchor"][matured_day]
            res_anc = y_obs_24h.astype(np.float64) - anc_pt.astype(np.float64)
            self.ema_bias = 0.82 * self.ema_bias + 0.18 * res_anc

            # Archive level-normalized residual into multi-year episodic ledger
            anc_scale = max(float(np.mean(np.abs(anc_pt))), self.mase_denom, 1e-6)
            self.ledger.add_matured(matured_day, origin_dt64, res_anc, anc_scale, best_action, is_clean=True)

            # Backward revision whenever multi-year recall was active or matched in shadow
            if used_multiyear_recall or had_multiyear_match:
                self.ledger.backward_revise(
                    my_mae=maes["L1_MultiYear_Recall"],
                    anchor_mae=maes["L2_SafeAnchor"],
                    current_day=matured_day,
                    origin_dt64=origin_dt64,
                )

        return maes, best_action, is_clean
