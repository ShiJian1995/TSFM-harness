"""Phase 3: Ontology-Constrained Compositional Operational Pipeline Synthesis.

Implements the three Phase 3 theoretical upgrades:
1. ContextualResidualCorrector (L3_Contextual_Residual):
   Strictly causal online regularized contextual Ridge residual learner (<= t - 3 matured clean days),
   leveraging real NWP meteorological covariates, calendar/solar geometry, and multi-backbone structure
   with online OOS variance-optimal shrinkage.
2. KernelMultiYearMemory (MultiYear_Kernel_Shrinkage):
   Diurnal-profile cosine similarity x circular calendar kernel episodic memory with closed-form
   SNR-optimal shrinkage lambda* = Cov / (Var + sigma^2) per regime.
3. Compositional Operational Pipeline Synthesis (Op_In + Op_BB + Op_Post + Op_Cal):
   - 5-TSFM statistical-gated multi-backbone pool (Chronos-2, TimesFM-3.0, TimesFM-2.5, Chronos-Bolt, Sundial-128M)
   - Single-pass multi-primitive Laya (421M) online synthesis (choice for backbone mode + dual noul/score gates
     for composing alpha1 * MultiYear_Kernel + alpha2 * ContextualResidual) under FOOK compatibility mask
   - Anytime-Valid E-Value Sequential Risk Control (Ville's inequality safety envelope) replacing static vetoes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from chrono_harness.fook_ontology import (
    DomainOntologyConfig,
    FOOKOntologyKernel,
    _is_eu_holiday_or_bridge,
    apply_solar_night_zero,
    compute_night_zero_mask,
    detect_short_spikes_and_freeze,
)
from chrono_harness.laya_adapter import LayaDecisionAdapter, mask_and_renormalize_probs
from chrono_harness.sandbox_and_gate import (
    OnlineConformalCalibrator,
    _clip_non_neg,
    _day_of_year_and_wknd,
    _regime_key,
)


# ---------------------------------------------------------------------------
# 1. Strictly Causal Online Contextual Residual Corrector
# ---------------------------------------------------------------------------

class ContextualResidualCorrector:
    """Online regularized contextual Ridge regression for systematic TSFM residual correction.

    Updated strictly on clean matured days (s = t - 3) with exponential forgetting and
    online OOS variance-optimal shrinkage lambda* in [0, 1] to prevent negative adaptation.
    """

    def __init__(
        self,
        mase_denom: float,
        decay: float = 0.992,
        ridge_lambda: float = 25.0,
        min_matured_days: int = 21,
        enabled: bool = True,
    ) -> None:
        self.mase_denom = max(float(mase_denom), 1e-6)
        self.decay = decay
        self.ridge_lambda = ridge_lambda
        self.min_matured_days = min_matured_days
        self.enabled = enabled

        self.dim: Optional[int] = None
        self.A: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None
        self.w: Optional[np.ndarray] = None
        self.n_clean_days: int = 0

        # Online causal standardization stats for raw NWP channels (<= t - 3)
        self._cov_mean: Optional[np.ndarray] = None
        self._cov_m2: Optional[np.ndarray] = None
        self._cov_count: int = 0

        # Online OOS MAE gain tracking (strictly causal <= t - 3)
        self._oos_anc_mae: List[float] = []
        self._oos_corr_mae: List[float] = []
        self._oos_act: List[float] = []
        self._oos_pred: List[float] = []
        self.shrinkage: float = 0.0
        self.oos_mae_gain_pct: float = -1.0

    def is_oos_beneficial(self) -> bool:
        """True iff trailing 28d OOS MAE strictly improves over anchor (stricter margin when no NWP features)."""
        req_gain = 1.0 if (self.dim is not None and self.dim > 13) else 2.5
        return (
            self.enabled
            and self.n_clean_days >= self.min_matured_days
            and len(self._oos_act) >= 28
            and self.shrinkage > 0.05
            and self.oos_mae_gain_pct >= req_gain
        )

    def _update_cov_stats(self, cov_24xC: np.ndarray) -> None:
        if cov_24xC.shape[1] == 0:
            return
        if self._cov_mean is None:
            self._cov_mean = np.mean(cov_24xC, axis=0).astype(np.float64)
            self._cov_m2 = np.var(cov_24xC, axis=0).astype(np.float64) * 24.0
            self._cov_count = 24
        else:
            for row in cov_24xC:
                self._cov_count += 1
                delta = row - self._cov_mean
                self._cov_mean += delta / self._cov_count
                delta2 = row - self._cov_mean
                self._cov_m2 += delta * delta2

    def _standardize_cov(self, cov_24xC: np.ndarray) -> np.ndarray:
        if cov_24xC.shape[1] == 0 or self._cov_mean is None or self._cov_count < 48:
            return np.zeros_like(cov_24xC, dtype=np.float64)
        std = np.sqrt(np.maximum(self._cov_m2 / max(self._cov_count - 1, 1), 1e-6))
        return np.clip((cov_24xC - self._cov_mean[None, :]) / std[None, :], -4.0, 4.0)

    def build_features(
        self,
        origin_dt64: np.datetime64,
        anc_pt: np.ndarray,
        bb_preds: List[np.ndarray],
        future_nwp_24xC: Optional[np.ndarray],
        scale: float,
    ) -> np.ndarray:
        """Build (24, D) strictly causal feature matrix for day t."""
        sc = max(float(scale), self.mase_denom, 1e-6)
        p_norm = np.clip(anc_pt.astype(np.float64) / sc, -5.0, 5.0)
        p_sq = np.clip(p_norm * p_norm, 0.0, 10.0)

        bb_stack = np.stack([b.astype(np.float64) for b in bb_preds], axis=0)
        bb_std = np.clip(np.std(bb_stack, axis=0) / sc, 0.0, 5.0)
        bb_diff = np.clip((bb_stack[0] - bb_stack[1]) / sc, -5.0, 5.0) if len(bb_preds) >= 2 else np.zeros(24)

        doy, is_wknd = _day_of_year_and_wknd(origin_dt64)
        is_hol = 1.0 if _is_eu_holiday_or_bridge(origin_dt64) else 0.0
        hours = np.arange(24, dtype=np.float64)

        base = np.column_stack([
            np.ones(24, dtype=np.float64),
            p_norm,
            p_sq,
            bb_std,
            bb_diff,
            np.sin(2.0 * np.pi * hours / 24.0),
            np.cos(2.0 * np.pi * hours / 24.0),
            np.sin(4.0 * np.pi * hours / 24.0),
            np.cos(4.0 * np.pi * hours / 24.0),
            np.full(24, np.sin(2.0 * np.pi * doy / 365.25)),
            np.full(24, np.cos(2.0 * np.pi * doy / 365.25)),
            np.full(24, 1.0 if is_wknd else 0.0),
            np.full(24, is_hol),
        ])

        if future_nwp_24xC is not None and future_nwp_24xC.shape[1] > 0:
            z_cov = self._standardize_cov(future_nwp_24xC.astype(np.float64))
            # Include nonlinear quadratic terms for first 2 primary physical drivers (e.g. irradiance / wind speed)
            n_q = min(2, z_cov.shape[1])
            z_sq = np.clip(z_cov[:, :n_q] ** 2, 0.0, 8.0)
            return np.concatenate([base, z_cov, z_sq], axis=1)
        return base

    def predict_residual(
        self,
        phi_24xD: np.ndarray,
        scale: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (shrunk_res_24h, raw_res_24h) in original target units."""
        if not self.enabled or self.w is None or self.n_clean_days < self.min_matured_days:
            z = np.zeros(24, dtype=np.float64)
            return z, z
        sc = max(float(scale), self.mase_denom, 1e-6)
        raw_norm = np.clip(phi_24xD @ self.w, -1.5, 1.5)
        raw_res = raw_norm * sc
        shrunk_res = raw_res * self.shrinkage
        return shrunk_res, raw_res

    def update(
        self,
        phi_24xD: np.ndarray,
        y_obs_24h: np.ndarray,
        anc_pt_24h: np.ndarray,
        raw_pred_res_24h: np.ndarray,
        future_nwp_24xC: Optional[np.ndarray],
        scale: float,
        active_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Strictly causal update on matured clean day s = t - 3."""
        if not self.enabled:
            return
        if future_nwp_24xC is not None and future_nwp_24xC.shape[1] > 0:
            self._update_cov_stats(future_nwp_24xC.astype(np.float64))

        sc = max(float(scale), self.mase_denom, 1e-6)
        actual_res = y_obs_24h.astype(np.float64) - anc_pt_24h.astype(np.float64)

        mask = active_mask if (active_mask is not None and np.any(active_mask)) else np.ones(24, dtype=bool)

        # Update OOS MAE-optimal shrinkage BEFORE fitting on today's label (100% out-of-sample!)
        if self.n_clean_days >= self.min_matured_days:
            self._oos_act.append(actual_res[mask].copy())
            self._oos_pred.append(raw_pred_res_24h[mask].copy())
            if len(self._oos_act) > 42:
                self._oos_act = self._oos_act[-42:]
                self._oos_pred = self._oos_pred[-42:]
            if len(self._oos_act) >= 14:
                a_cat = np.concatenate(self._oos_act[-28:])
                p_cat = np.concatenate(self._oos_pred[-28:])
                base_mae = float(np.mean(np.abs(a_cat))) + 1e-9
                best_lam = 0.0
                best_mae = base_mae
                for cand_lam in (0.20, 0.40, 0.60, 0.80):
                    c_mae = float(np.mean(np.abs(a_cat - cand_lam * p_cat)))
                    if c_mae < best_mae:
                        best_mae = c_mae
                        best_lam = cand_lam
                self.oos_mae_gain_pct = (base_mae - best_mae) / base_mae * 100.0
                self.shrinkage = best_lam if self.oos_mae_gain_pct >= 0.8 else 0.0
            else:
                self.oos_mae_gain_pct = -1.0
                self.shrinkage = 0.0

        # Update Ridge sufficient statistics (strong regularization for heavy-tailed energy errors)
        Phi_m = phi_24xD[mask]
        r_m = np.clip(actual_res[mask] / sc, -2.0, 2.0)
        D = Phi_m.shape[1]
        if self.A is None or self.dim != D:
            self.dim = D
            self.A = np.zeros((D, D), dtype=np.float64)
            self.b = np.zeros(D, dtype=np.float64)

        self.A = self.decay * self.A + (Phi_m.T @ Phi_m)
        self.b = self.decay * self.b + (Phi_m.T @ r_m)
        self.n_clean_days += 1

        if self.n_clean_days >= self.min_matured_days:
            reg = max(self.ridge_lambda, 150.0) * np.eye(D, dtype=np.float64)
            reg[0, 0] = 15.0  # lighter penalty on intercept
            try:
                self.w = np.linalg.solve(self.A + reg, self.b)
            except np.linalg.LinAlgError:
                self.w = np.linalg.lstsq(self.A + reg, self.b, rcond=None)[0]


# ---------------------------------------------------------------------------
# 2. Diurnal-Profile x Calendar Kernel Multi-Year Episodic Memory
# ---------------------------------------------------------------------------

class KernelMultiYearMemory:
    """Kernelized cross-year episodic memory with closed-form SNR-optimal shrinkage per regime."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.entries: List[Dict[str, Any]] = []
        self.recall_hits: int = 0
        # Per-regime OOS pairs of (actual_rel_res, raw_my_rel_res) & OOS MAE gain for closed-form optimal shrinkage
        self._regime_oos_act: Dict[str, List[float]] = {"holiday": [], "weekday": [], "weekend": []}
        self._regime_oos_pred: Dict[str, List[float]] = {"holiday": [], "weekday": [], "weekend": []}
        self._regime_oos_anc_mae: Dict[str, List[float]] = {"holiday": [], "weekday": [], "weekend": []}
        self._regime_oos_my_mae: Dict[str, List[float]] = {"holiday": [], "weekday": [], "weekend": []}
        self.regime_lambda: Dict[str, float] = {"holiday": 0.55, "weekday": 0.35, "weekend": 0.35}
        self.regime_beneficial: Dict[str, bool] = {"holiday": True, "weekday": False, "weekend": False}

    @staticmethod
    def _norm_profile(arr_24h: np.ndarray) -> np.ndarray:
        x = arr_24h.astype(np.float64)
        mu = float(np.mean(x))
        sd = float(np.std(x)) + 1e-6
        v = (x - mu) / sd
        nrm = float(np.linalg.norm(v)) + 1e-6
        return v / nrm

    def add_matured(
        self,
        day_idx: int,
        origin_dt64: np.datetime64,
        residual_24h: np.ndarray,
        anc_pt_24h: np.ndarray,
        anchor_scale: float,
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
            "profile": self._norm_profile(anc_pt_24h),
            "rel_res": rel_res.copy(),
        })

    def query(
        self,
        current_day: int,
        origin_dt64: np.datetime64,
        anc_pt_24h: np.ndarray,
        anchor_scale: float,
        min_age_days: int = 300,
        doy_radius: int = 14,
    ) -> Tuple[bool, np.ndarray, np.ndarray]:
        """Return (has_match, shrunk_res_24h, raw_rel_res_24h)."""
        z = np.zeros(24, dtype=np.float64)
        if not self.enabled or current_day < min_age_days or not self.entries:
            return False, z, z

        rkey = _regime_key(origin_dt64)
        lam = self.regime_lambda.get(rkey, 0.0)
        doy, is_wknd = _day_of_year_and_wknd(origin_dt64)
        is_hol = _is_eu_holiday_or_bridge(origin_dt64)
        cur_prof = self._norm_profile(anc_pt_24h)

        matched: List[np.ndarray] = []
        weights: List[float] = []
        for e in self.entries:
            if current_day - e["day_idx"] < min_age_days:
                continue
            d_doy = min(abs(doy - e["doy"]), 365 - abs(doy - e["doy"]))
            if is_hol:
                if e["is_hol"] and d_doy <= 12:
                    sim = max(0.15, float(np.dot(cur_prof, e["profile"])))
                    w = 2.0 * np.exp(-d_doy / 7.0) * sim
                    matched.append(e["rel_res"])
                    weights.append(w)
            else:
                if (not e["is_hol"]) and (e["is_wknd"] == is_wknd) and (d_doy <= doy_radius):
                    sim = max(0.10, float(np.dot(cur_prof, e["profile"])))
                    w = np.exp(-d_doy / 7.0) * sim
                    matched.append(e["rel_res"])
                    weights.append(w)

        if len(matched) < (1 if is_hol else 3):
            return False, z, z

        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr /= np.sum(w_arr)
        raw_rel = np.sum(np.stack(matched, axis=0) * w_arr[:, None], axis=0)
        shrunk_res = raw_rel * max(float(anchor_scale), 1e-6) * lam
        is_beneficial = (lam > 0.08) and self.regime_beneficial.get(rkey, False)
        return is_beneficial, shrunk_res, raw_rel

    def update_oos_shrinkage(
        self,
        origin_dt64: np.datetime64,
        actual_rel_res_24h: np.ndarray,
        raw_my_rel_res_24h: np.ndarray,
    ) -> None:
        """Exact OOS MAE-optimal shrinkage per regime on matured Year-2 days (prevents Wind/Price drag)."""
        if not self.enabled:
            return
        rkey = _regime_key(origin_dt64)
        self._regime_oos_act[rkey].append(actual_rel_res_24h.copy())
        self._regime_oos_pred[rkey].append(raw_my_rel_res_24h.copy())
        if len(self._regime_oos_act[rkey]) > 42:
            self._regime_oos_act[rkey] = self._regime_oos_act[rkey][-42:]
            self._regime_oos_pred[rkey] = self._regime_oos_pred[rkey][-42:]

        min_days = 1 if rkey == "holiday" else 5
        if len(self._regime_oos_act[rkey]) >= min_days:
            a_cat = np.concatenate(self._regime_oos_act[rkey][-28:])
            p_cat = np.concatenate(self._regime_oos_pred[rkey][-28:])
            base_mae = float(np.mean(np.abs(a_cat))) + 1e-9
            best_lam = 0.0
            best_mae = base_mae
            for cand_lam in (0.25, 0.45, 0.65, 0.80):
                c_mae = float(np.mean(np.abs(a_cat - cand_lam * p_cat)))
                if c_mae < best_mae:
                    best_mae = c_mae
                    best_lam = cand_lam
            gain_pct = (base_mae - best_mae) / base_mae * 100.0
            if gain_pct >= 0.5 and best_lam > 0.0:
                self.regime_lambda[rkey] = best_lam
                self.regime_beneficial[rkey] = True
            else:
                self.regime_lambda[rkey] = 0.0
                self.regime_beneficial[rkey] = False


# ---------------------------------------------------------------------------
# 3. Anytime-Valid E-Value Sequential Risk Envelope (Ville's Inequality)
# ---------------------------------------------------------------------------

class EValueRiskEnvelope:
    """Anytime-valid test martingale safeguarding compositional synthesis against sustained harm.

    Maintains E_t >= 1 testing H_0: E[err_comp - err_anchor] <= 0.
    By Ville's inequality, P(exists t: E_t >= 1/alpha) <= alpha.
    """

    def __init__(self, alpha: float = 0.05, eta: float = 1.5, enabled: bool = True) -> None:
        self.alpha = alpha
        self.threshold = 1.0 / max(alpha, 1e-4)
        self.eta = eta
        self.enabled = enabled
        self.e_value: float = 1.0
        self.rollbacks: int = 0
        self.cooldown_days: int = 0

    def update(self, err_comp: float, err_anchor: float, scale: float) -> bool:
        """Update E-process on matured day; returns True if safety envelope triggered rollback."""
        if not self.enabled:
            return False
        diff = (float(err_comp) - float(err_anchor)) / max(float(scale), 1e-6)
        # Bounded log-wealth increment
        mult = max(0.2, 1.0 + self.eta * float(np.clip(diff, -0.5, 1.0)))
        self.e_value = max(1.0, self.e_value * mult)
        if self.e_value >= self.threshold:
            self.rollbacks += 1
            self.e_value = 1.0
            self.cooldown_days = 7
            return True
        if self.cooldown_days > 0:
            self.cooldown_days -= 1
        return False

    def is_safe_to_compose(self) -> bool:
        return (not self.enabled) or (self.cooldown_days == 0)


# ---------------------------------------------------------------------------
# 4. 5-TSFM Statistical-Gated Multi-Backbone Pool
# ---------------------------------------------------------------------------

class MultiBackbonePool:
    """Manages up to 5 cross-architecture TSFMs + NWP covariate views with strictly causal selection."""

    def __init__(self, bb_names: List[str], mase_denom: float) -> None:
        self.bb_names = list(bb_names)
        self.mase_denom = max(float(mase_denom), 1e-6)
        self.clean_maes: Dict[str, List[float]] = {b: [] for b in self.bb_names}

    def update(self, y_obs_24h: np.ndarray, preds_map: Dict[str, np.ndarray]) -> None:
        for b in self.bb_names:
            if b in preds_map:
                err = float(np.mean(np.abs(y_obs_24h - preds_map[b].astype(np.float64))))
                self.clean_maes[b].append(err)

    def get_backbone_modes(
        self,
        preds_pt: Dict[str, np.ndarray],
        preds_q: Dict[str, np.ndarray],
        has_nwp: bool,
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Synthesize 3 complementary Stage-2 backbone modes:
          - BB_SafeAnchor: conservative equal blend of top-2 strong backbones (or NWP top-2)
          - BB_MultiPool_StatGate: statistical-gated inverse-MAE blend across all qualifying TSFMs
          - BB_Dominant_Single: single best backbone on trailing 42d matured window
        """
        # Identify primary top-2 pair (NWP pair when NWP exists, else C2 + TFM30)
        if has_nwp and "C2_NWP" in preds_pt and "T30_NWP" in preds_pt:
            p_pair = ["C2_NWP", "T30_NWP"]
        else:
            p_pair = [b for b in ("C2_Uni", "T30_Uni") if b in preds_pt]
            if len(p_pair) < 2:
                p_pair = self.bb_names[:2]

        anc_pt = 0.5 * (preds_pt[p_pair[0]] + preds_pt[p_pair[1]])
        anc_q = 0.5 * (preds_q[p_pair[0]] + preds_q[p_pair[1]])

        # Statistical-gated multi-pool blend over all backbones within 1.03x of trailing 28d best
        n_hist = min(len(self.clean_maes[b]) for b in p_pair)
        if n_hist >= 14:
            W = min(42, n_hist)
            means = {b: float(np.mean(self.clean_maes[b][-W:])) for b in self.bb_names if len(self.clean_maes[b]) >= 14}
            best_b = min(means.items(), key=lambda kv: kv[1])[0]
            best_m = means[best_b]
            dom_pt, dom_q = preds_pt[best_b].copy(), preds_q[best_b].copy()

            # Admit all backbones within 1.05x of best_m with gentle softmax inverse-error weights (blocks weak TSFMs)
            admitted = [b for b, m in means.items() if m <= 1.05 * best_m]
            if not admitted:
                admitted = [best_b]
            rel_e = np.array([(means[b] - best_m) / max(best_m, 1e-6) for b in admitted], dtype=np.float64)
            w = np.exp(-10.0 * rel_e)
            w /= np.sum(w)
            pool_pt = np.zeros_like(anc_pt, dtype=np.float64)
            pool_q = np.zeros_like(anc_q, dtype=np.float64)
            for wb, b in zip(w, admitted):
                pool_pt += wb * preds_pt[b].astype(np.float64)
                pool_q += wb * preds_q[b].astype(np.float64)
            pool_pt = pool_pt.astype(np.float32)
            pool_q = pool_q.astype(np.float32)
        else:
            pool_pt, pool_q = anc_pt.copy(), anc_q.copy()
            dom_pt, dom_q = anc_pt.copy(), anc_q.copy()

        return {
            "BB_SafeAnchor": (anc_pt.astype(np.float32), anc_q.astype(np.float32)),
            "BB_MultiPool_StatGate": (pool_pt, pool_q),
            "BB_Dominant_Single": (dom_pt.astype(np.float32), dom_q.astype(np.float32)),
        }


# ---------------------------------------------------------------------------
# 5. Compositional Pipeline Synthesizer (Laya 421M Multi-Primitive + RLCD)
# ---------------------------------------------------------------------------

BB_MODES = ["BB_SafeAnchor", "BB_MultiPool_StatGate", "BB_Dominant_Single"]
GATE_LEVELS = ["0.0", "0.5", "1.0"]


@dataclass
class Phase3RunResult:
    method_name: str
    point: np.ndarray
    quantiles: np.ndarray
    raw_quantiles: np.ndarray
    coverage_80: float
    active_coverage_80: float
    rollbacks: int
    laya_predict_calls: int
    laya_updates: int
    unique_pipelines_used: int
    pipeline_counts: Dict[str, int]
    multiyear_active_days: int
    ctx_res_active_days: int


def _laya_compose_online(
    adapter: LayaDecisionAdapter,
    state: Dict[str, Any],
    legal_bb: List[str],
    allow_my: bool,
    allow_res: bool,
) -> Tuple[str, float, float]:
    """Single-pass multi-primitive Laya (421M) compositional pipeline synthesis."""
    adapter.model.eval()
    adapter.predict_calls += 1

    questions: Dict[str, Dict[str, Any]] = {
        "bb_mode": {
            "type": "choice",
            "instructions": "Select the optimal Stage-2 multi-backbone fusion operator.",
            "criteria": list(legal_bb),
        }
    }
    if allow_my:
        questions["my_gate"] = {
            "type": "choice",
            "instructions": "Select Stage-3 Multi-Year Kernel Memory blending weight alpha1.",
            "criteria": GATE_LEVELS,
        }
    if allow_res:
        questions["res_gate"] = {
            "type": "choice",
            "instructions": "Select Stage-3 Online Contextual Residual blending weight alpha2.",
            "criteria": GATE_LEVELS,
        }

    with torch.no_grad():
        res = adapter.agent.predict(
            state=state,
            questions=questions,
            max_len=adapter.max_len,
            head_max_len=adapter.head_max_len,
        )
    answers = res.get("answers", {})
    bb_probs, _ = mask_and_renormalize_probs(answers.get("bb_mode", {}).get("probabilities", {}), legal_bb)
    bb_choice = max(bb_probs.items(), key=lambda kv: kv[1])[0]

    alpha1 = 0.0
    if allow_my and "my_gate" in answers:
        p1, _ = mask_and_renormalize_probs(answers["my_gate"].get("probabilities", {}), GATE_LEVELS)
        # Expected value over {0.0, 0.5, 1.0} gives smooth continuous composition!
        alpha1 = float(0.0 * p1["0.0"] + 0.5 * p1["0.5"] + 1.0 * p1["1.0"])

    alpha2 = 0.0
    if allow_res and "res_gate" in answers:
        p2, _ = mask_and_renormalize_probs(answers["res_gate"].get("probabilities", {}), GATE_LEVELS)
        alpha2 = float(0.0 * p2["0.0"] + 0.5 * p2["0.5"] + 1.0 * p2["1.0"])

    return bb_choice, alpha1, alpha2


def _laya_archive_compositional_rlcd(
    adapter: LayaDecisionAdapter,
    state: Dict[str, Any],
    legal_bb: List[str],
    bb_maes: Dict[str, float],
    my_gate_maes: Optional[Dict[str, float]],
    res_gate_maes: Optional[Dict[str, float]],
    mase_denom: float,
    evolving: bool = True,
) -> None:
    """Archive counterfactual RLCD targets for all 3 compositional stages & trigger periodic fp32 head update."""
    if not evolving:
        return
    import laya.train as lt

    state_ids = lt.encode_state(adapter.tok, state, adapter.max_len)

    def _push(qid: str, instr: str, opts: List[str], maes_d: Dict[str, float]) -> None:
        if len(opts) < 2:
            return
        errs = np.array([maes_d[o] for o in opts], dtype=np.float64)
        sc = max(float(np.min(errs)), 0.1 * mase_denom, 1e-6)
        rel = (errs - np.min(errs)) / sc
        tgt = np.exp(-4.0 * np.clip(rel, 0.0, 5.0))
        tgt /= np.sum(tgt)
        q_int = lt.to_internal(qid, {"type": "choice", "instructions": instr, "criteria": list(opts)})
        it, _ = lt.make_item(adapter.tok, q_int, tgt.tolist(), state_ids, adapter.head_max_len, adapter.max_len)
        if it is not None:
            adapter.replay_buf.append(it)
            if len(adapter.replay_buf) > adapter.max_replay:
                adapter.replay_buf.pop(len(adapter.replay_buf) // 3)

    _push("bb_mode", "Select the optimal Stage-2 multi-backbone fusion operator.", legal_bb, bb_maes)
    if my_gate_maes is not None:
        _push("my_gate", "Select Stage-3 Multi-Year Kernel Memory blending weight alpha1.", GATE_LEVELS, my_gate_maes)
    if res_gate_maes is not None:
        _push("res_gate", "Select Stage-3 Online Contextual Residual blending weight alpha2.", GATE_LEVELS, res_gate_maes)

    adapter.clean_days_since_update += 1
    if len(adapter.replay_buf) >= 28 and adapter.clean_days_since_update >= adapter.k_update:
        adapter.clean_days_since_update = 0
        adapter.run_rlcd_update_step(max_updates=25, grad_steps=1, micro_batch=16)


def run_phase3_compositional_loop(
    ds_name: str,
    ds_category: str,
    origins: np.ndarray,
    contexts: List[np.ndarray],
    targets: np.ndarray,
    observed_targets: np.ndarray,
    mase_denom: float,
    non_negative: bool,
    maturity_lag_days: int,
    backbone_preds_pt: Dict[str, np.ndarray],
    backbone_preds_q: Dict[str, np.ndarray],
    future_nwp_list: Optional[List[np.ndarray]] = None,   # list of (24, C) arrays of operational NWP for target day
    irradiance_24h_list: Optional[List[np.ndarray]] = None,  # optional (24,) irradiance for Solar poai==0 -> P==0 physics
    neighbor_zscore_fn=None,
    neighbor_context_fn=None,
    l1_clean_c2: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    l1_clean_tfm30: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    ontology_config: Optional[DomainOntologyConfig] = None,
    laya_adapter: Optional[LayaDecisionAdapter] = None,
    method_name: str = "ChronoHarness_Phase3_Full",
    has_nwp: bool = False,
    use_compositional: bool = True,
    use_contextual_residual: bool = True,
    use_multiyear_kernel: bool = True,
    use_laya_backbone: bool = True,
    use_laya_evolution: bool = True,
    use_ontology_mask: bool = True,
    use_physics_ontology: bool = True,
    use_topology_ontology: bool = True,
    use_risk_envelope: bool = True,
    use_conformal: bool = True,
    use_l1_cleaning: bool = True,
) -> Phase3RunResult:
    """Execute Phase 3 Ontology-Constrained Compositional Operational Pipeline Synthesis over N rolling origins."""
    N, H = targets.shape
    pt_out = np.zeros((N, H), dtype=np.float32)
    q_out = np.zeros((N, 9, H), dtype=np.float32)
    raw_q_out = np.zeros((N, 9, H), dtype=np.float32)

    ontology = FOOKOntologyKernel(
        ds_name,
        ds_category,
        use_ontology_mask=use_ontology_mask,
        use_physics_ontology=use_physics_ontology,
        use_topology_ontology=use_topology_ontology,
        ontology_config=ontology_config,
    )
    bb_names = list(backbone_preds_pt.keys())
    pool = MultiBackbonePool(bb_names, mase_denom=mase_denom)
    ctx_res = ContextualResidualCorrector(mase_denom=mase_denom, enabled=use_contextual_residual)
    my_mem = KernelMultiYearMemory(enabled=use_multiyear_kernel)
    risk_env = EValueRiskEnvelope(alpha=0.05, eta=1.5, enabled=use_risk_envelope)
    conformal = OnlineConformalCalibrator(mase_denom=mase_denom, enabled=use_conformal)

    active_laya = laya_adapter if (use_laya_backbone and laya_adapter is not None) else None
    if active_laya is not None:
        active_laya.reset_for_dataset(seed=42)

    # Online non-Laya fallback contextual Hedge weights over BB_MODES (used when use_laya_backbone=False)
    bb_hedge_loss = {m: 0.0 for m in BB_MODES}

    # Audit & delayed settlement caches
    recent_mature_res: List[np.ndarray] = []
    recent_ref_maes: List[float] = []
    recent_active_maes: List[float] = []
    cached_bb_modes: Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    cached_phi: Dict[int, np.ndarray] = {}
    cached_raw_ctx_res: Dict[int, np.ndarray] = {}
    cached_shrunk_ctx_res: Dict[int, np.ndarray] = {}
    cached_my_raw_rel: Dict[int, Optional[np.ndarray]] = {}
    cached_my_shrunk: Dict[int, np.ndarray] = {}
    cached_scale: Dict[int, float] = {}
    cached_night_masks: Dict[int, np.ndarray] = {}
    cached_released_q: Dict[int, np.ndarray] = {}
    cached_laya_ctx: Dict[int, Tuple[Dict[str, Any], List[str], bool, bool]] = {}

    night_masks_all = np.zeros((N, H), dtype=bool)
    pipeline_counts: Dict[str, int] = {}
    my_active_days = 0
    res_active_days = 0

    for t in range(N):
        # ==============================================================
        # OUTER LOOP: Delayed Settlement (s = t - maturity_lag_days)
        # ==============================================================
        s = t - maturity_lag_days
        if s >= 0 and np.all(np.isfinite(observed_targets[s])):
            y_obs = observed_targets[s].astype(np.float64)
            s_night = cached_night_masks[s]
            s_active = ~s_night
            s_bb = cached_bb_modes[s]
            s_anc_pt = s_bb["BB_SafeAnchor"][0].astype(np.float64)
            s_pool_pt = s_bb["BB_MultiPool_StatGate"][0].astype(np.float64)
            s_scale = cached_scale[s]

            # Update conformal calibrator on actual released quantiles
            conformal.update(y_obs, cached_released_q[s], active_mask=s_active)

            # Check if observed day itself is an isolated telemetry spike
            err_anc = float(np.mean(np.abs(y_obs - s_anc_pt)))
            err_act = float(np.mean(np.abs(y_obs - pt_out[s].astype(np.float64))))
            is_clean = True
            if len(recent_ref_maes) >= 10:
                hist_r = np.asarray(recent_ref_maes[-30:], dtype=np.float64)
                med_r = float(np.median(hist_r))
                mad_r = float(np.median(np.abs(hist_r - med_r))) + 1e-6
                if err_anc > med_r + 6.0 * mad_r and err_anc > 2.3 * med_r:
                    is_clean = False

            recent_ref_maes.append(err_anc)
            recent_active_maes.append(err_act)
            recent_mature_res.append(y_obs - pt_out[s].astype(np.float64))

            if is_clean:
                # 1. Update 5-TSFM pool
                pool.update(y_obs, {b: backbone_preds_pt[b][s] for b in bb_names})

                # 2. Update E-value sequential risk envelope (comp vs MultiPool safe anchor)
                err_pool = float(np.mean(np.abs(y_obs - s_pool_pt)))
                risk_env.update(err_act, err_pool, scale=mase_denom)

                # 3. Update non-Laya Hedge losses
                for m in BB_MODES:
                    em = float(np.mean(np.abs(y_obs - s_bb[m][0].astype(np.float64)))) / (mase_denom + 1e-6)
                    bb_hedge_loss[m] = 0.96 * bb_hedge_loss[m] + em

                # 4. Update ContextualResidualCorrector (strictly OOS shrinkage + Ridge update)
                s_nwp = future_nwp_list[s] if future_nwp_list is not None else None
                ctx_res.update(
                    phi_24xD=cached_phi[s],
                    y_obs_24h=y_obs,
                    anc_pt_24h=s_pool_pt,
                    raw_pred_res_24h=cached_raw_ctx_res[s],
                    future_nwp_24xC=s_nwp,
                    scale=s_scale,
                    active_mask=s_active,
                )

                # 5. Update KernelMultiYearMemory (archive + closed-form OOS shrinkage)
                res_pool = y_obs - s_pool_pt
                my_mem.add_matured(s, origins[s], res_pool, s_pool_pt, s_scale, is_clean=True)
                if cached_my_raw_rel[s] is not None:
                    my_mem.update_oos_shrinkage(origins[s], res_pool / max(s_scale, 1e-6), cached_my_raw_rel[s])

                # 6. Counterfactual RLCD update of Laya (421M) compositional decision head
                if active_laya is not None and s in cached_laya_ctx:
                    st_s, leg_bb_s, allow_my_s, allow_res_s = cached_laya_ctx[s]
                    bb_maes_s = {m: float(np.mean(np.abs(y_obs - s_bb[m][0].astype(np.float64)))) for m in leg_bb_s}
                    my_maes_s = None
                    if allow_my_s:
                        my_s = cached_my_shrunk[s]
                        my_maes_s = {
                            g: float(np.mean(np.abs(y_obs - _clip_non_neg(s_pool_pt + float(g) * my_s, non_negative))))
                            for g in GATE_LEVELS
                        }
                    res_maes_s = None
                    if allow_res_s:
                        rs_s = cached_shrunk_ctx_res[s]
                        res_maes_s = {
                            g: float(np.mean(np.abs(y_obs - _clip_non_neg(s_pool_pt + float(g) * rs_s, non_negative))))
                            for g in GATE_LEVELS
                        }
                    _laya_archive_compositional_rlcd(
                        active_laya, st_s, leg_bb_s, bb_maes_s, my_maes_s, res_maes_s,
                        mase_denom=mase_denom, evolving=use_laya_evolution,
                    )

        # ==============================================================
        # INNER LOOP: 4-Stage Compositional Pipeline Synthesis
        # ==============================================================
        # Stage 4a: Causal Solar night_zero + optional irradiance==0 physics mask
        night_mask = compute_night_zero_mask(contexts[t], ontology.physics)
        if use_physics_ontology and ontology.physics.get("night_zero", False) and irradiance_24h_list is not None:
            irr_t = irradiance_24h_list[t]
            night_mask = night_mask | (irr_t <= 1e-3)
        cached_night_masks[t] = night_mask
        night_masks_all[t] = night_mask

        # Stage 1: FOOK 4-layer probes + Probe 1 v3 (block spikes + short spikes + F2 sensor freeze)
        nb_z = neighbor_zscore_fn(ds_name, t) if neighbor_zscore_fn is not None else []
        nb_ctxs = neighbor_context_fn(ds_name, t) if neighbor_context_fn is not None else []
        frz_idx, short_spk_idx = detect_short_spikes_and_freeze(
            contexts[t], ontology.physics, mase_denom, nb_ctxs if use_topology_ontology else []
        )
        has_f2_or_short = (len(frz_idx) > 0) or (len(short_spk_idx) > 0)

        # Compute Stage-2 multi-backbone candidate modes
        day_pt = {b: backbone_preds_pt[b][t] for b in bb_names}
        day_q = {b: backbone_preds_q[b][t] for b in bb_names}
        bb_modes = pool.get_backbone_modes(day_pt, day_q, has_nwp=has_nwp)
        cached_bb_modes[t] = bb_modes

        pool_pt, pool_q = bb_modes["BB_MultiPool_StatGate"]
        cur_scale = max(float(np.mean(np.abs(pool_pt))), mase_denom, 1e-6)
        cached_scale[t] = cur_scale

        # Query Stage-3 KernelMultiYearMemory
        has_my, my_shrunk, my_raw_rel = my_mem.query(t, origins[t], pool_pt, cur_scale)
        cached_my_raw_rel[t] = my_raw_rel if np.any(my_raw_rel != 0.0) else None
        cached_my_shrunk[t] = my_shrunk

        # Query Stage-3 ContextualResidualCorrector
        day_nwp = future_nwp_list[t] if future_nwp_list is not None else None
        phi_t = ctx_res.build_features(origins[t], pool_pt, [day_pt[b] for b in bb_names[:2]], day_nwp, cur_scale)
        cached_phi[t] = phi_t
        res_shrunk, res_raw = ctx_res.predict_residual(phi_t, cur_scale)
        cached_raw_ctx_res[t] = res_raw
        cached_shrunk_ctx_res[t] = res_shrunk

        probe = ontology.run_four_layer_probes(
            day_idx=t,
            origin_dt64=origins[t],
            context=contexts[t],
            mase_denom=mase_denom,
            recent_mature_res=recent_mature_res,
            recent_ref_maes=recent_ref_maes,
            recent_active_maes=recent_active_maes,
            backbone_preds_today={b: day_pt[b] for b in bb_names[:3]},
            neighbor_recent_zscores=nb_z,
            has_multiyear_match=has_my,
            neighbor_contexts=nb_ctxs,
        )
        f1_or_f2_active = (probe.spike_detected or has_f2_or_short) and use_l1_cleaning

        # FOOK Ontology Compatibility Constraints for Compositional Pipeline
        allow_my = use_multiyear_kernel and has_my and (not f1_or_f2_active)
        allow_res = (
            use_contextual_residual
            and ctx_res.is_oos_beneficial()
            and (not (use_ontology_mask and (f1_or_f2_active or probe.info_deficit_alert)))
        )

        # ---- Synthesize Compositional Pipeline: Op_In (+) Op_BB (+) Op_Post (+) Op_Cal ----
        op_in = "L1_Clean" if (f1_or_f2_active and use_ontology_mask and l1_clean_c2 is not None and t in l1_clean_c2) else ("NWP" if has_nwp else "Raw")

        if op_in == "L1_Clean" and l1_clean_c2 is not None and l1_clean_tfm30 is not None and t in l1_clean_c2 and t in l1_clean_tfm30:
            base_pt = 0.5 * (l1_clean_c2[t][0] + l1_clean_tfm30[t][0])
            base_q = 0.5 * (l1_clean_c2[t][1] + l1_clean_tfm30[t][1])
            chosen_bb = "L1_Cleaned_Anchor"
            alpha1, alpha2 = 0.0, 0.0
        elif not risk_env.is_safe_to_compose():
            base_pt, base_q = pool_pt, pool_q
            chosen_bb = "BB_MultiPool_StatGate"
            alpha1, alpha2 = 0.0, 0.0
        else:
            legal_bb = list(BB_MODES)
            # Determine Stage 2 & Stage 3 via online Laya (421M) or conservative MultiPool default
            is_laya_day = (
                active_laya is not None
                and (allow_my or allow_res or probe.is_special_calendar or (t % 10 == 0))
            )
            if is_laya_day and active_laya is not None:
                laya_st = {
                    "cat": ds_category,
                    "phenom": probe.phenomenon,
                    "hol": int(probe.is_special_calendar),
                    "nwp": int(has_nwp),
                    "my_lam": round(float(my_mem.regime_lambda.get(_regime_key(origins[t]), 0.0)), 2),
                    "res_shr": round(float(ctx_res.shrinkage), 2),
                    "bb_dis": round(float(probe.backbone_disagreement), 2),
                    "e_val": round(float(risk_env.e_value), 2),
                }
                cached_laya_ctx[t] = (laya_st, legal_bb, allow_my, allow_res)
                chosen_bb, alpha1, alpha2 = _laya_compose_online(active_laya, laya_st, legal_bb, allow_my, allow_res)
            else:
                # Default to BB_MultiPool_StatGate unless another mode beats it by >= 3.0% on trailing Hedge loss
                chosen_bb = "BB_MultiPool_StatGate"
                if t >= 42:
                    best_m = min(bb_hedge_loss.items(), key=lambda kv: kv[1])[0]
                    if bb_hedge_loss[best_m] < 0.97 * bb_hedge_loss["BB_MultiPool_StatGate"]:
                        chosen_bb = best_m
                alpha1 = 1.0 if allow_my else 0.0
                alpha2 = 1.0 if allow_res else 0.0

            # Ablation w/o Compositional Synthesis: force flat 1-of-K exclusive choice (cannot combine MY + CtxRes)
            if not use_compositional and alpha1 > 0.0 and alpha2 > 0.0:
                if alpha2 >= alpha1:
                    alpha1 = 0.0
                else:
                    alpha2 = 0.0

            base_pt, base_q = bb_modes[chosen_bb]

        # Compose Stage 3 post-corrections
        post_delta = (alpha1 * my_shrunk + alpha2 * res_shrunk).astype(np.float32)
        comp_pt = (base_pt + post_delta).astype(np.float32)
        comp_q = (base_q + post_delta[None, :]).astype(np.float32)

        # Stage 4: Physics constraints + TailACI_Active conformal calibration
        comp_pt = _clip_non_neg(comp_pt, non_negative)
        comp_q = _clip_non_neg(comp_q, non_negative)
        comp_pt, comp_q = apply_solar_night_zero(comp_pt, comp_q, night_mask)
        cal_q = conformal.calibrate_quantiles(comp_q, non_negative=non_negative, night_mask=night_mask)

        pt_out[t] = comp_pt
        raw_q_out[t] = comp_q
        q_out[t] = cal_q
        cached_released_q[t] = cal_q

        if alpha1 > 0.15:
            my_active_days += 1
        if alpha2 > 0.15:
            res_active_days += 1

        pipe_sig = f"{op_in}+{chosen_bb}+MY({1 if alpha1>0.15 else 0})+Res({1 if alpha2>0.15 else 0})"
        pipeline_counts[pipe_sig] = pipeline_counts.get(pipe_sig, 0) + 1

    # Dual-denominator coverage reporting
    valid = np.all(np.isfinite(targets), axis=1)
    y_v = targets[valid]
    in_pi = (y_v >= q_out[valid, 0, :]) & (y_v <= q_out[valid, 8, :])
    cov_80 = float(np.mean(in_pi))
    active_v = ~night_masks_all[valid]
    active_cov_80 = float(np.mean(in_pi[active_v])) if np.any(active_v) else cov_80

    return Phase3RunResult(
        method_name=method_name,
        point=pt_out,
        quantiles=q_out,
        raw_quantiles=raw_q_out,
        coverage_80=cov_80,
        active_coverage_80=active_cov_80,
        rollbacks=risk_env.rollbacks,
        laya_predict_calls=(active_laya.predict_calls if active_laya is not None else 0),
        laya_updates=(active_laya.update_count if active_laya is not None else 0),
        unique_pipelines_used=len(pipeline_counts),
        pipeline_counts=pipeline_counts,
        multiyear_active_days=my_active_days,
        ctx_res_active_days=res_active_days,
    )
