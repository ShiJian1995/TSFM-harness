"""Phase 4: Ontology-Guided Multi-Scale TS-RAG + Hybrid Residual Expert (Directions 1–5).

Implements all five Phase 4 accuracy and reliability upgrades under strict zero-leakage
(27h observation delay, 7d cold start, maturity_lag_days=3):

- Direction 1 (Optimized): Ontology-Guided Physics + TS-RAG Feature-Augmented Online L1
  Residual Expert (`HistGradientBoostingRegressor(loss="absolute_error")`) with recency
  sample weighting, periodic + drift-triggered retraining, cold-start guard, and strictly
  causal walk-forward OOS MAE shrinkage gating alpha_t in [0, 1].
  Also includes `run_standalone_gbdt_baseline()` for apples-to-apples comparison using the
  EXACT SAME NWP + physics + calendar + lag inputs.
- Direction 2: Horizon-Wise / Diurnal-Regime-Wise Adaptive Backbone Pool (`HorizonAwareBackbonePool`),
  learning empirical-Bayes shrunk weights across 4 physical diurnal regimes
  (Night 00-05h, MorningRamp 06-10h, MiddayPeak 11-16h, EveningPeak 17-23h).
- Direction 3 (Upgraded): Ontology Pillar 4 (`similarity_dimensions`) — Business-Specific
  Multi-Dimensional Similarity Retrieval (`OntologyMultiScaleMemory`):
  `intra_day_recent`, `weekly_same_dow`, `monthly_seasonal`, `weather_analog_day`, `yearly_cross_year`.
  Drives both non-parametric OOS-gated residual correction AND TS-RAG features for Direction 1.
- Direction 4 (Optimized): `Laya` Soft-Routing + Residual Prior Smoothing
  (`p_eff = (1 - beta_t) * p_prior + beta_t * p_laya`) eliminating cold-start argmax tax
  while preserving online RLCD continual evolution.
- Direction 5: Asymmetric Upper/Lower-Tail Active Conformal Calibration (`AsymmetricTailACI`),
  independently calibrating q10 and q90 on active hours for sharper CRPS & Winkler80.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from chrono_harness.business_layer import (
    BusinessProfileConfig,
    DEFAULT_FEATURE_TRANSFORMS,
    apply_declarative_feature_transforms,
    resolve_calendar_fn,
)
from chrono_harness.diagnostics_library import (
    PageHinkleyDriftDetector,
    ScenarioAdaptiveDiagnosticsSelector,
)
from chrono_harness.feature_library import (
    UniversalFeatureLibrary,
    ZeroFloorCausalFeatureSelector,
)
from chrono_harness.fook_ontology import (
    DEFAULT_SIMILARITY_DIMENSIONS,
    DomainOntologyConfig,
    FOOKOntologyKernel,
    _is_eu_holiday_or_bridge,
    apply_solar_night_zero,
    compute_night_zero_mask,
    detect_short_spikes_and_freeze,
)
from chrono_harness.laya_adapter import LayaDecisionAdapter, mask_and_renormalize_probs
from chrono_harness.phase3_compositional import EValueRiskEnvelope
from chrono_harness.sandbox_and_gate import _clip_non_neg, _day_of_year_and_wknd


# 4 physical diurnal regimes over 24 UTC hours
DIURNAL_REGIMES: List[np.ndarray] = [
    np.arange(0, 6, dtype=int),    # R0: Night / Off-peak
    np.arange(6, 11, dtype=int),   # R1: Morning ramp
    np.arange(11, 17, dtype=int),  # R2: Midday / Solar peak
    np.arange(17, 24, dtype=int),  # R3: Evening ramp / Peak
]

ALL_CANONICAL_DIMS: List[str] = [
    "intra_day_recent",
    "weekly_same_dow",
    "monthly_seasonal",
    "weather_analog_day",
    "yearly_cross_year",
]


def _dow_and_month(origin_dt64: np.datetime64) -> Tuple[int, int]:
    d = origin_dt64.astype("datetime64[D]")
    dow = int((d.astype(np.int64) + 3) % 7)  # 0=Mon..6=Sun
    s = str(d)
    month = int(s[5:7])
    return dow, month


# ---------------------------------------------------------------------------
# Direction 2: Horizon-Wise / Diurnal-Regime Adaptive Backbone Pool
# ---------------------------------------------------------------------------

class HorizonAwareBackbonePool:
    """Statistically-gated multi-TSFM pool with 4-regime diurnal horizon-wise weights.

    Strictly causal: updated only on matured days s = t - maturity_lag_days.
    Shrinks regime-specific weights toward global SafePool weights via empirical Bayes
    so cold-start variance is strictly bounded.
    """

    def __init__(
        self,
        model_names: List[str],
        mase_denom: float,
        decay: float = 0.96,
        min_days_global: int = 10,
        min_days_regime: int = 21,
        use_horizon_weights: bool = True,
    ) -> None:
        self.model_names = list(model_names)
        self.M = len(self.model_names)
        self.mase_denom = max(float(mase_denom), 1e-6)
        self.decay = decay
        self.min_days_global = min_days_global
        self.min_days_regime = min_days_regime
        self.use_horizon_weights = use_horizon_weights

        self.ewma_global = np.ones(self.M, dtype=np.float64) * self.mase_denom
        self.ewma_regime = np.ones((len(DIURNAL_REGIMES), self.M), dtype=np.float64) * self.mase_denom
        self.err_hist: Dict[str, List[float]] = {m: [] for m in self.model_names}
        self.n_matured: int = 0

        # Track OOS MAE of GlobalPool vs HorizonPool to gate horizon specialization
        self._oos_global_mae: List[float] = []
        self._oos_horizon_mae: List[float] = []
        self._hist_preds_global: Dict[int, np.ndarray] = {}
        self._hist_preds_horizon: Dict[int, np.ndarray] = {}

    def _admitted_mask(self) -> np.ndarray:
        """Primary two models always admitted; auxiliary models admitted if within +8% of best primary."""
        mask = np.zeros(self.M, dtype=bool)
        mask[0] = True
        if self.M >= 2:
            mask[1] = True
        if self.n_matured < self.min_days_global:
            return mask
        best_prim = min(self.ewma_global[0], self.ewma_global[1]) if self.M >= 2 else self.ewma_global[0]
        for i in range(2, self.M):
            if self.ewma_global[i] <= 1.08 * best_prim:
                mask[i] = True
        return mask

    def _weights_from_scores(self, scores: np.ndarray, mask: np.ndarray, power: float = 3.0) -> np.ndarray:
        w = np.zeros(self.M, dtype=np.float64)
        idx = np.where(mask)[0]
        sc = np.maximum(scores[idx], 1e-6)
        inv = (np.min(sc) / sc) ** power
        inv_sum = float(np.sum(inv))
        if inv_sum > 0.0:
            w[idx] = inv / inv_sum
        else:
            w[idx] = 1.0 / len(idx)
        return w

    def _anchor2_weights(self) -> Tuple[float, float]:
        if self.M < 2 or self.n_matured < self.min_days_global:
            return (0.5, 0.5) if self.M >= 2 else (1.0, 0.0)
        e0 = np.asarray(self.err_hist[self.model_names[0]][-45:], dtype=np.float64)
        e1 = np.asarray(self.err_hist[self.model_names[1]][-45:], dtype=np.float64)
        n = min(len(e0), len(e1))
        if n < 10:
            return 0.5, 0.5
        d = e0[-n:] - e1[-n:]
        mu = float(np.mean(d))
        sd = float(np.std(d)) / np.sqrt(n) + 1e-6
        t_stat = mu / sd
        # Smooth conservative tilt in [0.20, 0.80]
        if abs(t_stat) < 1.28:
            return 0.5, 0.5
        w0 = float(np.clip(0.5 - 0.12 * np.tanh(t_stat / 2.5) * 2.5, 0.20, 0.80))
        return w0, 1.0 - w0

    def combine(
        self,
        day_idx: int,
        bb_pts: List[np.ndarray],
        bb_qs: List[np.ndarray],
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Return candidate backbone blends: BB_SafeAnchor, BB_Global_Pool, BB_Horizon_Pool."""
        pts_arr = np.stack([p.astype(np.float64) for p in bb_pts], axis=0)  # (M, 24)
        qs_arr = np.stack([q.astype(np.float64) for q in bb_qs], axis=0)    # (M, 3, 24)

        # 1. BB_SafeAnchor (2-TSFM primary)
        if self.M >= 2:
            w0, w1 = self._anchor2_weights()
            anc_pt = (w0 * pts_arr[0] + w1 * pts_arr[1]).astype(np.float32)
            anc_q = (w0 * qs_arr[0] + w1 * qs_arr[1]).astype(np.float32)
        else:
            anc_pt = pts_arr[0].astype(np.float32)
            anc_q = qs_arr[0].astype(np.float32)

        # 2. BB_Global_Pool (scalar weights over admitted TSFMs)
        mask = self._admitted_mask()
        w_glob = self._weights_from_scores(self.ewma_global, mask, power=3.0)
        glob_pt = np.tensordot(w_glob, pts_arr, axes=([0], [0])).astype(np.float32)
        glob_q = np.tensordot(w_glob, qs_arr, axes=([0], [0])).astype(np.float32)

        # 3. BB_Horizon_Pool (Direction 2: 4-regime diurnal weights shrunk toward w_glob)
        if not self.use_horizon_weights or self.n_matured < self.min_days_regime:
            hor_pt = glob_pt.copy()
            hor_q = glob_q.copy()
        else:
            tau = float(self.n_matured) / float(self.n_matured + 28.0)
            # Also check trailing OOS MAE gain of HorizonPool vs GlobalPool
            if len(self._oos_horizon_mae) >= 14:
                mg = float(np.mean(self._oos_global_mae[-28:]))
                mh = float(np.mean(self._oos_horizon_mae[-28:]))
                if mh > mg * 1.002:
                    tau *= 0.25
            hor_pt_64 = np.zeros(24, dtype=np.float64)
            n_q = qs_arr.shape[1]
            hor_q_64 = np.zeros((n_q, 24), dtype=np.float64)
            for r_idx, hrs in enumerate(DIURNAL_REGIMES):
                w_r_raw = self._weights_from_scores(self.ewma_regime[r_idx], mask, power=3.5)
                w_r = (1.0 - tau) * w_glob + tau * w_r_raw
                w_r = w_r / max(float(np.sum(w_r)), 1e-8)
                hor_pt_64[hrs] = np.tensordot(w_r, pts_arr[:, hrs], axes=([0], [0]))
                hor_q_64[:, hrs] = np.tensordot(w_r, qs_arr[:, :, hrs], axes=([0], [0]))
            hor_pt = hor_pt_64.astype(np.float32)
            hor_q = hor_q_64.astype(np.float32)

        self._hist_preds_global[day_idx] = glob_pt.copy()
        self._hist_preds_horizon[day_idx] = hor_pt.copy()

        return {
            "BB_SafeAnchor": (anc_pt, anc_q),
            "BB_Global_Pool": (glob_pt, glob_q),
            "BB_Horizon_Pool": (hor_pt, hor_q),
        }

    def update(self, day_idx: int, bb_pts: List[np.ndarray], y_obs: np.ndarray) -> None:
        if not np.all(np.isfinite(y_obs)):
            return
        y64 = y_obs.astype(np.float64)
        for m_i, p in enumerate(bb_pts):
            abs_e = np.abs(y64 - p.astype(np.float64))
            mae_g = float(np.mean(abs_e))
            self.err_hist[self.model_names[m_i]].append(mae_g)
            if self.n_matured == 0:
                self.ewma_global[m_i] = mae_g
                for r_i, hrs in enumerate(DIURNAL_REGIMES):
                    self.ewma_regime[r_i, m_i] = float(np.mean(abs_e[hrs]))
            else:
                self.ewma_global[m_i] = self.decay * self.ewma_global[m_i] + (1.0 - self.decay) * mae_g
                for r_i, hrs in enumerate(DIURNAL_REGIMES):
                    mae_r = float(np.mean(abs_e[hrs]))
                    self.ewma_regime[r_i, m_i] = self.decay * self.ewma_regime[r_i, m_i] + (1.0 - self.decay) * mae_r

        if day_idx in self._hist_preds_global and day_idx in self._hist_preds_horizon:
            self._oos_global_mae.append(float(np.mean(np.abs(y64 - self._hist_preds_global[day_idx]))))
            self._oos_horizon_mae.append(float(np.mean(np.abs(y64 - self._hist_preds_horizon[day_idx]))))
        self.n_matured += 1


# ---------------------------------------------------------------------------
# Direction 3: Ontology-Configured Multi-Dimensional Similarity Retrieval
# ---------------------------------------------------------------------------

@dataclass
class _MemoryRecord:
    day_idx: int
    doy: int
    dow: int
    month: int
    is_wknd: bool
    is_hol: bool
    anc_24: np.ndarray
    y_24: np.ndarray
    res_24: np.ndarray
    wx_24xK: Optional[np.ndarray]  # raw weather channels for ontology weather_keys


class OntologyMultiScaleMemory:
    """Pillar-4 Scenario-Specific Multi-Dimensional Similarity Retrieval (TS-RAG).

    Activates only the similarity dimensions declared for `asset_category` in
    `DomainOntologyConfig.similarity_dimensions` (unless `uniform_all_dims=True` for ablation).
    Computes strictly causal per-dimension kernelized analog residuals & targets, and learns
    causal OOS MAE-optimal non-negative weights beta_d >= 0 over active dimensions.
    """

    def __init__(
        self,
        asset_category: str,
        ontology_config: DomainOntologyConfig,
        mase_denom: float,
        available_nwp_keys: List[str],
        uniform_all_dims: bool = False,
        enabled: bool = True,
        calendar_fn: Optional[Any] = None,
    ) -> None:
        self.asset_category = asset_category
        self.mase_denom = max(float(mase_denom), 1e-6)
        self.enabled = enabled
        self.calendar_fn = calendar_fn if calendar_fn is not None else resolve_calendar_fn(ontology_config.calendar_profile)

        spec = ontology_config.get_similarity_spec(asset_category)
        if uniform_all_dims:
            self.active_dims = list(ALL_CANONICAL_DIMS)
            self.weather_keys = list(available_nwp_keys)
            self.top_k = 7
        else:
            self.active_dims = [str(d) for d in spec.get("active_dims", ALL_CANONICAL_DIMS)]
            declared_wx = [str(k) for k in spec.get("weather_keys", [])]
            self.weather_keys = [k for k in declared_wx if k in available_nwp_keys]
            if not self.weather_keys and available_nwp_keys and "weather_analog_day" in self.active_dims:
                self.weather_keys = list(available_nwp_keys)
            self.top_k = int(spec.get("top_k", 7))

        # Disable weather_analog_day gracefully if dataset has no NWP covariates
        if not self.weather_keys and "weather_analog_day" in self.active_dims:
            self.active_dims = [d for d in self.active_dims if d != "weather_analog_day"]

        self.records: List[_MemoryRecord] = []
        self._wx_mean: Optional[np.ndarray] = None
        self._wx_m2: Optional[np.ndarray] = None
        self._wx_cnt: int = 0

        # Strictly causal OOS tracking per dimension for MAE-optimal fusion weights
        self._oos_dim_preds: Dict[int, Dict[str, np.ndarray]] = {}
        self._oos_history: List[Tuple[np.ndarray, Dict[str, np.ndarray]]] = []  # (actual_res_24, dim->pred_res_24)
        self.dim_weights: Dict[str, float] = {d: 0.0 for d in self.active_dims}
        self.total_hits: int = 0

    def _extract_wx(self, nwp_dict: Optional[Dict[str, np.ndarray]]) -> Optional[np.ndarray]:
        if not self.weather_keys or nwp_dict is None:
            return None
        cols = [nwp_dict[k].astype(np.float64) for k in self.weather_keys if k in nwp_dict]
        if not cols:
            return None
        return np.column_stack(cols)  # (24, K)

    def _update_wx_stats(self, wx_24xK: Optional[np.ndarray]) -> None:
        if wx_24xK is None:
            return
        if self._wx_mean is None:
            self._wx_mean = np.mean(wx_24xK, axis=0)
            self._wx_m2 = np.var(wx_24xK, axis=0) * 24.0
            self._wx_cnt = 24
        else:
            for row in wx_24xK:
                self._wx_cnt += 1
                d1 = row - self._wx_mean
                self._wx_mean += d1 / self._wx_cnt
                d2 = row - self._wx_mean
                self._wx_m2 += d1 * d2

    def _norm_wx(self, wx_24xK: np.ndarray) -> np.ndarray:
        if self._wx_mean is None or self._wx_cnt < 48:
            return np.zeros_like(wx_24xK)
        std = np.sqrt(np.maximum(self._wx_m2 / max(self._wx_cnt - 1, 1), 1e-6))
        return np.clip((wx_24xK - self._wx_mean[None, :]) / std[None, :], -4.0, 4.0)

    def _cosine_pos(self, a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-6 or nb < 1e-6:
            return 0.5
        return max(0.0, float(np.dot(a, b) / (na * nb)))

    def _query_single_dim(
        self,
        dim: str,
        day_idx: int,
        origin_dt64: np.datetime64,
        anc_24: np.ndarray,
        wx_24xK: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Return (analog_res_24, analog_tgt_24, confidence_0_1) for one similarity dimension."""
        zeros = np.zeros(24, dtype=np.float64)
        if not self.records:
            return zeros, anc_24.astype(np.float64), 0.0

        doy, is_wknd = _day_of_year_and_wknd(origin_dt64)
        dow, month = _dow_and_month(origin_dt64)
        is_hol = bool(self.calendar_fn(origin_dt64))
        a64 = anc_24.astype(np.float64)

        cand_weights: List[float] = []
        cand_recs: List[_MemoryRecord] = []

        if dim == "intra_day_recent":
            for r in self.records[-14:]:
                dt = day_idx - r.day_idx
                if 1 <= dt <= 16:
                    sim = 0.4 + 0.6 * self._cosine_pos(a64, r.anc_24)
                    w = float(np.exp(-dt / 5.0)) * sim
                    cand_weights.append(w)
                    cand_recs.append(r)

        elif dim == "weekly_same_dow":
            for r in self.records[-70:]:
                dt = day_idx - r.day_idx
                if dt < 5 or dt > 75:
                    continue
                if r.dow == dow and r.is_hol == is_hol:
                    w = float(np.exp(-dt / 24.0)) * (0.5 + 0.5 * self._cosine_pos(a64, r.anc_24))
                    cand_weights.append(w)
                    cand_recs.append(r)
                elif r.is_wknd == is_wknd and r.is_hol == is_hol:
                    w = 0.25 * float(np.exp(-dt / 24.0))
                    cand_weights.append(w)
                    cand_recs.append(r)

        elif dim == "monthly_seasonal":
            for r in self.records:
                dt = day_idx - r.day_idx
                if dt < 14:
                    continue
                d_circ = min(abs(doy - r.doy), 365 - abs(doy - r.doy))
                if d_circ <= 22:
                    w = float(np.exp(-0.5 * (d_circ / 11.0) ** 2)) * (0.5 + 0.5 * self._cosine_pos(a64, r.anc_24))
                    cand_weights.append(w)
                    cand_recs.append(r)

        elif dim == "weather_analog_day":
            if wx_24xK is None or self._wx_cnt < 48 or len(self.records) < 10:
                return zeros, a64, 0.0
            z_cur = self._norm_wx(wx_24xK)
            dists: List[Tuple[float, _MemoryRecord]] = []
            for r in self.records:
                if r.wx_24xK is None:
                    continue
                z_r = self._norm_wx(r.wx_24xK)
                dist = float(np.mean(np.abs(z_cur - z_r)))  # L1 trajectory distance over 24h x K
                dists.append((dist, r))
            if len(dists) < 5:
                return zeros, a64, 0.0
            dists.sort(key=lambda x: x[0])
            top = dists[: self.top_k]
            med_d = float(np.median([x[0] for x in dists])) + 1e-6
            for dist, r in top:
                w = float(np.exp(-dist / (0.65 * med_d)))
                cand_weights.append(w)
                cand_recs.append(r)

        elif dim == "yearly_cross_year":
            for r in self.records:
                dt = day_idx - r.day_idx
                if dt < 320:
                    continue
                d_circ = min(abs(doy - r.doy), 365 - abs(doy - r.doy))
                if d_circ <= 16:
                    hol_bonus = 1.5 if (r.is_hol == is_hol and is_hol) else (1.0 if r.is_wknd == is_wknd else 0.4)
                    w = float(np.exp(-0.5 * (d_circ / 8.0) ** 2)) * hol_bonus * (0.5 + 0.5 * self._cosine_pos(a64, r.anc_24))
                    cand_weights.append(w)
                    cand_recs.append(r)

        if not cand_recs:
            return zeros, a64, 0.0

        # Keep top_k strongest weights for sharp local analog
        if len(cand_recs) > self.top_k:
            order = np.argsort(cand_weights)[::-1][: self.top_k]
            cand_weights = [cand_weights[i] for i in order]
            cand_recs = [cand_recs[i] for i in order]

        w_arr = np.asarray(cand_weights, dtype=np.float64)
        w_sum = float(np.sum(w_arr))
        if w_sum <= 1e-8:
            return zeros, a64, 0.0
        w_norm = w_arr / w_sum

        res_hat = np.zeros(24, dtype=np.float64)
        tgt_hat = np.zeros(24, dtype=np.float64)
        for wi, rec in zip(w_norm, cand_recs):
            res_hat += wi * rec.res_24
            tgt_hat += wi * rec.y_24
        conf = float(np.clip(len(cand_recs) / float(self.top_k), 0.0, 1.0))
        return res_hat, tgt_hat, conf

    def query(
        self,
        day_idx: int,
        origin_dt64: np.datetime64,
        anc_24: np.ndarray,
        nwp_dict: Optional[Dict[str, np.ndarray]],
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """Query all ontology-active similarity dimensions.

        Returns:
            combined_res_24: OOS-weighted non-parametric multi-scale residual correction (24,)
            rag_feats_24xF: per-dimension TS-RAG feature matrix for Direction 1 (24, F)
            dim_res_map: dict of dim -> raw (24,) retrieved residual
        """
        if not self.enabled or not self.active_dims:
            return np.zeros(24, dtype=np.float64), np.zeros((24, 0), dtype=np.float64), {}

        wx = self._extract_wx(nwp_dict)
        dim_res_map: Dict[str, np.ndarray] = {}
        feat_cols: List[np.ndarray] = []
        combined = np.zeros(24, dtype=np.float64)

        for d in self.active_dims:
            r_hat, y_hat, conf = self._query_single_dim(d, day_idx, origin_dt64, anc_24, wx)
            dim_res_map[d] = r_hat
            beta_d = self.dim_weights.get(d, 0.0)
            combined += beta_d * r_hat
            # Inject normalized analog residual + analog level delta as TS-RAG features
            feat_cols.append(np.clip(r_hat / self.mase_denom, -4.0, 4.0))
            feat_cols.append(np.clip((y_hat - anc_24.astype(np.float64)) / self.mase_denom, -4.0, 4.0))
            feat_cols.append(np.full(24, conf, dtype=np.float64))

        self._oos_dim_preds[day_idx] = dim_res_map
        if float(np.max(np.abs(combined))) > 1e-6:
            self.total_hits += 1
        rag_feats = np.column_stack(feat_cols) if feat_cols else np.zeros((24, 0), dtype=np.float64)
        return combined, rag_feats, dim_res_map

    def _refit_dim_weights(self) -> None:
        """Coordinate-descent non-negative OOS MAE shrinkage weights beta_d in [0, 0.7]."""
        if len(self._oos_history) < 18 or not self.active_dims:
            self.dim_weights = {d: 0.0 for d in self.active_dims}
            return
        hist = self._oos_history[-60:]
        y_res = np.concatenate([h[0] for h in hist], axis=0)  # (N*24,)
        base_mae = float(np.mean(np.abs(y_res)))
        if base_mae <= 1e-8:
            self.dim_weights = {d: 0.0 for d in self.active_dims}
            return

        dim_vecs: Dict[str, np.ndarray] = {}
        for d in self.active_dims:
            dim_vecs[d] = np.concatenate([h[1].get(d, np.zeros(24)) for h in hist], axis=0)

        betas = {d: 0.0 for d in self.active_dims}
        cur_pred = np.zeros_like(y_res)
        grid = np.linspace(0.0, 0.65, 14)

        for _ in range(2):
            for d in self.active_dims:
                v = dim_vecs[d]
                if float(np.mean(np.abs(v))) < 1e-6:
                    betas[d] = 0.0
                    continue
                rem = cur_pred - betas[d] * v
                best_b = 0.0
                best_mae = float(np.mean(np.abs(y_res - rem)))
                for b in grid[1:]:
                    m = float(np.mean(np.abs(y_res - (rem + b * v))))
                    if m < best_mae - 1e-6:
                        best_mae = m
                        best_b = float(b)
                betas[d] = best_b
                cur_pred = rem + best_b * v

        # Require at least 0.3% OOS MAE improvement to activate non-zero shrinkage
        final_mae = float(np.mean(np.abs(y_res - cur_pred)))
        if final_mae <= base_mae * 0.997:
            self.dim_weights = betas
        else:
            self.dim_weights = {d: 0.0 for d in self.active_dims}

    def update(
        self,
        day_idx: int,
        origin_dt64: np.datetime64,
        anc_24: np.ndarray,
        y_obs: np.ndarray,
        nwp_dict: Optional[Dict[str, np.ndarray]],
        is_clean: bool = True,
    ) -> None:
        if not self.enabled or not is_clean or not np.all(np.isfinite(y_obs)):
            return
        doy, is_wknd = _day_of_year_and_wknd(origin_dt64)
        dow, month = _dow_and_month(origin_dt64)
        is_hol = bool(self.calendar_fn(origin_dt64))
        a64 = anc_24.astype(np.float64)
        y64 = y_obs.astype(np.float64)
        res = y64 - a64
        wx = self._extract_wx(nwp_dict)

        if day_idx in self._oos_dim_preds:
            self._oos_history.append((res.copy(), self._oos_dim_preds[day_idx]))
            if len(self._oos_history) % 7 == 0 or len(self._oos_history) == 18:
                self._refit_dim_weights()

        self._update_wx_stats(wx)
        self.records.append(
            _MemoryRecord(
                day_idx=day_idx,
                doy=doy,
                dow=dow,
                month=month,
                is_wknd=is_wknd,
                is_hol=is_hol,
                anc_24=a64,
                y_24=y64,
                res_24=res,
                wx_24xK=wx,
            )
        )


# ---------------------------------------------------------------------------
# Shared Physics-Guided NWP + Lag Feature Engineering (for Direction 1 & Standalone GBDT)
# ---------------------------------------------------------------------------

def build_physics_nwp_features(
    asset_category: str,
    origin_dt64: np.datetime64,
    context: np.ndarray,
    nwp_dict: Optional[Dict[str, np.ndarray]],
    nwp_keys: List[str],
    mase_denom: float,
    feature_transforms: Optional[List[Dict[str, Any]]] = None,
    calendar_fn: Optional[Any] = None,
) -> np.ndarray:
    """Build strictly causal (24, F) tabular features via Layer-2 declarative transforms (zero business hardcoding)."""
    doy, is_wknd = _day_of_year_and_wknd(origin_dt64)
    dow, _ = _dow_and_month(origin_dt64)
    cal_fn = calendar_fn if calendar_fn is not None else _is_eu_holiday_or_bridge
    is_hol = 1.0 if bool(cal_fn(origin_dt64)) else 0.0
    hours = np.arange(24, dtype=np.float64)

    sc = max(float(mase_denom), 1e-6)
    ctx = np.asarray(context, dtype=np.float64)
    tail24 = ctx[-24:] if len(ctx) >= 24 else ctx
    tail168 = ctx[-168:] if len(ctx) >= 168 else ctx
    lag_mean24 = float(np.mean(tail24)) / sc
    lag_std24 = float(np.std(tail24)) / sc
    lag_mean168 = float(np.mean(tail168)) / sc
    if len(ctx) >= 140:
        lag_7d_profile = ctx[-140:-116] / sc
    elif len(ctx) >= 24:
        lag_7d_profile = tail24 / sc
    else:
        lag_7d_profile = np.full(24, lag_mean24, dtype=np.float64)

    cols: List[np.ndarray] = [
        hours / 24.0,
        np.sin(2.0 * np.pi * hours / 24.0),
        np.cos(2.0 * np.pi * hours / 24.0),
        np.sin(4.0 * np.pi * hours / 24.0),
        np.cos(4.0 * np.pi * hours / 24.0),
        np.full(24, np.sin(2.0 * np.pi * dow / 7.0)),
        np.full(24, np.cos(2.0 * np.pi * dow / 7.0)),
        np.full(24, np.sin(2.0 * np.pi * doy / 365.25)),
        np.full(24, np.cos(2.0 * np.pi * doy / 365.25)),
        np.full(24, 1.0 if is_wknd else 0.0),
        np.full(24, is_hol),
        np.full(24, lag_mean24),
        np.full(24, lag_std24),
        np.full(24, lag_mean168),
        lag_7d_profile,
    ]

    if nwp_dict is not None and nwp_keys:
        for k in nwp_keys:
            if k in nwp_dict:
                cols.append(nwp_dict[k].astype(np.float64))

        # Execute declarative Layer-2 feature transform recipes (domain-agnostic interpreter)
        if feature_transforms is None:
            cat_key = "Load" if asset_category == "StressTest" else asset_category
            transforms = DEFAULT_FEATURE_TRANSFORMS.get(cat_key, [])
        else:
            transforms = feature_transforms
        cols.extend(apply_declarative_feature_transforms(nwp_dict, transforms, is_wknd=is_wknd))

    X = np.column_stack(cols).astype(np.float64)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# Direction 1 (Optimized): Ontology-Guided Online L1 Nonlinear Residual Expert
# ---------------------------------------------------------------------------

class OntologyGuidedResidualExpert:
    """Strictly causal online L1-HistGBDT residual expert with walk-forward OOS shrinkage gate.

    Features = TSFM meta-features (prediction, inter-backbone disagreement, quantile spread)
             + Physics-guided NWP + calendar + causal lag features
             + Direction 3 TS-RAG multi-scale analog retrieval features.

    Zero-Overfitting Guarantee:
    - Inactive during cold start (< min_matured_days).
    - Retrained every `retrain_every` days (or immediately on E-value drift alert) with
      exponential recency sample weights strictly on matured clean days <= t - L.
    - Shrinkage alpha_t in [0, 1] is chosen strictly on trailing held-out OOS predictions
      so if the expert fails to beat the frozen TSFM anchor OOS, alpha_t collapses to 0.0.
    """

    def __init__(
        self,
        asset_category: str,
        mase_denom: float,
        nwp_keys: List[str],
        min_matured_days: int = 21,
        retrain_every: int = 21,
        recency_half_life_days: float = 120.0,
        enabled: bool = True,
        feature_transforms: Optional[List[Dict[str, Any]]] = None,
        calendar_fn: Optional[Any] = None,
        use_auto_feature_selection: bool = False,
        max_selected_features: int = 16,
    ) -> None:
        self.asset_category = asset_category
        self.mase_denom = max(float(mase_denom), 1e-6)
        self.nwp_keys = list(nwp_keys)
        self.min_matured_days = min_matured_days
        self.retrain_every = retrain_every
        self.recency_half_life_days = recency_half_life_days
        self.enabled = enabled
        self.feature_transforms = feature_transforms
        self.calendar_fn = calendar_fn
        self.use_auto_feature_selection = bool(use_auto_feature_selection)
        self.selector = ZeroFloorCausalFeatureSelector(max_features=max_selected_features) if self.use_auto_feature_selection else None
        self.selected_indices: Optional[List[int]] = None
        self.selected_names: List[str] = []
        self.feature_names: List[str] = []
        self.feature_groups: List[str] = []
        self.feat_lib = (
            UniversalFeatureLibrary(
                mase_denom=self.mase_denom,
                exog_keys=self.nwp_keys,
                declarative_transforms=self.feature_transforms,
                calendar_fn=self.calendar_fn,
                enable_catch22=True,
                enable_auto_exog_nonlinear=True,
            )
            if self.use_auto_feature_selection
            else None
        )

        self.model: Optional[HistGradientBoostingRegressor] = None
        self.X_hist: List[np.ndarray] = []
        self.y_res_hist: List[np.ndarray] = []
        self.day_hist: List[int] = []
        self._last_fit_n: int = 0

        # Strictly causal OOS predictions made BEFORE each day matured
        self._oos_raw_preds: Dict[int, np.ndarray] = {}
        self._oos_val_pairs: List[Tuple[np.ndarray, np.ndarray]] = []  # (true_res_24, raw_pred_res_24)
        self.alpha: float = 0.0
        self.oos_gain_pct: float = 0.0
        self.fit_count: int = 0

    def build_features(
        self,
        origin_dt64: np.datetime64,
        context: np.ndarray,
        base_pt: np.ndarray,
        base_q: np.ndarray,
        bb_pts: List[np.ndarray],
        nwp_dict: Optional[Dict[str, np.ndarray]],
        rag_feats: np.ndarray,
        day_idx: int = 0,
    ) -> np.ndarray:
        if self.use_auto_feature_selection and self.feat_lib is not None:
            X, names, groups = self.feat_lib.build_day_candidates(
                day_idx=day_idx,
                origin_dt64=origin_dt64,
                context=context,
                base_pt=base_pt,
                base_q=base_q,
                bb_pts=bb_pts,
                exog_dict=nwp_dict,
                rag_feats=rag_feats,
            )
            self.feature_names = names
            self.feature_groups = groups
            return X

        sc = self.mase_denom
        p64 = base_pt.astype(np.float64)
        bb_stack = np.stack([b.astype(np.float64) for b in bb_pts], axis=0)
        bb_std = np.std(bb_stack, axis=0) / sc
        bb_diff = (bb_stack[0] - bb_stack[1]) / sc if len(bb_pts) >= 2 else np.zeros(24)
        q_spread = (base_q[-1].astype(np.float64) - base_q[0].astype(np.float64)) / sc
        # Intra-day forecast ramp (delta of base forecast)
        p_ramp = np.diff(p64, prepend=p64[0]) / sc

        tsfm_meta = np.column_stack([
            p64 / sc,
            bb_std,
            bb_diff,
            q_spread,
            p_ramp,
        ])
        phys_feats = build_physics_nwp_features(
            self.asset_category,
            origin_dt64,
            context,
            nwp_dict,
            self.nwp_keys,
            sc,
            feature_transforms=self.feature_transforms,
            calendar_fn=self.calendar_fn,
        )
        if rag_feats.shape[1] > 0:
            X = np.hstack([tsfm_meta, phys_feats, rag_feats])
        else:
            X = np.hstack([tsfm_meta, phys_feats])
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def _fit_model(self) -> None:
        n_days = len(self.X_hist)
        if n_days < self.min_matured_days:
            return
        X_all = np.vstack(self.X_hist)
        y_all = np.concatenate(self.y_res_hist)

        # Zero-Floor Causal Feature Selection (min_features = 0, max_features = 16)
        if self.use_auto_feature_selection and self.selector is not None:
            rep = self.selector.fit_select(X_all, y_all, self.feature_names, self.feature_groups)
            self.selected_indices = list(rep.selected_indices)
            self.selected_names = list(rep.selected_names)
            if len(self.selected_indices) == 0:
                # Zero useful features passed FDR + mRMR + OOS gate -> skip fitting (do not force noise!)
                self.model = None
                self.alpha = 0.0
                self._last_fit_n = n_days
                return
            X_fit = X_all[:, self.selected_indices]
        else:
            X_fit = X_all

        days_arr = np.repeat(np.asarray(self.day_hist, dtype=np.float64), 24)
        max_d = float(days_arr[-1])
        # Exponential recency weights (half-life ~120d)
        lam = np.log(2.0) / max(self.recency_half_life_days, 14.0)
        sw = np.exp(-lam * (max_d - days_arr))

        # Adaptive regularization: shallower trees & larger leaf size when sample count is small
        max_depth = 3 if n_days < 90 else 4
        min_leaf = 32 if n_days < 90 else 28
        max_iter = 40 if n_days < 90 else 50

        reg = HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.08,
            max_iter=max_iter,
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            l2_regularization=5.0,
            max_bins=64,
            early_stopping=False,
            random_state=42,
        )
        reg.fit(X_fit, y_all, sample_weight=sw)
        self.model = reg
        self._last_fit_n = n_days
        self.fit_count += 1

    def _update_oos_alpha(self) -> None:
        if len(self._oos_val_pairs) < 14:
            self.alpha = 0.0
            self.oos_gain_pct = 0.0
            return
        recent = self._oos_val_pairs[-35:]
        y_true = np.concatenate([p[0] for p in recent], axis=0)
        y_hat = np.concatenate([p[1] for p in recent], axis=0)
        base_mae = float(np.mean(np.abs(y_true)))
        if base_mae <= 1e-8:
            self.alpha = 0.0
            self.oos_gain_pct = 0.0
            return

        best_a = 0.0
        best_mae = base_mae
        for a in np.linspace(0.0, 1.0, 21):
            m = float(np.mean(np.abs(y_true - a * y_hat)))
            if m < best_mae - 1e-6:
                best_mae = m
                best_a = float(a)
        gain_pct = (base_mae - best_mae) / base_mae * 100.0
        # Require at least +0.4% trailing OOS gain to keep alpha > 0
        if gain_pct >= 0.4:
            self.alpha = best_a
            self.oos_gain_pct = gain_pct
        else:
            self.alpha = 0.0
            self.oos_gain_pct = gain_pct

    def predict(self, day_idx: int, X_24xF: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (shrunk_res_24, raw_res_24)."""
        zeros = np.zeros(24, dtype=np.float64)
        if not self.enabled or self.model is None:
            return zeros, zeros
        if self.use_auto_feature_selection and self.selected_indices is not None:
            if len(self.selected_indices) == 0:
                return zeros, zeros
            X_in = X_24xF[:, self.selected_indices]
        else:
            X_in = X_24xF
        raw = self.model.predict(X_in).astype(np.float64)
        clip_lim = 2.5 * self.mase_denom
        raw = np.clip(raw, -clip_lim, clip_lim)
        self._oos_raw_preds[day_idx] = raw.copy()
        return self.alpha * raw, raw

    def update(
        self,
        day_idx: int,
        X_24xF: np.ndarray,
        base_pt: np.ndarray,
        y_obs: np.ndarray,
        is_clean: bool = True,
        force_retrain: bool = False,
    ) -> None:
        if not self.enabled or not is_clean or not np.all(np.isfinite(y_obs)):
            return
        res = y_obs.astype(np.float64) - base_pt.astype(np.float64)
        if day_idx in self._oos_raw_preds:
            self._oos_val_pairs.append((res.copy(), self._oos_raw_preds[day_idx]))
            self._update_oos_alpha()

        self.X_hist.append(X_24xF.astype(np.float64))
        self.y_res_hist.append(res)
        self.day_hist.append(day_idx)

        n_days = len(self.X_hist)
        need_fit = (
            n_days >= self.min_matured_days
            and (
                self.model is None
                or (n_days - self._last_fit_n) >= self.retrain_every
                or (force_retrain and (n_days - self._last_fit_n) >= 3)
            )
        )
        if need_fit:
            self._fit_model()


# ---------------------------------------------------------------------------
# Direction 5: Asymmetric Upper/Lower-Tail Active Conformal Calibration
# ---------------------------------------------------------------------------

class AsymmetricTailACI:
    """Asymmetric active-hour conformal calibrator tracking q10 and q90 tails independently."""

    def __init__(
        self,
        mase_denom: float,
        target_alpha: float = 0.20,
        gamma: float = 0.12,
        asymmetric: bool = True,
    ) -> None:
        self.mase_denom = max(float(mase_denom), 1e-6)
        self.alpha_half = float(target_alpha) / 2.0
        self.gamma = float(gamma)
        self.asymmetric = asymmetric

        self.pad_lo: float = 0.0
        self.pad_hi: float = 0.0
        self.pad_sym: float = 0.0
        self._running_scale: float = self.mase_denom

    def calibrate(
        self,
        pt: np.ndarray,
        q_raw: np.ndarray,
        non_negative: bool,
        night_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        q = q_raw.astype(np.float64).copy()
        pt64 = pt.astype(np.float64)
        n_q = q.shape[0]
        mid_idx = n_q // 2
        q[mid_idx] = pt64
        if self.asymmetric:
            q[0] = np.minimum(q[0] - self.pad_lo, pt64)
            q[-1] = np.maximum(q[-1] + self.pad_hi, pt64)
        else:
            q[0] = np.minimum(q[0] - self.pad_sym, pt64)
            q[-1] = np.maximum(q[-1] + self.pad_sym, pt64)
        # Preserve interior quantile ordering without inflating interior quantiles
        if n_q > 3:
            for j in range(1, mid_idx):
                q[j] = np.clip(q[j], q[0], pt64)
            for j in range(mid_idx + 1, n_q - 1):
                q[j] = np.clip(q[j], pt64, q[-1])
        q = np.maximum.accumulate(q, axis=0)
        q = _clip_non_neg(q, non_negative)
        _, q = apply_solar_night_zero(pt64, q, night_mask)
        return q.astype(np.float32)

    def update(self, y_obs: np.ndarray, q_cal: np.ndarray, night_mask: Optional[np.ndarray] = None) -> None:
        if not np.all(np.isfinite(y_obs)):
            return
        y64 = y_obs.astype(np.float64)
        active = np.abs(y64) > 1e-3
        if night_mask is not None:
            active &= ~night_mask
        if not np.any(active):
            return
        y_a = y64[active]
        lo_a = q_cal[0].astype(np.float64)[active]
        hi_a = q_cal[-1].astype(np.float64)[active]
        mid_a = q_cal[q_cal.shape[0] // 2].astype(np.float64)[active]

        # Strictly causal running active error scale (handles winter->summer solar amplitude growth!)
        day_err = float(np.mean(np.abs(y_a - mid_a)))
        self._running_scale = 0.90 * self._running_scale + 0.10 * max(day_err, self.mase_denom)
        step_scale = max(self.mase_denom, self._running_scale)

        err_lo = float(np.mean(y_a < lo_a))
        err_hi = float(np.mean(y_a > hi_a))

        if self.asymmetric:
            self.pad_lo = float(np.clip(self.pad_lo + self.gamma * (err_lo - self.alpha_half) * step_scale, -2.5 * step_scale, 4.0 * step_scale))
            self.pad_hi = float(np.clip(self.pad_hi + self.gamma * (err_hi - self.alpha_half) * step_scale, -2.5 * step_scale, 4.0 * step_scale))
        else:
            err_tot = float(np.mean((y_a < lo_a) | (y_a > hi_a)))
            self.pad_sym = float(np.clip(self.pad_sym + self.gamma * (err_tot - 2.0 * self.alpha_half) * step_scale, -2.5 * step_scale, 4.0 * step_scale))


# ---------------------------------------------------------------------------
# Apples-to-Apples Strong Baseline: Standalone Online L1-GBDT (Same NWP Inputs)
# ---------------------------------------------------------------------------

def run_standalone_gbdt_baseline(
    ds: Any,
    asset_category: str,
    ontology_config: DomainOntologyConfig,
    future_nwp_dicts: Optional[List[Dict[str, np.ndarray]]] = None,
    nwp_keys: Optional[List[str]] = None,
    min_matured_days: int = 14,
    retrain_every: int = 21,
    business_profile: Optional[BusinessProfileConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Standalone online L1-HistGBDT trained directly on y with IDENTICAL exogenous + declarative features + delay."""
    profile = business_profile if business_profile is not None else BusinessProfileConfig.from_ontology(ontology_config)
    cal_fn = profile.get_calendar_fn()
    transforms = profile.get_feature_transforms(asset_category)
    zg_channels = profile.get_zero_gate_channels(asset_category)
    zg_thresh = profile.zero_gate_threshold

    N = len(ds.origins)
    H = ds.targets.shape[1]
    lag = ds.maturity_lag_days
    nkeys = list(nwp_keys) if nwp_keys is not None else []
    phys_key = "Load" if asset_category == "StressTest" else asset_category
    physics = dict(ontology_config.asset_physics.get(phys_key, {"non_negative": ds.non_negative, "night_zero": False}))

    preds_pt = np.zeros((N, H), dtype=np.float32)
    preds_q = np.zeros((N, 9, H), dtype=np.float32)
    cal = AsymmetricTailACI(mase_denom=ds.mase_denom, asymmetric=True)
    # Standard 9-quantile z-offsets (q10..q90) scaled by empirical residual scale
    q_z = np.array([-1.2816, -0.8416, -0.5244, -0.2533, 0.0, 0.2533, 0.5244, 0.8416, 1.2816], dtype=np.float64)

    X_cache: Dict[int, np.ndarray] = {}
    X_hist: List[np.ndarray] = []
    y_hist: List[np.ndarray] = []
    d_hist: List[int] = []
    model: Optional[HistGradientBoostingRegressor] = None
    last_fit_n = 0
    night_cache: Dict[int, np.ndarray] = {}

    for t in range(N):
        # 1. Strictly causal maturation at s = t - lag
        s = t - lag
        if s >= 0 and np.all(np.isfinite(ds.observed_targets[s])) and s in X_cache:
            cal.update(ds.observed_targets[s], preds_q[s], night_mask=night_cache.get(s))
            X_hist.append(X_cache[s])
            y_hist.append(ds.observed_targets[s].astype(np.float64))
            d_hist.append(s)
            n_m = len(X_hist)
            if n_m >= min_matured_days and (model is None or (n_m - last_fit_n) >= retrain_every):
                X_all = np.vstack(X_hist)
                y_all = np.concatenate(y_hist)
                days_arr = np.repeat(np.asarray(d_hist, dtype=np.float64), H)
                sw = np.exp(-(np.log(2.0) / 120.0) * (float(days_arr[-1]) - days_arr))
                reg = HistGradientBoostingRegressor(
                    loss="absolute_error",
                    learning_rate=0.08,
                    max_iter=50 if n_m >= 60 else 35,
                    max_depth=4 if n_m >= 60 else 3,
                    min_samples_leaf=24,
                    l2_regularization=3.0,
                    max_bins=64,
                    early_stopping=False,
                    random_state=42,
                )
                reg.fit(X_all, y_all, sample_weight=sw)
                model = reg
                last_fit_n = n_m

        # 2. Predict day t
        nwp_t = future_nwp_dicts[t] if future_nwp_dicts is not None else None
        X_t = build_physics_nwp_features(
            asset_category,
            ds.origins[t],
            ds.contexts[t],
            nwp_t,
            nkeys,
            ds.mase_denom,
            feature_transforms=transforms,
            calendar_fn=cal_fn,
        )
        X_cache[t] = X_t

        night_mask = compute_night_zero_mask(ds.contexts[t], physics)
        if bool(physics.get("night_zero", False)) and nwp_t is not None and zg_channels:
            for zg_k in zg_channels:
                if zg_k in nwp_t:
                    night_mask = night_mask | (nwp_t[zg_k] <= zg_thresh)
                    break
        night_cache[t] = night_mask

        if model is not None:
            pt = model.predict(X_t).astype(np.float64)
        else:
            # Cold-start fallback: strictly causal seasonal naive
            pt = ds.seasonal_naive[t].astype(np.float64) if np.all(np.isfinite(ds.seasonal_naive[t])) else np.full(H, float(np.mean(ds.contexts[t][-24:])))

        pt = _clip_non_neg(pt, ds.non_negative)
        pt, _ = apply_solar_night_zero(pt, None, night_mask)
        q_raw = pt[None, :] + (0.65 * ds.mase_denom) * q_z[:, None]
        q_cal = cal.calibrate(pt, q_raw, ds.non_negative, night_mask=night_mask)

        preds_pt[t] = pt.astype(np.float32)
        preds_q[t] = q_cal

    return preds_pt, preds_q


# ---------------------------------------------------------------------------
# Phase 4 Full Compositional Operational Harness (Directions 1–5 Unified)
# ---------------------------------------------------------------------------

def run_phase4_hybrid_loop(
    ds: Any,
    asset_category: str,
    bb_preds_map: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ontology_config: DomainOntologyConfig,
    future_nwp_dicts: Optional[List[Dict[str, np.ndarray]]] = None,
    nwp_keys: Optional[List[str]] = None,
    neighbor_contexts_map: Optional[Dict[str, List[np.ndarray]]] = None,
    neighbor_z_map: Optional[Dict[str, np.ndarray]] = None,
    clean_preds_map: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    # Ablation switches
    enable_d1_residual_expert: bool = True,
    enable_d2_horizon_weights: bool = True,
    enable_d3_multiscale_memory: bool = True,
    d3_uniform_all_dims: bool = False,
    enable_d5_asymmetric_aci: bool = True,
    # Direction 4: Laya Soft-Routing + Residual Prior
    use_laya: bool = False,
    laya_adapter: Optional[LayaDecisionAdapter] = None,
    enable_laya_rlcd: bool = True,
    enable_d4_soft_routing: bool = True,
    # Layer 2: Declarative Business Profile (optional wrapper over ontology_config)
    business_profile: Optional[BusinessProfileConfig] = None,
    # Layer 1 Universal Feature Library (min=0) & Scenario-Adaptive Diagnostics
    use_auto_feature_selection: bool = False,
    max_selected_features: int = 16,
    use_adaptive_diagnostics: bool = False,
) -> Dict[str, Any]:
    """Run full Phase 4 domain-agnostic ChronoHarness loop compiled from Layer-2 BusinessProfileConfig."""
    profile = business_profile if business_profile is not None else BusinessProfileConfig.from_ontology(ontology_config)
    ont_cfg = profile.ontology
    cal_fn = profile.get_calendar_fn()
    transforms = profile.get_feature_transforms(asset_category)
    zg_channels = profile.get_zero_gate_channels(asset_category)
    zg_thresh = profile.zero_gate_threshold

    N = len(ds.origins)
    H = ds.targets.shape[1]
    lag = ds.maturity_lag_days
    model_names = list(bb_preds_map.keys())
    nkeys = list(nwp_keys) if nwp_keys is not None else []

    fook = FOOKOntologyKernel(
        asset_name=ds.name,
        asset_category=asset_category,
        ontology_config=ont_cfg,
        calendar_fn=cal_fn,
    )
    pool = HorizonAwareBackbonePool(
        model_names=model_names,
        mase_denom=ds.mase_denom,
        use_horizon_weights=enable_d2_horizon_weights,
    )
    memory = OntologyMultiScaleMemory(
        asset_category=asset_category,
        ontology_config=ont_cfg,
        mase_denom=ds.mase_denom,
        available_nwp_keys=nkeys,
        uniform_all_dims=d3_uniform_all_dims,
        enabled=enable_d3_multiscale_memory,
        calendar_fn=cal_fn,
    )
    expert = OntologyGuidedResidualExpert(
        asset_category=asset_category,
        mase_denom=ds.mase_denom,
        nwp_keys=nkeys,
        enabled=enable_d1_residual_expert,
        feature_transforms=transforms,
        calendar_fn=cal_fn,
        use_auto_feature_selection=use_auto_feature_selection,
        max_selected_features=max_selected_features,
    )
    diag_selector = ScenarioAdaptiveDiagnosticsSelector() if use_adaptive_diagnostics else None
    ph_drift = PageHinkleyDriftDetector() if use_adaptive_diagnostics else None
    matured_clean_ctxs: List[np.ndarray] = []
    matured_nb_ctxs: List[List[np.ndarray]] = []
    evalue = EValueRiskEnvelope(alpha=0.05, eta=1.5, enabled=True)
    calibrator = AsymmetricTailACI(
        mase_denom=ds.mase_denom,
        asymmetric=enable_d5_asymmetric_aci,
    )

    if use_laya and laya_adapter is not None:
        laya_adapter.reset_for_dataset(seed=42)

    n_q = int(bb_preds_map[model_names[0]][1].shape[1])
    preds_pt = np.zeros((N, H), dtype=np.float32)
    preds_q = np.zeros((N, n_q, H), dtype=np.float32)

    bb_mode_names = ["BB_SafeAnchor", "BB_Horizon_Pool", "BB_Global_Pool"]
    prior_probs = np.array([0.20, 0.65, 0.15], dtype=np.float64)

    # Caches for strictly causal maturation at s = t - lag
    bb_pt_cache: Dict[int, np.ndarray] = {}
    bb_cands_cache: Dict[int, Dict[str, np.ndarray]] = {}
    X_exp_cache: Dict[int, np.ndarray] = {}
    night_cache: Dict[int, np.ndarray] = {}
    spike_cache: Dict[int, bool] = {}
    train_shield_cache: Dict[int, bool] = {}
    laya_state_cache: Dict[int, Dict[str, Any]] = {}
    anc_mae_cache: Dict[int, np.ndarray] = {}
    recent_mature_res: List[np.ndarray] = []
    recent_ref_maes: List[float] = []
    recent_active_maes: List[float] = []

    laya_updates = 0
    spike_days = 0
    evalue_triggers = 0
    alpha_exp_hist: List[float] = []

    for t in range(N):
        # --------------------------------------------------------------
        # 1. Strictly Causal Maturation for Day s = t - lag
        # --------------------------------------------------------------
        s = t - lag
        drift_alert = False
        if s >= 0 and np.all(np.isfinite(ds.observed_targets[s])):
            y_s = ds.observed_targets[s]
            is_clean_s = not (spike_cache.get(s, False) or train_shield_cache.get(s, False))
            bb_pts_s = [bb_preds_map[m][0][s] for m in model_names]
            pool.update(s, bb_pts_s, y_s)

            # E-value drift check comparing deployed vs SafeAnchor
            if s in anc_mae_cache:
                anc_err = float(np.mean(np.abs(y_s - anc_mae_cache[s])))
                dep_err = float(np.mean(np.abs(y_s - preds_pt[s])))
                recent_ref_maes.append(anc_err)
                recent_active_maes.append(dep_err)
                if len(recent_ref_maes) > 30:
                    recent_ref_maes.pop(0)
                    recent_active_maes.pop(0)
                if evalue.update(dep_err, anc_err, ds.mase_denom):
                    drift_alert = True
                    evalue_triggers += 1
                if ph_drift is not None and ph_drift.update(dep_err / max(ds.mase_denom, 1e-6)):
                    drift_alert = True

            if diag_selector is not None and is_clean_s:
                matured_clean_ctxs.append(ds.contexts[s])
                nbs_s = [neighbor_contexts_map[nb][s] for nb in fook.neighbors if neighbor_contexts_map and nb in neighbor_contexts_map]
                matured_nb_ctxs.append(nbs_s)
                if len(matured_clean_ctxs) in (30, 90, 180, 360):
                    diag_selector.select_for_scenario(matured_clean_ctxs, fook.physics, ds.mase_denom, matured_nb_ctxs)

            if s in bb_pt_cache:
                nwp_s = future_nwp_dicts[s] if future_nwp_dicts is not None else None
                memory.update(s, ds.origins[s], bb_pt_cache[s], y_s, nwp_s, is_clean=is_clean_s)
                if s in X_exp_cache:
                    expert.update(
                        s,
                        X_exp_cache[s],
                        bb_pt_cache[s],
                        y_s,
                        is_clean=is_clean_s,
                        force_retrain=drift_alert,
                    )
                recent_mature_res.append(y_s.astype(np.float64) - preds_pt[s].astype(np.float64))
                if len(recent_mature_res) > 30:
                    recent_mature_res.pop(0)

            calibrator.update(y_s, preds_q[s], night_mask=night_cache.get(s))

            # Direction 4: Online Laya RLCD update using exact counterfactual MAEs (<= t - lag)
            if use_laya and laya_adapter is not None and s in laya_state_cache and s in bb_cands_cache and is_clean_s:
                cf_maes_s = {
                    name: float(np.mean(np.abs(y_s - bb_cands_cache[s][name])))
                    for name in bb_mode_names
                }
                loss_val = laya_adapter.archive_and_maybe_update(
                    laya_state=laya_state_cache[s],
                    legal_actions=bb_mode_names,
                    cf_maes=cf_maes_s,
                    mase_denom=ds.mase_denom,
                    evolving=enable_laya_rlcd,
                )
                if loss_val is not None:
                    laya_updates = int(laya_adapter.update_count)

        # --------------------------------------------------------------
        # 2. Stage 1 (Op_In): FOOK Ontology Probes & Telemetry Sanitization
        # --------------------------------------------------------------
        ctx_t = ds.contexts[t]
        nwp_t = future_nwp_dicts[t] if future_nwp_dicts is not None else None
        nb_ctxs = [neighbor_contexts_map[nb][t] for nb in fook.neighbors if neighbor_contexts_map and nb in neighbor_contexts_map]
        nb_zs = [float(neighbor_z_map[nb][t]) for nb in fook.neighbors if neighbor_z_map and nb in neighbor_z_map]

        bb_today_dict = {m: bb_preds_map[m][0][t] for m in model_names}
        probe = fook.run_four_layer_probes(
            day_idx=t,
            origin_dt64=ds.origins[t],
            context=ctx_t,
            mase_denom=ds.mase_denom,
            recent_mature_res=recent_mature_res,
            recent_ref_maes=recent_ref_maes,
            recent_active_maes=recent_active_maes,
            backbone_preds_today=bb_today_dict,
            neighbor_recent_zscores=nb_zs,
            has_multiyear_match=(len(memory.records) >= 320),
            neighbor_contexts=nb_ctxs,
        )
        if diag_selector is not None:
            is_anom, triage_action, _ = diag_selector.run_active(ctx_t, fook.physics, ds.mase_denom, neighbor_contexts=nb_ctxs)
            # Graded triage: ONLY hard sensor faults trigger rollback + residual zeroing!
            # Statistical outliers (PyOD) only shield training (preserving inference residual gains!)
            is_spike = bool(is_anom and triage_action == "Causal_Impute_Reinfer")
            is_train_shield = bool(is_anom and triage_action == "Shield_Training_Only")
        else:
            short_idx, freeze_flag = detect_short_spikes_and_freeze(ctx_t, fook.physics, ds.mase_denom, nb_ctxs)
            is_spike = bool(probe.spike_detected or len(short_idx) > 0 or freeze_flag)
            is_train_shield = False
        spike_cache[t] = is_spike
        train_shield_cache[t] = is_train_shield
        if is_spike:
            spike_days += 1

        # Zero-gate mask (strictly driven by Layer-2 physics + zero_gate_channels)
        night_mask = compute_night_zero_mask(ctx_t, fook.physics)
        if bool(fook.physics.get("night_zero", False)) and nwp_t is not None and zg_channels:
            for zg_k in zg_channels:
                if zg_k in nwp_t:
                    night_mask = night_mask | (nwp_t[zg_k] <= zg_thresh)
                    break
        night_cache[t] = night_mask

        # --------------------------------------------------------------
        # 3. Stage 2 (Op_BB): Horizon-Aware Multi-Backbone Pool (+ Laya Soft Routing)
        # --------------------------------------------------------------
        bb_pts_t: List[np.ndarray] = []
        bb_qs_t: List[np.ndarray] = []
        for m in model_names:
            if is_spike and clean_preds_map is not None and m in clean_preds_map:
                cm = clean_preds_map[m]
                if isinstance(cm, dict) and t in cm:
                    bb_pts_t.append(cm[t][0])
                    bb_qs_t.append(cm[t][1])
                elif not isinstance(cm, dict):
                    bb_pts_t.append(cm[0][t])
                    bb_qs_t.append(cm[1][t])
                else:
                    bb_pts_t.append(bb_preds_map[m][0][t])
                    bb_qs_t.append(bb_preds_map[m][1][t])
            else:
                bb_pts_t.append(bb_preds_map[m][0][t])
                bb_qs_t.append(bb_preds_map[m][1][t])

        bb_cands = pool.combine(t, bb_pts_t, bb_qs_t)
        anc_pt_t = bb_cands["BB_SafeAnchor"][0]
        anc_mae_cache[t] = anc_pt_t.copy()
        bb_cands_cache[t] = {name: bb_cands[name][0].copy() for name in bb_mode_names}

        if is_spike:
            # Under confirmed telemetry spike, lock to SafeAnchor on cleaned predictions
            bb_pt = bb_cands["BB_SafeAnchor"][0].copy()
            bb_q = bb_cands["BB_SafeAnchor"][1].copy()
        elif use_laya and laya_adapter is not None:
            laya_state_t = {
                "asset": ds.name,
                "category": asset_category,
                "day_idx": int(t),
                "phenomenon": probe.phenomenon,
                "active_memory_dims": len(memory.active_dims),
                "expert_alpha": round(float(expert.alpha), 3),
                "e_value": round(float(evalue.e_value), 3),
                "matured_days": int(pool.n_matured),
            }
            laya_state_cache[t] = laya_state_t
            _, _, probs_dict, _ = laya_adapter.predict_online(laya_state_t, bb_mode_names)
            p_laya = np.array([float(probs_dict.get(m, 1.0 / 3.0)) for m in bb_mode_names], dtype=np.float64)
            p_laya = p_laya / max(float(np.sum(p_laya)), 1e-8)

            if enable_d4_soft_routing:
                # Direction 4: Residual Prior Smoothing + Continuous Soft Probability Blending
                beta_t = min(0.60, float(laya_updates) / 15.0)
                p_eff = (1.0 - beta_t) * prior_probs + beta_t * p_laya
                p_eff = p_eff / max(float(np.sum(p_eff)), 1e-8)
                bb_pt = sum(float(p_eff[i]) * bb_cands[bb_mode_names[i]][0] for i in range(3)).astype(np.float32)
                bb_q = sum(float(p_eff[i]) * bb_cands[bb_mode_names[i]][1] for i in range(3)).astype(np.float32)
            else:
                pick = bb_mode_names[int(np.argmax(p_laya))]
                bb_pt = bb_cands[pick][0].copy()
                bb_q = bb_cands[pick][1].copy()
        else:
            # Deterministic OOS-gated Phase 4 backbone
            bb_pt = bb_cands["BB_Horizon_Pool"][0].copy()
            bb_q = bb_cands["BB_Horizon_Pool"][1].copy()

        bb_pt_cache[t] = bb_pt.copy()

        # --------------------------------------------------------------
        # 4. Stage 3 (Op_Post): Direction 3 Multi-Scale TS-RAG + Direction 1 L1 Residual Expert
        # --------------------------------------------------------------
        mem_res, rag_feats, _ = memory.query(t, ds.origins[t], bb_pt, nwp_t)
        X_exp = expert.build_features(ds.origins[t], ctx_t, bb_pt, bb_q, bb_pts_t, nwp_t, rag_feats, day_idx=t)
        X_exp_cache[t] = X_exp

        exp_res, _ = expert.predict(t, X_exp)
        alpha_exp_hist.append(float(expert.alpha))

        # Safety envelope: dampen post-hoc residual if spike active or E-value breached
        if is_spike:
            total_res = np.zeros(H, dtype=np.float64)
        else:
            env_damp = 1.0 if evalue.is_safe_to_compose() else 0.35
            # Avoid double counting: when nonlinear expert is active (which already ingests rag_feats),
            # smoothly damp standalone linear memory contribution by (1 - 0.5 * expert.alpha)
            mem_scale = max(0.25, 1.0 - 0.5 * expert.alpha)
            total_res = env_damp * (exp_res + mem_scale * mem_res)

        pt_final = bb_pt.astype(np.float64) + total_res
        q_shifted = bb_q.astype(np.float64) + total_res[None, :]

        # --------------------------------------------------------------
        # 5. Stage 4 (Op_Cal): Physics Projection + Direction 5 Asymmetric TailACI
        # --------------------------------------------------------------
        pt_final = _clip_non_neg(pt_final, ds.non_negative)
        pt_final, q_shifted = apply_solar_night_zero(pt_final, q_shifted, night_mask)
        q_cal = calibrator.calibrate(pt_final, q_shifted, ds.non_negative, night_mask=night_mask)

        preds_pt[t] = pt_final.astype(np.float32)
        preds_q[t] = q_cal

    return {
        "pred_pt": preds_pt,
        "pred_q": preds_q,
        "active_dims": list(memory.active_dims),
        "dim_weights": dict(memory.dim_weights),
        "memory_hits": int(memory.total_hits),
        "expert_fits": int(expert.fit_count),
        "expert_mean_alpha": float(np.mean(alpha_exp_hist)) if alpha_exp_hist else 0.0,
        "expert_final_alpha": float(expert.alpha),
        "spike_days": int(spike_days),
        "evalue_triggers": int(evalue_triggers),
        "laya_updates": int(laya_updates),
        "selected_features_count": len(expert.selected_names) if use_auto_feature_selection else -1,
        "selected_features": list(expert.selected_names),
        "active_detectors": list(diag_selector.active_detectors) if diag_selector is not None else ["Probe1_BlockStep", "Probe1_ShortSpike_Freeze"],
    }


# ---------------------------------------------------------------------------
# Layer 1 Public Entry Point: Immutable Domain-Agnostic ChronoHarnessEngine
# ---------------------------------------------------------------------------

class ChronoHarnessEngine:
    """Layer 1: Immutable Domain-Agnostic TSFM Operational Harness.

    Never requires code modification when onboarding a new business domain.
    Compiles any Layer-2 `BusinessProfileConfig` (JSON/YAML) into the 4-stage
    governed operational pipeline (Op_In + Op_BB + Op_Post + Op_Cal).
    """

    def __init__(
        self,
        business_profile: BusinessProfileConfig,
        laya_adapter: Optional[LayaDecisionAdapter] = None,
        use_laya: bool = False,
        enable_laya_rlcd: bool = True,
    ) -> None:
        self.business_profile = business_profile
        self.laya_adapter = laya_adapter
        self.use_laya = use_laya
        self.enable_laya_rlcd = enable_laya_rlcd

    def run(
        self,
        ds: Any,
        business_category: str,
        bb_preds_map: Dict[str, Tuple[np.ndarray, np.ndarray]],
        exogenous_dicts: Optional[List[Dict[str, np.ndarray]]] = None,
        exogenous_keys: Optional[List[str]] = None,
        neighbor_contexts_map: Optional[Dict[str, List[np.ndarray]]] = None,
        neighbor_z_map: Optional[Dict[str, np.ndarray]] = None,
        clean_preds_map: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
        **ablation_kwargs: Any,
    ) -> Dict[str, Any]:
        return run_phase4_hybrid_loop(
            ds=ds,
            asset_category=business_category,
            bb_preds_map=bb_preds_map,
            ontology_config=self.business_profile.ontology,
            future_nwp_dicts=exogenous_dicts,
            nwp_keys=exogenous_keys,
            neighbor_contexts_map=neighbor_contexts_map,
            neighbor_z_map=neighbor_z_map,
            clean_preds_map=clean_preds_map,
            use_laya=self.use_laya,
            laya_adapter=self.laya_adapter,
            enable_laya_rlcd=self.enable_laya_rlcd,
            business_profile=self.business_profile,
            **ablation_kwargs,
        )
