"""IEEE TII Step 1 Benchmark Expansion: Tier 1 (Stat/ML) + Tier 3 (Zero-Shot TSFMs) + Tier 4 (Existing TSFM Harnesses).

Strictly enforces identical causal inputs, 27h observation delay (`last_vis = origin - 28h`),
7d cold start, and zero future leakage across all 26 public benchmarks (6 Business Domains),
and merges results with `results/phase5_chronos2_26ds_eval.csv`.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import argparse
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import Ridge

from chrono_harness.tsfm_forward_selector import CALENDAR_KEYS
from tsfm_eval.data_loader import EnergyDataset, build_datasets, build_deterministic_covariates, load_protocol
from tsfm_eval.hf_energy_loader import HF_CATEGORY_MAP, build_expanded_phase5_hf_datasets
from tsfm_eval.metrics import CATEGORY_MAP
from tsfm_eval.metrics import _eval_metrics, _extract_future_nwp_dicts
from scripts.run_main_harness import BUSINESS_DOMAIN_MAP, OPSD_SELECTED
from tsfm_eval.tsfm_runner import (
    TARGET_QUANTILES,
    run_chronos2_all,
    run_chronos_bolt_all,
    run_covariate_tsfms_all,
    run_sundial_all,
    run_timesfm25_all,
    run_timesfm30_all,
)


def _clip_non_neg(arr: np.ndarray, non_negative: bool) -> np.ndarray:
    return np.maximum(arr, 0.0) if non_negative else arr


def _residuals_to_quantiles(
    pt: np.ndarray,
    hist_res: List[np.ndarray],
    scale: float,
    non_negative: bool,
) -> np.ndarray:
    """Convert point forecast + matured empirical residuals into 9-quantile tensor (9, H)."""
    h_len = len(pt)
    if len(hist_res) >= 5:
        mat = np.stack(hist_res[-90:], axis=0)  # (M, H)
        qs = np.quantile(mat, TARGET_QUANTILES, axis=0) + pt[None, :]
    else:
        z = np.array([-1.2816, -0.8416, -0.5244, -0.2533, 0.0, 0.2533, 0.5244, 0.8416, 1.2816], dtype=np.float32)
        qs = pt[None, :] + (z[:, None] * (0.25 * max(scale, 1e-4)))
    qs = np.sort(qs, axis=0).astype(np.float32)
    return _clip_non_neg(qs, non_negative)


def _seasonal_naive_day(ctx: np.ndarray, horizon: int = 24, delay_hours: int = 27) -> np.ndarray:
    """Strictly causal SeasonalNaive: most recent causally visible same-hour-of-day value."""
    n_c = len(ctx)
    out = np.zeros(horizon, dtype=np.float32)
    for h in range(horizon):
        delta = delay_hours + 1 + h
        k = int(math.ceil(delta / 24.0))
        idx = (n_c - 1) + (delta - 24 * k)
        idx = max(0, min(n_c - 1, idx))
        out[h] = float(ctx[idx])
    return out


def run_seasonal_naive(
    ds: EnergyDataset,
    horizon: int = 24,
    delay_hours: int = 27,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tier 1 baseline: SeasonalNaive with matured empirical residual quantiles."""
    n_days = len(ds.origins)
    pts = np.zeros((n_days, horizon), dtype=np.float32)
    qs = np.zeros((n_days, len(TARGET_QUANTILES), horizon), dtype=np.float32)
    hist_res: List[np.ndarray] = []
    scale = max(float(ds.mase_denom), 1e-4)

    lag = int(ds.maturity_lag_days)
    for t in range(n_days):
        m_idx = t - lag
        if m_idx >= 0 and ds.valid_mask[m_idx] and np.all(np.isfinite(ds.observed_targets[m_idx])):
            hist_res.append(ds.observed_targets[m_idx] - pts[m_idx])
        pt = _clip_non_neg(_seasonal_naive_day(ds.contexts[t], horizon=horizon, delay_hours=delay_hours), ds.non_negative)
        pts[t] = pt
        qs[t] = _residuals_to_quantiles(pt, hist_res, scale=scale, non_negative=ds.non_negative)
    return pts, qs


def _build_ridge_day_features(
    ctx: np.ndarray,
    cov_day: Optional[Dict[str, np.ndarray]],
    cov_keys: List[str],
    horizon: int = 24,
    delay_hours: int = 27,
) -> np.ndarray:
    """Build per-hour feature matrix (H, F) from causal target lags + future covariates."""
    n_c = len(ctx)
    sn = _seasonal_naive_day(ctx, horizon=horizon, delay_hours=delay_hours)
    lag2 = np.zeros(horizon, dtype=np.float32)
    lag7 = np.zeros(horizon, dtype=np.float32)
    for h in range(horizon):
        delta = delay_hours + 1 + h
        k1 = int(math.ceil(delta / 24.0))
        idx2 = max(0, min(n_c - 1, (n_c - 1) + (delta - 24 * (k1 + 1))))
        idx7 = max(0, min(n_c - 1, (n_c - 1) + (delta - 24 * (k1 + 6))))
        lag2[h] = float(ctx[idx2])
        lag7[h] = float(ctx[idx7])
    ctx_mean = float(np.mean(ctx[-min(n_c, 168):]))
    ctx_std = max(float(np.std(ctx[-min(n_c, 168):])), 1e-4)
    cols = [
        (sn - ctx_mean) / ctx_std,
        (lag2 - ctx_mean) / ctx_std,
        (lag7 - ctx_mean) / ctx_std,
        np.sin(2.0 * np.pi * np.arange(horizon, dtype=np.float32) / 24.0),
        np.cos(2.0 * np.pi * np.arange(horizon, dtype=np.float32) / 24.0),
    ]
    if cov_day is not None:
        for k in cov_keys:
            v = cov_day[k][-horizon:].astype(np.float32)
            cols.append(v)
    return np.stack(cols, axis=1).astype(np.float32)


def run_ridge_lag_cov(
    ds: EnergyDataset,
    cov_list: List[Dict[str, np.ndarray]],
    has_exog: bool,
    horizon: int = 24,
    delay_hours: int = 27,
    cold_start_days: int = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tier 1 baseline: Online expanding-window causal Ridge regression on lags + covariates."""
    n_days = len(ds.origins)
    pts = np.zeros((n_days, horizon), dtype=np.float32)
    qs = np.zeros((n_days, len(TARGET_QUANTILES), horizon), dtype=np.float32)
    cov_keys = sorted([k for k in cov_list[0].keys() if k not in CALENDAR_KEYS]) if has_exog else []

    day_feats = [
        _build_ridge_day_features(ds.contexts[t], cov_list[t], cov_keys, horizon=horizon, delay_hours=delay_hours)
        for t in range(n_days)
    ]
    x_buf: List[np.ndarray] = []
    y_buf: List[np.ndarray] = []
    hist_res: List[np.ndarray] = []
    model: Optional[Ridge] = None
    feat_mu: Optional[np.ndarray] = None
    feat_sd: Optional[np.ndarray] = None
    scale = max(float(ds.mase_denom), 1e-4)

    lag = int(ds.maturity_lag_days)
    for t in range(n_days):
        m_idx = t - lag
        if m_idx >= 0 and ds.valid_mask[m_idx] and np.all(np.isfinite(ds.observed_targets[m_idx])):
            ym = ds.observed_targets[m_idx].astype(np.float32)
            x_buf.append(day_feats[m_idx])
            y_buf.append(ym)
            hist_res.append(ym - pts[m_idx])

        if len(x_buf) >= cold_start_days and (t % 7 == 0 or model is None):
            x_all = np.concatenate(x_buf[-180:], axis=0)
            y_all = np.concatenate(y_buf[-180:], axis=0)
            feat_mu = np.mean(x_all, axis=0, keepdims=True)
            feat_sd = np.maximum(np.std(x_all, axis=0, keepdims=True), 1e-4)
            x_norm = np.clip((x_all - feat_mu) / feat_sd, -8.0, 8.0)
            model = Ridge(alpha=10.0)
            model.fit(x_norm, y_all)

        if model is not None and feat_mu is not None and feat_sd is not None:
            xt = np.clip((day_feats[t] - feat_mu) / feat_sd, -8.0, 8.0)
            pt = model.predict(xt).astype(np.float32)
        else:
            pt = _seasonal_naive_day(ds.contexts[t], horizon=horizon, delay_hours=delay_hours)

        pt = _clip_non_neg(pt, ds.non_negative)
        pts[t] = pt
        qs[t] = _residuals_to_quantiles(pt, hist_res, scale=scale, non_negative=ds.non_negative)
    return pts, qs


def run_c2_additive_aci(
    ds: EnergyDataset,
    base_pt: np.ndarray,
    base_q: np.ndarray,
    alpha: float = 0.20,
    gamma: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tier 4 baseline: Standard Gibbs & Candes (2021) online additive Adaptive Conformal Inference."""
    n_days, _, horizon = base_q.shape
    pts = base_pt.copy().astype(np.float32)
    qs = base_q.copy().astype(np.float32)
    eta = 0.0
    scale = max(float(ds.mase_denom), 1e-4)
    cap = 2.0 * scale

    lag = int(ds.maturity_lag_days)
    for t in range(n_days):
        m_idx = t - lag
        if m_idx >= 0 and ds.valid_mask[m_idx] and np.all(np.isfinite(ds.observed_targets[m_idx])):
            ym = ds.observed_targets[m_idx]
            lo_m = qs[m_idx, 0, :]
            hi_m = qs[m_idx, -1, :]
            active = np.abs(ym) > 1e-3
            if np.any(active):
                miss = float(np.mean((ym[active] < lo_m[active]) | (ym[active] > hi_m[active])))
                eta = float(np.clip(eta + gamma * scale * (miss - alpha), -cap, cap))

        q_adj = base_q[t].copy()
        q_adj[0] = q_adj[0] - eta
        q_adj[-1] = q_adj[-1] + eta
        q_adj = np.sort(q_adj, axis=0)
        qs[t] = _clip_non_neg(q_adj, ds.non_negative)
    return pts, qs


def run_c2_agaci(
    ds: EnergyDataset,
    base_pt: np.ndarray,
    base_q: np.ndarray,
    alpha: float = 0.20,
    gammas: Tuple[float, ...] = (0.005, 0.01, 0.025, 0.05, 0.10),
) -> Tuple[np.ndarray, np.ndarray]:
    """Tier 4 baseline: AgACI (Zaffran et al., ICML 2022) — Online Aggregation of ACI experts.

    Runs K parallel additive ACI experts across step sizes `gammas` and aggregates their interval
    offsets online via Bernstein Online Aggregation (BOA) over matured pinball loss.
    """
    n_days, _, horizon = base_q.shape
    pts = base_pt.copy().astype(np.float32)
    qs = base_q.copy().astype(np.float32)
    scale = max(float(ds.mase_denom), 1e-4)
    cap = 2.0 * scale
    K = len(gammas)
    etas = np.zeros(K, dtype=np.float64)
    eta_hist = np.zeros((n_days, K), dtype=np.float64)
    # BOA state
    cum_reg = np.zeros(K, dtype=np.float64)
    cum_reg_sq = np.zeros(K, dtype=np.float64)
    weights = np.full(K, 1.0 / K, dtype=np.float64)

    lag = int(ds.maturity_lag_days)
    for t in range(n_days):
        m_idx = t - lag
        if m_idx >= 0 and ds.valid_mask[m_idx] and np.all(np.isfinite(ds.observed_targets[m_idx])):
            ym = ds.observed_targets[m_idx].astype(np.float64)
            active = np.abs(ym) > 1e-3
            if np.any(active):
                ya = ym[active]
                lo0 = base_q[m_idx, 0, active].astype(np.float64)
                hi0 = base_q[m_idx, -1, active].astype(np.float64)
                # Nonconformity margin required to cover active hours
                req = np.maximum(lo0 - ya, ya - hi0)  # positive means base interval missed
                # Pinball loss of each expert's offset eta_k at quantile (1 - alpha)
                eta_m = eta_hist[m_idx]  # (K,)
                losses = np.zeros(K, dtype=np.float64)
                for k_i in range(K):
                    diff = req - eta_m[k_i]
                    pb = np.where(diff >= 0.0, (1.0 - alpha) * diff, -alpha * diff)
                    losses[k_i] = float(np.mean(pb)) / scale
                mix_loss = float(np.dot(weights, losses))
                inst_reg = np.clip(mix_loss - losses, -2.0, 2.0)
                cum_reg += inst_reg
                cum_reg_sq += inst_reg * inst_reg
                lr_boa = 1.0 / np.sqrt(1.0 + cum_reg_sq)
                log_w = lr_boa * cum_reg - 0.5 * (lr_boa ** 2) * cum_reg_sq
                log_w = log_w - np.max(log_w)
                w_new = np.exp(np.clip(log_w, -30.0, 0.0))
                w_sum = float(np.sum(w_new))
                weights = w_new / w_sum if w_sum > 1e-12 else np.full(K, 1.0 / K)

                # Update each ACI expert independently
                for k_i, g_k in enumerate(gammas):
                    lo_k = lo0 - eta_m[k_i]
                    hi_k = hi0 + eta_m[k_i]
                    miss_k = float(np.mean((ya < lo_k) | (ya > hi_k)))
                    etas[k_i] = float(np.clip(etas[k_i] + g_k * scale * (miss_k - alpha), -cap, cap))

        eta_hist[t] = etas
        eta_mix = float(np.dot(weights, etas))
        q_adj = base_q[t].copy().astype(np.float64)
        q_adj[0] = q_adj[0] - eta_mix
        q_adj[-1] = q_adj[-1] + eta_mix
        q_adj = np.sort(q_adj, axis=0)
        qs[t] = _clip_non_neg(q_adj, ds.non_negative).astype(np.float32)
    return pts, qs


def run_c2_elf_online_linear(
    ds: EnergyDataset,
    base_pt: np.ndarray,
    base_q: np.ndarray,
    horizon: int = 24,
    cold_start_days: int = 14,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tier 4 baseline: ELF-style Frozen TSFM + Online Frequency-Domain Linear Forecaster (Lee et al., 2025).

    Extracts causal low-frequency rFFT features from the visible context window, trains an online
    Ridge multi-output linear forecaster strictly on matured `observed_targets` (lag L_mat), and
    combines it with frozen Chronos-2 via causal exponential-weights online ensembling.
    """
    n_days = len(ds.origins)
    pts = base_pt.copy().astype(np.float32)
    qs = base_q.copy().astype(np.float32)
    scale = max(float(ds.mase_denom), 1e-4)

    def _fft_ctx_feat(ctx: np.ndarray) -> np.ndarray:
        c = np.asarray(ctx, dtype=np.float64)
        c = np.where(np.isfinite(c), c, np.nanmedian(c) if np.any(np.isfinite(c)) else 0.0)
        win = c[-168:] if len(c) >= 168 else np.pad(c, (168 - len(c), 0), mode="edge")
        mu = float(np.mean(win))
        sd = max(float(np.std(win)), 1e-4)
        wn = np.clip((win - mu) / sd, -6.0, 6.0)
        spec = np.fft.rfft(wn)  # length 85
        # Retain DC + first 20 harmonics (captures weekly, diurnal, and sub-diurnal frequencies)
        k_keep = 21
        feat = np.concatenate([
            np.real(spec[:k_keep]) / 168.0,
            np.imag(spec[1:k_keep]) / 168.0,
            wn[-24:],
            np.array([mu / scale, sd / scale], dtype=np.float64),
        ])
        return feat.astype(np.float32)

    day_feats = [_fft_ctx_feat(ds.contexts[t]) for t in range(n_days)]
    lin_preds = base_pt.copy().astype(np.float32)
    x_buf: List[np.ndarray] = []
    y_buf: List[np.ndarray] = []
    model: Optional[Ridge] = None
    f_mu: Optional[np.ndarray] = None
    f_sd: Optional[np.ndarray] = None
    # Online Hedge weight between [Chronos2_Base, FreqLinear_Expert]
    log_w = np.array([0.0, -1.0], dtype=np.float64)

    lag = int(ds.maturity_lag_days)
    for t in range(n_days):
        m_idx = t - lag
        if m_idx >= 0 and ds.valid_mask[m_idx] and np.all(np.isfinite(ds.observed_targets[m_idx])):
            ym = ds.observed_targets[m_idx].astype(np.float32)
            x_buf.append(day_feats[m_idx])
            y_buf.append(ym)
            if model is not None:
                l_base = float(np.mean(np.abs(ym - base_pt[m_idx]))) / scale
                l_lin = float(np.mean(np.abs(ym - lin_preds[m_idx]))) / scale
                eta_h = 0.15
                log_w[0] -= eta_h * min(l_base, 3.0)
                log_w[1] -= eta_h * min(l_lin, 3.0)
                log_w -= np.max(log_w)

        if len(x_buf) >= cold_start_days and (t % 7 == 0 or model is None):
            X_tr = np.stack(x_buf[-180:], axis=0)
            Y_tr = np.stack(y_buf[-180:], axis=0)
            f_mu = np.mean(X_tr, axis=0, keepdims=True)
            f_sd = np.maximum(np.std(X_tr, axis=0, keepdims=True), 1e-4)
            Xn = np.clip((X_tr - f_mu) / f_sd, -6.0, 6.0)
            model = Ridge(alpha=50.0)
            model.fit(Xn, Y_tr)

        if model is not None and f_mu is not None and f_sd is not None:
            xt = np.clip((day_feats[t][None, :] - f_mu) / f_sd, -6.0, 6.0)
            lp = _clip_non_neg(model.predict(xt)[0].astype(np.float32), ds.non_negative)
            lin_preds[t] = lp
            w = np.exp(np.clip(log_w, -20.0, 0.0))
            w = w / np.sum(w)
            pt_t = _clip_non_neg((w[0] * base_pt[t] + w[1] * lp).astype(np.float32), ds.non_negative)
            pts[t] = pt_t
            q_t = np.sort(base_q[t] + (pt_t - base_pt[t])[None, :], axis=0)
            qs[t] = _clip_non_neg(q_t, ds.non_negative)

    return pts, qs


def run_c2_filter_sel_residual(
    ds: EnergyDataset,
    base_pt: np.ndarray,
    base_q: np.ndarray,
    cov_list: List[Dict[str, np.ndarray]],
    has_exog: bool,
    horizon: int = 24,
    cold_start_days: int = 7,
    top_k: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tier 4 baseline: Classical Spearman top-K filter + online Ridge residual correction on Chronos-2."""
    n_days = len(ds.origins)
    pts = base_pt.copy().astype(np.float32)
    qs = base_q.copy().astype(np.float32)
    if not has_exog:
        return pts, qs

    all_keys = sorted([k for k in cov_list[0].keys() if k not in CALENDAR_KEYS])
    if not all_keys:
        return pts, qs

    res_hist: List[np.ndarray] = []
    cov_hist: List[np.ndarray] = []
    selected_idx: List[int] = list(range(min(top_k, len(all_keys))))
    model: Optional[Ridge] = None
    mu: Optional[np.ndarray] = None
    sd: Optional[np.ndarray] = None
    scale = max(float(ds.mase_denom), 1e-4)

    lag = int(ds.maturity_lag_days)
    for t in range(n_days):
        m_idx = t - lag
        if m_idx >= 0 and ds.valid_mask[m_idx] and np.all(np.isfinite(ds.observed_targets[m_idx])):
            res_hist.append((ds.observed_targets[m_idx] - base_pt[m_idx]).astype(np.float32))
            cov_m = np.stack([cov_list[m_idx][k][-horizon:].astype(np.float32) for k in all_keys], axis=1)
            cov_hist.append(cov_m)

        if len(res_hist) >= cold_start_days and (t % 14 == 0 or model is None):
            r_all = np.concatenate(res_hist[-120:], axis=0)
            c_all = np.concatenate(cov_hist[-120:], axis=0)
            scores = []
            for j in range(c_all.shape[1]):
                if np.std(c_all[:, j]) < 1e-6:
                    scores.append(0.0)
                else:
                    rho, _ = spearmanr(c_all[:, j], r_all)
                    scores.append(abs(float(rho)) if np.isfinite(rho) else 0.0)
            selected_idx = list(np.argsort(scores)[::-1][: min(top_k, len(all_keys))])
            x_sub = c_all[:, selected_idx]
            mu = np.mean(x_sub, axis=0, keepdims=True)
            sd = np.maximum(np.std(x_sub, axis=0, keepdims=True), 1e-4)
            x_norm = np.clip((x_sub - mu) / sd, -6.0, 6.0)
            model = Ridge(alpha=25.0)
            model.fit(x_norm, r_all)

        if model is not None and mu is not None and sd is not None:
            cov_t = np.stack([cov_list[t][all_keys[j]][-horizon:].astype(np.float32) for j in selected_idx], axis=1)
            xt = np.clip((cov_t - mu) / sd, -6.0, 6.0)
            delta = np.clip(model.predict(xt).astype(np.float32), -0.5 * scale, 0.5 * scale)
            pt_t = _clip_non_neg(base_pt[t] + delta, ds.non_negative)
            pts[t] = pt_t
            q_t = np.sort(base_q[t] + (pt_t - base_pt[t])[None, :], axis=0)
            qs[t] = _clip_non_neg(q_t, ds.non_negative)

    return pts, qs


def run_c2_delta_adapter(
    ds: EnergyDataset,
    base_pt: np.ndarray,
    base_q: np.ndarray,
    cov_list: List[Dict[str, np.ndarray]],
    has_exog: bool,
    horizon: int = 24,
    alpha: float = 0.20,
    cold_start_days: int = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tier 4 baseline: Causal δ-Adapter (ICLR 2026, arXiv:2601.20280).

    Combines bounded horizon-aware residual correction (Ridge over Chronos-2 base forecast +
    normalized covariates, clipped to ±0.25*scale) with Robbins-Monro conformal quantile calibration.
    """
    n_days = len(ds.origins)
    pts = base_pt.copy().astype(np.float32)
    qs = base_q.copy().astype(np.float32)
    cov_keys = sorted([k for k in cov_list[0].keys() if k not in CALENDAR_KEYS]) if has_exog else []
    scale = max(float(ds.mase_denom), 1e-4)
    delta_cap = 0.25 * scale

    res_hist: List[np.ndarray] = []
    feat_hist: List[np.ndarray] = []
    model: Optional[Ridge] = None
    mu: Optional[np.ndarray] = None
    sd: Optional[np.ndarray] = None
    q_offset = 0.0

    def _day_feat(t_idx: int) -> np.ndarray:
        cols = [
            base_pt[t_idx].astype(np.float32),
            (base_q[t_idx, -1, :] - base_q[t_idx, 0, :]).astype(np.float32),
            np.arange(horizon, dtype=np.float32) / float(max(horizon - 1, 1)),
        ]
        if cov_keys:
            for k in cov_keys:
                cols.append(cov_list[t_idx][k][-horizon:].astype(np.float32))
        return np.stack(cols, axis=1).astype(np.float32)

    lag = int(ds.maturity_lag_days)
    for t in range(n_days):
        m_idx = t - lag
        if m_idx >= 0 and ds.valid_mask[m_idx] and np.all(np.isfinite(ds.observed_targets[m_idx])):
            ym = ds.observed_targets[m_idx]
            res_hist.append((ym - base_pt[m_idx]).astype(np.float32))
            feat_hist.append(_day_feat(m_idx))
            active = np.abs(ym) > 1e-3
            if np.any(active):
                miss = float(np.mean((ym[active] < qs[m_idx, 0, active]) | (ym[active] > qs[m_idx, -1, active])))
                step = 0.05 * scale
                q_offset = float(np.clip(q_offset + step * (miss - alpha), -1.5 * scale, 1.5 * scale))

        if len(res_hist) >= cold_start_days and (t % 7 == 0 or model is None):
            r_all = np.concatenate(res_hist[-120:], axis=0)
            f_all = np.concatenate(feat_hist[-120:], axis=0)
            mu = np.mean(f_all, axis=0, keepdims=True)
            sd = np.maximum(np.std(f_all, axis=0, keepdims=True), 1e-4)
            f_norm = np.clip((f_all - mu) / sd, -6.0, 6.0)
            model = Ridge(alpha=50.0)
            model.fit(f_norm, r_all)

        if model is not None and mu is not None and sd is not None:
            ft = np.clip((_day_feat(t) - mu) / sd, -6.0, 6.0)
            delta = np.clip(model.predict(ft).astype(np.float32), -delta_cap, delta_cap)
        else:
            delta = np.zeros(horizon, dtype=np.float32)

        pt_t = _clip_non_neg(base_pt[t] + delta, ds.non_negative)
        pts[t] = pt_t
        q_t = base_q[t] + (pt_t - base_pt[t])[None, :]
        q_t[0] = q_t[0] - q_offset
        q_t[-1] = q_t[-1] + q_offset
        q_t = np.sort(q_t, axis=0)
        qs[t] = _clip_non_neg(q_t, ds.non_negative)

    return pts, qs


def _load_c2_base_map(
    all_specs: List[Tuple[str, str, EnergyDataset, List[Dict[str, np.ndarray]], bool]],
    cache_p1: Path,
    cache_p3: Path,
    cache_p5: Path,
    horizon: int,
    delay_h: int,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    opsd_ds = {k: ds for k, _, ds, _, _ in all_specs if k in OPSD_SELECTED}
    c2_opsd_uni = run_chronos2_all(opsd_ds, cache_dir=cache_p1, batch_size=64, horizon=horizon, delay_hours=delay_h) if opsd_ds else {}

    hf_all = {k: ds for k, _, ds, _, _ in all_specs if k not in OPSD_SELECTED}
    base12_hf = {k: hf_all[k] for k in list(hf_all.keys())[:12] if (cache_p3 / f"chronos2_{k}_cov_nwp.npz").exists()}
    c2_hf12_nwp: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    if base12_hf:
        for k in base12_hf:
            d = np.load(cache_p3 / f"chronos2_{k}_cov_nwp.npz")
            c2_hf12_nwp[k] = (d["point"], d["quantiles"], float(d["infer_sec"]))

    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for ds_name, _, ds, _, _ in all_specs:
        if ds_name in c2_hf12_nwp:
            out[ds_name] = (c2_hf12_nwp[ds_name][0], c2_hf12_nwp[ds_name][1])
        elif ds_name in c2_opsd_uni:
            out[ds_name] = (c2_opsd_uni[ds_name][0], c2_opsd_uni[ds_name][1])
        else:
            p_base = cache_p5 / f"c2_base_{ds_name}.npz"
            if not p_base.exists():
                raise FileNotFoundError(f"Missing Phase 5 Chronos-2 base cache: {p_base}")
            d = np.load(p_base)
            out[ds_name] = (d["point"], d["quantiles"])
    return out


def _run_chronos_bolt_offline_safe(
    datasets: Dict[str, EnergyDataset],
    cache_dir: Path,
    horizon: int = 24,
    delay_hours: int = 27,
    batch_size: int = 64,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """Offline-safe Chronos-Bolt-Base runner using local cache without popping HF_HUB_OFFLINE."""
    import torch
    from chronos import ChronosBoltPipeline

    cache_dir.mkdir(parents=True, exist_ok=True)
    total_h = delay_hours + horizon
    results: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    todo = []
    for name in datasets:
        cpath = cache_dir / f"chronosbolt_{name}.npz"
        if cpath.exists():
            d = np.load(cpath)
            results[name] = (d["point"], d["quantiles"], float(d["infer_sec"]))
        else:
            todo.append(name)
    if not todo:
        print(f"[Chronos-Bolt] All {len(datasets)} datasets loaded from cache.", flush=True)
        return results

    os.environ["HF_HUB_OFFLINE"] = "1"
    offline_only = os.environ.get("HF_HUB_OFFLINE") == "1"
    pipe = ChronosBoltPipeline.from_pretrained(
        "amazon/chronos-bolt-base", device_map="cuda", dtype=torch.bfloat16, local_files_only=offline_only
    )
    for name in todo:
        ds = datasets[name]
        N = len(ds.contexts)
        pts = np.zeros((N, horizon), dtype=np.float32)
        qs = np.zeros((N, len(TARGET_QUANTILES), horizon), dtype=np.float32)
        t0 = time.time()
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            batch_inputs = [torch.tensor(ds.contexts[i], dtype=torch.float32) for i in range(start, end)]
            with torch.no_grad():
                preds = pipe.predict(batch_inputs, prediction_length=total_h)
            arr = preds[:, :, -horizon:].detach().cpu().float().numpy().astype(np.float32)
            qs[start:end] = arr
            pts[start:end] = arr[:, 4, :]
        infer_sec = time.time() - t0
        pts = _clip_non_neg(pts, ds.non_negative)
        qs = _clip_non_neg(qs, ds.non_negative)
        np.savez_compressed(cache_dir / f"chronosbolt_{name}.npz", point=pts, quantiles=qs, infer_sec=np.array(infer_sec))
        results[name] = (pts, qs, infer_sec)
        print(f"  [Chronos-Bolt] {name:24s}: N={N}, time={infer_sec:.2f}s", flush=True)
    del pipe
    torch.cuda.empty_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="IEEE TII Step 1: Tier 1 + Tier 3 TSFMs + Tier 4 Existing Harnesses.")
    parser.add_argument("--fast-6", action="store_true", help="Run smoke test on 6 representative datasets")
    args = parser.parse_args()

    t0_all = time.time()
    exp_dir = Path(__file__).resolve().parent.parent
    res_dir = exp_dir / "results"
    cache_p1 = res_dir / "cache"
    cache_p3 = res_dir / "cache_phase3"
    cache_p5 = res_dir / "cache_phase5"
    cache_tii = res_dir / "cache_tii_tsfms"
    cache_tii.mkdir(parents=True, exist_ok=True)

    proto = load_protocol(exp_dir / "protocol.json")
    horizon = int(proto["forecasting_clock"]["horizon_hours"])
    max_ctx = int(proto["forecasting_clock"]["context_hours_max"])
    delay_h = int(proto["forecasting_clock"]["observation_delay_hours"])

    hf_ds, hf_covs = build_expanded_phase5_hf_datasets(horizon=horizon, delay_hours=delay_h, max_ctx_h=max_ctx)
    opsd_all_ds = build_datasets(proto)
    opsd_ds = {k: opsd_all_ds[k] for k in OPSD_SELECTED}
    opsd_covs = {
        k: build_deterministic_covariates(opsd_ds[k], CATEGORY_MAP[k], horizon=horizon, delay_hours=delay_h)
        for k in OPSD_SELECTED
    }

    all_specs: List[Tuple[str, str, EnergyDataset, List[Dict[str, np.ndarray]], bool]] = []
    for k, ds in hf_ds.items():
        has_exog = any(col not in CALENDAR_KEYS for col in hf_covs[k][0].keys())
        all_specs.append((k, HF_CATEGORY_MAP[k], ds, hf_covs[k], has_exog))
    for k in OPSD_SELECTED:
        all_specs.append((k, CATEGORY_MAP[k], opsd_ds[k], opsd_covs[k], False))

    if args.fast_6:
        fast_set = {
            "Liander_Solar_Oosterwolde",
            "Liander_Wind_Opmeer",
            "FEV_GEFCom14_Load",
            "FEV_EPF_DE_Price",
            "ETTh2_OT",
            "Solar_Westwoud_SpikeFault",
        }
        all_specs = [sp for sp in all_specs if sp[0] in fast_set]

    ds_dict = {sp[0]: sp[2] for sp in all_specs}
    c2_base_map = _load_c2_base_map(all_specs, cache_p1, cache_p3, cache_p5, horizon, delay_h)

    # Tier 3: Other cached Zero-Shot TSFMs
    tsfm_maps: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, float]]] = {}
    for label, runner in [
        ("Chronos_Bolt_Base", _run_chronos_bolt_offline_safe),
        ("TimesFM_2p5_200M", run_timesfm25_all),
        ("TimesFM_3p0", run_timesfm30_all),
        ("Sundial_Base_128M", run_sundial_all),
    ]:
        try:
            print(f"\n[Tier 3 TSFM] Running {label} on {len(ds_dict)} datasets...")
            tsfm_maps[label] = runner(ds_dict, cache_dir=cache_tii, horizon=horizon, delay_hours=delay_h)
        except Exception as exc:
            print(f"  [WARN] {label} failed: {type(exc).__name__}: {exc}")

    # Evaluate Tier 1, Tier 3, Tier 4
    rows: List[Dict[str, object]] = []
    for ds_name, cat, ds, cov_list, has_exog in all_specs:
        biz = BUSINESS_DOMAIN_MAP[ds_name]
        ref_pt, _ = c2_base_map[ds_name]
        base_pt, base_q = c2_base_map[ds_name]

        candidates: List[Tuple[str, str, np.ndarray, np.ndarray]] = []
        sn_pt, sn_q = run_seasonal_naive(ds, horizon=horizon, delay_hours=delay_h)
        candidates.append(("Tier1_Stat", "SeasonalNaive", sn_pt, sn_q))

        rl_pt, rl_q = run_ridge_lag_cov(ds, cov_list, has_exog=has_exog, horizon=horizon, delay_hours=delay_h)
        candidates.append(("Tier1_ML", "Ridge_LagCov", rl_pt, rl_q))

        for t_label, t_res in tsfm_maps.items():
            if ds_name in t_res:
                candidates.append(("Tier3_TSFM", t_label, t_res[ds_name][0], t_res[ds_name][1]))

        aci_pt, aci_q = run_c2_additive_aci(ds, base_pt, base_q)
        candidates.append(("Tier4_Harness", "C2_Additive_ACI", aci_pt, aci_q))

        agaci_pt, agaci_q = run_c2_agaci(ds, base_pt, base_q)
        candidates.append(("Tier4_Harness", "C2_AgACI", agaci_pt, agaci_q))

        elf_pt, elf_q = run_c2_elf_online_linear(ds, base_pt, base_q, horizon=horizon)
        candidates.append(("Tier4_Harness", "C2_ELF_OnlineLinear", elf_pt, elf_q))

        flt_pt, flt_q = run_c2_filter_sel_residual(ds, base_pt, base_q, cov_list, has_exog=has_exog, horizon=horizon)
        candidates.append(("Tier4_Harness", "C2_FilterSel_Residual", flt_pt, flt_q))

        da_pt, da_q = run_c2_delta_adapter(ds, base_pt, base_q, cov_list, has_exog=has_exog, horizon=horizon)
        candidates.append(("Tier4_Harness", "C2_DeltaAdapter", da_pt, da_q))

        for tier, m_name, pt, q in candidates:
            if not (np.all(np.isfinite(pt)) and np.all(np.isfinite(q))):
                raise ValueError(f"Non-finite values in {m_name} on {ds_name}")
            met = _eval_metrics(ds, pt, q, ref_pt)
            rows.append({"Business": biz, "Dataset": ds_name, "Category": cat, "Tier": tier, "Method": m_name, **met})

    df_new = pd.DataFrame(rows)

    # Merge with Phase 5 results
    p5_csv = res_dir / "phase5_chronos2_26ds_eval.csv"
    if p5_csv.exists():
        df_p5 = pd.read_csv(p5_csv)
        keep_map = {
            "Chronos2_Base": "Tier3_TSFM",
            "Standalone_GBDT": "Tier1_ML",
            "Chronos2_BidirSel": "Tier4_Ours",
            "Phase5_Chronos2_Det": "Tier4_Ours",
            "Abl_wo_DirC_LayaRLCD": "Tier4_Ours",
            "Phase5_Chronos2_Laya_Pure": "Tier4_Ours",
            "Phase5_Chronos2_Laya": "Tier4_Ours",
        }
        df_p5 = df_p5[df_p5["Method"].isin(keep_map.keys())].copy()
        if args.fast_6:
            df_p5 = df_p5[df_p5["Dataset"].isin(ds_dict.keys())].copy()
        df_p5["Tier"] = df_p5["Method"].map(keep_map)
        cols = list(df_new.columns)
        df_all = pd.concat([df_p5[cols], df_new], ignore_index=True)
    else:
        df_all = df_new

    out_name = "ieee_tii_step1_fast6_comparison.csv" if args.fast_6 else "ieee_tii_step1_26ds_comparison.csv"
    out_csv = res_dir / out_name
    df_all.to_csv(out_csv, index=False)

    for sub_title, sub_df in [
        ("CLEAN-23 PRIMARY BENCHMARKS", df_all[df_all["Business"] != "6_Fault_Ops"]),
        ("FAULT-3 STRESS TESTS", df_all[df_all["Business"] == "6_Fault_Ops"]),
        ("ALL DATASETS COMBINED", df_all),
    ]:
        if sub_df.empty:
            continue
        print("\n" + "=" * 112)
        print(f"IEEE TII STEP 1 — {sub_title} ({sub_df['Dataset'].nunique()} DATASETS, elapsed={time.time()-t0_all:.1f}s)")
        print("=" * 112)
        summary = (
            sub_df.groupby(["Tier", "Method"], as_index=False)
            .agg(
                Mean_MASE=("MASE", "mean"),
                Mean_Gain_pct=("Gain_vs_Ref_pct", "mean"),
                Cold60_Gain=("Cold60_Gain_pct", "mean"),
                Mature_Gain=("Mature_Gain_pct", "mean"),
                CRPS_Norm=("CRPS_Norm", "mean"),
                Winkler80=("Winkler80_Norm", "mean"),
                CovGap80=("Active_CovGap80", "mean"),
            )
            .sort_values("Mean_MASE")
        )
        print(summary.to_string(index=False))
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
