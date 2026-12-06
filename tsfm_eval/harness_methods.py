"""Open-source Harness architectures & baselines for TSFM energy forecasting.

All methods obey strict causal clock semantics:
At forecast origin day `t`, only ground-truth labels from origins `s <= t - lag`
(where `lag = ds.maturity_lag_days`, default 3 days for 24h horizon + 27h delay)
are visible via `ds.observed_targets[s]`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge

from tsfm_eval.data_loader import EnergyDataset


@dataclass
class ForecastOutput:
    method_name: str
    backbone_name: str
    point: np.ndarray          # (N, 24) float32
    quantiles: np.ndarray      # (N, 9, 24) float32 for q in [0.1..0.9]
    extra_info: Dict[str, float]


def _clip_non_neg(arr: np.ndarray, non_negative: bool) -> np.ndarray:
    return np.maximum(arr, 0.0) if non_negative else arr


def _enforce_quantile_monotonicity(q_preds: np.ndarray) -> np.ndarray:
    """Apply isotonic regression across quantile axis (axis=1) per sample & horizon."""
    N, Q, H = q_preds.shape
    out = np.empty_like(q_preds)
    ir = IsotonicRegression(increasing=True)
    x = np.arange(Q, dtype=np.float64)
    for i in range(N):
        for h in range(H):
            col = q_preds[i, :, h]
            if np.all(np.diff(col) >= 0):
                out[i, :, h] = col
            else:
                out[i, :, h] = ir.fit_transform(x, col.astype(np.float64)).astype(np.float32)
    return out


def _calendar_features(origin_dt64: np.datetime64) -> np.ndarray:
    ts = (origin_dt64 - np.datetime64("1970-01-01T00:00:00")) / np.timedelta64(1, "D")
    dow = int(ts + 3) % 7  # 1970-01-01 was Thursday (3)
    doy = float(ts % 365.25)
    return np.array([
        np.sin(2 * np.pi * dow / 7.0),
        np.cos(2 * np.pi * dow / 7.0),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        1.0 if dow >= 5 else 0.0,
    ], dtype=np.float64)


def _extract_online_features(ctx: np.ndarray, origin: np.datetime64) -> np.ndarray:
    last24 = ctx[-24:] if len(ctx) >= 24 else np.pad(ctx, (24 - len(ctx), 0), mode="edge")
    prev168 = ctx[-168:-144] if len(ctx) >= 168 else last24
    mean_v = float(np.mean(last24))
    std_v = float(np.std(last24)) + 1e-6
    cal = _calendar_features(origin)
    return np.concatenate([
        last24.astype(np.float64),
        prev168.astype(np.float64),
        np.array([mean_v, std_v], dtype=np.float64),
        cal,
    ])


# ---------------------------------------------------------------------------
# 1. Classical Baselines: SeasonalNaive & OnlineRidge
# ---------------------------------------------------------------------------

def run_seasonal_naive(ds: EnergyDataset) -> ForecastOutput:
    pt = _clip_non_neg(ds.seasonal_naive.copy(), ds.non_negative)
    q = np.repeat(pt[:, None, :], 9, axis=1)
    return ForecastOutput("SeasonalNaive", "None", pt, q, {})


def run_online_ridge(ds: EnergyDataset, max_train_days: int = 180) -> ForecastOutput:
    N, H = ds.targets.shape
    lag = ds.maturity_lag_days
    pt = np.zeros((N, H), dtype=np.float32)
    q = np.zeros((N, 9, H), dtype=np.float32)
    q_levels = np.linspace(0.1, 0.9, 9)

    feats = np.stack([_extract_online_features(ds.contexts[i], ds.origins[i]) for i in range(N)], axis=0)
    res_history: List[np.ndarray] = []

    for t in range(N):
        # Mature indices: s <= t - lag with finite observed_targets
        end_s = t - lag + 1
        if end_s > 0:
            cand_s = [s for s in range(max(0, end_s - max_train_days), end_s) if np.all(np.isfinite(ds.observed_targets[s]))]
        else:
            cand_s = []

        if len(cand_s) < 7:
            pred = ds.seasonal_naive[t].astype(np.float64)
        else:
            X_tr = feats[cand_s]
            Y_tr = ds.observed_targets[cand_s].astype(np.float64)
            mu_x = X_tr.mean(axis=0)
            sd_x = X_tr.std(axis=0) + 1e-6
            model = Ridge(alpha=20.0)
            model.fit((X_tr - mu_x) / sd_x, Y_tr)
            pred = model.predict(((feats[t] - mu_x) / sd_x)[None, :])[0]

        pred = _clip_non_neg(pred.astype(np.float32), ds.non_negative)
        pt[t] = pred

        # Empirical residual quantiles from mature predictions
        if t - lag >= 0 and np.all(np.isfinite(ds.observed_targets[t - lag])):
            res_history.append(ds.observed_targets[t - lag] - pt[t - lag])
        if len(res_history) >= 5:
            res_arr = np.stack(res_history[-60:], axis=0)  # (K, 24)
            q_offsets = np.quantile(res_arr, q_levels, axis=0).astype(np.float32)
            q[t] = _clip_non_neg(pred[None, :] + q_offsets, ds.non_negative)
        else:
            q[t] = np.repeat(pred[None, :], 9, axis=0)

    return ForecastOutput("OnlineRidge", "Ridge", pt, q, {})


# ---------------------------------------------------------------------------
# 2. TimeCopilot MedianEnsemble (NeurIPS 2025 BERT2S Workshop)
# ---------------------------------------------------------------------------

def run_timecopilot_median_ensemble(
    ds: EnergyDataset,
    backbone_outputs: List[ForecastOutput],
) -> ForecastOutput:
    """TimeCopilot GIFT-Eval core ensemble: pointwise median + isotonic quantile fix."""
    pts = np.stack([b.point for b in backbone_outputs], axis=0)       # (M, N, 24)
    qs = np.stack([b.quantiles for b in backbone_outputs], axis=0)    # (M, N, 9, 24)
    med_pt = np.median(pts, axis=0).astype(np.float32)
    med_q = np.median(qs, axis=0).astype(np.float32)
    med_q = _enforce_quantile_monotonicity(med_q)
    med_pt = _clip_non_neg(med_pt, ds.non_negative)
    med_q = _clip_non_neg(med_q, ds.non_negative)
    bb_names = "+".join(b.backbone_name for b in backbone_outputs)
    return ForecastOutput("TimeCopilot_MedianEnsemble", bb_names, med_pt, med_q, {})


# ---------------------------------------------------------------------------
# 3. ELF Harness (Lee et al., 2025: Frozen TSFM + Online Lightweight Residual + Weighter)
# ---------------------------------------------------------------------------

def run_elf_harness(
    ds: EnergyDataset,
    base: ForecastOutput,
    window_days: int = 90,
    ridge_alpha: float = 50.0,
) -> ForecastOutput:
    """ELF: Efficient Lightweight Feedback around a frozen TSFM backbone."""
    N, H = ds.targets.shape
    lag = ds.maturity_lag_days
    pt = np.zeros((N, H), dtype=np.float32)
    q = np.zeros((N, 9, H), dtype=np.float32)

    feats = np.stack([_extract_online_features(ds.contexts[i], ds.origins[i]) for i in range(N)], axis=0)
    # Candidate predictions stored for ELF-Weighter: [frozen_base, base + linear_residual]
    cand_preds = np.zeros((2, N, H), dtype=np.float64)
    cand_preds[0] = base.point.astype(np.float64)

    # Exponentially weighted cumulative squared errors for Hedge/MWU weighting
    cum_loss = np.zeros(2, dtype=np.float64)
    decay = 0.93
    weights_trace: List[float] = []

    for t in range(N):
        # Update ELF-Weighter on newly matured day s = t - lag
        s_mat = t - lag
        if s_mat >= 0 and np.all(np.isfinite(ds.observed_targets[s_mat])):
            y_m = ds.observed_targets[s_mat].astype(np.float64)
            scale = ds.mase_denom + 1e-6
            for k in range(2):
                err = float(np.mean(np.abs(y_m - cand_preds[k, s_mat]))) / scale
                cum_loss[k] = decay * cum_loss[k] + err

        # Fit lightweight online residual learner on mature history
        end_s = t - lag + 1
        cand_s = [
            s for s in range(max(0, end_s - window_days), max(0, end_s))
            if np.all(np.isfinite(ds.observed_targets[s]))
        ]
        if len(cand_s) >= 10:
            X_tr = feats[cand_s]
            R_tr = ds.observed_targets[cand_s].astype(np.float64) - base.point[cand_s].astype(np.float64)
            mu_x = X_tr.mean(axis=0)
            sd_x = X_tr.std(axis=0) + 1e-6
            reg = Ridge(alpha=ridge_alpha)
            reg.fit((X_tr - mu_x) / sd_x, R_tr)
            r_hat = reg.predict(((feats[t] - mu_x) / sd_x)[None, :])[0]
            cand_preds[1, t] = base.point[t].astype(np.float64) + r_hat
            # Dynamic softmax weighting (ELF-Weighter)
            eta = 1.5
            logits = -eta * (cum_loss - np.min(cum_loss))
            w = np.exp(logits)
            w = w / np.sum(w)
        else:
            cand_preds[1, t] = base.point[t].astype(np.float64)
            w = np.array([1.0, 0.0], dtype=np.float64)

        weights_trace.append(float(w[1]))
        blended = w[0] * cand_preds[0, t] + w[1] * cand_preds[1, t]
        delta = (blended - base.point[t].astype(np.float64)).astype(np.float32)
        pt[t] = _clip_non_neg(blended.astype(np.float32), ds.non_negative)
        q[t] = _clip_non_neg(base.quantiles[t] + delta[None, :], ds.non_negative)

    return ForecastOutput(
        f"ELF_Harness({base.backbone_name})",
        base.backbone_name,
        pt,
        q,
        {"avg_adapter_weight": float(np.mean(weights_trace))},
    )


# ---------------------------------------------------------------------------
# 4. COSA Harness (ICLR 2026: Context-aware Output-Space Adapter with tanh(g) gate)
# ---------------------------------------------------------------------------

def run_cosa_harness(
    ds: EnergyDataset,
    base: ForecastOutput,
    lr: float = 0.02,
    steps: int = 3,
    buffer_size: int = 14,
) -> ForecastOutput:
    """COSA (ICLR 2026): Y_hat = Y0 + tanh(g) * (W @ [Y0_norm; C_t] + b)."""
    N, H = ds.targets.shape
    lag = ds.maturity_lag_days
    pt = np.zeros((N, H), dtype=np.float32)
    q = np.zeros((N, 9, H), dtype=np.float32)

    # Scale normalization strictly from initial cold-start context (no leakage)
    scale = float(np.std(ds.contexts[0])) + 1e-6
    mean0 = float(np.mean(ds.contexts[0]))

    # Context vector C_t: [recent_mean, recent_std, recent_bias, recent_abs_err, dow_sin, dow_cos] (dim=6)
    ctx_dim = 6
    in_dim = H + ctx_dim
    rng = np.random.default_rng(42)
    W = rng.normal(0.0, 0.01, size=(H, in_dim)).astype(np.float64)
    b = np.zeros((H,), dtype=np.float64)
    g = 0.1  # non-zero gate init avoids saddle point at (W=0, g=0)

    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    mg, vg = 0.0, 0.0
    adam_t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    recent_obs_buf: List[np.ndarray] = []
    recent_err_buf: List[np.ndarray] = []
    # Keep (X_aug, y0_norm, y_true_norm) buffer for mini-batch online steps
    train_buf: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    cached_x_aug: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    gate_trace: List[float] = []

    def _build_context(day_idx: int) -> np.ndarray:
        cal = _calendar_features(ds.origins[day_idx])[:2]
        if len(recent_obs_buf) > 0:
            arr = np.stack(recent_obs_buf[-buffer_size:], axis=0)
            r_mean = (float(np.mean(arr)) - mean0) / scale
            r_std = float(np.std(arr)) / scale
        else:
            r_mean, r_std = 0.0, 1.0
        if len(recent_err_buf) > 0:
            earr = np.stack(recent_err_buf[-buffer_size:], axis=0)
            r_bias = float(np.mean(earr)) / scale
            r_mae = float(np.mean(np.abs(earr))) / scale
        else:
            r_bias, r_mae = 0.0, 0.0
        return np.array([r_mean, r_std, r_bias, r_mae, cal[0], cal[1]], dtype=np.float64)

    for t in range(N):
        # Update adapter on newly matured day s = t - lag
        s_mat = t - lag
        if s_mat >= 0 and np.all(np.isfinite(ds.observed_targets[s_mat])) and s_mat in cached_x_aug:
            y_obs = ds.observed_targets[s_mat].astype(np.float64)
            recent_obs_buf.append(y_obs)
            recent_err_buf.append(y_obs - base.point[s_mat].astype(np.float64))
            x_a_s, y0_n_s = cached_x_aug[s_mat]
            y_t_n_s = (y_obs - mean0) / scale
            train_buf.append((x_a_s, y0_n_s, y_t_n_s))
            if len(train_buf) > buffer_size:
                train_buf.pop(0)

            # Online gradient steps (COSA output-space adapter update)
            X_b = np.stack([item[0] for item in train_buf], axis=0)   # (B, in_dim)
            Y0_b = np.stack([item[1] for item in train_buf], axis=0)  # (B, H)
            Yt_b = np.stack([item[2] for item in train_buf], axis=0)  # (B, H)
            B = X_b.shape[0]

            for _ in range(steps):
                adam_t += 1
                H_out = X_b @ W.T + b[None, :]                        # (B, H)
                tg = np.tanh(g)
                Y_pred = Y0_b + tg * H_out
                diff = Y_pred - Yt_b
                # Huber-like clipping for gradient stability
                grad_y = np.clip(diff, -2.0, 2.0) * (2.0 / (B * H))
                grad_H = grad_y * tg
                grad_W = grad_H.T @ X_b + 1e-3 * W
                grad_b = np.sum(grad_H, axis=0) + 1e-3 * b
                grad_g = float(np.sum(grad_y * H_out) * (1.0 - tg * tg))

                # Adam updates
                mW = beta1 * mW + (1 - beta1) * grad_W
                vW = beta2 * vW + (1 - beta2) * (grad_W ** 2)
                W -= lr * (mW / (1 - beta1 ** adam_t)) / (np.sqrt(vW / (1 - beta2 ** adam_t)) + eps)

                mb = beta1 * mb + (1 - beta1) * grad_b
                vb = beta2 * vb + (1 - beta2) * (grad_b ** 2)
                b -= lr * (mb / (1 - beta1 ** adam_t)) / (np.sqrt(vb / (1 - beta2 ** adam_t)) + eps)

                mg = beta1 * mg + (1 - beta1) * grad_g
                vg = beta2 * vg + (1 - beta2) * (grad_g ** 2)
                g -= lr * (mg / (1 - beta1 ** adam_t)) / (np.sqrt(vg / (1 - beta2 ** adam_t)) + eps)
                g = float(np.clip(g, -3.0, 3.0))

        # Predict at origin t
        y0_n = (base.point[t].astype(np.float64) - mean0) / scale
        c_t = _build_context(t)
        x_aug = np.concatenate([y0_n, c_t])
        cached_x_aug[t] = (x_aug, y0_n)

        tg = float(np.tanh(g))
        gate_trace.append(abs(tg))
        h_out = W @ x_aug + b
        y_hat_n = y0_n + tg * h_out
        y_hat = y_hat_n * scale + mean0
        delta = (y_hat - base.point[t].astype(np.float64)).astype(np.float32)

        pt[t] = _clip_non_neg(y_hat.astype(np.float32), ds.non_negative)
        q[t] = _clip_non_neg(base.quantiles[t] + delta[None, :], ds.non_negative)

    return ForecastOutput(
        f"COSA_Harness({base.backbone_name})",
        base.backbone_name,
        pt,
        q,
        {"avg_abs_gate": float(np.mean(gate_trace))},
    )


# ---------------------------------------------------------------------------
# 5. TimeRSI Selector Harness (Liu et al., 2026 Appendix C: Neighbor Relative MASE Selector)
# ---------------------------------------------------------------------------

def _timersi_6features(ctx: np.ndarray, ref_pred: np.ndarray) -> np.ndarray:
    recent = ctx[-96:] if len(ctx) >= 96 else ctx
    mu = float(np.mean(recent))
    sd = float(np.std(recent)) + 1e-6
    half = len(recent) // 2
    level_shift = (float(np.mean(recent[half:])) - float(np.mean(recent[:half]))) / sd if half > 0 else 0.0
    slope = (float(recent[-1]) - float(recent[0])) / (sd * max(len(recent), 1))
    pred_mu = (float(np.mean(ref_pred)) - mu) / sd
    pred_sd = float(np.std(ref_pred)) / sd
    pred_range = (float(np.max(ref_pred)) - float(np.min(ref_pred))) / sd
    pred_slope = (float(ref_pred[-1]) - float(ref_pred[0])) / sd
    return np.array([level_shift, slope, pred_mu, pred_sd, pred_range, pred_slope], dtype=np.float64)


def run_timersi_selector(
    ds: EnergyDataset,
    base: ForecastOutput,
    top_k: int = 12,
) -> ForecastOutput:
    """TimeRSI deployment selector over 4 frozen-backbone pipelines (Raw, EMA-Bias, Affine, SeasonalBlend)."""
    N, H = ds.targets.shape
    lag = ds.maturity_lag_days
    pt = np.zeros((N, H), dtype=np.float32)
    q = np.zeros((N, 9, H), dtype=np.float32)

    n_cands = 4
    cand_preds = np.zeros((n_cands, N, H), dtype=np.float64)
    feats = np.stack([_timersi_6features(ds.contexts[i], base.point[i]) for i in range(N)], axis=0)

    ema_bias = np.zeros(H, dtype=np.float64)
    ema_alpha = 0.2
    mature_days: List[int] = []
    # rel_losses[s, k] = candidate k MAE / (ref MAE + floor)
    rel_losses = np.ones((N, n_cands), dtype=np.float64)
    selected_counts = np.zeros(n_cands, dtype=int)

    for t in range(N):
        s_mat = t - lag
        if s_mat >= 0 and np.all(np.isfinite(ds.observed_targets[s_mat])):
            y_m = ds.observed_targets[s_mat].astype(np.float64)
            mature_days.append(s_mat)
            # Update EMA bias
            res_m = y_m - base.point[s_mat].astype(np.float64)
            ema_bias = (1.0 - ema_alpha) * ema_bias + ema_alpha * res_m
            # Record relative losses
            ref_mae = float(np.mean(np.abs(y_m - cand_preds[0, s_mat])))
            denom = max(ref_mae, 0.1 * ds.mase_denom)
            for k in range(n_cands):
                c_mae = float(np.mean(np.abs(y_m - cand_preds[k, s_mat])))
                rel_losses[s_mat, k] = c_mae / denom

        # Generate 4 candidate pipeline forecasts for day t
        y0 = base.point[t].astype(np.float64)
        cand_preds[0, t] = y0                                                  # P0: Reference Raw
        cand_preds[1, t] = y0 + ema_bias                                       # P1: EMA Bias Calibration
        # P2: Recent 28-day Affine Calibration
        recent_m = mature_days[-28:]
        if len(recent_m) >= 7:
            bx = base.point[recent_m].reshape(-1).astype(np.float64)
            by = ds.observed_targets[recent_m].reshape(-1).astype(np.float64)
            X_aff = np.column_stack([np.ones_like(bx), bx])
            # Regularized toward identity [0, 1]
            prior = np.array([0.0, 1.0])
            reg_mat = np.diag([10.0, 10.0])
            theta = np.linalg.solve(X_aff.T @ X_aff + reg_mat, X_aff.T @ by + reg_mat @ prior)
            cand_preds[2, t] = theta[0] + theta[1] * y0
        else:
            cand_preds[2, t] = y0
        cand_preds[3, t] = 0.8 * y0 + 0.2 * ds.seasonal_naive[t].astype(np.float64)  # P3: Seasonal Blend

        # Neighbor-weighted selection (TimeRSI Appendix C)
        if len(mature_days) >= 3:
            hist_f = feats[mature_days]
            mu_f = hist_f.mean(axis=0)
            sd_f = hist_f.std(axis=0) + 1e-6
            z_hist = (hist_f - mu_f) / sd_f
            z_cur = (feats[t] - mu_f) / sd_f
            dists = np.mean((z_hist - z_cur[None, :]) ** 2, axis=1)
            k_eff = min(top_k, len(mature_days))
            nn_idx = np.argsort(dists)[:k_eff]
            nn_days = [mature_days[idx] for idx in nn_idx]
            w = 1.0 / (1.0 + dists[nn_idx])
            w = w / np.sum(w)
            scores = w @ rel_losses[nn_days]  # (n_cands,)
            best_k = int(np.argmin(scores))
        else:
            best_k = 0  # Fallback to reference when no mature feedback

        selected_counts[best_k] += 1
        chosen = cand_preds[best_k, t]
        delta = (chosen - y0).astype(np.float32)
        pt[t] = _clip_non_neg(chosen.astype(np.float32), ds.non_negative)
        q[t] = _clip_non_neg(base.quantiles[t] + delta[None, :], ds.non_negative)

    return ForecastOutput(
        f"TimeRSI_Selector({base.backbone_name})",
        base.backbone_name,
        pt,
        q,
        {
            "sel_raw_pct": float(selected_counts[0] / N),
            "sel_ema_pct": float(selected_counts[1] / N),
            "sel_aff_pct": float(selected_counts[2] / N),
            "sel_blend_pct": float(selected_counts[3] / N),
        },
    )


# ---------------------------------------------------------------------------
# 6. SafeGate Harness Probe (Evidence-Tiered + MAD Outlier Filter + Shadow Gate + Auto-Rollback)
# ---------------------------------------------------------------------------

def run_safegate_harness(
    ds: EnergyDataset,
    base: ForecastOutput,
    cold_start_lock_days: int = 10,
    eval_window: int = 14,
    promote_margin: float = 0.015,
) -> ForecastOutput:
    """Deterministic anti-regression Harness probe with outlier filtering & auto-rollback."""
    N, H = ds.targets.shape
    lag = ds.maturity_lag_days
    pt = np.zeros((N, H), dtype=np.float32)
    q = np.zeros((N, 9, H), dtype=np.float32)

    n_cands = 4  # P0: Frozen, P1: Robust EMA Bias, P2: Robust Affine, P3: Seasonal Blend
    cand_preds = np.zeros((n_cands, N, H), dtype=np.float64)
    cand_maes = np.full((n_cands, N), np.nan, dtype=np.float64)

    ema_bias = np.zeros(H, dtype=np.float64)
    clean_mature_days: List[int] = []
    all_res_norms: List[float] = []
    active_k = 0
    consecutive_harm = 0
    rollbacks = 0
    filtered_spikes = 0

    for t in range(N):
        s_mat = t - lag
        if s_mat >= 0 and np.all(np.isfinite(ds.observed_targets[s_mat])):
            y_m = ds.observed_targets[s_mat].astype(np.float64)
            y0_m = base.point[s_mat].astype(np.float64)
            res_m = y_m - y0_m
            res_norm = float(np.mean(np.abs(res_m)))

            # F1 telemetry spike filter using sliding MAD (only after >= 7 mature days)
            is_spike = False
            if len(all_res_norms) >= 7:
                recent_n = np.array(all_res_norms[-60:])
                med = float(np.median(recent_n))
                mad = float(np.median(np.abs(recent_n - med))) + 1e-6
                # Isolated extreme spike (> 5 * MAD and > 3 * median)
                if res_norm > med + 6.0 * mad and res_norm > 2.5 * med:
                    is_spike = True
                    filtered_spikes += 1
            all_res_norms.append(res_norm)

            for k in range(n_cands):
                cand_maes[k, s_mat] = float(np.mean(np.abs(y_m - cand_preds[k, s_mat])))

            if not is_spike:
                clean_mature_days.append(s_mat)
                ema_bias = 0.8 * ema_bias + 0.2 * res_m

                # Check consecutive harm of active non-reference candidate
                if active_k != 0:
                    if cand_maes[active_k, s_mat] > cand_maes[0, s_mat]:
                        consecutive_harm += 1
                    else:
                        consecutive_harm = 0
                    if consecutive_harm >= 3:
                        active_k = 0
                        consecutive_harm = 0
                        rollbacks += 1

        # Shadow candidate generation
        y0 = base.point[t].astype(np.float64)
        cand_preds[0, t] = y0
        cand_preds[1, t] = y0 + ema_bias

        recent_clean = clean_mature_days[-28:]
        if len(recent_clean) >= cold_start_lock_days:
            bx = base.point[recent_clean].reshape(-1).astype(np.float64)
            by = ds.observed_targets[recent_clean].reshape(-1).astype(np.float64)
            X_aff = np.column_stack([np.ones_like(bx), bx])
            prior = np.array([0.0, 1.0])
            reg_mat = np.diag([15.0, 15.0])
            theta = np.linalg.solve(X_aff.T @ X_aff + reg_mat, X_aff.T @ by + reg_mat @ prior)
            cand_preds[2, t] = theta[0] + theta[1] * y0
        else:
            cand_preds[2, t] = y0

        cand_preds[3, t] = 0.85 * y0 + 0.15 * ds.seasonal_naive[t].astype(np.float64)

        # Tiered promotion gate: strictly frozen during cold-start lock
        if len(clean_mature_days) >= max(cold_start_lock_days, eval_window):
            eval_days = clean_mature_days[-eval_window:]
            ref_err = cand_maes[0, eval_days]
            ref_mean = float(np.mean(ref_err)) + 1e-6
            best_k = 0
            best_gain = promote_margin
            for k in range(1, n_cands):
                c_err = cand_maes[k, eval_days]
                rel_gain = (ref_mean - float(np.mean(c_err))) / ref_mean
                # Worst-day safety check: candidate must not worsen worst day by > 10%
                worst_ok = float(np.max(c_err)) <= 1.10 * float(np.max(ref_err))
                if rel_gain > best_gain and worst_ok:
                    best_gain = rel_gain
                    best_k = k
            active_k = best_k
        else:
            active_k = 0

        chosen = cand_preds[active_k, t]
        delta = (chosen - y0).astype(np.float32)
        pt[t] = _clip_non_neg(chosen.astype(np.float32), ds.non_negative)
        q[t] = _clip_non_neg(base.quantiles[t] + delta[None, :], ds.non_negative)

    return ForecastOutput(
        f"SafeGate_Harness({base.backbone_name})",
        base.backbone_name,
        pt,
        q,
        {
            "rollbacks": float(rollbacks),
            "filtered_spikes": float(filtered_spikes),
        },
    )
