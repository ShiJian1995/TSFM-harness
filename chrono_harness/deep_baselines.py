"""Strictly causal online rolling Tier 2 Deep Learning baselines (DLinear, PatchTST, iTransformer, TiDE).

All 4 architectures share:
- Identical causal operational contract (`delay_hours=27`, `last_vis = origin - 28h`, `7d` cold start)
- RevIN instance normalization computed strictly from each input history window `L=168`
- Pinball quantile loss over `TARGET_QUANTILES = [0.1, ..., 0.9]`
- SeasonalNaive fallback during the initial `cold_start_days=7`
- Expanding/rolling matured buffer (`m_idx = t - 2`) with zero future leakage
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from chrono_harness.tsfm_forward_selector import CALENDAR_KEYS
from tsfm_eval.data_loader import EnergyDataset

TARGET_QUANTILES: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _clip_non_neg(arr: np.ndarray, non_negative: bool) -> np.ndarray:
    return np.maximum(arr, 0.0) if non_negative else arr


def _seasonal_naive_day(ctx: np.ndarray, horizon: int = 24, delay_hours: int = 27) -> np.ndarray:
    """Strictly causal SeasonalNaive: most recent causally visible same-hour-of-day value."""
    n_c = len(ctx)
    out = np.zeros(horizon, dtype=np.float32)
    for h in range(horizon):
        delta = delay_hours + 1 + h
        k = int(math.ceil(delta / 24.0))
        idx = max(0, min(n_c - 1, (n_c - 1) + (delta - 24 * k)))
        out[h] = float(ctx[idx])
    return out


def _extract_hist_window(ctx: np.ndarray, hist_len: int = 168) -> np.ndarray:
    arr = np.asarray(ctx, dtype=np.float32)
    if len(arr) >= hist_len:
        return arr[-hist_len:]
    pad = np.repeat(arr[0], hist_len - len(arr)).astype(np.float32)
    return np.concatenate([pad, arr], axis=0)


def _pinball_loss(y_pred: torch.Tensor, y_true: torch.Tensor, q_tensor: torch.Tensor) -> torch.Tensor:
    """Pinball quantile loss for y_pred: (B, Q, H), y_true: (B, H), q_tensor: (1, Q, 1)."""
    err = y_true.unsqueeze(1) - y_pred
    return torch.maximum(q_tensor * err, (q_tensor - 1.0) * err).mean()


class _RevINMixin:
    """Instance normalization using only the causal history window x_hist: (B, L)."""

    @staticmethod
    def revin_norm(x_hist: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = x_hist.mean(dim=1, keepdim=True)
        sd = torch.clamp(x_hist.std(dim=1, keepdim=True, unbiased=False), min=1e-4)
        return (x_hist - mu) / sd, mu, sd

    @staticmethod
    def revin_denorm(q_norm: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
        return q_norm * sd.unsqueeze(1) + mu.unsqueeze(1)


class DLinearQuantile(nn.Module, _RevINMixin):
    """DLinear (AAAI 2023) adapted for multi-quantile forecasting with optional future covariates."""

    def __init__(self, hist_len: int = 168, horizon: int = 24, n_cov: int = 0, n_q: int = 9, kernel_size: int = 25) -> None:
        super().__init__()
        self.hist_len = hist_len
        self.horizon = horizon
        self.n_cov = n_cov
        self.n_q = n_q
        pad = kernel_size // 2
        self.ma = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=pad)
        self.trend_head = nn.Linear(hist_len, n_q * horizon)
        self.seas_head = nn.Linear(hist_len, n_q * horizon)
        self.cov_head = nn.Linear(horizon * n_cov, n_q * horizon) if n_cov > 0 else None

    def forward(self, x_hist: torch.Tensor, x_cov: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_norm, mu, sd = self.revin_norm(x_hist)
        trend = self.ma(x_norm.unsqueeze(1)).squeeze(1)[:, : self.hist_len]
        seas = x_norm - trend
        out = self.trend_head(trend) + self.seas_head(seas)
        if self.cov_head is not None and x_cov is not None and self.n_cov > 0:
            out = out + self.cov_head(x_cov.reshape(x_cov.size(0), -1))
        q_norm = out.view(-1, self.n_q, self.horizon)
        return self.revin_denorm(q_norm, mu, sd)


class PatchTSTQuantile(nn.Module, _RevINMixin):
    """PatchTST (ICLR 2023) channel-independent patching Transformer + optional future covariates."""

    def __init__(
        self,
        hist_len: int = 168,
        horizon: int = 24,
        n_cov: int = 0,
        n_q: int = 9,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 64,
        nhead: int = 4,
    ) -> None:
        super().__init__()
        self.hist_len = hist_len
        self.horizon = horizon
        self.n_cov = n_cov
        self.n_q = n_q
        self.patch_len = patch_len
        self.stride = stride
        n_patches = (hist_len - patch_len) // stride + 1
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, n_patches, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128, dropout=0.1, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Linear(n_patches * d_model, n_q * horizon)
        self.cov_head = nn.Linear(horizon * n_cov, n_q * horizon) if n_cov > 0 else None

    def forward(self, x_hist: torch.Tensor, x_cov: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_norm, mu, sd = self.revin_norm(x_hist)
        patches = x_norm.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (B, P, patch_len)
        tok = self.patch_proj(patches) + self.pos_emb
        enc = self.encoder(tok)
        out = self.head(enc.reshape(enc.size(0), -1))
        if self.cov_head is not None and x_cov is not None and self.n_cov > 0:
            out = out + self.cov_head(x_cov.reshape(x_cov.size(0), -1))
        q_norm = out.view(-1, self.n_q, self.horizon)
        return self.revin_denorm(q_norm, mu, sd)


class iTransformerQuantile(nn.Module, _RevINMixin):
    """iTransformer (ICLR 2024) inverted variate-token Transformer attending across target & covariates."""

    def __init__(
        self,
        hist_len: int = 168,
        horizon: int = 24,
        n_cov: int = 0,
        n_q: int = 9,
        d_model: int = 64,
        nhead: int = 4,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.n_cov = n_cov
        self.n_q = n_q
        self.target_emb = nn.Linear(hist_len, d_model)
        self.cov_emb = nn.Linear(horizon, d_model) if n_cov > 0 else None
        self.var_pos = nn.Parameter(torch.zeros(1, 1 + n_cov, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128, dropout=0.1, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Linear(d_model, n_q * horizon)

    def forward(self, x_hist: torch.Tensor, x_cov: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_norm, mu, sd = self.revin_norm(x_hist)
        t_tok = self.target_emb(x_norm).unsqueeze(1)  # (B, 1, D)
        if self.cov_emb is not None and x_cov is not None and self.n_cov > 0:
            c_tok = self.cov_emb(x_cov.transpose(1, 2))  # (B, C_f, D)
            tokens = torch.cat([t_tok, c_tok], dim=1)
        else:
            tokens = t_tok
        tokens = tokens + self.var_pos[:, : tokens.size(1), :]
        enc = self.encoder(tokens)
        out = self.head(enc[:, 0, :])
        q_norm = out.view(-1, self.n_q, self.horizon)
        return self.revin_denorm(q_norm, mu, sd)


class _ResMLPBlock(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.net(x) + self.skip(x))


class TiDEQuantile(nn.Module, _RevINMixin):
    """TiDE (TMLR 2023) dense residual encoder-decoder with future covariate projection."""

    def __init__(
        self,
        hist_len: int = 168,
        horizon: int = 24,
        n_cov: int = 0,
        n_q: int = 9,
        hidden_dim: int = 96,
        cov_proj_dim: int = 4,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.n_cov = n_cov
        self.n_q = n_q
        self.cov_proj_dim = cov_proj_dim if n_cov > 0 else 0
        self.cov_proj = nn.Linear(n_cov, self.cov_proj_dim) if n_cov > 0 else None
        enc_in = hist_len + horizon * self.cov_proj_dim
        self.encoder = nn.Sequential(
            _ResMLPBlock(enc_in, hidden_dim, hidden_dim),
            _ResMLPBlock(hidden_dim, hidden_dim, hidden_dim),
        )
        dec_out_per_step = 8
        self.decoder = _ResMLPBlock(hidden_dim, hidden_dim, horizon * dec_out_per_step)
        self.temporal_dec = _ResMLPBlock(dec_out_per_step + self.cov_proj_dim, 32, n_q)
        self.global_skip = nn.Linear(hist_len, n_q * horizon)

    def forward(self, x_hist: torch.Tensor, x_cov: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_norm, mu, sd = self.revin_norm(x_hist)
        bsz = x_norm.size(0)
        if self.cov_proj is not None and x_cov is not None and self.n_cov > 0:
            c_proj = self.cov_proj(x_cov)  # (B, H, P)
            enc_in = torch.cat([x_norm, c_proj.reshape(bsz, -1)], dim=1)
        else:
            c_proj = None
            enc_in = x_norm
        e = self.encoder(enc_in)
        d = self.decoder(e).view(bsz, self.horizon, -1)  # (B, H, 8)
        if c_proj is not None:
            d = torch.cat([d, c_proj], dim=-1)
        q_step = self.temporal_dec(d).transpose(1, 2)  # (B, Q, H)
        skip = self.global_skip(x_norm).view(bsz, self.n_q, self.horizon)
        return self.revin_denorm(q_step + skip, mu, sd)


def _build_model(model_name: str, hist_len: int, horizon: int, n_cov: int, n_q: int) -> nn.Module:
    key = model_name.lower()
    if key == "dlinear":
        return DLinearQuantile(hist_len=hist_len, horizon=horizon, n_cov=n_cov, n_q=n_q)
    if key == "patchtst":
        return PatchTSTQuantile(hist_len=hist_len, horizon=horizon, n_cov=n_cov, n_q=n_q)
    if key == "itransformer":
        return iTransformerQuantile(hist_len=hist_len, horizon=horizon, n_cov=n_cov, n_q=n_q)
    if key == "tide":
        return TiDEQuantile(hist_len=hist_len, horizon=horizon, n_cov=n_cov, n_q=n_q)
    raise ValueError(f"Unknown Tier 2 deep baseline: {model_name}")


def run_deep_baseline_rolling(
    model_name: str,
    ds: EnergyDataset,
    cov_list: List[Dict[str, np.ndarray]],
    has_exog: bool,
    horizon: int = 24,
    delay_hours: int = 27,
    hist_len: int = 168,
    cold_start_days: int = 7,
    retrain_every: int = 30,
    init_epochs: int = 35,
    update_epochs: int = 15,
    batch_size: int = 64,
    seed: int = 42,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Strictly causal online rolling training & inference for Tier 2 Deep Learning models."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    n_days = len(ds.origins)
    n_q = len(TARGET_QUANTILES)
    q_tensor = torch.tensor(TARGET_QUANTILES, dtype=torch.float32, device=dev).view(1, n_q, 1)

    cov_keys = sorted([k for k in cov_list[0].keys() if k not in CALENDAR_KEYS]) if has_exog else []
    n_cov = len(cov_keys)

    x_hist_all = np.stack([_extract_hist_window(ds.contexts[t], hist_len=hist_len) for t in range(n_days)], axis=0)
    if n_cov > 0:
        x_cov_all = np.stack(
            [np.stack([cov_list[t][k][-horizon:].astype(np.float32) for k in cov_keys], axis=1) for t in range(n_days)],
            axis=0,
        )  # (N, H, C_f)
    else:
        x_cov_all = np.zeros((n_days, horizon, 0), dtype=np.float32)

    pts = np.zeros((n_days, horizon), dtype=np.float32)
    qs = np.zeros((n_days, n_q, horizon), dtype=np.float32)

    matured_indices: List[int] = []
    model: Optional[nn.Module] = None
    optimizer: Optional[torch.optim.Optimizer] = None
    cov_mu: Optional[np.ndarray] = None
    cov_sd: Optional[np.ndarray] = None
    scale = max(float(ds.mase_denom), 1e-4)

    lag = int(ds.maturity_lag_days)
    for t in range(n_days):
        m_idx = t - lag
        if m_idx >= 0 and ds.valid_mask[m_idx] and np.all(np.isfinite(ds.observed_targets[m_idx])):
            matured_indices.append(m_idx)

        if len(matured_indices) >= cold_start_days and (model is None or t % retrain_every == 0):
            train_idx = matured_indices[-365:]
            xh_tr = torch.tensor(x_hist_all[train_idx], dtype=torch.float32, device=dev)
            y_tr = torch.tensor(ds.observed_targets[train_idx], dtype=torch.float32, device=dev)
            if n_cov > 0:
                c_raw = x_cov_all[train_idx]
                cov_mu = np.mean(c_raw, axis=(0, 1), keepdims=True)
                cov_sd = np.maximum(np.std(c_raw, axis=(0, 1), keepdims=True), 1e-4)
                c_norm = np.clip((c_raw - cov_mu) / cov_sd, -8.0, 8.0)
                xc_tr = torch.tensor(c_norm, dtype=torch.float32, device=dev)
            else:
                xc_tr = None

            if model is None:
                model = _build_model(model_name, hist_len=hist_len, horizon=horizon, n_cov=n_cov, n_q=n_q).to(dev)
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
                epochs = init_epochs
            else:
                epochs = update_epochs

            model.train()
            n_tr = xh_tr.size(0)
            for _ in range(epochs):
                perm = torch.randperm(n_tr, device=dev)
                for s in range(0, n_tr, batch_size):
                    b = perm[s : s + batch_size]
                    optimizer.zero_grad(set_to_none=True)
                    xc_b = xc_tr[b] if xc_tr is not None else None
                    pred_q = model(xh_tr[b], xc_b)
                    loss = _pinball_loss(pred_q, y_tr[b], q_tensor)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

        if model is not None:
            model.eval()
            with torch.no_grad():
                xh_t = torch.tensor(x_hist_all[t : t + 1], dtype=torch.float32, device=dev)
                if n_cov > 0 and cov_mu is not None and cov_sd is not None:
                    xc_norm = np.clip((x_cov_all[t : t + 1] - cov_mu) / cov_sd, -8.0, 8.0)
                    xc_t = torch.tensor(xc_norm, dtype=torch.float32, device=dev)
                else:
                    xc_t = None
                q_t = model(xh_t, xc_t)[0].detach().cpu().numpy().astype(np.float32)
            q_t = np.sort(q_t, axis=0)
            q_t = _clip_non_neg(q_t, ds.non_negative)
            qs[t] = q_t
            pts[t] = q_t[4]
        else:
            sn = _clip_non_neg(_seasonal_naive_day(ds.contexts[t], horizon=horizon, delay_hours=delay_hours), ds.non_negative)
            z = np.array([-1.2816, -0.8416, -0.5244, -0.2533, 0.0, 0.2533, 0.5244, 0.8416, 1.2816], dtype=np.float32)
            q_t = np.sort(sn[None, :] + (z[:, None] * (0.25 * scale)), axis=0).astype(np.float32)
            q_t = _clip_non_neg(q_t, ds.non_negative)
            qs[t] = q_t
            pts[t] = sn

    elapsed = time.time() - t0
    return pts, qs, elapsed


def run_deep_baseline_full_y1(
    model_name: str,
    ds: EnergyDataset,
    cov_list: List[Dict[str, np.ndarray]],
    split_day: int = 365,
    horizon: int = 24,
    hist_len: int = 168,
    max_epochs: int = 120,
    patience: int = 15,
    batch_size: int = 64,
    seed: int = 42,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Data-rich Year-1 complete offline training -> Year-2 test for Tier 2 Deep Learning models.

    Uses ALL available covariates (exogenous + calendar features) on Year-1 matured days
    (`t <= split_day - 2`, strictly respecting 27h delay before `split_day`), chronological
    80/20 train/val split with early stopping + CosineAnnealingLR, and evaluates on `t >= split_day`.
    """
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    n_days = len(ds.origins)
    n_q = len(TARGET_QUANTILES)
    q_tensor = torch.tensor(TARGET_QUANTILES, dtype=torch.float32, device=dev).view(1, n_q, 1)

    cov_keys = sorted(cov_list[0].keys()) if (cov_list and len(cov_list[0]) > 0) else []
    n_cov = len(cov_keys)

    x_hist_all = np.stack([_extract_hist_window(ds.contexts[t], hist_len=hist_len) for t in range(n_days)], axis=0)
    if n_cov > 0:
        x_cov_all = np.stack(
            [np.stack([cov_list[t][k][-horizon:].astype(np.float32) for k in cov_keys], axis=1) for t in range(n_days)],
            axis=0,
        )
    else:
        x_cov_all = np.zeros((n_days, horizon, 0), dtype=np.float32)

    lag = int(ds.maturity_lag_days)
    matured_y1 = [
        t for t in range(max(0, split_day - lag + 1))
        if ds.valid_mask[t] and np.all(np.isfinite(ds.observed_targets[t]))
    ]
    if len(matured_y1) < 20:
        raise ValueError(f"Insufficient matured Year-1 days ({len(matured_y1)}) for {ds.name}")

    val_n = max(10, int(round(0.2 * len(matured_y1))))
    tr_idx = matured_y1[:-val_n]
    va_idx = matured_y1[-val_n:]

    xh_tr = torch.tensor(x_hist_all[tr_idx], dtype=torch.float32, device=dev)
    y_tr = torch.tensor(ds.observed_targets[tr_idx], dtype=torch.float32, device=dev)
    xh_va = torch.tensor(x_hist_all[va_idx], dtype=torch.float32, device=dev)
    y_va = torch.tensor(ds.observed_targets[va_idx], dtype=torch.float32, device=dev)

    if n_cov > 0:
        c_tr_raw = x_cov_all[tr_idx]
        cov_mu = np.mean(c_tr_raw, axis=(0, 1), keepdims=True)
        cov_sd = np.maximum(np.std(c_tr_raw, axis=(0, 1), keepdims=True), 1e-4)
        xc_tr = torch.tensor(np.clip((c_tr_raw - cov_mu) / cov_sd, -8.0, 8.0), dtype=torch.float32, device=dev)
        xc_va = torch.tensor(np.clip((x_cov_all[va_idx] - cov_mu) / cov_sd, -8.0, 8.0), dtype=torch.float32, device=dev)
    else:
        cov_mu, cov_sd = None, None
        xc_tr, xc_va = None, None

    model = _build_model(model_name, hist_len=hist_len, horizon=horizon, n_cov=n_cov, n_q=n_q).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    best_val = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    no_imp = 0
    n_tr = xh_tr.size(0)

    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(n_tr, device=dev)
        for s in range(0, n_tr, batch_size):
            b = perm[s : s + batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred_q = model(xh_tr[b], xc_tr[b] if xc_tr is not None else None)
            loss = _pinball_loss(pred_q, y_tr[b], q_tensor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(_pinball_loss(model(xh_va, xc_va), y_va, q_tensor).item())
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    pts = np.full((n_days, horizon), np.nan, dtype=np.float32)
    qs = np.full((n_days, n_q, horizon), np.nan, dtype=np.float32)
    te_idx = list(range(split_day, n_days))
    if te_idx:
        with torch.no_grad():
            xh_te = torch.tensor(x_hist_all[te_idx], dtype=torch.float32, device=dev)
            if n_cov > 0 and cov_mu is not None and cov_sd is not None:
                xc_te = torch.tensor(np.clip((x_cov_all[te_idx] - cov_mu) / cov_sd, -8.0, 8.0), dtype=torch.float32, device=dev)
            else:
                xc_te = None
            q_te = model(xh_te, xc_te).detach().cpu().numpy().astype(np.float32)
        q_te = np.sort(q_te, axis=1)
        q_te = _clip_non_neg(q_te, ds.non_negative)
        qs[te_idx] = q_te
        pts[te_idx] = q_te[:, 4, :]

    elapsed = time.time() - t0
    return pts, qs, elapsed
