"""Shared causal evaluation metrics, pinball CRPS, and exogenous feature helpers."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

Q_LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float64)

CALENDAR_KEYS = {
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "doy_sin", "doy_cos", "is_weekend", "is_eu_holiday",
}

CATEGORY_MAP = {
    "DE_Load": "Load", "ES_Load": "Load", "FR_Load": "Load", "NL_Load": "Load", "SE_Load": "Load",
    "DE_Wind": "Wind", "DK_Wind": "Wind", "DE_Wind_Offshore": "Wind",
    "DE_Solar": "Solar", "BE_Solar": "Solar", "PT_Solar": "Solar",
    "DK_1_Price": "Price", "SE_3_Price": "Price",
    "ETTm2_OT": "Equipment", "DE_Load_DriftFault": "StressTest",
}

REAL_DATASETS = [k for k, v in CATEGORY_MAP.items() if v != "StressTest"]


def _rel_gain(ref: np.ndarray | float, cand: np.ndarray | float) -> float:
    r = float(np.mean(ref))
    c = float(np.mean(cand))
    return (r - c) / (r + 1e-9) * 100.0


def compute_crps_pinball(y_true: np.ndarray, q_pred: np.ndarray) -> float:
    """Mean weighted pinball loss (standard CRPS approximation over 0.1..0.9 quantiles)."""
    diff = y_true[:, None, :] - q_pred.astype(np.float64)
    ql = Q_LEVELS[None, :, None]
    pinball = np.maximum(ql * diff, (ql - 1.0) * diff)
    return float(2.0 * np.mean(pinball))


def _extract_future_nwp_arrays(
    cov_list: List[Dict[str, np.ndarray]],
    horizon: int = 24,
) -> Tuple[List[np.ndarray], Optional[List[np.ndarray]]]:
    """Extract (24, C) non-calendar NWP covariate matrices and optional (24,) irradiance vector."""
    all_keys = sorted(cov_list[0].keys())
    nwp_keys = [k for k in all_keys if k not in CALENDAR_KEYS]
    irr_key = None
    for cand in ("shortwave_radiation", "global_horizontal_irradiance", "direct_radiation"):
        if cand in nwp_keys:
            irr_key = cand
            break

    nwp_mats: List[np.ndarray] = []
    irr_list: Optional[List[np.ndarray]] = [] if irr_key is not None else None
    for d in cov_list:
        if nwp_keys:
            mat = np.column_stack([d[k][-horizon:] for k in nwp_keys]).astype(np.float32)
        else:
            mat = np.zeros((horizon, 0), dtype=np.float32)
        nwp_mats.append(mat)
        if irr_list is not None and irr_key is not None:
            irr_list.append(d[irr_key][-horizon:].astype(np.float32))
    return nwp_mats, irr_list


def _extract_future_nwp_dicts(
    cov_list: List[Dict[str, np.ndarray]],
    horizon: int = 24,
) -> Tuple[List[Dict[str, np.ndarray]], List[str]]:
    all_keys = sorted(cov_list[0].keys())
    nwp_keys = [k for k in all_keys if k not in CALENDAR_KEYS]
    out: List[Dict[str, np.ndarray]] = []
    for d in cov_list:
        out.append({k: d[k][-horizon:].astype(np.float32) for k in nwp_keys})
    return out, nwp_keys


def _compute_matured_zscores(
    datasets: Dict,
    ref_preds: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
) -> Dict[str, np.ndarray]:
    z_map: Dict[str, np.ndarray] = {}
    for name, ds in datasets.items():
        pt = ref_preds[name][0]
        n_days = len(ds.origins)
        z_arr = np.zeros(n_days, dtype=np.float64)
        hist_e: List[float] = []
        for t in range(n_days):
            s = t - ds.maturity_lag_days
            if s >= 0 and np.all(np.isfinite(ds.observed_targets[s])):
                err = float(np.mean(np.abs(ds.observed_targets[s] - pt[s])))
                if len(hist_e) >= 10:
                    mu = float(np.mean(hist_e[-30:]))
                    sd = float(np.std(hist_e[-30:])) + 1e-6
                    z_arr[t] = (err - mu) / sd
                hist_e.append(err)
        z_map[name] = z_arr
    return z_map


def _eval_metrics(
    ds,
    pred_pt: np.ndarray,
    pred_q: np.ndarray,
    ref_pt: np.ndarray,
) -> Dict[str, float]:
    """Compute causal MASE, Gain%, CRPS, active-hour CovGap80, Winkler80, and phase splits."""
    vm = ds.valid_mask
    y = ds.targets[vm]
    p = pred_pt[vm]
    q = pred_q[vm]
    r = ref_pt[vm]

    mae = float(np.mean(np.abs(y - p)))
    ref_mae = float(np.mean(np.abs(y - r)))
    mase = mae / max(ds.mase_denom, 1e-6)
    gain = _rel_gain(ref_mae, mae)
    crps = float(compute_crps_pinball(y, q) / max(ds.mase_denom, 1e-6))

    active = np.abs(y) > 1e-3
    if np.any(active):
        ya = y[active]
        lo = q[:, 0, :][active]
        hi = q[:, -1, :][active]
        cov80 = float(np.mean((ya >= lo) & (ya <= hi)))
        alpha = 0.20
        winkler = (
            (hi - lo)
            + (2.0 / alpha) * np.maximum(lo - ya, 0.0)
            + (2.0 / alpha) * np.maximum(ya - hi, 0.0)
        )
        winkler_norm = float(np.mean(winkler) / max(ds.mase_denom, 1e-6))
    else:
        cov80 = 0.80
        winkler_norm = 0.0

    n_v = len(y)
    split_cm = min(60, n_v)
    cold_mae = float(np.mean(np.abs(y[:split_cm] - p[:split_cm])))
    cold_ref = float(np.mean(np.abs(y[:split_cm] - r[:split_cm])))
    cold_gain = _rel_gain(cold_ref, cold_mae)
    if n_v > 60:
        mat_mae = float(np.mean(np.abs(y[60:] - p[60:])))
        mat_ref = float(np.mean(np.abs(y[60:] - r[60:])))
        mat_gain = _rel_gain(mat_ref, mat_mae)
    else:
        mat_gain = np.nan

    if n_v >= 500:
        y1_gain = _rel_gain(float(np.mean(np.abs(y[:365] - r[:365]))), float(np.mean(np.abs(y[:365] - p[:365]))))
        y2_gain = _rel_gain(float(np.mean(np.abs(y[365:] - r[365:]))), float(np.mean(np.abs(y[365:] - p[365:]))))
    else:
        y1_gain = np.nan
        y2_gain = np.nan

    return {
        "MAE": mae,
        "MASE": mase,
        "Gain_vs_Ref_pct": gain,
        "CRPS_Norm": crps,
        "Active_CovGap80": abs(cov80 - 0.80),
        "Winkler80_Norm": winkler_norm,
        "Cold60_Gain_pct": cold_gain,
        "Mature_Gain_pct": mat_gain,
        "Y1_Gain_pct": y1_gain,
        "Y2_Gain_pct": y2_gain,
    }
