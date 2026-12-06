"""Strict leakage-free data loader for OPSD energy forecasting benchmark.

Enforces exact clock semantics:
- Forecast origin t is daily 00:00 UTC.
- Horizon H = 24 hours: targets cover [t, t+23h] (hourly interval starts).
- Effective observation delay = 27h (24h publication lag + 3h processing buffer).
  Therefore, at origin t, only observations with timestamp <= t - 28h are visible
  (so the last visible 24h block ends at t - 28h, i.e., day t-2; and the full 24h
  target issued at origin s becomes mature at s + 51h, i.e., available at origin >= s + 3 days).
- Cold-start regime: on evaluation day 0 (2018-01-01), no prior multi-year training
  set is provided; only the most recent 168h (7 days) of visible history is exposed
  as initial context, and visible history grows strictly causally up to max_context (512h).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class EnergyDataset:
    name: str
    unit: str
    non_negative: bool
    origins: np.ndarray            # (N,) datetime64[ns]
    contexts: List[np.ndarray]     # len N, each 1D float32 array (168..512), strictly visible at origin
    targets: np.ndarray            # (N, 24) float32 true targets (NaN if missing)
    valid_mask: np.ndarray         # (N,) bool: True if all 24 target hours are finite
    seasonal_naive: np.ndarray     # (N, 24) float32: last visible same-weekday 24h (7d ago, strictly visible)
    mase_denom: float              # scale denominator from initial 7d visible seasonal diffs (or std fallback)
    # Optional noisy/corrupted feedback for stress test (defaults to targets)
    observed_targets: np.ndarray   # (N, 24) float32: what the online harness observes when labels mature
    maturity_lag_days: int = 3     # origin s target matures before origin s + 3 days (51h <= 72h)


def load_protocol(protocol_path: str | Path) -> dict:
    with open(protocol_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _ffill_context(arr: np.ndarray) -> np.ndarray:
    s = pd.Series(arr, dtype="float64").ffill().bfill()
    return s.to_numpy(dtype=np.float32)


def build_datasets(protocol: dict) -> Dict[str, EnergyDataset]:
    src = Path(os.environ.get("OPSD_CSV_PATH") or protocol["dataset"]["source_path"])
    if not src.exists():
        raise FileNotFoundError(f"OPSD CSV not found at {src}")

    series_cfg = protocol["dataset"]["series"]
    cols = ["utc_timestamp"] + [cfg["column"] for cfg in series_cfg.values()]
    df = pd.read_csv(src, usecols=cols)
    df["utc_timestamp"] = pd.to_datetime(df["utc_timestamp"], utc=True)
    df = df.sort_values("utc_timestamp").set_index("utc_timestamp")

    clk = protocol["forecasting_clock"]
    H = int(clk["horizon_hours"])
    delay_h = int(clk["observation_delay_hours"])
    init_ctx_h = int(clk["context_hours_cold_start_initial"])
    max_ctx_h = int(clk["context_hours_max"])
    eval_start = pd.Timestamp(clk["evaluation_start"])
    eval_end = pd.Timestamp(clk["evaluation_end"])
    origins_idx = pd.date_range(eval_start, eval_end, freq="24h", tz="UTC")

    # Maturity lag in days: origin s target ends at s + 24h, plus 27h delay = s + 51h -> visible at s + 3d (72h)
    maturity_lag_days = int(np.ceil((H + delay_h) / 24.0))

    datasets: Dict[str, EnergyDataset] = {}

    for name, cfg in series_cfg.items():
        col = cfg["column"]
        s = df[col]
        contexts: List[np.ndarray] = []
        targets = np.full((len(origins_idx), H), np.nan, dtype=np.float32)
        seasonal_naive = np.full((len(origins_idx), H), np.nan, dtype=np.float32)

        # Earliest allowed history start for cold-start: 168h before the last visible hour on day 0
        day0_last_visible = origins_idx[0] - pd.Timedelta(hours=delay_h + 1)
        cold_history_floor = day0_last_visible - pd.Timedelta(hours=init_ctx_h - 1)

        for i, origin in enumerate(origins_idx):
            last_vis = origin - pd.Timedelta(hours=delay_h + 1)
            ctx_start = max(cold_history_floor, last_vis - pd.Timedelta(hours=max_ctx_h - 1))
            ctx_slice = s.loc[ctx_start:last_vis].to_numpy(dtype=np.float64)
            contexts.append(_ffill_context(ctx_slice))

            tgt_end = origin + pd.Timedelta(hours=H - 1)
            tgt_slice = s.loc[origin:tgt_end].to_numpy(dtype=np.float32)
            if len(tgt_slice) == H:
                targets[i] = tgt_slice

            # Weekly seasonal naive: 7 days prior (168h before origin). Since 168h > 27h delay, strictly visible!
            sn_start = origin - pd.Timedelta(hours=168)
            sn_end = sn_start + pd.Timedelta(hours=H - 1)
            sn_slice = s.loc[sn_start:sn_end].to_numpy(dtype=np.float32)
            if len(sn_slice) == H:
                seasonal_naive[i] = _ffill_context(sn_slice)

        valid_mask = np.all(np.isfinite(targets), axis=1) & np.all(np.isfinite(seasonal_naive), axis=1)

        # MASE denominator: mean |y_t - y_{t-24}| over initial cold-start context (strictly leakage-free)
        init_ctx = contexts[0]
        diffs = np.abs(init_ctx[24:] - init_ctx[:-24])
        mase_denom = float(np.mean(diffs)) if np.mean(diffs) > 1e-6 else float(np.std(init_ctx) + 1e-6)

        datasets[name] = EnergyDataset(
            name=name,
            unit=cfg["unit"],
            non_negative=bool(cfg["non_negative"]),
            origins=origins_idx.tz_localize(None).to_numpy(),
            contexts=contexts,
            targets=targets,
            valid_mask=valid_mask,
            seasonal_naive=seasonal_naive,
            mase_denom=mase_denom,
            observed_targets=targets.copy(),
            maturity_lag_days=maturity_lag_days,
        )

    # Construct Stress Test: DE_Load_DriftFault (F5 structural drift + F1 transient telemetry spikes)
    st = protocol.get("stress_test")
    if st and st["base_series"] in datasets:
        base = datasets[st["base_series"]]
        drift_day = int(st["drift_start_day"])
        drift_scale = float(st["drift_scale_factor"])
        spike_days = set(int(d) for d in st["fault_spike_days"])
        spike_mult = float(st["fault_spike_multiplier"])

        # True series shifts by +12% from drift_day onwards; telemetry has isolated +45% spikes on spike_days
        # Build hourly shifted/corrupted copy directly from DE_Load series for exact consistency
        col = series_cfg[st["base_series"]]["column"]
        s_true = df[col].copy()
        drift_ts = origins_idx[drift_day]
        s_true.loc[s_true.index >= drift_ts] = s_true.loc[s_true.index >= drift_ts] * drift_scale

        s_obs = s_true.copy()
        for sd in spike_days:
            if 0 <= sd < len(origins_idx):
                sp_start = origins_idx[sd]
                sp_end = sp_start + pd.Timedelta(hours=H - 1)
                s_obs.loc[sp_start:sp_end] = s_obs.loc[sp_start:sp_end] * spike_mult

        day0_last_visible = origins_idx[0] - pd.Timedelta(hours=delay_h + 1)
        cold_history_floor = day0_last_visible - pd.Timedelta(hours=init_ctx_h - 1)

        st_contexts: List[np.ndarray] = []
        st_targets = np.full((len(origins_idx), H), np.nan, dtype=np.float32)
        st_obs_targets = np.full((len(origins_idx), H), np.nan, dtype=np.float32)
        st_sn = np.full((len(origins_idx), H), np.nan, dtype=np.float32)

        for i, origin in enumerate(origins_idx):
            last_vis = origin - pd.Timedelta(hours=delay_h + 1)
            ctx_start = max(cold_history_floor, last_vis - pd.Timedelta(hours=max_ctx_h - 1))
            st_contexts.append(_ffill_context(s_obs.loc[ctx_start:last_vis].to_numpy(dtype=np.float64)))

            tgt_end = origin + pd.Timedelta(hours=H - 1)
            t_slice = s_true.loc[origin:tgt_end].to_numpy(dtype=np.float32)
            o_slice = s_obs.loc[origin:tgt_end].to_numpy(dtype=np.float32)
            if len(t_slice) == H:
                st_targets[i] = t_slice
                st_obs_targets[i] = o_slice

            sn_start = origin - pd.Timedelta(hours=168)
            sn_end = sn_start + pd.Timedelta(hours=H - 1)
            sn_slice = s_obs.loc[sn_start:sn_end].to_numpy(dtype=np.float32)
            if len(sn_slice) == H:
                st_sn[i] = _ffill_context(sn_slice)

        st_valid = np.all(np.isfinite(st_targets), axis=1) & np.all(np.isfinite(st_sn), axis=1)
        datasets[st["name"]] = EnergyDataset(
            name=st["name"],
            unit=base.unit,
            non_negative=base.non_negative,
            origins=base.origins.copy(),
            contexts=st_contexts,
            targets=st_targets,
            valid_mask=st_valid,
            seasonal_naive=st_sn,
            mase_denom=base.mase_denom,
            observed_targets=st_obs_targets,
            maturity_lag_days=maturity_lag_days,
        )

    # Add ETTm2 (Power Transformer Oil Temperature, resampled to 1H, same 27h delay & 7d cold-start clock)
    ett_path_str = os.environ.get("ETTM2_CSV_PATH") or protocol["dataset"].get("ettm2_path")
    if ett_path_str:
        ett_path = Path(ett_path_str)
        if ett_path.exists():
            ett_df = pd.read_csv(ett_path, usecols=["date", "OT"])
            ett_df["date"] = pd.to_datetime(ett_df["date"], utc=True)
            ett_s = ett_df.set_index("date")["OT"].resample("1h").mean()
            # Start evaluation 10 days after series start so initial 168h + 27h delay is strictly available
            ett_start = ett_s.index[0].normalize() + pd.Timedelta(days=10)
            ett_end = ett_s.index[-1].normalize() - pd.Timedelta(days=2)
            ett_origins = pd.date_range(ett_start, ett_end, freq="24h", tz="UTC")

            day0_last = ett_origins[0] - pd.Timedelta(hours=delay_h + 1)
            cold_floor = day0_last - pd.Timedelta(hours=init_ctx_h - 1)

            e_ctxs: List[np.ndarray] = []
            e_tgts = np.full((len(ett_origins), H), np.nan, dtype=np.float32)
            e_sn = np.full((len(ett_origins), H), np.nan, dtype=np.float32)

            for i, origin in enumerate(ett_origins):
                last_vis = origin - pd.Timedelta(hours=delay_h + 1)
                c_start = max(cold_floor, last_vis - pd.Timedelta(hours=max_ctx_h - 1))
                e_ctxs.append(_ffill_context(ett_s.loc[c_start:last_vis].to_numpy(dtype=np.float64)))

                t_slice = ett_s.loc[origin : origin + pd.Timedelta(hours=H - 1)].to_numpy(dtype=np.float32)
                if len(t_slice) == H:
                    e_tgts[i] = t_slice

                sn_start = origin - pd.Timedelta(hours=168)
                sn_slice = ett_s.loc[sn_start : sn_start + pd.Timedelta(hours=H - 1)].to_numpy(dtype=np.float32)
                if len(sn_slice) == H:
                    e_sn[i] = _ffill_context(sn_slice)

            e_valid = np.all(np.isfinite(e_tgts), axis=1) & np.all(np.isfinite(e_sn), axis=1)
            e_init = e_ctxs[0]
            e_diffs = np.abs(e_init[24:] - e_init[:-24])
            e_denom = float(np.mean(e_diffs)) if np.mean(e_diffs) > 1e-6 else float(np.std(e_init) + 1e-6)

            datasets["ETTm2_OT"] = EnergyDataset(
                name="ETTm2_OT",
                unit="degC",
                non_negative=False,
                origins=ett_origins.tz_localize(None).to_numpy(),
                contexts=e_ctxs,
                targets=e_tgts,
                valid_mask=e_valid,
                seasonal_naive=e_sn,
                mase_denom=e_denom,
                observed_targets=e_tgts.copy(),
                maturity_lag_days=maturity_lag_days,
            )

    return datasets


# Country centroids (lat, lon) for strictly deterministic NOAA solar geometry covariates
ASSET_GEO_CENTROIDS: Dict[str, Tuple[float, float]] = {
    "DE": (51.1657, 10.4515),
    "ES": (40.4637, -3.7492),
    "FR": (46.2276, 2.2137),
    "NL": (52.1326, 5.2913),
    "SE": (60.1282, 18.6435),
    "BE": (50.5039, 4.4699),
    "PT": (39.3999, -8.2245),
    "DK": (56.2639, 9.5018),
}

# Strictly excluded non-causal column suffixes (never allowed in future_covariates)
FORBIDDEN_FUTURE_COVARIATE_PATTERNS: Tuple[str, ...] = (
    "_load_forecast_entsoe_transparency",
    "_capacity",
    "_profile",
)


def _noaa_solar_geometry(timestamps_utc: pd.DatetimeIndex, lat_deg: float, lon_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytical NOAA solar elevation (deg), daylight flag (elev >= -6 deg), and clearsky GHI proxy.

    Evaluated at interval midpoint (+30 min). Pure astronomical function of (utc_timestamp, lat, lon).
    """
    mid_ts = timestamps_utc + pd.Timedelta(minutes=30)
    doy = mid_ts.dayofyear.to_numpy(dtype=np.float64)
    hour_mid = mid_ts.hour.to_numpy(dtype=np.float64) + mid_ts.minute.to_numpy(dtype=np.float64) / 60.0

    gamma = 2.0 * np.pi / 365.0 * (doy - 1.0 + (hour_mid - 12.0) / 24.0)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.001480 * np.sin(3.0 * gamma)
    )

    tst = hour_mid * 60.0 + eqtime + 4.0 * lon_deg
    ha = np.radians(tst / 4.0 - 180.0)
    lat_r = np.radians(lat_deg)

    sin_elev = np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * np.cos(ha)
    sin_elev = np.clip(sin_elev, -1.0, 1.0)
    elev_deg = np.degrees(np.arcsin(sin_elev)).astype(np.float32)
    is_daylight = (elev_deg >= -6.0).astype(np.float32)
    clearsky_ghi = np.maximum(0.0, sin_elev).astype(np.float32)
    return elev_deg, is_daylight, clearsky_ghi


def build_deterministic_covariates(
    ds: EnergyDataset,
    asset_category: str,
    horizon: int = 24,
    delay_hours: int = 27,
) -> List[Dict[str, np.ndarray]]:
    """Construct Tier 1 strictly leakage-free deterministic past+future covariates (`Cov_DetFuture`).

    For each origin i with context length T_i, returns a dict mapping feature_name -> 1D float32 array
    of exact length T_i + delay_hours + horizon (zero NaNs, pure function of UTC timestamps & centroid).
    """
    from chrono_harness.fook_ontology import _is_eu_holiday_or_bridge

    total_h = delay_hours + horizon
    prefix = ds.name.split("_")[0]
    use_solar_geo = (asset_category in ("Solar", "Load", "StressTest")) and (prefix in ASSET_GEO_CENTROIDS)
    lat_lon = ASSET_GEO_CENTROIDS.get(prefix)

    # Pre-compute holiday flag per unique calendar date across entire span for speed
    first_origin = pd.Timestamp(ds.origins[0], tz="UTC")
    last_origin = pd.Timestamp(ds.origins[-1], tz="UTC")
    global_start = first_origin - pd.Timedelta(hours=delay_hours + 1 + max(len(c) for c in ds.contexts))
    global_end = last_origin + pd.Timedelta(hours=horizon)
    all_dates = pd.date_range(global_start.normalize(), global_end.normalize(), freq="24h", tz="UTC")
    hol_lookup = {
        d.strftime("%Y-%m-%d"): (1.0 if _is_eu_holiday_or_bridge(np.datetime64(d.strftime("%Y-%m-%d"))) else 0.0)
        for d in all_dates
    }

    cov_list: List[Dict[str, np.ndarray]] = []
    for i, origin_dt64 in enumerate(ds.origins):
        T_i = len(ds.contexts[i])
        origin_ts = pd.Timestamp(origin_dt64, tz="UTC")
        last_vis = origin_ts - pd.Timedelta(hours=delay_hours + 1)
        ctx_start = last_vis - pd.Timedelta(hours=T_i - 1)
        ts_idx = pd.date_range(ctx_start, periods=T_i + total_h, freq="1h", tz="UTC")

        hour = ts_idx.hour.to_numpy(dtype=np.float64)
        dow = ts_idx.dayofweek.to_numpy(dtype=np.float64)
        doy = ts_idx.dayofyear.to_numpy(dtype=np.float64)
        date_strs = ts_idx.strftime("%Y-%m-%d")

        feats: Dict[str, np.ndarray] = {
            "hour_sin": np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32),
            "hour_cos": np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32),
            "dow_sin": np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32),
            "dow_cos": np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32),
            "doy_sin": np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32),
            "doy_cos": np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32),
            "is_weekend": (dow >= 5.0).astype(np.float32),
            "is_eu_holiday": np.array([hol_lookup.get(s, 0.0) for s in date_strs], dtype=np.float32),
        }
        if use_solar_geo and lat_lon is not None:
            elev_deg, is_day, csky = _noaa_solar_geometry(ts_idx, lat_lon[0], lat_lon[1])
            feats["solar_elevation_deg"] = (elev_deg / 90.0).astype(np.float32)
            feats["is_daylight"] = is_day
            feats["clearsky_ghi_proxy"] = csky

        cov_list.append(feats)
    return cov_list


def build_past_only_covariates(
    datasets: Dict[str, EnergyDataset],
    protocol: dict,
) -> Dict[str, List[Dict[str, np.ndarray]]]:
    """Construct Tier 2 strictly causal past-only covariates (`<= last_vis`, length T_i) for sensitivity ablation.

    - OPSD assets: up to 4 GRID_TOPOLOGY neighbor actuals (already strictly `<= last_vis` and causally imputed).
    - ETTm2_OT: 6 transformer load sensors (HUFL, HULL, MUFL, MULL, LUFL, LULL) strictly `<= last_vis`.
    Never included in `future_covariates`.
    """
    from chrono_harness.fook_ontology import GRID_TOPOLOGY

    clk = protocol["forecasting_clock"]
    delay_h = int(clk["observation_delay_hours"])
    init_ctx_h = int(clk["context_hours_cold_start_initial"])
    max_ctx_h = int(clk["context_hours_max"])

    past_only_map: Dict[str, List[Dict[str, np.ndarray]]] = {}

    # Load ETTm2 sensor columns if ETTm2_OT exists
    ett_sensors_df: pd.DataFrame | None = None
    ett_cols = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]
    ett_path_str = os.environ.get("ETTM2_CSV_PATH") or protocol["dataset"].get("ettm2_path")
    if ett_path_str and Path(ett_path_str).exists() and "ETTm2_OT" in datasets:
        raw_ett = pd.read_csv(ett_path_str, usecols=["date"] + ett_cols)
        raw_ett["date"] = pd.to_datetime(raw_ett["date"], utc=True)
        ett_sensors_df = raw_ett.set_index("date")[ett_cols].resample("1h").mean()

    for name, ds in datasets.items():
        N = len(ds.contexts)
        if name == "ETTm2_OT" and ett_sensors_df is not None:
            ett_origins = pd.to_datetime(ds.origins, utc=True)
            day0_last = ett_origins[0] - pd.Timedelta(hours=delay_h + 1)
            cold_floor = day0_last - pd.Timedelta(hours=init_ctx_h - 1)
            po_list: List[Dict[str, np.ndarray]] = []
            for i, origin in enumerate(ett_origins):
                last_vis = origin - pd.Timedelta(hours=delay_h + 1)
                c_start = max(cold_floor, last_vis - pd.Timedelta(hours=max_ctx_h - 1))
                T_i = len(ds.contexts[i])
                d_i: Dict[str, np.ndarray] = {}
                for col in ett_cols:
                    arr = _ffill_context(ett_sensors_df[col].loc[c_start:last_vis].to_numpy(dtype=np.float64))
                    if len(arr) != T_i:
                        arr = np.resize(arr, T_i).astype(np.float32)
                    d_i[f"past_{col}"] = arr
                po_list.append(d_i)
            past_only_map[name] = po_list
        else:
            nbs = [nb for nb in GRID_TOPOLOGY.get(name, []) if nb in datasets][:4]
            po_list = []
            for i in range(N):
                T_i = len(ds.contexts[i])
                d_i = {}
                for nb in nbs:
                    nb_arr = datasets[nb].contexts[i]
                    if len(nb_arr) == T_i:
                        d_i[f"past_nb_{nb}"] = nb_arr.astype(np.float32)
                po_list.append(d_i)
            past_only_map[name] = po_list

    return past_only_map


if __name__ == "__main__":
    proto = load_protocol(Path(__file__).resolve().parent.parent / "protocol.json")
    ds_map = build_datasets(proto)
    for k, ds in ds_map.items():
        print(
            f"{k:18s} | days={len(ds.origins)} | valid={int(ds.valid_mask.sum())} "
            f"| ctx_len=[{len(ds.contexts[0])}..{len(ds.contexts[-1])}] | mase_denom={ds.mase_denom:.2f} {ds.unit}"
        )
