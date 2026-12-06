"""Strict leakage-free data loader for public HuggingFace Energy + Meteorological/NWP Benchmarks.

Loads 12 peer-reviewed public energy forecasting datasets with real operational NWP / meteorological covariates:
1. OpenSTEF/liander2024-energy-forecasting-benchmark (Dutch DSO Liander 2024, 9 nodes):
   - 3 Solar Parks (normalized generation [0, 1] + NWP irradiance/cloud/temp/wind)
   - 3 Wind Parks (normalized generation [0, 1] + NWP wind_speed_10m/80m/dir/pressure/temp)
   - 3 MV Feeders (net load in MW, signed due to distributed PV reverse flow + NWP irradiance/temp/wind)
2. autogluon/fev_datasets (Chronos-2 / ProEnFo / Applied Energy EPF, 3 multi-year 2-year benchmarks):
   - FEV_Solar_Weather (solar_with_weather/1H: 730d + GHI, temp, humidity, wind_speed, clouds_all)
   - FEV_GEFCom14_Load (proenfo_gfc14: ~710d + airtemperature)
   - FEV_EPF_DE_Price  (epf_de: 730d + Ampirion Load Forecast, PV+Wind Forecast)

Enforces identical strict 27h target observation delay (`last_vis = origin - 28h`) and 7d cold-start clock.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from tsfm_eval.data_loader import EnergyDataset, _ffill_context

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

LIANDER_REPO = "OpenSTEF/liander2024-energy-forecasting-benchmark"
FEV_REPO = "autogluon/fev_datasets"

LIANDER_SPECS: List[Tuple[str, str, str, str, bool]] = [
    # (ds_name, category, folder, filename, invert_generation_sign)
    ("Liander_Solar_Westwoud", "Solar", "solar_park", "Within 10 kilometers of Westwoud_normalized.parquet", True),
    ("Liander_Solar_Oosterwolde", "Solar", "solar_park", "Within 15 kilometers of Oosterwolde_normalized.parquet", True),
    ("Liander_Solar_Rotterdam", "Solar", "solar_park", "Within 20 kilometers of Rotterdam_normalized.parquet", True),
    ("Liander_Wind_Dronten", "Wind", "wind_park", "Within 15 kilometers of Dronten_normalized.parquet", True),
    ("Liander_Wind_Opmeer", "Wind", "wind_park", "Within 15 kilometers of Opmeer_normalized.parquet", True),
    ("Liander_Wind_Leeuwarden", "Wind", "wind_park", "Within 20 kilometers of Leeuwarden_normalized.parquet", True),
    ("Liander_Feeder_Edam", "Load", "mv_feeder", "OS Edam.parquet", False),
    ("Liander_Feeder_Eibergen", "Load", "mv_feeder", "OS Eibergen.parquet", False),
    ("Liander_Feeder_Naarden", "Load", "mv_feeder", "OS Naarden.parquet", False),
]

HF_CATEGORY_MAP: Dict[str, str] = {
    **{spec[0]: spec[1] for spec in LIANDER_SPECS},
    "FEV_Solar_Weather": "Solar",
    "FEV_GEFCom14_Load": "Load",
    "FEV_EPF_DE_Price": "Price",
    "FEV_EPF_BE_Price": "Price",
    "FEV_EPF_FR_Price": "Price",
    "FEV_EPF_NP_Price": "Price",
    "ETTh1_OT": "Equipment",
    "ETTh2_OT": "Equipment",
    "Wind_Opmeer_FreezeFault": "StressTest",
    "Solar_Westwoud_SpikeFault": "StressTest",
}


def _add_calendar_feats(ts_idx: pd.DatetimeIndex) -> Dict[str, np.ndarray]:
    from chrono_harness.fook_ontology import _is_eu_holiday_or_bridge

    hour = ts_idx.hour.to_numpy(dtype=np.float64)
    dow = ts_idx.dayofweek.to_numpy(dtype=np.float64)
    doy = ts_idx.dayofyear.to_numpy(dtype=np.float64)
    unique_dates = sorted(set(ts_idx.strftime("%Y-%m-%d")))
    hol_map = {d: (1.0 if _is_eu_holiday_or_bridge(np.datetime64(d)) else 0.0) for d in unique_dates}
    d_strs = ts_idx.strftime("%Y-%m-%d")
    return {
        "hour_sin": np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32),
        "hour_cos": np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32),
        "dow_sin": np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32),
        "dow_cos": np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32),
        "doy_sin": np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32),
        "doy_cos": np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32),
        "is_weekend": (dow >= 5.0).astype(np.float32),
        "is_eu_holiday": np.array([hol_map[s] for s in d_strs], dtype=np.float32),
    }


def _build_rolling_dataset_with_covs(
    name: str,
    unit: str,
    non_negative: bool,
    target_s: pd.Series,
    cov_df: pd.DataFrame,
    origins_idx: pd.DatetimeIndex,
    horizon: int = 24,
    delay_hours: int = 27,
    init_ctx_h: int = 168,
    max_ctx_h: int = 512,
) -> Tuple[EnergyDataset, List[Dict[str, np.ndarray]]]:
    """Slice strictly causal contexts, targets, seasonal naive, and aligned T + total_h NWP covariates."""
    total_h = delay_hours + horizon
    maturity_lag_days = int(np.ceil((horizon + delay_hours) / 24.0))
    day0_last_vis = origins_idx[0] - pd.Timedelta(hours=delay_hours + 1)
    cold_floor = day0_last_vis - pd.Timedelta(hours=init_ctx_h - 1)

    contexts: List[np.ndarray] = []
    targets = np.full((len(origins_idx), horizon), np.nan, dtype=np.float32)
    seasonal_naive = np.full((len(origins_idx), horizon), np.nan, dtype=np.float32)
    cov_list: List[Dict[str, np.ndarray]] = []
    cov_cols = list(cov_df.columns)

    for i, origin in enumerate(origins_idx):
        last_vis = origin - pd.Timedelta(hours=delay_hours + 1)
        ctx_start = max(cold_floor, last_vis - pd.Timedelta(hours=max_ctx_h - 1))
        ctx_idx = pd.date_range(ctx_start, last_vis, freq="1h", tz="UTC")
        ctx_vals = target_s.reindex(ctx_idx).to_numpy(dtype=np.float64)
        ctx_clean = _ffill_context(ctx_vals)
        contexts.append(ctx_clean)

        tgt_idx = pd.date_range(origin, periods=horizon, freq="1h", tz="UTC")
        tgt_vals = target_s.reindex(tgt_idx).to_numpy(dtype=np.float32)
        targets[i] = tgt_vals

        sn_idx = pd.date_range(origin - pd.Timedelta(hours=168), periods=horizon, freq="1h", tz="UTC")
        sn_vals = target_s.reindex(sn_idx).to_numpy(dtype=np.float32)
        if np.any(np.isfinite(sn_vals)):
            seasonal_naive[i] = _ffill_context(sn_vals)

        # Build aligned T_i + total_h deterministic calendar + operational NWP/meteorological covariates
        T_i = len(ctx_clean)
        full_idx = pd.date_range(ctx_start, periods=T_i + total_h, freq="1h", tz="UTC")
        feats = _add_calendar_feats(full_idx)
        sub_cov = cov_df.reindex(full_idx)
        for col in cov_cols:
            arr = sub_cov[col].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                arr = pd.Series(arr).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)
            feats[col] = arr.astype(np.float32)
        cov_list.append(feats)

    valid_mask = np.all(np.isfinite(targets), axis=1) & np.all(np.isfinite(seasonal_naive), axis=1)
    init_ctx = contexts[0]
    diffs = np.abs(init_ctx[24:] - init_ctx[:-24])
    mase_denom = float(np.mean(diffs)) if float(np.mean(diffs)) > 1e-6 else float(np.std(init_ctx) + 1e-6)

    ds = EnergyDataset(
        name=name,
        unit=unit,
        non_negative=non_negative,
        origins=origins_idx.tz_localize(None).to_numpy(),
        contexts=contexts,
        targets=targets,
        valid_mask=valid_mask,
        seasonal_naive=seasonal_naive,
        mase_denom=mase_denom,
        observed_targets=targets.copy(),
        maturity_lag_days=maturity_lag_days,
    )
    return ds, cov_list


def _hf_get(repo_id: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(repo_id, filename, repo_type="dataset", local_files_only=True)
    except Exception:
        return hf_hub_download(repo_id, filename, repo_type="dataset")


def build_hf_energy_nwp_datasets(
    horizon: int = 24,
    delay_hours: int = 27,
    init_ctx_h: int = 168,
    max_ctx_h: int = 512,
    max_eval_days: int = 730,
) -> Tuple[Dict[str, EnergyDataset], Dict[str, List[Dict[str, np.ndarray]]]]:
    """Download (cached in HF Hub cache) and build all 12 public HF Energy + NWP datasets."""
    datasets: Dict[str, EnergyDataset] = {}
    covs_map: Dict[str, List[Dict[str, np.ndarray]]] = {}

    # ------------------------------------------------------------------
    # 1. OpenSTEF / Liander 2024 (9 real Dutch DSO nodes + operational NWP)
    # ------------------------------------------------------------------
    for ds_name, cat, folder, fname, invert_gen in LIANDER_SPECS:
        p_load = _hf_get(LIANDER_REPO, f"load_measurements/{folder}/{fname}")
        p_wf = _hf_get(LIANDER_REPO, f"weather_forecasts/{folder}/{fname}")

        df_l = pd.read_parquet(p_load)
        df_l["timestamp"] = pd.to_datetime(df_l["timestamp"], utc=True)
        s_1h = df_l.set_index("timestamp")["load"].sort_index().resample("1h").mean()

        if invert_gen:
            # Generation injection is stored negative [-1, 0]; invert to [0, 1] normalized power
            s_1h = (-s_1h).clip(lower=0.0)
            unit = "p.u."
            non_neg = True
        else:
            # MV feeder net load in Watts -> convert to MW (can be negative under reverse PV flow)
            s_1h = s_1h / 1e6
            unit = "MW"
            non_neg = False

        df_wf = pd.read_parquet(p_wf)
        df_wf.index = pd.to_datetime(df_wf.index, utc=True)
        df_wf = df_wf.sort_index().resample("1h").mean()

        # Select domain-relevant operational NWP covariates (keep <= 8 channels so total + 8 cal <= 17 <= 32)
        if cat == "Solar":
            nwp_cols = [c for c in ["shortwave_radiation", "direct_radiation", "diffuse_radiation", "cloud_cover", "temperature_2m", "wind_speed_10m"] if c in df_wf.columns]
        elif cat == "Wind":
            nwp_cols = [c for c in ["wind_speed_80m", "wind_speed_10m", "wind_direction_10m", "surface_pressure", "temperature_2m", "relative_humidity_2m"] if c in df_wf.columns]
        else:
            nwp_cols = [c for c in ["temperature_2m", "shortwave_radiation", "cloud_cover", "wind_speed_10m", "relative_humidity_2m"] if c in df_wf.columns]
        cov_df = df_wf[nwp_cols]

        start_ts = s_1h.index[0].normalize() + pd.Timedelta(days=10)
        end_ts = min(s_1h.index[-1], cov_df.index[-1]).normalize() - pd.Timedelta(days=2)
        origins_idx = pd.date_range(start_ts, end_ts, freq="24h", tz="UTC")
        if len(origins_idx) > max_eval_days:
            origins_idx = origins_idx[-max_eval_days:]

        ds, clist = _build_rolling_dataset_with_covs(
            ds_name, unit, non_neg, s_1h, cov_df, origins_idx,
            horizon=horizon, delay_hours=delay_hours, init_ctx_h=init_ctx_h, max_ctx_h=max_ctx_h,
        )
        datasets[ds_name] = ds
        covs_map[ds_name] = clist

    # ------------------------------------------------------------------
    # 2. autogluon/fev_datasets: solar_with_weather (1H), proenfo_gfc14, epf_de
    # ------------------------------------------------------------------
    fev_specs = [
        (
            "FEV_Solar_Weather", "MW", True,
            "solar_with_weather/1H/train-00000-of-00001.parquet",
            ["global_horizontal_irradiance", "temp", "humidity", "wind_speed", "clouds_all"],
        ),
        (
            "FEV_GEFCom14_Load", "MW", True,
            "proenfo_gfc14/train-00000-of-00001.parquet",
            ["airtemperature"],
        ),
        (
            "FEV_EPF_DE_Price", "EUR/MWh", False,
            "epf_de/train-00000-of-00001.parquet",
            ["Ampirion Load Forecast", "PV+Wind Forecast"],
        ),
    ]
    for ds_name, unit, non_neg, rel_path, cov_cols in fev_specs:
        pf = _hf_get(FEV_REPO, rel_path)
        row0 = pd.read_parquet(pf).iloc[0]
        ts = pd.to_datetime(row0["timestamp"], utc=True)
        tgt = pd.Series(np.asarray(row0["target"], dtype=np.float64), index=ts).sort_index()
        tgt = tgt[~tgt.index.duplicated(keep="first")].resample("1h").mean()

        cov_dict = {}
        for c in cov_cols:
            sc = pd.Series(np.asarray(row0[c], dtype=np.float64), index=ts).sort_index()
            cov_dict[c.replace(" ", "_").replace("+", "_")] = sc[~sc.index.duplicated(keep="first")].resample("1h").mean()
        cov_df = pd.DataFrame(cov_dict)

        end_ts = tgt.index[-1].normalize() - pd.Timedelta(days=2)
        min_start = tgt.index[0].normalize() + pd.Timedelta(days=10)
        start_ts = max(min_start, end_ts - pd.Timedelta(days=max_eval_days - 1))
        origins_idx = pd.date_range(start_ts, end_ts, freq="24h", tz="UTC")

        ds, clist = _build_rolling_dataset_with_covs(
            ds_name, unit, non_neg, tgt, cov_df, origins_idx,
            horizon=horizon, delay_hours=delay_hours, init_ctx_h=init_ctx_h, max_ctx_h=max_ctx_h,
        )
        datasets[ds_name] = ds
        covs_map[ds_name] = clist

    return datasets, covs_map


def _inject_fault_stress_dataset(
    base_ds: EnergyDataset,
    new_name: str,
    fault_mode: str = "freeze_and_spike",
    seed: int = 42,
) -> EnergyDataset:
    """Create a strictly causal fault-governance stress dataset (clean ground-truth `targets`,
    fault-corrupted visible `contexts` and `observed_targets`)."""
    rng = np.random.default_rng(seed)
    N = len(base_ds.origins)
    obs_tgt = base_ds.targets.copy()
    ctxs = [c.copy() for c in base_ds.contexts]
    scale = max(float(np.nanstd(base_ds.targets)), float(base_ds.mase_denom), 0.1)

    # Inject 6 realistic multi-day fault episodes spaced across the year
    fault_days = [d for d in range(45, N - 15, max(45, N // 7))][:6]
    for fd in fault_days:
        if fault_mode == "freeze_and_spike":
            # Corrupt observed target on day fd (flatline freeze) and subsequent visible contexts
            freeze_val = float(np.nanmedian(base_ds.targets[max(0, fd - 1)]))
            obs_tgt[fd] = freeze_val
            for dt in range(2, 10):
                t_idx = fd + dt
                if t_idx < N:
                    c = ctxs[t_idx]
                    # Inject flatline freeze or extreme spike strictly in past visible window
                    end_pos = len(c) - (dt - 2) * 24
                    start_pos = max(0, end_pos - 24)
                    if end_pos > start_pos + 12:
                        if fd % 2 == 0:
                            c[start_pos:end_pos] = freeze_val
                        else:
                            c[start_pos:end_pos] += 4.5 * scale
        else:
            # Telemetry spike bursts (e.g. Solar inverter/meter glitch)
            obs_tgt[fd, 10:15] += 5.0 * scale
            for dt in range(2, 8):
                t_idx = fd + dt
                if t_idx < N:
                    c = ctxs[t_idx]
                    end_pos = len(c) - (dt - 2) * 24
                    start_pos = max(0, end_pos - 6)
                    if end_pos > start_pos + 2:
                        c[start_pos:end_pos] += 5.0 * scale

    return EnergyDataset(
        name=new_name,
        unit=base_ds.unit,
        non_negative=base_ds.non_negative,
        origins=base_ds.origins.copy(),
        contexts=ctxs,
        targets=base_ds.targets.copy(),          # Clean true targets for honest evaluation!
        valid_mask=base_ds.valid_mask.copy(),
        seasonal_naive=base_ds.seasonal_naive.copy(),
        mase_denom=base_ds.mase_denom,
        observed_targets=obs_tgt,                # Corrupted observed telemetry!
        maturity_lag_days=base_ds.maturity_lag_days,
    )


def build_expanded_phase5_hf_datasets(
    horizon: int = 24,
    delay_hours: int = 27,
    init_ctx_h: int = 168,
    max_ctx_h: int = 512,
    max_eval_days: int = 730,
) -> Tuple[Dict[str, EnergyDataset], Dict[str, List[Dict[str, np.ndarray]]]]:
    """Build all 19 HF/Expanded public datasets (12 base + 3 EPF Price + 2 ETT Equipment + 2 Fault Stress)."""
    datasets, covs_map = build_hf_energy_nwp_datasets(
        horizon=horizon, delay_hours=delay_hours, init_ctx_h=init_ctx_h, max_ctx_h=max_ctx_h, max_eval_days=max_eval_days
    )

    # 1. Additional 3 European Spot Price markets from autogluon/fev_datasets (real exogenous Load+Gen/Wind)
    extra_epf = [
        ("FEV_EPF_BE_Price", "EUR/MWh", False, "epf_be/train-00000-of-00001.parquet", ["Generation forecast", "System load forecast"]),
        ("FEV_EPF_FR_Price", "EUR/MWh", False, "epf_fr/train-00000-of-00001.parquet", ["Generation forecast", "System load forecast"]),
        ("FEV_EPF_NP_Price", "EUR/MWh", False, "epf_np/train-00000-of-00001.parquet", ["Grid load forecast", "Wind power forecast"]),
    ]
    for ds_name, unit, non_neg, rel_path, cov_cols in extra_epf:
        pf = _hf_get(FEV_REPO, rel_path)
        row0 = pd.read_parquet(pf).iloc[0]
        ts = pd.to_datetime(row0["timestamp"], utc=True)
        tgt = pd.Series(np.asarray(row0["target"], dtype=np.float64), index=ts).sort_index()
        tgt = tgt[~tgt.index.duplicated(keep="first")].resample("1h").mean()

        cov_dict = {}
        for c in cov_cols:
            sc = pd.Series(np.asarray(row0[c], dtype=np.float64), index=ts).sort_index()
            cov_dict[c.replace(" ", "_").replace("+", "_")] = sc[~sc.index.duplicated(keep="first")].resample("1h").mean()
        cov_df = pd.DataFrame(cov_dict)

        end_ts = tgt.index[-1].normalize() - pd.Timedelta(days=2)
        min_start = tgt.index[0].normalize() + pd.Timedelta(days=10)
        start_ts = max(min_start, end_ts - pd.Timedelta(days=max_eval_days - 1))
        origins_idx = pd.date_range(start_ts, end_ts, freq="24h", tz="UTC")
        ds, clist = _build_rolling_dataset_with_covs(
            ds_name, unit, non_neg, tgt, cov_df, origins_idx,
            horizon=horizon, delay_hours=delay_hours, init_ctx_h=init_ctx_h, max_ctx_h=max_ctx_h,
        )
        datasets[ds_name] = ds
        covs_map[ds_name] = clist

    # 2. Additional 2 Equipment Transformer Oil Temperature benchmarks (ETTh1_OT, ETTh2_OT)
    pf_ett = _hf_get(FEV_REPO, "ETT/1H/train-00000-of-00001.parquet")
    df_ett = pd.read_parquet(pf_ett)
    for row_idx, ds_name in [(0, "ETTh1_OT"), (1, "ETTh2_OT")]:
        row = df_ett.iloc[row_idx]
        ts = pd.to_datetime(row["timestamp"], utc=True)
        tgt = pd.Series(np.asarray(row["OT"], dtype=np.float64), index=ts).sort_index()
        tgt = tgt[~tgt.index.duplicated(keep="first")].resample("1h").mean()
        # Equipment OT: calendar only (no future-unknown load covariates -> strictly causal!)
        cov_df = pd.DataFrame(index=tgt.index)
        end_ts = tgt.index[-1].normalize() - pd.Timedelta(days=2)
        min_start = tgt.index[0].normalize() + pd.Timedelta(days=10)
        start_ts = max(min_start, end_ts - pd.Timedelta(days=max_eval_days - 1))
        origins_idx = pd.date_range(start_ts, end_ts, freq="24h", tz="UTC")
        ds, clist = _build_rolling_dataset_with_covs(
            ds_name, "degC", False, tgt, cov_df, origins_idx,
            horizon=horizon, delay_hours=delay_hours, init_ctx_h=init_ctx_h, max_ctx_h=max_ctx_h,
        )
        datasets[ds_name] = ds
        covs_map[ds_name] = clist

    # 3. Additional 2 Operational Fault Stress Tests (Wind Freeze+Spike, Solar Spike)
    datasets["Wind_Opmeer_FreezeFault"] = _inject_fault_stress_dataset(
        datasets["Liander_Wind_Opmeer"], "Wind_Opmeer_FreezeFault", fault_mode="freeze_and_spike", seed=101
    )
    covs_map["Wind_Opmeer_FreezeFault"] = covs_map["Liander_Wind_Opmeer"]

    datasets["Solar_Westwoud_SpikeFault"] = _inject_fault_stress_dataset(
        datasets["Liander_Solar_Westwoud"], "Solar_Westwoud_SpikeFault", fault_mode="spike", seed=202
    )
    covs_map["Solar_Westwoud_SpikeFault"] = covs_map["Liander_Solar_Westwoud"]

    return datasets, covs_map


if __name__ == "__main__":
    ds_map, cov_map = build_hf_energy_nwp_datasets()
    for k, ds in ds_map.items():
        n_cov = len(cov_map[k][0])
        print(
            f"{k:26s} | days={len(ds.origins):3d} | valid={int(ds.valid_mask.sum()):3d} "
            f"| mase_denom={ds.mase_denom:7.3f} {ds.unit:7s} | n_cov={n_cov:2d}"
        )
