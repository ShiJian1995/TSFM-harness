"""FOOK: Forecasting Operations Ontology Kernel (Lightweight Formal Ontology + 4-Layer Probes).

Implements:
1. Domain entities & cross-asset spatial topology (e.g., European grid adjacency in OPSD).
2. Explicit relational triples:
   AnomalyPhenomenon --[indicates]--> FailureMode (F1..F6 / Unobservable)
   FailureMode --[allows / forbids]--> MaintenanceAction
   PrecheckFailure --[prunes / redirects]--> ReplanAction
3. Four deterministic read-only diagnostic probes:
   - Probe 1: Data & Clock integrity (MAD spikes, stale/flat values, missingness)
   - Probe 2: Spatial Neighbor Topology synchronization (local vs regional co-movement)
   - Probe 3: Temporal Residual Structure (persistent bias, holiday/calendar mismatch, post-action harm F6)
   - Probe 4: Multi-Backbone Epistemic Disagreement & Information Deficit decomposition
4. Ontology-Compiled Dynamic Action Mask (Action Space Pruning + Open-World Abstention).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Formal Ontology Definitions (Entities, Topology, Triples)
# ---------------------------------------------------------------------------

GRID_TOPOLOGY: Dict[str, List[str]] = {
    "DE_Load": ["FR_Load", "NL_Load", "SE_Load", "ES_Load"],
    "ES_Load": ["FR_Load", "DE_Load"],
    "FR_Load": ["DE_Load", "ES_Load", "NL_Load"],
    "NL_Load": ["DE_Load", "FR_Load"],
    "SE_Load": ["DE_Load", "NL_Load"],
    "DE_Load_DriftFault": ["FR_Load", "NL_Load", "SE_Load"],
    "DE_Wind": ["DK_Wind", "DE_Wind_Offshore"],
    "DK_Wind": ["DE_Wind", "DE_Wind_Offshore"],
    "DE_Wind_Offshore": ["DE_Wind", "DK_Wind"],
    "DE_Solar": ["BE_Solar", "PT_Solar"],
    "BE_Solar": ["DE_Solar", "PT_Solar"],
    "PT_Solar": ["BE_Solar", "DE_Solar"],
    "DK_1_Price": ["SE_3_Price"],
    "SE_3_Price": ["DK_1_Price"],
    "ETTm2_OT": [],
}

ASSET_PHYSICS: Dict[str, Dict[str, float | bool | str]] = {
    "Load": {"non_negative": True, "night_zero": False, "max_hourly_ramp_ratio": 0.35},
    "Wind": {"non_negative": True, "night_zero": False, "max_hourly_ramp_ratio": 0.55},
    "Solar": {"non_negative": True, "night_zero": True, "max_hourly_ramp_ratio": 0.70},
    "Price": {"non_negative": False, "night_zero": False, "max_hourly_ramp_ratio": 2.50},
    "Equipment": {"non_negative": False, "night_zero": False, "max_hourly_ramp_ratio": 0.30},
}

# All atomic governed actions registered in FOOK (no arbitrary code generation)
ALL_ACTIONS: List[str] = [
    "L0_Frozen_C2",            # Safe frozen Chronos-2 baseline
    "L0_Frozen_TFM3",          # Safe frozen TimesFM-3.0 baseline
    "L1_Sanitized_Route",      # MAD spike-cleaned context / outlier-shielded routing
    "L1_MultiYear_Recall",     # Cross-year same-season / same-weekday episodic residual recall
    "L2_SafeAnchor",           # Statistically-gated conservative 2-TSFM anchor (C2 + TFM30)
    "L2_Trim3_Ensemble",       # Strict outlier-trimmed 3-TSFM ensemble
    "L3_Bias_Calibrated",      # Conservative matured EMA bias calibration on safe anchor
]

# Explicit Ontology Triples: AnomalyPhenomenon -> (FailureMode, AllowedActions, ForbiddenActions)
PHENOMENON_ONTOLOGY: Dict[str, Dict[str, object]] = {
    "Normal_Stationary": {
        "failure_mode": "None",
        "allowed": ["L2_SafeAnchor", "L2_Trim3_Ensemble", "L1_MultiYear_Recall", "L0_Frozen_C2", "L0_Frozen_TFM3"],
        "forbidden": ["L3_Bias_Calibrated"],
    },
    "Isolated_Telemetry_Spike": {
        "failure_mode": "F1_Observation_Corruption",
        "allowed": ["L1_Sanitized_Route", "L2_SafeAnchor", "L0_Frozen_TFM3", "L0_Frozen_C2"],
        "forbidden": ["L3_Bias_Calibrated"],  # Hard forbid calibrating on corrupted spikes!
    },
    "Persistent_Bias_Shift": {
        "failure_mode": "F5_Structural_Drift",
        "allowed": ["L3_Bias_Calibrated", "L2_SafeAnchor", "L1_MultiYear_Recall", "L0_Frozen_TFM3", "L0_Frozen_C2"],
        "forbidden": [],
    },
    "Calendar_Seasonal_Mismatch": {
        "failure_mode": "F2_F3_Coverage_Calendar_Gap",
        "allowed": ["L1_MultiYear_Recall", "L2_SafeAnchor", "L2_Trim3_Ensemble", "L0_Frozen_TFM3", "L0_Frozen_C2"],
        "forbidden": ["L3_Bias_Calibrated"],  # Do not mistake a holiday drop for permanent bias!
    },
    "Backbone_Disagreement": {
        "failure_mode": "F3_Model_Regime_Mismatch",
        "allowed": ["L2_SafeAnchor", "L0_Frozen_C2", "L0_Frozen_TFM3", "L2_Trim3_Ensemble"],
        "forbidden": ["L3_Bias_Calibrated"],
    },
    "Post_Maintenance_Harm": {
        "failure_mode": "F6_Maintenance_Harm",
        "allowed": ["L2_SafeAnchor", "L0_Frozen_C2", "L0_Frozen_TFM3"],
        "forbidden": ["L3_Bias_Calibrated", "L1_MultiYear_Recall"],
    },
    "Unobservable_Info_Deficit": {
        "failure_mode": "F4_Unobservable_Exogenous_Gap",
        "allowed": ["L2_SafeAnchor", "L0_Frozen_TFM3", "L0_Frozen_C2"],  # Conservative abstention
        "forbidden": ["L3_Bias_Calibrated"],
    },
}

# Re-planning pruning edges when Pre-Release Verifier fails
REPLAN_PRUNE_RULES: Dict[str, List[str]] = {
    "backtest_degraded": ["L3_Bias_Calibrated", "L1_MultiYear_Recall"],
    "physics_violation": ["L3_Bias_Calibrated"],
    "high_worst_day_risk": ["L3_Bias_Calibrated", "L2_Trim3_Ensemble"],
}


@dataclass
class ProbeReport:
    day_idx: int
    phenomenon: str
    failure_mode: str
    spike_detected: bool
    neighbor_sync_anomaly: bool
    persistent_bias_score: float
    backbone_disagreement: float
    epistemic_ratio: float
    info_deficit_alert: bool
    is_special_calendar: bool
    has_multiyear_match: bool
    need_intervention: bool
    confidence: float
    legal_actions: List[str]
    forbidden_actions: List[str]
    summary_text: str


def _gregorian_easter_date(year: int) -> Tuple[int, int]:
    """Meeus/Jones/Butcher Gregorian Easter Computus -> (month, day)."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return month, day


def _is_eu_holiday_or_bridge(origin_dt64: np.datetime64) -> bool:
    """Deterministic calendar indicator (fixed pan-EU holidays + Gregorian Easter Computus)."""
    s = str(origin_dt64)[:10]  # YYYY-MM-DD
    year = int(s[:4])
    mmdd = s[5:]
    major_dates = {
        "01-01", "01-02", "01-06", "05-01", "12-24", "12-25", "12-26", "12-31",
    }
    if mmdd in major_dates:
        return True
    # Movable Christian/pan-EU holidays derived from Easter Sunday
    em, ed = _gregorian_easter_date(year)
    easter_dt = np.datetime64(f"{year:04d}-{em:02d}-{ed:02d}")
    cur_dt = np.datetime64(s)
    delta_days = int((cur_dt - easter_dt) / np.timedelta64(1, "D"))
    # Good Friday (-2), Easter Monday (+1), Ascension Day (+39), Whit Monday (+50)
    return delta_days in (-2, 1, 39, 50)


def compute_night_zero_mask(
    context: np.ndarray,
    physics: Dict[str, float | bool | str],
    delay_hours: int = 27,
) -> np.ndarray:
    """Strictly causal context-driven Solar.night_zero mask for hours 0..23 UTC.

    Marks UTC hour h as night-zero iff over the trailing 7 visible days in `context`
    (>= 5 samples at hour h), max(vals) <= 1e-4.
    """
    mask = np.zeros(24, dtype=bool)
    if not bool(physics.get("night_zero", False)):
        return mask
    tail = context[-168:] if len(context) >= 168 else context
    n = len(tail)
    if n < 24:
        return mask
    # At origin 00:00 UTC, last_vis = origin - (delay_hours + 1)h
    last_vis_hour = (-(delay_hours + 1)) % 24
    hours = (last_vis_hour - np.arange(n - 1, -1, -1)) % 24
    for h in range(24):
        vals = tail[hours == h]
        if len(vals) >= 5 and float(np.max(vals)) <= 1e-4:
            mask[h] = True
    return mask


def apply_solar_night_zero(
    pred_pt: np.ndarray,
    pred_q: Optional[np.ndarray],
    night_mask: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Apply deterministic night_zero mask to point and quantile forecasts."""
    if night_mask is None or not np.any(night_mask):
        return pred_pt, pred_q
    pt_out = pred_pt.copy()
    pt_out[night_mask] = 0.0
    if pred_q is not None:
        q_out = pred_q.copy()
        q_out[:, night_mask] = 0.0
        return pt_out, q_out
    return pt_out, None


def _partition_utc_day_blocks(
    context: np.ndarray,
    delay_hours: int = 27,
) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """Partition context (ending at last_vis = origin - (delay_hours+1)h) into aligned UTC-day blocks.

    Returns:
        block_slices: list of (start_idx, end_idx) for blocks b = 0 .. B-1
        block_medians: 1D float64 array of length B
    """
    n = len(context)
    # Trailing partial UTC day length: for delay_hours=27, last_vis is 20:00 UTC -> 21 hours [00..20]
    trail_len = ((24 - (delay_hours + 1)) % 24) + 1
    if n < trail_len:
        return [], np.array([], dtype=np.float64)
    prefix_len = n - trail_len
    n_full = prefix_len // 24
    offset = prefix_len - n_full * 24

    slices: List[Tuple[int, int]] = []
    meds: List[float] = []
    for b in range(n_full):
        s = offset + b * 24
        e = s + 24
        slices.append((s, e))
        meds.append(float(np.median(context[s:e])))
    # Trailing partial block (21h)
    s_tr = offset + n_full * 24
    slices.append((s_tr, n))
    meds.append(float(np.median(context[s_tr:n])))
    return slices, np.asarray(meds, dtype=np.float64)


def _block_ref_value(L: np.ndarray, b: int) -> float:
    """Closed-form trailing vs interior clean local reference for block b >= 7."""
    B = len(L)
    if b == B - 1:
        return float(np.median([L[b - 7], L[b - 1]]))
    return float(np.median([L[b - 7], L[b - 1], L[b + 1]]))


def detect_context_block_spikes(
    context: np.ndarray,
    physics: Dict[str, float | bool | str],
    mase_denom: float,
    neighbor_contexts: Optional[List[np.ndarray]] = None,
    delay_hours: int = 27,
) -> List[int]:
    """Probe 1 v2: Dataset-agnostic UTC-day block step-boundary + active-energy/volatility guard
    + spatial neighbor-divergence detector (targets sustained >= 12h block telemetry faults).

    Returns list of flagged block indices b (in 0..B-1) strictly within `context <= last_vis`.
    """
    # 1. Night-zero / zero-inflated series (Solar): bypass multiplicative block-median spike cleaning
    if bool(physics.get("night_zero", False)):
        return []

    slices, L = _partition_utc_day_blocks(context, delay_hours=delay_hours)
    B = len(L)
    if B < 8:
        return []

    nbs = neighbor_contexts if neighbor_contexts is not None else []
    non_neg = bool(physics.get("non_negative", True))

    # 2. Signed series (Price, Equipment)
    if not non_neg:
        diffs = np.abs(np.diff(L))
        mad_L = float(np.median(np.abs(L - np.median(L))))
        if len(nbs) > 0:
            sigma_signed = float(np.median(diffs)) / max(mad_L, mase_denom, 1e-3)
            if sigma_signed >= 0.20:
                return []
        diff_scale = max(1.4826 * float(np.median(diffs)), mase_denom, 1e-3)
        flagged: List[int] = []
        for b in range(7, B):
            ref_b = _block_ref_value(L, b)
            if abs(L[b] - ref_b) / diff_scale > 6.5:
                flagged.append(b)
        return flagged

    # 3. Active non-negative series (Load vs Wind)
    eps = max(1e-3, 0.05 * float(np.median(L)))
    if float(np.mean(L > eps)) < 0.85:
        return []

    log_diffs = np.abs(np.diff(np.log(np.maximum(L, eps))))
    sigma_log = float(np.median(log_diffs))
    p75_log = float(np.percentile(log_diffs, 75))
    if sigma_log >= 0.20 or p75_log >= 0.25:
        return []

    # Pre-partition neighbor contexts (strictly <= last_vis, aligned from the trailing end)
    nb_blocks: List[Tuple[np.ndarray, float]] = []
    for nb_ctx in nbs:
        _, L_nb = _partition_utc_day_blocks(nb_ctx, delay_hours=delay_hours)
        if len(L_nb) >= 8:
            eps_nb = max(1e-3, 0.05 * float(np.median(L_nb)))
            nb_blocks.append((L_nb, eps_nb))

    tau_jump = max(1.28, 1.0 + 4.5 * sigma_log)
    flagged_blocks: List[int] = []

    for b in range(7, B):
        ref_b = _block_ref_value(L, b)
        ratio_b = float(L[b]) / max(ref_b, eps)

        if nb_blocks:
            dist_from_end = (B - 1) - b
            nb_ratios: List[float] = []
            for L_nb, eps_nb in nb_blocks:
                b_nb = (len(L_nb) - 1) - dist_from_end
                if b_nb >= 7:
                    ref_nb = _block_ref_value(L_nb, b_nb)
                    nb_ratios.append(float(L_nb[b_nb]) / max(ref_nb, eps_nb))
            if nb_ratios:
                rel_nb_max = ratio_b / max(max(nb_ratios), 1e-3)
                rel_nb_med = ratio_b / max(float(np.median(nb_ratios)), 1e-3)
                is_spike = (
                    (ratio_b > tau_jump and rel_nb_max > 1.24)
                    or (ratio_b > 1.05 and rel_nb_med > 1.30)
                    or (ratio_b > 1.15 and rel_nb_med > 1.22 and rel_nb_max > 1.20)
                )
            else:
                is_spike = ratio_b > max(1.40, 1.0 + 6.0 * sigma_log)
        else:
            is_spike = ratio_b > max(1.40, 1.0 + 6.0 * sigma_log)

        if is_spike:
            flagged_blocks.append(b)

    return flagged_blocks


def sanitize_context_blocks(
    context: np.ndarray,
    flagged_blocks: List[int],
    delay_hours: int = 27,
) -> np.ndarray:
    """Causally impute flagged UTC-day blocks using only clean same-weekday / adjacent visible blocks."""
    if not flagged_blocks:
        return context.copy()
    slices, _ = _partition_utc_day_blocks(context, delay_hours=delay_hours)
    B = len(slices)
    if B == 0:
        return context.copy()

    flagged_set = set(flagged_blocks)
    cleaned = context.astype(np.float32).copy()

    for b in flagged_blocks:
        if b < 0 or b >= B:
            continue
        s, e = slices[b]
        blk_len = e - s
        donors: List[np.ndarray] = []
        # Prefer same-weekday (b-7, b+7) and adjacent (b-1, b+1) clean full blocks
        for d_idx in (b - 7, b - 1, b + 1, b + 7):
            if 0 <= d_idx < B and d_idx not in flagged_set:
                ds, de = slices[d_idx]
                if de - ds >= blk_len:
                    donors.append(context[ds : ds + blk_len])
        if not donors:
            # Fallback to any clean block with sufficient length
            for d_idx in range(B):
                if d_idx not in flagged_set:
                    ds, de = slices[d_idx]
                    if de - ds >= blk_len:
                        donors.append(context[ds : ds + blk_len])
        if donors:
            cleaned[s:e] = np.median(np.stack(donors, axis=0), axis=0).astype(np.float32)

    return cleaned


def detect_short_spikes_and_freeze(
    context: np.ndarray,
    physics: Dict[str, float | bool | str],
    mase_denom: float,
    neighbor_contexts: Optional[List[np.ndarray]] = None,
    freeze_run_hours: int = 6,
) -> Tuple[List[int], List[int]]:
    """Probe 1 v3: Detect (1) F2 sensor freeze/flatline runs (>=6h constant non-zero) and
    (2) short-duration (<12h) hourly spikes via neighbor-normalized same-hour robust ratio.

    Strictly causal: operates solely on `context <= last_vis` and `neighbor_contexts <= last_vis`.
    Returns: (freeze_hour_indices, short_spike_hour_indices) within `context`.
    """
    n = len(context)
    if n < 168:
        return [], []
    is_night_zero = bool(physics.get("night_zero", False))
    non_neg = bool(physics.get("non_negative", True))

    # 1. F2 Sensor Freeze / Flatline Detection (trailing 72h window)
    freeze_idxs: List[int] = []
    if not is_night_zero:
        start_f = max(0, n - 72)
        run_len = 1
        for i in range(start_f + 1, n):
            if abs(float(context[i]) - float(context[i - 1])) <= 1e-5 * max(mase_denom, 1.0) and abs(float(context[i])) > 1e-3:
                run_len += 1
            else:
                if run_len >= freeze_run_hours:
                    freeze_idxs.extend(range(i - run_len, i))
                run_len = 1
        if run_len >= freeze_run_hours:
            freeze_idxs.extend(range(n - run_len, n))

    # 2. Short-Duration (<12h) Hourly Spike Detection
    short_spike_idxs: List[int] = []
    # (a) Bounded/zero-inflated assets (e.g. Solar, night_zero=True): causal 14-day P99 upper-envelope check
    if is_night_zero and n >= 168:
        hist_ref = context[:-24]
        active_hist = hist_ref[hist_ref > 1e-3]
        if len(active_hist) >= 24:
            p99_env = float(np.percentile(active_hist, 99))
            upper_lim = max(1.60 * p99_env, p99_env + 3.0 * max(float(mase_denom), 1e-3))
            nbs = neighbor_contexts if neighbor_contexts is not None else []
            for idx in range(max(0, n - 48), n):
                if float(context[idx]) > upper_lim:
                    nb_also_high = False
                    for nb_c in nbs:
                        nb_i = len(nb_c) - (n - idx)
                        if nb_i >= 168:
                            nb_act = nb_c[: max(1, len(nb_c) - 24)]
                            nb_act = nb_act[nb_act > 1e-3]
                            if len(nb_act) >= 24 and float(nb_c[nb_i]) > 1.40 * float(np.percentile(nb_act, 99)):
                                nb_also_high = True
                                break
                    if not nb_also_high:
                        short_spike_idxs.append(idx)

    # (b) Active non-negative non-night-zero series (Load / Wind)
    if non_neg and not is_night_zero:
        _, L = _partition_utc_day_blocks(context)
        if len(L) >= 8:
            eps = max(1e-3, 0.05 * float(np.median(L)))
            log_diffs = np.abs(np.diff(np.log(np.maximum(L, eps))))
            if float(np.median(log_diffs)) < 0.20 and float(np.percentile(log_diffs, 75)) < 0.25:
                nbs = neighbor_contexts if neighbor_contexts is not None else []
                for idx in range(max(168, n - 48), n):
                    ref_h = float(context[idx - 168])
                    ratio_h = float(context[idx]) / max(ref_h, eps)
                    if ratio_h <= 1.35:
                        continue
                    if nbs:
                        nb_ratios = []
                        dist = (n - 1) - idx
                        for nb_c in nbs:
                            nb_i = (len(nb_c) - 1) - dist
                            if nb_i >= 168:
                                nb_eps = max(1e-3, 0.05 * float(np.median(nb_c[-168:])))
                                nb_ratios.append(float(nb_c[nb_i]) / max(float(nb_c[nb_i - 168]), nb_eps))
                        if nb_ratios:
                            rel_nb = ratio_h / max(max(nb_ratios), 1e-3)
                            if rel_nb > 1.28:
                                short_spike_idxs.append(idx)
                        elif ratio_h > 1.45:
                            short_spike_idxs.append(idx)
                    elif ratio_h > 1.45:
                        short_spike_idxs.append(idx)

    return sorted(set(freeze_idxs)), sorted(set(short_spike_idxs))


def sanitize_short_spikes_and_freeze(
    context: np.ndarray,
    freeze_idxs: List[int],
    short_spike_idxs: List[int],
) -> np.ndarray:
    """Causally impute F2 frozen hours and <12h short spikes using clean same-hour 7d-prior visible values."""
    bad = sorted(set(freeze_idxs) | set(short_spike_idxs))
    if not bad:
        return context.copy()
    cleaned = context.astype(np.float32).copy()
    bad_set = set(bad)
    for idx in bad:
        if idx >= 168 and (idx - 168) not in bad_set:
            cleaned[idx] = context[idx - 168]
        elif idx >= 24 and (idx - 24) not in bad_set:
            cleaned[idx] = context[idx - 24]
    return cleaned


# Default Pillar-4 Multi-Scale Similarity & Periodicity Ontology per business category
DEFAULT_SIMILARITY_DIMENSIONS: Dict[str, Dict[str, object]] = {
    "Load": {
        "active_dims": ["intra_day_recent", "weekly_same_dow", "monthly_seasonal", "weather_analog_day", "yearly_cross_year"],
        "weather_keys": ["temperature_2m", "airtemperature", "shortwave_radiation", "cloud_cover", "relative_humidity_2m"],
        "top_k": 7,
    },
    "Solar": {
        "active_dims": ["intra_day_recent", "monthly_seasonal", "weather_analog_day", "yearly_cross_year"],
        "weather_keys": ["shortwave_radiation", "global_horizontal_irradiance", "direct_radiation", "diffuse_radiation", "cloud_cover", "clouds_all", "temperature_2m", "temp"],
        "top_k": 7,
    },
    "Wind": {
        "active_dims": ["intra_day_recent", "weather_analog_day"],
        "weather_keys": ["wind_speed_80m", "wind_speed_10m", "wind_direction_10m", "surface_pressure", "temperature_2m"],
        "top_k": 7,
    },
    "Price": {
        "active_dims": ["intra_day_recent", "weekly_same_dow", "weather_analog_day", "yearly_cross_year"],
        "weather_keys": ["Ampirion_Load_Forecast", "PV_Wind_Forecast"],
        "top_k": 7,
    },
    "Equipment": {
        "active_dims": ["intra_day_recent", "monthly_seasonal", "yearly_cross_year"],
        "weather_keys": [],
        "top_k": 7,
    },
}


@dataclass
class DomainOntologyConfig:
    """Declarative scenario-grounded ontology specification injectable into FOOKOntologyKernel.

    Separates the domain-agnostic operational meta-ontology (F1..F6 & governed actions) from
    scenario-specific physical invariants (P), spatial/causal topology (T), compatibility rules (R),
    and business-specific multi-scale periodicity/similarity schemas (M).
    """
    name: str
    asset_physics: Dict[str, Dict[str, float | bool | str]]
    spatial_topology: Dict[str, List[str]]
    calendar_profile: str = "eu_fixed_and_computus"
    phenomenon_ontology: Dict[str, Dict[str, object]] = field(default_factory=lambda: dict(PHENOMENON_ONTOLOGY))
    replan_prune_rules: Dict[str, List[str]] = field(default_factory=lambda: dict(REPLAN_PRUNE_RULES))
    similarity_dimensions: Dict[str, Dict[str, object]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_SIMILARITY_DIMENSIONS.items()}
    )
    version: str = "4.0"

    @classmethod
    def from_json(cls, path: str | Path) -> "DomainOntologyConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        sim_raw = raw.get("similarity_dimensions", DEFAULT_SIMILARITY_DIMENSIONS)
        return cls(
            name=str(raw.get("name", "custom_domain_ontology")),
            version=str(raw.get("version", "1.0")),
            calendar_profile=str(raw.get("calendar_profile", "eu_fixed_and_computus")),
            asset_physics=dict(raw["asset_physics"]),
            spatial_topology={k: list(v) for k, v in raw.get("spatial_topology", {}).items()},
            phenomenon_ontology=dict(raw.get("phenomenon_ontology", PHENOMENON_ONTOLOGY)),
            replan_prune_rules=dict(raw.get("replan_prune_rules", REPLAN_PRUNE_RULES)),
            similarity_dimensions={k: dict(v) for k, v in sim_raw.items()},
        )

    def get_similarity_spec(self, asset_category: str) -> Dict[str, object]:
        key = "Load" if asset_category == "StressTest" else asset_category
        spec = self.similarity_dimensions.get(key)
        if spec is None:
            spec = DEFAULT_SIMILARITY_DIMENSIONS.get(key, DEFAULT_SIMILARITY_DIMENSIONS["Load"])
        return dict(spec)


def default_power_grid_ontology() -> DomainOntologyConfig:
    """Load the default European power/energy ontology (from JSON if present, else built-in defaults)."""
    json_path = Path(__file__).resolve().parents[1] / "ontologies" / "power_grid_ontology.json"
    if json_path.exists():
        return DomainOntologyConfig.from_json(json_path)
    return DomainOntologyConfig(
        name="european_power_and_energy_ontology",
        asset_physics=dict(ASSET_PHYSICS),
        spatial_topology={k: list(v) for k, v in GRID_TOPOLOGY.items()},
    )


class FOOKOntologyKernel:
    """Lightweight formal ontology kernel + 4-layer deterministic diagnostic probes."""

    def __init__(
        self,
        asset_name: str,
        asset_category: str,
        use_ontology_mask: bool = True,
        use_physics_ontology: bool = True,
        use_topology_ontology: bool = True,
        ontology_config: Optional[DomainOntologyConfig] = None,
        calendar_fn: Optional[Callable[[np.datetime64], bool]] = None,
    ) -> None:
        self.asset_name = asset_name
        self.asset_category = asset_category
        self.use_ontology_mask = use_ontology_mask
        self.use_physics_ontology = use_physics_ontology
        self.use_topology_ontology = use_topology_ontology
        self.config = ontology_config if ontology_config is not None else default_power_grid_ontology()
        self.calendar_fn = calendar_fn if calendar_fn is not None else _is_eu_holiday_or_bridge

        phys_key = "Load" if asset_category == "StressTest" else asset_category
        base_phys = self.config.asset_physics.get(phys_key, self.config.asset_physics.get("Load", ASSET_PHYSICS["Load"]))
        self.physics: Dict[str, float | bool | str] = dict(base_phys)
        if not self.use_physics_ontology:
            # Physics ontology ablated: disable domain-specific night_zero & ramp constraints
            self.physics["night_zero"] = False
            self.physics["max_hourly_ramp_ratio"] = 1e6

        self.neighbors = list(self.config.spatial_topology.get(asset_name, [])) if self.use_topology_ontology else []
        self.phenomenon_ontology = self.config.phenomenon_ontology
        self.replan_prune_rules = self.config.replan_prune_rules

    def run_four_layer_probes(
        self,
        day_idx: int,
        origin_dt64: np.datetime64,
        context: np.ndarray,
        mase_denom: float,
        recent_mature_res: List[np.ndarray],        # list of (24,) residuals of current active vs observed
        recent_ref_maes: List[float],               # recent mature MAE of frozen reference
        recent_active_maes: List[float],            # recent mature MAE of active policy
        backbone_preds_today: Dict[str, np.ndarray],  # {bb_name: (24,)}
        neighbor_recent_zscores: List[float],       # recent error z-scores of adjacent grid assets
        has_multiyear_match: bool,
        neighbor_contexts: Optional[List[np.ndarray]] = None,
    ) -> ProbeReport:
        # ---- Probe 1 v2: UTC-Day Block Step-Boundary + Active-Energy/Volatility + Neighbor Divergence ----
        eff_nb_ctxs = neighbor_contexts if self.use_topology_ontology else []
        flagged_blocks = detect_context_block_spikes(
            context=context,
            physics=self.physics,
            mase_denom=mase_denom,
            neighbor_contexts=eff_nb_ctxs,
        )
        spike_detected = len(flagged_blocks) > 0

        # ---- Probe 2: Spatial Neighbor Topology Co-Movement ----
        neighbor_sync_anomaly = False
        if self.use_topology_ontology and neighbor_recent_zscores:
            neighbor_sync_anomaly = (float(np.mean([z > 1.8 for z in neighbor_recent_zscores])) >= 0.5)

        # ---- Probe 3: Temporal Residual Structure (F5 Bias Drift / F6 Harm / F2-F3 Calendar) ----
        persistent_bias_score = 0.0
        if len(recent_mature_res) >= 5:
            last5 = np.stack(recent_mature_res[-5:], axis=0)  # (5, 24)
            day_means = np.mean(last5, axis=1)
            same_sign = (np.all(day_means > 0) or np.all(day_means < 0))
            if same_sign:
                persistent_bias_score = float(np.abs(np.mean(day_means))) / (mase_denom + 1e-6)

        post_maint_harm = False
        if len(recent_active_maes) >= 3 and len(recent_ref_maes) >= 3:
            harm_days = sum(a > r * 1.02 for a, r in zip(recent_active_maes[-3:], recent_ref_maes[-3:]))
            if harm_days >= 3:
                post_maint_harm = True

        is_special_cal = self.calendar_fn(origin_dt64)

        # ---- Probe 4: Multi-Backbone Epistemic Disagreement & Information Deficit ----
        bb_arr = np.stack(list(backbone_preds_today.values()), axis=0)  # (M, 24)
        bb_disagreement = float(np.mean(np.std(bb_arr, axis=0))) / (mase_denom + 1e-6)
        recent_err_level = float(np.mean(recent_ref_maes[-7:])) / (mase_denom + 1e-6) if len(recent_ref_maes) >= 3 else 0.0
        # Epistemic ratio: how much of recent error scale is explained by backbone disagreement
        epistemic_ratio = bb_disagreement / (recent_err_level + 0.15)
        # Information Deficit Alert: all backbones strongly agree (low disagreement) YET recent errors surged > 1.8x baseline
        info_deficit_alert = False
        if len(recent_ref_maes) >= 14:
            base_err = float(np.median(recent_ref_maes[-60:])) + 1e-6
            cur_err = float(np.mean(recent_ref_maes[-5:]))
            if (cur_err > 1.65 * base_err) and (bb_disagreement < 0.25) and (not spike_detected):
                info_deficit_alert = True

        # ---- Ontology Classification (Priority-ordered formal rules) ----
        if spike_detected:
            phenom = "Isolated_Telemetry_Spike"
            conf = 0.92
        elif post_maint_harm:
            phenom = "Post_Maintenance_Harm"
            conf = 0.92
        elif is_special_cal and has_multiyear_match:
            phenom = "Calendar_Seasonal_Mismatch"
            conf = 0.85
        elif persistent_bias_score > 0.35:
            phenom = "Persistent_Bias_Shift"
            conf = min(0.95, 0.65 + 0.3 * persistent_bias_score)
        elif info_deficit_alert:
            phenom = "Unobservable_Info_Deficit"
            conf = 0.80
        elif bb_disagreement > 0.35:
            phenom = "Backbone_Disagreement"
            conf = 0.80
        else:
            phenom = "Normal_Stationary"
            conf = 0.85

        rule = self.phenomenon_ontology[phenom]
        failure_mode = str(rule["failure_mode"])
        if self.use_ontology_mask:
            legal = list(rule["allowed"])
            forbidden = list(rule["forbidden"])
        else:
            # Ablation w/o Ontology Mask: expose all actions without relational pruning
            legal = list(ALL_ACTIONS)
            forbidden = []

        # Remove L1_MultiYear_Recall if no cross-year match exists yet (Year 1 cold-start)
        if not has_multiyear_match and "L1_MultiYear_Recall" in legal:
            legal = [a for a in legal if a != "L1_MultiYear_Recall"]

        need_intervention = (phenom != "Normal_Stationary") or has_multiyear_match or (bb_disagreement > 0.12)

        summary_text = (
            f"Asset={self.asset_name}({self.asset_category}) Day={day_idx} "
            f"Phenomenon={phenom} FailureMode={failure_mode} "
            f"Spike={spike_detected} NeighborSync={neighbor_sync_anomaly} "
            f"BiasScore={persistent_bias_score:.2f} BBDisagree={bb_disagreement:.2f} "
            f"InfoDeficit={info_deficit_alert} SpecialCal={is_special_cal} MultiYearMatch={has_multiyear_match}"
        )

        return ProbeReport(
            day_idx=day_idx,
            phenomenon=phenom,
            failure_mode=failure_mode,
            spike_detected=spike_detected,
            neighbor_sync_anomaly=neighbor_sync_anomaly,
            persistent_bias_score=persistent_bias_score,
            backbone_disagreement=bb_disagreement,
            epistemic_ratio=epistemic_ratio,
            info_deficit_alert=info_deficit_alert,
            is_special_calendar=is_special_cal,
            has_multiyear_match=has_multiyear_match,
            need_intervention=need_intervention,
            confidence=conf,
            legal_actions=legal,
            forbidden_actions=forbidden,
            summary_text=summary_text,
        )

    def prune_after_failure(self, legal_actions: List[str], failed_action: str, failure_reasons: List[str]) -> List[str]:
        """Ontology-guided re-planning pruning edge."""
        pruned = [a for a in legal_actions if a != failed_action]
        if self.use_ontology_mask:
            for reason in failure_reasons:
                to_drop = set(self.replan_prune_rules.get(reason, []))
                pruned = [a for a in pruned if a not in to_drop]
        return pruned if pruned else ["L2_SafeAnchor"]

    def check_physics(
        self,
        pred_24h: np.ndarray,
        context: np.ndarray,
        night_mask: Optional[np.ndarray] = None,
    ) -> Tuple[bool, List[str]]:
        """Deterministic physical ontology compliance check."""
        reasons: List[str] = []
        if not np.all(np.isfinite(pred_24h)):
            reasons.append("physics_violation")
            return False, reasons
        if not self.use_physics_ontology:
            return True, reasons
        if self.physics["non_negative"] and float(np.min(pred_24h)) < -1e-3:
            reasons.append("physics_violation")
        if self.physics.get("night_zero", False) and night_mask is not None and np.any(night_mask):
            if float(np.max(np.abs(pred_24h[night_mask]))) > 1e-2:
                reasons.append("physics_violation")
        scale = float(np.max(np.abs(context[-168:]))) + 1e-6
        max_ramp = float(np.max(np.abs(np.diff(pred_24h)))) / scale
        if max_ramp > float(self.physics["max_hourly_ramp_ratio"]) * 1.5:
            reasons.append("physics_violation")
        return len(reasons) == 0, reasons
