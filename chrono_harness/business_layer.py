"""Layer 2 <-> Layer 1 Contract: Declarative BusinessProfileConfig & Generic Feature Interpreter.

Strictly separates:
- Layer 2 (User-Facing Business Layer): Declarative JSON/YAML configuration specifying
  input contracts, calendar profiles, 4-pillar domain ontology (Physics P, Topology T,
  Compatibility Rules R, Multi-Scale Periodicity/Similarity M), and declarative
  feature transform recipes.
- Layer 1 (Domain-Agnostic TSFM Harness Layer): Generic, immutable math & operational
  primitives that compile any BusinessProfileConfig without modifying Harness code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from chrono_harness.fook_ontology import (
    DEFAULT_SIMILARITY_DIMENSIONS,
    DomainOntologyConfig,
    PHENOMENON_ONTOLOGY,
    REPLAN_PRUNE_RULES,
    _is_eu_holiday_or_bridge,
)


# ---------------------------------------------------------------------------
# Generic Calendar Registry (Domain-Agnostic Plugin Hook)
# ---------------------------------------------------------------------------

def _no_holiday(_dt64: np.datetime64) -> bool:
    return False


CALENDAR_REGISTRY: Dict[str, Callable[[np.datetime64], bool]] = {
    "eu_fixed_and_computus": _is_eu_holiday_or_bridge,
    "none": _no_holiday,
}


def resolve_calendar_fn(profile_name: str) -> Callable[[np.datetime64], bool]:
    """Resolve calendar holiday predicate from declarative profile name."""
    return CALENDAR_REGISTRY.get(profile_name, _no_holiday)


# ---------------------------------------------------------------------------
# Generic Declarative Feature Transform Interpreter (Zero Business Hardcoding)
# ---------------------------------------------------------------------------

def _resolve_col(
    exog_dict: Dict[str, np.ndarray],
    spec_col: str | Sequence[str],
) -> Optional[np.ndarray]:
    """Resolve a column name or fallback alias list from `exog_dict`."""
    if isinstance(spec_col, str):
        arr = exog_dict.get(spec_col)
        return arr.astype(np.float64) if arr is not None else None
    for alias in spec_col:
        if alias in exog_dict:
            return exog_dict[alias].astype(np.float64)
    return None


def _auto_celsius(arr: np.ndarray) -> np.ndarray:
    """Convert Kelvin to Celsius transparently when median > 150."""
    return (arr - 273.15) if float(np.median(arr)) > 150.0 else arr


def apply_declarative_feature_transforms(
    exog_dict: Optional[Dict[str, np.ndarray]],
    transforms: List[Dict[str, Any]],
    is_wknd: bool = False,
) -> List[np.ndarray]:
    """Compile declarative math feature recipes into (24,) feature columns.

    Supported domain-agnostic primitives:
      - power:            max(col, 0) ** exp
      - diff:             a - b  (optionally clamped non-negative via clamp_nonneg=True)
      - diff_power:       (a - b) ** exp
      - ratio:            clip(num / (abs(den) + eps), lo, hi)
      - sin_cos_deg:      [sin(deg2rad(col)), cos(deg2rad(col))]
      - power_scale:      (max(a, 0) ** exp) * (b / denom)
      - linear_derate:    max(a, 0) * (1.0 - coef * (temp_c(b) - ref))
      - product_inv_pct:  max(a, 0) * (1.0 - clip(b / 100.0, 0, 1))
      - hinge_low:        max(0, threshold - temp_c(col))
      - hinge_high:       max(0, temp_c(col) - threshold)
      - hinge_low_wknd:   max(0, threshold - temp_c(col)) * float(is_wknd)
      - square_celsius:   temp_c(col) ** 2
    """
    if not exog_dict or not transforms:
        return []

    out: List[np.ndarray] = []
    for spec in transforms:
        op = str(spec.get("op", ""))
        if op == "power":
            v = _resolve_col(exog_dict, spec["col"])
            if v is not None:
                if bool(spec.get("clamp_nonneg", True)):
                    v = np.maximum(v, 0.0)
                out.append(v ** float(spec.get("exp", 2.0)))

        elif op == "diff":
            a = _resolve_col(exog_dict, spec["a"])
            b = _resolve_col(exog_dict, spec["b"])
            if a is not None and b is not None:
                if bool(spec.get("clamp_nonneg", False)):
                    a, b = np.maximum(a, 0.0), np.maximum(b, 0.0)
                out.append(a - b)

        elif op == "diff_power":
            a = _resolve_col(exog_dict, spec["a"])
            b = _resolve_col(exog_dict, spec["b"])
            if a is not None and b is not None:
                out.append((a - b) ** float(spec.get("exp", 2.0)))

        elif op == "ratio":
            num = _resolve_col(exog_dict, spec["num"])
            den = _resolve_col(exog_dict, spec["den"])
            if num is not None and den is not None:
                eps = float(spec.get("eps", 1.0))
                lo = float(spec.get("clip_lo", -2.0))
                hi = float(spec.get("clip_hi", 2.0))
                den_val = np.maximum(den, 0.0) if bool(spec.get("clamp_den_nonneg", False)) else np.abs(den)
                out.append(np.clip(num / (den_val + eps), lo, hi))

        elif op == "sin_cos_deg":
            v = _resolve_col(exog_dict, spec["col"])
            if v is not None:
                rad = np.deg2rad(v)
                out.append(np.sin(rad))
                out.append(np.cos(rad))

        elif op == "power_scale":
            a = _resolve_col(exog_dict, spec["a"])
            b = _resolve_col(exog_dict, spec["b"])
            if a is not None and b is not None:
                exp = float(spec.get("exp", 3.0))
                denom = float(spec.get("denom", 1.0))
                out.append((np.maximum(a, 0.0) ** exp) * (b / max(denom, 1e-6)))

        elif op == "linear_derate":
            a = _resolve_col(exog_dict, spec["a"])
            b = _resolve_col(exog_dict, spec["b"])
            if a is not None and b is not None:
                b_c = _auto_celsius(b) if bool(spec.get("auto_celsius", True)) else b
                coef = float(spec.get("coef", 0.004))
                ref = float(spec.get("ref", 25.0))
                out.append(np.maximum(a, 0.0) * (1.0 - coef * (b_c - ref)))

        elif op == "product_inv_pct":
            a = _resolve_col(exog_dict, spec["a"])
            b = _resolve_col(exog_dict, spec["b"])
            if a is not None and b is not None:
                frac = np.clip(b / 100.0, 0.0, 1.0)
                out.append(np.maximum(a, 0.0) * (1.0 - frac))

        elif op == "hinge_low":
            v = _resolve_col(exog_dict, spec["col"])
            if v is not None:
                v_c = _auto_celsius(v) if bool(spec.get("auto_celsius", True)) else v
                out.append(np.maximum(0.0, float(spec.get("threshold", 18.0)) - v_c))

        elif op == "hinge_high":
            v = _resolve_col(exog_dict, spec["col"])
            if v is not None:
                v_c = _auto_celsius(v) if bool(spec.get("auto_celsius", True)) else v
                out.append(np.maximum(0.0, v_c - float(spec.get("threshold", 22.0))))

        elif op == "hinge_low_wknd":
            v = _resolve_col(exog_dict, spec["col"])
            if v is not None:
                v_c = _auto_celsius(v) if bool(spec.get("auto_celsius", True)) else v
                out.append(np.maximum(0.0, float(spec.get("threshold", 18.0)) - v_c) * (1.0 if is_wknd else 0.0))

        elif op == "square_celsius":
            v = _resolve_col(exog_dict, spec["col"])
            if v is not None:
                v_c = _auto_celsius(v) if bool(spec.get("auto_celsius", True)) else v
                out.append(v_c ** 2)

    return out


# Default energy feature recipes (used only as fallback when an older ontology JSON omits `feature_transforms`)
DEFAULT_FEATURE_TRANSFORMS: Dict[str, List[Dict[str, Any]]] = {
    "Wind": [
        {"op": "power", "col": ["wind_speed_80m", "wind_speed_10m"], "exp": 2.0},
        {"op": "power", "col": ["wind_speed_80m", "wind_speed_10m"], "exp": 3.0},
        {"op": "diff", "a": ["wind_speed_80m"], "b": ["wind_speed_10m"], "clamp_nonneg": True},
        {"op": "power_scale", "a": ["wind_speed_80m", "wind_speed_10m"], "b": ["surface_pressure"], "exp": 3.0, "denom": 1013.25},
        {"op": "sin_cos_deg", "col": ["wind_direction_10m"]},
    ],
    "Solar": [
        {"op": "power", "col": ["shortwave_radiation", "global_horizontal_irradiance"], "exp": 2.0},
        {"op": "linear_derate", "a": ["shortwave_radiation", "global_horizontal_irradiance"], "b": ["temperature_2m", "temp"], "coef": 0.004, "ref": 25.0},
        {"op": "ratio", "num": ["diffuse_radiation"], "den": ["shortwave_radiation", "global_horizontal_irradiance"], "eps": 10.0, "clip_lo": 0.0, "clip_hi": 1.5, "clamp_den_nonneg": True},
        {"op": "product_inv_pct", "a": ["shortwave_radiation", "global_horizontal_irradiance"], "b": ["cloud_cover", "clouds_all"]},
    ],
    "Load": [
        {"op": "hinge_low", "col": ["temperature_2m", "airtemperature"], "threshold": 18.0},
        {"op": "hinge_high", "col": ["temperature_2m", "airtemperature"], "threshold": 22.0},
        {"op": "square_celsius", "col": ["temperature_2m", "airtemperature"]},
        {"op": "hinge_low_wknd", "col": ["temperature_2m", "airtemperature"], "threshold": 18.0},
    ],
    "Price": [
        {"op": "diff", "a": ["Ampirion_Load_Forecast"], "b": ["PV_Wind_Forecast"]},
        {"op": "diff_power", "a": ["Ampirion_Load_Forecast"], "b": ["PV_Wind_Forecast"], "exp": 2.0},
        {"op": "ratio", "num": ["PV_Wind_Forecast"], "den": ["Ampirion_Load_Forecast"], "eps": 1.0, "clip_lo": -1.0, "clip_hi": 2.0},
    ],
    "Equipment": [],
}

DEFAULT_ZERO_GATE_CHANNELS: Dict[str, List[str]] = {
    "Solar": ["shortwave_radiation", "global_horizontal_irradiance", "direct_radiation"],
}


# ---------------------------------------------------------------------------
# Layer 2 Unified Declarative Business Profile
# ---------------------------------------------------------------------------

@dataclass
class BusinessProfileConfig:
    """User-facing Layer 2 declarative business specification.

    Encapsulates all business-specific knowledge (input contract, calendar, 4-pillar
    domain ontology, feature transform recipes, zero-gate channels, diurnal regimes)
    so Layer 1 (ChronoHarnessEngine) remains 100% domain-agnostic and immutable.
    """
    name: str
    ontology: DomainOntologyConfig
    feature_transforms: Dict[str, List[Dict[str, Any]]] = field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_FEATURE_TRANSFORMS.items()}
    )
    zero_gate_channels: Dict[str, List[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_ZERO_GATE_CHANNELS.items()}
    )
    zero_gate_threshold: float = 1.0
    diurnal_regimes: Optional[List[List[int]]] = None
    horizon_hours: int = 24
    observation_delay_hours: int = 27
    cold_start_days: int = 7

    @classmethod
    def from_json(cls, path: str | Path) -> "BusinessProfileConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        ont = DomainOntologyConfig.from_json(path)
        ic = raw.get("input_contract", {})
        ft = raw.get("feature_transforms", DEFAULT_FEATURE_TRANSFORMS)
        zg = ic.get("zero_gate_channels", raw.get("zero_gate_channels", DEFAULT_ZERO_GATE_CHANNELS))
        return cls(
            name=str(raw.get("name", ont.name)),
            ontology=ont,
            feature_transforms={k: list(v) for k, v in ft.items()},
            zero_gate_channels={k: list(v) for k, v in zg.items()},
            zero_gate_threshold=float(ic.get("zero_gate_threshold", 1.0)),
            diurnal_regimes=raw.get("diurnal_regimes", None),
            horizon_hours=int(ic.get("horizon_hours", 24)),
            observation_delay_hours=int(ic.get("observation_delay_hours", 27)),
            cold_start_days=int(ic.get("cold_start_days", 7)),
        )

    @classmethod
    def from_ontology(cls, ontology: DomainOntologyConfig) -> "BusinessProfileConfig":
        """Wrap an existing DomainOntologyConfig cleanly for backward compatibility."""
        return cls(name=ontology.name, ontology=ontology)

    def get_feature_transforms(self, business_category: str) -> List[Dict[str, Any]]:
        key = "Load" if business_category == "StressTest" else business_category
        return list(self.feature_transforms.get(key, []))

    def get_zero_gate_channels(self, business_category: str) -> List[str]:
        key = "Load" if business_category == "StressTest" else business_category
        return list(self.zero_gate_channels.get(key, []))

    def get_calendar_fn(self) -> Callable[[np.datetime64], bool]:
        return resolve_calendar_fn(self.ontology.calendar_profile)
