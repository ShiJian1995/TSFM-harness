"""Layer 1 Universal Diagnostics Library & Scenario-Adaptive Anomaly/Drift Selector.

Integrates rich open-source & built-in strictly causal time-series diagnostics:
1. Built-in causal probes:
   - `Probe1_BlockStep`: UTC-day block step-boundary + spatial neighbor divergence
   - `Probe1_ShortSpike_Freeze`: <12h hourly spike + sensor flatline freeze
2. Open-source Tier-1 causal adapters (with graceful fallback):
   - `PyOD_ECOD`: parameter-free empirical CDF multivariate outlier detector
   - `PyOD_COPOD`: copula-based heavy-tail outlier detector
   - `PyOD_IForest`: Isolation Forest multivariate outlier detector
   - `Ruptures_Pelt`: causal changepoint / level-shift detector strictly on `context <= last_vis`
   - `Stream_PageHinkley`: online streaming concept-drift detector (River or exact built-in)
3. Scenario-Adaptive Algorithm Selection (`ScenarioAdaptiveDiagnosticsSelector`):
   - Step 1 (Layer-2 Ontology Compatibility Mask): automatically prunes detectors incompatible
     with the business physics (e.g., disables raw level-shift on `night_zero=True` Solar).
   - Step 2 (Causal Self-Benchmarking on Matured History <= t - L): evaluates each admissible
     detector on clean matured history (`FPR_clean`, disqualifying noisy detectors) AND on
     read-only synthetic-fault-injected copies (`Recall_inj`, `F1_inj`).
   - Step 3 (Laya / Score-Ranked Selection + 4-Way Governance Triage): selects the optimal
     detector suite for the current scenario and maps alarms to governed operational actions.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from chrono_harness.fook_ontology import (
    detect_context_block_spikes,
    detect_short_spikes_and_freeze,
)

try:
    from pyod.models.ecod import ECOD as _PyOD_ECOD
    from pyod.models.copod import COPOD as _PyOD_COPOD
    from pyod.models.iforest import IForest as _PyOD_IForest
    _HAS_PYOD = True
except Exception:
    _HAS_PYOD = False

try:
    import ruptures as _rpt
    _HAS_RUPTURES = True
except Exception:
    _HAS_RUPTURES = False


# ---------------------------------------------------------------------------
# Online Streaming Concept-Drift Detector (Exact Page-Hinkley, O(1) Causal)
# ---------------------------------------------------------------------------

class PageHinkleyDriftDetector:
    """Strictly causal O(1) Page-Hinkley concept-drift detector on matured daily MAE stream."""

    def __init__(self, delta: float = 0.05, threshold: float = 8.0, min_instances: int = 20) -> None:
        self.delta = float(delta)
        self.threshold = float(threshold)
        self.min_instances = int(min_instances)
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.cum_sum = 0.0
        self.min_cum_sum = 0.0
        self.drift_count = 0

    def update(self, x: float) -> bool:
        self.n += 1
        self.mean += (float(x) - self.mean) / self.n
        self.cum_sum += float(x) - self.mean - self.delta
        if self.cum_sum < self.min_cum_sum:
            self.min_cum_sum = self.cum_sum
        if self.n >= self.min_instances and (self.cum_sum - self.min_cum_sum) > self.threshold:
            self.drift_count += 1
            self.cum_sum = 0.0
            self.min_cum_sum = 0.0
            return True
        return False


# ---------------------------------------------------------------------------
# Unified Strictly Causal Detector Implementations
# ---------------------------------------------------------------------------

def _window_summary_vector(ctx: np.ndarray, mase_denom: float) -> np.ndarray:
    """Compact strictly causal summary vector of trailing 24h vs 168h context (<= last_vis)."""
    sc = max(float(mase_denom), 1e-6)
    c = np.asarray(ctx, dtype=np.float64)
    t24 = c[-24:] if len(c) >= 24 else c
    t168 = c[-168:] if len(c) >= 168 else c
    return np.array([
        (float(np.mean(t24)) - float(np.mean(t168))) / sc,
        (float(np.max(t24)) - float(np.median(t168))) / sc,
        (float(np.min(t24)) - float(np.median(t168))) / sc,
        float(np.std(t24)) / (float(np.std(t168)) + 1e-6),
        float(np.max(np.abs(np.diff(t24)))) / sc if len(t24) >= 2 else 0.0,
    ], dtype=np.float64)


class BaseCausalDetector:
    name: str = "base"

    def fit(self, clean_contexts: List[np.ndarray], mase_denom: float) -> None:
        pass

    def detect(
        self,
        context: np.ndarray,
        physics: Dict[str, Any],
        mase_denom: float,
        neighbor_contexts: Optional[List[np.ndarray]] = None,
    ) -> Tuple[bool, float]:
        """Return (is_anomaly, score)."""
        raise NotImplementedError


class BlockStepDetector(BaseCausalDetector):
    name = "Probe1_BlockStep"

    def detect(self, context, physics, mase_denom, neighbor_contexts=None):
        flagged = detect_context_block_spikes(context, physics, mase_denom, neighbor_contexts)
        return (len(flagged) > 0), float(len(flagged))


class ShortSpikeFreezeDetector(BaseCausalDetector):
    name = "Probe1_ShortSpike_Freeze"

    def detect(self, context, physics, mase_denom, neighbor_contexts=None):
        idx, freeze = detect_short_spikes_and_freeze(context, physics, mase_denom, neighbor_contexts)
        hit = (len(idx) > 0) or bool(freeze)
        return hit, float(len(idx) + (3 if freeze else 0))


class RupturesPeltDetector(BaseCausalDetector):
    """Causal changepoint detector using `ruptures.Pelt` strictly on `context <= last_vis`."""
    name = "Ruptures_Pelt"

    def __init__(self, pen_scale: float = 12.0) -> None:
        self.pen_scale = float(pen_scale)

    def detect(self, context, physics, mase_denom, neighbor_contexts=None):
        if not _HAS_RUPTURES or len(context) < 96:
            return False, 0.0
        tail = np.asarray(context[-168:], dtype=np.float64)
        sc = max(float(np.std(tail)), float(mase_denom), 1e-6)
        sig = (tail - float(np.median(tail))) / sc
        # Downsample to 6h blocks for fast step-shift detection
        n_blk = len(sig) // 6
        if n_blk < 8:
            return False, 0.0
        blk = np.median(sig[-n_blk * 6 :].reshape(n_blk, 6), axis=1)
        algo = _rpt.Pelt(model="l2", min_size=2).fit(blk)
        bkps = algo.predict(pen=self.pen_scale)
        # Flag if a changepoint occurred in the trailing 24h (last 4 blocks) and magnitude > 3.5 sigma
        recent_bkps = [b for b in bkps[:-1] if b >= n_blk - 4]
        if not recent_bkps:
            return False, 0.0
        b = recent_bkps[-1]
        jump = abs(float(np.median(blk[b:])) - float(np.median(blk[:b])))
        return (jump >= 3.5), jump


class PyODWindowDetector(BaseCausalDetector):
    """Strictly causal PyOD outlier detector (ECOD / COPOD / IForest) fit on matured clean windows."""

    def __init__(self, algo: str = "ECOD", contamination: float = 0.015) -> None:
        self.algo = algo.upper()
        self.name = f"PyOD_{self.algo}"
        self.contamination = float(contamination)
        self.model: Any = None
        self.thresh: float = 1e9

    def fit(self, clean_contexts: List[np.ndarray], mase_denom: float) -> None:
        if not _HAS_PYOD or len(clean_contexts) < 25:
            self.model = None
            return
        X = np.vstack([_window_summary_vector(c, mase_denom) for c in clean_contexts])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.algo == "ECOD":
                m = _PyOD_ECOD(contamination=self.contamination)
            elif self.algo == "COPOD":
                m = _PyOD_COPOD(contamination=self.contamination)
            else:
                m = _PyOD_IForest(contamination=self.contamination, n_estimators=50, random_state=42)
            m.fit(X)
        self.model = m
        self.thresh = float(np.percentile(m.decision_scores_, 99.0)) * 1.15

    def detect(self, context, physics, mase_denom, neighbor_contexts=None):
        if self.model is None:
            return False, 0.0
        x = _window_summary_vector(context, mase_denom)[None, :]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sc = float(self.model.decision_function(x)[0])
        return (sc > self.thresh), sc


# ---------------------------------------------------------------------------
# Scenario-Adaptive Diagnostics Selector (Ontology Mask + Self-Benchmark + Laya)
# ---------------------------------------------------------------------------

@dataclass
class DetectorBenchmarkScore:
    name: str
    admissible: bool
    fpr_clean: float
    recall_inj: float
    f1_score: float


@dataclass
class DiagnosticsSelectionResult:
    selected_detectors: List[str] = field(default_factory=list)
    scores: List[DetectorBenchmarkScore] = field(default_factory=list)
    disqualified: List[str] = field(default_factory=list)


class ScenarioAdaptiveDiagnosticsSelector:
    """Selects scenario-appropriate anomaly detectors via:
    1. Layer-2 Ontology Compatibility Mask (prunes physically incompatible detectors);
    2. Causal Self-Benchmarking on clean matured windows + read-only synthetic fault injections
       (strictly <= t - L, zero future leakage);
    3. Optional Laya (421M) selection among top admissible detectors.
    """

    def __init__(self, max_clean_fpr: float = 0.03) -> None:
        self.max_clean_fpr = float(max_clean_fpr)
        self.registry: Dict[str, BaseCausalDetector] = {
            "Probe1_BlockStep": BlockStepDetector(),
            "Probe1_ShortSpike_Freeze": ShortSpikeFreezeDetector(),
            "Ruptures_Pelt": RupturesPeltDetector(),
            "PyOD_ECOD": PyODWindowDetector("ECOD"),
            "PyOD_COPOD": PyODWindowDetector("COPOD"),
            "PyOD_IForest": PyODWindowDetector("IForest"),
        }
        self.active_detectors: List[str] = ["Probe1_BlockStep", "Probe1_ShortSpike_Freeze"]
        self.last_result: Optional[DiagnosticsSelectionResult] = None

    def _ontology_admissible_names(self, physics: Dict[str, Any]) -> List[str]:
        """Step 1: Layer-2 Ontology hard compatibility pruning."""
        admissible = ["Probe1_ShortSpike_Freeze"]
        night_zero = bool(physics.get("night_zero", False))
        non_neg = bool(physics.get("non_negative", True))
        ramp_lim = float(physics.get("max_hourly_ramp_ratio", 0.5))

        if not night_zero:
            admissible.append("Probe1_BlockStep")
            if ramp_lim <= 1.0:
                admissible.append("Ruptures_Pelt")
        if _HAS_PYOD:
            if not non_neg or ramp_lim >= 1.5:
                # Heavy-tailed / signed series (e.g., Price) -> COPOD excels on asymmetric tails
                admissible.extend(["PyOD_COPOD", "PyOD_ECOD"])
            else:
                admissible.extend(["PyOD_ECOD", "PyOD_IForest"])
        return admissible

    @staticmethod
    def _inject_synthetic_faults(clean_contexts: List[np.ndarray], mase_denom: float) -> List[np.ndarray]:
        """Create read-only fault-injected copies of past matured windows (spike, step drift, freeze)."""
        rng = np.random.default_rng(42)
        faulty: List[np.ndarray] = []
        sample = clean_contexts[-min(18, len(clean_contexts)) :]
        for idx, ctx in enumerate(sample):
            c = np.asarray(ctx, dtype=np.float64).copy()
            if len(c) < 48:
                continue
            mode = idx % 3
            scale = max(float(np.std(c)), float(mase_denom), 1e-3)
            if mode == 0:
                # Sustained 24h step-shift fault
                c[-21:] += 8.0 * scale
            elif mode == 1:
                # Short 3h extreme spike
                c[-6:-3] += 10.0 * scale
            else:
                # Sensor freeze (flatline for 18h)
                c[-18:] = float(c[-19])
            faulty.append(c)
        return faulty

    def select_for_scenario(
        self,
        clean_contexts: List[np.ndarray],
        physics: Dict[str, Any],
        mase_denom: float,
        neighbor_contexts_list: Optional[List[List[np.ndarray]]] = None,
    ) -> DiagnosticsSelectionResult:
        """Step 1 + Step 2: Fit & self-benchmark admissible detectors strictly on matured clean history."""
        admissible = self._ontology_admissible_names(physics)
        if len(clean_contexts) < 25:
            res = DiagnosticsSelectionResult(selected_detectors=admissible[:2])
            self.active_detectors = res.selected_detectors
            self.last_result = res
            return res

        # Chronological split: fit on first 60%, self-benchmark on last 40%
        split = int(len(clean_contexts) * 0.60)
        fit_ctxs = clean_contexts[:split]
        val_clean = clean_contexts[split:]
        val_faulty = self._inject_synthetic_faults(val_clean, mase_denom)
        nb_val = neighbor_contexts_list[split:] if neighbor_contexts_list is not None else [None] * len(val_clean)

        scores: List[DetectorBenchmarkScore] = []
        disqualified: List[str] = []

        for name in admissible:
            det = self.registry[name]
            det.fit(fit_ctxs, mase_denom)

            fp = 0
            for c, nbs in zip(val_clean, nb_val):
                hit, _ = det.detect(c, physics, mase_denom, neighbor_contexts=nbs)
                if hit:
                    fp += 1
            fpr = fp / max(len(val_clean), 1)

            tp = 0
            for fc in val_faulty:
                hit, _ = det.detect(fc, physics, mase_denom, neighbor_contexts=None)
                if hit:
                    tp += 1
            rec = tp / max(len(val_faulty), 1)
            prec = tp / max(tp + fp, 1)
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

            scores.append(DetectorBenchmarkScore(name=name, admissible=True, fpr_clean=fpr, recall_inj=rec, f1_score=f1))
            if fpr > self.max_clean_fpr:
                disqualified.append(name)

        # Select complementary low-FPR detectors:
        # 1) Retain specialized Probe1_BlockStep if admissible & clean FPR <= 0.01 (protects sustained step drifts)
        # 2) Add top-1 complementary detector by F1 among remaining non-disqualified candidates
        eligible = [s for s in scores if s.name not in disqualified and s.recall_inj > 0.0]
        eligible.sort(key=lambda s: (s.f1_score, -s.fpr_clean), reverse=True)
        selected: List[str] = []
        for s in eligible:
            if s.name == "Probe1_BlockStep" and s.fpr_clean <= 0.01:
                selected.append(s.name)
                break
        for s in eligible:
            if s.name not in selected and len(selected) < 2:
                selected.append(s.name)
        if not selected:
            scores_sorted = sorted(scores, key=lambda s: (s.fpr_clean, -s.f1_score))
            selected = [scores_sorted[0].name] if scores_sorted else ["Probe1_BlockStep"]

        self.active_detectors = selected
        res = DiagnosticsSelectionResult(
            selected_detectors=selected,
            scores=scores,
            disqualified=disqualified,
        )
        self.last_result = res
        return res

    def run_active(
        self,
        context: np.ndarray,
        physics: Dict[str, Any],
        mase_denom: float,
        neighbor_contexts: Optional[List[np.ndarray]] = None,
    ) -> Tuple[bool, str, Dict[str, float]]:
        """Run the scenario-selected detectors and return (is_anomaly, triage_action, score_map)."""
        score_map: Dict[str, float] = {}
        hits: List[str] = []
        for name in self.active_detectors:
            det = self.registry[name]
            hit, sc = det.detect(context, physics, mase_denom, neighbor_contexts=neighbor_contexts)
            score_map[name] = float(sc)
            if hit:
                hits.append(name)

        if not hits:
            return False, "Pass_Normal", score_map

        # Triage: block-step / freeze -> Causal_Impute_Reinfer; PyOD-only outlier -> Shield_Training_Only
        if any(h in ("Probe1_BlockStep", "Probe1_ShortSpike_Freeze", "Ruptures_Pelt") for h in hits):
            return True, "Causal_Impute_Reinfer", score_map
        return True, "Shield_Training_Only", score_map
