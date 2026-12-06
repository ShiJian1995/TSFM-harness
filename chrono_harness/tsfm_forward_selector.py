"""Zero-Shot TSFM Forward-Pass Feature Selection (Strictly Causal, Zero Lower Bound).

Exploits the unique property of frozen covariate-aware Time Series Foundation Models
(Chronos-2, TimesFM-3.0): evaluating a candidate covariate subset requires ZERO training
or fine-tuning — only a single batched GPU forward pass over a short matured calibration
window (<= t - maturity_lag_days).

Key properties:
1. Backbone-specific: solves TSFM covariate asymmetry (e.g., Chronos-2 vs TimesFM-3.0
   responding oppositely to calendar or noisy NWP channels).
2. Zero lower bound (`min_features = 0`): if NO candidate feature improves zero-shot MAE
   over the univariate baseline on the matured calibration window, returns `[]` (univariate).
3. Strictly causal: evaluates ONLY on matured origins s <= t - lag, re-selected periodically
   (e.g., Day 24 + every 90 days for seasonal adaptation) or on drift alert.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


TARGET_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CALENDAR_KEYS = {
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "doy_sin", "doy_cos", "is_weekend", "is_eu_holiday",
}


@dataclass
class ForwardSelectionTrace:
    day_idx: int
    n_cal_days: int
    univariate_mae: float
    selected_units: List[str] = field(default_factory=list)
    selected_keys: List[str] = field(default_factory=list)
    selected_mae: float = 0.0
    rel_gain_pct: float = 0.0
    unit_marginal_gains: Dict[str, float] = field(default_factory=dict)
    eval_calls: int = 0


def build_candidate_units(all_cov_keys: Sequence[str]) -> Dict[str, List[str]]:
    """Group calendar harmonics into one atomic unit (`calendar_group`) and keep each NWP/exog/derived key individual."""
    units: Dict[str, List[str]] = {}
    cal_present = [k for k in sorted(all_cov_keys) if k in CALENDAR_KEYS]
    if cal_present:
        units["calendar_group"] = cal_present
    for k in sorted(all_cov_keys):
        if k not in CALENDAR_KEYS:
            units[k] = [k]
    return units


def augment_cov_list_with_derived_features(
    cov_list: List[Dict[str, np.ndarray]],
    feature_transforms: List[Dict[str, Any]],
) -> List[Dict[str, np.ndarray]]:
    """Direction A: Inject Layer-2 declarative derived features (e.g., v^3, net_load, HDD/CDD)
    directly into the covariate dict so frozen Chronos-2 can evaluate & select them zero-shot!
    """
    if not cov_list or not feature_transforms:
        return cov_list
    from chrono_harness.business_layer import apply_declarative_feature_transforms

    out: List[Dict[str, np.ndarray]] = []
    for d in cov_list:
        d_new = dict(d)
        derived = apply_declarative_feature_transforms(d, feature_transforms, is_wknd=False)
        for idx, arr in enumerate(derived):
            arr32 = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            d_new[f"derived_tr_{idx}"] = arr32
        out.append(d_new)
    return out


class TSFMForwardFeatureSelector:
    """Strictly causal greedy forward wrapper selector driven directly by frozen TSFM predictions.

    Zero lower bound (`min_features = 0`): never forces features that do not strictly
    improve the frozen TSFM's own prediction MAE on the matured calibration window.
    """

    def __init__(
        self,
        min_marginal_gain: float = 0.003,   # +0.3% vs univariate to enter candidate pool
        min_step_gain: float = 0.002,       # +0.2% vs current subset to be added
        max_units: int = 12,
    ) -> None:
        self.min_marginal_gain = float(min_marginal_gain)
        self.min_step_gain = float(min_step_gain)
        self.max_units = int(max_units)

    def select(
        self,
        day_idx: int,
        cal_indices: List[int],
        y_cal: np.ndarray,
        candidate_units: Dict[str, List[str]],
        predict_pt_fn: Callable[[List[int], List[str]], np.ndarray],
    ) -> ForwardSelectionTrace:
        """Run 3-step zero-shot forward selection strictly on matured `cal_indices`."""
        n_cal = len(cal_indices)
        if n_cal == 0:
            return ForwardSelectionTrace(day_idx=day_idx, n_cal_days=0, univariate_mae=0.0)

        eval_calls = 0
        # Step 1: Null univariate baseline (0 features)
        pt_null = predict_pt_fn(cal_indices, [])
        eval_calls += 1
        mae_null = float(np.mean(np.abs(y_cal - pt_null)))
        if mae_null <= 1e-8 or not candidate_units:
            return ForwardSelectionTrace(
                day_idx=day_idx,
                n_cal_days=n_cal,
                univariate_mae=mae_null,
                selected_mae=mae_null,
                eval_calls=eval_calls,
            )

        # Step 2: Single-unit marginal screening against univariate baseline
        unit_gains: Dict[str, float] = {}
        survivors: List[Tuple[float, str]] = []
        for u_name, u_keys in candidate_units.items():
            pt_u = predict_pt_fn(cal_indices, u_keys)
            eval_calls += 1
            mae_u = float(np.mean(np.abs(y_cal - pt_u)))
            rel_gain = (mae_null - mae_u) / mae_null
            unit_gains[u_name] = float(rel_gain * 100.0)
            if rel_gain >= self.min_marginal_gain:
                survivors.append((rel_gain, u_name))

        # Step 3: Greedy forward stepwise combination (starting from empty if no single unit passed!)
        if survivors:
            survivors.sort(key=lambda x: x[0], reverse=True)
            best_gain0, best_u0 = survivors[0]
            chosen_units: List[str] = [best_u0]
            chosen_keys: List[str] = list(candidate_units[best_u0])
            cur_mae = mae_null * (1.0 - best_gain0)

            for _, u_name in survivors[1:]:
                if len(chosen_units) >= self.max_units:
                    break
                trial_keys = chosen_keys + list(candidate_units[u_name])
                pt_tr = predict_pt_fn(cal_indices, trial_keys)
                eval_calls += 1
                mae_tr = float(np.mean(np.abs(y_cal - pt_tr)))
                step_gain = (cur_mae - mae_tr) / max(cur_mae, 1e-8)
                if step_gain >= self.min_step_gain:
                    chosen_units.append(u_name)
                    chosen_keys = trial_keys
                    cur_mae = mae_tr
        else:
            chosen_units = []
            chosen_keys = []
            cur_mae = mae_null

        # Step 4: Bidirectional search — evaluate AllFeats + 1-pass Backward Elimination from AllFeats!
        # Picks the strictly lowest calibration-MAE winner among {Null, GreedyForward, AllFeats, BackwardPruned}.
        all_keys_flat: List[str] = []
        all_unit_names = list(candidate_units.keys())
        for u_name in all_unit_names:
            all_keys_flat.extend(candidate_units[u_name])
        if len(all_unit_names) > len(chosen_units):
            pt_all = predict_pt_fn(cal_indices, all_keys_flat)
            eval_calls += 1
            mae_all = float(np.mean(np.abs(y_cal - pt_all)))
            # Fast 1-pass Leave-One-Out Backward Elimination from AllFeats (O(K) instead of O(K^2)!)
            bw_units = list(all_unit_names)
            bw_mae = mae_all
            if len(bw_units) >= 2 and len(bw_units) <= 14:
                drop_cands: List[Tuple[float, str]] = []
                for u_drop in bw_units:
                    trial_u = [u for u in bw_units if u != u_drop]
                    trial_k = [k for u in trial_u for k in candidate_units[u]]
                    pt_d = predict_pt_fn(cal_indices, trial_k)
                    eval_calls += 1
                    mae_d = float(np.mean(np.abs(y_cal - pt_d)))
                    if mae_d < mae_all * (1.0 - self.min_step_gain):
                        drop_cands.append((mae_d, u_drop))
                if drop_cands:
                    drop_cands.sort(key=lambda x: x[0])
                    # Best single-unit drop
                    best_single_mae, best_single_u = drop_cands[0]
                    bw_units = [u for u in all_unit_names if u != best_single_u]
                    bw_mae = best_single_mae
                    # Also test dropping all harmful units jointly in 1 single pass
                    if len(drop_cands) >= 2:
                        bad_set = {u for _, u in drop_cands}
                        joint_u = [u for u in all_unit_names if u not in bad_set]
                        if joint_u:
                            joint_k = [k for u in joint_u for k in candidate_units[u]]
                            pt_j = predict_pt_fn(cal_indices, joint_k)
                            eval_calls += 1
                            mae_j = float(np.mean(np.abs(y_cal - pt_j)))
                            if mae_j < bw_mae:
                                bw_units = joint_u
                                bw_mae = mae_j
            bw_keys = [k for u in bw_units for k in candidate_units[u]]

            if bw_mae < cur_mae * (1.0 - self.min_step_gain):
                chosen_units = bw_units
                chosen_keys = bw_keys
                cur_mae = bw_mae
            elif mae_all < cur_mae * (1.0 - self.min_step_gain):
                chosen_units = all_unit_names
                chosen_keys = all_keys_flat
                cur_mae = mae_all

        total_gain_pct = (mae_null - cur_mae) / mae_null * 100.0
        return ForwardSelectionTrace(
            day_idx=day_idx,
            n_cal_days=n_cal,
            univariate_mae=mae_null,
            selected_units=chosen_units,
            selected_keys=chosen_keys,
            selected_mae=cur_mae,
            rel_gain_pct=float(total_gain_pct),
            unit_marginal_gains=unit_gains,
            eval_calls=eval_calls,
        )


# ---------------------------------------------------------------------------
# Real Frozen GPU Evaluators (Chronos-2 & TimesFM-3.0)
# ---------------------------------------------------------------------------

class Chronos2ForwardEvaluator:
    """Keeps frozen amazon/chronos-2 loaded on CUDA for fast zero-shot subset evaluation."""

    def __init__(self, batch_size: int = 64, horizon: int = 24, delay_hours: int = 27) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        from chronos import Chronos2Pipeline

        self.batch_size = int(batch_size)
        self.horizon = int(horizon)
        self.total_h = int(delay_hours) + int(horizon)
        self.pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
        q_list = list(self.pipe.quantiles)
        self.q_indices = [int(np.argmin(np.abs(np.array(q_list) - qv))) for qv in TARGET_QUANTILES]
        self.med_idx = self.q_indices[4]

    def predict_subset(
        self,
        ds: Any,
        cov_list: List[Dict[str, np.ndarray]],
        indices: List[int],
        selected_keys: List[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = len(indices)
        pts = np.zeros((n, self.horizon), dtype=np.float32)
        qs = np.zeros((n, len(TARGET_QUANTILES), self.horizon), dtype=np.float32)

        for start in range(0, n, self.batch_size):
            end = min(start + self.batch_size, n)
            batch_inputs = []
            for pos in range(start, end):
                idx = indices[pos]
                tgt = ds.contexts[idx].astype(np.float32)
                if selected_keys:
                    T_i = len(tgt)
                    past_d = {k: cov_list[idx][k][:T_i] for k in selected_keys}
                    fut_d = {k: cov_list[idx][k][T_i : T_i + self.total_h] for k in selected_keys}
                    batch_inputs.append({"target": tgt, "past_covariates": past_d, "future_covariates": fut_d})
                else:
                    batch_inputs.append({"target": tgt})
            with torch.no_grad():
                preds = self.pipe.predict(batch_inputs, prediction_length=self.total_h)
            for j, pred_t in enumerate(preds):
                arr = pred_t[0, :, -self.horizon :].detach().cpu().numpy().astype(np.float32)
                pts[start + j] = arr[self.med_idx]
                qs[start + j] = arr[self.q_indices]

        if ds.non_negative:
            pts = np.maximum(pts, 0.0)
            qs = np.maximum(qs, 0.0)
        return pts, qs

    def predict_single_cleaned(
        self,
        clean_context: np.ndarray,
        cov_dict: Optional[Dict[str, np.ndarray]],
        selected_keys: List[str],
        non_negative: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Direction B: Real-time single-sample GPU re-inference (~20ms) on a causally sanitized context."""
        tgt = clean_context.astype(np.float32)
        if selected_keys and cov_dict is not None:
            T_i = len(tgt)
            past_d = {k: cov_dict[k][:T_i] for k in selected_keys if k in cov_dict}
            fut_d = {k: cov_dict[k][T_i : T_i + self.total_h] for k in selected_keys if k in cov_dict}
            item = {"target": tgt, "past_covariates": past_d, "future_covariates": fut_d}
        else:
            item = {"target": tgt}
        with torch.no_grad():
            pred_t = self.pipe.predict([item], prediction_length=self.total_h)[0]
        arr = pred_t[0, :, -self.horizon :].detach().cpu().numpy().astype(np.float32)
        pt = arr[self.med_idx]
        q = arr[self.q_indices]
        if non_negative:
            pt = np.maximum(pt, 0.0)
            q = np.maximum(q, 0.0)
        return pt, q

    def close(self) -> None:
        del self.pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class TimesFM30ForwardEvaluator:
    """Keeps frozen google/timesfm-3.0-pytorch loaded on CUDA for fast zero-shot subset evaluation."""

    def __init__(self, batch_size: int = 64, horizon: int = 24, delay_hours: int = 27) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        from timesfm3 import TimesFM3Forecaster

        self.batch_size = int(batch_size)
        self.horizon = int(horizon)
        self.total_h = int(delay_hours) + int(horizon)
        self.fc = TimesFM3Forecaster.from_pretrained(
            "google/timesfm-3.0-pytorch",
            device="cuda",
            per_core_batch_size=self.batch_size,
            local_files_only=True,
        )

    def predict_subset(
        self,
        ds: Any,
        cov_list: List[Dict[str, np.ndarray]],
        indices: List[int],
        selected_keys: List[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = len(indices)
        pts = np.zeros((n, self.horizon), dtype=np.float32)
        qs = np.zeros((n, len(TARGET_QUANTILES), self.horizon), dtype=np.float32)

        for start in range(0, n, self.batch_size):
            end = min(start + self.batch_size, n)
            batch_ctxs = [ds.contexts[indices[pos]].astype(np.float32) for pos in range(start, end)]
            if selected_keys:
                batch_pf = [
                    np.stack([cov_list[indices[pos]][k] for k in selected_keys], axis=0).astype(np.float32)
                    for pos in range(start, end)
                ]
            else:
                batch_pf = None
            outs = list(
                self.fc.predict_batch(
                    contexts=batch_ctxs,
                    horizon=self.total_h,
                    past_future_covariates=batch_pf,
                    return_quantiles=True,
                    make_positive=ds.non_negative,
                    sort_quantiles=True,
                    padding_mode="none",
                )
            )
            for j, o in enumerate(outs):
                pts[start + j] = np.asarray(o.forecast[-self.horizon :], dtype=np.float32)
                qs[start + j] = np.asarray(o.quantiles[-self.horizon :, :], dtype=np.float32).T

        if ds.non_negative:
            pts = np.maximum(pts, 0.0)
            qs = np.maximum(qs, 0.0)
        return pts, qs

    def predict_single_cleaned(
        self,
        clean_context: np.ndarray,
        cov_dict: Optional[Dict[str, np.ndarray]],
        selected_keys: List[str],
        non_negative: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Direction B: Real-time single-sample GPU re-inference (~20ms) on a causally sanitized context."""
        tgt = clean_context.astype(np.float32)
        if selected_keys and cov_dict is not None:
            T_i = len(tgt)
            past_d = {k: cov_dict[k][:T_i] for k in selected_keys if k in cov_dict}
            fut_d = {k: cov_dict[k][T_i : T_i + self.total_h] for k in selected_keys if k in cov_dict}
            item = {"target": tgt, "past_covariates": past_d, "future_covariates": fut_d}
        else:
            item = {"target": tgt}
        with torch.no_grad():
            pred_t = self.pipe.predict([item], prediction_length=self.total_h)[0]
        arr = pred_t[0, :, -self.horizon :].detach().cpu().numpy().astype(np.float32)
        pt = arr[self.med_idx]
        q = arr[self.q_indices]
        if non_negative:
            pt = np.maximum(pt, 0.0)
            q = np.maximum(q, 0.0)
        return pt, q

    def close(self) -> None:
        del self.fc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Strictly Causal Rolling Forward-Selected TSFM Inference
# ---------------------------------------------------------------------------

def run_rolling_tsfm_forward_selection(
    ds: Any,
    cov_list: List[Dict[str, np.ndarray]],
    evaluator: Any,
    cal_start_day: int = 24,
    cal_window: int = 21,
    reselect_every: int = 90,
    min_marginal_gain: float = 0.003,
    min_step_gain: float = 0.002,
    cold_start_keys: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[ForwardSelectionTrace]]:
    """Run strictly causal rolling TSFM inference with periodic zero-shot forward feature selection.

    - Days [0, cal_start_day): uses `cold_start_keys` (e.g., empty [] or NWP keys).
    - At t = cal_start_day and every `reselect_every` days: runs `TSFMForwardFeatureSelector`
      strictly on matured valid origins in [t - lag - cal_window, t - lag], then predicts
      the entire next block [t, min(N, t + reselect_every)) in one fast GPU batch using ONLY
      the selected feature subset `selected_keys`!
    """
    N = len(ds.origins)
    H = ds.targets.shape[1]
    lag = int(ds.maturity_lag_days)
    pts_out = np.zeros((N, H), dtype=np.float32)
    qs_out = np.zeros((N, len(TARGET_QUANTILES), H), dtype=np.float32)

    all_keys = sorted(cov_list[0].keys()) if cov_list else []
    cand_units = build_candidate_units(all_keys)
    selector = TSFMForwardFeatureSelector(min_marginal_gain=min_marginal_gain, min_step_gain=min_step_gain)
    traces: List[ForwardSelectionTrace] = []

    def _pred_pt(idxs: List[int], keys: List[str]) -> np.ndarray:
        pt, _ = evaluator.predict_subset(ds, cov_list, idxs, keys)
        return pt

    # 1. Cold-start block [0, cal_start_day)
    init_end = min(N, cal_start_day)
    init_keys = list(cold_start_keys) if cold_start_keys is not None else []
    if init_end > 0:
        pt0, q0 = evaluator.predict_subset(ds, cov_list, list(range(0, init_end)), init_keys)
        pts_out[:init_end] = pt0
        qs_out[:init_end] = q0

    # 2. Periodic causal selection + batched block serving
    cur_keys = init_keys
    for block_start in range(init_end, N, reselect_every):
        block_end = min(N, block_start + reselect_every)
        # Strictly causal matured origins <= block_start - lag
        max_s = block_start - lag
        min_s = max(0, max_s - cal_window + 1)
        cal_idxs = [s for s in range(min_s, max_s + 1) if ds.valid_mask[s] and np.all(np.isfinite(ds.observed_targets[s]))]

        if len(cal_idxs) >= 10:
            y_cal = ds.observed_targets[cal_idxs].astype(np.float64)
            tr = selector.select(block_start, cal_idxs, y_cal, cand_units, _pred_pt)
            traces.append(tr)
            cur_keys = list(tr.selected_keys)

        blk_idxs = list(range(block_start, block_end))
        pt_b, q_b = evaluator.predict_subset(ds, cov_list, blk_idxs, cur_keys)
        pts_out[block_start:block_end] = pt_b
        qs_out[block_start:block_end] = q_b

    return pts_out, qs_out, traces
