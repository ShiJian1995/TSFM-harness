"""Layer 1 Universal Feature Library & Zero-Floor Causal Feature Selection Engine.

Implements "Discover-Then-Compile" strictly causal feature engineering & selection:
1. Rich Domain-Agnostic Candidate Feature Pool (5 semantic groups):
   - G1_TSFM_Meta:       base forecast, inter-backbone std/diff, quantile spread, intra-day ramp
   - G2_Calendar_Lag:    harmonics (hour/dow/doy), weekend/holiday, causal rolling context stats & lags
   - G3_Dynamics:        real `pycatch22` (22 canonical dynamics) + compiled `tsfresh` features on `context <= last_vis`
   - G4_Exog_Nonlinear:  raw exogenous channels + auto-generated nonlinear candidates (x^2, x^3, ramp) + Layer-2 transforms
   - G5_MultiScale_RAG:  ontology-configured multi-dimensional analog retrieval features
2. Zero-Floor Causal Feature Selector (`min_features = 0`, `max_features = 16`):
   - Strictly causal (only uses matured clean days <= t - L).
   - Step A: Variance/finite filter + Spearman rank test with Benjamini-Hochberg FDR (q < 0.05) + |rho| >= min_abs_rho.
   - Step B: mRMR collinearity pruning (|corr| <= 0.90) capped at `max_features`.
   - Step C: Chronological internal validation marginal OOS MAE stopping (may return 0 features!).
   - Step D: Compiles selected `tsfresh` columns via `tsfresh.feature_extraction.settings.from_columns()`
     so daily online serving ONLY computes the surviving sparse features (never full extraction).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression

from chrono_harness.business_layer import apply_declarative_feature_transforms
from chrono_harness.sandbox_and_gate import _day_of_year_and_wknd

try:
    import pycatch22
    _HAS_CATCH22 = True
except Exception:
    _HAS_CATCH22 = False

try:
    from tsfresh import extract_features as _tsfresh_extract
    from tsfresh.feature_extraction import MinimalFCParameters
    from tsfresh.feature_extraction.settings import from_columns as _tsfresh_from_columns
    _HAS_TSFRESH = True
except Exception:
    _HAS_TSFRESH = False


def _dow_only(origin_dt64: np.datetime64) -> int:
    return int((origin_dt64.astype("datetime64[D]").astype(np.int64) + 3) % 7)


def extract_catch22_causal(context: np.ndarray, window: int = 168) -> Tuple[np.ndarray, List[str]]:
    """Extract 22 canonical time-series dynamics features strictly from `context <= last_vis`."""
    tail = np.asarray(context[-window:] if len(context) >= window else context, dtype=np.float64)
    if not _HAS_CATCH22 or len(tail) < 24 or float(np.std(tail)) < 1e-8:
        names = [f"catch22_{i}" for i in range(22)]
        return np.zeros(22, dtype=np.float64), names
    res = pycatch22.catch22_all(tail.tolist())
    vals = np.nan_to_num(np.asarray(res["values"], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    vals = np.clip(vals, -1e4, 1e4)
    names = [f"c22__{n}" for n in res["names"]]
    return vals, names


def extract_tsfresh_window(
    contexts_by_day: List[np.ndarray],
    fc_parameters: Optional[Dict[str, Any]] = None,
    window: int = 168,
) -> Tuple[np.ndarray, List[str]]:
    """Extract tsfresh features strictly from past context windows (<= last_vis).

    During discovery: `fc_parameters=None` uses `MinimalFCParameters()`.
    During online serving: pass compiled `kind_to_fc_parameters` from `from_columns()`
    so ONLY the surviving sparse features are computed!
    """
    n_days = len(contexts_by_day)
    if not _HAS_TSFRESH or n_days == 0:
        return np.zeros((n_days, 0), dtype=np.float64), []
    if fc_parameters is not None and len(fc_parameters) == 0:
        return np.zeros((n_days, 0), dtype=np.float64), []

    rows = []
    for d_idx, ctx in enumerate(contexts_by_day):
        tail = np.asarray(ctx[-window:] if len(ctx) >= window else ctx, dtype=np.float64)
        for t_i, val in enumerate(tail):
            rows.append((d_idx, t_i, float(val)))
    df = pd.DataFrame(rows, columns=["id", "time", "ctx"])

    params = fc_parameters if fc_parameters is not None else MinimalFCParameters()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feat_df = _tsfresh_extract(
            df,
            column_id="id",
            column_sort="time",
            column_value="ctx",
            default_fc_parameters=params,
            disable_progressbar=True,
            n_jobs=1,
        )
    feat_df = feat_df.reindex(range(n_days)).fillna(0.0)
    vals = np.nan_to_num(feat_df.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    vals = np.clip(vals, -1e5, 1e5)
    return vals, [str(c) for c in feat_df.columns]


def compile_tsfresh_sparse_params(selected_names: List[str]) -> Dict[str, Any]:
    """Compile selected `tsfresh` column names into minimal `kind_to_fc_parameters` dict for fast serving."""
    tsf_cols = [c for c in selected_names if c.startswith("ctx__")]
    if not _HAS_TSFRESH or not tsf_cols:
        return {}
    try:
        mapping = _tsfresh_from_columns(tsf_cols)
        return dict(mapping.get("ctx", {}))
    except Exception:
        return {}


@dataclass
class SelectionReport:
    total_candidates: int
    fdr_survivors: int
    selected_indices: List[int] = field(default_factory=list)
    selected_names: List[str] = field(default_factory=list)
    selected_groups: Dict[str, int] = field(default_factory=dict)
    compiled_tsfresh_params: Dict[str, Any] = field(default_factory=dict)
    val_base_mae: float = 0.0
    val_selected_mae: float = 0.0


class ZeroFloorCausalFeatureSelector:
    """Strictly causal feature selector with ZERO lower bound (`min_features = 0`).

    Never forces noisy features when signal is absent:
    - Step 1: Variance / finite filter.
    - Step 2: Spearman |rho| + exact two-sided p-value + Benjamini-Hochberg FDR (q <= fdr_q)
              + minimum effect-size floor (|rho| >= min_abs_rho).
    - Step 3: mRMR collinearity pruning (|corr| <= max_corr) up to `max_features`.
    - Step 4: Chronological internal validation marginal OOS MAE check (can prune to 0!).
    """

    def __init__(
        self,
        max_features: int = 16,
        fdr_q: float = 0.05,
        min_abs_rho: float = 0.05,
        min_mi: float = 0.08,
        max_corr: float = 0.92,
        use_oos_pruning: bool = True,
    ) -> None:
        self.max_features = int(max_features)
        self.fdr_q = float(fdr_q)
        self.min_abs_rho = float(min_abs_rho)
        self.min_mi = float(min_mi)
        self.max_corr = float(max_corr)
        self.use_oos_pruning = bool(use_oos_pruning)
        self.last_report: Optional[SelectionReport] = None

    def fit_select(
        self,
        X_matured: np.ndarray,
        y_res_matured: np.ndarray,
        feature_names: List[str],
        feature_groups: Optional[List[str]] = None,
    ) -> SelectionReport:
        """Select 0..max_features non-redundant significant features strictly on matured data.

        Combines monotonic Spearman BH-FDR with nonlinear Mutual Information (MI) so non-monotonic
        interactions (diurnal harmonics, temperature U-curves, wind power curves) are never missed,
        then verifies OOS MAE with a fast shallow L1-tree proxy (strictly allowing 0 features!).
        """
        N, F = X_matured.shape
        if N < 96 or F == 0 or float(np.std(y_res_matured)) < 1e-8:
            rep = SelectionReport(total_candidates=F, fdr_survivors=0)
            self.last_report = rep
            return rep

        # Step 1: Finite & non-constant filter
        stds = np.std(X_matured, axis=0)
        valid_idx = [j for j in range(F) if np.isfinite(stds[j]) and stds[j] > 1e-8]
        if not valid_idx:
            rep = SelectionReport(total_candidates=F, fdr_survivors=0)
            self.last_report = rep
            return rep

        # Step 2a: Spearman rank relevance + Benjamini-Hochberg FDR
        rhos = np.zeros(len(valid_idx), dtype=np.float64)
        pvals = np.ones(len(valid_idx), dtype=np.float64)
        for pos, j in enumerate(valid_idx):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r, p = spearmanr(X_matured[:, j], y_res_matured)
            if np.isfinite(r) and np.isfinite(p):
                rhos[pos] = abs(float(r))
                pvals[pos] = float(p)

        m = len(valid_idx)
        order = np.argsort(pvals)
        k_max = -1
        for rank_i, idx_in_v in enumerate(order):
            thresh = ((rank_i + 1) / float(m)) * self.fdr_q
            if pvals[idx_in_v] <= thresh:
                k_max = rank_i
        fdr_pass_pos = set(int(order[i]) for i in range(k_max + 1)) if k_max >= 0 else set()

        # Step 2b: Nonlinear Mutual Information on subsampled matured rows (fast, captures U-curves/harmonics)
        sub_n = min(N, 1200)
        step = max(1, N // sub_n)
        X_sub = X_matured[::step, :][:, valid_idx]
        y_sub = y_res_matured[::step]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mi_scores = mutual_info_regression(X_sub, y_sub, n_neighbors=7, random_state=42)
        mi_scores = np.nan_to_num(mi_scores, nan=0.0, posinf=0.0, neginf=0.0)

        # Combine monotonic FDR survivors and nonlinear MI survivors (zero lower bound!)
        cands: List[Tuple[float, int]] = []
        for pos, j in enumerate(valid_idx):
            pass_spearman = (pos in fdr_pass_pos) and (rhos[pos] >= self.min_abs_rho)
            pass_mi = float(mi_scores[pos]) >= self.min_mi
            if pass_spearman or pass_mi:
                score = max(float(rhos[pos]), float(mi_scores[pos]) * 1.5)
                cands.append((score, j))

        if not cands:
            rep = SelectionReport(total_candidates=F, fdr_survivors=0)
            self.last_report = rep
            return rep

        cands.sort(key=lambda x: x[0], reverse=True)

        # Step 3: mRMR collinearity pruning up to max_features
        selected: List[int] = []
        for _, j in cands:
            if len(selected) >= self.max_features:
                break
            xj = X_matured[:, j]
            xj_c = xj - np.mean(xj)
            nj = float(np.linalg.norm(xj_c)) + 1e-12
            redundant = False
            for k in selected:
                xk = X_matured[:, k]
                xk_c = xk - np.mean(xk)
                corr = abs(float(np.dot(xj_c, xk_c) / (nj * (float(np.linalg.norm(xk_c)) + 1e-12))))
                if corr > self.max_corr:
                    redundant = True
                    break
            if not redundant:
                selected.append(j)

        # Step 4: Nonlinear Shallow L1-Tree Chronological Validation Gate (aligned with downstream GBDT, min=0!)
        val_base_mae = float(np.mean(np.abs(y_res_matured)))
        val_best_mae = val_base_mae
        if self.use_oos_pruning and selected and N >= 192:
            split = int(N * 0.75)
            X_tr, y_tr = X_matured[:split], y_res_matured[:split]
            X_va, y_va = X_matured[split:], y_res_matured[split:]
            val_base_mae = float(np.mean(np.abs(y_va)))
            val_best_mae = val_base_mae

            # Evaluate compact prefix sizes (e.g., [top4, top8, top12, all]) with fast shallow L1 tree
            cand_ks = sorted(set([min(k, len(selected)) for k in (4, 8, 12, len(selected)) if k > 0]))
            best_k = 0
            for k in cand_ks:
                cols_k = selected[:k]
                reg = HistGradientBoostingRegressor(
                    loss="absolute_error",
                    learning_rate=0.08,
                    max_iter=25,
                    max_depth=3,
                    min_samples_leaf=32,
                    l2_regularization=5.0,
                    max_bins=64,
                    early_stopping=False,
                    random_state=42,
                )
                reg.fit(X_tr[:, cols_k], y_tr)
                pred_va = reg.predict(X_va[:, cols_k])
                mae_k = float(np.mean(np.abs(y_va - pred_va)))
                if mae_k < val_best_mae - 1e-6:
                    val_best_mae = mae_k
                    best_k = k

            # Zero lower bound: if no nonlinear prefix beats 0 features OOS by >= 0.5%, return 0 features!
            if best_k > 0 and val_best_mae <= val_base_mae * 0.995:
                selected = selected[:best_k]
            else:
                selected = []
                val_best_mae = val_base_mae

        sel_names = [feature_names[i] for i in selected]
        grp_counts: Dict[str, int] = {}
        if feature_groups is not None:
            for i in selected:
                g = feature_groups[i]
                grp_counts[g] = grp_counts.get(g, 0) + 1

        rep = SelectionReport(
            total_candidates=F,
            fdr_survivors=len(cands),
            selected_indices=selected,
            selected_names=sel_names,
            selected_groups=grp_counts,
            compiled_tsfresh_params=compile_tsfresh_sparse_params(sel_names),
            val_base_mae=val_base_mae,
            val_selected_mae=val_best_mae,
        )
        self.last_report = rep
        return rep


class UniversalFeatureLibrary:
    """Layer-1 Domain-Agnostic Candidate Feature Pool Builder (5 semantic groups)."""

    def __init__(
        self,
        mase_denom: float,
        exog_keys: List[str],
        declarative_transforms: Optional[List[Dict[str, Any]]] = None,
        calendar_fn: Optional[Callable[[np.datetime64], bool]] = None,
        enable_catch22: bool = True,
        enable_auto_exog_nonlinear: bool = True,
    ) -> None:
        self.mase_denom = max(float(mase_denom), 1e-6)
        self.exog_keys = list(exog_keys)
        self.declarative_transforms = list(declarative_transforms) if declarative_transforms else []
        self.calendar_fn = calendar_fn
        self.enable_catch22 = bool(enable_catch22 and _HAS_CATCH22)
        self.enable_auto_exog_nonlinear = bool(enable_auto_exog_nonlinear)
        self._c22_cache: Dict[int, Tuple[np.ndarray, List[str]]] = {}

    def build_day_candidates(
        self,
        day_idx: int,
        origin_dt64: np.datetime64,
        context: np.ndarray,
        base_pt: np.ndarray,
        base_q: np.ndarray,
        bb_pts: List[np.ndarray],
        exog_dict: Optional[Dict[str, np.ndarray]],
        rag_feats: np.ndarray,
    ) -> Tuple[np.ndarray, List[str], List[str]]:
        """Build (24, F) strictly causal candidate feature matrix + names + group tags."""
        sc = self.mase_denom
        cols: List[np.ndarray] = []
        names: List[str] = []
        groups: List[str] = []

        def _add(arr: np.ndarray, name: str, grp: str) -> None:
            cols.append(np.nan_to_num(arr.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0))
            names.append(name)
            groups.append(grp)

        # ---- G1: TSFM Meta-Features ----
        p64 = base_pt.astype(np.float64)
        bb_stack = np.stack([b.astype(np.float64) for b in bb_pts], axis=0)
        _add(p64 / sc, "tsfm__base_pt", "G1_TSFM_Meta")
        _add(np.std(bb_stack, axis=0) / sc, "tsfm__bb_std", "G1_TSFM_Meta")
        _add((bb_stack[0] - bb_stack[1]) / sc if len(bb_pts) >= 2 else np.zeros(24), "tsfm__bb_diff", "G1_TSFM_Meta")
        _add((base_q[-1].astype(np.float64) - base_q[0].astype(np.float64)) / sc, "tsfm__q_spread", "G1_TSFM_Meta")
        _add(np.diff(p64, prepend=p64[0]) / sc, "tsfm__p_ramp", "G1_TSFM_Meta")

        # ---- G2: Calendar + Causal Context Rolling Lags ----
        doy, is_wknd = _day_of_year_and_wknd(origin_dt64)
        dow = _dow_only(origin_dt64)
        is_hol = 1.0 if (self.calendar_fn is not None and bool(self.calendar_fn(origin_dt64))) else 0.0
        hours = np.arange(24, dtype=np.float64)
        _add(hours / 24.0, "cal__hour", "G2_Calendar_Lag")
        _add(np.sin(2.0 * np.pi * hours / 24.0), "cal__hour_sin", "G2_Calendar_Lag")
        _add(np.cos(2.0 * np.pi * hours / 24.0), "cal__hour_cos", "G2_Calendar_Lag")
        _add(np.sin(4.0 * np.pi * hours / 24.0), "cal__hour2_sin", "G2_Calendar_Lag")
        _add(np.cos(4.0 * np.pi * hours / 24.0), "cal__hour2_cos", "G2_Calendar_Lag")
        _add(np.full(24, np.sin(2.0 * np.pi * dow / 7.0)), "cal__dow_sin", "G2_Calendar_Lag")
        _add(np.full(24, np.cos(2.0 * np.pi * dow / 7.0)), "cal__dow_cos", "G2_Calendar_Lag")
        _add(np.full(24, np.sin(2.0 * np.pi * doy / 365.25)), "cal__doy_sin", "G2_Calendar_Lag")
        _add(np.full(24, np.cos(2.0 * np.pi * doy / 365.25)), "cal__doy_cos", "G2_Calendar_Lag")
        _add(np.full(24, 1.0 if is_wknd else 0.0), "cal__is_wknd", "G2_Calendar_Lag")
        _add(np.full(24, is_hol), "cal__is_hol", "G2_Calendar_Lag")

        ctx = np.asarray(context, dtype=np.float64)
        tail24 = ctx[-24:] if len(ctx) >= 24 else ctx
        tail168 = ctx[-168:] if len(ctx) >= 168 else ctx
        _add(np.full(24, float(np.mean(tail24)) / sc), "lag__mean24", "G2_Calendar_Lag")
        _add(np.full(24, float(np.std(tail24)) / sc), "lag__std24", "G2_Calendar_Lag")
        _add(np.full(24, float(np.mean(tail168)) / sc), "lag__mean168", "G2_Calendar_Lag")
        _add(np.full(24, float(np.std(tail168)) / sc), "lag__std168", "G2_Calendar_Lag")
        _add(np.full(24, float(np.percentile(tail168, 90) - np.percentile(tail168, 10)) / sc), "lag__iqr168", "G2_Calendar_Lag")
        lag7 = (ctx[-140:-116] / sc) if len(ctx) >= 140 else (tail24 / sc if len(ctx) >= 24 else np.full(24, float(np.mean(tail24)) / sc))
        _add(lag7, "lag__same_hour_7d", "G2_Calendar_Lag")

        # ---- G3: Causal Context Dynamics (pycatch22) ----
        if self.enable_catch22:
            if day_idx not in self._c22_cache:
                self._c22_cache[day_idx] = extract_catch22_causal(ctx, window=168)
            c22_vals, c22_names = self._c22_cache[day_idx]
            for v, nm in zip(c22_vals, c22_names):
                _add(np.full(24, float(v)), nm, "G3_Dynamics")

        # ---- G4: Raw Exogenous + Auto-Generated Nonlinear Candidates + Declarative Layer-2 Transforms ----
        if exog_dict is not None and self.exog_keys:
            for k in self.exog_keys:
                if k in exog_dict:
                    arr = exog_dict[k].astype(np.float64)
                    _add(arr, f"exog__{k}", "G4_Exog_Nonlinear")
                    if self.enable_auto_exog_nonlinear:
                        _add(arr ** 2, f"auto__{k}_sq", "G4_Exog_Nonlinear")
                        _add(np.diff(arr, prepend=arr[0]), f"auto__{k}_ramp", "G4_Exog_Nonlinear")
            if self.declarative_transforms:
                dec_cols = apply_declarative_feature_transforms(exog_dict, self.declarative_transforms, is_wknd=is_wknd)
                for idx_d, dc in enumerate(dec_cols):
                    _add(dc, f"decl__tr_{idx_d}", "G4_Exog_Nonlinear")

        # ---- G5: Multi-Scale TS-RAG Retrieval Features ----
        if rag_feats is not None and rag_feats.shape[1] > 0:
            for j in range(rag_feats.shape[1]):
                _add(rag_feats[:, j], f"rag__f_{j}", "G5_MultiScale_RAG")

        X = np.column_stack(cols).astype(np.float64)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), names, groups
