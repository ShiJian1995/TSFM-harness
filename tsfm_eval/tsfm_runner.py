"""GPU batch inference runner & cache manager for open-source TSFMs (Chronos-2, TimesFM-2.5)."""

from __future__ import annotations

import glob
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from tsfm_eval.data_loader import EnergyDataset

TARGET_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
TIMESFM_SRC = os.environ.get("TIMESFM_SRC", "")


def _clip_non_neg(arr: np.ndarray, non_negative: bool) -> np.ndarray:
    return np.maximum(arr, 0.0) if non_negative else arr


def run_chronos2_all(
    datasets: Dict[str, EnergyDataset],
    cache_dir: Path,
    batch_size: int = 64,
    horizon: int = 24,
    delay_hours: int = 27,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """Run Chronos-2 on all datasets (with disk cache).
    Predicts total_h = delay_hours + horizon steps after last_vis, and slices [-horizon:]
    so predictions align exactly with [origin, origin + horizon - 1].
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    total_h = delay_hours + horizon
    results: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    todo = []
    for name in datasets:
        cpath = cache_dir / f"chronos2_{name}.npz"
        if cpath.exists():
            d = np.load(cpath)
            results[name] = (d["point"], d["quantiles"], float(d["infer_sec"]))
        else:
            todo.append(name)

    if not todo:
        print("[Chronos-2] All datasets loaded from cache.")
        return results

    os.environ["HF_HUB_OFFLINE"] = "1"
    from chronos import Chronos2Pipeline

    print(f"[Chronos-2] Loading amazon/chronos-2 on CUDA for {todo} (total_h={total_h}, slice last {horizon})...")
    t_load = time.time()
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
    q_list = list(pipe.quantiles)
    q_indices = [int(np.argmin(np.abs(np.array(q_list) - qv))) for qv in TARGET_QUANTILES]
    med_idx = q_indices[4]  # q = 0.5
    print(f"[Chronos-2] Loaded in {time.time() - t_load:.1f}s (q_indices={q_indices}).")

    for name in todo:
        ds = datasets[name]
        N = len(ds.contexts)
        pts = np.zeros((N, horizon), dtype=np.float32)
        qs = np.zeros((N, len(TARGET_QUANTILES), horizon), dtype=np.float32)

        t0 = time.time()
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            batch_inputs = [torch.tensor(ds.contexts[i], dtype=torch.float32).unsqueeze(0) for i in range(start, end)]
            with torch.no_grad():
                preds = pipe.predict(batch_inputs, prediction_length=total_h)
            for j, pred_t in enumerate(preds):
                # pred_t shape: (1, 21, total_h) -> slice exact target window [-horizon:]
                arr = pred_t[0, :, -horizon:].detach().cpu().numpy().astype(np.float32)
                pts[start + j] = arr[med_idx]
                qs[start + j] = arr[q_indices]

        infer_sec = time.time() - t0
        pts = _clip_non_neg(pts, ds.non_negative)
        qs = _clip_non_neg(qs, ds.non_negative)
        np.savez_compressed(cache_dir / f"chronos2_{name}.npz", point=pts, quantiles=qs, infer_sec=np.array(infer_sec))
        results[name] = (pts, qs, infer_sec)
        print(f"  [Chronos-2] {name:18s}: N={N}, time={infer_sec:.2f}s ({infer_sec/N*1000:.2f} ms/day)")

    del pipe
    torch.cuda.empty_cache()
    return results


def run_timesfm25_all(
    datasets: Dict[str, EnergyDataset],
    cache_dir: Path,
    batch_size: int = 64,
    horizon: int = 24,
    max_context: int = 512,
    delay_hours: int = 27,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """Run TimesFM-2.5-200M-PyTorch on all datasets (with disk cache)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    total_h = delay_hours + horizon
    results: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    todo = []
    for name in datasets:
        cpath = cache_dir / f"timesfm25_{name}.npz"
        if cpath.exists():
            d = np.load(cpath)
            results[name] = (d["point"], d["quantiles"], float(d["infer_sec"]))
        else:
            todo.append(name)

    if not todo:
        print("[TimesFM-2.5] All datasets loaded from cache.")
        return results

    if TIMESFM_SRC not in sys.path:
        sys.path.insert(0, TIMESFM_SRC)
    import timesfm

    snaps = glob.glob(
        os.path.expanduser(
            r"~\.cache\huggingface\hub\models--google--timesfm-2.5-200m-pytorch\snapshots\*\model.safetensors"
        )
    )
    if not snaps:
        raise FileNotFoundError("Local cached TimesFM-2.5 model.safetensors not found.")

    print(f"[TimesFM-2.5] Loading google/timesfm-2.5-200m-pytorch on CUDA for {todo} (total_h={total_h}, slice last {horizon})...")
    t_load = time.time()
    tfm = timesfm.TimesFM_2p5_200M_torch()
    tfm.model.load_checkpoint(snaps[0])
    tfm.compile(
        timesfm.ForecastConfig(
            max_context=max_context,
            max_horizon=max(64, total_h),
            per_core_batch_size=64,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
        )
    )
    print(f"[TimesFM-2.5] Loaded & compiled in {time.time() - t_load:.1f}s.")

    for name in todo:
        ds = datasets[name]
        N = len(ds.contexts)
        pts = np.zeros((N, horizon), dtype=np.float32)
        qs = np.zeros((N, len(TARGET_QUANTILES), horizon), dtype=np.float32)

        t0 = time.time()
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            batch_inputs = [ds.contexts[i].astype(np.float32) for i in range(start, end)]
            pf, qf = tfm.forecast(horizon=total_h, inputs=batch_inputs)
            # pf: (B, total_h), qf: (B, total_h, 10) -> slice exact target window [-horizon:]
            pts[start:end] = pf[:, -horizon:].astype(np.float32)
            qs[start:end] = np.transpose(qf[:, -horizon:, 1:10], (0, 2, 1)).astype(np.float32)

        infer_sec = time.time() - t0
        pts = _clip_non_neg(pts, ds.non_negative)
        qs = _clip_non_neg(qs, ds.non_negative)
        np.savez_compressed(cache_dir / f"timesfm25_{name}.npz", point=pts, quantiles=qs, infer_sec=np.array(infer_sec))
        results[name] = (pts, qs, infer_sec)
        print(f"  [TimesFM-2.5] {name:18s}: N={N}, time={infer_sec:.2f}s ({infer_sec/N*1000:.2f} ms/day)")

    del tfm
    torch.cuda.empty_cache()
    return results


def run_timesfm30_all(
    datasets: Dict[str, EnergyDataset],
    cache_dir: Path,
    batch_size: int = 64,
    horizon: int = 24,
    delay_hours: int = 27,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """Run TimesFM-3.0-PyTorch (330M) on all datasets (with disk cache)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    total_h = delay_hours + horizon
    results: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    todo = []
    for name in datasets:
        cpath = cache_dir / f"timesfm30_{name}.npz"
        if cpath.exists():
            d = np.load(cpath)
            results[name] = (d["point"], d["quantiles"], float(d["infer_sec"]))
        else:
            todo.append(name)

    if not todo:
        print("[TimesFM-3.0] All datasets loaded from cache.")
        return results

    os.environ["HF_HUB_OFFLINE"] = "1"
    from timesfm3 import TimesFM3Forecaster

    print(f"[TimesFM-3.0] Loading google/timesfm-3.0-pytorch on CUDA for {todo} (total_h={total_h}, slice last {horizon})...")
    t_load = time.time()
    fc = TimesFM3Forecaster.from_pretrained(
        "google/timesfm-3.0-pytorch",
        device="cuda",
        per_core_batch_size=batch_size,
        local_files_only=True,
    )
    print(f"[TimesFM-3.0] Loaded in {time.time() - t_load:.1f}s.")

    for name in todo:
        ds = datasets[name]
        N = len(ds.contexts)
        pts = np.zeros((N, horizon), dtype=np.float32)
        qs = np.zeros((N, len(TARGET_QUANTILES), horizon), dtype=np.float32)

        t0 = time.time()
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            batch_inputs = [ds.contexts[i].astype(np.float32) for i in range(start, end)]
            outs = fc.predict_batch(
                contexts=batch_inputs,
                horizon=total_h,
                return_quantiles=True,
                make_positive=ds.non_negative,
                sort_quantiles=True,
            )
            for j, o in enumerate(outs):
                # o.forecast: (total_h,), o.quantiles: (total_h, 9) for q10..q90
                pts[start + j] = np.asarray(o.forecast[-horizon:], dtype=np.float32)
                qs[start + j] = np.asarray(o.quantiles[-horizon:, :], dtype=np.float32).T

        infer_sec = time.time() - t0
        pts = _clip_non_neg(pts, ds.non_negative)
        qs = _clip_non_neg(qs, ds.non_negative)
        np.savez_compressed(cache_dir / f"timesfm30_{name}.npz", point=pts, quantiles=qs, infer_sec=np.array(infer_sec))
        results[name] = (pts, qs, infer_sec)
        print(f"  [TimesFM-3.0] {name:18s}: N={N}, time={infer_sec:.2f}s ({infer_sec/N*1000:.2f} ms/day)")

    del fc
    torch.cuda.empty_cache()
    return results


def run_l1_cleaned_reinference(
    datasets: Dict[str, EnergyDataset],
    category_map: Dict[str, str],
    cache_phase2_dir: Path,
    batch_size: int = 64,
    horizon: int = 24,
    delay_hours: int = 27,
) -> Dict[str, Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]]]:
    """Run real GPU re-inference for Chronos-2 & TimesFM-3.0 ONLY on Probe 1 v2 flagged origins.

    Strictly non-destructive: writes only to `cache_phase2_dir` (never touches Phase 1 `results/cache/`).
    Returns:
        out[ds_name]["chronos2"][day_idx] = (pt_24h, q_9x24)
        out[ds_name]["timesfm30"][day_idx] = (pt_24h, q_9x24)
    """
    from chrono_harness.fook_ontology import (
        ASSET_PHYSICS,
        GRID_TOPOLOGY,
        detect_context_block_spikes,
        sanitize_context_blocks,
    )

    cache_phase2_dir.mkdir(parents=True, exist_ok=True)
    total_h = delay_hours + horizon

    # 1. Scan all datasets causally with Probe 1 v2
    flagged_plan: Dict[str, Tuple[List[int], List[np.ndarray]]] = {}
    out: Dict[str, Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]]] = {
        name: {"chronos2": {}, "timesfm30": {}} for name in datasets
    }

    for name, ds in datasets.items():
        cat = category_map.get(name, "Load")
        # StressTest inherits Load physics
        phys_key = "Load" if cat == "StressTest" else cat
        phys = ASSET_PHYSICS.get(phys_key, ASSET_PHYSICS["Load"])
        nbs = [nb for nb in GRID_TOPOLOGY.get(name, []) if nb in datasets]

        f_idxs: List[int] = []
        f_ctxs: List[np.ndarray] = []
        for t in range(len(ds.contexts)):
            nb_ctxs = [datasets[nb].contexts[t] for nb in nbs if t < len(datasets[nb].contexts)]
            f_blks = detect_context_block_spikes(
                context=ds.contexts[t],
                physics=phys,
                mase_denom=ds.mase_denom,
                neighbor_contexts=nb_ctxs,
                delay_hours=delay_hours,
            )
            if f_blks:
                f_idxs.append(t)
                f_ctxs.append(sanitize_context_blocks(ds.contexts[t], f_blks, delay_hours=delay_hours))

        if f_idxs:
            flagged_plan[name] = (f_idxs, f_ctxs)
        print(f"  [L1 Probe1 v2] {name:18s}: flagged={len(f_idxs)} / {len(ds.contexts)} origins")

    # 2. Check cache for Chronos-2 & TimesFM-3.0 cleaned predictions
    todo_c2: List[str] = []
    todo_t30: List[str] = []
    for name, (f_idxs, _) in flagged_plan.items():
        c2_path = cache_phase2_dir / f"chronos2_{name}_l1clean.npz"
        t30_path = cache_phase2_dir / f"timesfm30_{name}_l1clean.npz"
        if c2_path.exists():
            d = np.load(c2_path)
            saved_idx = d["flagged_indices"].tolist()
            if saved_idx == f_idxs:
                for j, day_i in enumerate(saved_idx):
                    out[name]["chronos2"][day_i] = (d["point"][j], d["quantiles"][j])
            else:
                todo_c2.append(name)
        else:
            todo_c2.append(name)

        if t30_path.exists():
            d = np.load(t30_path)
            saved_idx = d["flagged_indices"].tolist()
            if saved_idx == f_idxs:
                for j, day_i in enumerate(saved_idx):
                    out[name]["timesfm30"][day_i] = (d["point"][j], d["quantiles"][j])
            else:
                todo_t30.append(name)
        else:
            todo_t30.append(name)

    # 3. GPU Re-Inference for Chronos-2 on flagged origins only
    if todo_c2:
        os.environ["HF_HUB_OFFLINE"] = "1"
        from chronos import Chronos2Pipeline

        print(f"[L1 Clean Chronos-2] Loading amazon/chronos-2 on CUDA for {todo_c2}...")
        pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
        q_list = list(pipe.quantiles)
        q_indices = [int(np.argmin(np.abs(np.array(q_list) - qv))) for qv in TARGET_QUANTILES]
        med_idx = q_indices[4]

        for name in todo_c2:
            ds = datasets[name]
            f_idxs, f_ctxs = flagged_plan[name]
            M = len(f_idxs)
            pts = np.zeros((M, horizon), dtype=np.float32)
            qs = np.zeros((M, len(TARGET_QUANTILES), horizon), dtype=np.float32)

            t0 = time.time()
            for start in range(0, M, batch_size):
                end = min(start + batch_size, M)
                batch_inputs = [torch.tensor(f_ctxs[i], dtype=torch.float32).unsqueeze(0) for i in range(start, end)]
                with torch.no_grad():
                    preds = pipe.predict(batch_inputs, prediction_length=total_h)
                for j, pred_t in enumerate(preds):
                    arr = pred_t[0, :, -horizon:].detach().cpu().numpy().astype(np.float32)
                    pts[start + j] = arr[med_idx]
                    qs[start + j] = arr[q_indices]

            infer_sec = time.time() - t0
            pts = _clip_non_neg(pts, ds.non_negative)
            qs = _clip_non_neg(qs, ds.non_negative)
            np.savez_compressed(
                cache_phase2_dir / f"chronos2_{name}_l1clean.npz",
                flagged_indices=np.asarray(f_idxs, dtype=np.int32),
                point=pts,
                quantiles=qs,
                infer_sec=np.array(infer_sec),
            )
            for j, day_i in enumerate(f_idxs):
                out[name]["chronos2"][day_i] = (pts[j], qs[j])
            print(f"  [L1 Clean Chronos-2] {name}: {M} cleaned origins in {infer_sec:.3f}s")

        del pipe
        torch.cuda.empty_cache()

    # 4. GPU Re-Inference for TimesFM-3.0 on flagged origins only
    if todo_t30:
        os.environ["HF_HUB_OFFLINE"] = "1"
        from timesfm3 import TimesFM3Forecaster

        print(f"[L1 Clean TimesFM-3.0] Loading google/timesfm-3.0-pytorch on CUDA for {todo_t30}...")
        fc = TimesFM3Forecaster.from_pretrained(
            "google/timesfm-3.0-pytorch",
            device="cuda",
            per_core_batch_size=batch_size,
            local_files_only=True,
        )

        for name in todo_t30:
            ds = datasets[name]
            f_idxs, f_ctxs = flagged_plan[name]
            M = len(f_idxs)
            pts = np.zeros((M, horizon), dtype=np.float32)
            qs = np.zeros((M, len(TARGET_QUANTILES), horizon), dtype=np.float32)

            t0 = time.time()
            for start in range(0, M, batch_size):
                end = min(start + batch_size, M)
                batch_inputs = [f_ctxs[i].astype(np.float32) for i in range(start, end)]
                outs = list(
                    fc.predict_batch(
                        contexts=batch_inputs,
                        horizon=total_h,
                        return_quantiles=True,
                        make_positive=ds.non_negative,
                        sort_quantiles=True,
                        padding_mode="none",
                    )
                )
                for j, o in enumerate(outs):
                    pts[start + j] = np.asarray(o.forecast[-horizon:], dtype=np.float32)
                    qs[start + j] = np.asarray(o.quantiles[-horizon:, :], dtype=np.float32).T

            infer_sec = time.time() - t0
            pts = _clip_non_neg(pts, ds.non_negative)
            qs = _clip_non_neg(qs, ds.non_negative)
            np.savez_compressed(
                cache_phase2_dir / f"timesfm30_{name}_l1clean.npz",
                flagged_indices=np.asarray(f_idxs, dtype=np.int32),
                point=pts,
                quantiles=qs,
                infer_sec=np.array(infer_sec),
            )
            for j, day_i in enumerate(f_idxs):
                out[name]["timesfm30"][day_i] = (pts[j], qs[j])
            print(f"  [L1 Clean TimesFM-3.0] {name}: {M} cleaned origins in {infer_sec:.3f}s")

        del fc
        torch.cuda.empty_cache()

    return out


def run_covariate_tsfms_all(
    datasets: Dict[str, EnergyDataset],
    category_map: Dict[str, str],
    cache_phase2_dir: Path,
    protocol: Optional[dict] = None,
    include_past_only: bool = False,
    custom_pf_covs: Optional[Dict[str, List[Dict[str, np.ndarray]]]] = None,
    tag_override: Optional[str] = None,
    batch_size: int = 64,
    horizon: int = 24,
    delay_hours: int = 27,
) -> Tuple[
    Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    Dict[str, Tuple[np.ndarray, np.ndarray, float]],
]:
    """Run Chronos-2 & TimesFM-3.0 with strictly causal covariates, cached to `cache_phase2_dir`.

    Supports either OPSD deterministic covariates (`custom_pf_covs=None`) or pre-built NWP/meteorological
    past+future covariates (`custom_pf_covs`).
    """
    from tsfm_eval.data_loader import (
        FORBIDDEN_FUTURE_COVARIATE_PATTERNS,
        build_deterministic_covariates,
        build_past_only_covariates,
    )

    cache_phase2_dir.mkdir(parents=True, exist_ok=True)
    total_h = delay_hours + horizon
    if tag_override is not None:
        tag = tag_override
    else:
        tag = "cov_detfuture_pastonly" if include_past_only else "cov_detfuture"

    c2_res: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    t30_res: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    todo_c2: List[str] = []
    todo_t30: List[str] = []

    for name in datasets:
        c2_path = cache_phase2_dir / f"chronos2_{name}_{tag}.npz"
        t30_path = cache_phase2_dir / f"timesfm30_{name}_{tag}.npz"
        if c2_path.exists():
            d = np.load(c2_path)
            c2_res[name] = (d["point"], d["quantiles"], float(d["infer_sec"]))
        else:
            todo_c2.append(name)
        if t30_path.exists():
            d = np.load(t30_path)
            t30_res[name] = (d["point"], d["quantiles"], float(d["infer_sec"]))
        else:
            todo_t30.append(name)

    if not todo_c2 and not todo_t30:
        print(f"[Covariate TSFMs ({tag})] All {len(datasets)} datasets loaded from cache.")
        return c2_res, t30_res

    # Build strictly causal covariates only for datasets needing inference
    needed = sorted(set(todo_c2) | set(todo_t30))
    det_covs: Dict[str, List[Dict[str, np.ndarray]]] = {}
    for name in needed:
        if custom_pf_covs is not None and name in custom_pf_covs:
            cov_list = custom_pf_covs[name]
        else:
            cat = category_map.get(name, "Load")
            cov_list = build_deterministic_covariates(datasets[name], cat, horizon=horizon, delay_hours=delay_hours)
        # Hard causal assertion: no forbidden columns & zero NaNs
        for k in cov_list[0].keys():
            for pat in FORBIDDEN_FUTURE_COVARIATE_PATTERNS:
                assert not k.endswith(pat), f"Forbidden non-causal future covariate detected: {k}"
        det_covs[name] = cov_list

    po_covs: Optional[Dict[str, List[Dict[str, np.ndarray]]]] = None
    if include_past_only and protocol is not None:
        po_covs = build_past_only_covariates(datasets, protocol)

    # 1. Chronos-2 covariate batch inference
    if todo_c2:
        os.environ["HF_HUB_OFFLINE"] = "1"
        from chronos import Chronos2Pipeline

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        print(f"[Chronos-2 {tag}] Loading amazon/chronos-2 on CUDA for {len(todo_c2)} datasets...")
        pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
        q_list = list(pipe.quantiles)
        q_indices = [int(np.argmin(np.abs(np.array(q_list) - qv))) for qv in TARGET_QUANTILES]
        med_idx = q_indices[4]

        for name in todo_c2:
            ds = datasets[name]
            N = len(ds.contexts)
            pts = np.zeros((N, horizon), dtype=np.float32)
            qs = np.zeros((N, len(TARGET_QUANTILES), horizon), dtype=np.float32)
            pf_list = det_covs[name]
            po_list = po_covs[name] if po_covs is not None else None

            t0 = time.time()
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                batch_inputs = []
                for i in range(start, end):
                    tgt = ds.contexts[i].astype(np.float32)
                    T_i = len(tgt)
                    past_d = {k: arr[:T_i] for k, arr in pf_list[i].items()}
                    fut_d = {k: arr[T_i : T_i + total_h] for k, arr in pf_list[i].items()}
                    if po_list is not None:
                        for pk, parr in po_list[i].items():
                            past_d[pk] = parr
                    batch_inputs.append({
                        "target": tgt,
                        "past_covariates": past_d,
                        "future_covariates": fut_d,
                    })
                with torch.no_grad():
                    preds = pipe.predict(batch_inputs, prediction_length=total_h)
                for j, pred_t in enumerate(preds):
                    arr = pred_t[0, :, -horizon:].detach().cpu().numpy().astype(np.float32)
                    pts[start + j] = arr[med_idx]
                    qs[start + j] = arr[q_indices]

            infer_sec = time.time() - t0
            pts = _clip_non_neg(pts, ds.non_negative)
            qs = _clip_non_neg(qs, ds.non_negative)
            np.savez_compressed(
                cache_phase2_dir / f"chronos2_{name}_{tag}.npz",
                point=pts,
                quantiles=qs,
                infer_sec=np.array(infer_sec),
            )
            c2_res[name] = (pts, qs, infer_sec)
            print(f"  [Chronos-2 {tag}] {name:18s}: N={N}, time={infer_sec:.2f}s ({infer_sec/N*1000:.2f} ms/day)")

        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"[Chronos-2 {tag}] Peak CUDA alloc VRAM: {peak_gb:.3f} GB")
        del pipe
        torch.cuda.empty_cache()

    # 2. TimesFM-3.0 covariate batch inference
    if todo_t30:
        os.environ["HF_HUB_OFFLINE"] = "1"
        from timesfm3 import TimesFM3Forecaster

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        print(f"[TimesFM-3.0 {tag}] Loading google/timesfm-3.0-pytorch on CUDA for {len(todo_t30)} datasets...")
        fc = TimesFM3Forecaster.from_pretrained(
            "google/timesfm-3.0-pytorch",
            device="cuda",
            per_core_batch_size=batch_size,
            local_files_only=True,
        )

        for name in todo_t30:
            ds = datasets[name]
            N = len(ds.contexts)
            pts = np.zeros((N, horizon), dtype=np.float32)
            qs = np.zeros((N, len(TARGET_QUANTILES), horizon), dtype=np.float32)
            pf_list = det_covs[name]
            po_list = po_covs[name] if po_covs is not None else None
            pf_keys = sorted(pf_list[0].keys())
            po_keys = sorted(po_list[0].keys()) if (po_list is not None and len(po_list[0]) > 0) else []
            assert 1 + len(pf_keys) + len(po_keys) <= 32, f"TimesFM-3.0 variate cap exceeded: {1+len(pf_keys)+len(po_keys)}"

            t0 = time.time()
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                batch_ctxs = [ds.contexts[i].astype(np.float32) for i in range(start, end)]
                batch_pf = [
                    np.stack([pf_list[i][k] for k in pf_keys], axis=0).astype(np.float32)
                    for i in range(start, end)
                ]
                batch_po = (
                    [
                        np.stack([po_list[i][k] for k in po_keys], axis=0).astype(np.float32)
                        for i in range(start, end)
                    ]
                    if po_keys
                    else None
                )
                outs = list(
                    fc.predict_batch(
                        contexts=batch_ctxs,
                        horizon=total_h,
                        past_only_covariates=batch_po,
                        past_future_covariates=batch_pf,
                        return_quantiles=True,
                        make_positive=ds.non_negative,
                        sort_quantiles=True,
                        padding_mode="none",
                    )
                )
                for j, o in enumerate(outs):
                    pts[start + j] = np.asarray(o.forecast[-horizon:], dtype=np.float32)
                    qs[start + j] = np.asarray(o.quantiles[-horizon:, :], dtype=np.float32).T

            infer_sec = time.time() - t0
            pts = _clip_non_neg(pts, ds.non_negative)
            qs = _clip_non_neg(qs, ds.non_negative)
            np.savez_compressed(
                cache_phase2_dir / f"timesfm30_{name}_{tag}.npz",
                point=pts,
                quantiles=qs,
                infer_sec=np.array(infer_sec),
            )
            t30_res[name] = (pts, qs, infer_sec)
            print(f"  [TimesFM-3.0 {tag}] {name:18s}: N={N}, time={infer_sec:.2f}s ({infer_sec/N*1000:.2f} ms/day)")

        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"[TimesFM-3.0 {tag}] Peak CUDA alloc VRAM: {peak_gb:.3f} GB")
        del fc
        torch.cuda.empty_cache()

    return c2_res, t30_res


def run_chronos_bolt_all(
    datasets: Dict[str, EnergyDataset],
    cache_dir: Path,
    batch_size: int = 64,
    horizon: int = 24,
    delay_hours: int = 27,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """Run Amazon Chronos-Bolt-Base (4th TSFM backbone, direct multi-step encoder-decoder) with disk cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    total_h = delay_hours + horizon
    results: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    todo = []
    for name in datasets:
        cpath = cache_dir / f"chronosbolt_{name}.npz"
        if cpath.exists():
            d = np.load(cpath)
            results[name] = (d["point"], d["quantiles"], float(d["infer_sec"]))
        else:
            todo.append(name)

    if not todo:
        print(f"[Chronos-Bolt] All {len(datasets)} datasets loaded from cache.")
        return results

    from chronos import ChronosBoltPipeline

    os.environ.pop("HF_HUB_OFFLINE", None)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"[Chronos-Bolt] Loading amazon/chronos-bolt-base on CUDA for {len(todo)} datasets (total_h={total_h})...")
    t_load = time.time()
    pipe = ChronosBoltPipeline.from_pretrained("amazon/chronos-bolt-base", device_map="cuda", dtype=torch.bfloat16)
    print(f"[Chronos-Bolt] Loaded in {time.time() - t_load:.1f}s.")

    for name in todo:
        ds = datasets[name]
        N = len(ds.contexts)
        pts = np.zeros((N, horizon), dtype=np.float32)
        qs = np.zeros((N, len(TARGET_QUANTILES), horizon), dtype=np.float32)

        t0 = time.time()
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            batch_inputs = [torch.tensor(ds.contexts[i], dtype=torch.float32) for i in range(start, end)]
            with torch.no_grad():
                # ChronosBoltPipeline.predict returns shape (B, 9, total_h) for quantiles 0.1..0.9
                preds = pipe.predict(batch_inputs, prediction_length=total_h)
            arr = preds[:, :, -horizon:].detach().cpu().float().numpy().astype(np.float32)
            qs[start:end] = arr
            pts[start:end] = arr[:, 4, :]  # q50 median

        infer_sec = time.time() - t0
        pts = _clip_non_neg(pts, ds.non_negative)
        qs = _clip_non_neg(qs, ds.non_negative)
        np.savez_compressed(cache_dir / f"chronosbolt_{name}.npz", point=pts, quantiles=qs, infer_sec=np.array(infer_sec))
        results[name] = (pts, qs, infer_sec)
        print(f"  [Chronos-Bolt] {name:24s}: N={N}, time={infer_sec:.2f}s ({infer_sec/N*1000:.2f} ms/day)")

    if torch.cuda.is_available():
        print(f"[Chronos-Bolt] Peak CUDA alloc VRAM: {torch.cuda.max_memory_allocated() / (1024**3):.3f} GB")
    del pipe
    torch.cuda.empty_cache()
    return results


def run_sundial_all(
    datasets: Dict[str, EnergyDataset],
    cache_dir: Path,
    batch_size: int = 32,
    horizon: int = 24,
    delay_hours: int = 27,
    num_samples: int = 20,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """Run THUML Sundial-Base-128M (5th TSFM backbone, flow-matching generative TSFM) with disk cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    total_h = delay_hours + horizon
    results: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    todo = []
    for name in datasets:
        cpath = cache_dir / f"sundial_{name}.npz"
        if cpath.exists():
            d = np.load(cpath)
            results[name] = (d["point"], d["quantiles"], float(d["infer_sec"]))
        else:
            todo.append(name)

    if not todo:
        print(f"[Sundial-128M] All {len(datasets)} datasets loaded from cache.")
        return results

    from transformers import AutoModelForCausalLM

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"[Sundial-128M] Loading thuml/sundial-base-128m on CUDA for {len(todo)} datasets (total_h={total_h})...")
    t_load = time.time()
    offline_only = os.environ.get("HF_HUB_OFFLINE") == "1"
    model = AutoModelForCausalLM.from_pretrained("thuml/sundial-base-128m", trust_remote_code=True, local_files_only=offline_only).to("cuda")
    model.eval()
    print(f"[Sundial-128M] Loaded in {time.time() - t_load:.1f}s.")

    q_arr = np.asarray(TARGET_QUANTILES, dtype=np.float64)
    for name in todo:
        ds = datasets[name]
        N = len(ds.contexts)
        pts = np.zeros((N, horizon), dtype=np.float32)
        qs = np.zeros((N, len(TARGET_QUANTILES), horizon), dtype=np.float32)

        t0 = time.time()
        # Group by context length so variable cold-start lengths (168..512) batch cleanly without padding drift
        len_groups: Dict[int, List[int]] = {}
        for idx, ctx in enumerate(ds.contexts):
            len_groups.setdefault(len(ctx), []).append(idx)

        for _, idxs in len_groups.items():
            for start in range(0, len(idxs), batch_size):
                sub_idx = idxs[start : start + batch_size]
                x = torch.tensor(np.stack([ds.contexts[i] for i in sub_idx], axis=0), dtype=torch.float32, device="cuda")
                # Manual RevIN + direct forward pass (bypasses transformers>=4.50 DynamicCache/position_ids bugs)
                means = x.mean(dim=1, keepdim=True)
                stdev = x.std(dim=1, keepdim=True, unbiased=False)
                stdev = torch.where(stdev > 1e-2, stdev, torch.ones_like(stdev))
                x_norm = (x - means) / stdev
                with torch.no_grad():
                    res = model(
                        input_ids=x_norm,
                        max_output_length=total_h,
                        revin=False,
                        num_samples=num_samples,
                        use_cache=False,
                        return_dict=True,
                    )
                    out = res.logits  # (B, num_samples, total_h)
                    if out.ndim == 3:
                        out = out * stdev.unsqueeze(1) + means.unsqueeze(1)
                    else:
                        out = (out * stdev + means).unsqueeze(1)
                samp = out[:, :, -horizon:].detach().cpu().float().numpy()  # (B, S, H)
                q_pred = np.quantile(samp, q_arr, axis=1)  # (9, B, H)
                q_pred = np.transpose(q_pred, (1, 0, 2)).astype(np.float32)  # (B, 9, H)
                for j, orig_i in enumerate(sub_idx):
                    qs[orig_i] = q_pred[j]
                    pts[orig_i] = q_pred[j, 4, :]

        infer_sec = time.time() - t0
        pts = _clip_non_neg(pts, ds.non_negative)
        qs = _clip_non_neg(qs, ds.non_negative)
        np.savez_compressed(cache_dir / f"sundial_{name}.npz", point=pts, quantiles=qs, infer_sec=np.array(infer_sec))
        results[name] = (pts, qs, infer_sec)
        print(f"  [Sundial-128M] {name:24s}: N={N}, time={infer_sec:.2f}s ({infer_sec/N*1000:.2f} ms/day)")

    if torch.cuda.is_available():
        print(f"[Sundial-128M] Peak CUDA alloc VRAM: {torch.cuda.max_memory_allocated() / (1024**3):.3f} GB")
    del model
    torch.cuda.empty_cache()
    return results
