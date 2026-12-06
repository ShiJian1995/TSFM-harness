"""Fast GPU Pilot Simulator for Plane C v2 (Real Pretrained 421M Laya Continual Controller).

Uses the dumped causal traces (`results/traces_v2/*.npz`) and ALREADY-CACHED 421M Laya
representations (`results/traces_v2/laya_reprs/*.pt`) on CUDA to evaluate:
  - Det (exact reference from trace)
  - Frozen_Laya_v2 (zero-shot pretrained Laya, identical readiness mask, ZERO online updates)
  - Evolving_Laya_v2_Pure (whitened 421M Laya + continual adapter + 4x6h blocks + Trust-Region KL + CF-MAE + RLCD, NO Hedge!)
  - Evolving_Laya_v2_HedgeBase (Evolving Laya + Delayed-Hedge vs Chronos2_Base)
  - Evolving_Laya_v2_HedgeDet (Evolving Laya + Delayed-Hedge vs Det)
  - Optional `--ablations`: NoWhitening, NoBlocks, NoStratReplay, NoOOSGate, NoReadinessMask
  - Optional `--lodo`: Leave-One-Domain-Out cross-domain warm-start (`LODO_Frozen`, `LODO_Evolving`, `LODO_Evolving_HedgeDet`)

Reports exact statistical gates on the 23 independent clean benchmarks (+ Year-1/Year-2 /
Q1-Q8 maturation on the 14 two-year clean datasets), with the 3 fault datasets separate.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from chrono_harness.plane_c_laya_v2 import (
    CausalPerformanceTracker,
    DelayedHedgeSafetyEnvelope,
    LayaContinualControllerV2,
    LayaDayRepr,
    POLICY_SPECS,
    _ReplayDay,
    apply_block_policy_np,
    build_candidate_matrix,
)


def _load_trace(traces_dir: Path, meta: Dict[str, Any]) -> Dict[str, Any]:
    d = np.load(traces_dir / f"{meta['dataset']}.npz")
    return {k: d[k] for k in d.files}


def _build_all_states_and_cands(tr: Dict[str, Any], meta: Dict[str, Any]) -> Tuple[List[str], np.ndarray, List[bool]]:
    """Build strictly causal operational state cards, (N, 8, H) candidates, and burn-in readiness flags."""
    N = int(meta["n_days"])
    H = tr["targets"].shape[1]
    lag = int(meta["maturity_lag"])
    mase_denom = float(meta["mase_denom"])
    non_neg = bool(meta["non_negative"])
    night_zero = bool(meta["night_zero"])
    has_exog = bool(meta["has_exog"])

    tracker = CausalPerformanceTracker(mase_denom=mase_denom)
    cands_all = np.zeros((N, len(POLICY_SPECS), H), dtype=np.float32)
    states: List[str] = []
    exp_ready_all: List[bool] = []

    for t in range(N):
        s = t - lag
        if s >= 0:
            is_clean_s = not (bool(tr["hard"][s]) or bool(tr["shield"][s]))
            tracker.update(
                cands_all[s],
                tr["observed_targets"][s],
                non_negative=non_neg,
                night_mask=tr["night"][s],
                is_clean=is_clean_s,
            )

        v_sel = tr["views"][t, 0]
        v_all = tr["views"][t, 1]
        cands_all[t] = build_candidate_matrix(v_sel, v_all, tr["exp_raw"][t], tr["mem_res"][t])
        # Operational Readiness Mask (strictly causal): mask unvalidated residual expert ONLY during
        # Cold-Start burn-in (n_matured < 55 AND expert internal OOS alpha == 0). Applied identically
        # to Frozen Laya and Evolving Laya for 100% fair comparison!
        exp_ready_t = bool(float(tr["exp_alpha"][t]) > 1e-6 or tracker.n_matured >= 55)
        exp_ready_all.append(exp_ready_t)

        st = tracker.build_state(
            business=meta["business"],
            phys_category=meta["phys_category"],
            non_negative=non_neg,
            night_zero=night_zero,
            has_exog=has_exog,
            month=int(tr["month"][t]),
            dow=int(tr["dow"][t]),
            is_wknd=bool(tr["is_wknd"][t]),
            is_hol=bool(tr["is_hol"][t]),
            v_sel=v_sel,
            v_all=v_all,
            q_width_all=tr["q_width_all"][t],
            exp_raw=tr["exp_raw"][t],
            mem_res=tr["mem_res"][t],
            exp_alpha=float(tr["exp_alpha"][t]),
            rag_conf=float(tr["rag_conf"][t]),
            e_value=float(tr["e_value"][t]),
            is_anom=bool(tr["is_anom"][t]),
            drift=bool(tr["drift"][t]),
            nwp_summary=tr["nwp_summary"][t] if has_exog else None,
            ctx_summary=tr["ctx_summary"][t],
        )
        states.append(st)
    return states, cands_all, exp_ready_all


def _apply_hedge_post(
    preds_laya: np.ndarray,
    tr: Dict[str, Any],
    meta: Dict[str, Any],
    hedge_mode: str,
) -> Tuple[np.ndarray, float]:
    N, H = preds_laya.shape
    lag = int(meta["maturity_lag"])
    mase_denom = float(meta["mase_denom"])
    non_neg = bool(meta["non_negative"])
    hedge = DelayedHedgeSafetyEnvelope(mase_denom=mase_denom, maturity_lag=lag, init_laya_weight=0.5)
    out = np.zeros_like(preds_laya)
    ws: List[float] = []
    for t in range(N):
        s = t - lag
        if s >= 0:
            is_clean_s = not (bool(tr["hard"][s]) or bool(tr["shield"][s]))
            safe_s = tr["det_pred"][s] if hedge_mode == "det" else tr["ref_pt"][s]
            hedge.update(preds_laya[s], safe_s, tr["observed_targets"][s], is_clean=is_clean_s)
        if bool(tr["hard"][t]):
            out[t] = preds_laya[t]
            ws.append(1.0)
        else:
            w = hedge.get_laya_weight()
            safe_t = tr["det_pred"][t] if hedge_mode == "det" else tr["ref_pt"][t]
            o_t = w * preds_laya[t].astype(np.float64) + (1.0 - w) * safe_t.astype(np.float64)
            if non_neg:
                o_t = np.maximum(o_t, 0.0)
            if np.any(tr["night"][t]):
                o_t = np.where(tr["night"][t], 0.0, o_t)
            out[t] = o_t.astype(np.float32)
            ws.append(w)
    return out, float(np.mean(ws))


def _simulate_nonctx_mirror_descent_p8(
    tr: Dict[str, Any],
    meta: Dict[str, Any],
    cands_all: np.ndarray,
    exp_ready_all: List[bool],
    composite_grad: bool = True,
) -> np.ndarray:
    """Strictly causal non-contextual online entropic mirror descent on the exact same 4x6h P8 cube.

    Matches Plane C v2 on action space (8 vertices x 4x6h blocks), operational readiness mask,
    maturity lag L_mat, and clean-day gating, with ZERO context/Laya representation conditioning.
    """
    N = int(meta["n_days"])
    H = tr["targets"].shape[1]
    lag = int(meta["maturity_lag"])
    scale = max(float(meta["mase_denom"]), 1e-6)
    non_neg = bool(meta["non_negative"])
    n_pol = cands_all.shape[1]
    exp_mask = np.array([p[2] > 0.0 for p in POLICY_SPECS], dtype=np.bool_)

    log_w = np.zeros((4, n_pol), dtype=np.float64)
    probs_hist = np.zeros((N, 4, n_pol), dtype=np.float64)
    preds = np.zeros((N, H), dtype=np.float32)
    n_mat = 0
    step = max(1, H // 4)
    blocks = [(0, 6), (6, 12), (12, 18), (18, 24)] if H == 24 else [(0, step), (step, 2 * step), (2 * step, 3 * step), (3 * step, H)]

    for t in range(N):
        s = t - lag
        if s >= 0:
            is_clean_s = not (bool(tr["hard"][s]) or bool(tr["shield"][s]))
            y_s = tr["observed_targets"][s].astype(np.float64)
            if is_clean_s and np.all(np.isfinite(y_s)):
                n_mat += 1
                eta = np.sqrt(2.0 * np.log(float(n_pol)) / float((lag + 1) * max(n_mat, 1)))
                c_s = cands_all[s].astype(np.float64)
                if non_neg:
                    c_s = np.maximum(c_s, 0.0)
                if np.any(tr["night"][s]):
                    c_s[:, tr["night"][s]] = 0.0
                for b, (a, e) in enumerate(blocks):
                    if composite_grad:
                        # Subgradient of convex diurnal-block MAE loss w.r.t. simplex weights p_{s,b}
                        mix_b = probs_hist[s, b] @ c_s[:, a:e]
                        sgn = np.sign(mix_b - y_s[a:e])  # (6,)
                        g_b = np.mean(c_s[:, a:e] * sgn[None, :], axis=1) / scale
                        g_b = np.clip(g_b, -2.0, 2.0)
                    else:
                        # Direct vertex-wise bounded MAE loss (per-block Hedge / EG)
                        g_b = np.clip(np.mean(np.abs(c_s[:, a:e] - y_s[a:e][None, :]), axis=1) / (2.0 * scale), 0.0, 1.0)
                    if not exp_ready_all[s]:
                        g_b = np.where(exp_mask, 0.0, g_b)
                    log_w[b] = log_w[b] - eta * g_b
                    log_w[b] -= np.max(log_w[b])
                    log_w[b] = np.clip(log_w[b], -20.0, 0.0)

        if bool(tr["hard"][t]):
            preds[t] = tr["det_pred"][t].copy()
            probs_hist[t] = 1.0 / n_pol
        else:
            p_t = np.zeros((4, n_pol), dtype=np.float64)
            for b in range(4):
                lw = log_w[b].copy()
                if not exp_ready_all[t]:
                    lw[exp_mask] = -1e9
                lw -= np.max(lw)
                w = np.exp(np.clip(lw, -30.0, 0.0))
                p_t[b] = w / max(float(np.sum(w)), 1e-12)
            probs_hist[t] = p_t
            preds[t] = apply_block_policy_np(p_t, cands_all[t], non_negative=non_neg, night_mask=tr["night"][t])
    return preds


def _simulate_dataset(
    ctrl: LayaContinualControllerV2,
    tr: Dict[str, Any],
    meta: Dict[str, Any],
    cands_all: np.ndarray,
    exp_ready_all: List[bool],
    reprs: List[LayaDayRepr],
    evolving: bool,
    warm_state: Optional[Dict[str, torch.Tensor]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    N = int(meta["n_days"])
    H = tr["targets"].shape[1]
    lag = int(meta["maturity_lag"])
    mase_denom = float(meta["mase_denom"])
    non_neg = bool(meta["non_negative"])

    ctrl.set_warm_start_state(warm_state)
    ctrl.reset_for_dataset(seed=seed)

    preds_laya = np.zeros((N, H), dtype=np.float32)
    for t in range(N):
        s = t - lag
        if s >= 0:
            is_clean_s = not (bool(tr["hard"][s]) or bool(tr["shield"][s]))
            y_s = tr["observed_targets"][s]
            ctrl.archive_and_maybe_update(
                day_idx=s,
                month=int(tr["month"][s]),
                is_wknd=bool(tr["is_wknd"][s]),
                rep=reprs[s],
                cands_8xH=cands_all[s],
                y_obs=y_s,
                night_mask=tr["night"][s],
                mase_denom=mase_denom,
                non_negative=non_neg,
                is_clean=is_clean_s,
                evolving=evolving,
                exp_ready=exp_ready_all[s],
            )

        if bool(tr["hard"][t]):
            preds_laya[t] = tr["det_pred"][t].copy()
        else:
            probs_4x8 = ctrl.predict_from_repr(reprs[t], exp_ready=exp_ready_all[t])
            preds_laya[t] = apply_block_policy_np(probs_4x8, cands_all[t], non_negative=non_neg, night_mask=tr["night"][t])

    return {
        "pred": preds_laya,
        "updates_acc": ctrl.accepted_updates,
        "updates_rej": ctrl.rejected_updates,
    }


def _eval_pred(tr: Dict[str, Any], pred: np.ndarray) -> Dict[str, float]:
    y = tr["targets"].astype(np.float64)
    ref = tr["ref_pt"].astype(np.float64)
    p = pred.astype(np.float64)
    vm = tr["valid_mask"]
    idx = np.where(vm)[0]

    def _gain(sel: np.ndarray) -> float:
        if len(sel) == 0:
            return np.nan
        mb = float(np.mean(np.abs(y[sel] - ref[sel])))
        mp = float(np.mean(np.abs(y[sel] - p[sel])))
        return 100.0 * (mb - mp) / max(mb, 1e-12)

    out = {
        "Gain_pct": _gain(idx),
        "Cold60_pct": _gain(idx[:60]),
        "Mature_pct": _gain(idx[60:]) if len(idx) > 60 else np.nan,
        "Year1_pct": _gain(idx[:365]) if len(idx) >= 700 else np.nan,
        "Year2_pct": _gain(idx[365:]) if len(idx) >= 700 else np.nan,
    }
    if len(idx) >= 700:
        for q in range(8):
            q_sl = idx[q * 90 : (q + 1) * 90] if q < 7 else idx[630:]
            out[f"Q{q+1}"] = _gain(q_sl)
    else:
        for q in range(8):
            out[f"Q{q+1}"] = np.nan
    return out


def _train_lodo_prior(
    ctrl: LayaContinualControllerV2,
    train_datasets: List[Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, List[bool], List[LayaDayRepr]]],
    steps: int = 250,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Strictly domain-disjoint LODO pretraining of Laya's continual adapter on other domains."""
    ctrl.set_warm_start_state(None)
    ctrl.reset_for_dataset(seed=seed)
    rng = np.random.default_rng(seed)

    # Pre-whiten per training dataset for domain-invariant LODO adaptation
    pools: List[Tuple[List[_ReplayDay], float, bool]] = []
    for meta, tr, cands_all, exp_ready_all, reprs in train_datasets:
        N = int(meta["n_days"])
        den = float(meta["mase_denom"])
        nn_flag = bool(meta["non_negative"])
        items: List[_ReplayDay] = []
        for s in range(N):
            if not bool(tr["valid_mask"][s]) or bool(tr["hard"][s]) or bool(tr["shield"][s]):
                continue
            y_s = tr["observed_targets"][s]
            if not np.all(np.isfinite(y_s)):
                continue
            items.append(ctrl.make_replay_day(
                day_idx=s,
                month=int(tr["month"][s]),
                is_wknd=bool(tr["is_wknd"][s]),
                rep=reprs[s],
                cands_8xH=cands_all[s],
                y_obs=y_s,
                night_mask=tr["night"][s],
                mase_denom=den,
                non_negative=nn_flag,
                exp_ready=exp_ready_all[s],
            ))
        if items:
            # Per-dataset z-score whitening on CPU/GPU so LODO learns domain-invariant contextual modulation
            if ctrl.enable_whitening:
                c_stk = torch.stack([it.cls_t for it in items], dim=0)
                m_stk = torch.stack([it.m_t for it in items], dim=0)
                c_mu, c_sd = c_stk.mean(0), torch.clamp(c_stk.std(0), min=1e-4)
                m_mu, m_sd = m_stk.mean(0), torch.clamp(m_stk.std(0), min=1e-4)
                for it in items:
                    it.cls_t = torch.clamp((it.cls_t - c_mu) / c_sd, -4.0, 4.0)
                    it.m_t = torch.clamp((it.m_t - m_mu) / m_sd, -4.0, 4.0)
            pools.append((items, den, nn_flag))

    # Disable internal running whitening during LODO batch steps (already whitened per dataset!)
    prev_w = ctrl.enable_whitening
    ctrl.enable_whitening = False
    params = [p for _, p in ctrl.continual_named_parameters()]
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-2)
    for _ in range(steps):
        p_idx = int(rng.integers(0, len(pools)))
        items, den, nn_flag = pools[p_idx]
        k = min(batch_size, len(items))
        idxs = rng.choice(len(items), size=k, replace=False)
        batch = [items[int(i)] for i in idxs]
        opt.zero_grad(set_to_none=True)
        loss, _ = ctrl._compute_batch_losses(batch, mase_denom=den, non_negative=nn_flag, sigma=0.15, train_mode=True)
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
    ctrl.enable_whitening = prev_w
    return ctrl.export_continual_state()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast-6", action="store_true")
    parser.add_argument("--lodo", action="store_true")
    parser.add_argument("--ablations", action="store_true")
    parser.add_argument("--bottleneck-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--k-update", type=int, default=7)
    parser.add_argument("--grad-steps", type=int, default=10)
    parser.add_argument("--kl-lambda", type=float, default=0.0)
    parser.add_argument("--rlcd-weight", type=float, default=0.05)
    parser.add_argument("--anchor-lambda", type=float, default=1e-4)
    args = parser.parse_args()

    t0 = time.time()
    exp_dir = Path(__file__).resolve().parent.parent
    traces_dir = exp_dir / "results" / "traces_v2"
    with open(traces_dir / "manifest.json", "r", encoding="utf-8") as f:
        manifest: List[Dict[str, Any]] = json.load(f)

    if args.fast_6:
        fast_set = {
            "Liander_Solar_Oosterwolde",
            "Liander_Wind_Opmeer",
            "FEV_GEFCom14_Load",
            "FEV_EPF_DE_Price",
            "ETTh2_OT",
            "Solar_Westwoud_SpikeFault",
        }
        manifest = [m for m in manifest if m["dataset"] in fast_set]

    print("Loading real pretrained Laya (421M) on CUDA...", flush=True)
    ctrl = LayaContinualControllerV2(
        bottleneck_dim=args.bottleneck_dim,
        lr=args.lr,
        k_update=args.k_update,
        grad_steps=args.grad_steps,
        kl_lambda=args.kl_lambda,
        rlcd_weight=args.rlcd_weight,
        anchor_lambda=args.anchor_lambda,
        seed=42,
    )
    print(f"  Continual adapter params on top of frozen 421M Laya: {ctrl.count_continual_params():,}", flush=True)

    # 1. Load cached frozen 421M Laya representations (`laya_reprs/*.pt` — already on disk for all 26!)
    repr_cache_dir = traces_dir / "laya_reprs"
    repr_cache_dir.mkdir(parents=True, exist_ok=True)
    t_enc = time.time()
    cached_ds: List[Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, List[bool], List[LayaDayRepr]]] = []
    for meta in manifest:
        tr = _load_trace(traces_dir, meta)
        states, cands_all, exp_ready_all = _build_all_states_and_cands(tr, meta)
        rpath = repr_cache_dir / f"{meta['dataset']}.pt"
        if rpath.exists():
            blob = torch.load(rpath, map_location="cpu", weights_only=True)
            m_all, c_all, b_all = blob["m"], blob["c"], blob["b"]
            reprs = [LayaDayRepr(markers_h=m_all[i], cls_h=c_all[i], base_logits=b_all[i]) for i in range(len(states))]
        else:
            reprs = ctrl.extract_laya_reprs_batch(states, batch_size=32)
            torch.save({
                "m": torch.stack([r.markers_h for r in reprs], dim=0),
                "c": torch.stack([r.cls_h for r in reprs], dim=0),
                "b": torch.stack([r.base_logits for r in reprs], dim=0),
            }, rpath)
        cached_ds.append((meta, tr, cands_all, exp_ready_all, reprs))
    print(f"  Loaded 421M Laya reprs for {len(cached_ds)} datasets in {time.time()-t_enc:.1f}s", flush=True)

    lodo_ckpts: Dict[str, Dict[str, torch.Tensor]] = {}
    if args.lodo:
        domains = sorted({m["business"] for m, *_ in cached_ds})
        for dom in domains:
            other = [entry for entry in cached_ds if entry[0]["business"] != dom and not entry[0]["is_fault"]]
            if other:
                t_l = time.time()
                lodo_ckpts[dom] = _train_lodo_prior(ctrl, other, steps=250, batch_size=64, seed=42)
                print(f"  [LODO] Pretrained domain-disjoint Laya prior excluding {dom:13s} ({len(other)} ds, {time.time()-t_l:.1f}s)", flush=True)

    # (name, evolving, en_blk, en_strat, en_oos, en_white, en_ready, use_lodo, rlcd_w, hedge_derivs)
    base_runs = [
        ("Frozen_Laya_v2",        False, True, True, True, False, True,  False, args.rlcd_weight, []),
        ("Evolving_Laya_v2_Pure", True,  True, True, True, False, True,  False, args.rlcd_weight, [
            ("Evolving_Laya_v2_HedgeBase", "base"),
            ("Evolving_Laya_v2_HedgeDet",  "det"),
        ]),
    ]
    if args.ablations:
        base_runs.extend([
            ("Abl_NoReadinessMask", True, True,  True,  True,  False, False, False, args.rlcd_weight, []),
            ("Abl_NoBlocks",        True, False, True,  True,  False, True,  False, args.rlcd_weight, []),
            ("Abl_NoStratReplay",   True, True,  False, True,  False, True,  False, args.rlcd_weight, []),
            ("Abl_NoOOSGate",       True, True,  True,  False, False, True,  False, args.rlcd_weight, []),
            ("Abl_NoRLCD",          True, True,  True,  True,  False, True,  False, 0.0, [
                ("Abl_NoRLCD_HedgeDet", "det"),
            ]),
        ])
    if args.lodo:
        base_runs.extend([
            ("LODO_Frozen_Laya_v2",   False, True, True, True, False, True, True, args.rlcd_weight, []),
            ("LODO_Evolving_Laya_v2", True,  True, True, True, False, True, True, args.rlcd_weight, [
                ("LODO_Evolving_HedgeDet", "det"),
            ]),
        ])

    rows: List[Dict[str, Any]] = []
    for meta, tr, cands_all, exp_ready_all, reprs in cached_ds:
        m_det = _eval_pred(tr, tr["det_pred"])
        rows.append({
            "Dataset": meta["dataset"], "Business": meta["business"], "Fault": meta["is_fault"],
            "Method": "Det", **m_det, "AccUpd": 0, "RejUpd": 0, "HedgeW": 0.0,
        })

        if args.ablations:
            for nc_name, comp_g in [
                ("NonCtx_MirrorDescent_P8", True),
                ("NonCtx_VertexEG_P8", False),
            ]:
                p_nc = _simulate_nonctx_mirror_descent_p8(tr, meta, cands_all, exp_ready_all, composite_grad=comp_g)
                rows.append({
                    "Dataset": meta["dataset"], "Business": meta["business"], "Fault": meta["is_fault"],
                    "Method": nc_name, **_eval_pred(tr, p_nc),
                    "AccUpd": 0, "RejUpd": 0, "HedgeW": 1.0,
                })
                p_nc_h, w_nc_h = _apply_hedge_post(p_nc, tr, meta, hedge_mode="det")
                rows.append({
                    "Dataset": meta["dataset"], "Business": meta["business"], "Fault": meta["is_fault"],
                    "Method": f"{nc_name}_HedgeDet", **_eval_pred(tr, p_nc_h),
                    "AccUpd": 0, "RejUpd": 0, "HedgeW": w_nc_h,
                })

        for v_name, evolving, en_blk, en_strat, en_oos, en_white, en_ready, use_lodo, rlcd_w, hedge_derivs in base_runs:
            ctrl.enable_blocks = en_blk
            ctrl.enable_stratified_replay = en_strat
            ctrl.enable_oos_gate = en_oos
            ctrl.enable_whitening = en_white
            ctrl.enable_readiness_mask = en_ready
            ctrl.rlcd_weight = float(rlcd_w)
            warm = lodo_ckpts.get(meta["business"]) if use_lodo else None
            res = _simulate_dataset(
                ctrl, tr, meta, cands_all, exp_ready_all, reprs,
                evolving=evolving, warm_state=warm, seed=42,
            )
            met = _eval_pred(tr, res["pred"])
            rows.append({
                "Dataset": meta["dataset"], "Business": meta["business"], "Fault": meta["is_fault"],
                "Method": v_name, **met,
                "AccUpd": res["updates_acc"], "RejUpd": res["updates_rej"], "HedgeW": 1.0,
            })
            for h_name, h_mode in hedge_derivs:
                p_h, w_h = _apply_hedge_post(res["pred"], tr, meta, hedge_mode=h_mode)
                rows.append({
                    "Dataset": meta["dataset"], "Business": meta["business"], "Fault": meta["is_fault"],
                    "Method": h_name, **_eval_pred(tr, p_h),
                    "AccUpd": res["updates_acc"], "RejUpd": res["updates_rej"], "HedgeW": w_h,
                })

        ds_df = pd.DataFrame([r for r in rows if r["Dataset"] == meta["dataset"]]).set_index("Method")
        print(
            f"  {meta['dataset']:26s} | Det={ds_df.loc['Det','Gain_pct']:+6.2f}% | "
            f"Frz={ds_df.loc['Frozen_Laya_v2','Gain_pct']:+6.2f}% | "
            f"EvoPure={ds_df.loc['Evolving_Laya_v2_Pure','Gain_pct']:+6.2f}% "
            f"(C60={ds_df.loc['Evolving_Laya_v2_Pure','Cold60_pct']:+5.1f}%, acc={int(ds_df.loc['Evolving_Laya_v2_Pure','AccUpd'])}/{int(ds_df.loc['Evolving_Laya_v2_Pure','AccUpd']+ds_df.loc['Evolving_Laya_v2_Pure','RejUpd'])}) | "
            f"HD={ds_df.loc['Evolving_Laya_v2_HedgeDet','Gain_pct']:+6.2f}%",
            flush=True,
        )

    df = pd.DataFrame(rows)
    out_csv = exp_dir / "results" / ("pilot_plane_c_laya_v2_fast6.csv" if args.fast_6 else "pilot_plane_c_laya_v2_final.csv")
    df.to_csv(out_csv, index=False)

    for label, sub in [("CLEAN-23 (PRIMARY)", df[~df["Fault"]]), ("FAULT-3 (STRESS)", df[df["Fault"]])]:
        if sub.empty:
            continue
        print("\n" + "=" * 114)
        print(f"SCORECARD: {label} (N={sub['Dataset'].nunique()})")
        print("=" * 114)
        summary = sub.groupby("Method", sort=False).agg(
            Gain=("Gain_pct", "mean"),
            Cold60=("Cold60_pct", "mean"),
            Mature=("Mature_pct", "mean"),
            Year1=("Year1_pct", "mean"),
            Year2=("Year2_pct", "mean"),
            AccUpd=("AccUpd", "mean"),
            RejUpd=("RejUpd", "mean"),
            HedgeW=("HedgeW", "mean"),
        )
        print(summary.to_string(float_format=lambda x: f"{x:+.3f}" if np.isfinite(x) else "  nan"))

        if label.startswith("CLEAN") and sub["Dataset"].nunique() >= 5:
            piv = sub.pivot(index="Dataset", columns="Method", values="Gain_pct")
            det_v = piv["Det"].to_numpy()
            frz_v = piv["Frozen_Laya_v2"].to_numpy()
            print("\n--- PAIRED TWO-SIDED WILCOXON GATES (CLEAN DATASETS) ---")
            for m in piv.columns:
                if m == "Det":
                    continue
                v = piv[m].to_numpy()
                diff_det = v - det_v
                diff_frz = v - frz_v
                _, p_base = wilcoxon(v) if np.any(v != 0) else (0, 1.0)
                _, p_det = wilcoxon(diff_det) if np.any(diff_det != 0) else (0, 1.0)
                _, p_frz = wilcoxon(diff_frz) if np.any(diff_frz != 0) else (0, 1.0)
                print(
                    f"  {m:28s} | vs Base: {np.mean(v):+6.3f}% ({int(np.sum(v>0)):2d}/{len(v)}, p={p_base:.5f}) | "
                    f"vs Det: {np.mean(diff_det):+6.3f}% ({int(np.sum(diff_det>0)):2d}/{len(v)}, p={p_det:.5f}) | "
                    f"vs Frz: {np.mean(diff_frz):+6.3f}% ({int(np.sum(diff_frz>0)):2d}/{len(v)}, p={p_frz:.5f})"
                )

            if args.lodo and "LODO_Frozen_Laya_v2" in piv.columns and "LODO_Evolving_Laya_v2" in piv.columns:
                lf = piv["LODO_Frozen_Laya_v2"].to_numpy()
                le = piv["LODO_Evolving_Laya_v2"].to_numpy()
                diff_l = le - lf
                _, p_l = wilcoxon(diff_l) if np.any(diff_l != 0) else (0, 1.0)
                print(
                    f"  {'LODO_Evolving vs LODO_Frozen':28s} | delta: {np.mean(diff_l):+6.3f}% "
                    f"({int(np.sum(diff_l>0)):2d}/{len(diff_l)}, p={p_l:.5f})"
                )

            q_sub = sub.dropna(subset=["Q1", "Q8"])
            if not q_sub.empty:
                print(f"\n--- Q1-Q8 CONTINUAL EVOLUTION (2-YEAR CLEAN DATASETS, N={q_sub['Dataset'].nunique()}) ---")
                q_cols = [f"Q{i}" for i in range(1, 9)]
                print(q_sub.groupby("Method", sort=False)[q_cols].mean().to_string(float_format=lambda x: f"{x:+5.2f}"))

    print(f"\nSaved {out_csv} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
