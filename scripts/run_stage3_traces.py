"""Dump complete strictly-causal per-day traces for all 26 Phase 5 benchmarks.

Saves `results/traces_v2/<dataset>.npz` + `manifest.json` so Plane C (Laya v2)
experiments can iterate rapidly on real GPU Laya (421M) without recomputing the
CPU residual-expert fits on every trial. Also runs live GPU Chronos-2 re-inference
on the 3 Fault Governance datasets so fault traces are 100% faithful.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from chrono_harness.business_layer import BusinessProfileConfig
from chrono_harness.phase5_chronos2_harness import Phase5Chronos2Harness
from chrono_harness.tsfm_forward_selector import CALENDAR_KEYS, Chronos2ForwardEvaluator
from tsfm_eval.data_loader import build_datasets, build_deterministic_covariates, load_protocol
from tsfm_eval.hf_energy_loader import HF_CATEGORY_MAP, build_expanded_phase5_hf_datasets
from tsfm_eval.metrics import CATEGORY_MAP
from scripts.run_baselines import _load_c2_base_map
from tsfm_eval.metrics import _compute_matured_zscores
from tsfm_eval.metrics import _extract_future_nwp_dicts
from scripts.run_main_harness import BUSINESS_DOMAIN_MAP, OPSD_SELECTED


def _extract_calendar_arrays(origins: np.ndarray, cal_fn) -> Dict[str, np.ndarray]:
    n = len(origins)
    doy = np.zeros(n, dtype=np.int32)
    dow = np.zeros(n, dtype=np.int32)
    month = np.zeros(n, dtype=np.int32)
    is_wknd = np.zeros(n, dtype=np.bool_)
    is_hol = np.zeros(n, dtype=np.bool_)
    for t in range(n):
        d = origins[t].astype("datetime64[D]")
        s = str(d)
        year_start = np.datetime64(s[:4] + "-01-01")
        doy[t] = int((d - year_start).astype(np.int64)) + 1
        dow[t] = int((d.astype(np.int64) + 3) % 7)
        month[t] = int(s[5:7])
        is_wknd[t] = dow[t] >= 5
        is_hol[t] = bool(cal_fn(origins[t]))
    return {"doy": doy, "dow": dow, "month": month, "is_wknd": is_wknd, "is_hol": is_hol}


def _causal_nwp_summary(ex_d: Optional[List[Dict[str, np.ndarray]]], ex_k: List[str], n: int) -> np.ndarray:
    """Strictly causal 4-dim daily NWP summary: [mean_z, ramp_z, std_z, abs_diff_prev_z]."""
    out = np.zeros((n, 4), dtype=np.float32)
    if not ex_d or not ex_k:
        return out
    k_use = sorted(ex_k)
    K = len(k_use)
    run_sum = np.zeros(K, dtype=np.float64)
    run_sq = np.zeros(K, dtype=np.float64)
    cnt = 0
    prev_mean = np.zeros(K, dtype=np.float64)
    for t in range(n):
        d_t = ex_d[t]
        vals = np.stack([np.asarray(d_t[k], dtype=np.float64) for k in k_use], axis=1)  # (24, K)
        # Update running stats up to day t (future NWP forecast for day t is known at origin t!)
        cnt += vals.shape[0]
        run_sum += np.sum(vals, axis=0)
        run_sq += np.sum(vals ** 2, axis=0)
        mu = run_sum / max(cnt, 1)
        var = np.maximum(run_sq / max(cnt, 1) - mu ** 2, 1e-6)
        sd = np.sqrt(var)
        z = np.clip((vals - mu[None, :]) / sd[None, :], -4.0, 4.0)
        cur_mean = np.mean(z, axis=0)
        out[t, 0] = float(np.mean(cur_mean))
        out[t, 1] = float(np.mean(np.max(z, axis=0) - np.min(z, axis=0)))
        out[t, 2] = float(np.mean(np.std(z, axis=0)))
        out[t, 3] = float(np.mean(np.abs(cur_mean - prev_mean))) if t > 0 else 0.0
        prev_mean = cur_mean
    return out


def _causal_ctx_summary(contexts: List[np.ndarray], mase_denom: float) -> np.ndarray:
    """Strictly causal 4-dim context summary per day t from ds.contexts[t]."""
    n = len(contexts)
    out = np.zeros((n, 4), dtype=np.float32)
    den = max(float(mase_denom), 1e-6)
    for t in range(n):
        c = np.asarray(contexts[t], dtype=np.float64)
        c = c[np.isfinite(c)]
        if len(c) < 24:
            continue
        c24 = c[-24:]
        c168 = c[-168:] if len(c) >= 168 else c
        m24 = float(np.mean(c24))
        m168 = float(np.mean(c168))
        s24 = float(np.std(c24))
        s168 = float(np.std(c168))
        out[t, 0] = float(np.clip((m24 - m168) / den, -5.0, 5.0))       # level shift
        out[t, 1] = float(np.clip(s24 / den, 0.0, 10.0))               # short-term volatility
        out[t, 2] = float(np.clip(s24 / max(s168, 1e-6), 0.0, 5.0))    # vol ratio
        out[t, 3] = float(np.clip(np.mean(np.abs(np.diff(c24))) / den, 0.0, 5.0))  # ramp
    return out


def main() -> None:
    t0 = time.time()
    exp_dir = Path(__file__).resolve().parent.parent
    res_dir = exp_dir / "results"
    out_dir = res_dir / "traces_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    proto = load_protocol(exp_dir / "protocol.json")
    H = int(proto["forecasting_clock"]["horizon_hours"])
    max_ctx = int(proto["forecasting_clock"]["context_hours_max"])
    delay_h = int(proto["forecasting_clock"]["observation_delay_hours"])
    hf_prof = BusinessProfileConfig.from_json(exp_dir / "ontologies" / "hf_energy_nwp_ontology.json")
    opsd_prof = BusinessProfileConfig.from_json(exp_dir / "ontologies" / "power_grid_ontology.json")

    hf_ds, hf_covs = build_expanded_phase5_hf_datasets(horizon=H, delay_hours=delay_h, max_ctx_h=max_ctx)
    opsd_all = build_datasets(proto)
    opsd_ds = {k: opsd_all[k] for k in OPSD_SELECTED}
    opsd_covs = {
        k: build_deterministic_covariates(opsd_ds[k], CATEGORY_MAP[k], horizon=H, delay_hours=delay_h)
        for k in OPSD_SELECTED
    }

    specs = []
    for k, ds in hf_ds.items():
        has_exog = any(c not in CALENDAR_KEYS for c in hf_covs[k][0].keys())
        specs.append((k, HF_CATEGORY_MAP[k], ds, hf_covs[k], hf_prof, has_exog))
    for k in OPSD_SELECTED:
        specs.append((k, CATEGORY_MAP[k], opsd_ds[k], opsd_covs[k], opsd_prof, False))

    c2 = _load_c2_base_map(
        [(s[0], s[1], s[2], s[3], s[5]) for s in specs],
        res_dir / "cache", res_dir / "cache_phase3", res_dir / "cache_phase5", H, delay_h,
    )
    nb_ctxs = {s[0]: s[2].contexts for s in specs}
    nb_zs = _compute_matured_zscores(
        {s[0]: s[2] for s in specs},
        {s[0]: (c2[s[0]][0], c2[s[0]][1], 0.0) for s in specs},
    )

    c2_eval: Optional[Chronos2ForwardEvaluator] = None

    def _get_eval() -> Chronos2ForwardEvaluator:
        nonlocal c2_eval
        if c2_eval is None:
            print("  [GPU] Loading amazon/chronos-2 for live fault re-inference...", flush=True)
            c2_eval = Chronos2ForwardEvaluator(batch_size=64, horizon=H, delay_hours=delay_h)
        return c2_eval

    manifest: List[Dict[str, Any]] = []
    for name, cat, ds, covs, prof, has_exog in specs:
        biz = BUSINESS_DOMAIN_MAP[name]
        phys = "Wind" if name == "Wind_Opmeer_FreezeFault" else ("Solar" if name == "Solar_Westwoud_SpikeFault" else cat)
        npz_path = out_dir / f"{name}.npz"

        t1 = time.time()
        ref_pt, ref_q = c2[name]
        d_sel = np.load(res_dir / "cache_phase5" / f"c2_bidirsel_{name}.npz")
        ex_d, ex_k = _extract_future_nwp_dicts(covs, horizon=H) if has_exog else (None, [])

        live_fn = None
        if biz == "6_Fault_Ops":
            ev = _get_eval()
            reinfer_keys = sorted(covs[0].keys()) if has_exog else []
            live_cache_local: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

            def _live_reinfer(
                day_i: int,
                clean_ctx: np.ndarray,
                _ev=ev,
                _cov=covs,
                _keys=reinfer_keys,
                _nn=ds.non_negative,
                _lc=live_cache_local,
            ):
                if day_i not in _lc:
                    _lc[day_i] = _ev.predict_single_cleaned(clean_ctx, _cov[day_i], _keys, non_negative=_nn)
                return _lc[day_i]

            live_fn = _live_reinfer

        r = Phase5Chronos2Harness(prof, use_laya=False).run(
            ds, phys, (ref_pt, ref_q), (d_sel["point"], d_sel["quantiles"]),
            exogenous_dicts=ex_d, exogenous_keys=ex_k,
            neighbor_contexts_map=nb_ctxs, neighbor_z_map=nb_zs,
            live_reinfer_fn=live_fn,
            record_trace=True,
        )
        tr = r["trace"]
        N = len(tr)
        cal = _extract_calendar_arrays(ds.origins, prof.get_calendar_fn())
        nwp_sum = _causal_nwp_summary(ex_d, ex_k, N)
        ctx_sum = _causal_ctx_summary(ds.contexts, ds.mase_denom)

        views = np.stack([rec["views"] for rec in tr], axis=0).astype(np.float32)               # (N, 3, H)
        q_w_all = np.stack([rec["q_width_all"] for rec in tr], axis=0).astype(np.float32)       # (N, H)
        q_w_sel = np.stack([rec["q_width_sel"] for rec in tr], axis=0).astype(np.float32)       # (N, H)
        exp_raw = np.stack([rec["exp_raw"] for rec in tr], axis=0).astype(np.float32)           # (N, H)
        exp_shrunk = np.stack([rec["exp_shrunk"] for rec in tr], axis=0).astype(np.float32)     # (N, H)
        exp_alpha = np.array([rec["exp_alpha"] for rec in tr], dtype=np.float32)                # (N,)
        mem_res = np.stack([rec["mem_res"] for rec in tr], axis=0).astype(np.float32)           # (N, H)
        rag_conf = np.array([rec["rag_conf"] for rec in tr], dtype=np.float32)                  # (N,)
        hard = np.array([rec["hard"] for rec in tr], dtype=np.bool_)                            # (N,)
        is_anom = np.array([rec["is_anom"] for rec in tr], dtype=np.bool_)                      # (N,)
        shield = np.array([rec["shield"] for rec in tr], dtype=np.bool_)                        # (N,)
        e_val = np.array([rec["e_value"] for rec in tr], dtype=np.float32)                      # (N,)
        drift = np.array([rec["drift"] for rec in tr], dtype=np.bool_)                          # (N,)
        p_view = np.stack([rec["p_view"] for rec in tr], axis=0).astype(np.float32)             # (N, 3)
        night = np.stack([rec["night"] for rec in tr], axis=0).astype(np.bool_)                 # (N, H)

        np.savez_compressed(
            npz_path,
            views=views,
            q_width_all=q_w_all,
            q_width_sel=q_w_sel,
            exp_raw=exp_raw,
            exp_shrunk=exp_shrunk,
            exp_alpha=exp_alpha,
            mem_res=mem_res,
            rag_conf=rag_conf,
            hard=hard,
            is_anom=is_anom,
            shield=shield,
            e_value=e_val,
            drift=drift,
            p_view=p_view,
            night=night,
            det_pred=r["pred_pt"].astype(np.float32),
            ref_pt=ref_pt.astype(np.float32),
            targets=ds.targets.astype(np.float32),
            observed_targets=ds.observed_targets.astype(np.float32),
            valid_mask=ds.valid_mask.astype(np.bool_),
            doy=cal["doy"],
            dow=cal["dow"],
            month=cal["month"],
            is_wknd=cal["is_wknd"],
            is_hol=cal["is_hol"],
            nwp_summary=nwp_sum,
            ctx_summary=ctx_sum,
            mase_denom=np.float32(ds.mase_denom),
            maturity_lag=np.int32(ds.maturity_lag_days),
            non_negative=np.bool_(ds.non_negative),
            has_exog=np.bool_(has_exog),
        )

        vm = ds.valid_mask
        base_mae = float(np.mean(np.abs(ds.targets[vm] - ref_pt[vm])))
        det_mae = float(np.mean(np.abs(ds.targets[vm] - r["pred_pt"][vm])))
        det_gain = 100.0 * (base_mae - det_mae) / max(base_mae, 1e-12)
        phys_cfg = prof.ontology.asset_physics.get(phys, {})
        sim_dims = prof.ontology.get_similarity_spec(phys).get("active_dims", [])
        manifest.append({
            "dataset": name,
            "business": biz,
            "category": cat,
            "phys_category": phys,
            "is_fault": "Fault" in name,
            "n_days": int(N),
            "n_valid": int(np.sum(vm)),
            "mase_denom": float(ds.mase_denom),
            "maturity_lag": int(ds.maturity_lag_days),
            "non_negative": bool(ds.non_negative),
            "night_zero": bool(phys_cfg.get("night_zero", False)),
            "has_exog": bool(has_exog),
            "active_dims": list(sim_dims),
            "live_reinfer_calls": int(r["live_reinfer_calls"]),
            "det_gain_pct": round(det_gain, 4),
        })
        print(
            f"  [Trace {len(manifest):2d}/26] {name:26s} ({biz:13s}) N={N:3d} Det={det_gain:+6.2f}% "
            f"LiveRe={r['live_reinfer_calls']:2d} ({time.time()-t1:.1f}s)",
            flush=True,
        )

    if c2_eval is not None:
        c2_eval.close()

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    clean_gains = [m["det_gain_pct"] for m in manifest if not m["is_fault"]]
    all_gains = [m["det_gain_pct"] for m in manifest]
    print(f"\nDone! Clean-23 Det mean={np.mean(clean_gains):+.3f}%, All-26 Det mean={np.mean(all_gains):+.3f}% ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
