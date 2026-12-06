"""Data-Rich Year-2 Regime Experiment (Year-1 Complete -> Year-2 Test) across 15 two-year public benchmarks.

Compares:
- FullY1 Offline Deep Models (DLinear_FullY1, PatchTST_FullY1, iTransformer_FullY1, TiDE_FullY1)
  trained on ALL Year-1 matured days (0..363) with ALL covariates (exogenous + calendar),
- Online Rolling Deep Models (DLinear, PatchTST, iTransformer, TiDE) from Step 2,
- Frozen Zero-Shot TSFMs (Chronos2_Base, TimesFM_3p0, Chronos_Bolt_Base, TimesFM_2p5_200M, Sundial_Base_128M),
- Existing TSFM Harnesses (C2_Additive_ACI, C2_DeltaAdapter, C2_FilterSel_Residual),
- Continually Evolving ChronoHarness (Phase5_Chronos2_Det, Abl_wo_DirC_LayaRLCD, Phase5_Chronos2_Laya).

Outputs:
- `results/ieee_tii_year2_datarich_15ds.csv`
- `results/ieee_tii_evolution_8quarters_15ds.csv`
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import argparse
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch

from chrono_harness.business_layer import BusinessProfileConfig
from chrono_harness.deep_baselines import run_deep_baseline_full_y1
from chrono_harness.phase4_hybrid import run_standalone_gbdt_baseline
from chrono_harness.phase5_chronos2_harness import Phase5Chronos2Harness
from chrono_harness.plane_c_laya_v2 import LayaContinualControllerV2
from chrono_harness.tsfm_forward_selector import CALENDAR_KEYS, Chronos2ForwardEvaluator
from tsfm_eval.data_loader import EnergyDataset, build_datasets, build_deterministic_covariates, load_protocol
from tsfm_eval.hf_energy_loader import HF_CATEGORY_MAP, build_expanded_phase5_hf_datasets
from tsfm_eval.metrics import compute_crps_pinball
from tsfm_eval.metrics import CATEGORY_MAP, _rel_gain
from scripts.run_baselines import (
    _load_c2_base_map,
    run_c2_additive_aci,
    run_c2_agaci,
    run_c2_delta_adapter,
    run_c2_elf_online_linear,
    run_c2_filter_sel_residual,
    run_ridge_lag_cov,
    run_seasonal_naive,
)
from tsfm_eval.metrics import _compute_matured_zscores
from tsfm_eval.metrics import _extract_future_nwp_dicts
from scripts.run_main_harness import BUSINESS_DOMAIN_MAP, OPSD_SELECTED

DEEP_MODELS = ("DLinear", "PatchTST", "iTransformer", "TiDE")


def _eval_slice(
    ds: EnergyDataset,
    pred_pt: np.ndarray,
    pred_q: np.ndarray,
    ref_pt: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, float]:
    y = ds.targets[mask]
    p = pred_pt[mask]
    q = pred_q[mask]
    r = ref_pt[mask]
    mae = float(np.mean(np.abs(y - p)))
    ref_mae = float(np.mean(np.abs(y - r)))
    mase = mae / max(ds.mase_denom, 1e-6)
    gain = _rel_gain(ref_mae, mae)
    crps = float(compute_crps_pinball(y, q) / max(ds.mase_denom, 1e-6))

    active = np.abs(y) > 1e-3
    if np.any(active):
        ya = y[active]
        lo = q[:, 0, :][active]
        hi = q[:, -1, :][active]
        cov80 = float(np.mean((ya >= lo) & (ya <= hi)))
        alpha = 0.20
        winkler = (hi - lo) + (2.0 / alpha) * np.maximum(lo - ya, 0.0) + (2.0 / alpha) * np.maximum(ya - hi, 0.0)
        winkler_norm = float(np.mean(winkler) / max(ds.mase_denom, 1e-6))
    else:
        cov80 = 0.80
        winkler_norm = 0.0

    return {
        "MAE": mae,
        "MASE": mase,
        "Gain_vs_C2_Y2_pct": gain,
        "CRPS_Norm": crps,
        "Active_CovGap80": abs(cov80 - 0.80),
        "Winkler80_Norm": winkler_norm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="IEEE TII Data-Rich Year-2 Comparison.")
    parser.add_argument("--split-day", type=int, default=365)
    args = parser.parse_args()

    t0_all = time.time()
    exp_dir = Path(__file__).resolve().parent.parent
    res_dir = exp_dir / "results"
    cache_p1 = res_dir / "cache"
    cache_p3 = res_dir / "cache_phase3"
    cache_p5 = res_dir / "cache_phase5"
    cache_tii = res_dir / "cache_tii_tsfms"
    cache_deep = res_dir / "cache_tii_deep_t3"
    cache_y1 = res_dir / "cache_tii_deep_y1_t3"
    cache_y1.mkdir(parents=True, exist_ok=True)

    proto = load_protocol(exp_dir / "protocol.json")
    horizon = int(proto["forecasting_clock"]["horizon_hours"])
    max_ctx = int(proto["forecasting_clock"]["context_hours_max"])
    delay_h = int(proto["forecasting_clock"]["observation_delay_hours"])

    hf_prof = BusinessProfileConfig.from_json(exp_dir / "ontologies" / "hf_energy_nwp_ontology.json")
    opsd_prof = BusinessProfileConfig.from_json(exp_dir / "ontologies" / "power_grid_ontology.json")

    hf_ds, hf_covs = build_expanded_phase5_hf_datasets(horizon=horizon, delay_hours=delay_h, max_ctx_h=max_ctx)
    opsd_all_ds = build_datasets(proto)
    opsd_ds = {k: opsd_all_ds[k] for k in OPSD_SELECTED}
    opsd_covs = {
        k: build_deterministic_covariates(opsd_ds[k], CATEGORY_MAP[k], horizon=horizon, delay_hours=delay_h)
        for k in OPSD_SELECTED
    }

    all_26_specs = []
    for k, ds in hf_ds.items():
        has_exog = any(col not in CALENDAR_KEYS for col in hf_covs[k][0].keys())
        all_26_specs.append((k, HF_CATEGORY_MAP[k], ds, hf_covs[k], hf_prof, has_exog))
    for k in OPSD_SELECTED:
        all_26_specs.append((k, CATEGORY_MAP[k], opsd_ds[k], opsd_covs[k], opsd_prof, False))

    # Full 26-dataset base map (needed for neighbor memory context)
    c2_base_all26 = _load_c2_base_map(
        [(sp[0], sp[1], sp[2], sp[3], sp[5]) for sp in all_26_specs],
        cache_p1, cache_p3, cache_p5, horizon, delay_h,
    )
    all_nb_ctxs = {sp[0]: sp[2].contexts for sp in all_26_specs}
    all_nb_zs = _compute_matured_zscores(
        {sp[0]: sp[2] for sp in all_26_specs},
        {sp[0]: (c2_base_all26[sp[0]][0], c2_base_all26[sp[0]][1], 0.0) for sp in all_26_specs},
    )

    # Filter to 2-year benchmarks (N >= 700 days)
    y2_specs = [sp for sp in all_26_specs if len(sp[2].origins) >= 700]
    print(f"[Year-2 Data-Rich] Selected {len(y2_specs)} two-year datasets (N >= 700).")

    laya_v2 = LayaContinualControllerV2(
        device="cuda" if torch.cuda.is_available() else "cpu",
        bottleneck_dim=32,
        lr=4e-3,
        k_update=7,
        grad_steps=10,
        rlcd_weight=0.05,
        anchor_lambda=1e-4,
        use_repr_cache=True,
        seed=42,
    )
    c2_eval: Optional[Chronos2ForwardEvaluator] = None

    y2_rows: List[Dict[str, object]] = []
    q_rows: List[Dict[str, object]] = []

    for ds_name, cat, ds, cov_list, prof, has_exog in y2_specs:
        biz = BUSINESS_DOMAIN_MAP[ds_name]
        phys_cat = "Wind" if ds_name == "Wind_Opmeer_FreezeFault" else ("Solar" if ds_name == "Solar_Westwoud_SpikeFault" else cat)
        ref_pt, ref_q = c2_base_all26[ds_name]
        d_sel = np.load(cache_p5 / f"c2_bidirsel_{ds_name}.npz")
        sel_pt, sel_q = d_sel["point"], d_sel["quantiles"]

        y2_mask = ds.valid_mask.copy()
        y2_mask[: args.split_day] = False

        preds_map: Dict[str, Tuple[str, np.ndarray, np.ndarray]] = {
            "Chronos2_Base": ("Tier3_TSFM", ref_pt, ref_q),
            "Chronos2_BidirSel": ("Tier4_Ours", sel_pt, sel_q),
        }

        # 1. Data-Rich FullY1 Deep Baselines (Year-1 complete -> Year-2 test)
        for m_name in DEEP_MODELS:
            cpath = cache_y1 / f"{m_name}_FullY1_{ds_name}.npz"
            if cpath.exists():
                d = np.load(cpath)
                pt, q = d["point"], d["quantiles"]
            else:
                pt, q, elapsed = run_deep_baseline_full_y1(
                    m_name, ds, cov_list, split_day=args.split_day, horizon=horizon
                )
                np.savez_compressed(cpath, point=pt, quantiles=q, elapsed_sec=np.array(elapsed))
                print(f"  [{m_name:12s}_FullY1] {ds_name:22s}: time={elapsed:.2f}s", flush=True)
            preds_map[f"{m_name}_FullY1"] = ("Tier2_Deep_FullY1", pt, q)

            # Online rolling Deep Baseline from Step 2
            d_on = np.load(cache_deep / f"{m_name}_{ds_name}.npz")
            preds_map[m_name] = ("Tier2_Deep_Online", d_on["point"], d_on["quantiles"])

        # 2. Other Zero-Shot TSFMs from Step 1 cache
        for t_label, prefix in [
            ("TimesFM_3p0", "timesfm30"),
            ("Chronos_Bolt_Base", "chronosbolt"),
            ("TimesFM_2p5_200M", "timesfm25"),
            ("Sundial_Base_128M", "sundial"),
        ]:
            tpath = cache_tii / f"{prefix}_{ds_name}.npz"
            if tpath.exists():
                dt = np.load(tpath)
                preds_map[t_label] = ("Tier3_TSFM", dt["point"], dt["quantiles"])

        # 3. Tier 1 & Tier 4 Existing Harnesses
        sn_pt, sn_q = run_seasonal_naive(ds, horizon=horizon, delay_hours=delay_h)
        preds_map["SeasonalNaive"] = ("Tier1_Stat", sn_pt, sn_q)
        rl_pt, rl_q = run_ridge_lag_cov(ds, cov_list, has_exog=has_exog, horizon=horizon, delay_hours=delay_h)
        preds_map["Ridge_LagCov"] = ("Tier1_ML", rl_pt, rl_q)

        exog_dicts, exog_keys = _extract_future_nwp_dicts(cov_list, horizon=horizon) if has_exog else (None, [])
        gb_pt, gb_q = run_standalone_gbdt_baseline(
            ds, phys_cat, prof.ontology, future_nwp_dicts=exog_dicts, nwp_keys=exog_keys, business_profile=prof
        )
        preds_map["Standalone_GBDT"] = ("Tier1_ML", gb_pt, gb_q)

        aci_pt, aci_q = run_c2_additive_aci(ds, ref_pt, ref_q)
        preds_map["C2_Additive_ACI"] = ("Tier4_Harness", aci_pt, aci_q)
        agaci_pt, agaci_q = run_c2_agaci(ds, ref_pt, ref_q)
        preds_map["C2_AgACI"] = ("Tier4_Harness", agaci_pt, agaci_q)
        elf_pt, elf_q = run_c2_elf_online_linear(ds, ref_pt, ref_q, horizon=horizon)
        preds_map["C2_ELF_OnlineLinear"] = ("Tier4_Harness", elf_pt, elf_q)
        flt_pt, flt_q = run_c2_filter_sel_residual(ds, ref_pt, ref_q, cov_list, has_exog=has_exog, horizon=horizon)
        preds_map["C2_FilterSel_Residual"] = ("Tier4_Harness", flt_pt, flt_q)
        da_pt, da_q = run_c2_delta_adapter(ds, ref_pt, ref_q, cov_list, has_exog=has_exog, horizon=horizon)
        preds_map["C2_DeltaAdapter"] = ("Tier4_Harness", da_pt, da_q)

        # 4. Evolving ChronoHarness (Det, Frozen Laya, Evolving Laya RLCD)
        live_fn = None
        if biz == "6_Fault_Ops":
            if c2_eval is None:
                c2_eval = Chronos2ForwardEvaluator(batch_size=64, horizon=horizon, delay_hours=delay_h)
            reinfer_keys = sorted(cov_list[0].keys()) if has_exog else []
            live_cache_local: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            def _live_reinfer(day_i: int, clean_ctx: np.ndarray, _ev=c2_eval, _cov=cov_list, _keys=reinfer_keys, _nn=ds.non_negative, _lc=live_cache_local):
                if day_i not in _lc:
                    _lc[day_i] = _ev.predict_single_cleaned(clean_ctx, _cov[day_i], _keys, non_negative=_nn)
                return _lc[day_i]
            live_fn = _live_reinfer

        r_det = Phase5Chronos2Harness(prof, use_laya=False, business_domain=biz).run(
            ds, phys_cat, (ref_pt, ref_q), (sel_pt, sel_q), exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
            neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs, live_reinfer_fn=live_fn,
        )
        r_frz = Phase5Chronos2Harness(
            prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=False, enable_laya_v2_hedge=False, business_domain=biz
        ).run(
            ds, phys_cat, (ref_pt, ref_q), (sel_pt, sel_q), exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
            neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs, live_reinfer_fn=live_fn,
        )
        r_laya_pure = Phase5Chronos2Harness(
            prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=True, enable_laya_v2_hedge=False, business_domain=biz
        ).run(
            ds, phys_cat, (ref_pt, ref_q), (sel_pt, sel_q), exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
            neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs, live_reinfer_fn=live_fn,
        )
        r_laya = Phase5Chronos2Harness(
            prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=True, enable_laya_v2_hedge=True, business_domain=biz
        ).run(
            ds, phys_cat, (ref_pt, ref_q), (sel_pt, sel_q), exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
            neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs, live_reinfer_fn=live_fn,
        )
        preds_map["Phase5_Chronos2_Det"] = ("Tier4_Ours", r_det["pred_pt"], r_det["pred_q"])
        preds_map["Abl_wo_DirC_LayaRLCD"] = ("Tier4_Ours", r_frz["pred_pt"], r_frz["pred_q"])
        preds_map["Phase5_Chronos2_Laya_Pure"] = ("Tier4_Ours", r_laya_pure["pred_pt"], r_laya_pure["pred_q"])
        preds_map["Phase5_Chronos2_Laya"] = ("Tier4_Ours", r_laya["pred_pt"], r_laya["pred_q"])
        print(f"  [Done Y2+Evo] {ds_name:24s} ({biz})", flush=True)

        # Evaluate Year-2 slice
        for m_name, (tier, pt, q) in preds_map.items():
            if not (np.all(np.isfinite(pt[y2_mask])) and np.all(np.isfinite(q[y2_mask]))):
                raise ValueError(f"Non-finite Year-2 prediction in {m_name} on {ds_name}")
            met = _eval_slice(ds, pt, q, ref_pt, y2_mask)
            y2_rows.append({"Business": biz, "Dataset": ds_name, "Category": cat, "Tier": tier, "Method": m_name, **met})

        # Evaluate 8-quarter continual evolution trajectory (Q1..Q8, 90-day bins)
        evo_methods = [
            "Chronos2_Base",
            "C2_DeltaAdapter",
            "iTransformer",
            "DLinear",
            "Phase5_Chronos2_Det",
            "Abl_wo_DirC_LayaRLCD",
            "Phase5_Chronos2_Laya_Pure",
            "Phase5_Chronos2_Laya",
        ]
        for q_idx in range(8):
            s_day = q_idx * 90
            e_day = min((q_idx + 1) * 90, len(ds.origins))
            q_mask = ds.valid_mask.copy()
            q_mask[:s_day] = False
            q_mask[e_day:] = False
            if not np.any(q_mask):
                continue
            ref_mae_q = float(np.mean(np.abs(ds.targets[q_mask] - ref_pt[q_mask])))
            for em in evo_methods:
                _, pt_e, _ = preds_map[em]
                mae_e = float(np.mean(np.abs(ds.targets[q_mask] - pt_e[q_mask])))
                q_rows.append({
                    "Business": biz,
                    "Dataset": ds_name,
                    "Quarter": f"Q{q_idx+1}",
                    "Quarter_Idx": q_idx + 1,
                    "Method": em,
                    "MASE": mae_e / max(ds.mase_denom, 1e-6),
                    "Gain_vs_C2_pct": _rel_gain(ref_mae_q, mae_e),
                })

    if c2_eval is not None:
        c2_eval.close()

    df_y2 = pd.DataFrame(y2_rows)
    df_q = pd.DataFrame(q_rows)
    out_y2 = res_dir / "ieee_tii_year2_datarich_15ds.csv"
    out_q = res_dir / "ieee_tii_evolution_8quarters_15ds.csv"
    df_y2.to_csv(out_y2, index=False)
    df_q.to_csv(out_q, index=False)

    for sub_title, sub_y2, sub_q in [
        ("CLEAN-14 PRIMARY TWO-YEAR BENCHMARKS", df_y2[df_y2["Business"] != "6_Fault_Ops"], df_q[df_q["Business"] != "6_Fault_Ops"]),
        ("ALL-15 TWO-YEAR BENCHMARKS", df_y2, df_q),
    ]:
        print("\n" + "=" * 114)
        print(f"YEAR-2 DATA-RICH LEADERBOARD — {sub_title} ({sub_y2['Dataset'].nunique()} DATASETS, elapsed={time.time()-t0_all:.1f}s)")
        print("=" * 114)
        summary = (
            sub_y2.groupby(["Tier", "Method"], as_index=False)
            .agg(
                Y2_MASE=("MASE", "mean"),
                Y2_Gain_pct=("Gain_vs_C2_Y2_pct", "mean"),
                Y2_CRPS=("CRPS_Norm", "mean"),
                Y2_Winkler80=("Winkler80_Norm", "mean"),
                Y2_CovGap80=("Active_CovGap80", "mean"),
            )
            .sort_values("Y2_MASE")
        )
        print(summary.to_string(index=False))
        qpiv = sub_q.pivot_table(index="Method", columns="Quarter", values="Gain_vs_C2_pct", aggfunc="mean")
        qcols = [f"Q{i}" for i in range(1, 9) if f"Q{i}" in qpiv.columns]
        print(f"\n--- 8-QUARTER CONTINUAL EVOLUTION TRAJECTORY ({sub_title}) ---")
        print(qpiv[qcols].round(2).to_string())

    print("\n=== YEAR-2 BY BUSINESS DOMAIN (FullY1 Deep vs Chronos2_Base vs Evolving Laya) ===")
    piv = df_y2.pivot_table(index="Business", columns="Method", values="Gain_vs_C2_Y2_pct", aggfunc="mean")
    cols_show = [c for c in ["DLinear_FullY1", "PatchTST_FullY1", "iTransformer_FullY1", "TiDE_FullY1", "C2_DeltaAdapter", "Phase5_Chronos2_Det", "Abl_wo_DirC_LayaRLCD", "Phase5_Chronos2_Laya_Pure", "Phase5_Chronos2_Laya"] if c in piv.columns]
    print(piv[cols_show].round(2).to_string())

    print(f"\nSaved: {out_y2}")
    print(f"Saved: {out_q}")


if __name__ == "__main__":
    main()
