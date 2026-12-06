"""Phase 5 Full 26-Dataset 6-Business-Domain Benchmark & Ablation Runner (Single-TSFM: Chronos-2 Only).

ZERO multi-TSFM ensembling! Every single gain over frozen `Chronos-2` comes purely from
ChronoHarness Phase 5 operational intelligence (Directions A, B, C, D):
- 26 100% public benchmarks across 6 Business Domains (EVERY domain has >= 3 datasets!):
  1. Solar Power (4):       Liander_Solar_{Westwoud, Oosterwolde, Rotterdam}, FEV_Solar_Weather
  2. Wind Power (3):        Liander_Wind_{Dronten, Opmeer, Leeuwarden}
  3a. Dist/Weather Load (4): Liander_Feeder_{Edam, Eibergen, Naarden}, FEV_GEFCom14_Load
  3b. Grid Load (5):        OPSD {DE, ES, FR, NL, SE}_Load
  4. Spot Price (4):        FEV_EPF_{DE, BE, FR, NP}_Price
  5. Equipment (3):         ETTm2_OT, ETTh1_OT, ETTh2_OT
  6. Fault Governance (3):  DE_Load_DriftFault, Wind_Opmeer_FreezeFault, Solar_Westwoud_SpikeFault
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
from scipy.stats import wilcoxon

from chrono_harness.business_layer import BusinessProfileConfig
from chrono_harness.phase4_hybrid import run_standalone_gbdt_baseline
from chrono_harness.phase5_chronos2_harness import Phase5Chronos2Harness
from chrono_harness.plane_c_laya_v2 import LayaContinualControllerV2
from chrono_harness.tsfm_forward_selector import (
    CALENDAR_KEYS,
    Chronos2ForwardEvaluator,
    augment_cov_list_with_derived_features,
    run_rolling_tsfm_forward_selection,
)
from tsfm_eval.data_loader import build_datasets, build_deterministic_covariates, load_protocol
from tsfm_eval.hf_energy_loader import HF_CATEGORY_MAP, build_expanded_phase5_hf_datasets
from tsfm_eval.metrics import CATEGORY_MAP
from tsfm_eval.metrics import _compute_matured_zscores
from tsfm_eval.metrics import _eval_metrics, _extract_future_nwp_dicts
from tsfm_eval.tsfm_runner import run_chronos2_all, run_covariate_tsfms_all


BUSINESS_DOMAIN_MAP: Dict[str, str] = {
    "Liander_Solar_Westwoud": "1_Solar_Power",
    "Liander_Solar_Oosterwolde": "1_Solar_Power",
    "Liander_Solar_Rotterdam": "1_Solar_Power",
    "FEV_Solar_Weather": "1_Solar_Power",
    "Liander_Wind_Dronten": "2_Wind_Power",
    "Liander_Wind_Opmeer": "2_Wind_Power",
    "Liander_Wind_Leeuwarden": "2_Wind_Power",
    "Liander_Feeder_Edam": "3a_Dist_Load",
    "Liander_Feeder_Eibergen": "3a_Dist_Load",
    "Liander_Feeder_Naarden": "3a_Dist_Load",
    "FEV_GEFCom14_Load": "3a_Dist_Load",
    "DE_Load": "3b_Grid_Load",
    "ES_Load": "3b_Grid_Load",
    "FR_Load": "3b_Grid_Load",
    "NL_Load": "3b_Grid_Load",
    "SE_Load": "3b_Grid_Load",
    "FEV_EPF_DE_Price": "4_Spot_Price",
    "FEV_EPF_BE_Price": "4_Spot_Price",
    "FEV_EPF_FR_Price": "4_Spot_Price",
    "FEV_EPF_NP_Price": "4_Spot_Price",
    "ETTm2_OT": "5_Equipment",
    "ETTh1_OT": "5_Equipment",
    "ETTh2_OT": "5_Equipment",
    "DE_Load_DriftFault": "6_Fault_Ops",
    "Wind_Opmeer_FreezeFault": "6_Fault_Ops",
    "Solar_Westwoud_SpikeFault": "6_Fault_Ops",
}

OPSD_SELECTED = ["DE_Load", "ES_Load", "FR_Load", "NL_Load", "SE_Load", "ETTm2_OT", "DE_Load_DriftFault"]


def _load_or_run_c2_cache(
    cache_path: Path,
    run_fn,
) -> Tuple[np.ndarray, np.ndarray]:
    if cache_path.exists():
        d = np.load(cache_path)
        return d["point"], d["quantiles"]
    pt, q = run_fn()
    np.savez_compressed(cache_path, point=pt, quantiles=q)
    return pt, q


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast-6", action="store_true", help="Fast 6-domain verification on key diagnostic datasets")
    args = parser.parse_args()

    t0_all = time.time()
    exp_dir = Path(__file__).resolve().parent.parent
    res_dir = exp_dir / "results"
    cache_p1 = res_dir / "cache"
    cache_p3 = res_dir / "cache_phase3"
    cache_p5 = res_dir / "cache_phase5"
    cache_p5.mkdir(parents=True, exist_ok=True)

    proto = load_protocol(exp_dir / "protocol.json")
    horizon = int(proto["forecasting_clock"]["horizon_hours"])
    max_ctx = int(proto["forecasting_clock"]["context_hours_max"])
    delay_h = int(proto["forecasting_clock"]["observation_delay_hours"])

    # 1. Load Layer-2 Business Profiles
    hf_prof = BusinessProfileConfig.from_json(exp_dir / "ontologies" / "hf_energy_nwp_ontology.json")
    opsd_prof = BusinessProfileConfig.from_json(exp_dir / "ontologies" / "power_grid_ontology.json")

    # 2. Load all 26 public benchmarks (19 HF/Expanded + 7 OPSD)
    hf_ds, hf_covs = build_expanded_phase5_hf_datasets(horizon=horizon, delay_hours=delay_h, max_ctx_h=max_ctx)
    opsd_all_ds = build_datasets(proto)
    opsd_ds = {k: opsd_all_ds[k] for k in OPSD_SELECTED}
    opsd_covs = {
        k: build_deterministic_covariates(opsd_ds[k], CATEGORY_MAP[k], horizon=horizon, delay_hours=delay_h)
        for k in OPSD_SELECTED
    }

    # Pre-load existing Chronos-2 caches where available
    c2_opsd_uni = run_chronos2_all(opsd_ds, cache_dir=cache_p1, batch_size=64, horizon=horizon, delay_hours=delay_h)
    base12_hf = {k: hf_ds[k] for k in list(hf_ds.keys())[:12]}
    base12_cov = {k: hf_covs[k] for k in base12_hf}
    c2_hf12_nwp, _ = run_covariate_tsfms_all(
        base12_hf, HF_CATEGORY_MAP, cache_p3, protocol=None, custom_pf_covs=base12_cov, tag_override="cov_nwp", horizon=horizon, delay_hours=delay_h
    )

    # Build unified 26-dataset registry: (ds_name, business_cat, ds, cov_list, profile, is_exog_standard)
    all_specs = []
    for k, ds in hf_ds.items():
        cat = HF_CATEGORY_MAP[k]
        has_exog = any(col not in CALENDAR_KEYS for col in hf_covs[k][0].keys())
        all_specs.append((k, cat, ds, hf_covs[k], hf_prof, has_exog))
    for k in OPSD_SELECTED:
        all_specs.append((k, CATEGORY_MAP[k], opsd_ds[k], opsd_covs[k], opsd_prof, False))

    if args.fast_6:
        fast_set = {
            "Liander_Solar_Oosterwolde",
            "Liander_Wind_Opmeer",
            "FEV_GEFCom14_Load",
            "FEV_EPF_DE_Price",
            "ETTh2_OT",
            "Solar_Westwoud_SpikeFault",
        }
        all_specs = [sp for sp in all_specs if sp[0] in fast_set]

    # 3. Stage 1 GPU Pass: Chronos-2 Base + Direction A Bidirectional Zero-Shot Selection (cached!)
    print("\n" + "=" * 104)
    print(f"PHASE 5 STAGE 1: FROZEN CHRONOS-2 BASE + DIRECTION A BIDIRECTIONAL SELECTION ({len(all_specs)} PUBLIC DATASETS)")
    print("=" * 104)
    c2_base_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    c2_bidir_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    c2_eval: Optional[Chronos2ForwardEvaluator] = None

    def _get_eval() -> Chronos2ForwardEvaluator:
        nonlocal c2_eval
        if c2_eval is None:
            print("  [GPU] Loading single frozen amazon/chronos-2 on CUDA...")
            c2_eval = Chronos2ForwardEvaluator(batch_size=64, horizon=horizon, delay_hours=delay_h)
        return c2_eval

    for ds_name, cat, ds, cov_list, prof, has_exog in all_specs:
        # 3a. Chronos-2 Base (standard business input)
        if ds_name in c2_hf12_nwp:
            c2_base_map[ds_name] = (c2_hf12_nwp[ds_name][0], c2_hf12_nwp[ds_name][1])
        elif ds_name in c2_opsd_uni:
            c2_base_map[ds_name] = (c2_opsd_uni[ds_name][0], c2_opsd_uni[ds_name][1])
        else:
            p_base = cache_p5 / f"c2_base_{ds_name}.npz"
            def _run_base(_ds=ds, _cov=cov_list, _has=has_exog):
                ev = _get_eval()
                keys = sorted(_cov[0].keys()) if _has else []
                return ev.predict_subset(_ds, _cov, list(range(len(_ds.origins))), keys)
            c2_base_map[ds_name] = _load_or_run_c2_cache(p_base, _run_base)

        # 3b. Direction A: Bidirectional Zero-Shot Selection with Derived Physical Features
        p_sel = cache_p5 / f"c2_bidirsel_{ds_name}.npz"
        if p_sel.exists():
            d = np.load(p_sel)
            c2_bidir_map[ds_name] = (d["point"], d["quantiles"])
        else:
            ev = _get_eval()
            t1 = time.time()
            # Augment covariate pool with Layer-2 declarative physical features (v^3, net_load, HDD/CDD...)
            phys_cat = "Wind" if ds_name == "Wind_Opmeer_FreezeFault" else ("Solar" if ds_name == "Solar_Westwoud_SpikeFault" else cat)
            transforms = prof.get_feature_transforms(phys_cat)
            aug_covs = augment_cov_list_with_derived_features(cov_list, transforms) if has_exog else cov_list
            init_keys = [c for c in sorted(cov_list[0].keys()) if c not in CALENDAR_KEYS] if has_exog else []
            pt_s, q_s, traces = run_rolling_tsfm_forward_selection(
                ds, aug_covs, ev,
                cal_start_day=38, cal_window=35, reselect_every=90,
                min_marginal_gain=0.003, min_step_gain=0.002,
                cold_start_keys=init_keys,
            )
            np.savez_compressed(p_sel, point=pt_s, quantiles=q_s)
            c2_bidir_map[ds_name] = (pt_s, q_s)
            vm = ds.valid_mask
            m_b = float(np.mean(np.abs(ds.targets[vm] - c2_base_map[ds_name][0][vm])))
            m_s = float(np.mean(np.abs(ds.targets[vm] - pt_s[vm])))
            g = (m_b - m_s) / max(m_b, 1e-8) * 100.0
            sel_u = traces[0].selected_units if traces else []
            print(f"  [Dir A BidirSel] {ds_name:26s} | Gain vs C2_Base={g:+6.2f}% | Day38 sel={sel_u} ({time.time()-t1:.1f}s)")

    # 4. Stage 2: Run Phase 5 Single-TSFM Harness (Det + Laya 421M 3-Domain Brain + Ablations + Live GPU Reinfer)
    print("\n" + "=" * 104)
    print("PHASE 5 STAGE 2: SINGLE-TSFM CHRONOS-2 HARNESS (26 DATASETS, 6 BUSINESS DOMAINS, LIVE REINFER + LAYA)")
    print("=" * 104)

    all_nb_ctxs = {name: ds.contexts for name, _, ds, _, _, _ in all_specs}
    all_nb_zs = _compute_matured_zscores(
        {name: ds for name, _, ds, _, _, _ in all_specs},
        {name: (c2_base_map[name][0], c2_base_map[name][1], 0.0) for name, _, _, _, _, _ in all_specs},
    )

    # Keep Chronos-2 evaluator loaded for live GPU single-sample cleaning re-inference on Fault Ops!
    # Load real pretrained Laya (421M) Plane C v2 Continual Long-Term Controller on CUDA!
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    laya_v2 = LayaContinualControllerV2(
        device="cuda" if torch.cuda.is_available() else "cpu",
        bottleneck_dim=32,
        lr=4e-3,
        k_update=7,
        grad_steps=10,
        rlcd_weight=0.05,
        anchor_lambda=1e-4,
        seed=42,
    )

    rows: List[Dict[str, object]] = []
    for ds_name, cat, ds, cov_list, prof, has_exog in all_specs:
        biz = BUSINESS_DOMAIN_MAP[ds_name]
        phys_cat = "Wind" if ds_name == "Wind_Opmeer_FreezeFault" else ("Solar" if ds_name == "Solar_Westwoud_SpikeFault" else cat)
        ref_pt, ref_q = c2_base_map[ds_name]
        sel_pt, sel_q = c2_bidir_map[ds_name]

        exog_dicts, exog_keys = _extract_future_nwp_dicts(cov_list, horizon=horizon) if has_exog else (None, [])

        # Direction B: Real-time single-sample GPU re-inference closure for Fault Governance!
        live_fn = None
        if biz == "6_Fault_Ops":
            ev = _get_eval()
            reinfer_keys = sorted(cov_list[0].keys()) if has_exog else []
            live_cache_local: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            def _live_reinfer(day_i: int, clean_ctx: np.ndarray, _ev=ev, _cov=cov_list, _keys=reinfer_keys, _nn=ds.non_negative, _lc=live_cache_local):
                if day_i not in _lc:
                    _lc[day_i] = _ev.predict_single_cleaned(clean_ctx, _cov[day_i], _keys, non_negative=_nn)
                return _lc[day_i]
            live_fn = _live_reinfer

        # Baselines & Phase 5 Variants (Plane C v2: Laya 421M Continual Long-Term Learning)
        gbdt_pt, gbdt_q = run_standalone_gbdt_baseline(ds, phys_cat, prof.ontology, future_nwp_dicts=exog_dicts, nwp_keys=exog_keys, business_profile=prof)

        h_det = Phase5Chronos2Harness(prof, use_laya=False, business_domain=biz)
        h_laya = Phase5Chronos2Harness(prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=True, enable_laya_v2_hedge=True, business_domain=biz)
        h_laya_pure = Phase5Chronos2Harness(prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=True, enable_laya_v2_hedge=False, business_domain=biz)
        h_laya_frz = Phase5Chronos2Harness(prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=False, enable_laya_v2_hedge=False, business_domain=biz)

        r_det = h_det.run(ds, phys_cat, (ref_pt, ref_q), (sel_pt, sel_q), exogenous_dicts=exog_dicts, exogenous_keys=exog_keys, neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs, live_reinfer_fn=live_fn)
        r_laya = h_laya.run(ds, phys_cat, (ref_pt, ref_q), (sel_pt, sel_q), exogenous_dicts=exog_dicts, exogenous_keys=exog_keys, neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs, live_reinfer_fn=live_fn)
        r_laya_pure = h_laya_pure.run(ds, phys_cat, (ref_pt, ref_q), (sel_pt, sel_q), exogenous_dicts=exog_dicts, exogenous_keys=exog_keys, neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs, live_reinfer_fn=live_fn)
        r_laya_frz = h_laya_frz.run(ds, phys_cat, (ref_pt, ref_q), (sel_pt, sel_q), exogenous_dicts=exog_dicts, exogenous_keys=exog_keys, neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs, live_reinfer_fn=live_fn)
        r_wo_dira = h_det.run(ds, phys_cat, (ref_pt, ref_q), None, exogenous_dicts=exog_dicts, exogenous_keys=exog_keys, neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs, live_reinfer_fn=live_fn, enable_bidir_view_gate=False)
        r_wo_dirb = h_det.run(ds, phys_cat, (ref_pt, ref_q), (sel_pt, sel_q), exogenous_dicts=exog_dicts, exogenous_keys=exog_keys, neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs, live_reinfer_fn=live_fn, enable_multiplicative_aci=False)
        r_wo_exp = h_det.run(ds, phys_cat, (ref_pt, ref_q), (sel_pt, sel_q), exogenous_dicts=exog_dicts, exogenous_keys=exog_keys, neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs, live_reinfer_fn=live_fn, enable_residual_expert=False)

        eval_items = [
            ("Chronos2_Base", ref_pt, ref_q, {}),
            ("Chronos2_BidirSel", sel_pt, sel_q, {}),
            ("Standalone_GBDT", gbdt_pt, gbdt_q, {}),
            ("Phase5_Chronos2_Det", r_det["pred_pt"], r_det["pred_q"], r_det),
            ("Phase5_Chronos2_Laya_Pure", r_laya_pure["pred_pt"], r_laya_pure["pred_q"], r_laya_pure),
            ("Phase5_Chronos2_Laya", r_laya["pred_pt"], r_laya["pred_q"], r_laya),
            ("Abl_wo_DirA_BidirSel", r_wo_dira["pred_pt"], r_wo_dira["pred_q"], r_wo_dira),
            ("Abl_wo_DirB_MultACI", r_wo_dirb["pred_pt"], r_wo_dirb["pred_q"], r_wo_dirb),
            ("Abl_wo_DirC_LayaRLCD", r_laya_frz["pred_pt"], r_laya_frz["pred_q"], r_laya_frz),
            ("Abl_wo_ResidualExpert", r_wo_exp["pred_pt"], r_wo_exp["pred_q"], r_wo_exp),
        ]
        if biz == "6_Fault_Ops":
            r_wo_flt = h_laya.run(
                ds, phys_cat, (ref_pt, ref_q), (sel_pt, sel_q),
                exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
                neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs,
                live_reinfer_fn=None, enable_fault_sanitization=False,
            )
            eval_items.append(("Abl_wo_FaultSanit", r_wo_flt["pred_pt"], r_wo_flt["pred_q"], r_wo_flt))

        for m_name, pt, q, meta in eval_items:
            met = _eval_metrics(ds, pt, q, ref_pt)
            rows.append({
                "Business": biz,
                "Dataset": ds_name,
                "Category": cat,
                "Method": m_name,
                **met,
                "LiveReinfer": meta.get("live_reinfer_calls", 0),
                "LayaUpdates": meta.get("laya_updates", 0),
                "LayaHedgeW": meta.get("laya_hedge_w", np.nan),
                "ACI_s_lo": meta.get("aci_s_lo", np.nan),
                "ACI_s_hi": meta.get("aci_s_hi", np.nan),
            })

        md = _eval_metrics(ds, r_det["pred_pt"], r_det["pred_q"], ref_pt)
        mp = _eval_metrics(ds, r_laya_pure["pred_pt"], r_laya_pure["pred_q"], ref_pt)
        ml = _eval_metrics(ds, r_laya["pred_pt"], r_laya["pred_q"], ref_pt)
        mf = _eval_metrics(ds, r_laya_frz["pred_pt"], r_laya_frz["pred_q"], ref_pt)
        print(
            f"  {ds_name:26s} ({biz:13s}) | Det={md['Gain_vs_Ref_pct']:+6.2f}% | "
            f"Frz={mf['Gain_vs_Ref_pct']:+6.2f}% | Pure={mp['Gain_vs_Ref_pct']:+6.2f}% | "
            f"Laya={ml['Gain_vs_Ref_pct']:+6.2f}% "
            f"(CovGap={ml['Active_CovGap80']:.3f}, CRPS={ml['CRPS_Norm']:.3f}, Upd={r_laya['laya_updates']}, LiveRe={r_laya['live_reinfer_calls']})",
            flush=True,
        )

    if c2_eval is not None:
        c2_eval.close()

    df = pd.DataFrame(rows)
    out_csv = res_dir / ("phase5_fast6_metacontroller.csv" if args.fast_6 else "phase5_chronos2_26ds_eval.csv")
    df.to_csv(out_csv, index=False)

    # Print clean 6-Business-Domain Summary Table
    main_m = [
        "Chronos2_Base", "Chronos2_BidirSel", "Standalone_GBDT",
        "Phase5_Chronos2_Det", "Abl_wo_DirC_LayaRLCD",
        "Phase5_Chronos2_Laya_Pure", "Phase5_Chronos2_Laya",
    ]
    piv = df[df["Method"].isin(main_m)].pivot_table(index="Business", columns="Method", values="Gain_vs_Ref_pct", aggfunc="mean")[main_m]
    cnt = df[df["Method"] == "Chronos2_Base"].groupby("Business")["Dataset"].nunique()
    piv.insert(0, "N_ds", cnt)

    print("\n" + "=" * 116)
    print("PHASE 5 SUMMARY BY 6 BUSINESS DOMAINS (SINGLE FROZEN CHRONOS-2 + LAYA 421M PLANE C v2)")
    print("=" * 116)
    print(piv.to_string(float_format=lambda x: f"{x:+.2f}%" if isinstance(x, float) else str(x)))

    for label, sub in [
        ("CLEAN INDEPENDENT BENCHMARKS (PRIMARY)", df[df["Business"] != "6_Fault_Ops"]),
        ("FAULT GOVERNANCE STRESS TESTS (SEPARATE)", df[df["Business"] == "6_Fault_Ops"]),
        ("ALL DATASETS COMBINED", df),
    ]:
        if sub.empty:
            continue
        print(f"\n--- {label} (N={sub['Dataset'].nunique()}) ---")
        ov = sub.groupby("Method", sort=False).agg(
            Mean_MASE=("MASE", "mean"),
            Mean_Gain_vs_C2=("Gain_vs_Ref_pct", "mean"),
            Cold60_Gain=("Cold60_Gain_pct", "mean"),
            Mature_Gain=("Mature_Gain_pct", "mean"),
            CRPS_Norm=("CRPS_Norm", "mean"),
            Winkler80=("Winkler80_Norm", "mean"),
            Active_CovGap80=("Active_CovGap80", "mean"),
        )
        print(ov.to_string(float_format=lambda x: f"{x:.3f}"))

        if label.startswith("CLEAN") and sub["Dataset"].nunique() >= 5:
            gp = sub.pivot(index="Dataset", columns="Method", values="Gain_vs_Ref_pct")
            det_v = gp["Phase5_Chronos2_Det"].to_numpy()
            frz_v = gp["Abl_wo_DirC_LayaRLCD"].to_numpy()
            n_c = len(det_v)
            print(f"\n  [Paired Two-Sided Wilcoxon on N={n_c} Clean Independent Datasets]")
            for m_k in ["Phase5_Chronos2_Laya_Pure", "Phase5_Chronos2_Laya"]:
                v = gp[m_k].to_numpy()
                _, p_b = wilcoxon(v) if np.any(v != 0) else (0.0, 1.0)
                _, p_d = wilcoxon(v - det_v) if np.any(v != det_v) else (0.0, 1.0)
                _, p_f = wilcoxon(v - frz_v) if np.any(v != frz_v) else (0.0, 1.0)
                print(
                    f"    {m_k:26s} | vs Base: {np.mean(v):+6.3f}% ({int(np.sum(v>0)):2d}/{n_c}, p={p_b:.6f}) | "
                    f"vs Det: {np.mean(v-det_v):+6.3f}% ({int(np.sum(v>det_v)):2d}/{n_c}, p={p_d:.6f}) | "
                    f"vs Frozen: {np.mean(v-frz_v):+6.3f}% ({int(np.sum(v>frz_v)):2d}/{n_c}, p={p_f:.6f})"
                )

    if torch.cuda.is_available():
        print(f"\n  [Peak CUDA VRAM (Chronos-2 + Laya 421M)] {torch.cuda.max_memory_allocated() / (1024**3):.3f} GB")
    print(f"  [Total Runtime] {time.time() - t0_all:.1f}s")


if __name__ == "__main__":
    main()
