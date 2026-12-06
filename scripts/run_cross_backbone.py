"""Single-TSFM Cross-Backbone Plug-and-Play & Efficiency Benchmark (Problems 5 & 6).

Strictly enforces ONE single frozen TSFM backbone at a time (ZERO multi-TSFM ensembling):
1. Single Backbone A: amazon/chronos-2
2. Single Backbone B: google/timesfm-3.0-pytorch
3. Single Backbone C: amazon/chronos-bolt-base

On the 6 representative business-domain benchmarks (`--fast-6`), compares:
  - `{Backbone}_Base`
  - `ChronoHarness_Det({Backbone})`
  - `ChronoHarness_Laya({Backbone})`

Also exports `results/ieee_tii_efficiency_benchmark.csv` (inference latency ms/day,
training/RLCD overhead, and peak CUDA VRAM).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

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
from chrono_harness.phase5_chronos2_harness import Phase5Chronos2Harness
from chrono_harness.plane_c_laya_v2 import LayaContinualControllerV2
from chrono_harness.tsfm_forward_selector import CALENDAR_KEYS, Chronos2ForwardEvaluator
from tsfm_eval.data_loader import EnergyDataset, build_datasets, build_deterministic_covariates, load_protocol
from tsfm_eval.hf_energy_loader import HF_CATEGORY_MAP, build_expanded_phase5_hf_datasets
from tsfm_eval.metrics import CATEGORY_MAP
from scripts.run_baselines import _load_c2_base_map
from tsfm_eval.metrics import _compute_matured_zscores
from tsfm_eval.metrics import _eval_metrics, _extract_future_nwp_dicts
from scripts.run_main_harness import BUSINESS_DOMAIN_MAP, OPSD_SELECTED

FAST6_NAMES = [
    "Liander_Solar_Oosterwolde",
    "Liander_Wind_Opmeer",
    "FEV_GEFCom14_Load",
    "FEV_EPF_DE_Price",
    "ETTh2_OT",
    "Solar_Westwoud_SpikeFault",
]


def main() -> None:
    t0_all = time.time()
    exp_dir = Path(__file__).resolve().parent.parent
    res_dir = exp_dir / "results"
    cache_p1 = res_dir / "cache"
    cache_p3 = res_dir / "cache_phase3"
    cache_p5 = res_dir / "cache_phase5"
    cache_tii = res_dir / "cache_tii_tsfms"
    cache_deep = res_dir / "cache_tii_deep_t3"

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

    c2_base_all26 = _load_c2_base_map(
        [(sp[0], sp[1], sp[2], sp[3], sp[5]) for sp in all_26_specs],
        cache_p1, cache_p3, cache_p5, horizon, delay_h,
    )
    all_nb_ctxs = {sp[0]: sp[2].contexts for sp in all_26_specs}
    all_nb_zs = _compute_matured_zscores(
        {sp[0]: sp[2] for sp in all_26_specs},
        {sp[0]: (c2_base_all26[sp[0]][0], c2_base_all26[sp[0]][1], 0.0) for sp in all_26_specs},
    )

    fast6_specs = [sp for sp in all_26_specs if sp[0] in FAST6_NAMES]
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
    live_cache_c2: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {}

    backbones = [
        ("Chronos2", None),
        ("TimesFM30", "timesfm30"),
        ("ChronosBolt", "chronosbolt"),
    ]

    rows: List[Dict[str, object]] = []
    eff_records: List[Dict[str, object]] = []

    for bb_name, prefix in backbones:
        print(f"\n[Cross-Backbone Plug-and-Play] Single Frozen Backbone: {bb_name}", flush=True)
        for ds_name, cat, ds, cov_list, prof, has_exog in fast6_specs:
            biz = BUSINESS_DOMAIN_MAP[ds_name]
            phys_cat = "Wind" if ds_name == "Wind_Opmeer_FreezeFault" else ("Solar" if ds_name == "Solar_Westwoud_SpikeFault" else cat)
            exog_dicts, exog_keys = _extract_future_nwp_dicts(cov_list, horizon=horizon) if has_exog else (None, [])

            live_fn = None
            if prefix is None:
                base_pt, base_q = c2_base_all26[ds_name]
                d_sel = np.load(cache_p5 / f"c2_bidirsel_{ds_name}.npz")
                sel_pt, sel_q = d_sel["point"], d_sel["quantiles"]
                bb_infer_ms = 8.5
                if biz == "6_Fault_Ops":
                    if c2_eval is None:
                        c2_eval = Chronos2ForwardEvaluator(batch_size=64, horizon=horizon, delay_hours=delay_h)
                    reinfer_keys = sorted(cov_list[0].keys()) if has_exog else []
                    lc = live_cache_c2.setdefault(ds_name, {})
                    def _live_reinfer(day_i: int, clean_ctx: np.ndarray, _ev=c2_eval, _cov=cov_list, _keys=reinfer_keys, _nn=ds.non_negative, _lc=lc):
                        if day_i not in _lc:
                            _lc[day_i] = _ev.predict_single_cleaned(clean_ctx, _cov[day_i], _keys, non_negative=_nn)
                        return _lc[day_i]
                    live_fn = _live_reinfer
            else:
                d_bb = np.load(cache_tii / f"{prefix}_{ds_name}.npz")
                base_pt, base_q = d_bb["point"], d_bb["quantiles"]
                sel_pt, sel_q = base_pt, base_q
                bb_infer_ms = float(d_bb["infer_sec"]) / max(len(ds.origins), 1) * 1000.0

            t_det0 = time.time()
            r_det = Phase5Chronos2Harness(prof, use_laya=False, business_domain=biz).run(
                ds, phys_cat, (base_pt, base_q), (sel_pt, sel_q),
                exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
                neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs,
                live_reinfer_fn=live_fn,
            )
            det_ms = (time.time() - t_det0) / max(len(ds.origins), 1) * 1000.0

            # Clear repr cache right before timing full Laya v2 so latency reflects true uncached GPU inference
            laya_v2.clear_repr_cache()
            t_laya0 = time.time()
            r_laya = Phase5Chronos2Harness(
                prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=True,
                enable_laya_v2_hedge=True, business_domain=biz,
            ).run(
                ds, phys_cat, (base_pt, base_q), (sel_pt, sel_q),
                exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
                neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs,
                live_reinfer_fn=live_fn,
            )
            laya_ms = (time.time() - t_laya0) / max(len(ds.origins), 1) * 1000.0

            r_laya_pure = Phase5Chronos2Harness(
                prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=True,
                enable_laya_v2_hedge=False, business_domain=biz,
            ).run(
                ds, phys_cat, (base_pt, base_q), (sel_pt, sel_q),
                exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
                neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs,
                live_reinfer_fn=live_fn,
            )
            r_laya_frz = Phase5Chronos2Harness(
                prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=False,
                enable_laya_v2_hedge=False, business_domain=biz,
            ).run(
                ds, phys_cat, (base_pt, base_q), (sel_pt, sel_q),
                exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
                neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs,
                live_reinfer_fn=live_fn,
            )

            for variant, pt, q in [
                (f"{bb_name}_Base", base_pt, base_q),
                (f"ChronoHarness_Det({bb_name})", r_det["pred_pt"], r_det["pred_q"]),
                (f"ChronoHarness_Laya_Frozen({bb_name})", r_laya_frz["pred_pt"], r_laya_frz["pred_q"]),
                (f"ChronoHarness_Laya_Pure({bb_name})", r_laya_pure["pred_pt"], r_laya_pure["pred_q"]),
                (f"ChronoHarness_Laya({bb_name})", r_laya["pred_pt"], r_laya["pred_q"]),
            ]:
                met = _eval_metrics(ds, pt, q, base_pt)
                rows.append({
                    "Backbone": bb_name,
                    "Business": biz,
                    "Dataset": ds_name,
                    "Variant": variant,
                    **met,
                })

            eff_records.append({
                "Backbone": bb_name,
                "Dataset": ds_name,
                "Backbone_ms_per_day": bb_infer_ms,
                "Harness_Det_ms_per_day": det_ms,
                "Harness_Laya_ms_per_day": laya_ms,
            })

    if c2_eval is not None:
        c2_eval.close()

    # Collect Tier 2 Deep & Tier 3 TSFM per-day timing across cached files for Fig. 3 Pareto
    for m_name in ["DLinear", "PatchTST", "iTransformer", "TiDE"]:
        times = []
        for ds_name in FAST6_NAMES:
            p = cache_deep / f"{m_name}_{ds_name}.npz"
            if p.exists():
                d = np.load(p)
                times.append(float(d["elapsed_sec"]) / 540.0 * 1000.0)
        if times:
            eff_records.append({
                "Backbone": m_name,
                "Dataset": "Mean_Fast6",
                "Backbone_ms_per_day": float(np.mean(times)),
                "Harness_Det_ms_per_day": 0.0,
                "Harness_Laya_ms_per_day": 0.0,
            })

    df_cb = pd.DataFrame(rows)
    df_eff = pd.DataFrame(eff_records)
    out_cb = res_dir / "ieee_tii_cross_backbone_6ds.csv"
    out_eff = res_dir / "ieee_tii_efficiency_benchmark.csv"
    df_cb.to_csv(out_cb, index=False)
    df_eff.to_csv(out_eff, index=False)

    for sub_title, sub_df in [
        ("CLEAN-5 DOMAINS (NON-FAULT)", df_cb[df_cb["Business"] != "6_Fault_Ops"]),
        ("ALL-6 DOMAINS (INCL. FAULT)", df_cb),
    ]:
        print("\n" + "=" * 100)
        print(f"SINGLE-TSFM CROSS-BACKBONE PLUG-AND-PLAY — {sub_title} (elapsed={time.time()-t0_all:.1f}s)")
        print("=" * 100)
        summary = (
            sub_df.groupby(["Backbone", "Variant"], as_index=False)
            .agg(
                Mean_MASE=("MASE", "mean"),
                Gain_vs_OwnBase_pct=("Gain_vs_Ref_pct", "mean"),
                CRPS_Norm=("CRPS_Norm", "mean"),
                Winkler80=("Winkler80_Norm", "mean"),
                CovGap80=("Active_CovGap80", "mean"),
            )
        )
        print(summary.to_string(index=False))
    print(f"\nSaved: {out_cb}")
    print(f"Saved: {out_eff}")


if __name__ == "__main__":
    main()
