"""Gap 1 Experiment: Hyperparameter Sensitivity Analysis across 6 Representative Business Domains.

Sweeps:
  1. `aci_lr_scale` in {0.015, 0.035, 0.080} (Det mode)
  2. `k_update` in {7, 14, 28} (Laya mode, anchor_lambda=0.05)
  3. `rlcd_anchor_lambda` in {0.00, 0.01, 0.05, 0.20} (Laya mode, k_update=14)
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
from tsfm_eval.data_loader import build_datasets, build_deterministic_covariates, load_protocol
from tsfm_eval.hf_energy_loader import HF_CATEGORY_MAP, build_expanded_phase5_hf_datasets
from tsfm_eval.metrics import CATEGORY_MAP
from scripts.run_baselines import _load_c2_base_map
from scripts.run_cross_backbone import FAST6_NAMES
from tsfm_eval.metrics import _compute_matured_zscores
from tsfm_eval.metrics import _eval_metrics, _extract_future_nwp_dicts
from scripts.run_main_harness import BUSINESS_DOMAIN_MAP, OPSD_SELECTED


def main() -> None:
    t0_all = time.time()
    exp_dir = Path(__file__).resolve().parent.parent
    res_dir = exp_dir / "results"
    cache_p1 = res_dir / "cache"
    cache_p3 = res_dir / "cache_phase3"
    cache_p5 = res_dir / "cache_phase5"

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
    live_cache_map: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {}

    # (param_name, param_val, use_laya, k_upd, anc_lam, rlcd_w, lr_sc)
    sweeps = [
        ("aci_lr_scale", "0.015", False, 7, 1e-4, 0.05, 0.015),
        ("aci_lr_scale", "0.035 (default)", False, 7, 1e-4, 0.05, 0.035),
        ("aci_lr_scale", "0.080", False, 7, 1e-4, 0.05, 0.080),
        ("k_update", "3", True, 3, 1e-4, 0.05, 0.035),
        ("k_update", "7 (default)", True, 7, 1e-4, 0.05, 0.035),
        ("k_update", "14", True, 14, 1e-4, 0.05, 0.035),
        ("k_update", "28", True, 28, 1e-4, 0.05, 0.035),
        ("anchor_lambda", "0.0", True, 7, 0.0, 0.05, 0.035),
        ("anchor_lambda", "1e-5", True, 7, 1e-5, 0.05, 0.035),
        ("anchor_lambda", "1e-4 (default)", True, 7, 1e-4, 0.05, 0.035),
        ("anchor_lambda", "1e-3", True, 7, 1e-3, 0.05, 0.035),
        ("anchor_lambda", "1e-2", True, 7, 1e-2, 0.05, 0.035),
        ("rlcd_weight", "0.00", True, 7, 1e-4, 0.00, 0.035),
        ("rlcd_weight", "0.05 (default)", True, 7, 1e-4, 0.05, 0.035),
        ("rlcd_weight", "0.20", True, 7, 1e-4, 0.20, 0.035),
        ("rlcd_weight", "0.50", True, 7, 1e-4, 0.50, 0.035),
    ]

    rows: List[Dict[str, object]] = []
    for param_name, param_val, use_laya, k_upd, anc_lam, rlcd_w, lr_sc in sweeps:
        print(f"[Sensitivity] {param_name}={param_val}", flush=True)
        if use_laya:
            laya_v2.k_update = int(k_upd)
            laya_v2.anchor_lambda = float(anc_lam)
            laya_v2.rlcd_weight = float(rlcd_w)
        for ds_name, cat, ds, cov_list, prof, has_exog in fast6_specs:
            biz = BUSINESS_DOMAIN_MAP[ds_name]
            phys_cat = "Wind" if ds_name == "Wind_Opmeer_FreezeFault" else ("Solar" if ds_name == "Solar_Westwoud_SpikeFault" else cat)
            ref_pt, ref_q = c2_base_all26[ds_name]
            d_sel = np.load(cache_p5 / f"c2_bidirsel_{ds_name}.npz")
            sel_pt, sel_q = d_sel["point"], d_sel["quantiles"]
            exog_dicts, exog_keys = _extract_future_nwp_dicts(cov_list, horizon=horizon) if has_exog else (None, [])

            live_fn = None
            if biz == "6_Fault_Ops":
                if c2_eval is None:
                    c2_eval = Chronos2ForwardEvaluator(batch_size=64, horizon=horizon, delay_hours=delay_h)
                reinfer_keys = sorted(cov_list[0].keys()) if has_exog else []
                lc = live_cache_map.setdefault(ds_name, {})
                def _live_reinfer(day_i: int, clean_ctx: np.ndarray, _ev=c2_eval, _cov=cov_list, _keys=reinfer_keys, _nn=ds.non_negative, _lc=lc):
                    if day_i not in _lc:
                        _lc[day_i] = _ev.predict_single_cleaned(clean_ctx, _cov[day_i], _keys, non_negative=_nn)
                    return _lc[day_i]
                live_fn = _live_reinfer

            h = Phase5Chronos2Harness(
                prof,
                laya_v2=laya_v2 if use_laya else None,
                use_laya=use_laya,
                enable_laya_rlcd=use_laya,
                enable_laya_v2_hedge=use_laya,
                aci_lr_scale=lr_sc,
                business_domain=biz,
            )
            res = h.run(
                ds, phys_cat, (ref_pt, ref_q), (sel_pt, sel_q),
                exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
                neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs,
                live_reinfer_fn=live_fn,
            )
            met = _eval_metrics(ds, res["pred_pt"], res["pred_q"], ref_pt)
            rows.append({
                "Param": param_name,
                "Value": param_val,
                "Mode": "Laya" if use_laya else "Det",
                "Business": biz,
                "Dataset": ds_name,
                **met,
            })

    if c2_eval is not None:
        c2_eval.close()

    df_g1 = pd.DataFrame(rows)
    out_csv = res_dir / "ieee_tii_gap1_sensitivity_6ds.csv"
    df_g1.to_csv(out_csv, index=False)

    for sub_title, sub_df in [
        ("CLEAN-5 DOMAINS (NON-FAULT)", df_g1[df_g1["Business"] != "6_Fault_Ops"]),
        ("ALL-6 DOMAINS (INCL. FAULT)", df_g1),
    ]:
        print("\n" + "=" * 96)
        print(f"GAP 1 SUMMARY — {sub_title} (elapsed={time.time()-t0_all:.1f}s)")
        print("=" * 96)
        summary = (
            sub_df.groupby(["Param", "Value", "Mode"], as_index=False)
            .agg(
                Mean_MASE=("MASE", "mean"),
                Mean_Gain_pct=("Gain_vs_Ref_pct", "mean"),
                CRPS_Norm=("CRPS_Norm", "mean"),
                Winkler80=("Winkler80_Norm", "mean"),
                CovGap80=("Active_CovGap80", "mean"),
            )
        )
        print(summary.to_string(index=False))
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
