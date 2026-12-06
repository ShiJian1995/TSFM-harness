"""Gap 3 Experiment: Observation Delay & Multi-Horizon Robustness (0h/12h/27h x 24h/48h).

On 3 representative business-domain benchmarks (`Liander_Solar_Oosterwolde`, `DE_Load`, `FEV_EPF_DE_Price`),
evaluates single frozen `Chronos-2` (`Base`) vs `ChronoHarness_Det(Chronos-2)` across:
  - (delay=0h,  horizon=24h)  [Real-time telemetry]
  - (delay=12h, horizon=24h)  [Half-day settlement lag]
  - (delay=27h, horizon=24h)  [Standard operational settlement lag]
  - (delay=27h, horizon=48h)  [Multi-day horizon rollout]
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch

from chrono_harness.business_layer import BusinessProfileConfig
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
from scripts.run_baselines import _load_c2_base_map
from tsfm_eval.metrics import _compute_matured_zscores
from tsfm_eval.metrics import _eval_metrics, _extract_future_nwp_dicts
from scripts.run_main_harness import BUSINESS_DOMAIN_MAP, OPSD_SELECTED

GAP3_DATASETS = ["Liander_Solar_Oosterwolde", "DE_Load", "FEV_EPF_DE_Price"]
CONFIGS = [(0, 24), (12, 24), (27, 24)]


def _build_opsd_custom(proto: dict, horizon: int, delay_h: int):
    p_copy = dict(proto)
    p_copy["forecasting_clock"] = dict(proto["forecasting_clock"])
    p_copy["forecasting_clock"]["horizon_hours"] = horizon
    p_copy["forecasting_clock"]["observation_delay_hours"] = delay_h
    ds_map = build_datasets(p_copy)
    return {k: ds_map[k] for k in OPSD_SELECTED}


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    t0_all = time.time()
    exp_dir = Path(__file__).resolve().parent.parent
    res_dir = exp_dir / "results"
    cache_p1 = res_dir / "cache"
    cache_p3 = res_dir / "cache_phase3"
    cache_p5 = res_dir / "cache_phase5"
    cache_dir = res_dir / "cache_tii_gap3"
    cache_dir.mkdir(parents=True, exist_ok=True)

    proto = load_protocol(exp_dir / "protocol.json")
    max_ctx = int(proto["forecasting_clock"]["context_hours_max"])
    hf_prof = BusinessProfileConfig.from_json(exp_dir / "ontologies" / "hf_energy_nwp_ontology.json")
    opsd_prof = BusinessProfileConfig.from_json(exp_dir / "ontologies" / "power_grid_ontology.json")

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

    rows: List[Dict[str, object]] = []
    slice_rows: List[Dict[str, object]] = []
    for delay_h, horizon in CONFIGS:
        print(f"\n[Gap 3 Config] delay_hours={delay_h}, horizon={horizon}", flush=True)
        hf_ds, hf_covs = build_expanded_phase5_hf_datasets(horizon=horizon, delay_hours=delay_h, max_ctx_h=max_ctx)
        opsd_ds = _build_opsd_custom(proto, horizon=horizon, delay_h=delay_h)
        opsd_covs = {
            k: build_deterministic_covariates(opsd_ds[k], CATEGORY_MAP[k], horizon=horizon, delay_hours=delay_h)
            for k in OPSD_SELECTED
        }

        all_nb_ctxs = {k: d.contexts for k, d in hf_ds.items()}
        all_nb_ctxs.update({k: d.contexts for k, d in opsd_ds.items()})

        c2_base_all26 = None
        all_nb_zs_26 = None
        if delay_h == 27 and horizon == 24:
            all_26_specs = []
            for k, ds_i in hf_ds.items():
                has_ex_i = any(col not in CALENDAR_KEYS for col in hf_covs[k][0].keys())
                all_26_specs.append((k, HF_CATEGORY_MAP[k], ds_i, hf_covs[k], has_ex_i))
            for k in OPSD_SELECTED:
                all_26_specs.append((k, CATEGORY_MAP[k], opsd_ds[k], opsd_covs[k], False))
            c2_base_all26 = _load_c2_base_map(all_26_specs, cache_p1, cache_p3, cache_p5, horizon, delay_h)
            all_nb_zs_26 = _compute_matured_zscores(
                {sp[0]: sp[2] for sp in all_26_specs},
                {sp[0]: (c2_base_all26[sp[0]][0], c2_base_all26[sp[0]][1], 0.0) for sp in all_26_specs},
            )

        specs = [
            ("Liander_Solar_Oosterwolde", HF_CATEGORY_MAP["Liander_Solar_Oosterwolde"], hf_ds["Liander_Solar_Oosterwolde"], hf_covs["Liander_Solar_Oosterwolde"], hf_prof, True),
            ("FEV_EPF_DE_Price", HF_CATEGORY_MAP["FEV_EPF_DE_Price"], hf_ds["FEV_EPF_DE_Price"], hf_covs["FEV_EPF_DE_Price"], hf_prof, True),
            ("DE_Load", CATEGORY_MAP["DE_Load"], opsd_ds["DE_Load"], opsd_covs["DE_Load"], opsd_prof, False),
        ]

        ev = None
        for ds_name, cat, ds, cov_list, prof, has_exog in specs:
            biz = BUSINESS_DOMAIN_MAP[ds_name]
            if delay_h == 27 and horizon == 24 and c2_base_all26 is not None:
                ref_pt, ref_q = c2_base_all26[ds_name]
                d_sel = np.load(cache_p5 / f"c2_bidirsel_{ds_name}.npz")
                sel_pt, sel_q = d_sel["point"], d_sel["quantiles"]
                nb_zs = all_nb_zs_26
            else:
                cpath = cache_dir / f"c2_d{delay_h}_h{horizon}_{ds_name}.npz"
                if cpath.exists():
                    d = np.load(cpath)
                    ref_pt, ref_q = d["point"], d["quantiles"]
                else:
                    if ev is None:
                        ev = Chronos2ForwardEvaluator(batch_size=64, horizon=horizon, delay_hours=delay_h)
                    keys = sorted(cov_list[0].keys()) if has_exog else []
                    ref_pt, ref_q = ev.predict_subset(ds, cov_list, list(range(len(ds.origins))), keys)
                    np.savez_compressed(cpath, point=ref_pt, quantiles=ref_q)

                if has_exog:
                    spath = cache_dir / f"c2_bidirsel_d{delay_h}_h{horizon}_{ds_name}.npz"
                    if spath.exists():
                        ds_np = np.load(spath)
                        sel_pt, sel_q = ds_np["point"], ds_np["quantiles"]
                    else:
                        if ev is None:
                            ev = Chronos2ForwardEvaluator(batch_size=64, horizon=horizon, delay_hours=delay_h)
                        transforms = prof.get_feature_transforms(cat)
                        aug_covs = augment_cov_list_with_derived_features(cov_list, transforms)
                        init_keys = [c for c in sorted(cov_list[0].keys()) if c not in CALENDAR_KEYS]
                        sel_pt, sel_q, _ = run_rolling_tsfm_forward_selection(
                            ds, aug_covs, ev,
                            cal_start_day=38, cal_window=35, reselect_every=90,
                            min_marginal_gain=0.003, min_step_gain=0.002,
                            cold_start_keys=init_keys,
                        )
                        np.savez_compressed(spath, point=sel_pt, quantiles=sel_q)
                else:
                    sel_pt, sel_q = ref_pt, ref_q
                nb_zs = _compute_matured_zscores({ds_name: ds}, {ds_name: (ref_pt, ref_q, 0.0)})

            exog_dicts, exog_keys = _extract_future_nwp_dicts(cov_list, horizon=horizon) if has_exog else (None, [])

            r_det = Phase5Chronos2Harness(prof, use_laya=False, business_domain=biz).run(
                ds, cat, (ref_pt, ref_q), (sel_pt, sel_q),
                exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
                neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=nb_zs,
            )
            r_laya = Phase5Chronos2Harness(
                prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=True,
                enable_laya_v2_hedge=True, business_domain=biz,
            ).run(
                ds, cat, (ref_pt, ref_q), (sel_pt, sel_q),
                exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
                neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=nb_zs,
            )
            r_laya_pure = Phase5Chronos2Harness(
                prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=True,
                enable_laya_v2_hedge=False, business_domain=biz,
            ).run(
                ds, cat, (ref_pt, ref_q), (sel_pt, sel_q),
                exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
                neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=nb_zs,
            )
            r_laya_frz = Phase5Chronos2Harness(
                prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=False,
                enable_laya_v2_hedge=False, business_domain=biz,
            ).run(
                ds, cat, (ref_pt, ref_q), (sel_pt, sel_q),
                exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
                neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=nb_zs,
            )

            for m_name, pt, q in [
                ("Chronos2_Base", ref_pt, ref_q),
                ("ChronoHarness_Det", r_det["pred_pt"], r_det["pred_q"]),
                ("ChronoHarness_Laya_Frozen", r_laya_frz["pred_pt"], r_laya_frz["pred_q"]),
                ("ChronoHarness_Laya_Pure", r_laya_pure["pred_pt"], r_laya_pure["pred_q"]),
                ("ChronoHarness_Laya", r_laya["pred_pt"], r_laya["pred_q"]),
            ]:
                met = _eval_metrics(ds, pt, q, ref_pt)
                rows.append({
                    "Delay_h": delay_h,
                    "Horizon_h": horizon,
                    "Config": f"d{delay_h}_h{horizon}",
                    "Business": biz,
                    "Dataset": ds_name,
                    "Method": m_name,
                    **met,
                })
                if m_name in ("ChronoHarness_Det", "ChronoHarness_Laya"):
                    print(
                        f"  [{m_name:18s}] {ds_name:26s} | Gain={met['Gain_vs_Ref_pct']:+6.2f}% | "
                        f"CRPS={met['CRPS_Norm']:.3f} | CovGap={met['Active_CovGap80']:.3f}",
                        flush=True,
                    )
            if delay_h == 27 and horizon == 24:
                vm = ds.valid_mask
                pt_det = r_det["pred_pt"]
                pt_laya = r_laya["pred_pt"]
                for s_label, s0, s1 in [("H_1_6h", 0, 6), ("H_7_12h", 6, 12), ("H_13_24h", 12, 24), ("H_1_24h", 0, 24)]:
                    mae_b = float(np.mean(np.abs(ds.targets[vm, s0:s1] - ref_pt[vm, s0:s1])))
                    mae_d = float(np.mean(np.abs(ds.targets[vm, s0:s1] - pt_det[vm, s0:s1])))
                    mae_l = float(np.mean(np.abs(ds.targets[vm, s0:s1] - pt_laya[vm, s0:s1])))
                    slice_rows.append({
                        "Slice": s_label,
                        "Dataset": ds_name,
                        "Base_MASE": mae_b / max(ds.mase_denom, 1e-6),
                        "Det_MASE": mae_d / max(ds.mase_denom, 1e-6),
                        "Det_Gain_pct": (mae_b - mae_d) / max(mae_b, 1e-9) * 100.0,
                        "Harness_MASE": mae_l / max(ds.mase_denom, 1e-6),
                        "Gain_pct": (mae_b - mae_l) / max(mae_b, 1e-9) * 100.0,
                    })
        if ev is not None:
            ev.close()

    df_g3 = pd.DataFrame(rows)
    out_csv = res_dir / "ieee_tii_gap3_delay_horizon_3ds.csv"
    df_g3.to_csv(out_csv, index=False)

    if slice_rows:
        df_sl = pd.DataFrame(slice_rows)
        out_sl = res_dir / "ieee_tii_gap3_horizon_slices_3ds.csv"
        df_sl.to_csv(out_sl, index=False)
        print("\n--- SUB-HORIZON SLICE BREAKDOWN (delay=27h, horizon=24h) ---")
        print(df_sl.groupby("Slice", as_index=False)[["Base_MASE", "Det_MASE", "Det_Gain_pct", "Harness_MASE", "Gain_pct"]].mean().round(3).to_string(index=False))
        print(f"Saved: {out_sl}")

    print("\n" + "=" * 96)
    print(f"GAP 3 SUMMARY: DELAY & MULTI-HORIZON ROBUSTNESS (3 DATASETS, elapsed={time.time()-t0_all:.1f}s)")
    print("=" * 96)
    summary = (
        df_g3.groupby(["Config", "Delay_h", "Horizon_h", "Method"], as_index=False)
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
