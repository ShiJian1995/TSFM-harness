"""External Held-Out Non-Energy Benchmark Evaluation (Plan B / M2 Audit).

Evaluates TSFM-Harness with ZERO Layer-1 code modifications and ZERO hyperparameter
tuning on 4 completely unseen, pre-registered non-energy FEV-Bench hourly domains
using only a declarative Layer-2 JSON ontology (`ontologies/heldout_nonenergy_ontology.json`):
  1. M_DENSE_Traffic       (Urban Road Traffic Flow, id=0, 2 years / 730d, non-negative)
  2. LOOP_SEATTLE_Speed    (Freeway Loop Speed, id=0, 1 year / 365d, non-negative)
  3. UCI_AirQuality_C6H6   (Chemical Air-Quality Sensor C6H6 + weather T/RH/AH, 390d, non-negative)
  4. Jena_Weather_Temp     (Meteorological Air Temperature target_1, 1 year / 366d, signed)

Enforces the exact same strict causal contract (H=24h, delay=27h, L_mat=3d, 7d cold start,
zero future leakage) and compares against Chronos-2 Base, Additive ACI, AgACI, ELF,
DeltaAdapter, Det (+ same-pipeline Det+Additive ACI), NonCtx MirrorDescent on P8,
Frozen Laya, Laya-Pure, Full Laya, and Energy-to-Non-Energy LODO warm-start.

Saves archived results to `results/ieee_tii_heldout_nonenergy_eval.csv`.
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
from typing import Any, Dict, List, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from chrono_harness.business_layer import BusinessProfileConfig
from chrono_harness.phase5_chronos2_harness import Phase5Chronos2Harness
from chrono_harness.plane_c_laya_v2 import (
    LayaContinualControllerV2,
    LayaDayRepr,
    apply_block_policy_np,
    build_candidate_matrix,
)
from chrono_harness.tsfm_forward_selector import (
    CALENDAR_KEYS,
    Chronos2ForwardEvaluator,
    run_rolling_tsfm_forward_selection,
)
from tsfm_eval.data_loader import EnergyDataset, load_protocol
from tsfm_eval.hf_energy_loader import FEV_REPO, _build_rolling_dataset_with_covs
from scripts.run_baselines import (
    run_c2_additive_aci,
    run_c2_agaci,
    run_c2_delta_adapter,
    run_c2_elf_online_linear,
)
from tsfm_eval.metrics import _eval_metrics, _extract_future_nwp_dicts
from scripts.run_stage3_ablation import (
    _build_all_states_and_cands,
    _load_trace,
    _simulate_nonctx_mirror_descent_p8,
    _train_lodo_prior,
)


def _build_fev_series(
    rel_path: str,
    ds_name: str,
    unit: str,
    non_negative: bool,
    target_col: str,
    cov_cols: List[str],
    horizon: int = 24,
    delay_hours: int = 27,
    max_ctx_h: int = 512,
) -> Tuple[EnergyDataset, List[Dict[str, np.ndarray]]]:
    p = hf_hub_download(FEV_REPO, rel_path, repo_type="dataset", local_files_only=True)
    df = pd.read_parquet(p)
    row = df.iloc[0]
    ts = pd.to_datetime(row["timestamp"], utc=True)
    y_arr = np.asarray(row[target_col], dtype=np.float64)
    target_s = pd.Series(y_arr, index=ts)

    cov_dict: Dict[str, np.ndarray] = {}
    for c in cov_cols:
        cov_dict[c] = np.asarray(row[c], dtype=np.float64)
    cov_df = pd.DataFrame(cov_dict, index=ts) if cov_cols else pd.DataFrame(index=ts)

    # Align daily origins to 00:00 UTC starting after 9 days (168h init ctx + 28h causal lag)
    start_day = ts.min().ceil("D") + pd.Timedelta(days=9)
    end_day = ts.max().floor("D") - pd.Timedelta(days=1)
    origins = pd.date_range(start_day, end_day, freq="1D", tz="UTC")

    return _build_rolling_dataset_with_covs(
        name=ds_name,
        unit=unit,
        non_negative=non_negative,
        target_s=target_s,
        cov_df=cov_df,
        origins_idx=origins,
        horizon=horizon,
        delay_hours=delay_hours,
        init_ctx_h=168,
        max_ctx_h=max_ctx_h,
    )


def _train_energy_only_lodo_prior(exp_dir: Path, ctrl: LayaContinualControllerV2) -> Dict[str, torch.Tensor]:
    """Train a 71K continual adapter prior strictly on the 22 Energy/Equipment datasets (zero non-energy data)."""
    traces_dir = exp_dir / "results" / "traces_v2"
    repr_dir = traces_dir / "laya_reprs"
    with open(traces_dir / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    train_entries = []
    for meta in manifest:
        if meta["is_fault"] or meta["dataset"] == "ETTm2_OT":
            continue
        tr = _load_trace(traces_dir, meta)
        _, cands_all, exp_ready_all = _build_all_states_and_cands(tr, meta)
        blob = torch.load(repr_dir / f"{meta['dataset']}.pt", map_location="cpu", weights_only=True)
        m_all, c_all, b_all = blob["m"], blob["c"], blob["b"]
        reprs = [LayaDayRepr(markers_h=m_all[i], cls_h=c_all[i], base_logits=b_all[i]) for i in range(int(meta["n_days"]))]
        train_entries.append((meta, tr, cands_all, exp_ready_all, reprs))

    t0 = time.time()
    warm = _train_lodo_prior(ctrl, train_entries, steps=250, batch_size=64, seed=42)
    print(f"  [Energy->NonEnergy LODO Prior] Pretrained on Clean-22 ({len(train_entries)} energy/equip ds) in {time.time()-t0:.1f}s", flush=True)
    return warm


def main() -> None:
    t0_all = time.time()
    exp_dir = Path(__file__).resolve().parent.parent
    res_dir = exp_dir / "results"
    cache_dir = res_dir / "cache_heldout"
    cache_dir.mkdir(parents=True, exist_ok=True)

    proto = load_protocol(exp_dir / "protocol.json")
    horizon = int(proto["forecasting_clock"]["horizon_hours"])
    max_ctx = int(proto["forecasting_clock"]["context_hours_max"])
    delay_h = int(proto["forecasting_clock"]["observation_delay_hours"])

    prof = BusinessProfileConfig.from_json(exp_dir / "ontologies" / "heldout_nonenergy_ontology.json")

    specs_def = [
        ("M_DENSE_Traffic", "Traffic", "veh/h", True, "M_DENSE/1H/train-00000-of-00001.parquet", "target", []),
        ("LOOP_SEATTLE_Speed", "Speed", "mph", True, "LOOP_SEATTLE/1H/train-00000-of-00001.parquet", "target", []),
        ("UCI_AirQuality_C6H6", "AirQuality", "ug/m3", True, "uci_air_quality/1H/train-00000-of-00001.parquet", "C6H6(GT)", ["T", "RH", "AH"]),
        ("Jena_Weather_Temp", "Meteorology", "degC", False, "jena_weather/1H/train-00000-of-00001.parquet", "target_1", []),
    ]

    datasets: List[Tuple[str, str, EnergyDataset, List[Dict[str, np.ndarray]], bool]] = []
    for ds_name, cat, unit, non_neg, rel_p, tgt_col, cov_cols in specs_def:
        ds, covs = _build_fev_series(rel_p, ds_name, unit, non_neg, tgt_col, cov_cols, horizon=horizon, delay_hours=delay_h, max_ctx_h=max_ctx)
        has_exog = len(cov_cols) > 0
        datasets.append((ds_name, cat, ds, covs, has_exog))
        print(f"  [Loaded HeldOut] {ds_name:22s} | cat={cat:11s} | N={len(ds.origins)} valid={int(ds.valid_mask.sum())} | exog={cov_cols}", flush=True)

    # Stage 1: Frozen Chronos-2 Base & O(K) BidirSel (cached)
    c2_base_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    c2_sel_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    c2_eval = None

    def _get_eval() -> Chronos2ForwardEvaluator:
        nonlocal c2_eval
        if c2_eval is None:
            c2_eval = Chronos2ForwardEvaluator(batch_size=64, horizon=horizon, delay_hours=delay_h)
        return c2_eval

    for ds_name, cat, ds, covs, has_exog in datasets:
        p_base = cache_dir / f"c2_base_{ds_name}.npz"
        if p_base.exists():
            d = np.load(p_base)
            c2_base_map[ds_name] = (d["point"], d["quantiles"])
        else:
            ev = _get_eval()
            keys = sorted(covs[0].keys()) if has_exog else []
            pt, q = ev.predict_subset(ds, covs, list(range(len(ds.origins))), keys)
            np.savez_compressed(p_base, point=pt, quantiles=q)
            c2_base_map[ds_name] = (pt, q)

        p_sel = cache_dir / f"c2_bidirsel_{ds_name}.npz"
        if p_sel.exists():
            d = np.load(p_sel)
            c2_sel_map[ds_name] = (d["point"], d["quantiles"])
        else:
            ev = _get_eval()
            init_keys = [c for c in sorted(covs[0].keys()) if c not in CALENDAR_KEYS] if has_exog else []
            pt_s, q_s, _ = run_rolling_tsfm_forward_selection(
                ds, covs, ev,
                cal_start_day=38, cal_window=35, reselect_every=90,
                min_marginal_gain=0.003, min_step_gain=0.002,
                cold_start_keys=init_keys,
            )
            np.savez_compressed(p_sel, point=pt_s, quantiles=q_s)
            c2_sel_map[ds_name] = (pt_s, q_s)

    if c2_eval is not None:
        c2_eval.close()
        torch.cuda.empty_cache()

    # Stage 2: Load frozen 421M Laya with EXACT DEFAULT Clean-22 hyperparameters (ZERO tuning!)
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
    energy_prior_state = _train_energy_only_lodo_prior(exp_dir, laya_v2)

    rows: List[Dict[str, object]] = []
    trigger_rows: List[Dict[str, object]] = []

    for ds_name, cat, ds, covs, has_exog in datasets:
        base_pt, base_q = c2_base_map[ds_name]
        sel_pt, sel_q = c2_sel_map[ds_name]
        exog_dicts, exog_keys = _extract_future_nwp_dicts(covs, horizon=horizon) if has_exog else (None, [])

        # External baselines
        add_pt, add_q = run_c2_additive_aci(ds, base_pt, base_q)
        ag_pt, ag_q = run_c2_agaci(ds, base_pt, base_q)
        elf_pt, elf_q = run_c2_elf_online_linear(ds, base_pt, base_q, horizon=horizon)
        da_pt, da_q = run_c2_delta_adapter(ds, base_pt, base_q, covs, has_exog=has_exog, horizon=horizon)

        # TSFM-Harness Det (with trace for NonCtx P8 & trigger audit) + Det uncal + Det + Additive ACI
        r_det = Phase5Chronos2Harness(prof, use_laya=False, business_domain=cat).run(
            ds, cat, (base_pt, base_q), (sel_pt, sel_q),
            exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
            record_trace=True,
        )
        r_det_uncal = Phase5Chronos2Harness(prof, use_laya=False, business_domain=cat).run(
            ds, cat, (base_pt, base_q), (sel_pt, sel_q),
            exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
            enable_multiplicative_aci=False,
        )
        _, det_add_q = run_c2_additive_aci(ds, r_det_uncal["pred_pt"], r_det_uncal["pred_q"])

        # Audit raw hard triggers & shields on unseen non-energy domain
        tr_list = r_det["trace"]
        n_hard = sum(1 for x in tr_list if x["hard"])
        n_shield = sum(1 for x in tr_list if x["shield"])
        trigger_rows.append({"Dataset": ds_name, "Domain": cat, "Origins": len(tr_list), "Hard": n_hard, "Rate_pct": 100.0 * n_hard / len(tr_list), "Shield": n_shield})

        # Build exact P8 candidates from trace for fair NonCtx MirrorDescent control
        N = len(ds.origins)
        H = ds.targets.shape[1]
        cands_all = np.zeros((N, 8, H), dtype=np.float32)
        exp_ready_all = []
        n_mat_clean = 0
        lag = int(ds.maturity_lag_days)
        for t in range(N):
            s = t - lag
            if s >= 0 and (not tr_list[s]["hard"]) and (not tr_list[s]["shield"]) and np.all(np.isfinite(ds.observed_targets[s])):
                n_mat_clean += 1
            v_sel_t = tr_list[t]["views"][0]
            v_all_t = tr_list[t]["views"][1]
            cands_all[t] = build_candidate_matrix(v_sel_t, v_all_t, tr_list[t]["exp_raw"], tr_list[t]["mem_res"])
            exp_ready_all.append(bool(float(tr_list[t]["exp_alpha"]) > 1e-6 or n_mat_clean >= 55))

        tr_dict = {
            "targets": ds.targets,
            "observed_targets": ds.observed_targets,
            "ref_pt": base_pt,
            "det_pred": r_det["pred_pt"],
            "valid_mask": ds.valid_mask,
            "hard": np.array([x["hard"] for x in tr_list], dtype=bool),
            "shield": np.array([x["shield"] for x in tr_list], dtype=bool),
            "night": np.stack([x["night"] for x in tr_list], axis=0),
        }
        meta_fake = {
            "n_days": N,
            "maturity_lag": lag,
            "mase_denom": float(ds.mase_denom),
            "non_negative": bool(ds.non_negative),
        }
        nc_pt = _simulate_nonctx_mirror_descent_p8(tr_dict, meta_fake, cands_all, exp_ready_all, composite_grad=True)
        # Apply exact same Delayed-Hedge against Det
        from scripts.run_stage3_ablation import _apply_hedge_post
        nc_h_pt, _ = _apply_hedge_post(nc_pt, tr_dict, meta_fake, hedge_mode="det")
        nc_q = np.clip(r_det["pred_q"] + (nc_pt - r_det["pred_pt"])[:, None, :], 0.0, None) if ds.non_negative else (r_det["pred_q"] + (nc_pt - r_det["pred_pt"])[:, None, :])
        nc_h_q = np.clip(r_det["pred_q"] + (nc_h_pt - r_det["pred_pt"])[:, None, :], 0.0, None) if ds.non_negative else (r_det["pred_q"] + (nc_h_pt - r_det["pred_pt"])[:, None, :])

        # Frozen Laya, Evolving Laya-Pure, Full Laya (+ Hedge) — zero warm-start
        laya_v2.set_warm_start_state(None)
        r_frz = Phase5Chronos2Harness(
            prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=False,
            enable_laya_v2_hedge=False, business_domain=cat,
        ).run(ds, cat, (base_pt, base_q), (sel_pt, sel_q), exogenous_dicts=exog_dicts, exogenous_keys=exog_keys)

        r_pure = Phase5Chronos2Harness(
            prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=True,
            enable_laya_v2_hedge=False, business_domain=cat,
        ).run(ds, cat, (base_pt, base_q), (sel_pt, sel_q), exogenous_dicts=exog_dicts, exogenous_keys=exog_keys)

        r_laya = Phase5Chronos2Harness(
            prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=True,
            enable_laya_v2_hedge=True, business_domain=cat,
        ).run(ds, cat, (base_pt, base_q), (sel_pt, sel_q), exogenous_dicts=exog_dicts, exogenous_keys=exog_keys)

        # Energy-to-Non-Energy LODO Transfer (warm-started strictly on Clean-22 energy/equip adapter!)
        laya_v2.set_warm_start_state(energy_prior_state)
        r_lodo_frz = Phase5Chronos2Harness(
            prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=False,
            enable_laya_v2_hedge=False, business_domain=cat,
        ).run(ds, cat, (base_pt, base_q), (sel_pt, sel_q), exogenous_dicts=exog_dicts, exogenous_keys=exog_keys)

        r_lodo_evo = Phase5Chronos2Harness(
            prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=True,
            enable_laya_v2_hedge=True, business_domain=cat,
        ).run(ds, cat, (base_pt, base_q), (sel_pt, sel_q), exogenous_dicts=exog_dicts, exogenous_keys=exog_keys)
        laya_v2.set_warm_start_state(None)

        eval_list = [
            ("Chronos2_Base", base_pt, base_q),
            ("C2_Additive_ACI", add_pt, add_q),
            ("C2_AgACI", ag_pt, ag_q),
            ("C2_ELF_OnlineLinear", elf_pt, elf_q),
            ("C2_DeltaAdapter", da_pt, da_q),
            ("Det_wo_Cal", r_det_uncal["pred_pt"], r_det_uncal["pred_q"]),
            ("Det_Additive_ACI", r_det_uncal["pred_pt"], det_add_q),
            ("TSFM_Harness_Det", r_det["pred_pt"], r_det["pred_q"]),
            ("NonCtx_MirrorDescent_P8", nc_pt, nc_q),
            ("NonCtx_MirrorDescent_P8_Hedge", nc_h_pt, nc_h_q),
            ("TSFM_Harness_Frozen_Laya", r_frz["pred_pt"], r_frz["pred_q"]),
            ("TSFM_Harness_Laya_Pure", r_pure["pred_pt"], r_pure["pred_q"]),
            ("TSFM_Harness_Laya", r_laya["pred_pt"], r_laya["pred_q"]),
            ("LODO_EnergyPrior_Frozen", r_lodo_frz["pred_pt"], r_lodo_frz["pred_q"]),
            ("LODO_EnergyPrior_Evolving", r_lodo_evo["pred_pt"], r_lodo_evo["pred_q"]),
        ]
        ds_row_map = {}
        for m_name, pt_m, q_m in eval_list:
            met = _eval_metrics(ds, pt_m, q_m, base_pt)
            ds_row_map[m_name] = met
            rows.append({"Domain": cat, "Dataset": ds_name, "Method": m_name, **met})

        print(
            f"  [HeldOut] {ds_name:22s} | Base={ds_row_map['Chronos2_Base']['MASE']:.3f} | "
            f"Det={ds_row_map['TSFM_Harness_Det']['Gain_vs_Ref_pct']:+6.2f}% | "
            f"Frz={ds_row_map['TSFM_Harness_Frozen_Laya']['Gain_vs_Ref_pct']:+6.2f}% | "
            f"Pure={ds_row_map['TSFM_Harness_Laya_Pure']['Gain_vs_Ref_pct']:+6.2f}% | "
            f"Laya={ds_row_map['TSFM_Harness_Laya']['Gain_vs_Ref_pct']:+6.2f}% | "
            f"LODO-Frz={ds_row_map['LODO_EnergyPrior_Frozen']['Gain_vs_Ref_pct']:+6.2f}% | "
            f"NC-Pure={ds_row_map['NonCtx_MirrorDescent_P8']['Gain_vs_Ref_pct']:+6.2f}% | "
            f"Hard={n_hard}/{len(tr_list)}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    out_csv = res_dir / "ieee_tii_heldout_nonenergy_eval.csv"
    df.to_csv(out_csv, index=False)

    print("\n" + "=" * 105)
    print(f"EXTERNAL HELD-OUT NON-ENERGY SUMMARY (HeldOut-4, N=4, ZERO TUNING, elapsed={time.time()-t0_all:.1f}s)")
    print("=" * 105)
    summ = df.groupby("Method", as_index=False)[["MASE", "Gain_vs_Ref_pct", "Cold60_Gain_pct", "Mature_Gain_pct", "CRPS_Norm", "Winkler80_Norm", "Active_CovGap80"]].mean().sort_values("MASE")
    print(summ.to_string(index=False))
    print("\n=== HELD-OUT TRIGGER AUDIT ===")
    print(pd.DataFrame(trigger_rows).to_string(index=False))
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
