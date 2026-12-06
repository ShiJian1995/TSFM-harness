"""Same-Pipeline Conformal Calibration Control (M3 Audit).

Reconstructs the EXACT `TSFM-Harness (Det)` point forecast and shifted uncalibrated
quantiles from the archived operational traces (`results/traces_v2/*.npz`) + cached
Chronos-2 quantile fans, then evaluates four conformal calibration schemes on the
EXACT same `(det_pt, det_q_raw)` stream across all 23 clean benchmarks (reporting
Clean-22 primary, Solar-4 non-negativity subset, and Clean-23 sensitivity):
  1. Det_wo_Cal         (uncalibrated shifted quantiles, identical to `Abl_wo_DirB_MultACI`)
  2. Det_Additive_ACI   (symmetric additive ACI, Gibbs & Candes 2021)
  3. Det_AgACI          (online aggregated symmetric ACI, Zaffran et al. 2022)
  4. Det_TailACI        (physics-bounded multiplicative asymmetric TailACI, identical to `Det`)

Saves archived results to `results/ieee_tii_same_pipeline_cal_ablation.csv`.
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
from typing import Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from chrono_harness.fook_ontology import apply_solar_night_zero
from chrono_harness.phase5_chronos2_harness import MultiplicativeAsymmetricTailACI
from chrono_harness.sandbox_and_gate import _clip_non_neg
from chrono_harness.tsfm_forward_selector import CALENDAR_KEYS
from tsfm_eval.data_loader import build_datasets, build_deterministic_covariates, load_protocol
from tsfm_eval.hf_energy_loader import HF_CATEGORY_MAP, build_expanded_phase5_hf_datasets
from tsfm_eval.metrics import CATEGORY_MAP
from scripts.run_baselines import _load_c2_base_map, run_c2_additive_aci, run_c2_agaci
from tsfm_eval.metrics import _eval_metrics
from scripts.run_main_harness import BUSINESS_DOMAIN_MAP, OPSD_SELECTED


def _apply_night_zero_all(pt: np.ndarray, q: np.ndarray, night_masks: np.ndarray) -> np.ndarray:
    out = q.copy()
    for t in range(len(pt)):
        nm = night_masks[t]
        if np.any(nm):
            _, out[t] = apply_solar_night_zero(pt[t], out[t], nm)
    return out


def main() -> None:
    t0 = time.time()
    exp_dir = Path(__file__).resolve().parent.parent
    res_dir = exp_dir / "results"
    traces_dir = res_dir / "traces_v2"
    cache_p1 = res_dir / "cache"
    cache_p3 = res_dir / "cache_phase3"
    cache_p5 = res_dir / "cache_phase5"

    proto = load_protocol(exp_dir / "protocol.json")
    horizon = int(proto["forecasting_clock"]["horizon_hours"])
    max_ctx = int(proto["forecasting_clock"]["context_hours_max"])
    delay_h = int(proto["forecasting_clock"]["observation_delay_hours"])

    hf_ds, hf_covs = build_expanded_phase5_hf_datasets(horizon=horizon, delay_hours=delay_h, max_ctx_h=max_ctx)
    opsd_all_ds = build_datasets(proto)
    opsd_ds = {k: opsd_all_ds[k] for k in OPSD_SELECTED}
    opsd_covs = {
        k: build_deterministic_covariates(opsd_ds[k], CATEGORY_MAP[k], horizon=horizon, delay_hours=delay_h)
        for k in OPSD_SELECTED
    }

    all_specs = []
    for k, ds in hf_ds.items():
        has_exog = any(col not in CALENDAR_KEYS for col in hf_covs[k][0].keys())
        all_specs.append((k, HF_CATEGORY_MAP[k], ds, hf_covs[k], has_exog))
    for k in OPSD_SELECTED:
        all_specs.append((k, CATEGORY_MAP[k], opsd_ds[k], opsd_covs[k], False))

    c2_base_map = _load_c2_base_map(all_specs, cache_p1, cache_p3, cache_p5, horizon, delay_h)
    ds_map = {sp[0]: sp[2] for sp in all_specs}

    with open(traces_dir / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Also load phase5 CSV to verify Det_TailACI reproduces live Det exactly
    df_p5 = pd.read_csv(res_dir / "phase5_chronos2_26ds_eval.csv")
    det_ref_map = df_p5[df_p5["Method"] == "Phase5_Chronos2_Det"].set_index("Dataset")

    rows: List[Dict[str, object]] = []
    max_w_diff = 0.0
    max_g_diff = 0.0

    for meta in manifest:
        ds_name = meta["dataset"]
        biz = meta["business"]
        if meta["is_fault"]:
            continue

        ds = ds_map[ds_name]
        tr = np.load(traces_dir / f"{ds_name}.npz")
        v_all_pt, v_all_q = c2_base_map[ds_name]
        d_sel = np.load(cache_p5 / f"c2_bidirsel_{ds_name}.npz")
        v_sel_pt, v_sel_q = d_sel["point"], d_sel["quantiles"]

        N = len(ds.origins)
        det_pt = tr["det_pred"].astype(np.float32)
        p_view = tr["p_view"].astype(np.float64)     # (N, 3) for [sel, all, blend]
        night_masks = tr["night"].astype(bool)       # (N, H)
        hard_flags = tr["hard"].astype(bool)
        is_anom_flags = tr["is_anom"].astype(bool)
        shield_flags = tr["shield"].astype(bool)

        # Reconstruct exact shifted raw quantiles before Op_Cal (lines 673-678 & 821-830 of phase5_chronos2_harness.py)
        det_q_shifted = np.zeros_like(v_all_q, dtype=np.float32)
        det_q_uncal = np.zeros_like(v_all_q, dtype=np.float32)
        cal_uncal = MultiplicativeAsymmetricTailACI(mase_denom=ds.mase_denom, lr_scale=0.0)
        cal_tail = MultiplicativeAsymmetricTailACI(mase_denom=ds.mase_denom, lr_scale=0.035)
        q_tail = np.zeros_like(v_all_q, dtype=np.float32)
        lag = int(ds.maturity_lag_days)

        for t in range(N):
            s = t - lag
            if s >= 0 and np.all(np.isfinite(ds.observed_targets[s])):
                cal_tail.update(ds.observed_targets[s], q_tail[s], night_mask=night_masks[s])

            if hard_flags[t]:
                b_pt = v_all_pt[t].astype(np.float64)
                b_q = v_all_q[t].astype(np.float64)
            else:
                v_bld_pt = 0.5 * (v_sel_pt[t].astype(np.float64) + v_all_pt[t].astype(np.float64))
                v_bld_q = 0.5 * (v_sel_q[t].astype(np.float64) + v_all_q[t].astype(np.float64))
                b_pt = p_view[t, 0] * v_sel_pt[t] + p_view[t, 1] * v_all_pt[t] + p_view[t, 2] * v_bld_pt
                b_q = p_view[t, 0] * v_sel_q[t] + p_view[t, 1] * v_all_q[t] + p_view[t, 2] * v_bld_q

            pt_t = det_pt[t].astype(np.float64)
            q_sh = b_q + (pt_t - b_pt)[None, :]
            pt_t = _clip_non_neg(pt_t, ds.non_negative)
            pt_t, q_sh = apply_solar_night_zero(pt_t, q_sh, night_masks[t])
            det_q_shifted[t] = np.sort(_clip_non_neg(q_sh, ds.non_negative), axis=0).astype(np.float32)

            ew = 1.15 if (is_anom_flags[t] and (not hard_flags[t]) and (not shield_flags[t])) else 1.0
            det_q_uncal[t] = cal_uncal.calibrate(pt_t, q_sh, ds.non_negative, night_mask=night_masks[t], extreme_widen=ew)
            q_tail[t] = cal_tail.calibrate(pt_t, q_sh, ds.non_negative, night_mask=night_masks[t], extreme_widen=ew)

        # Apply standard symmetric Additive ACI and AgACI to the EXACT same (det_pt, det_q_uncal)
        _, q_add = run_c2_additive_aci(ds, det_pt, det_q_uncal)
        q_add = _apply_night_zero_all(det_pt, q_add, night_masks)

        _, q_ag = run_c2_agaci(ds, det_pt, det_q_uncal)
        q_ag = _apply_night_zero_all(det_pt, q_ag, night_masks)

        for m_name, q_m in [
            ("Det_wo_Cal", det_q_uncal),
            ("Det_Additive_ACI", q_add),
            ("Det_AgACI", q_ag),
            ("Det_TailACI", q_tail),
        ]:
            met = _eval_metrics(ds, det_pt, q_m, v_all_pt)
            # Active coverage raw value
            vm = ds.valid_mask
            y_v = ds.targets[vm]
            act = np.abs(y_v) > 1e-3
            cov80 = float(np.mean((y_v[act] >= q_m[vm][:, 0, :][act]) & (y_v[act] <= q_m[vm][:, -1, :][act]))) if np.any(act) else 0.80
            rows.append({
                "Business": biz,
                "Dataset": ds_name,
                "Method": m_name,
                "MASE": met["MASE"],
                "CRPS_Norm": met["CRPS_Norm"],
                "Winkler80_Norm": met["Winkler80_Norm"],
                "Active_Cov80": cov80,
                "Active_CovGap80": met["Active_CovGap80"],
            })
            if m_name == "Det_TailACI" and ds_name in det_ref_map.index:
                max_w_diff = max(max_w_diff, abs(met["Winkler80_Norm"] - float(det_ref_map.loc[ds_name, "Winkler80_Norm"])))
                max_g_diff = max(max_g_diff, abs(met["Active_CovGap80"] - float(det_ref_map.loc[ds_name, "Active_CovGap80"])))

    print(f"[Verification vs live Det CSV] max |Winkler diff|={max_w_diff:.6f}, max |CovGap diff|={max_g_diff:.6f}", flush=True)

    df = pd.DataFrame(rows)
    out_csv = res_dir / "ieee_tii_same_pipeline_cal_ablation.csv"
    df.to_csv(out_csv, index=False)

    for label, sub in [
        ("CLEAN-22 (PRIMARY)", df[df["Dataset"] != "ETTm2_OT"]),
        ("SOLAR-4 (NON-NEGATIVE ACTIVE-HOUR)", df[df["Business"] == "1_Solar_Power"]),
        ("WIND-3 (NON-NEGATIVE)", df[df["Business"] == "2_Wind_Power"]),
        ("NON-NEG SUBSET (SOLAR+WIND, n=7)", df[df["Business"].isin(["1_Solar_Power", "2_Wind_Power"])]),
        ("CLEAN-23 (SENSITIVITY)", df),
    ]:
        print(f"\n=== SAME-PIPELINE CALIBRATION CONTROL: {label} ===")
        s = sub.groupby("Method", as_index=False)[["MASE", "CRPS_Norm", "Winkler80_Norm", "Active_Cov80", "Active_CovGap80"]].mean()
        print(s.to_string(index=False))
        if label == "CLEAN-22 (PRIMARY)":
            piv_w = sub.pivot(index="Dataset", columns="Method", values="Winkler80_Norm")
            piv_g = sub.pivot(index="Dataset", columns="Method", values="Active_CovGap80")
            piv_c = sub.pivot(index="Dataset", columns="Method", values="CRPS_Norm")
            for other in ["Det_wo_Cal", "Det_Additive_ACI", "Det_AgACI"]:
                dw = piv_w[other].values - piv_w["Det_TailACI"].values
                dg = piv_g[other].values - piv_g["Det_TailACI"].values
                dc = piv_c[other].values - piv_c["Det_TailACI"].values
                pw = float(wilcoxon(dw).pvalue) if np.any(np.abs(dw) > 1e-12) else 1.0
                pg = float(wilcoxon(dg).pvalue) if np.any(np.abs(dg) > 1e-12) else 1.0
                pc = float(wilcoxon(dc).pvalue) if np.any(np.abs(dc) > 1e-12) else 1.0
                print(
                    f"  TailACI vs {other:16s}: "
                    f"Wink wins={(dw>0).sum()}/{len(dw)} (p={pw:.4g}) | "
                    f"Gap wins={(dg>0).sum()}/{len(dg)} (p={pg:.4g}) | "
                    f"CRPS wins={(dc>0).sum()}/{len(dc)} (p={pc:.4g})"
                )

    print(f"\nSaved: {out_csv} (elapsed={time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
