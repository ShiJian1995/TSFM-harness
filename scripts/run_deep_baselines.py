"""IEEE TII Step 2: Tier 2 Deep Learning Baselines (DLinear, PatchTST, iTransformer, TiDE).

Runs all 4 deep forecasting baselines under the exact Phase 5 strict causal operational contract
(`H=24`, `delay_hours=27`, `7d` cold start, zero future leakage) across all 26 public benchmarks,
and merges with Step 1 (`ieee_tii_step1_26ds_comparison.csv`) into the unified 19-method master table
`results/ieee_tii_master_26ds_19methods.csv`.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from chrono_harness.deep_baselines import run_deep_baseline_rolling
from chrono_harness.tsfm_forward_selector import CALENDAR_KEYS
from tsfm_eval.data_loader import EnergyDataset, build_datasets, build_deterministic_covariates, load_protocol
from tsfm_eval.hf_energy_loader import HF_CATEGORY_MAP, build_expanded_phase5_hf_datasets
from tsfm_eval.metrics import CATEGORY_MAP
from scripts.run_baselines import _load_c2_base_map
from tsfm_eval.metrics import _eval_metrics
from scripts.run_main_harness import BUSINESS_DOMAIN_MAP, OPSD_SELECTED

DEEP_MODELS = ("DLinear", "PatchTST", "iTransformer", "TiDE")


def main() -> None:
    parser = argparse.ArgumentParser(description="IEEE TII Step 2: Tier 2 Deep Learning Baselines.")
    parser.add_argument("--fast-6", action="store_true", help="Run smoke test on 6 representative datasets")
    args = parser.parse_args()

    t0_all = time.time()
    exp_dir = Path(__file__).resolve().parent.parent
    res_dir = exp_dir / "results"
    cache_p1 = res_dir / "cache"
    cache_p3 = res_dir / "cache_phase3"
    cache_p5 = res_dir / "cache_phase5"
    cache_deep = res_dir / "cache_tii_deep_t3"
    cache_deep.mkdir(parents=True, exist_ok=True)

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

    all_specs: List[Tuple[str, str, EnergyDataset, List[Dict[str, np.ndarray]], bool]] = []
    for k, ds in hf_ds.items():
        has_exog = any(col not in CALENDAR_KEYS for col in hf_covs[k][0].keys())
        all_specs.append((k, HF_CATEGORY_MAP[k], ds, hf_covs[k], has_exog))
    for k in OPSD_SELECTED:
        all_specs.append((k, CATEGORY_MAP[k], opsd_ds[k], opsd_covs[k], False))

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

    c2_base_map = _load_c2_base_map(all_specs, cache_p1, cache_p3, cache_p5, horizon, delay_h)

    rows: List[Dict[str, object]] = []
    for ds_name, cat, ds, cov_list, has_exog in all_specs:
        biz = BUSINESS_DOMAIN_MAP[ds_name]
        ref_pt, _ = c2_base_map[ds_name]
        for m_name in DEEP_MODELS:
            cpath = cache_deep / f"{m_name}_{ds_name}.npz"
            if cpath.exists():
                d = np.load(cpath)
                pt, q, elapsed = d["point"], d["quantiles"], float(d["elapsed_sec"])
            else:
                pt, q, elapsed = run_deep_baseline_rolling(
                    m_name, ds, cov_list, has_exog=has_exog, horizon=horizon, delay_hours=delay_h
                )
                np.savez_compressed(cpath, point=pt, quantiles=q, elapsed_sec=np.array(elapsed))
                print(f"  [{m_name:12s}] {ds_name:26s}: N={len(ds.origins)}, time={elapsed:.2f}s", flush=True)

            if not (np.all(np.isfinite(pt)) and np.all(np.isfinite(q))):
                raise ValueError(f"Non-finite values in {m_name} on {ds_name}")
            met = _eval_metrics(ds, pt, q, ref_pt)
            rows.append({"Business": biz, "Dataset": ds_name, "Category": cat, "Tier": "Tier2_Deep", "Method": m_name, **met})

    df_deep = pd.DataFrame(rows)

    step1_name = "ieee_tii_step1_fast6_comparison.csv" if args.fast_6 else "ieee_tii_step1_26ds_comparison.csv"
    step1_csv = res_dir / step1_name
    if step1_csv.exists():
        df_step1 = pd.read_csv(step1_csv)
        cols = list(df_deep.columns)
        df_master = pd.concat([df_step1[cols], df_deep], ignore_index=True)
    else:
        df_master = df_deep

    out_name = "ieee_tii_master_fast6_19methods.csv" if args.fast_6 else "ieee_tii_master_26ds_19methods.csv"
    out_csv = res_dir / out_name
    df_master.to_csv(out_csv, index=False)

    for sub_title, sub_df in [
        ("CLEAN-23 PRIMARY BENCHMARKS", df_master[df_master["Business"] != "6_Fault_Ops"]),
        ("FAULT-3 STRESS TESTS", df_master[df_master["Business"] == "6_Fault_Ops"]),
        ("ALL DATASETS COMBINED", df_master),
    ]:
        if sub_df.empty:
            continue
        print("\n" + "=" * 112)
        print(
            f"IEEE TII STEP 2 MASTER — {sub_title} ({sub_df['Dataset'].nunique()} DATASETS x "
            f"{sub_df['Method'].nunique()} METHODS, elapsed={time.time()-t0_all:.1f}s)"
        )
        print("=" * 112)
        summary = (
            sub_df.groupby(["Tier", "Method"], as_index=False)
            .agg(
                Mean_MASE=("MASE", "mean"),
                Mean_Gain_pct=("Gain_vs_Ref_pct", "mean"),
                Cold60_Gain=("Cold60_Gain_pct", "mean"),
                Mature_Gain=("Mature_Gain_pct", "mean"),
                CRPS_Norm=("CRPS_Norm", "mean"),
                Winkler80=("Winkler80_Norm", "mean"),
                CovGap80=("Active_CovGap80", "mean"),
            )
            .sort_values("Mean_MASE")
        )
        print(summary.to_string(index=False))
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
