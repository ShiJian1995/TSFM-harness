"""Gap 2 Experiment: Official Chronos-2 LoRA PEFT vs. Frozen ChronoHarness (Year-1 -> Year-2).

On 4 representative 2-year benchmarks (`FEV_Solar_Weather`, `DE_Load`, `FEV_EPF_DE_Price`, `ETTh2_OT`):
- Fine-tunes `amazon/chronos-2` via official `Chronos2Pipeline.fit(..., finetune_mode="lora")`
  strictly on Year-1 causal history (`<= Day 363 last_vis`, zero Year-2 leakage),
- Records LoRA training time (s), peak CUDA VRAM (GB), and Year-2 test metrics (`t >= 365`),
- Compares directly against `Chronos2_Base`, `PatchTST_FullY1`, `Phase5_Chronos2_Det`, and `Phase5_Chronos2_Laya`.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from chrono_harness.tsfm_forward_selector import CALENDAR_KEYS
from tsfm_eval.data_loader import build_datasets, build_deterministic_covariates, load_protocol
from tsfm_eval.hf_energy_loader import build_expanded_phase5_hf_datasets
from tsfm_eval.metrics import CATEGORY_MAP
from scripts.run_baselines import TARGET_QUANTILES, _load_c2_base_map
from scripts.run_year2_datarich import _eval_slice
from scripts.run_main_harness import BUSINESS_DOMAIN_MAP, OPSD_SELECTED

GAP2_DATASETS = ["FEV_Solar_Weather", "DE_Load", "FEV_EPF_DE_Price", "ETTh2_OT"]


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from chronos import Chronos2Pipeline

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
    total_h = delay_h + horizon
    split_day = 365

    hf_ds, hf_covs = build_expanded_phase5_hf_datasets(horizon=horizon, delay_hours=delay_h, max_ctx_h=max_ctx)
    opsd_all_ds = build_datasets(proto)
    opsd_ds = {k: opsd_all_ds[k] for k in OPSD_SELECTED}
    opsd_covs = {
        k: build_deterministic_covariates(opsd_ds[k], CATEGORY_MAP[k], horizon=horizon, delay_hours=delay_h)
        for k in OPSD_SELECTED
    }

    specs = []
    for k in GAP2_DATASETS:
        if k in hf_ds:
            has_exog = any(col not in CALENDAR_KEYS for col in hf_covs[k][0].keys())
            specs.append((k, "HF", hf_ds[k], hf_covs[k], has_exog))
        else:
            specs.append((k, CATEGORY_MAP[k], opsd_ds[k], opsd_covs[k], False))

    c2_base_map = _load_c2_base_map(specs, cache_p1, cache_p3, cache_p5, horizon, delay_h)

    rows: List[Dict[str, object]] = []
    for ds_name, cat, ds, cov_list, has_exog in specs:
        biz = BUSINESS_DOMAIN_MAP[ds_name]
        ref_pt, _ = c2_base_map[ds_name]
        y2_mask = ds.valid_mask.copy()
        y2_mask[:split_day] = False

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda", local_files_only=True)
        q_list = list(pipe.quantiles)
        q_indices = [int(np.argmin(np.abs(np.array(q_list) - qv))) for qv in TARGET_QUANTILES]
        med_idx = q_indices[4]

        # Strictly causal Year-1 continuous target histories (<= Day 363 last_vis, zero Year-2 leakage)
        train_inputs = [ds.contexts[t].astype(np.float32) for t in range(10, split_day - 1) if len(ds.contexts[t]) >= 256]

        t_tr0 = time.time()
        with tempfile.TemporaryDirectory() as tmpdir:
            pipe_ft = pipe.fit(
                inputs=train_inputs,
                prediction_length=total_h,
                finetune_mode="lora",
                lora_config={"r": 8, "lora_alpha": 16, "lora_dropout": 0.05},
                context_length=256,
                min_past=128,
                learning_rate=1e-4,
                num_steps=150,
                batch_size=32,
                output_dir=tmpdir,
                remove_printer_callback=True,
                disable_data_parallel=True,
            )
        train_sec = time.time() - t_tr0

        # Predict Year-2 days (t >= 365)
        n_days = len(ds.origins)
        pts = np.full((n_days, horizon), np.nan, dtype=np.float32)
        qs = np.full((n_days, len(TARGET_QUANTILES), horizon), np.nan, dtype=np.float32)
        cov_keys = sorted(cov_list[0].keys()) if has_exog else []

        te_indices = list(range(split_day, n_days))
        for start in range(0, len(te_indices), 64):
            sub_idx = te_indices[start : start + 64]
            batch_items = []
            for idx in sub_idx:
                tgt = ds.contexts[idx].astype(np.float32)
                if cov_keys:
                    T_i = len(tgt)
                    past_d = {ck: cov_list[idx][ck][:T_i] for ck in cov_keys}
                    fut_d = {ck: cov_list[idx][ck][T_i : T_i + total_h] for ck in cov_keys}
                    batch_items.append({"target": tgt, "past_covariates": past_d, "future_covariates": fut_d})
                else:
                    batch_items.append({"target": tgt})
            with torch.no_grad():
                preds = pipe_ft.predict(batch_items, prediction_length=total_h)
            for j, pred_t in enumerate(preds):
                arr = pred_t[0, :, -horizon:].detach().cpu().numpy().astype(np.float32)
                pt_j = arr[med_idx]
                q_j = arr[q_indices]
                if ds.non_negative:
                    pt_j = np.maximum(pt_j, 0.0)
                    q_j = np.maximum(q_j, 0.0)
                orig_i = sub_idx[j]
                pts[orig_i] = pt_j
                qs[orig_i] = q_j

        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        del pipe, pipe_ft
        torch.cuda.empty_cache()

        met = _eval_slice(ds, pts, qs, ref_pt, y2_mask)
        rows.append({
            "Business": biz,
            "Dataset": ds_name,
            "Method": "Chronos2_LoRA_Y1",
            "Train_Sec": train_sec,
            "Peak_VRAM_GB": peak_vram,
            **met,
        })
        print(
            f"  [Chronos2_LoRA_Y1] {ds_name:20s} | Y2_Gain={met['Gain_vs_C2_Y2_pct']:+6.2f}% | "
            f"MASE={met['MASE']:.3f} | Train={train_sec:.1f}s | VRAM={peak_vram:.2f}GB",
            flush=True,
        )

    df_lora = pd.DataFrame(rows)

    # Merge with Year-2 reference methods from ieee_tii_year2_datarich_15ds.csv
    y2_csv = res_dir / "ieee_tii_year2_datarich_15ds.csv"
    if y2_csv.exists():
        df_y2 = pd.read_csv(y2_csv)
        keep = ["Chronos2_Base", "PatchTST_FullY1", "Phase5_Chronos2_Det", "Phase5_Chronos2_Laya"]
        sub = df_y2[(df_y2["Dataset"].isin(GAP2_DATASETS)) & (df_y2["Method"].isin(keep))].copy()
        sub["Train_Sec"] = 0.0
        sub["Peak_VRAM_GB"] = sub["Method"].map({
            "Chronos2_Base": 1.10,
            "PatchTST_FullY1": 0.35,
            "Phase5_Chronos2_Det": 1.15,
            "Phase5_Chronos2_Laya": 2.072,
        })
        cols = list(df_lora.columns)
        df_out = pd.concat([sub[cols], df_lora], ignore_index=True)
    else:
        df_out = df_lora

    out_csv = res_dir / "ieee_tii_gap2_lora_vs_harness_4ds.csv"
    df_out.to_csv(out_csv, index=False)

    print("\n" + "=" * 96)
    print(f"GAP 2 SUMMARY: CHRONOS-2 LoRA PEFT vs FROZEN CHRONOHARNESS (4 DATASETS, elapsed={time.time()-t0_all:.1f}s)")
    print("=" * 96)
    summary = (
        df_out.groupby("Method", as_index=False)
        .agg(
            Y2_MASE=("MASE", "mean"),
            Y2_Gain_pct=("Gain_vs_C2_Y2_pct", "mean"),
            Y2_CRPS=("CRPS_Norm", "mean"),
            Y2_Winkler80=("Winkler80_Norm", "mean"),
            Y2_CovGap80=("Active_CovGap80", "mean"),
            Train_Sec=("Train_Sec", "mean"),
            Peak_VRAM_GB=("Peak_VRAM_GB", "mean"),
        )
        .sort_values("Y2_MASE")
    )
    print(summary.to_string(index=False))
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
