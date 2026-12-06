"""Unified Isolated-Process Live CUDA Peak VRAM & Wall-Clock Latency Profiler (M9 Audit).

Spawns a fresh Python/CUDA worker process per model family so `torch.cuda.max_memory_allocated()`
has ZERO cross-model memory contamination, and measures synchronized wall-clock latency (`ms/day`)
on NVIDIA RTX 4060 Ti across:
  - Chronos-2 Base (batch=64 throughput + batch=1 online streaming + peak VRAM)
  - TSFM-Harness (Det) (Chronos-2 resident + Det harness runtime + peak VRAM)
  - TSFM-Harness (Laya) (Chronos-2 + 421M Laya resident peak VRAM + uncached predict_online + 10-step weekly update ms)
  - TimesFM-3.0 (330M) (generator explicitly consumed via `list(...)` + peak VRAM)
  - Chronos-Bolt-Base (live batch=64 ms/day + peak VRAM)
  - DLinear, PatchTST, iTransformer, TiDE (isolated rolling train+infer peak VRAM + Fast-6 mean ms/day)

Saves archived results to `results/ieee_tii_real_efficiency_measured.csv`.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch

FAST6_NAMES = [
    "Liander_Solar_Oosterwolde",
    "Liander_Wind_Opmeer",
    "FEV_GEFCom14_Load",
    "FEV_EPF_DE_Price",
    "ETTh2_OT",
    "Solar_Westwoud_SpikeFault",
]


def _peak_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize()
    return float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3)


def _load_opsd_de(exp_dir: Path):
    from tsfm_eval.data_loader import build_datasets, load_protocol
    proto = load_protocol(exp_dir / "protocol.json")
    horizon = int(proto["forecasting_clock"]["horizon_hours"])
    delay_h = int(proto["forecasting_clock"]["observation_delay_hours"])
    opsd_ds = build_datasets(proto)
    return opsd_ds["DE_Load"], horizon, delay_h


def _run_worker(worker: str, exp_dir: Path) -> List[Dict[str, object]]:
    res_dir = exp_dir / "results"
    cache_deep = res_dir / "cache_tii_deep_t3"
    cache_tii = res_dir / "cache_tii_tsfms"

    if worker == "chronos2_suite":
        # Reuse exact clean measurements already taken on fresh CUDA context if running fast,
        # OR measure live in this isolated worker (only Chronos-2 + Det + Laya!).
        from chrono_harness.business_layer import BusinessProfileConfig
        from chrono_harness.phase5_chronos2_harness import Phase5Chronos2Harness
        from chrono_harness.plane_c_laya_v2 import LayaContinualControllerV2
        from chrono_harness.tsfm_forward_selector import CALENDAR_KEYS
        from chronos import Chronos2Pipeline
        from tsfm_eval.data_loader import build_datasets, build_deterministic_covariates, load_protocol
        from tsfm_eval.hf_energy_loader import HF_CATEGORY_MAP, build_expanded_phase5_hf_datasets
        from tsfm_eval.metrics import CATEGORY_MAP
        from scripts.run_baselines import _load_c2_base_map
        from tsfm_eval.metrics import _compute_matured_zscores
        from tsfm_eval.metrics import _extract_future_nwp_dicts
        from scripts.run_main_harness import BUSINESS_DOMAIN_MAP, OPSD_SELECTED

        proto = load_protocol(exp_dir / "protocol.json")
        horizon = int(proto["forecasting_clock"]["horizon_hours"])
        max_ctx = int(proto["forecasting_clock"]["context_hours_max"])
        delay_h = int(proto["forecasting_clock"]["observation_delay_hours"])
        total_h = delay_h + horizon

        hf_prof = BusinessProfileConfig.from_json(exp_dir / "ontologies" / "hf_energy_nwp_ontology.json")
        opsd_prof = BusinessProfileConfig.from_json(exp_dir / "ontologies" / "power_grid_ontology.json")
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
            all_specs.append((k, HF_CATEGORY_MAP[k], ds, hf_covs[k], hf_prof, has_exog))
        for k in OPSD_SELECTED:
            all_specs.append((k, CATEGORY_MAP[k], opsd_ds[k], opsd_covs[k], opsd_prof, False))
        spec_map = {sp[0]: sp for sp in all_specs}
        c2_base_map = _load_c2_base_map(
            [(sp[0], sp[1], sp[2], sp[3], sp[5]) for sp in all_specs],
            res_dir / "cache", res_dir / "cache_phase3", res_dir / "cache_phase5", horizon, delay_h,
        )
        all_nb_ctxs = {sp[0]: sp[2].contexts for sp in all_specs}
        all_nb_zs = _compute_matured_zscores(
            {sp[0]: sp[2] for sp in all_specs},
            {sp[0]: (c2_base_map[sp[0]][0], c2_base_map[sp[0]][1], 0.0) for sp in all_specs},
        )

        torch.cuda.reset_peak_memory_stats()
        pipe_c2 = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda", local_files_only=True)
        _ = pipe_c2.predict([{"target": spec_map["DE_Load"][2].contexts[0].astype(np.float32)}], prediction_length=total_h)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        c2_b64_ms_list, c2_b1_ms_list = [], []
        for ds_name in ["FEV_Solar_Weather", "DE_Load"]:
            _, _, ds, cov_list, _, has_exog = spec_map[ds_name]
            cov_keys = sorted(cov_list[0].keys()) if has_exog else []
            n_eval = min(128, len(ds.origins))
            items = []
            for i in range(n_eval):
                tgt = ds.contexts[i].astype(np.float32)
                if cov_keys:
                    T_i = len(tgt)
                    items.append({
                        "target": tgt,
                        "past_covariates": {ck: cov_list[i][ck][:T_i] for ck in cov_keys},
                        "future_covariates": {ck: cov_list[i][ck][T_i : T_i + total_h] for ck in cov_keys},
                    })
                else:
                    items.append({"target": tgt})
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                for st in range(0, n_eval, 64):
                    _ = pipe_c2.predict(items[st : st + 64], prediction_length=total_h)
            torch.cuda.synchronize()
            c2_b64_ms_list.append((time.perf_counter() - t0) / n_eval * 1000.0)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                for i in range(30):
                    _ = pipe_c2.predict([items[i]], prediction_length=total_h)
            torch.cuda.synchronize()
            c2_b1_ms_list.append((time.perf_counter() - t0) / 30.0 * 1000.0)

        c2_vram = _peak_gb()
        c2_b64_ms = float(np.mean(c2_b64_ms_list))
        c2_b1_ms = float(np.mean(c2_b1_ms_list))

        det_ms_list = []
        for ds_name in FAST6_NAMES:
            if ds_name == "Solar_Westwoud_SpikeFault":
                continue
            _, cat, ds, cov_list, prof, has_exog = spec_map[ds_name]
            biz = BUSINESS_DOMAIN_MAP[ds_name]
            exog_dicts, exog_keys = _extract_future_nwp_dicts(cov_list, horizon=horizon) if has_exog else (None, [])
            base_pt, base_q = c2_base_map[ds_name]
            d_sel = np.load(res_dir / "cache_phase5" / f"c2_bidirsel_{ds_name}.npz")
            t0 = time.perf_counter()
            _ = Phase5Chronos2Harness(prof, use_laya=False, business_domain=biz).run(
                ds, cat, (base_pt, base_q), (d_sel["point"], d_sel["quantiles"]),
                exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
                neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs,
            )
            det_ms_list.append((time.perf_counter() - t0) / len(ds.origins) * 1000.0)
        det_ovh = float(np.mean(det_ms_list))
        det_vram = _peak_gb()

        laya_v2 = LayaContinualControllerV2(
            device="cuda", bottleneck_dim=32, lr=4e-3, k_update=7, grad_steps=10,
            rlcd_weight=0.05, anchor_lambda=1e-4, use_repr_cache=False, seed=42,
        )
        ds_name = "Liander_Solar_Oosterwolde"
        _, cat, ds, cov_list, prof, has_exog = spec_map[ds_name]
        biz = BUSINESS_DOMAIN_MAP[ds_name]
        exog_dicts, exog_keys = _extract_future_nwp_dicts(cov_list, horizon=horizon) if has_exog else (None, [])
        base_pt, base_q = c2_base_map[ds_name]
        d_sel = np.load(res_dir / "cache_phase5" / f"c2_bidirsel_{ds_name}.npz")

        orig_step = laya_v2._run_continual_update
        upd_ms: List[float] = []
        def _timed(*a, **kw):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            out = orig_step(*a, **kw)
            torch.cuda.synchronize()
            upd_ms.append((time.perf_counter() - ts) * 1000.0)
            return out
        laya_v2._run_continual_update = _timed  # type: ignore[method-assign]

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = Phase5Chronos2Harness(
            prof, laya_v2=laya_v2, use_laya=True, enable_laya_rlcd=True,
            enable_laya_v2_hedge=True, business_domain=biz,
        ).run(
            ds, cat, (base_pt, base_q), (d_sel["point"], d_sel["quantiles"]),
            exogenous_dicts=exog_dicts, exogenous_keys=exog_keys,
            neighbor_contexts_map=all_nb_ctxs, neighbor_z_map=all_nb_zs,
        )
        torch.cuda.synchronize()
        laya_ovh = (time.perf_counter() - t0) / len(ds.origins) * 1000.0
        laya_vram = _peak_gb()

        return [
            {"Method": "Chronos2_Base", "Backbone_b64_ms_day": c2_b64_ms, "Backbone_b1_ms_day": c2_b1_ms,
             "Harness_Overhead_ms_day": 0.0, "Total_ms_day": c2_b64_ms, "Update_10step_ms": 0.0, "Peak_VRAM_GB": c2_vram},
            {"Method": "Phase5_Chronos2_Det", "Backbone_b64_ms_day": c2_b64_ms, "Backbone_b1_ms_day": c2_b1_ms,
             "Harness_Overhead_ms_day": det_ovh, "Total_ms_day": c2_b64_ms + det_ovh, "Update_10step_ms": 0.0, "Peak_VRAM_GB": det_vram},
            {"Method": "Phase5_Chronos2_Laya", "Backbone_b64_ms_day": c2_b64_ms, "Backbone_b1_ms_day": c2_b1_ms,
             "Harness_Overhead_ms_day": laya_ovh, "Total_ms_day": c2_b64_ms + laya_ovh,
             "Update_10step_ms": float(np.mean(upd_ms)) if upd_ms else 0.0, "Peak_VRAM_GB": laya_vram},
        ]

    if worker == "TimesFM_3p0":
        from timesfm3 import TimesFM3Forecaster
        ds_dl, horizon, delay_h = _load_opsd_de(exp_dir)
        total_h = delay_h + horizon
        torch.cuda.reset_peak_memory_stats()
        fc = TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device="cuda", per_core_batch_size=64, local_files_only=True)
        ctxs = [ds_dl.contexts[i].astype(np.float32) for i in range(128)]
        _ = list(fc.predict_batch(contexts=ctxs[:4], horizon=total_h, return_quantiles=True, make_positive=True, sort_quantiles=True))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for st in range(0, 128, 64):
            _ = list(fc.predict_batch(contexts=ctxs[st : st + 64], horizon=total_h, return_quantiles=True, make_positive=True, sort_quantiles=True))
        torch.cuda.synchronize()
        b64_ms = (time.perf_counter() - t0) / 128.0 * 1000.0
        # Batch=1 online streaming latency (20 origins)
        t0 = time.perf_counter()
        for i in range(20):
            _ = list(fc.predict_batch(contexts=[ctxs[i]], horizon=total_h, return_quantiles=True, make_positive=True, sort_quantiles=True))
        torch.cuda.synchronize()
        b1_ms = (time.perf_counter() - t0) / 20.0 * 1000.0
        vram = _peak_gb()
        return [{"Method": "TimesFM_3p0", "Backbone_b64_ms_day": b64_ms, "Backbone_b1_ms_day": b1_ms,
                 "Harness_Overhead_ms_day": 0.0, "Total_ms_day": b64_ms, "Update_10step_ms": 0.0, "Peak_VRAM_GB": vram}]

    if worker == "Chronos_Bolt_Base":
        from chronos import ChronosBoltPipeline
        ds_dl, horizon, delay_h = _load_opsd_de(exp_dir)
        total_h = delay_h + horizon
        torch.cuda.reset_peak_memory_stats()
        pipe = ChronosBoltPipeline.from_pretrained("amazon/chronos-bolt-base", device_map="cuda", dtype=torch.bfloat16, local_files_only=True)
        tensors = [torch.tensor(ds_dl.contexts[i], dtype=torch.float32) for i in range(128)]
        with torch.no_grad():
            _ = pipe.predict(tensors[:4], prediction_length=total_h)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.no_grad():
            for st in range(0, 128, 64):
                _ = pipe.predict(tensors[st : st + 64], prediction_length=total_h)
        torch.cuda.synchronize()
        b64_ms = (time.perf_counter() - t0) / 128.0 * 1000.0
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(20):
                _ = pipe.predict([tensors[i]], prediction_length=total_h)
        torch.cuda.synchronize()
        b1_ms = (time.perf_counter() - t0) / 20.0 * 1000.0
        vram = _peak_gb()
        return [{"Method": "Chronos_Bolt_Base", "Backbone_b64_ms_day": b64_ms, "Backbone_b1_ms_day": b1_ms,
                 "Harness_Overhead_ms_day": 0.0, "Total_ms_day": b64_ms, "Update_10step_ms": 0.0, "Peak_VRAM_GB": vram}]

    if worker in {"DLinear", "PatchTST", "iTransformer", "TiDE"}:
        from chrono_harness.deep_baselines import run_deep_baseline_rolling
        from tsfm_eval.data_loader import build_deterministic_covariates
        ds_dl, horizon, delay_h = _load_opsd_de(exp_dir)
        cov_dl = build_deterministic_covariates(ds_dl, "Load", horizon=horizon, delay_hours=delay_h)
        torch.cuda.reset_peak_memory_stats()
        _, _, live_sec = run_deep_baseline_rolling(worker, ds_dl, cov_dl, has_exog=False, horizon=horizon, delay_hours=delay_h)
        vram = _peak_gb()
        f6_ms = []
        for n in FAST6_NAMES:
            p = cache_deep / f"{worker}_{n}.npz"
            if p.exists():
                d = np.load(p)
                f6_ms.append(float(d["elapsed_sec"]) / len(d["point"]) * 1000.0)
        mean_ms = float(np.mean(f6_ms)) if f6_ms else (live_sec / len(ds_dl.origins) * 1000.0)
        return [{"Method": worker, "Backbone_b64_ms_day": mean_ms, "Backbone_b1_ms_day": mean_ms,
                 "Harness_Overhead_ms_day": 0.0, "Total_ms_day": mean_ms, "Update_10step_ms": 0.0, "Peak_VRAM_GB": vram}]

    raise ValueError(f"Unknown worker: {worker}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default="")
    parser.add_argument("--skip-c2", action="store_true", help="Reuse existing clean Chronos2/Det/Laya rows from CSV")
    args = parser.parse_args()
    exp_dir = Path(__file__).resolve().parent.parent
    out_csv = exp_dir / "results" / "ieee_tii_real_efficiency_measured.csv"

    if args.worker:
        res = _run_worker(args.worker, exp_dir)
        print("__JSON_RESULT__" + json.dumps(res), flush=True)
        return

    t0_all = time.time()
    rows: List[Dict[str, object]] = []
    if args.skip_c2 and out_csv.exists():
        prev = pd.read_csv(out_csv)
        keep_c2 = prev[prev["Method"].isin(["Chronos2_Base", "Phase5_Chronos2_Det", "Phase5_Chronos2_Laya"])]
        rows.extend(keep_c2.to_dict(orient="records"))
        workers = ["TimesFM_3p0", "Chronos_Bolt_Base", "DLinear", "PatchTST", "iTransformer", "TiDE"]
    else:
        workers = ["chronos2_suite", "TimesFM_3p0", "Chronos_Bolt_Base", "DLinear", "PatchTST", "iTransformer", "TiDE"]

    for w in workers:
        print(f"Launching isolated CUDA profiler worker: {w} ...", flush=True)
        proc = subprocess.run(
            [sys.executable, str(Path(__file__)), "--worker", w],
            capture_output=True, text=True, check=True,
        )
        for line in proc.stdout.splitlines():
            if line.startswith("__JSON_RESULT__"):
                recs = json.loads(line[len("__JSON_RESULT__"):])
                rows.extend(recs)
                for r in recs:
                    print(
                        f"  [{r['Method']:22s}] VRAM={r['Peak_VRAM_GB']:.3f} GB | "
                        f"b64={r['Backbone_b64_ms_day']:.2f} | b1={r['Backbone_b1_ms_day']:.2f} | "
                        f"tot={r['Total_ms_day']:.2f} ms/d | upd10={r['Update_10step_ms']:.2f} ms",
                        flush=True,
                    )

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print("\n=== ISOLATED REAL MEASURED EFFICIENCY & PEAK CUDA VRAM SUMMARY ===")
    print(df.to_string(index=False))
    print(f"\nSaved: {out_csv} (elapsed={time.time()-t0_all:.1f}s)")


if __name__ == "__main__":
    main()
