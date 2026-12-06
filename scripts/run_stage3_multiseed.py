"""5-Seed Stability Verification for Plane C v2 on Clean-22 Cached Traces.

Reuses the exact simulation pipeline from `sim_plane_c_laya_v2.py` on the cached
frozen 421M Laya representations (`results/traces_v2/laya_reprs/*.pt`) across
5 random seeds (42, 43, 44, 45, 46) for `Evolving_Laya_v2_Pure` and
`Evolving_Laya_v2_HedgeDet` on Clean-22 (22 distinct clean hourly benchmarks;
ETTm2_OT and Fault-3 excluded).

Saves per-seed per-dataset results to `results/ieee_tii_plane_c_multiseed_clean22.csv`.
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

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from chrono_harness.plane_c_laya_v2 import LayaContinualControllerV2, LayaDayRepr
from scripts.run_stage3_ablation import (
    _apply_hedge_post,
    _build_all_states_and_cands,
    _eval_pred,
    _load_trace,
    _simulate_dataset,
)


def main() -> None:
    t0 = time.time()
    exp_dir = Path(__file__).resolve().parent.parent
    traces_dir = exp_dir / "results" / "traces_v2"
    repr_cache_dir = traces_dir / "laya_reprs"
    seeds = [42, 43, 44, 45, 46]

    with open(traces_dir / "manifest.json", "r", encoding="utf-8") as f:
        manifest: List[Dict[str, Any]] = json.load(f)

    # Clean-22: exclude Fault-3 and duplicate-station ETTm2_OT
    clean22_meta = [m for m in manifest if (not m["is_fault"]) and (m["dataset"] != "ETTm2_OT")]
    print(f"Loaded Clean-22 manifest: {len(clean22_meta)} datasets", flush=True)

    ctrl = LayaContinualControllerV2(
        bottleneck_dim=32,
        lr=4e-3,
        k_update=7,
        grad_steps=10,
        kl_lambda=0.0,
        rlcd_weight=0.05,
        anchor_lambda=1e-4,
        seed=42,
    )
    ctrl.enable_blocks = True
    ctrl.enable_stratified_replay = True
    ctrl.enable_oos_gate = True
    ctrl.enable_whitening = False
    ctrl.enable_readiness_mask = True

    cached_ds: List[Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, List[bool], List[LayaDayRepr]]] = []
    for meta in clean22_meta:
        tr = _load_trace(traces_dir, meta)
        states, cands_all, exp_ready_all = _build_all_states_and_cands(tr, meta)
        rpath = repr_cache_dir / f"{meta['dataset']}.pt"
        blob = torch.load(rpath, map_location="cpu", weights_only=True)
        m_all, c_all, b_all = blob["m"], blob["c"], blob["b"]
        reprs = [LayaDayRepr(markers_h=m_all[i], cls_h=c_all[i], base_logits=b_all[i]) for i in range(len(states))]
        cached_ds.append((meta, tr, cands_all, exp_ready_all, reprs))
    print(f"Loaded cached 421M Laya representations in {time.time() - t0:.1f}s", flush=True)

    # Deterministic reference rows (Det & Frozen_Laya_v2) for paired Wilcoxon tests per seed
    det_gains: Dict[str, float] = {}
    frz_gains: Dict[str, float] = {}
    for meta, tr, cands_all, exp_ready_all, reprs in cached_ds:
        det_gains[meta["dataset"]] = _eval_pred(tr, tr["det_pred"])["Gain_pct"]
        res_f = _simulate_dataset(ctrl, tr, meta, cands_all, exp_ready_all, reprs, evolving=False, seed=42)
        frz_gains[meta["dataset"]] = _eval_pred(tr, res_f["pred"])["Gain_pct"]

    rows: List[Dict[str, Any]] = []
    for sd in seeds:
        ts = time.time()
        for meta, tr, cands_all, exp_ready_all, reprs in cached_ds:
            res = _simulate_dataset(ctrl, tr, meta, cands_all, exp_ready_all, reprs, evolving=True, seed=sd)
            met_p = _eval_pred(tr, res["pred"])
            rows.append({
                "Seed": sd,
                "Dataset": meta["dataset"],
                "Business": meta["business"],
                "Method": "Evolving_Laya_v2_Pure",
                "Gain_pct": met_p["Gain_pct"],
                "Cold60_pct": met_p["Cold60_pct"],
                "Mature_pct": met_p["Mature_pct"],
                "Year1_pct": met_p["Year1_pct"],
                "Year2_pct": met_p["Year2_pct"],
                "AccUpd": res["updates_acc"],
                "RejUpd": res["updates_rej"],
                "HedgeW": 1.0,
            })
            p_h, w_h = _apply_hedge_post(res["pred"], tr, meta, hedge_mode="det")
            met_h = _eval_pred(tr, p_h)
            rows.append({
                "Seed": sd,
                "Dataset": meta["dataset"],
                "Business": meta["business"],
                "Method": "Evolving_Laya_v2_HedgeDet",
                "Gain_pct": met_h["Gain_pct"],
                "Cold60_pct": met_h["Cold60_pct"],
                "Mature_pct": met_h["Mature_pct"],
                "Year1_pct": met_h["Year1_pct"],
                "Year2_pct": met_h["Year2_pct"],
                "AccUpd": res["updates_acc"],
                "RejUpd": res["updates_rej"],
                "HedgeW": w_h,
            })
        sub_sd = pd.DataFrame([r for r in rows if r["Seed"] == sd])
        for meth in ["Evolving_Laya_v2_Pure", "Evolving_Laya_v2_HedgeDet"]:
            sm = sub_sd[sub_sd["Method"] == meth].set_index("Dataset")
            g = sm["Gain_pct"]
            d_det = g - pd.Series(det_gains)
            d_frz = g - pd.Series(frz_gains)
            p_det = wilcoxon(d_det).pvalue
            p_frz = wilcoxon(d_frz).pvalue
            print(
                f"  Seed {sd} | {meth:25s} | Gain={g.mean():+.3f}% Cold60={sm['Cold60_pct'].mean():+.3f}% "
                f"Y2={sm['Year2_pct'].mean():+.3f}% | vs Det p={p_det:.2e} ({int((d_det>0).sum())}/22) "
                f"| vs Frz p={p_frz:.2e} ({int((d_frz>0).sum())}/22)",
                flush=True,
            )
        print(f"  [Seed {sd} done in {time.time() - ts:.1f}s]", flush=True)

    df = pd.DataFrame(rows)
    out_csv = exp_dir / "results" / "ieee_tii_plane_c_multiseed_clean22.csv"
    df.to_csv(out_csv, index=False)

    print("\n=== 5-SEED SUMMARY (CLEAN-22, seeds 42..46) ===", flush=True)
    seed_means = df.groupby(["Method", "Seed"])[["Gain_pct", "Cold60_pct", "Year2_pct"]].mean().reset_index()
    for meth in ["Evolving_Laya_v2_Pure", "Evolving_Laya_v2_HedgeDet"]:
        sm = seed_means[seed_means["Method"] == meth]
        print(
            f"{meth:25s}: "
            f"Gain={sm['Gain_pct'].mean():+.3f}% +/- {sm['Gain_pct'].std(ddof=1):.3f}% "
            f"(range [{sm['Gain_pct'].min():+.3f}%, {sm['Gain_pct'].max():+.3f}%]) | "
            f"Cold60={sm['Cold60_pct'].mean():+.3f}% +/- {sm['Cold60_pct'].std(ddof=1):.3f}% | "
            f"Y2={sm['Year2_pct'].mean():+.3f}% +/- {sm['Year2_pct'].std(ddof=1):.3f}%",
            flush=True,
        )
    print(f"Saved: {out_csv} (total {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
