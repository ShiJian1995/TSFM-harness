"""Build strictly control-variable 6-Business-Domain unified benchmark CSV & publication figures.

Organizes all 19 engineering-realistic public benchmarks purely by Business Domain
(removing any artificial 'With NWP vs Without NWP' experimental split):
  1. Solar Power Forecasting (4 datasets: Liander x3 + FEV_Solar_Weather; standard NWP + calendar)
  2. Wind Power Forecasting (3 datasets: Liander x3; standard NWP + calendar)
  3a. Distribution / Weather-Driven Load (4 datasets: Liander Feeder x3 + FEV_GEFCom14_Load; standard NWP + calendar)
  3b. National / Regional Grid Load (5 datasets: OPSD DE/ES/FR/NL/SE; standard grid telemetry + calendar)
  4. Electricity Spot Price Forecasting (1 dataset: FEV_EPF_DE_Price; exogenous Load+RES forecasts + calendar)
  5. Industrial Equipment Monitoring (1 dataset: ETTm2_OT; equipment telemetry + calendar)
  6. Operational Fault & Drift Governance (1 dataset: DE_Load_DriftFault; reports both single-series w/o Topology & Full)

Aligns all control-variable baselines from cached predictions (zero GPU wait):
- Adds EqualBlend, BestSingle, Chronos2_Cal, TimesFM30_Cal on OPSD business datasets.
- Runs ChronoHarness_Phase4_wo_Topology (strict single-series) on DE_Load_DriftFault.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from chrono_harness.fook_ontology import DomainOntologyConfig
from chrono_harness.phase4_hybrid import run_phase4_hybrid_loop
from tsfm_eval.data_loader import build_datasets, load_protocol
from tsfm_eval.metrics import CATEGORY_MAP
from tsfm_eval.metrics import _eval_metrics
from tsfm_eval.tsfm_runner import (
    run_chronos2_all,
    run_chronos_bolt_all,
    run_covariate_tsfms_all,
    run_l1_cleaned_reinference,
    run_sundial_all,
    run_timesfm25_all,
    run_timesfm30_all,
)


BUSINESS_MAP: Dict[str, str] = {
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
    "ETTm2_OT": "5_Equipment",
    "DE_Load_DriftFault": "6_Fault_Ops",
}

OPSD_KEEP: List[str] = [
    "DE_Load", "ES_Load", "FR_Load", "NL_Load", "SE_Load", "ETTm2_OT", "DE_Load_DriftFault"
]


def main() -> None:
    exp_dir = Path(__file__).resolve().parent.parent
    res_dir = exp_dir / "results"
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    cache_p1 = res_dir / "cache"
    cache_p2 = res_dir / "cache_phase2"
    cache_p3 = res_dir / "cache_phase3"

    proto = load_protocol(exp_dir / "protocol.json")
    horizon = int(proto["forecasting_clock"]["horizon_hours"])
    max_ctx = int(proto["forecasting_clock"]["context_hours_max"])
    delay_h = int(proto["forecasting_clock"]["observation_delay_hours"])

    # 1. Load existing verified Phase 4 CSVs
    df_hf_det = pd.read_csv(res_dir / "phase4_det_hf_nwp_eval.csv")
    df_hf_laya = pd.read_csv(res_dir / "phase4_laya_hf_nwp_eval.csv")
    df_opsd = pd.read_csv(res_dir / "phase4_opsd_eval.csv")

    # Standardize method names across business domains (no '_NWP' suffix splitting!)
    rename_map = {
        "Chronos2_NWP": "Chronos2",
        "TimesFM30_NWP": "TimesFM30",
        "EqualBlend_NWP": "EqualBlend",
        "BestSingleNWP": "BestSingle",
        "Standalone_GBDT_NWP": "Standalone_GBDT",
    }
    df_hf = pd.concat([df_hf_det, df_hf_laya], ignore_index=True)
    df_hf["Method"] = df_hf["Method"].replace(rename_map)

    df_opsd_keep = df_opsd[df_opsd["Dataset"].isin(OPSD_KEEP)].copy()

    # 2. Compute aligned control-variable baselines on the 7 OPSD business datasets from cache (zero GPU wait)
    opsd_ds = build_datasets(proto)
    opsd_ont = DomainOntologyConfig.from_json(exp_dir / "ontologies" / "power_grid_ontology.json")

    c2_opsd = run_chronos2_all(opsd_ds, cache_dir=cache_p1, batch_size=64, horizon=horizon, delay_hours=delay_h)
    t25_opsd = run_timesfm25_all(opsd_ds, cache_dir=cache_p1, batch_size=64, horizon=horizon, max_context=max_ctx, delay_hours=delay_h)
    t30_opsd = run_timesfm30_all(opsd_ds, cache_dir=cache_p1, batch_size=64, horizon=horizon, delay_hours=delay_h)
    c2_opsd_cal, t30_opsd_cal = run_covariate_tsfms_all(
        opsd_ds, CATEGORY_MAP, cache_p2, protocol=proto, include_past_only=False, horizon=horizon, delay_hours=delay_h
    )
    bolt_opsd = run_chronos_bolt_all(opsd_ds, cache_dir=cache_p3, batch_size=64, horizon=horizon, delay_hours=delay_h)
    sund_opsd = run_sundial_all(opsd_ds, cache_dir=cache_p3, batch_size=32, horizon=horizon, delay_hours=delay_h)
    l1_opsd = run_l1_cleaned_reinference(opsd_ds, CATEGORY_MAP, cache_p2, horizon=horizon, delay_hours=delay_h)

    extra_rows: List[Dict[str, object]] = []
    for ds_name in OPSD_KEEP:
        ds = opsd_ds[ds_name]
        cat = CATEGORY_MAP[ds_name]
        ref_pt, ref_q, _ = c2_opsd[ds_name]
        t30_pt, t30_q, _ = t30_opsd[ds_name]
        c2c_pt, c2c_q, _ = c2_opsd_cal[ds_name]
        t30c_pt, t30c_q, _ = t30_opsd_cal[ds_name]

        eq_pt = 0.5 * (ref_pt + t30_pt)
        eq_q = 0.5 * (ref_q + t30_q)
        eqc_pt = 0.5 * (c2c_pt + t30c_pt)
        eqc_q = 0.5 * (c2c_q + t30c_q)

        vm = ds.valid_mask
        # BestSingle among Chronos2, TimesFM30, Chronos2_Cal, TimesFM30_Cal (strictest oracle!)
        cands_single = [
            (ref_pt, ref_q),
            (t30_pt, t30_q),
            (c2c_pt, c2c_q),
            (t30c_pt, t30c_q),
        ]
        best_pt, best_q = min(cands_single, key=lambda pq: float(np.mean(np.abs(ds.targets[vm] - pq[0][vm]))))

        for m_name, pt, q in [
            ("Chronos2_Cal", c2c_pt, c2c_q),
            ("TimesFM30_Cal", t30c_pt, t30c_q),
            ("EqualBlend", eq_pt, eq_q),
            ("EqualBlend_Cal", eqc_pt, eqc_q),
            ("BestSingle", best_pt, best_q),
        ]:
            met = _eval_metrics(ds, pt, q, ref_pt)
            extra_rows.append({
                "Dataset": ds_name,
                "Category": cat,
                "Method": m_name,
                **met,
                "Exp_MeanAlpha": np.nan,
                "Mem_Hits": 0,
                "Laya_Updates": 0,
            })

    # 3. Control-variable single-series ablation on DE_Load_DriftFault (w/o Spatial Topology!)
    ds_df = opsd_ds["DE_Load_DriftFault"]
    ref_pt_df, ref_q_df, _ = c2_opsd["DE_Load_DriftFault"]
    bb_df = {
        "Chronos2": (ref_pt_df, ref_q_df),
        "TimesFM30": (t30_opsd["DE_Load_DriftFault"][0], t30_opsd["DE_Load_DriftFault"][1]),
        "TimesFM25": (t25_opsd["DE_Load_DriftFault"][0], t25_opsd["DE_Load_DriftFault"][1]),
        "ChronosBolt": (bolt_opsd["DE_Load_DriftFault"][0], bolt_opsd["DE_Load_DriftFault"][1]),
        "Sundial128M": (sund_opsd["DE_Load_DriftFault"][0], sund_opsd["DE_Load_DriftFault"][1]),
    }
    clean_df = {
        "Chronos2": l1_opsd["DE_Load_DriftFault"]["chronos2"],
        "TimesFM30": l1_opsd["DE_Load_DriftFault"]["timesfm30"],
    }
    # Pass neighbor_contexts_map=None & neighbor_z_map=None -> strictly single-series!
    res_wo_topo = run_phase4_hybrid_loop(
        ds_df, "StressTest", bb_df, opsd_ont,
        neighbor_contexts_map=None, neighbor_z_map=None, clean_preds_map=clean_df,
    )
    met_wo_topo = _eval_metrics(ds_df, res_wo_topo["pred_pt"], res_wo_topo["pred_q"], ref_pt_df)
    extra_rows.append({
        "Dataset": "DE_Load_DriftFault",
        "Category": "StressTest",
        "Method": "Phase4_SingleSeries_wo_Topo",
        **met_wo_topo,
        "Exp_MeanAlpha": res_wo_topo["expert_mean_alpha"],
        "Mem_Hits": res_wo_topo["memory_hits"],
        "Laya_Updates": 0,
    })

    df_unified = pd.concat([df_hf, df_opsd_keep, pd.DataFrame(extra_rows)], ignore_index=True)
    df_unified["Business"] = df_unified["Dataset"].map(BUSINESS_MAP)
    df_unified.to_csv(res_dir / "phase4_business_domain_unified.csv", index=False)

    # 4. Print clean 6-Business-Domain Control-Variable Table
    main_methods = [
        "Chronos2", "TimesFM30", "EqualBlend", "BestSingle",
        "Standalone_GBDT", "ChronoHarness_Phase4", "ChronoHarness_Phase4_Laya"
    ]
    sub = df_unified[df_unified["Method"].isin(main_methods)].copy()
    piv = sub.pivot_table(index="Business", columns="Method", values="Gain_vs_Ref_pct", aggfunc="mean")[main_methods]
    cnt = sub[sub["Method"] == "ChronoHarness_Phase4"].groupby("Business")["Dataset"].nunique()
    piv.insert(0, "N_ds", cnt)

    print("\n" + "=" * 110)
    print("UNIFIED 6-BUSINESS-DOMAIN BENCHMARK (19 PUBLIC DATASETS — STRICT CONTROL-VARIABLE COMPARISON)")
    print("=" * 110)
    print(piv.to_string(float_format=lambda x: f"{x:+.2f}%" if isinstance(x, float) else str(x)))

    print("\n--- OVERALL 19 BUSINESS DATASETS SUMMARY ---")
    ov = sub.groupby("Method")[["MASE", "Gain_vs_Ref_pct", "CRPS_Norm", "Active_CovGap80"]].mean().loc[main_methods]
    print(ov.to_string(float_format=lambda x: f"{x:.3f}"))

    # Paired Wilcoxon across all 19 business datasets
    def _pair_stats(m_a: str, m_b: str) -> None:
        a = sub[sub["Method"] == m_a].set_index("Dataset")["Gain_vs_Ref_pct"]
        b = sub[sub["Method"] == m_b].set_index("Dataset")["Gain_vs_Ref_pct"]
        diff = (a - b).dropna().to_numpy()
        _, pval = wilcoxon(diff)
        print(f"  [19-ds Stats] {m_a} vs {m_b}: diff={np.mean(diff):+.3f}% (wins={int(np.sum(diff > 0))}/{len(diff)}, Wilcoxon p={pval:.5f})")

    print("")
    _pair_stats("ChronoHarness_Phase4_Laya", "EqualBlend")
    _pair_stats("ChronoHarness_Phase4_Laya", "BestSingle")
    _pair_stats("ChronoHarness_Phase4_Laya", "Standalone_GBDT")

    print("\n--- OPSD CALENDAR CONTROL-VARIABLE CHECK (3b_Grid_Load & 5_Equipment) ---")
    cal_sub = df_unified[
        df_unified["Business"].isin(["3b_Grid_Load", "5_Equipment"])
        & df_unified["Method"].isin(["Chronos2", "Chronos2_Cal", "TimesFM30", "TimesFM30_Cal", "EqualBlend", "EqualBlend_Cal", "ChronoHarness_Phase4", "ChronoHarness_Phase4_Laya"])
    ]
    print(cal_sub.pivot_table(index="Business", columns="Method", values="Gain_vs_Ref_pct", aggfunc="mean").to_string(float_format=lambda x: f"{x:+.2f}%"))

    print("\n--- FAULT OPS TOPOLOGY CONTROL-VARIABLE CHECK (DE_Load_DriftFault) ---")
    flt_sub = df_unified[
        (df_unified["Dataset"] == "DE_Load_DriftFault")
        & df_unified["Method"].isin(["Chronos2", "TimesFM30", "TimesFM30_Cal", "EqualBlend", "Phase4_SingleSeries_wo_Topo", "ChronoHarness_Phase4", "ChronoHarness_Phase4_Laya"])
    ][["Method", "Gain_vs_Ref_pct", "MAE", "Active_CovGap80"]]
    print(flt_sub.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # 5. Generate Publication Figure 8 (6-Business-Domain Control-Variable Benchmark)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1.45, 1.0]})

    biz_order = ["1_Solar_Power", "2_Wind_Power", "3a_Dist_Load", "3b_Grid_Load", "4_Spot_Price", "5_Equipment", "6_Fault_Ops"]
    biz_labels = ["Solar\n(n=4)", "Wind\n(n=3)", "Dist Load\n(n=4)", "Grid Load\n(n=5)", "Spot Price\n(n=1)", "Equipment\n(n=1)", "Fault Ops\n(n=1)"]
    x = np.arange(len(biz_order))
    w = 0.25

    v_bs = np.array([float(piv.loc[b, "BestSingle"]) for b in biz_order])
    v_eq = np.array([float(piv.loc[b, "EqualBlend"]) for b in biz_order])
    v_p4 = np.array([float(piv.loc[b, "ChronoHarness_Phase4_Laya"]) for b in biz_order])

    ax = axes[0]
    ax.bar(x - w, v_bs, width=w, label="BestSingle (Oracle)", color="#94a3b8")
    ax.bar(x, v_eq, width=w, label="EqualBlend (Same-Input Multi-TSFM)", color="#3b82f6")
    ax.bar(x + w, v_p4, width=w, label="ChronoHarness Phase 4 (Laya 421M)", color="#0f766e")
    ax.axhline(0.0, color="#334155", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(biz_labels, fontsize=9)
    ax.set_ylabel("Mean MAE Gain vs Chronos-2 [%]")
    ax.set_title("(a) Control-Variable Benchmark by Business Domain (19 Public Datasets)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Overall 19-Dataset Mean MASE & CRPS_Norm
    ax2 = axes[1]
    m_specs = [
        ("Chronos2", "Chronos-2"),
        ("TimesFM30", "TimesFM-3.0"),
        ("BestSingle", "BestSingle\n(Oracle)"),
        ("EqualBlend", "EqualBlend"),
        ("ChronoHarness_Phase4", "Phase 4\n(Det)"),
        ("ChronoHarness_Phase4_Laya", "Phase 4\n(Laya 421M)"),
    ]
    mases = [float(ov.loc[m, "MASE"]) for m, _ in m_specs]
    crpss = [float(ov.loc[m, "CRPS_Norm"]) for m, _ in m_specs]
    lbls = [l for _, l in m_specs]
    xb = np.arange(len(m_specs))
    cols = ["#cbd5e1", "#94a3b8", "#64748b", "#3b82f6", "#0d9488", "#0f766e"]
    bars = ax2.bar(xb, mases, width=0.55, color=cols, edgecolor="#1e293b", linewidth=0.6)
    for bar, val in zip(bars, mases):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0.88, 1.035)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(lbls, fontsize=8.5)
    ax2.set_ylabel("Mean MASE Across 19 Datasets (Lower is Better)")
    ax2.set_title("(b) Overall 19-Dataset Accuracy & Probabilistic CRPS")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.text(
        0.5, 0.92,
        f"CRPS_Norm: C2={crpss[0]:.3f} -> EqBlend={crpss[3]:.3f} -> Phase4_Laya={crpss[5]:.3f}",
        transform=ax2.transAxes, ha="center", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0fdfa", edgecolor="#0f766e", alpha=0.9),
    )

    fig.tight_layout()
    out8 = fig_dir / "fig8_phase4_business_benchmark.png"
    fig.savefig(out8, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved unified CSV: {res_dir / 'phase4_business_domain_unified.csv'}")
    print(f"Saved figure: {out8}")


if __name__ == "__main__":
    main()
