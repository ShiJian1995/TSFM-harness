"""CPU-only verification script reproducing all primary paper tables and statistical tests from results/*.csv."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, p * (m - idx))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def print_table_ii(res_dir: Path) -> None:
    df = pd.read_csv(res_dir / "ieee_tii_master_26ds_19methods.csv")
    clean = df[(df["Business"] != "6_Fault_Ops") & (df["Dataset"] != "ETTm2_OT")].copy()
    piv = clean.pivot(index="Dataset", columns="Method", values="MASE")

    stat, p_fried = friedmanchisquare(*[piv[c].values for c in piv.columns])
    ranks = piv.rank(axis=1, ascending=True).mean(axis=0)

    laya_col = "Phase5_Chronos2_Laya"
    raw_p: dict[str, float] = {}
    wins: dict[str, str] = {}
    for m in piv.columns:
        if m == laya_col:
            continue
        diff = piv[laya_col].values - piv[m].values
        w_cnt = int(np.sum(diff < 0))
        wins[m] = f"{w_cnt}/{len(diff)}"
        try:
            _, p = wilcoxon(piv[laya_col].values, piv[m].values, alternative="two-sided")
            raw_p[m] = float(p)
        except ValueError:
            raw_p[m] = 1.0
    holm_p = holm_bonferroni(raw_p)

    summ = clean.groupby("Method", as_index=False).agg(
        MASE=("MASE", "mean"),
        Gain=("Gain_vs_Ref_pct", "mean"),
        Days1_60=("Cold60_Gain_pct", "mean"),
        Mature=("Mature_Gain_pct", "mean"),
        CRPS=("CRPS_Norm", "mean"),
        Winkler80=("Winkler80_Norm", "mean"),
        CovGap80=("Active_CovGap80", "mean"),
    )
    summ["AvgRank"] = summ["Method"].map(ranks)
    summ["LayaWins"] = summ["Method"].map(lambda m: "--" if m == laya_col else wins[m])
    summ["p_Holm"] = summ["Method"].map(lambda m: "--" if m == laya_col else f"{holm_p[m]:.2e}")
    summ = summ.sort_values(["MASE", "Gain"], ascending=[True, False]).reset_index(drop=True)
    summ.index = summ.index + 1

    print("=" * 108)
    print(f"TABLE II: 22 Distinct Clean Benchmarks x 22 Methods | Friedman chi2={stat:.2f}, p={p_fried:.2e}")
    print("=" * 108)
    print(summ[["Method", "MASE", "Gain", "Days1_60", "Mature", "CRPS", "Winkler80", "CovGap80", "LayaWins", "p_Holm"]].to_string(
        float_format=lambda x: f"{x:.3f}"
    ))


def print_table_iii(res_dir: Path) -> None:
    df = pd.read_csv(res_dir / "phase5_chronos2_26ds_eval.csv")
    clean = df[(df["Business"] != "6_Fault_Ops") & (df["Dataset"] != "ETTm2_OT")]
    fault = df[df["Business"] == "6_Fault_Ops"]

    print("\n" + "=" * 92)
    print("TABLE III (Part A): End-to-End Stage Ablation on 22 Distinct Clean Benchmarks")
    print("=" * 92)
    pa = clean.groupby("Method")[["MASE", "Gain_vs_Ref_pct", "CRPS_Norm", "Winkler80_Norm", "Active_CovGap80"]].mean()
    print(pa.sort_values("MASE").to_string(float_format=lambda x: f"{x:.3f}"))

    print("\n" + "=" * 92)
    print("TABLE III (Part B): Fault Sanitization Ablation on 3 Fault Stress Tests")
    print("=" * 92)
    pb = fault.groupby("Method")[["MASE", "Gain_vs_Ref_pct", "Cold60_Gain_pct", "Active_CovGap80"]].mean()
    print(pb.sort_values("MASE").to_string(float_format=lambda x: f"{x:.3f}"))


def print_additional_audits(res_dir: Path) -> None:
    # 5-seed stability
    p_ms = res_dir / "ieee_tii_plane_c_multiseed_clean22.csv"
    if p_ms.exists():
        ms = pd.read_csv(p_ms)
        print("\n" + "=" * 92)
        print("5-SEED STAGE-3 STABILITY AUDIT (Seeds 42-46, 22 Clean Benchmarks)")
        print("=" * 92)
        seed_means = ms.groupby(["Method", "Seed"], as_index=False)["Gain_pct"].mean()
        summary = seed_means.groupby("Method")["Gain_pct"].agg(["mean", "std", "min", "max"])
        print(summary.to_string(float_format=lambda x: f"{x:.4f}"))

    # Year-2 13-series crossover
    p_y2 = res_dir / "ieee_tii_year2_datarich_15ds.csv"
    if p_y2.exists():
        y2 = pd.read_csv(p_y2)
        y2_c = y2[(y2["Business"] != "6_Fault_Ops") & (y2["Dataset"] != "ETTm2_OT")]
        print("\n" + "=" * 92)
        print("YEAR-2 DATA-RICH CROSSOVER (13 Two-Year Clean Series)")
        print("=" * 92)
        keep = [
            "Phase5_Chronos2_Laya", "Phase5_Chronos2_Laya_Pure", "Phase5_Chronos2_Det",
            "Abl_wo_DirC_LayaRLCD", "Chronos2_Base", "DLinear_FullY1",
            "PatchTST_FullY1", "iTransformer_FullY1", "TiDE_FullY1",
        ]
        sub = y2_c[y2_c["Method"].isin(keep)].groupby("Method")[["MASE", "Gain_vs_C2_Y2_pct", "CRPS_Norm", "Active_CovGap80"]].mean()
        print(sub.sort_values("MASE").to_string(float_format=lambda x: f"{x:.3f}"))

    # 4 unseen non-energy benchmarks
    p_ho = res_dir / "ieee_tii_heldout_nonenergy_eval.csv"
    if p_ho.exists():
        ho = pd.read_csv(p_ho)
        print("\n" + "=" * 92)
        print("UNSEEN NON-ENERGY BENCHMARKS (4 FEV-Bench Series, Code-Free JSON Onboarding)")
        print("=" * 92)
        h_sum = ho.groupby("Method")[["MASE", "Gain_vs_Ref_pct", "Active_CovGap80"]].mean()
        print(h_sum.sort_values("MASE").to_string(float_format=lambda x: f"{x:.3f}"))


def main() -> None:
    res_dir = REPO_ROOT / "results"
    print_table_ii(res_dir)
    print_table_iii(res_dir)
    print_additional_audits(res_dir)


if __name__ == "__main__":
    main()
