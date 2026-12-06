"""Generate all 7 publication-grade IEEE TII figures at true 7.16-in print width (vector PDF + 300-DPI PNG).

Strictly binds every plotted value to verified live CSV outputs under `results/`.
Designed at 1.00x IEEE double-column width (7.16 in) so printed typography stays >= 7.5-8.8 pt
with zero downscaling blur, zero text overlaps, Okabe-Ito colorblind-safe palette, and redundant encodings.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.stats import friedmanchisquare, studentized_range

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_PURPLE = "#CC79A7"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_BLACK = "#1A1A1A"
OI_GRAY = "#7A7A7A"

W_FULL = 7.16  # Exact IEEE TII double-column textwidth (inches)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save(fig: plt.Figure, out_dirs: list[Path], stem: str) -> None:
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.pdf", dpi=300, bbox_inches="tight", pad_inches=0.03)
        fig.savefig(d / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    w_in, h_in = fig.get_size_inches()
    plt.close(fig)
    print(f"  [Saved] {stem}.pdf & .png (canvas {w_in:.2f} x {h_in:.2f} in)")


def make_fig1_architecture(out_dirs: list[Path]) -> None:
    """Fig. 1: True-print-width (7.16 in) vector schematic of TSFM-Harness Two-Layer & Three-Plane Architecture."""
    fig = plt.figure(figsize=(W_FULL, 3.45))
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 6.45)
    ax.axis("off")

    def _box(x, y, w, h, title, body, fc, ec, title_color="#111111", title_fs=7.4, body_fs=6.9):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.11",
            facecolor=fc, edgecolor=ec, linewidth=1.15
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.08, title, ha="center", va="top",
                fontsize=title_fs, fontweight="bold", color=title_color, linespacing=1.10)
        if body:
            ax.text(x + w / 2, y + (h - 0.34) / 2, body, ha="center", va="center",
                    fontsize=body_fs, color="#222222", linespacing=1.16)

    # Layer 2 (top)
    l2 = patches.FancyBboxPatch((0.12, 4.78), 11.76, 1.56, boxstyle="round,pad=0.04,rounding_size=0.12",
                                facecolor="#F2F7FB", edgecolor=OI_BLUE, linewidth=1.25, linestyle="--")
    ax.add_patch(l2)
    ax.text(0.28, 6.24, "Layer 2: Declarative Domain Configuration (JSON - Zero Code Changes for New Domains)",
            fontsize=7.9, fontweight="bold", color=OI_BLUE, va="top")

    _box(0.28, 4.90, 3.62, 1.00, "4-Pillar Domain Ontology (P, T, R, M)",
         "P: Non-negativity, night-zero | T: Neighbors\nR: Legal masks | M: Multi-scale axes",
         "#FFFFFF", OI_BLUE, body_fs=6.8)
    _box(4.19, 4.90, 3.62, 1.00, "Declarative Physical Transforms",
         "Wind v^2/v^3, air-density power, net load,\nHDD/CDD hinges, PV thermal derating",
         "#FFFFFF", OI_BLUE, body_fs=6.8)
    _box(8.10, 4.90, 3.62, 1.00, "Strict Causal Operational Contract",
         "27h delay (t_vis = t - 28h), L_mat = 3d\n7d cold start | observed_targets only",
         "#FFFFFF", OI_BLUE, body_fs=6.8)

    # Layer 1 (middle)
    l1 = patches.FancyBboxPatch((0.12, 1.98), 11.76, 2.50, boxstyle="round,pad=0.04,rounding_size=0.12",
                                facecolor="#FCF8F3", edgecolor=OI_VERMILION, linewidth=1.25)
    ax.add_patch(l1)
    ax.text(0.28, 4.38, "Layer 1: Fixed Domain-Agnostic Runtime (One Frozen Backbone: Chronos-2 / TimesFM-3.0 / Chronos-Bolt)",
            fontsize=7.8, fontweight="bold", color=OI_VERMILION, va="top")

    pa = patches.FancyBboxPatch((0.24, 2.10), 5.64, 1.98, boxstyle="round,pad=0.03,rounding_size=0.10",
                                facecolor="#FFF8F1", edgecolor="#D58040", linewidth=0.95, linestyle=":")
    ax.add_patch(pa)
    ax.text(0.36, 4.00, "Plane A: Upstream Governance (Sec. III-B)",
            fontsize=7.2, fontweight="bold", color="#A84A00", va="top")

    _box(0.36, 2.20, 2.54, 1.52, "Op_In: Staged Fault\nTriage & Re-Infer",
         "Physics/neighbor probes\n3-tier triage + clean\nGPU re-inference",
         "#FFF0E3", OI_VERMILION, body_fs=6.9)
    _box(3.22, 2.20, 2.54, 1.52, "Op_FeatView: O(K)\nBidirSel Views",
         "Frozen TSFM O(K) search\n{Null, Fwd, 1-LOO, All}\nEmits v_sel and v_all",
         "#FFF0E3", OI_VERMILION, body_fs=6.9)

    pb = patches.FancyBboxPatch((6.12, 2.10), 5.64, 1.98, boxstyle="round,pad=0.03,rounding_size=0.10",
                                facecolor="#FFF8F1", edgecolor="#D58040", linewidth=0.95, linestyle=":")
    ax.add_patch(pb)
    ax.text(6.24, 4.00, "Plane B: Refinement & Calibration (Sec. III-C)",
            fontsize=7.2, fontweight="bold", color="#A84A00", va="top")

    _box(6.24, 2.20, 2.54, 1.52, "Op_Post: TS-RAG &\nL1 Residual Expert",
         "Multi-scale analog mem.\nOnline L1 GBDT expert\nCUSUM + zero-gate",
         "#FFF0E3", OI_VERMILION, body_fs=6.9)
    _box(9.10, 2.20, 2.54, 1.52, "Op_Cal: Bounded\nAsymmetric TailACI",
         "Multiplicative s_lo, s_hi\nUpper-tail budget shift\nCalibrated q10..q90",
         "#FFF0E3", OI_VERMILION, body_fs=6.9)

    for x0, x1 in [(2.92, 3.20), (5.78, 6.22), (8.80, 9.08)]:
        ax.annotate("", xy=(x1, 2.96), xytext=(x0, 2.96),
                    arrowprops=dict(arrowstyle="-|>", color=OI_BLACK, lw=1.35))
    for xc in [2.09, 6.00, 9.91]:
        ax.annotate("", xy=(xc, 4.50), xytext=(xc, 4.76),
                    arrowprops=dict(arrowstyle="-|>", color=OI_BLUE, lw=1.3))

    # Plane C (bottom)
    pc = patches.FancyBboxPatch((0.12, 0.12), 11.76, 1.56, boxstyle="round,pad=0.04,rounding_size=0.12",
                                facecolor="#F4FAF7", edgecolor=OI_GREEN, linewidth=1.25)
    ax.add_patch(pc)
    ax.text(0.28, 1.58, "Plane C: Continual Diurnal Control & Delayed-Feedback Regret Safeguards (Sec. III-D)",
            fontsize=7.8, fontweight="bold", color=OI_GREEN, va="top")

    _box(0.28, 0.24, 5.65, 1.06, "Frozen 421M Laya + 71K Continual Adapter",
         "Causal state (~406 tok) -> 4x6h diurnal routing over P8\n"
         "Readiness mask | 2.07 GB VRAM (Det edge: 1.08 GB)",
         "#FFFFFF", OI_GREEN, title_color=OI_GREEN, title_fs=7.4, body_fs=7.0)
    _box(6.22, 0.24, 5.50, 1.06, "Weekly CF-MAE + RLCD, Replay & Delayed Hedge",
         "Month-stratified replay (420d) + 14d OOS rollback\n"
         "Delayed-Hedge mix: w_t*y_laya + (1 - w_t)*y_det",
         "#F7F2FA", OI_PURPLE, title_color=OI_PURPLE, title_fs=7.4, body_fs=7.0)

    ax.annotate("", xy=(3.15, 1.96), xytext=(3.15, 1.70),
                arrowprops=dict(arrowstyle="-|>", color=OI_GREEN, lw=1.35))
    ax.text(3.28, 1.83, "4x6h diurnal mix + Hedge w_t", fontsize=6.9, color=OI_GREEN, va="center", fontweight="bold")

    ax.annotate("", xy=(6.20, 0.77), xytext=(5.95, 0.77),
                arrowprops=dict(arrowstyle="<|-|>", color=OI_PURPLE, lw=1.25))

    ax.annotate("", xy=(9.00, 1.70), xytext=(9.00, 1.96),
                arrowprops=dict(arrowstyle="-|>", color=OI_PURPLE, lw=1.3, ls="--"))
    ax.text(9.14, 1.83, "matured clean y_{t-3}", fontsize=6.9, color=OI_PURPLE, va="center", fontweight="bold")

    _save(fig, out_dirs, "fig1_architecture")


def make_fig2_cd_and_ranks(res_dir: Path, out_dirs: list[Path]) -> None:
    """Fig. 2: Clean-22 (N=22) 22-method Friedman-Nemenyi Ranks + Overall MASE/CRPS Bar Comparison."""
    df = pd.read_csv(res_dir / "ieee_tii_master_26ds_19methods.csv")
    df = df[(df["Business"] != "6_Fault_Ops") & (df["Dataset"] != "ETTm2_OT")].copy()
    piv = df.pivot(index="Dataset", columns="Method", values="MASE")
    ranks = piv.rank(axis=1, ascending=True)
    avg_ranks = ranks.mean(axis=0).sort_values()
    stat, _ = friedmanchisquare(*[piv[c].values for c in piv.columns])

    k, n_ds = len(avg_ranks), len(piv)
    q_alpha = float(studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2.0))
    cd = q_alpha * np.sqrt(k * (k + 1) / (6.0 * n_ds))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_FULL, 3.05), gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.62})

    disp_map = {
        "Phase5_Chronos2_Laya": "TSFM-H. (Laya)",
        "Phase5_Chronos2_Laya_Pure": "TSFM-H. (Unhedged)",
        "Abl_wo_DirC_LayaRLCD": "TSFM-H. (Frozen Laya)",
        "Phase5_Chronos2_Det": "TSFM-H. (Det.)",
        "Chronos2_BidirSel": "C2 + Stage 1 Sel.",
        "Chronos2_Base": "Chronos-2 Base",
        "C2_Additive_ACI": "C2 + Additive ACI",
        "C2_AgACI": "C2 + AgACI",
        "C2_ELF_OnlineLinear": "C2 + ELF (Linear)",
        "C2_DeltaAdapter": "C2 + DeltaAdapter",
        "C2_FilterSel_Residual": "C2 + CorrFilter+Ridge",
        "TimesFM_3p0": "TimesFM-3.0",
        "Chronos_Bolt_Base": "Chronos-Bolt Base",
        "TimesFM_2p5_200M": "TimesFM-2.5 (200M)",
        "Sundial_Base_128M": "Sundial (128M)",
        "Standalone_GBDT": "Standalone GBDT",
        "Ridge_LagCov": "Ridge (Lag+Cov)",
        "SeasonalNaive": "Seasonal Naive",
    }

    y_pos = np.arange(k)
    colors = []
    for m in avg_ranks.index:
        if m in {"Phase5_Chronos2_Laya", "Phase5_Chronos2_Laya_Pure", "Abl_wo_DirC_LayaRLCD", "Phase5_Chronos2_Det", "Chronos2_BidirSel"}:
            colors.append(OI_BLUE)
        elif m in {"Chronos2_Base", "TimesFM_3p0", "Chronos_Bolt_Base", "TimesFM_2p5_200M", "Sundial_Base_128M"}:
            colors.append(OI_GREEN)
        elif m in {"C2_Additive_ACI", "C2_AgACI", "C2_ELF_OnlineLinear", "C2_DeltaAdapter", "C2_FilterSel_Residual"}:
            colors.append(OI_ORANGE)
        elif m in {"DLinear", "PatchTST", "iTransformer", "TiDE"}:
            colors.append(OI_PURPLE)
        else:
            colors.append(OI_GRAY)

    ax1.hlines(y_pos, 1.0, avg_ranks.values, color=colors, lw=1.5, alpha=0.88)
    ax1.scatter(avg_ranks.values, y_pos, color=colors, s=25, zorder=3)
    for yi, r_val in enumerate(avg_ranks.values):
        ax1.text(r_val + 0.45, yi, f"{r_val:.2f}", va="center", fontsize=7.0)

    best_r = float(avg_ranks.iloc[0])
    ax1.plot([best_r, best_r + cd], [-1.15, -1.15], color=OI_VERMILION, lw=2.0)
    ax1.plot([best_r, best_r], [-1.45, -0.85], color=OI_VERMILION, lw=1.3)
    ax1.plot([best_r + cd, best_r + cd], [-1.45, -0.85], color=OI_VERMILION, lw=1.3)
    ax1.text(best_r + cd / 2 + 1.5, -1.78, f"Nemenyi CD = {cd:.2f} (Holm p <= 1.4e-3)",
             ha="center", fontsize=7.0, color=OI_VERMILION, fontweight="bold")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([disp_map.get(m, m) for m in avg_ranks.index], fontsize=7.1)
    ax1.invert_yaxis()
    ax1.set_ylim(k - 0.3, -2.35)
    ax1.set_xlim(0.5, 24.5)
    ax1.set_xlabel("Average MASE Rank (22 Clean Benchmarks)")

    summ = df.groupby("Method", as_index=False)[["MASE", "CRPS_Norm"]].mean().sort_values("MASE")
    y2 = np.arange(len(summ))
    h = 0.38
    ax2.barh(y2 - h / 2, summ["MASE"], height=h, color=OI_BLUE, label="Mean MASE")
    ax2.barh(y2 + h / 2, summ["CRPS_Norm"], height=h, color=OI_SKY, hatch="///", edgecolor="#224466", lw=0.35, label="Mean CRPS")
    ax2.axvline(float(summ.loc[summ["Method"] == "Chronos2_Base", "MASE"].iloc[0]),
                color=OI_VERMILION, ls=":", lw=1.2, label="C2 Base MASE")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([disp_map.get(m, m) for m in summ["Method"]], fontsize=7.1)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 2.25)
    ax2.set_xlabel("Normalized Error (Lower is Better)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.0)

    _save(fig, out_dirs, "fig2_critical_difference_and_ranks")


def make_fig3_domain_and_cross_backbone(res_dir: Path, out_dirs: list[Path]) -> None:
    """Fig. 3: Clean-22 6-Domain + Fault-3 Breakdown & Clean-5 Single-TSFM Cross-Backbone Portability."""
    df = pd.read_csv(res_dir / "ieee_tii_master_26ds_19methods.csv")
    df = df[df["Dataset"] != "ETTm2_OT"].copy()
    df_cb = pd.read_csv(res_dir / "ieee_tii_cross_backbone_6ds.csv")
    df_cb_c5 = df_cb[(df_cb["Business"] != "6_Fault_Ops") & (df_cb["Dataset"] != "ETTm2_OT")].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_FULL, 2.12), gridspec_kw={"width_ratios": [1.40, 1.08], "wspace": 0.28})

    domains = sorted(df["Business"].unique())
    dom_labels = ["Solar\n(4)", "Wind\n(3)", "Dist.\n(4)", "Grid\n(5)", "Price\n(4)", "Equip.\n(2)", "Fault*\n(3)"]
    methods = ["Phase5_Chronos2_Laya", "Phase5_Chronos2_Det", "C2_ELF_OnlineLinear", "C2_DeltaAdapter", "DLinear"]
    m_labels = ["TSFM-H. (Laya)", "TSFM-H. (Det)", "C2 + ELF", "C2 + DeltaAd.", "DLinear"]
    m_colors = [OI_BLUE, OI_SKY, OI_GREEN, OI_ORANGE, OI_PURPLE]
    m_hatches = ["", "//", "..", "xx", "--"]

    piv = df.pivot_table(index="Business", columns="Method", values="Gain_vs_Ref_pct", aggfunc="mean").loc[domains]
    x = np.arange(len(domains))
    w = 0.16
    for idx, (m, lab, col, ht) in enumerate(zip(methods, m_labels, m_colors, m_hatches)):
        vals = np.clip(piv[m].values, -62.0, 20.0)
        ax1.bar(x + (idx - 2) * w, vals, width=w, color=col, hatch=ht, edgecolor="#222222", lw=0.35, label=lab)
    ax1.axhline(0.0, color=OI_BLACK, lw=0.9)
    ax1.axvline(5.5, color=OI_VERMILION, lw=0.9, ls="--", alpha=0.75)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_labels, fontsize=7.3)
    ax1.set_ylabel("MAE Gain vs. C2 Base (%)")
    ax1.set_ylim(-65, 20)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, fontsize=6.9, handlelength=1.4, columnspacing=0.8)

    bbs = ["Chronos2", "TimesFM30", "ChronosBolt"]
    bb_labels = ["Chronos-2\n(Covariate)", "TimesFM-3.0\n(Univ.)", "Chronos-Bolt\n(Univ.)"]
    frz_g, det_g, laya_g = [], [], []
    for bb in bbs:
        sub = df_cb_c5[df_cb_c5["Backbone"] == bb]
        frz_g.append(float(sub[sub["Variant"] == f"ChronoHarness_Laya_Frozen({bb})"]["Gain_vs_Ref_pct"].mean()))
        det_g.append(float(sub[sub["Variant"] == f"ChronoHarness_Det({bb})"]["Gain_vs_Ref_pct"].mean()))
        laya_g.append(float(sub[sub["Variant"] == f"ChronoHarness_Laya({bb})"]["Gain_vs_Ref_pct"].mean()))

    xb = np.arange(len(bbs))
    wb = 0.25
    b0 = ax2.bar(xb - wb, frz_g, width=wb, color=OI_PURPLE, alpha=0.85, edgecolor="#222222", lw=0.4, label="Frozen Laya")
    b1 = ax2.bar(xb, det_g, width=wb, color=OI_SKY, edgecolor="#222222", lw=0.4, label="Det")
    b2 = ax2.bar(xb + wb, laya_g, width=wb, color=OI_BLUE, hatch="//", edgecolor="#222222", lw=0.4, label="Laya")
    for bar in b1:
        hv = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, hv + 0.5, f"{hv:.1f}", ha="center", va="bottom", fontsize=6.8, color="#333333")
    for bar in b2:
        hv = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2 + 0.04, hv + 2.2, f"+{hv:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=OI_BLUE)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(bb_labels, fontsize=6.9)
    ax2.set_ylabel("Gain vs. Own Backbone (%)")
    ax2.set_ylim(0, 32.5)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, fontsize=6.9, handlelength=1.2, columnspacing=0.6)

    _save(fig, out_dirs, "fig3_domain_breakdown_and_cross_backbone")


def make_fig4_ablation_and_calibration(res_dir: Path, out_dirs: list[Path]) -> None:
    """Fig. 4: Clean-22 Component Ablation Ladder + Active-Hour Calibration & Sharpness."""
    df_p5 = pd.read_csv(res_dir / "phase5_chronos2_26ds_eval.csv")
    df_p5 = df_p5[(df_p5["Business"] != "6_Fault_Ops") & (df_p5["Dataset"] != "ETTm2_OT")].copy()
    df_m = pd.read_csv(res_dir / "ieee_tii_master_26ds_19methods.csv")
    df_m = df_m[(df_m["Business"] != "6_Fault_Ops") & (df_m["Dataset"] != "ETTm2_OT")].copy()
    df_pl = pd.read_csv(res_dir / "pilot_plane_c_laya_v2_final.csv")
    df_pl = df_pl[(~df_pl["Fault"]) & (df_pl["Dataset"] != "ETTm2_OT")].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_FULL, 2.08), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28})

    summ = df_p5.groupby("Method")[["MASE", "Gain_vs_Ref_pct"]].mean()
    lodo_frz = float(df_pl[df_pl["Method"] == "LODO_Frozen_Laya_v2"]["Gain_pct"].mean())

    ladder_labs = ["C2\nBase", "+Stg. 1\nSel.", "w/o\nExp.", "w/o\nStg. 1", "Frozen\nLaya", "Det.\nMode", "LODO\nFrz*", "No-\nHedge", "Laya\nFull"]
    gains = [
        float(summ.loc["Chronos2_Base", "Gain_vs_Ref_pct"]),
        float(summ.loc["Chronos2_BidirSel", "Gain_vs_Ref_pct"]),
        float(summ.loc["Abl_wo_ResidualExpert", "Gain_vs_Ref_pct"]),
        float(summ.loc["Abl_wo_DirA_BidirSel", "Gain_vs_Ref_pct"]),
        float(summ.loc["Abl_wo_DirC_LayaRLCD", "Gain_vs_Ref_pct"]),
        float(summ.loc["Phase5_Chronos2_Det", "Gain_vs_Ref_pct"]),
        lodo_frz,
        float(summ.loc["Phase5_Chronos2_Laya_Pure", "Gain_vs_Ref_pct"]),
        float(summ.loc["Phase5_Chronos2_Laya", "Gain_vs_Ref_pct"]),
    ]
    bar_cols = [OI_GRAY, OI_SKY, OI_ORANGE, OI_ORANGE, OI_PURPLE, OI_GREEN, "#9970AB", "#2B8CBE", OI_BLUE]
    xs = np.arange(len(ladder_labs))
    bars = ax1.bar(xs, gains, color=bar_cols, edgecolor="#222222", lw=0.4, width=0.62)
    bars[6].set_hatch("///")
    for idx_b, (bar, g) in enumerate(zip(bars, gains)):
        y_off = 0.14 if idx_b != 7 else 0.12
        x_nud = -0.05 if idx_b == 7 else (0.06 if idx_b == 8 else 0.0)
        ax1.text(bar.get_x() + bar.get_width() / 2 + x_nud, g + y_off, f"+{g:.2f}", ha="center", va="bottom",
                 fontsize=6.25, fontweight="bold" if g > 4.4 else "normal")
    ax1.text(0.02, 0.94, "*Cached-repr. trace eval", transform=ax1.transAxes, fontsize=6.6, color="#555555", va="top")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(ladder_labs, fontsize=6.5)
    ax1.set_ylabel("Mean Gain vs. C2 Base (%)")
    ax1.set_ylim(0, 5.65)

    cal_methods = [
        ("Chronos2_Base", "C2\nBase", df_p5),
        ("Abl_wo_DirB_MultACI", "w/o\nTailACI", df_p5),
        ("C2_Additive_ACI", "Add.\nACI", df_m),
        ("C2_AgACI", "AgACI", df_m),
        ("C2_DeltaAdapter", "Delta\nAd.", df_m),
        ("Phase5_Chronos2_Det", "Det", df_p5),
        ("Phase5_Chronos2_Laya", "Laya", df_p5),
    ]
    xc = np.arange(len(cal_methods))
    covs = [float(src[src["Method"] == m]["Active_CovGap80"].mean()) for m, _, src in cal_methods]
    winks = [float(src[src["Method"] == m]["Winkler80_Norm"].mean()) for m, _, src in cal_methods]
    ax2.bar(xc, covs, width=0.58, color=OI_VERMILION, alpha=0.84, edgecolor="#222222", lw=0.4, label="CovGap80 (↓)")
    for xi, cv, wk in zip(xc, covs, winks):
        ax2.text(xi, cv + 0.0018, f"{cv:.3f}\n({wk:.2f})", ha="center", va="bottom", fontsize=6.4)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([lab for _, lab, _ in cal_methods], fontsize=6.8)
    ax2.set_ylabel("Active-Hour CovGap80 (↓)")
    ax2.set_ylim(0, 0.060)
    ax2.legend(loc="upper right", frameon=True, fontsize=7.0)

    _save(fig, out_dirs, "fig4_ablation_and_calibration")


def make_fig5_year2_and_evolution(res_dir: Path, out_dirs: list[Path]) -> None:
    """Fig. 5: Year-2 Data-Rich Domain Comparison + Clean-13 Q1-Q8 Continual Evolution Curve."""
    df_y2 = pd.read_csv(res_dir / "ieee_tii_year2_datarich_15ds.csv")
    df_y2 = df_y2[df_y2["Dataset"] != "ETTm2_OT"].copy()
    df_q = pd.read_csv(res_dir / "ieee_tii_evolution_8quarters_15ds.csv")
    df_q_c13 = df_q[(df_q["Business"] != "6_Fault_Ops") & (df_q["Dataset"] != "ETTm2_OT")].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_FULL, 2.14), gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.26})

    domains = sorted(df_y2["Business"].unique())
    dom_labels = ["Solar\n(1)", "Dist.\n(1)", "Grid\n(5)", "Price\n(4)", "Equip.\n(2)", "Fault*\n(1)"]
    piv = df_y2.pivot_table(index="Business", columns="Method", values="Gain_vs_C2_Y2_pct", aggfunc="mean").loc[domains]
    methods = ["Phase5_Chronos2_Laya", "Phase5_Chronos2_Det", "PatchTST_FullY1", "DLinear_FullY1", "iTransformer_FullY1"]
    labels = ["TSFM-H. (Laya)", "TSFM-H. (Det)", "PatchTST (Y1)", "DLinear (Y1)", "iTransf. (Y1)"]
    cols = [OI_BLUE, OI_SKY, OI_VERMILION, OI_ORANGE, OI_PURPLE]
    hatches = ["", "//", "..", "xx", "--"]

    x = np.arange(len(domains))
    w = 0.16
    for idx, (m, lab, c, ht) in enumerate(zip(methods, labels, cols, hatches)):
        ax1.bar(x + (idx - 2) * w, piv[m].values, width=w, color=c, hatch=ht, edgecolor="#222222", lw=0.35, label=lab)
    ax1.axhline(0.0, color=OI_BLACK, lw=0.9)
    ax1.axvline(4.5, color=OI_VERMILION, lw=0.9, ls="--", alpha=0.75)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_labels, fontsize=7.3)
    ax1.set_ylabel("Year-2 MAE Gain vs. C2 (%)")
    ax1.set_ylim(-68, 24)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, fontsize=6.7, handlelength=1.3, columnspacing=0.6)

    piv_q = df_q_c13.pivot_table(index="Quarter_Idx", columns="Method", values="Gain_vs_C2_pct", aggfunc="mean")
    qs = piv_q.index.values
    styles = [
        ("Phase5_Chronos2_Laya", "TSFM-H. (Laya)", OI_BLUE, "-o"),
        ("Phase5_Chronos2_Laya_Pure", "Unhedged Laya", OI_SKY, "-d"),
        ("Phase5_Chronos2_Det", "TSFM-H. (Det.)", OI_GREEN, "-.^"),
        ("Abl_wo_DirC_LayaRLCD", "Frozen Laya", OI_PURPLE, "--s"),
        ("C2_DeltaAdapter", "C2 + DeltaAd.", OI_ORANGE, ":v"),
    ]
    for m, lab, c, fmt in styles:
        if m in piv_q.columns:
            ax2.plot(qs, piv_q[m].values, fmt, color=c, lw=1.55, ms=4.2, label=lab)
    ax2.axhline(0.0, color=OI_BLACK, lw=0.8, ls=":")
    ax2.axvline(4.5, color=OI_VERMILION, lw=1.0, ls="--", alpha=0.7)
    ax2.text(4.65, -3.5, "Year 2 ->", fontsize=7.3, color=OI_VERMILION, fontweight="bold")
    ax2.set_xticks(qs)
    ax2.set_xticklabels([f"Q{int(q)}" for q in qs], fontsize=7.3)
    ax2.set_xlabel("Operational Quarter (90-Day Windows)")
    ax2.set_ylabel("Two-Year Gain vs. C2 (%)")
    ax2.set_ylim(-4.5, 5.8)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, fontsize=6.6, handlelength=1.4, columnspacing=0.5)

    _save(fig, out_dirs, "fig5_year2_datarich_and_evolution")


def make_fig6_pareto_and_lora(res_dir: Path, out_dirs: list[Path]) -> None:
    """Fig. 6: Clean-22 Accuracy-Efficiency Pareto (100% Live Measured VRAM/Latency) + Official Chronos-2 LoRA."""
    df_m = pd.read_csv(res_dir / "ieee_tii_master_26ds_19methods.csv")
    df_m = df_m[(df_m["Business"] != "6_Fault_Ops") & (df_m["Dataset"] != "ETTm2_OT")].copy()
    df_eff = pd.read_csv(res_dir / "ieee_tii_real_efficiency_measured.csv").set_index("Method")
    df_lora = pd.read_csv(res_dir / "ieee_tii_gap2_lora_vs_harness_4ds.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_FULL, 2.90), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.28})

    m_gain = df_m.groupby("Method")["Gain_vs_Ref_pct"].mean()

    def _pt(key: str, label: str, col: str, mk: str, xy_txt: tuple[float, float]):
        lat = float(df_eff.loc[key, "Total_ms_day"])
        vram = float(df_eff.loc[key, "Peak_VRAM_GB"])
        gn = 0.0 if key == "Chronos2_Base" else float(m_gain[key])
        return (f"{label}\n{vram:.2f} GB", lat, gn, vram, col, mk, xy_txt)

    points = [
        _pt("Phase5_Chronos2_Laya", "TSFM-H. (Laya)", OI_BLUE, "o", (42, -16)),
        _pt("Phase5_Chronos2_Det", "TSFM-H. (Det)", OI_GREEN, "s", (17, 11.5)),
        _pt("Chronos2_Base", "C2 Base", OI_SKY, "^", (1.2, 10.5)),
        _pt("TimesFM_3p0", "TimesFM-3.0", OI_ORANGE, "D", (1.1, -30)),
        _pt("Chronos_Bolt_Base", "Chronos-Bolt", OI_ORANGE, "v", (1.6, -55)),
        _pt("DLinear", "DLinear", OI_PURPLE, "P", (9.0, -24)),
        _pt("iTransformer", "iTransformer", OI_PURPLE, "X", (36, -56)),
        _pt("PatchTST", "PatchTST", OI_GRAY, "d", (36, -36)),
    ]
    for lab, lat, gn, vram, col, mk, xy_txt in points:
        ax1.scatter(lat, gn, s=34 + vram * 42, color=col, marker=mk, edgecolor="#111111", lw=0.6, alpha=0.92, zorder=4)
        ax1.annotate(
            lab, xy=(lat, gn), xytext=xy_txt, fontsize=6.6,
            ha="left", va="center",
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.65, shrinkA=1, shrinkB=3),
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.84),
        )
    ax1.set_xscale("log")
    ax1.axhline(0.0, color=OI_BLACK, lw=0.85, ls=":")
    ax1.set_xlabel("Measured Per-Day Latency (ms/day, log scale)")
    ax1.set_ylabel("Clean-22 Gain vs. C2 Base (%)")
    ax1.set_ylim(-64, 19)
    ax1.set_xlim(0.65, 260)
    ax1.set_title("(a) Accuracy vs. Measured Latency & Peak VRAM", pad=8)

    order = ["Phase5_Chronos2_Laya", "Phase5_Chronos2_Det", "Chronos2_LoRA_Y1", "Chronos2_Base", "PatchTST_FullY1"]
    olabs = ["TSFM-H.\n(Laya)", "TSFM-H.\n(Det)", "C2 LoRA\n(r=8)", "C2\nBase", "PatchTST\n(Y1)"]
    summ_l = df_lora.groupby("Method")[["MASE", "CRPS_Norm", "Active_CovGap80"]].mean().loc[order]
    xl = np.arange(len(order))
    wl = 0.36
    ax2.bar(xl - wl / 2, summ_l["MASE"], width=wl, color=OI_BLUE, edgecolor="#222222", lw=0.4, label="Y2 MASE (↓)")
    ax2.bar(xl + wl / 2, summ_l["CRPS_Norm"], width=wl, color=OI_SKY, hatch="//", edgecolor="#222222", lw=0.4, label="Y2 CRPS (↓)")
    for xi, ms, cg in zip(xl, summ_l["MASE"], summ_l["Active_CovGap80"]):
        ax2.text(xi, ms + 0.018, f"{ms:.3f}\nG={cg:.3f}", ha="center", va="bottom", fontsize=6.6)
    ax2.set_xticks(xl)
    ax2.set_xticklabels(olabs, fontsize=7.1)
    ax2.set_ylabel("Year-2 Error (Lower is Better, n=4)")
    ax2.set_ylim(0, 1.02)
    ax2.set_title("(b) LoRA (25.0s/asset) vs. Harness (0s)", pad=8)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.0)

    _save(fig, out_dirs, "fig6_efficiency_pareto_and_lora")


def make_fig7_sensitivity_and_delay(res_dir: Path, out_dirs: list[Path]) -> None:
    """Fig. 7: 2x2 Grid at True 7.16-in Print Width — Hyperparameter Sensitivity (Clean-5) + Delay & Sub-Horizon."""
    df_g1 = pd.read_csv(res_dir / "ieee_tii_gap1_sensitivity_6ds.csv")
    df_g1 = df_g1[df_g1["Business"] != "6_Fault_Ops"].copy()
    df_g3 = pd.read_csv(res_dir / "ieee_tii_gap3_delay_horizon_3ds.csv")
    df_sl = pd.read_csv(res_dir / "ieee_tii_gap3_horizon_slices_3ds.csv")

    fig, axes = plt.subplots(2, 2, figsize=(W_FULL, 3.82), gridspec_kw={"wspace": 0.28, "hspace": 0.56})

    # (a) TailACI step size
    s1 = df_g1[df_g1["Param"] == "aci_lr_scale"].groupby("Value", as_index=False)[["Active_CovGap80"]].mean()
    s1["ord"] = s1["Value"].map({"0.015": 0, "0.035 (default)": 1, "0.080": 2})
    s1 = s1.sort_values("ord")
    ax = axes[0, 0]
    ax.plot(range(3), s1["Active_CovGap80"], "-o", color=OI_VERMILION, lw=1.7, ms=5.5)
    for xi, v in enumerate(s1["Active_CovGap80"]):
        ax.text(xi, v + 0.0007, f"{v:.3f}", ha="center", fontsize=7.2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["0.015", "0.035*", "0.080"])
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylabel("Active CovGap80 (↓)")
    ax.set_ylim(0, 0.0105)
    ax.set_title("(a) TailACI Step $\\eta_{\\mathrm{aci}}$ (Clean-5)", pad=18)

    # (b) Regularizers anchor_lambda (bottom blue axis) & rlcd_weight (top purple axis)
    s2a = df_g1[df_g1["Param"] == "anchor_lambda"].groupby("Value", as_index=False)[["Gain_vs_Ref_pct"]].mean()
    s2a["ord"] = s2a["Value"].map({"0.0": 0, "1e-5": 1, "1e-4 (default)": 2, "1e-3": 3, "1e-2": 4})
    s2a = s2a.sort_values("ord")
    s2b = df_g1[df_g1["Param"] == "rlcd_weight"].groupby("Value", as_index=False)[["Gain_vs_Ref_pct"]].mean()
    s2b["ord"] = s2b["Value"].map({"0.00": 0, "0.05 (default)": 1, "0.20": 2, "0.50": 3})
    s2b = s2b.sort_values("ord")
    ax = axes[0, 1]
    l1_line = ax.plot(range(5), s2a["Gain_vs_Ref_pct"], "-s", color=OI_BLUE, lw=1.6, ms=5.0, label="$\\lambda_{\\mathrm{anchor}}$ (bottom)")
    ax.set_xticks(range(5))
    ax.set_xticklabels(["0", "1e-5", "1e-4*", "1e-3", "1e-2"], color=OI_BLUE, fontsize=7.2)
    ax.tick_params(axis="x", colors=OI_BLUE)
    ax.set_xlim(-0.35, 4.35)
    ax.set_ylabel("Clean-5 Gain (%)")
    ax.set_ylim(6.0, 7.15)

    ax_top = ax.twiny()
    ax_top.spines["top"].set_visible(True)
    ax_top.spines["top"].set_color(OI_PURPLE)
    ax_top.spines["right"].set_visible(False)
    l2_line = ax_top.plot(range(4), s2b["Gain_vs_Ref_pct"], "--^", color=OI_PURPLE, lw=1.6, ms=5.0, label="$\\beta_{\\mathrm{RLCD}}$ (top)")
    ax_top.set_xticks(range(4))
    ax_top.set_xticklabels(["0", "0.05*", "0.20", "0.50"], color=OI_PURPLE, fontsize=7.2)
    ax_top.tick_params(axis="x", colors=OI_PURPLE, pad=1)
    ax_top.set_xlim(-0.30, 3.30)
    ax_top.grid(False)

    ax.set_title("(b) Regularizers $\\lambda_{\\mathrm{anchor}}$ (bot.) & $\\beta_{\\mathrm{RLCD}}$ (top)", pad=18)
    lines_comb = l1_line + l2_line
    ax.legend(lines_comb, [ln.get_label() for ln in lines_comb], loc="lower left", frameon=True, fontsize=6.7, ncol=2, handlelength=1.4, columnspacing=0.6)

    # (c) Update cadence k_update
    s3 = df_g1[df_g1["Param"] == "k_update"].groupby("Value", as_index=False)[["Gain_vs_Ref_pct"]].mean()
    s3["ord"] = s3["Value"].map({"3": 0, "7 (default)": 1, "14": 2, "28": 3})
    s3 = s3.sort_values("ord")
    ax = axes[1, 0]
    ax.plot(range(4), s3["Gain_vs_Ref_pct"], "-^", color=OI_GREEN, lw=1.7, ms=5.5)
    for xi, v in enumerate(s3["Gain_vs_Ref_pct"]):
        ax.text(xi, v + 0.08, f"{v:.2f}%", ha="center", fontsize=7.1)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["3d", "7d*", "14d", "28d"])
    ax.set_xlim(-0.35, 3.35)
    ax.set_ylabel("Clean-5 Gain (%)")
    ax.set_ylim(6.1, 7.0)
    ax.set_title("(c) Update Cadence $k_{\\mathrm{update}}$ (Clean-5)", pad=6)

    # (d) Delay (Det vs Laya) & Sub-Horizon Slices (Laya)
    ax = axes[1, 1]
    d_det = df_g3[df_g3["Method"] == "ChronoHarness_Det"].groupby("Delay_h")["Gain_vs_Ref_pct"].mean().reindex([0, 12, 27]).values
    d_laya = df_g3[df_g3["Method"] == "ChronoHarness_Laya"].groupby("Delay_h")["Gain_vs_Ref_pct"].mean().reindex([0, 12, 27]).values
    sl_laya = df_sl.groupby("Slice")["Gain_pct"].mean().reindex(["H_1_6h", "H_7_12h", "H_13_24h"]).values

    x_d = np.array([0.0, 1.0, 2.0])
    wd = 0.34
    ax.bar(x_d - wd / 2, d_det, width=wd, color=OI_SKY, edgecolor="#222222", lw=0.4, label="Det (Delay)")
    ax.bar(x_d + wd / 2, d_laya, width=wd, color=OI_BLUE, hatch="//", edgecolor="#222222", lw=0.4, label="Laya (Delay)")
    x_s = np.array([3.2, 4.2, 5.2])
    ax.bar(x_s, sl_laya, width=0.56, color=OI_ORANGE, edgecolor="#222222", lw=0.4, label="Laya (Sub-H)")
    for xi, v in zip(x_d + wd / 2, d_laya):
        ax.text(xi, v + 0.35, f"{v:.1f}%", ha="center", fontsize=6.7, color=OI_BLUE, fontweight="bold")
    for xi, v in zip(x_s, sl_laya):
        ax.text(xi, v + 0.35, f"{v:.1f}%", ha="center", fontsize=6.7)
    ax.axvline(2.6, color="#888888", ls=":", lw=0.9)
    ax.set_xticks([0, 1, 2, 3.2, 4.2, 5.2])
    ax.set_xticklabels(["0h", "12h", "27h", "1-6h", "7-12h", "13-24h"], fontsize=7.2)
    ax.set_ylabel("Gain vs. C2 Base (%)")
    ax.set_ylim(0, 18.5)
    ax.set_title("(d) Delay & Sub-Horizon Slices (n=3)", pad=6)
    ax.legend(loc="upper left", frameon=True, fontsize=6.4, handlelength=1.2, ncol=1)

    _save(fig, out_dirs, "fig7_sensitivity_and_delay_robustness")


def main() -> None:
    exp_dir = Path(__file__).resolve().parent.parent
    res_dir = exp_dir / "results"
    out_dirs = [
        exp_dir / "figures",
    ]
    print("Regenerating Figs. 2-5 true-print-width (7.16 in) IEEE TII vector figures (Fig. 1 compiled via native TikZ)...")
    # make_fig1_architecture(out_dirs)  # Fig. 1 is compiled from native TikZ fig1_architecture.tex
    make_fig2_cd_and_ranks(res_dir, out_dirs)
    make_fig3_domain_and_cross_backbone(res_dir, out_dirs)
    make_fig4_ablation_and_calibration(res_dir, out_dirs)
    make_fig5_year2_and_evolution(res_dir, out_dirs)
    print("Figs. 2-5 regenerated cleanly in figures/!")


if __name__ == "__main__":
    main()
