#!/usr/bin/env python3
"""
Generate Publication-Grade Figure 6: Genomic & Clinical Subgroup Stratification
(TP53, TET2, ASXL1, DNMT3A, IDH1/2, NPM1, RUNX1, SRSF2, ELN-2017, Disease Entity,
Hidden Sorting Purity & Within-Genotype Survival).
"""

import json
import warnings
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from phase4b_subgroup_analysis import attach_gse76203_mutations

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "figures"
TAB_DIR = RESULTS / "publication_tables"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

PAL = {
    "navy": "#1B365D",
    "teal": "#008080",
    "coral": "#D95F02",
    "red": "#C0392B",
    "blue": "#2E86AB",
    "purple": "#7B2CBF",
    "gold": "#E69F00",
    "gray": "#6C757D",
    "lgray": "#CED4DA",
}


def add_lbl(ax, lbl, x=-0.22, y=1.12):
    ax.text(x, y, lbl, transform=ax.transAxes, fontsize=13.5, fontweight="bold", va="top", ha="left")


def main():
    df_sub = pd.read_csv(TAB_DIR / "TableS1_Genomic_Clinical_Subgroups.csv")
    details = json.loads((RESULTS / "phase4b_subgroup_details.json").read_text(encoding="utf-8"))
    ad_lab = ad.read_h5ad(PROC / "labeled_cohorts.h5ad")
    preds = pd.read_csv(RESULTS / "phase3_myelohma_predictions.csv", index_col=0)
    obs = attach_gse76203_mutations(ad_lab.obs)
    obs["pred_MyeloHMA_VenAdapter_OOF"] = preds["pred_MyeloHMA_VenAdapter_OOF"]

    fig = plt.figure(figsize=(16.5, 10.8))
    gs = gridspec.GridSpec(2, 2, wspace=0.40, hspace=0.42)

    # ------------------------------------------------------------------
    # Panel A: Tier 4A BeatAML2 AML HMA-Mono Genomic & Clinical Subgroups
    # ------------------------------------------------------------------
    axA = fig.add_subplot(gs[0, 0])
    b_sub = df_sub[(df_sub["Cohort"] == "BeatAML2_HMA_Mono") & (df_sub["Model"] == "MyeloHMA_PathTransformer")].copy()
    keep_a = [
        "TP53-mut", "TP53-WT", "TET2-WT", "ASXL1-mut", "ASXL1-WT",
        "DNMT3A-mut", "IDH1/2-WT", "RUNX1-WT", "NPM1-WT",
        "ELN Favorable/Intermediate", "ELN Adverse",
        "Unsorted BMMNC", "Unsorted PBMC", "Monocytic-Enriched", "Primitive / HSPC-High",
    ]
    b_plot = b_sub[b_sub["Subgroup"].isin(keep_a)].copy()
    b_plot["ord"] = b_plot["Subgroup"].apply(lambda s: keep_a.index(s))
    b_plot = b_plot.sort_values("ord").reset_index(drop=True)

    y = np.arange(len(b_plot))
    axA.axvline(0.50, ls="--", lw=0.9, color="#666666")
    # Plot MyeloHMA-PathTransformer with 95% CI + comparator dots
    for i, r in b_plot.iterrows():
        lo = r["CI95_lo"] if pd.notna(r["CI95_lo"]) else r["Model_AUROC"]
        hi = r["CI95_hi"] if pd.notna(r["CI95_hi"]) else r["Model_AUROC"]
        axA.errorbar(r["Model_AUROC"], i, xerr=[[max(0, r["Model_AUROC"] - lo)], [max(0, hi - r["Model_AUROC"])]],
                     fmt="s", color=PAL["teal"], ecolor=PAL["teal"], elinewidth=1.4, capsize=2.8, ms=5.8,
                     label="MyeloHMA-PathTransformer (95% CI)" if i == 0 else None)
        if pd.notna(r["Rank_ElasticNet_AUROC"]):
            axA.plot(r["Rank_ElasticNet_AUROC"], i, "o", color=PAL["gray"], ms=4.5, alpha=0.85,
                     label="Rank ElasticNet" if i == 0 else None)
        if pd.notna(r["HMA29_AUROC"]):
            axA.plot(r["HMA29_AUROC"], i, "^", color=PAL["red"], ms=4.8, alpha=0.85,
                     label="HMA-29 Published" if i == 0 else None)

    axA.axhline(8.5, ls=":", lw=0.9, color="#AAAAAA")
    axA.set_yticks(y)
    axA.set_yticklabels([f"{r['Subgroup']} (n={int(r['N'])})" for _, r in b_plot.iterrows()], fontsize=7.6)
    axA.invert_yaxis()
    axA.set_xlim(0.05, 1.05)
    axA.set_xlabel("Zero-Shot AUROC in BeatAML2 AML HMA Monotherapy")
    axA.set_title("Tier 4A Genomic & Specimen Subgroup Stability\n(BeatAML2 AML HMA Mono; All Interaction p > 0.35)")
    axA.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, fontsize=7.5)
    add_lbl(axA, "A", x=-0.38)

    # ------------------------------------------------------------------
    # Panel B: Tier 4B Zenodo_VenHMA VenAdapter Genomic & Clinical Subgroups
    # ------------------------------------------------------------------
    axB = fig.add_subplot(gs[0, 1])
    z_sub = df_sub[df_sub["Cohort"] == "Zenodo_VenHMA"].copy()
    keep_b = [
        "TP53-mut", "TP53-WT", "TET2-mut", "TET2-WT", "ASXL1-mut", "ASXL1-WT",
        "DNMT3A-WT", "IDH1/2-mut", "IDH1/2-WT", "NPM1-mut", "NPM1-WT",
        "RUNX1-WT", "SRSF2-mut", "Primitive / LSC-High", "BM Blasts < 50%",
    ]
    z_plot = z_sub[z_sub["Subgroup"].isin(keep_b)].copy()
    z_plot["ord"] = z_plot["Subgroup"].apply(lambda s: keep_b.index(s))
    z_plot = z_plot.sort_values("ord").reset_index(drop=True)

    yb = np.arange(len(z_plot))
    axB.axvline(0.50, ls="--", lw=0.9, color="#666666")
    for i, r in z_plot.iterrows():
        lo = r["CI95_lo"] if pd.notna(r["CI95_lo"]) else r["Model_AUROC"]
        hi = r["CI95_hi"] if pd.notna(r["CI95_hi"]) else r["Model_AUROC"]
        axB.errorbar(r["Model_AUROC"], i, xerr=[[max(0, r["Model_AUROC"] - lo)], [max(0, hi - r["Model_AUROC"])]],
                     fmt="s", color=PAL["purple"], ecolor=PAL["purple"], elinewidth=1.5, capsize=2.8, ms=6.0,
                     label="MyeloHMA-VenAdapter (95% CI)" if i == 0 else None)
        if pd.notna(r["HMA29_AUROC"]):
            axB.plot(r["HMA29_AUROC"], i, "^", color=PAL["red"], ms=4.8, alpha=0.80,
                     label="HMA-29 Published" if i == 0 else None)
        if pd.notna(r["Rank_ElasticNet_AUROC"]):
            axB.plot(r["Rank_ElasticNet_AUROC"], i, "o", color=PAL["gray"], ms=4.5, alpha=0.80,
                     label="Rank ElasticNet (HMA-Mono)" if i == 0 else None)
        axB.text(1.03, i, f"{r['Model_AUROC']:.2f}", va="center", ha="left", fontsize=7.5, fontweight="bold", color=PAL["purple"])

    axB.axhline(12.5, ls=":", lw=0.9, color="#AAAAAA")
    axB.set_yticks(yb)
    axB.set_yticklabels([f"{r['Subgroup']} (n={int(r['N'])})" for _, r in z_plot.iterrows()], fontsize=7.6)
    axB.invert_yaxis()
    axB.set_xlim(0.0, 1.13)
    axB.set_xlabel("5-Fold CV AUROC in Zenodo AML HMA+Venetoclax")
    axB.set_title("Tier 4B Genomic & Microenvironment Subgroups\n(Consistent Across TP53/ASXL1/TET2/IDH/NPM1/SRSF2)")
    axB.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, fontsize=7.5)
    add_lbl(axB, "B", x=-0.34)

    # ------------------------------------------------------------------
    # Panel C: Within-Genotype Survival Stratification (TP53-mut & TET2-WT in Zenodo)
    # ------------------------------------------------------------------
    axC = fig.add_subplot(gs[1, 0])
    df_z = obs[(obs["cohort"] == "Zenodo_VenHMA") & obs["y_primary"].notna()].copy()
    kmf = KaplanMeierFitter()

    # TP53-mut high vs low (n=8: C-index = 0.815, medOS 842 vs 102d!)
    tp_m = df_z[df_z["mut_TP53"] == 1].copy()
    tp_hi = tp_m["pred_MyeloHMA_VenAdapter_OOF"] >= tp_m["pred_MyeloHMA_VenAdapter_OOF"].median()
    kmf.fit(tp_m.loc[tp_hi, "os_days"] / 30.44, tp_m.loc[tp_hi, "os_event"], label=f"TP53-mut High Score (n={tp_hi.sum()}, med=27.7m)")
    kmf.plot_survival_function(ax=axC, ci_show=False, color=PAL["coral"], lw=2.3)
    kmf.fit(tp_m.loc[~tp_hi, "os_days"] / 30.44, tp_m.loc[~tp_hi, "os_event"], label=f"TP53-mut Low Score (n={(~tp_hi).sum()}, med=3.3m)")
    kmf.plot_survival_function(ax=axC, ci_show=False, color=PAL["red"], ls="--", lw=2.2)

    # TET2-WT high vs low (n=50: C-index = 0.659, Cox HR = 0.599, p = 0.0070!)
    t2_w = df_z[df_z["mut_TET2"] == 0].copy()
    t2_hi = t2_w["pred_MyeloHMA_VenAdapter_OOF"] >= t2_w["pred_MyeloHMA_VenAdapter_OOF"].median()
    kmf.fit(t2_w.loc[t2_hi, "os_days"] / 30.44, t2_w.loc[t2_hi, "os_event"], label=f"TET2-WT High Score (n={t2_hi.sum()}, med=17.7m)")
    kmf.plot_survival_function(ax=axC, ci_show=False, color=PAL["navy"], lw=2.2)
    kmf.fit(t2_w.loc[~t2_hi, "os_days"] / 30.44, t2_w.loc[~t2_hi, "os_event"], label=f"TET2-WT Low Score (n={(~t2_hi).sum()}, med=9.1m)")
    kmf.plot_survival_function(ax=axC, ci_show=False, color=PAL["blue"], ls=":", lw=2.1)

    axC.text(0.03, 0.05,
             "Within-Genotype Survival & Score Biology:\n• TP53-mut score = 0.340 vs WT 0.673 (p = 0.0035)\n• TP53-mut (exploratory, n=8): p = 0.029; OS C = 0.815\n• TET2-WT Resp AUC = 0.893 (p = 8×10⁻⁵); OS HR = 0.599 (p = 0.007)\n• ASXL1-WT OS HR = 0.677 (p = 0.018); RUNX1-WT p = 0.009",
             transform=axC.transAxes, fontsize=7.3, bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.95))
    axC.set_xlim(0, 52)
    axC.set_xlabel("Overall Survival (Months)")
    axC.set_ylabel("Survival Probability")
    axC.set_title("Within-Genotype OS Stratification (Zenodo AML HMA+Ven)\nCaptures TP53 Resistance & Stratifies Within TP53-mut / TET2-WT")
    axC.legend(loc="upper right", fontsize=7.2)
    add_lbl(axC, "C", x=-0.16)

    # ------------------------------------------------------------------
    # Panel D: Disease Entity (CMML vs MDS), Agent (AZA vs DEC) & Hidden Purity Impact
    # ------------------------------------------------------------------
    axD = fig.add_subplot(gs[1, 1])
    d_rows = [
        ("CMML\n(n=33)", 0.8214, 0.7579, None),
        ("Decitabine\n(CMML, n=14)", 0.7083, 0.6875, None),
        ("Azacitidine\n(Tier 1, n=127)", 0.5870, 0.6436, 0.6403),
        ("GSE281562\nHigh Purity\n(0.81, n=50)", 0.5722, 0.6631, 0.5686),
        ("GSE281562\nLow Purity\n(0.46, n=26)", 0.4444, 0.4792, 0.4792),
        ("MDS/CMML\nTP53-WT\n(n=27)", 0.6923, 0.8132, None),
    ]
    xd = np.arange(len(d_rows))
    w = 0.27
    my_v = [r[1] for r in d_rows]
    el_v = [r[2] for r in d_rows]
    h2_v = [r[3] if r[3] is not None else np.nan for r in d_rows]

    b1 = axD.bar(xd - w, my_v, width=w, color=PAL["navy"], edgecolor="#222222", linewidth=0.4, label="MyeloHMA-Net (Zero-Leakage)")
    b2 = axD.bar(xd, el_v, width=w, color=PAL["gray"], edgecolor="#222222", linewidth=0.4, label="Rank ElasticNet")
    # Only plot HMA-29 on unseen/clean strata where not leaked
    for idx_h, hv in enumerate(h2_v):
        if np.isfinite(hv):
            axD.bar(idx_h + w, hv, width=w, color=PAL["red"], edgecolor="#222222", linewidth=0.4, label="HMA-29 (Unseen Strata Only)" if idx_h == 2 else None)
    for idx_m, mv_i in enumerate(my_v):
        axD.text(idx_m - w, mv_i + 0.015, f"{mv_i:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PAL["navy"])

    axD.axhline(0.50, ls="--", lw=0.9, color="#666666")
    axD.set_xticks(xd)
    axD.set_xticklabels([r[0] for r in d_rows], fontsize=7.6)
    axD.set_ylim(0.30, 0.96)
    axD.set_ylabel("Zero-Leakage AUROC")
    axD.set_title("Tier 1 Clinical & Sorting-Purity Subgroups\n(Strong CMML Transfer 0.821; Impure GPL11154 Degrades All Models)")
    axD.legend(loc="upper right", fontsize=7.4)
    add_lbl(axD, "D", x=-0.16)

    fig.savefig(FIG_DIR / "Fig6_Genomic_Clinical_Subgroups.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "Fig6_Genomic_Clinical_Subgroups.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig6_Genomic_Clinical_Subgroups.png & .pdf")


if __name__ == "__main__":
    main()
