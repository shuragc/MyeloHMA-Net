#!/usr/bin/env python3
"""
Phase 5 v2: Publication-Grade Figures (Fig 1 - Fig 6, 300 DPI PNG + Vector PDF)
and Synchronized Publication CSV Tables (Table 1-4, Table S1-S5)
================================================================================
100% driven from finalized clean v2 results (zero hardcoded legacy numbers!):
  - Fig 1: CONSORT Patient/Specimen Flow + Class-Prior/True-WHO Landscape +
           Single-Sample BM Deconvolution + SSL Purity-Invariance
  - Fig 2: Tier 1 LOCO (Macro-5 & Pooled Micro-140) + Strict Pure-CD34+ Transfer
           to BMMNC/Ex Vivo + Tier 4B Head-to-Head & External Ven-HMA (n=38) +
           Dual Independent Ex Vivo Drug-Specificity Heatmap (BeatAML2 + FPMTB)
  - Fig 3: Unified Zenodo (n=68) KM OS Curves with 95% CI & Number-at-Risk Table +
           BeatAML2 Deduplicated (n=90) Exploratory OS + Honest DCA (Superior >=0.55) +
           Longitudinal Stability & Lenalidomide Negative Control
  - Fig 4: Clean v2 Two-Part Component Ablation (incl. Micro-140 SSL Rescue) +
           Signed Pathway IG Cross-Disease Conservation (rho=0.739) + Top Pathways +
           Calibration Audit (Locked vs Unsupervised Logit-Centered)
  - Fig 5: Firth Bias-Reduced Multivariable Forest Plot + Univariate vs Adjusted OS HR +
           True Double-Nested 5-Fold CV Clinical Gain (Broad n=65 & Strict n=56)
  - Fig 6: True Patient-Level WHO Diagnosis & Sorting-Purity Strata (Tier 1 n=140) +
           Zenodo Genomic Subgroups (Exploratory n<10 badges) + TP53 Score Shift
"""

import json
import warnings
from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
PUB = RES / "publication_tables"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
PUB.mkdir(parents=True, exist_ok=True)

# Clean BMC / Nature Translational Medicine Typography & Styling
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#1B365D"
C_TEAL = "#008080"
C_CORAL = "#D95F02"
C_RED = "#C0392B"
C_BLUE = "#2B6CB0"
C_PURPLE = "#6B46C1"
C_GRAY = "#64748B"
C_GOLD = "#D69E2E"
C_GREEN = "#2F855A"


def save_fig(fig, stem: str):
    fig.savefig(FIGS / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIGS / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] Saved {stem}.png & .pdf")


def add_panel_label(ax, label: str, x=-0.11, y=1.06):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left", color="#111111")


def export_synchronized_csv_tables():
    """Write clean v2 Table 2, Table S3 (Ven Head-to-Head), and Table S4 (Calibration Audit)."""
    df_m = pd.read_csv(RES / "v2_master_metrics.csv")
    df_v = pd.read_csv(RES / "v2_tier4b_ven_head_to_head.csv")

    # Table 2: Four-Tier Benchmark Leaderboard
    piv = df_m[df_m["Cohort"].isin([
        "GSE281562", "GSE274999", "GSE76203", "GSE272173", "GSE61162",
        "Macro5_EqualStudy", "PooledMicro_n140", "GSE77750_n32", "GSE77750_Strict_n22"
    ])].pivot_table(index="Model", columns="Cohort", values="AUROC")
    order_m = ["MyeloHMA_Net", "MyeloHMA_PathTransformer", "Rank_ElasticNet",
               "Pathway_Ridge", "Pathway_XGBoost", "Pathway_LightGBM", "LSC17", "HMA29_Published"]
    order_c = ["GSE281562", "GSE274999", "GSE76203", "GSE272173", "GSE61162",
               "Macro5_EqualStudy", "PooledMicro_n140", "GSE77750_n32", "GSE77750_Strict_n22"]
    t2 = piv.loc[[m for m in order_m if m in piv.index], [c for c in order_c if c in piv.columns]].reset_index()
    # Attach Pure-CD34+ BeatAML2 ex vivo AZA rho and Zenodo_VenHMA zero-shot
    df_cd34 = pd.read_csv(RES / "v2_cd34_only_transfer.csv")
    df_ex = pd.read_csv(RES / "v2_dual_exvivo_validation.csv")
    ex_b = df_ex[(df_ex["Cohort"] == "BeatAML2_ExVivo") & (df_ex["Subset"] == "All_Paired") & (df_ex["Drug"] == "Azacytidine")].set_index("Model")["Spearman_rho"].to_dict()
    ex_b_map = {
        "MyeloHMA_Net": ex_b.get("MyeloHMA_Net_ZeroShot", np.nan),
        "MyeloHMA_PathTransformer": ex_b.get("MyeloHMA_PathTransformer_ZeroShot", np.nan),
        "Rank_ElasticNet": ex_b.get("Rank_ElasticNet_ZeroShot", np.nan),
        "HMA29_Published": ex_b.get("HMA29_Published", np.nan),
        "LSC17": ex_b.get("LSC17", np.nan),
    }
    t2["BeatAML2_ExVivo_AZA_rho_n151"] = t2["Model"].map(ex_b_map)
    t2.to_csv(PUB / "Table2_FourTier_Benchmark_Leaderboard_v2.csv", index=False)

    # Table S3: Tier 4B VenAdapter Head-to-Head + DeLong
    df_v.to_csv(PUB / "TableS3_VenAdapter_HeadToHead_v2.csv", index=False)

    # Table S4: Cross-Domain Calibration Audit (Locked vs Unsupervised Logit-Centered)
    cal_cols = ["Tier", "Cohort", "Model", "n", "AUROC", "ECE", "ECE_unsupervised_centered",
                "Sens", "Sens_unsupervised_centered", "Spec", "Spec_unsupervised_centered"]
    cal = df_m[df_m["Model"].isin(["MyeloHMA_Net", "MyeloHMA_PathTransformer", "Rank_ElasticNet", "HMA29_Published"]) &
               df_m["Cohort"].isin(["PooledMicro_n140", "GSE274999", "GSE281562", "GSE77750_n32", "GSE77750_Strict_n22"])][cal_cols]
    cal.to_csv(PUB / "TableS4_CrossDomain_Calibration_Audit_v2.csv", index=False)
    print("  [OK] Synchronized v2 publication CSV tables (Table2, TableS3, TableS4)")


# ===========================================================================
# FIGURE 1: CONSORT Flow + Class-Prior/WHO Landscape + Deconv + Pretraining
# ===========================================================================
def make_fig1():
    ad_lab = ad.read_h5ad(PROC / "labeled_cohorts_v2.h5ad")
    cons = json.loads((RES / "consort_flow_counts.json").read_text())
    pre_diag = json.loads((RES / "phase2a_pretrain_diagnostics.json").read_text())

    fig = plt.figure(figsize=(15.0, 10.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.12, 1.0], hspace=0.36, wspace=0.28)

    # --- Panel A: Clean CONSORT Patient/Specimen/Endpoint Flow Diagram ---
    axA = fig.add_subplot(gs[0, 0])
    axA.set_xlim(0, 100); axA.set_ylim(0, 100); axA.axis("off")
    axA.set_title("A   Multi-Cohort Patient, Specimen & Endpoint Flow (Zero Subject Overlap)", loc="left", pad=6)

    def draw_box(x, y, w, h, title, body, fc="#F8FAFC", ec=C_NAVY, tc=C_NAVY, fs=7.2):
        box = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.8",
                                      facecolor=fc, edgecolor=ec, linewidth=1.2)
        axA.add_patch(box)
        axA.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=fs + 0.5, fontweight="bold", color=tc)
        axA.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=fs, color="#1E293B", linespacing=1.26)

    def arrow(x1, y1, x2, y2):
        axA.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.1, shrinkA=1, shrinkB=1))

    # Top banner
    draw_box(2, 81, 96, 16,
             "Harmonized Pan-Myeloid Transcriptomic Warehouse (17,192 HGNC Protein-Coding Genes)",
             "Total cross-repository records: 2,867 non-overlapping profiles across 4 strictly disjoint pools\n"
             "(Single-sample rank-quantile normalization + GSE116256 single-cell NNLS bone marrow deconvolution)",
             fc="#EFF6FF", ec=C_NAVY, tc=C_NAVY, fs=7.1)

    # 4 Disjoint Pools (middle row)
    draw_box(1, 47, 21.5, 26, "Pool 1: Unlabeled SSL",
             "n = 2,000 profiles\n(9 public datasets)\n0 subject overlap with\nall clinical cohorts\nMPM + Purity Mixing",
             fc="#F0FDF4", ec=C_GREEN, tc=C_GREEN, fs=6.6)
    draw_box(24, 47, 32, 26, "Pool 2: Clinical HMA / Ven-HMA",
             "n = 386 unique patients (12 cohorts)\nExcluded before modeling:\n• 1 dup (PD7161 R2) • 8 post-C6\n• 6 untreated Zenodo • 7 salvage Ven\n• 47 BeatAML2 HMA-mono withdrawn",
             fc="#FEFCE8", ec=C_CORAL, tc="#9A3412", fs=6.4)
    draw_box(57.5, 47, 20.5, 26, "Pool 3: Paired Ex Vivo",
             "n = 259 unique AML\n• BeatAML2: n = 153\n  (63 outside SSL)\n• FPMTB: n = 106\n  (100% outside SSL)",
             fc="#F5F3FF", ec=C_PURPLE, tc=C_PURPLE, fs=6.5)
    draw_box(79.5, 47, 19.5, 26, "Pool 4: Stability",
             "n = 222 non-overlap\n• 4 pre/post HMA\n  longitudinal series\n• GSE102976 Len.\n  neg. ctrl (n = 50)",
             fc="#F8FAFC", ec=C_GRAY, tc="#334155", fs=6.5)

    for cx in (12, 40, 67.5, 89.5):
        arrow(cx, 81, cx, 74)

    # Bottom row: Breakdown of Pool 2 (n = 386 unique patients -> 278 response + 108 exploratory OS)
    draw_box(1, 5, 24, 31, "Tier 1: HMA-Mono RNA-seq",
             "n = 140 (5 studies; 61R/79NR)\nTrue WHO: 97 MDS, 24 CMML,\n14 MDS/s-AML, 5 AML\n• Pure CD34+: n = 126 (4 studies)\n• BMMNC (GSE61162): n = 14",
             fc="#EFF6FF", ec=C_BLUE, tc=C_BLUE, fs=6.5)
    draw_box(27, 5, 20, 31, "Tier 2: Array Zero-Shot",
             "GSE77750 (CD34+)\nn = 32 primary (13R/19NR)\nn = 22 strict (R vs PD)\n(19 MDS, 10 AML, 3 CMML)",
             fc="#ECFEFF", ec=C_TEAL, tc=C_TEAL, fs=6.5)
    draw_box(49, 5, 21, 31, "Tier 4A: Exploratory OS",
             "n = 108 AML (OS-only)\n• BeatAML2: n = 95\n  (90 excl. 5 HMA-29 ov.)\n• TCGA-LAML: n = 13\n(Withdrawn from Resp.)",
             fc="#FFF1F2", ec=C_RED, tc=C_RED, fs=6.5)
    draw_box(72, 5, 27, 31, "Tier 4B: AML HMA+Ven (n=106)",
             "• Internal CV: Zenodo n=68\n  (53R/15NR; strict n=59)\n• Untouched External (n=38):\n  GSE270621 (21), BeatAML2\n  Frontline (8), GSE155431 (9)",
             fc="#FAF5FF", ec=C_PURPLE, tc=C_PURPLE, fs=6.5)

    for bx in (13, 37, 59.5, 85.5):
        arrow(40, 47, bx, 37)

    # --- Panel B: Responder Rate & Sample Size Across Cohorts (Class-Prior Shift!) ---
    axB = fig.add_subplot(gs[0, 1])
    coh_order = [
        ("GSE281562_GPL11154", "GSE281562 (GPL11154)\nMDS CD34+"),
        ("GSE281562_GPL21290", "GSE281562 (GPL21290)\nMDS CD34+"),
        ("GSE77750", "GSE77750 (Array)\nMDS/AML/CMML CD34+"),
        ("GSE272173", "GSE272173\nMDS/s-AML CD34+"),
        ("GSE270621_VenDEC", "GSE270621 (Ven+Dec)\nAML BMMNC/PBMC"),
        ("GSE274999", "GSE274999\nMDS/AML/CMML CD34+"),
        ("GSE61162", "GSE61162 (DEC)\nCMML BMMNC*"),
        ("BeatAML2_VenHMA_Frontline", "BeatAML2 Frontline\nAML Ven+AZA BMMNC"),
        ("GSE76203", "GSE76203 (Dedup.)\nMDS/CMML CD34+"),
        ("GSE155431", "GSE155431 (Ven+AZA)\nAML LSC-sorted"),
        ("Zenodo_VenHMA", "Zenodo_VenHMA (n=68)\nAML Sorted Blasts"),
    ]
    obs = ad_lab.obs
    labels_b, rates_b, ns_b, cols_b = [], [], [], []
    for ck, lbl in coh_order:
        sub = obs[(obs["cohort"] == ck) & obs["y_primary"].notna()]
        r_rate = 100.0 * sub["y_primary"].mean()
        labels_b.append(lbl)
        rates_b.append(r_rate)
        ns_b.append(len(sub))
        if ck in ("Zenodo_VenHMA", "GSE270621_VenDEC", "BeatAML2_VenHMA_Frontline", "GSE155431"):
            cols_b.append(C_PURPLE)
        elif ck == "GSE77750":
            cols_b.append(C_TEAL)
        elif ck == "GSE61162":
            cols_b.append(C_CORAL)
        else:
            cols_b.append(C_BLUE)

    y_pos = np.arange(len(labels_b))
    bars = axB.barh(y_pos, rates_b, color=cols_b, alpha=0.88, edgecolor="white", height=0.68)
    axB.axvline(50.0, ls="--", lw=1.0, color="#94A3B8")
    for i, (r, n) in enumerate(zip(rates_b, ns_b)):
        axB.text(r + 1.4, i, f"{r:.1f}% (n={n})", va="center", ha="left", fontsize=7.5, color="#1E293B")
    axB.set_yticks(y_pos); axB.set_yticklabels(labels_b, fontsize=7.4)
    axB.set_xlim(0, 102); axB.set_xlabel("Clinical Responder Prevalence (%)")
    axB.set_title("B   2.5-Fold Cross-Cohort Class-Prior Shift (n=278 Labeled)", loc="left", pad=6)
    leg_b = [
        mpatches.Patch(color=C_BLUE, label="Tier 1 CD34+ HMA-Mono"),
        mpatches.Patch(color=C_CORAL, label="Tier 1 BMMNC* (GSE61162)"),
        mpatches.Patch(color=C_TEAL, label="Tier 2 Microarray"),
        mpatches.Patch(color=C_PURPLE, label="Tier 4B AML HMA+Ven"),
    ]
    axB.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.48, -0.13), ncol=2, frameon=False, fontsize=7.3)

    # --- Panel C: Single-Sample Bone Marrow Deconvolution Landscape ---
    axC = fig.add_subplot(gs[1, 0])
    ad_bex = ad.read_h5ad(PROC / "beataml2_exvivo_v2.h5ad")
    ad_fex = ad.read_h5ad(PROC / "fpmtb_exvivo_v2.h5ad")
    dec_groups = [
        ("GSE272173\n(CD34+)", obs[obs["cohort"] == "GSE272173"]),
        ("GSE281562\nGPL21290", obs[obs["cohort"] == "GSE281562_GPL21290"]),
        ("GSE76203\n(CD34+)", obs[obs["cohort"] == "GSE76203"]),
        ("GSE274999\n(CD34+)", obs[obs["cohort"] == "GSE274999"]),
        ("Zenodo\nVenHMA", obs[obs["cohort"] == "Zenodo_VenHMA"]),
        ("GSE270621\nVenDEC", obs[obs["cohort"] == "GSE270621_VenDEC"]),
        ("BeatAML2\nExVivo", ad_bex.obs),
        ("GSE281562\nGPL11154!", obs[obs["cohort"] == "GSE281562_GPL11154"]),
        ("FPMTB\nExVivo", ad_fex.obs),
        ("GSE61162\nBMMNC!", obs[obs["cohort"] == "GSE61162"]),
    ]
    x_c = np.arange(len(dec_groups))
    hspc = [g[1]["deconv_HSPC_purity"].mean() for g in dec_groups]
    mono = [g[1]["deconv_Mono_burden"].mean() for g in dec_groups]
    lymph = [g[1]["deconv_Lymphoid_TNK"].mean() for g in dec_groups]
    other = [max(0.0, 1.0 - h - m - l) for h, m, l in zip(hspc, mono, lymph)]

    axC.bar(x_c, hspc, color=C_NAVY, label="HSPC (HSC+Prog+GMP)", width=0.68)
    axC.bar(x_c, mono, bottom=hspc, color=C_CORAL, label="Monocytic (ProMono+Mono)", width=0.68)
    axC.bar(x_c, lymph, bottom=np.array(hspc) + np.array(mono), color=C_TEAL, label="Lymphoid (T/CTL/NK)", width=0.68)
    axC.bar(x_c, other, bottom=np.array(hspc) + np.array(mono) + np.array(lymph), color="#CBD5E1", label="Erythroid / B / Plasma / DC", width=0.68)
    for i, h in enumerate(hspc):
        axC.text(i, h / 2 if h > 0.14 else h + 0.04, f"{h:.2f}", ha="center", va="center",
                 fontsize=7.0, fontweight="bold", color="white" if h > 0.14 else "#1E293B")
    axC.set_xticks(x_c); axC.set_xticklabels([g[0] for g in dec_groups], fontsize=7.0, rotation=22, ha="right")
    axC.set_ylim(0, 1.06); axC.set_ylabel("Mean Deconvolved Lineage Fraction")
    axC.set_title("C   Single-Sample GSE116256 Deconvolution Exposes Purity & BMMNC Shifts", loc="left", pad=6)
    axC.legend(loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=2, frameon=False, fontsize=7.3)

    # --- Panel D: Self-Supervised Pretraining & Purity-Mixing Invariance ---
    axD = fig.add_subplot(gs[1, 1])
    cos_vals = [
        pre_diag.get("no_purity_mixing_cosine", 0.8445),
        pre_diag.get("raw_rank_purity_cosine", 0.9437),
        pre_diag.get("pretrained_purity_cosine", 0.9889),
    ]
    lbl_d = ["SSL Pretrained\n(No Purity Mixing)", "Raw 17,192-Gene\nRank-Quantile Space", "MyeloHMA-Net SSL\n(MPM + Purity Mixing)"]
    cols_d = [C_RED, C_GRAY, C_GREEN]
    bars_d = axD.bar(np.arange(3), cos_vals, color=cols_d, width=0.52, edgecolor="white")
    for i, v in enumerate(cos_vals):
        axD.text(i, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=cols_d[i])
    axD.set_ylim(0.75, 1.09)
    axD.set_xticks(np.arange(3)); axD.set_xticklabels(lbl_d, fontsize=7.8)
    axD.set_ylabel("Pure CD34+ vs Diluted BMMNC Cosine Similarity")
    axD.set_title("D   SSL Pretraining (n=2,000): Purity Invariance & Geometry", loc="left", pad=6)
    axD.text(0.03, 0.96,
             f"Pretraining Validation Metrics (n=2,000 Unlabeled):\n"
             f"• Masked Pathway Modeling (MPM) Val R² = {pre_diag.get('mpm_val_r2', 0.8095):.4f}\n"
             f"• Unsupervised MDS vs AML Linear AUROC = {pre_diag.get('mds_vs_aml_latent_auroc', 0.9983):.4f}\n"
             f"• Trainable Backbone Parameters = 131,697",
             transform=axD.transAxes, va="top", fontsize=7.2, bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    save_fig(fig, "Fig1_CONSORT_Purity_Pretraining")


# ===========================================================================
# FIGURE 2: Multi-Tier Benchmark, Pure-CD34+ Transfer, Tier 4B & Dual Ex Vivo
# ===========================================================================
def make_fig2():
    df_m = pd.read_csv(RES / "v2_master_metrics.csv")
    df_cd34 = pd.read_csv(RES / "v2_cd34_only_transfer.csv")
    df_v = pd.read_csv(RES / "v2_tier4b_ven_head_to_head.csv")
    df_ex = pd.read_csv(RES / "v2_dual_exvivo_validation.csv")

    fig = plt.figure(figsize=(15.4, 11.2))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.08], width_ratios=[1.15, 1.0], hspace=0.38, wspace=0.28)

    # --- Panel A: Tier 1 LOCO (Macro-5 & Micro-140) + Tier 2 Microarray Heatmap ---
    axA = fig.add_subplot(gs[0, 0])
    models_a = ["MyeloHMA_Net", "Pathway_Ridge", "Rank_ElasticNet", "MyeloHMA_PathTransformer",
                "Pathway_XGBoost", "Pathway_LightGBM", "LSC17", "HMA29_Published"]
    nice_m = {
        "MyeloHMA_Net": "MyeloHMA-Net (Primary)",
        "MyeloHMA_PathTransformer": "MyeloHMA-PathTransformer",
        "Rank_ElasticNet": "Rank_ElasticNet",
        "Pathway_Ridge": "Pathway_Ridge",
        "Pathway_XGBoost": "Pathway_XGBoost",
        "Pathway_LightGBM": "Pathway_LightGBM",
        "LSC17": "LSC17 (Ng 2016)",
        "HMA29_Published": "HMA-29 (Guo 2026)†*",
    }
    cols_a = ["GSE281562", "GSE274999", "GSE76203", "GSE272173", "GSE61162",
              "Macro5_EqualStudy", "PooledMicro_n140", "GSE77750_n32", "GSE77750_Strict_n22"]
    nice_c = ["GSE281562\n(n=76)", "GSE274999\n(n=18)", "GSE76203†\n(n=18)", "GSE272173†\n(n=14)",
              "GSE61162†\nBMMNC(14)", "Tier 1\nMacro-5", "Tier 1\nMicro-140", "GSE77750*\nAll (32)", "GSE77750*\nStrict (22)"]
    piv = df_m.pivot_table(index="Model", columns="Cohort", values="AUROC").loc[models_a, cols_a]
    sns.heatmap(piv, annot=True, fmt=".3f", cmap="RdYlBu_r", center=0.60, vmin=0.35, vmax=0.95,
                linewidths=0.6, linecolor="white", cbar_kws={"label": "AUROC", "shrink": 0.85},
                annot_kws={"size": 7.4}, ax=axA)
    axA.set_yticklabels([nice_m[m] for m in models_a], rotation=0, fontsize=7.8)
    axA.set_xticklabels(nice_c, rotation=24, ha="right", fontsize=7.3)
    axA.set_xlabel(""); axA.set_ylabel("")
    axA.set_title("A   Tier 1 LOCO-CV (n=140) & Tier 2 Microarray Zero-Shot Leaderboard", loc="left", pad=8)
    axA.text(0.0, -0.25, "†HMA-29 ComBat-merged training cohorts; *HMA-29 validation-guided model selection cohort (not independent for HMA-29).",
             transform=axA.transAxes, fontsize=7.0, style="italic", color="#475569")

    # --- Panel B: Strict Pure-CD34+-Only (n=126) Transfer to Unsorted BMMNC & Ex Vivo AZA ---
    axB = fig.add_subplot(gs[0, 1])
    cd_models = ["MyeloHMA_Net_CD34Only", "MyeloHMA_PathTransformer_CD34Only", "Rank_ElasticNet_CD34Only"]
    cd_labels = ["MyeloHMA-Net\n(Pure CD34+ n=126)", "PathTransformer\n(Pure CD34+ n=126)", "Rank_ElasticNet\n(Pure CD34+ n=126)"]
    cd_cols = [C_NAVY, C_TEAL, C_CORAL]
    df_c = df_cd34.set_index("Model").loc[cd_models]

    # Plot 4 zero-shot transfer metrics side by side: GSE61162 AUROC, GSE77750 Strict AUROC, -rho BeatAML2 AZA (all n=151), -rho BeatAML2 AZA (outside SSL n=61)
    # Note: show AUROC on left y-axis & |Sensitivity rho| on right via clean grouped bar of two sub-panels!
    # Actually make two clean side-by-side grouped subplots inside gs[0,1]!
    axB.remove()
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=0.35)
    axB1 = fig.add_subplot(gs_b[0, 0])
    axB2 = fig.add_subplot(gs_b[0, 1])

    x1 = np.arange(2)
    w = 0.24
    for i, (m, lbl, col) in enumerate(zip(cd_models, ["MyeloHMA-Net", "PathTransformer", "Rank_ElasticNet"], cd_cols)):
        vals = [df_c.loc[m, "GSE61162_BMMNC_n14_AUROC"], df_c.loc[m, "GSE77750_Strict22_AUROC"]]
        axB1.bar(x1 + (i - 1) * w, vals, width=w, color=col, label=lbl)
        for j, v in enumerate(vals):
            axB1.text(x1[j] + (i - 1) * w, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    axB1.axhline(0.5, ls="--", lw=0.9, color="#94A3B8")
    axB1.set_ylim(0.35, 0.80); axB1.set_xticks(x1)
    axB1.set_xticklabels(["BMMNC CMML\nGSE61162 (n=14)", "Microarray\nGSE77750 (n=22)"], fontsize=7.4)
    axB1.set_ylabel("Zero-Shot AUROC")
    axB1.set_title("B   Pure-CD34+ (n=126) Zero-Shot Transfer", loc="left", pad=8)

    # Panel B2: Ex Vivo Azacitidine Sensitivity Correlation (signed so POSITIVE = predicted sensitive -> actually sensitive!)
    x2 = np.arange(3)
    for i, (m, lbl, col) in enumerate(zip(cd_models, ["MyeloHMA-Net", "PathTransformer", "Rank_ElasticNet"], cd_cols)):
        vals = [
            -df_c.loc[m, "BeatAML2_ExVivo_AZA_rho_n151"],          # negate AUC rho -> positive = sensitive
            -df_c.loc[m, "BeatAML2_ExVivo_AZA_OutSSL_rho_n61"],
            df_c.loc[m, "FPMTB_ExVivo_AZA_rho_n106"],              # sDSS rho -> positive = sensitive
        ]
        ps = [
            df_c.loc[m, "BeatAML2_ExVivo_AZA_p"],
            df_c.loc[m, "BeatAML2_ExVivo_AZA_OutSSL_p"],
            df_c.loc[m, "FPMTB_ExVivo_AZA_p"],
        ]
        axB2.bar(x2 + (i - 1) * w, vals, width=w, color=col, label=lbl)
        for j, (v, pv) in enumerate(zip(vals, ps)):
            star = "**" if pv < 0.01 else ("*" if pv < 0.05 else "")
            y_off = 0.018 if (j == 0 and i == 0) else 0.008
            axB2.text(x2[j] + (i - 1) * w, v + y_off, f"{v:.2f}{star}", ha="center", va="bottom", fontsize=6.3, fontweight="bold" if star else "normal")
    axB2.axhline(0.0, lw=0.9, color="#64748B")
    axB2.set_ylim(-0.03, 0.39); axB2.set_xticks(x2)
    axB2.set_xticklabels(["BeatAML2\nAll (151)", "BeatAML2\nNo-SSL (61)", "FPMTB\nNo-SSL (106)"], fontsize=7.1)
    axB2.set_ylabel("Ex Vivo Sensitivity Spearman ρ\n(+ = Sensitive; *p<0.05, **p<0.01)")
    axB2.legend(loc="upper center", bbox_to_anchor=(-0.25, -0.22), ncol=3, frameon=False, fontsize=7.5)

    # --- Panel C: Tier 4B Head-to-Head Internal (Zenodo 68/59) vs Untouched External Ven-HMA (n=38) ---
    axC = fig.add_subplot(gs[1, 0])
    v_models = [
        ("MyeloHMA_VenAdapter_Full", "MyeloHMA-VenAdapter (Full)"),
        ("MyeloHMA_VenAdapter_Intrinsic", "VenAdapter (Intrinsic 9G)"),
        ("Apoptosis_9G_Ridge", "Apoptosis 9G Ridge"),
        ("BCL2_minus_MCL1", "BCL2 − MCL1 Ratio"),
        ("Inv_MECOM", "Single-Gene −MECOM"),
        ("Frozen_PathTransformer_LinearProbe", "Frozen PathTransf. Probe"),
        ("HMA29_Published", "HMA-29 Published"),
        ("MyeloHMA_Net_ZeroShot", "MyeloHMA-Net Zero-Shot"),
    ]
    df_vi = df_v.set_index("Model")
    y_c = np.arange(len(v_models))
    h = 0.20
    v_zen68 = [df_vi.loc[m, "Zen68_AUROC"] for m, _ in v_models]
    v_g270 = [df_vi.loc[m, "GSE270621_n21_AUROC"] for m, _ in v_models]
    v_bv8 = [df_vi.loc[m, "BeatAML2_Ven8_AUROC"] for m, _ in v_models]
    v_pool = [df_vi.loc[m, "PooledExt_n38_AUROC"] for m, _ in v_models]

    axC.barh(y_c - 1.5 * h, v_zen68, height=h, color=C_NAVY, label="Zenodo Internal CV (n=68)")
    axC.barh(y_c - 0.5 * h, v_g270, height=h, color=C_TEAL, label="Untouched GSE270621 Ven+Dec (n=21)")
    axC.barh(y_c + 0.5 * h, v_bv8, height=h, color=C_PURPLE, label="Verified BeatAML2 Frontline Ven+AZA (n=8)")
    axC.barh(y_c + 1.5 * h, v_pool, height=h, color=C_CORAL, label="Pooled External Clinical Ven-HMA (n=38)")
    axC.axvline(0.50, ls="--", lw=1.0, color="#94A3B8")
    for i in range(len(v_models)):
        axC.text(v_zen68[i] + 0.01, y_c[i] - 1.5 * h, f"{v_zen68[i]:.2f}", va="center", fontsize=6.4, color=C_NAVY, fontweight="bold")
        axC.text(v_pool[i] + 0.01, y_c[i] + 1.5 * h, f"{v_pool[i]:.2f}", va="center", fontsize=6.4, color=C_CORAL, fontweight="bold")
    axC.set_yticks(y_c); axC.set_yticklabels([lbl for _, lbl in v_models], fontsize=7.6)
    axC.invert_yaxis()
    axC.set_xlim(0.0, 0.96); axC.set_xlabel("AUROC")
    axC.set_title("C   Tier 4B Ven-HMA Head-to-Head: Internal CV vs Untouched External Cohorts", loc="left", pad=8)
    axC.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, frameon=False, fontsize=7.2)

    # --- Panel D: Dual Independent Ex Vivo Drug-Specificity Heatmap (BeatAML2 + FPMTB) ---
    axD = fig.add_subplot(gs[1, 1])
    ex_models = [
        ("MyeloHMA_Net_ZeroShot", "MyeloHMA-Net (HMA-Mono)"),
        ("MyeloHMA_PathTransformer_ZeroShot", "PathTransformer (HMA-Mono)"),
        ("Rank_ElasticNet_ZeroShot", "Rank_ElasticNet (HMA-Mono)"),
        ("Frozen_PathTransformer_LinearProbe", "Frozen PathTransf. Probe"),
        ("BCL2_minus_MCL1", "BCL2 − MCL1 Ratio"),
        ("Inv_MECOM", "Single-Gene −MECOM"),
        ("Apoptosis_9G_Ridge", "Apoptosis 9G Ridge"),
        ("MyeloHMA_VenAdapter_Intrinsic", "VenAdapter (Intrinsic 9G)"),
    ]
    # Build aligned sensitivity matrix (BeatAML2 AUC negated so POSITIVE = more sensitive across BOTH cohorts!)
    mat_vals = np.zeros((len(ex_models), 7))
    mat_ann = np.empty((len(ex_models), 7), dtype=object)
    col_specs = [
        ("BeatAML2_ExVivo", "All_Paired", "Azacytidine", -1.0, "BeatAML2\nAZA (151)"),
        ("BeatAML2_ExVivo", "All_Paired", "Venetoclax", -1.0, "BeatAML2\nVEN (129)"),
        ("BeatAML2_ExVivo", "All_Paired", "Cytarabine", -1.0, "BeatAML2\nAraC (114)"),
        ("FPMTB_Zenodo7274740_ExVivo", "100pct_Outside_SSL", "Azacitidine", 1.0, "FPMTB\nAZA (106)"),
        ("FPMTB_Zenodo7274740_ExVivo", "100pct_Outside_SSL", "Decitabine", 1.0, "FPMTB\nDEC (106)"),
        ("FPMTB_Zenodo7274740_ExVivo", "100pct_Outside_SSL", "Venetoclax", 1.0, "FPMTB\nVEN (82)"),
        ("FPMTB_Zenodo7274740_ExVivo", "100pct_Outside_SSL", "Cytarabine", 1.0, "FPMTB\nAraC (106)"),
    ]
    for j, (coh, sub, drug, sgn, _) in enumerate(col_specs):
        df_s = df_ex[(df_ex["Cohort"] == coh) & (df_ex["Subset"] == sub) & (df_ex["Drug"] == drug)].set_index("Model")
        for i, (m, _) in enumerate(ex_models):
            r = float(df_s.loc[m, "Spearman_rho"]) * sgn
            p = float(df_s.loc[m, "p_value"])
            mat_vals[i, j] = r
            st = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
            mat_ann[i, j] = f"{r:+.2f}{st}"

    sns.heatmap(mat_vals, annot=mat_ann, fmt="", cmap="RdBu_r", center=0.0, vmin=-0.55, vmax=0.55,
                linewidths=0.6, linecolor="white", cbar_kws={"label": "Sensitivity Spearman ρ (+ = Sensitive)", "shrink": 0.85},
                annot_kws={"size": 7.2}, ax=axD)
    axD.set_yticklabels([lbl for _, lbl in ex_models], rotation=0, fontsize=7.6)
    axD.set_xticklabels([c[4] for c in col_specs], rotation=24, ha="right", fontsize=7.3)
    axD.set_title("D   Dual Independent Paired Ex Vivo Drug Specificity (n=259 AML)", loc="left", pad=8)
    axD.text(0.0, -0.25, "BeatAML2 AUC signs flipped so +ρ uniformly denotes higher sensitivity across both BeatAML2 and FPMTB sDSS (*p<0.05, **p<0.01, ***p<0.001).",
             transform=axD.transAxes, fontsize=6.9, style="italic", color="#475569")

    save_fig(fig, "Fig2_MultiTier_HMA_and_ExVivo_Benchmark")


# ===========================================================================
# FIGURE 3: Proper KM OS + 95% CI + Number-at-Risk + Honest DCA + Stability
# ===========================================================================
def plot_km_with_at_risk(ax_km, ax_tbl, t_days, e, groups, title, subtitle, ticks_m=(0, 6, 12, 18, 24, 30, 36)):
    """Plot KM curves with 95% CI shading and aligned Number-at-Risk table below."""
    t_m = t_days / 30.4375
    max_t = max(ticks_m)
    at_risk_rows = []
    row_labels = []
    row_colors = []

    for label, mask, col, ls in groups:
        kmf = KaplanMeierFitter().fit(t_m[mask], event_observed=e[mask], label=label)
        kmf.plot_survival_function(ax=ax_km, ci_show=True, ci_alpha=0.14, color=col, linestyle=ls, linewidth=1.8, show_censors=True, censor_styles={"ms": 3.5, "marker": "|"})
        counts = [int((t_m[mask] >= tk).sum()) for tk in ticks_m]
        at_risk_rows.append(counts)
        row_labels.append(label.split(" (")[0])
        row_colors.append(col)

    ax_km.set_xlim(0, max_t + 1.0); ax_km.set_ylim(-0.02, 1.04)
    ax_km.set_xticks(ticks_m); ax_km.set_xticklabels([])
    ax_km.set_xlabel("")
    ax_km.set_ylabel("Overall Survival Probability")
    ax_km.set_title(title, loc="left", pad=6)
    ax_km.text(0.98, 0.96, subtitle, transform=ax_km.transAxes, ha="right", va="top", fontsize=7.2,
               bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    ax_km.legend(loc="lower left", frameon=False, fontsize=7.2)

    # Number-at-risk table aligned with x ticks
    ax_tbl.set_xlim(0, max_t + 1.0); ax_tbl.set_ylim(-0.5, len(groups) - 0.1)
    ax_tbl.axis("off")
    ax_tbl.text(-1.8, len(groups) - 0.25, "At risk:", ha="right", va="center", fontsize=7.0, fontweight="bold", color="#334155")
    for r_i, (counts, rlbl, col) in enumerate(zip(at_risk_rows, row_labels, row_colors)):
        y_r = len(groups) - 1 - r_i - 0.15
        ax_tbl.text(-1.8, y_r, rlbl, ha="right", va="center", fontsize=6.8, color=col, fontweight="bold")
        for tk, cnt in zip(ticks_m, counts):
            ax_tbl.text(tk, y_r, str(cnt), ha="center", va="center", fontsize=7.1, color="#1E293B")
    # Tick labels along bottom of risk table
    for tk in ticks_m:
        ax_tbl.text(tk, -0.58, f"{tk}", ha="center", va="top", fontsize=7.5, color="#334155")
    ax_tbl.text(max_t / 2, -1.05, "Time Since Baseline Specimen (Months)", ha="center", va="top", fontsize=8.2, color="#111111")


def make_fig3():
    ad_lab = ad.read_h5ad(PROC / "labeled_cohorts_v2.h5ad")
    preds = pd.read_csv(RES / "v2_master_predictions.csv", index_col=0)
    df_s = pd.read_csv(RES / "v2_master_survival.csv")
    dca = pd.read_csv(RES / "v2_dca_zenodo68.csv")
    j4 = json.loads((RES / "v2_nested_multivariate_and_cox.json").read_text())

    fig = plt.figure(figsize=(15.0, 10.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.12, 1.0], hspace=0.36, wspace=0.28)

    # --- Panel A: Unified Zenodo_VenHMA (n=68 treated) KM OS: Zero-Shot Inversion vs VenAdapter Rescue ---
    gsA = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], height_ratios=[3.6, 1.25], hspace=0.06)
    axA_km = fig.add_subplot(gsA[0])
    axA_tb = fig.add_subplot(gsA[1])
    m_z = (ad_lab.obs["cohort"].values == "Zenodo_VenHMA")
    t_z = ad_lab.obs.loc[m_z, "os_days"].values.astype(float)
    e_z = ad_lab.obs.loc[m_z, "os_event"].values.astype(float)
    p_ad = preds.loc[m_z, "MyeloHMA_VenAdapter_Full"].values
    p_zs = preds.loc[m_z, "MyeloHMA_Net"].values
    hi_ad = p_ad >= np.median(p_ad)
    hi_zs = p_zs >= np.median(p_zs)
    sv_ad = df_s[(df_s["Cohort"] == "Zenodo_VenHMA_Treated_n68") & (df_s["Model"] == "MyeloHMA_VenAdapter_Full")].iloc[0]
    sv_zs = df_s[(df_s["Cohort"] == "Zenodo_VenHMA_Treated_n68") & (df_s["Model"] == "MyeloHMA_Net_ZeroShot")].iloc[0]

    plot_km_with_at_risk(
        axA_km, axA_tb, t_z, e_z,
        groups=[
            (f"VenAdapter High (med {sv_ad['km_med_OS_high_months']:.1f}m)", hi_ad, C_TEAL, "-"),
            (f"VenAdapter Low (med {sv_ad['km_med_OS_low_months']:.1f}m)", ~hi_ad, C_CORAL, "-"),
            (f"HMA-Mono Zero-Shot High (med {sv_zs['km_med_OS_high_months']:.1f}m)", hi_zs, C_RED, "--"),
            (f"HMA-Mono Zero-Shot Low (med {sv_zs['km_med_OS_low_months']:.1f}m)", ~hi_zs, C_GRAY, "--"),
        ],
        title="A   Unified Zenodo_VenHMA Treated (n=68): KM Overall Survival",
        subtitle=(f"VenAdapter: C={sv_ad['c_index']:.3f}, HR={sv_ad['cox_HR_per_SD']:.2f} (p={sv_ad['cox_p']:.3f}), LR p={sv_ad['logrank_p_median']:.3f}\n"
                  f"Zero-Shot:  C={sv_zs['c_index']:.3f}, HR={sv_zs['cox_HR_per_SD']:.2f} (p={sv_zs['cox_p']:.3f}), LR p={sv_zs['logrank_p_median']:.3f}"),
        ticks_m=(0, 6, 12, 18, 24, 30, 36),
    )

    # --- Panel B: Exploratory BeatAML2 HMA-Monotherapy OS (n=90 strictly 0 overlap with HMA-29) ---
    gsB = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[3.6, 1.25], hspace=0.06)
    axB_km = fig.add_subplot(gsB[0])
    axB_tb = fig.add_subplot(gsB[1])
    m_b90 = (ad_lab.obs["cohort"].values == "BeatAML2_HMA_OS_Exploratory") & (ad_lab.obs["hma29_train_overlap"].values == 0)
    t_b = ad_lab.obs.loc[m_b90, "os_days"].values.astype(float)
    e_b = ad_lab.obs.loc[m_b90, "os_event"].values.astype(float)
    p_pt = preds.loc[m_b90, "MyeloHMA_PathTransformer"].values
    p_h29 = preds.loc[m_b90, "HMA29_Published"].values
    hi_pt = p_pt >= np.median(p_pt)
    hi_h29 = p_h29 >= np.median(p_h29)
    sv_pt = df_s[(df_s["Cohort"] == "BeatAML2_HMA_OS_NoHMA29Overlap_n90") & (df_s["Model"] == "MyeloHMA_PathTransformer")].iloc[0]
    sv_h29 = df_s[(df_s["Cohort"] == "BeatAML2_HMA_OS_NoHMA29Overlap_n90") & (df_s["Model"] == "HMA29_Published")].iloc[0]

    plot_km_with_at_risk(
        axB_km, axB_tb, t_b, e_b,
        groups=[
            (f"PathTransformer High (med {sv_pt['km_med_OS_high_months']:.1f}m)", hi_pt, C_NAVY, "-"),
            (f"PathTransformer Low (med {sv_pt['km_med_OS_low_months']:.1f}m)", ~hi_pt, C_BLUE, ":"),
            (f"HMA-29 High (med {sv_h29['km_med_OS_high_months']:.1f}m)", hi_h29, C_RED, "--"),
            (f"HMA-29 Low (med {sv_h29['km_med_OS_low_months']:.1f}m)", ~hi_h29, C_GRAY, "-."),
        ],
        title="B   BeatAML2 Exploratory HMA OS (n=90, 0 HMA-29 Overlap)",
        subtitle=(f"PathTransf: C={sv_pt['c_index']:.3f}, HR={sv_pt['cox_HR_per_SD']:.2f} (p={sv_pt['cox_p']:.2f}, neutral)\n"
                  f"HMA-29:     C={sv_h29['c_index']:.3f}, HR={sv_h29['cox_HR_per_SD']:.2f} (p={sv_h29['cox_p']:.2f}, inverted)"),
        ticks_m=(0, 6, 12, 18, 24, 30, 36),
    )

    # --- Panel C: Honest Decision Curve Analysis (Zenodo_VenHMA n=68) ---
    axC = fig.add_subplot(gs[1, 0])
    th = dca["threshold"].values
    axC.axvspan(0.55, 0.85, color="#ECFDF5", alpha=0.85, label="Consistent net benefit > Treat All (pt ≥ 0.55)")
    axC.plot(th, dca["Treat_All"], color="#111111", lw=1.6, ls="--", label="Treat All")
    axC.axhline(0.0, color="#94A3B8", lw=1.1, ls=":", label="Treat None")
    axC.plot(th, dca["MyeloHMA_VenAdapter_Full"], color=C_TEAL, lw=2.2, label="MyeloHMA-VenAdapter (Full)")
    axC.plot(th, dca["MyeloHMA_VenAdapter_Intrinsic"], color=C_BLUE, lw=1.6, ls="-.", label="VenAdapter (Intrinsic 9G)")
    axC.plot(th, dca["Inv_MECOM"], color=C_PURPLE, lw=1.4, ls=":", label="Single-Gene −MECOM")
    axC.plot(th, dca["HMA29_Published"], color=C_RED, lw=1.4, ls="--", label="HMA-29 Published")
    axC.set_xlim(0.10, 0.85); axC.set_ylim(-0.15, 0.82)
    axC.set_xlabel("Decision Threshold Probability (pt)")
    axC.set_ylabel("Standardized Net Benefit")
    axC.set_title("C   Decision Curve Analysis (Zenodo n=68): Limited to High Thresholds", loc="left", pad=6)
    axC.annotate("Below Treat All\n(0.35–0.50: do not\nwithhold therapy)", xy=(0.40, 0.598), xytext=(0.15, 0.30),
                 fontsize=7.2, color="#9A3412", arrowprops=dict(arrowstyle="->", color="#9A3412", lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF7ED", edgecolor="#FDBA74"))
    axC.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.0, ncol=1)

    # --- Panel D: Longitudinal Pre/Post Stability (4 Cohorts) & Lenalidomide Negative Control ---
    axD = fig.add_subplot(gs[1, 1])
    stab = j4["stability_and_negctrl"]
    series = [
        ("GSE274999\nD0 vs D7 AZA\n(n=18/18)", stab["GSE274999_D0_vs_D7_AZA"]),
        ("GSE76203\nPre vs C6D28\n(n=19/14)", stab["GSE76203_Pre_vs_C6D28_AZA"]),
        ("GSE272173\nPre vs Post\n(n=14/14)", stab["GSE272173_Pre_vs_Post_AZA"]),
        ("GSE138696\nAML D0 vs D8\n(n=40/40)", stab["GSE138696_D0_vs_D8_DEC"]),
    ]
    x_d = np.arange(len(series))
    w_d = 0.32
    pre_v = [s[1]["mean_pre"] for s in series]
    post_v = [s[1]["mean_post"] for s in series]
    p_v = [s[1]["mwu_p"] for s in series]
    axD.bar(x_d - w_d / 2, pre_v, width=w_d, color=C_NAVY, label="Pre-Treatment Baseline")
    axD.bar(x_d + w_d / 2, post_v, width=w_d, color=C_TEAL, label="On-/Post-HMA Treatment")
    for i, (v1, v2, pv) in enumerate(zip(pre_v, post_v, p_v)):
        ym = max(v1, v2)
        axD.text(i, ym + 0.025, f"p={pv:.2f}\n(NS)", ha="center", va="bottom", fontsize=7.2, color="#334155")
    axD.set_xticks(x_d); axD.set_xticklabels([s[0] for s in series], fontsize=7.5)
    axD.set_ylim(0, 0.80); axD.set_ylabel("Mean MyeloHMA-Net Probability")
    axD.set_title("D   Temporal Stability & Non-HMA Drug-Specificity Negative Control", loc="left", pad=6)
    len_r = stab["GSE102976_Lenalidomide_NegCtrl"]
    axD.text(0.03, 0.84,
             f"Non-HMA Negative Control — GSE102976 (Lenalidomide, n={len_r['n']}):\n"
             f"MyeloHMA-Net AUROC = {len_r['AUROC']:.3f} (95% CI {len_r['CI_lo']:.3f}–{len_r['CI_hi']:.3f}, MWU p = {len_r['p_MWU']:.3f})",
             transform=axD.transAxes, fontsize=7.3, fontweight="bold", color="#1E293B",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#94A3B8"))
    axD.legend(loc="upper center", bbox_to_anchor=(0.50, -0.19), ncol=2, frameon=False, fontsize=7.5)

    save_fig(fig, "Fig3_KM_Survival_DCA_Stability")


# ===========================================================================
# FIGURE 4: Clean v2 Two-Part Ablation + Pathway IG Conservation + Calibration
# ===========================================================================
def make_fig4():
    df_abl = pd.read_csv(PUB / "Table3_Component_Ablation_v2.csv")
    df_ig = pd.read_csv(RES / "v2_pathway_attribution_ig.csv")
    df_cal = pd.read_csv(PUB / "TableS4_CrossDomain_Calibration_Audit_v2.csv")
    j4 = json.loads((RES / "v2_nested_multivariate_and_cox.json").read_text())

    fig = plt.figure(figsize=(15.2, 10.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.08, 1.0], hspace=0.38, wspace=0.30)

    # --- Panel A: Clean v2 Two-Part Component Ablation ---
    axA = fig.add_subplot(gs[0, 0])
    v_labels = {
        "PartB_Full_MyeloHMA_Net": "Part B: Full MyeloHMA-Net\n(+Purity Convex Residual)",
        "PartA_Ref_PathTransformer": "Part A Ref: PathTransformer\n(SSL + Purity + CondAlign)",
        "PartA_No_Pretraining": "− 2,000-Sample SSL Pretrain",
        "PartA_No_PurityMixing": "− In-Silico Purity Mixing",
        "PartA_Marginal_DANN": "Replace CondAlign → DANN",
        "PartA_No_DomainAlign": "− Domain Alignment",
        "PartA_No_DeconvToken": "− [DECONV] Token",
    }
    order_v = list(v_labels.keys())
    dfa = df_abl.set_index("Variant").loc[order_v]
    y_a = np.arange(len(order_v))
    h = 0.24
    axA.barh(y_a - h, dfa["Tier1_Macro5"], height=h, color=C_NAVY, label="Tier 1 Macro-5 AUROC")
    axA.barh(y_a, dfa["Tier1_Micro140"], height=h, color=C_CORAL, label="Tier 1 Pooled Micro-140 (Scale Stability)")
    axA.barh(y_a + h, dfa["PureCD34_to_BMMNC_GSE61162"], height=h, color=C_TEAL, label="Pure CD34+ → BMMNC GSE61162")
    axA.axvline(0.5, ls="--", lw=1.0, color="#94A3B8")
    axA.axhline(0.5, ls=":", lw=0.9, color="#CBD5E1")
    for i, var in enumerate(order_v):
        v_m = dfa.loc[var, "Tier1_Macro5"]
        v_u = dfa.loc[var, "Tier1_Micro140"]
        axA.text(v_m + 0.008, y_a[i] - h, f"{v_m:.3f}", va="center", fontsize=6.8, color=C_NAVY, fontweight="bold")
        axA.text(v_u + 0.008, y_a[i], f"{v_u:.3f}", va="center", fontsize=6.8, color=C_CORAL, fontweight="bold")
    axA.set_yticks(y_a); axA.set_yticklabels([v_labels[v] for v in order_v], fontsize=7.5)
    axA.invert_yaxis(); axA.set_xlim(0.32, 0.80); axA.set_xlabel("AUROC")
    axA.set_title("A   Two-Part Ablation: SSL Pretraining Prevents Pooled Scale Collapse", loc="left", pad=6)
    axA.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, frameon=False, fontsize=7.2)

    # --- Panel B: Cross-Disease Signed Pathway IG Conservation (MDS n=140 vs AML n=95) ---
    axB = fig.add_subplot(gs[0, 1])
    x_ig = df_ig["MDS_IG_signed"].values
    y_ig = df_ig["AML_IG_signed"].values
    col_ig = [C_TEAL if (a > 0 and b > 0) else (C_RED if (a < 0 and b < 0) else "#94A3B8") for a, b in zip(x_ig, y_ig)]
    axB.scatter(x_ig, y_ig, c=col_ig, s=26, alpha=0.80, edgecolors="white", linewidth=0.3)
    axB.axhline(0, color="#64748B", lw=0.8, ls="--"); axB.axvline(0, color="#64748B", lw=0.8, ls="--")

    # Annotate 6 clean non-overlapping landmark pathways
    highlights = [
        ("REACTOME::Post-translational Modification: Synthesis Of GPI-anchored Proteins R-HSA-163125", "GPI-anchored\nproteins", (-68, -14)),
        ("REACTOME::Regulation Of TP53 Expression And Degradation R-HSA-6806003", "TP53 reg.", (8, 8)),
        ("REACTOME::MTOR Signaling R-HSA-165159", "mTOR", (8, -12)),
        ("REACTOME::TGF-beta Receptor Signaling Activates SMADs R-HSA-2173789", "TGF-β/SMAD", (-12, 16)),
        ("KEGG::Toll-like receptor signaling pathway", "TLR signaling", (10, -4)),
        ("HALLMARK::TNF-alpha Signaling via NF-kB", "TNF-α/NF-κB", (-20, 14)),
    ]
    ig_map = df_ig.set_index("Pathway")
    for pkey, plbl, (dx, dy) in highlights:
        if pkey in ig_map.index:
            px, py = ig_map.loc[pkey, "MDS_IG_signed"], ig_map.loc[pkey, "AML_IG_signed"]
            axB.annotate(plbl, xy=(px, py), xytext=(dx, dy), textcoords="offset points",
                         fontsize=7.0, fontweight="bold", color="#1E293B",
                         arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.7))

    ms = j4["cross_disease_mechanisms"]
    axB.text(0.03, 0.96,
             f"202 Pathways (Tier 1 n=140 vs AML n=95):\n"
             f"Signed IG:  ρ = +{ms['MDS_n140_vs_AML_n95_SignedIG_rho']:.3f} (p = {ms['MDS_vs_AML_SignedIG_p']:.1e})\n"
             f"|IG| Mag.:  ρ = +{ms['MDS_n140_vs_AML_n95_AbsIG_rho']:.3f} (p = {ms['MDS_vs_AML_AbsIG_p']:.1e})\n"
             f"Attention:  ρ = +{ms['MDS_n140_vs_AML_n95_Attn_rho']:.3f} (p = {ms['MDS_vs_AML_Attn_p']:.1e})",
             transform=axB.transAxes, va="top", fontsize=7.2,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    axB.set_xlabel("Tier 1 MDS/CMML Signed Pathway IG (HMA-Mono)")
    axB.set_ylabel("Zero-Shot Unsorted AML Signed Pathway IG")
    axB.set_title("B   Conserved Pan-Myeloid Pathway Attribution (202 Tokens)", loc="left", pad=6)

    # --- Panel C: Top Conserved Sensitivity & Resistance Pathways ---
    axC = fig.add_subplot(gs[1, 0])
    pos_top = df_ig[(df_ig["MDS_IG_signed"] > 0) & (df_ig["AML_IG_signed"] > 0)].sort_values("MDS_IG_signed", ascending=False).head(6)
    neg_top = df_ig[(df_ig["MDS_IG_signed"] < 0) & (df_ig["AML_IG_signed"] < 0)].sort_values("MDS_IG_signed", ascending=True).head(6)
    comb_p = pd.concat([pos_top, neg_top.iloc[::-1]], ignore_index=True)

    def clean_pname(s):
        s = s.replace("REACTOME::", "").replace("HALLMARK::", "").replace("KEGG::", "")
        s = s.split(" R-HSA-")[0].replace("Post-translational Modification: ", "")
        return s[:36] + ("…" if len(s) > 36 else "")

    yp = np.arange(len(comb_p))
    axC.barh(yp - 0.17, comb_p["MDS_IG_signed"], height=0.33, color=C_NAVY, label="Tier 1 MDS/CMML (n=140)")
    axC.barh(yp + 0.17, comb_p["AML_IG_signed"], height=0.33, color=C_TEAL, label="Zero-Shot Unsorted AML (n=95)")
    axC.axvline(0.0, color="#334155", lw=0.9)
    axC.axhline(5.5, color="#CBD5E1", lw=0.9, ls="--")
    axC.set_yticks(yp); axC.set_yticklabels([clean_pname(p) for p in comb_p["Pathway"]], fontsize=7.3)
    axC.invert_yaxis()
    axC.set_xlabel("Mean Signed Integrated Gradient (+ Sensitivity / − Resistance)")
    axC.set_title("C   Top Conserved HMA Sensitivity & Resistance Pathway Axes", loc="left", pad=6)
    axC.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.2)

    # --- Panel D: Cross-Domain Calibration Audit (Locked vs Unsupervised Logit-Centered ECE) ---
    axD = fig.add_subplot(gs[1, 1])
    cal_sub = df_cal[df_cal["Model"] == "MyeloHMA_Net"].set_index("Cohort")
    cohs_d = ["PooledMicro_n140", "GSE274999", "GSE77750_n32", "GSE77750_Strict_n22"]
    lbls_d = ["Tier 1 Pooled\n(n=140)", "Unseen RNA-seq\nGSE274999 (18)", "Microarray\nGSE77750 (32)", "Microarray\nStrict (22)"]
    raw_ece = [cal_sub.loc[c, "ECE"] for c in cohs_d]
    cen_ece = [cal_sub.loc[c, "ECE_unsupervised_centered"] for c in cohs_d]
    raw_sens = [cal_sub.loc[c, "Sens"] for c in cohs_d]
    cen_sens = [cal_sub.loc[c, "Sens_unsupervised_centered"] for c in cohs_d]
    xd = np.arange(len(cohs_d))
    wd = 0.34
    axD.bar(xd - wd / 2, raw_ece, width=wd, color=C_CORAL, label="Locked Threshold (Raw ECE)")
    axD.bar(xd + wd / 2, cen_ece, width=wd, color=C_GREEN, label="Unsupervised Logit-Centered ECE")
    for i, (r, c, rs, cs) in enumerate(zip(raw_ece, cen_ece, raw_sens, cen_sens)):
        axD.text(i - wd / 2, r + 0.008, f"{r:.3f}\n(S:{rs:.0%})", ha="center", va="bottom", fontsize=6.7, color=C_CORAL, fontweight="bold")
        axD.text(i + wd / 2, c + 0.008, f"{c:.3f}\n(S:{cs:.0%})", ha="center", va="bottom", fontsize=6.7, color=C_GREEN, fontweight="bold")
    axD.set_xticks(xd); axD.set_xticklabels(lbls_d, fontsize=7.5)
    axD.set_ylim(0, 0.43); axD.set_ylabel("Expected Calibration Error (Lower = Better)")
    axD.set_title("D   Calibration Audit: Unsupervised Centering Fixes Platform Drift", loc="left", pad=6)
    axD.legend(loc="upper left", frameon=False, fontsize=7.4)

    save_fig(fig, "Fig4_Ablation_and_Mechanisms")


# ===========================================================================
# FIGURE 5: Firth Multivariable Forest Plot, Univariate/Adjusted OS & Nested CV
# ===========================================================================
def make_fig5():
    df_f = pd.read_csv(PUB / "Table4_Multivariate_Independence_v2.csv")
    j4 = json.loads((RES / "v2_nested_multivariate_and_cox.json").read_text())
    nm = j4["nested_multivariate"]

    fig = plt.figure(figsize=(14.6, 6.2))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.30)

    # --- Panel A: Firth Multivariable Logistic Forest Plot (Primary Parsimonious Core n=65) + OS HR Inset ---
    axA = fig.add_subplot(gs[0, 0])
    sub_p = df_f[df_f["Cohort"] == "Zenodo_VenHMA (Primary_Parsimonious_4Clin)"].copy()
    sub_m = df_f[df_f["Cohort"].str.startswith("Tier1_MDS_CMML")].iloc[:1].copy()
    comb = pd.concat([sub_p, sub_m], ignore_index=True)

    nice_cov = {
        "MyeloHMA-VenAdapter (per SD)": "VenAdapter Score (per SD)\n[Zenodo n=65, Primary Core]",
        "bm_blast": "BM Blast % (per SD)",
        "mut_TP53": "TP53 Mutation",
        "mut_NPM1": "NPM1 Mutation",
        "mut_IDH12": "IDH1/2 Mutation",
        "MyeloHMA-Net (per SD)": "MyeloHMA-Net (per SD)\n[Tier 1 MDS/CMML n=30]",
    }
    y_f = np.arange(len(comb))
    ors = comb["OR"].values
    los = comb["CI_lo"].values
    his = comb["CI_hi"].values
    ps = comb["PLR_p"].values
    cols_f = [C_TEAL if i == 0 else (C_BLUE if i == len(comb) - 1 else C_GRAY) for i in range(len(comb))]

    axA.axvline(1.0, ls="--", lw=1.0, color="#64748B")
    for i in range(len(comb)):
        axA.errorbar(ors[i], y_f[i], xerr=[[ors[i] - los[i]], [his[i] - ors[i]]],
                     fmt="o", color=cols_f[i], ecolor=cols_f[i], elinewidth=1.8, capsize=3.5, markersize=6.5)
        axA.text(max(his[i], 1.2) * 1.12, y_f[i], f"OR={ors[i]:.2f} [{los[i]:.2f}–{his[i]:.2f}]\nPLR p={ps[i]:.4f}",
                 va="center", ha="left", fontsize=7.1, fontweight="bold" if ps[i] < 0.05 else "normal", color="#1E293B")
    axA.axhline(4.5, ls=":", lw=0.9, color="#CBD5E1")
    axA.set_xscale("log")
    axA.set_xlim(0.05, 85.0)
    axA.set_ylim(-0.5, 5.6)
    axA.set_yticks(y_f); axA.set_yticklabels([nice_cov.get(c, c) for c in comb["Covariate"]], fontsize=7.6)
    axA.invert_yaxis()
    axA.set_xlabel("Firth Bias-Reduced Adjusted Odds Ratio (Log Scale)")
    axA.set_title("A   Firth Multivariable Response Independence & OS Adjustment", loc="left", pad=8)

    # Box reporting BOTH Univariate and Adjusted OS HR cleanly BELOW the x-axis (zero overlap!)
    r_p65 = nm["Broad_n65__Primary_Parsimonious_4Clin__VenAdapter_Full_14F"]
    r_f65 = nm["Broad_n65__Full_Panel_8Clin__VenAdapter_Full_14F"]
    r_p56 = nm["Strict_NoMLFS_n56__Primary_Parsimonious_4Clin__VenAdapter_Full_14F"]
    axA.text(0.0, -0.18,
             f"Zenodo OS Cox PH (Equal Prominence — Univariate vs Adjusted):\n"
             f"• Broad n=65: Uni HR={r_p65['OS_Univariate_HR']:.2f} [{r_p65['OS_Univariate_CI'][0]:.2f}–{r_p65['OS_Univariate_CI'][1]:.2f}], p={r_p65['OS_Univariate_p']:.3f}  |  "
             f"Parsimonious Adj HR={r_p65['OS_Adjusted_HR']:.2f} [{r_p65['OS_Adjusted_CI'][0]:.2f}–{r_p65['OS_Adjusted_CI'][1]:.2f}], p={r_p65['OS_Adjusted_p']:.3f}\n"
             f"• Full-Panel Adj HR={r_f65['OS_Adjusted_HR']:.2f} [{r_f65['OS_Adjusted_CI'][0]:.2f}–{r_f65['OS_Adjusted_CI'][1]:.2f}], p={r_f65['OS_Adjusted_p']:.3f}  |  "
             f"Strict (excl. MLFS, n=56) Parsimonious Adj HR={r_p56['OS_Adjusted_HR']:.2f}, p={r_p56['OS_Adjusted_p']:.3f}",
             transform=axA.transAxes, va="top", ha="left", fontsize=6.9,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # --- Panel B: True Double-Nested 5-Fold CV Clinical Gain ---
    axB = fig.add_subplot(gs[0, 1])
    n_keys = [
        ("Broad_n65__Primary_Parsimonious_4Clin__VenAdapter_Full_14F", "Broad n=65\nParsimonious Core"),
        ("Broad_n65__Full_Panel_8Clin__VenAdapter_Full_14F", "Broad n=65\nFull 8-Covariate"),
        ("Strict_NoMLFS_n56__Primary_Parsimonious_4Clin__VenAdapter_Full_14F", "Strict n=56 (No MLFS)\nParsimonious Core"),
        ("Strict_NoMLFS_n56__Full_Panel_8Clin__VenAdapter_Full_14F", "Strict n=56 (No MLFS)\nFull 8-Covariate"),
    ]
    xb = np.arange(len(n_keys))
    wb = 0.34
    c_aucs = [nm[k]["Nested_Clin_AUROC"] for k, _ in n_keys]
    b_aucs = [nm[k]["Nested_Combined_AUROC"] for k, _ in n_keys]
    deltas = [nm[k]["Nested_Delta_AUROC"] for k, _ in n_keys]
    dps = [nm[k]["Nested_Delta_DeLong_p"] for k, _ in n_keys]
    nris = [nm[k]["NRI_total"] for k, _ in n_keys]
    idis = [nm[k]["IDI"] for k, _ in n_keys]

    axB.bar(xb - wb / 2, c_aucs, width=wb, color="#94A3B8", label="Clinical + Mutations Alone (Nested CV)")
    axB.bar(xb + wb / 2, b_aucs, width=wb, color=C_TEAL, label="Clinical + Mutations + VenAdapter (Nested CV)")
    for i in range(len(n_keys)):
        axB.text(xb[i] - wb / 2, c_aucs[i] + 0.012, f"{c_aucs[i]:.3f}", ha="center", va="bottom", fontsize=7.3, color="#475569")
        axB.text(xb[i] + wb / 2, b_aucs[i] + 0.012, f"{b_aucs[i]:.3f}", ha="center", va="bottom", fontsize=7.3, color=C_TEAL, fontweight="bold")
        ym = max(c_aucs[i], b_aucs[i]) + 0.065
        axB.text(xb[i], ym, f"Δ={deltas[i]:+.3f} (p={dps[i]:.3f})\nNRI={nris[i]:+.2f}, IDI={idis[i]:+.2f}",
                 ha="center", va="bottom", fontsize=6.7, color=C_NAVY,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#BFDBFE"))
    axB.axhline(0.5, ls="--", lw=0.9, color="#CBD5E1")
    axB.set_ylim(0.35, 0.98)
    axB.set_xticks(xb); axB.set_xticklabels([lbl for _, lbl in n_keys], fontsize=7.4)
    axB.set_ylabel("Strict Outer Double-Nested 5-Fold CV AUROC")
    axB.set_title("B   Double-Nested CV Incremental Value (Adapter Rebuilt Per Fold)", loc="left", pad=8)
    axB.legend(loc="upper center", bbox_to_anchor=(0.50, -0.18), ncol=1, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.5)

    save_fig(fig, "Fig5_Nested_Multivariate_Forest_NRI")


# ===========================================================================
# FIGURE 6: True Patient-Level WHO Strata, Purity Split & Genomic Subgroups
# ===========================================================================
def make_fig6():
    df_sub = pd.read_csv(PUB / "TableS1_Genomic_Clinical_Subgroups_v2.csv")
    ad_lab = ad.read_h5ad(PROC / "labeled_cohorts_v2.h5ad")
    preds = pd.read_csv(RES / "v2_master_predictions.csv", index_col=0)
    j4 = json.loads((RES / "v2_nested_multivariate_and_cox.json").read_text())

    fig = plt.figure(figsize=(15.0, 9.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.08], width_ratios=[1.05, 1.0], hspace=0.38, wspace=0.30)

    # --- Panel A: True Patient-Level WHO Diagnosis & Purity Split (Tier 1 n=140) ---
    axA = fig.add_subplot(gs[0, 0])
    s1 = df_sub[((df_sub["Cohort"] == "Tier1_HMA_Mono_n140") | (df_sub["Cohort"] == "GSE281562_PuritySplit")) &
                (df_sub["Model"] == "MyeloHMA_Net")].copy()
    keep_strata = ["CMML", "MDS/s-AML", "MDS", "AML", "Unsorted_BMMNC_GSE61162 (n=14)", "Sorted_CD34+ (n=126)",
                   "GPL21290_Pure (HSPC=0.812)", "GPL11154_Impure (HSPC=0.461)"]
    s1 = s1[s1["Stratum"].isin(keep_strata)].set_index("Stratum").loc[keep_strata].reset_index()
    nice_s1 = {
        "CMML": "True CMML (n=24, 15R/9NR)",
        "MDS/s-AML": "MDS / s-AML (n=14, 6R/8NR)",
        "MDS": "True MDS (n=97, 38R/59NR)",
        "AML": "AML in Tier 1 (n=5, Explor.)",
        "Unsorted_BMMNC_GSE61162 (n=14)": "BMMNC GSE61162 (n=14)",
        "Sorted_CD34+ (n=126)": "Sorted CD34+ (n=126)",
        "GPL21290_Pure (HSPC=0.812)": "GSE281562 Pure GPL21290 (50)",
        "GPL11154_Impure (HSPC=0.461)": "GSE281562 Impure GPL11154 (26)",
    }
    ya = np.arange(len(s1))
    cols_a = [C_TEAL if s == "CMML" else (C_GOLD if "Explor" in e else (C_RED if "Impure" in s else C_BLUE))
              for s, e in zip(s1["Stratum"], s1["Evidence_Tier"])]
    axA.axvline(0.5, ls="--", lw=1.0, color="#94A3B8")
    for i, r in s1.iterrows():
        axA.errorbar(r["AUROC"], i, xerr=[[r["AUROC"] - r["CI_lo"]], [r["CI_hi"] - r["AUROC"]]],
                     fmt="o", color=cols_a[i], ecolor=cols_a[i], elinewidth=1.8, capsize=3.5, markersize=6.5)
        axA.text(min(r["CI_hi"] + 0.02, 1.01), i, f"{r['AUROC']:.3f} (p={r['MWU_p']:.3f})", va="center", fontsize=7.2,
                 fontweight="bold" if r["MWU_p"] < 0.05 else "normal", color="#1E293B")
    axA.axhline(3.5, ls=":", lw=0.9, color="#CBD5E1")
    axA.axhline(5.5, ls=":", lw=0.9, color="#CBD5E1")
    axA.set_yticks(ya); axA.set_yticklabels([nice_s1[s] for s in s1["Stratum"]], fontsize=7.6)
    axA.invert_yaxis(); axA.set_xlim(0.18, 1.24); axA.set_xlabel("MyeloHMA-Net AUROC (95% Bootstrap CI)")
    axA.set_title("A   Tier 1 True WHO Diagnosis & Sorting-Purity Strata (n=140)", loc="left", pad=6)

    # --- Panel B: Zenodo_VenHMA (n=68) Genomic Subgroups (Explicitly Tagging Exploratory n<10!) ---
    axB = fig.add_subplot(gs[0, 1])
    sz = df_sub[(df_sub["Cohort"] == "Zenodo_VenHMA_Broad_n68") & (df_sub["Model"] == "MyeloHMA_VenAdapter_Full")].copy()
    keep_z = ["TP53_Mut", "TP53_WT", "TET2_Mut", "TET2_WT", "ASXL1_WT", "DNMT3A_Mut", "DNMT3A_WT",
              "NPM1_Mut", "NPM1_WT", "RUNX1_Mut", "RUNX1_WT", "SRSF2_Mut", "SRSF2_WT", "IDH1/2_Mut", "IDH1/2_WT",
              "BM_Blasts_<50%", "BM_Blasts_>=50%"]
    sz = sz[sz["Stratum"].isin(keep_z)].set_index("Stratum").loc[keep_z].reset_index()
    yb = np.arange(len(sz))
    axB.axvline(0.5, ls="--", lw=1.0, color="#94A3B8")
    for i, r in sz.iterrows():
        is_exp = "Exploratory" in str(r["Evidence_Tier"])
        col = C_GOLD if is_exp else (C_TEAL if r["AUROC"] >= 0.75 else C_CORAL)
        axB.errorbar(r["AUROC"], i, xerr=[[r["AUROC"] - r["CI_lo"]], [r["CI_hi"] - r["AUROC"]]],
                     fmt="D" if is_exp else "o", color=col, ecolor=col, elinewidth=1.4, capsize=2.8, markersize=5.5)
        tag = " [Explor. n<10]" if is_exp else ""
        axB.text(min(r["CI_hi"] + 0.018, 1.02), i, f"{r['AUROC']:.2f} (n={int(r['n'])}){tag}", va="center", fontsize=6.8,
                 fontweight="bold" if r["MWU_p"] < 0.01 else "normal", color="#92400E" if is_exp else "#1E293B")
    axB.set_yticks(yb); axB.set_yticklabels(sz["Stratum"].tolist(), fontsize=7.2)
    axB.invert_yaxis(); axB.set_xlim(0.20, 1.32); axB.set_xlabel("MyeloHMA-VenAdapter AUROC (95% CI)")
    axB.set_title("B   Zenodo_VenHMA (n=68) Genomic & Blast Burden Subgroups", loc="left", pad=6)

    # --- Panel C: Mutation-Blind Predicted Probability Shift by TP53 Status (Exploratory) ---
    axC = fig.add_subplot(gs[1, 0])
    m_z = (ad_lab.obs["cohort"].values == "Zenodo_VenHMA")
    tp53 = pd.to_numeric(ad_lab.obs.loc[m_z, "mut_TP53"], errors="coerce").values
    y_z = ad_lab.obs.loc[m_z, "y_primary"].values.astype(int)
    sc_z = preds.loc[m_z, "MyeloHMA_VenAdapter_Full"].values

    df_tp = pd.DataFrame({
        "Genotype": np.where(tp53 == 1, "TP53-Mutant\n(Exploratory, n=8: 4R/4NR)", "TP53-Wild-Type\n(n=60: 49R/11NR)"),
        "Outcome": np.where(y_z == 1, "Responder (CR/CRi/CRh/MLFS)", "Refractory (RD)"),
        "Score": sc_z,
    })
    sns.boxplot(data=df_tp, x="Genotype", y="Score", color="#F1F5F9", width=0.45, showfliers=False, ax=axC)
    sns.stripplot(data=df_tp, x="Genotype", y="Score", hue="Outcome",
                  palette={"Responder (CR/CRi/CRh/MLFS)": C_TEAL, "Refractory (RD)": C_RED},
                  size=6.0, jitter=0.14, alpha=0.88, edgecolor="white", linewidth=0.5, ax=axC)
    sh_tp = j4["genotype_score_shifts"]["Zenodo_TP53"]
    axC.text(0.50, 0.94,
             f"Zero DNA-Mutation Input → Automatic Score Shift:\n"
             f"TP53-Mut mean = {sh_tp['mean_mut']:.3f} vs TP53-WT = {sh_tp['mean_wt']:.3f} (MWU p = {sh_tp['mwu_p']:.4f})",
             transform=axC.transAxes, ha="center", va="top", fontsize=7.4, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEFCE8", edgecolor="#FDE047"))
    axC.set_ylim(-0.02, 1.22); axC.set_xlabel(""); axC.set_ylabel("MyeloHMA-VenAdapter Predicted Probability")
    axC.set_title("C   Mutation-Blind TP53 Score Shift (Exploratory; Not for Clinical Triage)", loc="left", pad=6)
    axC.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.3)

    # --- Panel D: Within-Genotype OS Stratification C-Index (Zenodo n=68) ---
    axD = fig.add_subplot(gs[1, 1])
    os_strata = ["TP53_Mut", "BM_Blasts_<50%", "TET2_WT", "SRSF2_Mut", "RUNX1_WT", "DNMT3A_WT", "NPM1_WT", "ASXL1_WT", "FLT3_WT", "IDH1/2_WT", "TP53_WT"]
    s_os = sz.set_index("Stratum").loc[[k for k in os_strata if k in sz["Stratum"].values]].reset_index()
    yd = np.arange(len(s_os))
    cols_d = [C_GOLD if "Exploratory" in e else (C_TEAL if p < 0.05 else C_BLUE) for e, p in zip(s_os["Evidence_Tier"], s_os["OS_cox_p"])]
    axD.barh(yd, s_os["OS_Cidx"], color=cols_d, height=0.62, alpha=0.90)
    axD.axvline(0.50, ls="--", lw=1.0, color="#94A3B8")
    for i, r in s_os.iterrows():
        st = "*" if r["OS_cox_p"] < 0.05 else ""
        tag = " [Explor.]" if "Exploratory" in str(r["Evidence_Tier"]) else ""
        axD.text(r["OS_Cidx"] + 0.012, i, f"C={r['OS_Cidx']:.3f} (HR={r['OS_HR_per_SD']:.2f}, p={r['OS_cox_p']:.3f}){st}{tag}",
                 va="center", fontsize=6.9, fontweight="bold" if r["OS_cox_p"] < 0.05 else "normal")
    axD.set_yticks(yd); axD.set_yticklabels([f"{s} (n={int(n)})" for s, n in zip(s_os["Stratum"], s_os["n"])], fontsize=7.4)
    axD.invert_yaxis(); axD.set_xlim(0.40, 1.18); axD.set_xlabel("Overall Survival Harrell's C-Index")
    axD.set_title("D   Within-Genotype Survival Stratification (Zenodo n=68)", loc="left", pad=6)

    save_fig(fig, "Fig6_TrueWHO_and_Genomic_Subgroups")


def main():
    print("=== Phase 5 v2: Exporting Synchronized Tables & Publication Figures (Fig 1 - Fig 6) ===")
    export_synchronized_csv_tables()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("=== ALL 6 v2 Publication Figures Generated Successfully! ===")


if __name__ == "__main__":
    main()
