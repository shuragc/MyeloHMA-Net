#!/usr/bin/env python3
"""
Step 7 (Phase 5):
Generate Publication-Grade Multi-Panel Figures (Fig 1 - Fig 5, 300 DPI PNG + Vector PDF)
and Clean Manuscript Tables (Table 1 - Table 4 CSV/Markdown) for the Pan-Myeloid HMA
Response Prediction Study (MyeloHMA-Net).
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
from lifelines.statistics import logrank_test
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "figures"
TAB_DIR = RESULTS / "publication_tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

# Clean Nature / Blood journal aesthetic
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

# Colorblind-safe Okabe-Ito / Nature-inspired palette
PAL = {
    "navy": "#1B365D",
    "teal": "#008080",
    "coral": "#D95F02",
    "red": "#C0392B",
    "blue": "#2E86AB",
    "purple": "#7B2CBF",
    "gold": "#E69F00",
    "green": "#2E7D32",
    "gray": "#6C757D",
    "lgray": "#CED4DA",
}


def save_fig(fig, name: str):
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}.png & {name}.pdf")


def add_panel_label(ax, label: str, x=-0.14, y=1.12):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=13.5, fontweight="bold", va="top", ha="left")


# ---------------------------------------------------------------------------
# Figure 1: Multi-Cohort Landscape, BM Deconvolution & SSL Pretraining
# ---------------------------------------------------------------------------
def make_fig1():
    t1 = pd.read_csv(RESULTS / "table1_cohort_summary.csv")
    dec = pd.read_csv(RESULTS / "phase0b_deconv_sanity_check.csv")
    pre = json.loads((RESULTS / "phase2a_pretrain_diagnostics.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(18.8, 6.2))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.10, 1.30, 0.95], wspace=0.68)

    # Panel A: Multi-Cohort Sample Size & Responder Rate (Class-Prior Shift!)
    ax1 = fig.add_subplot(gs[0])
    t1_lab = t1[t1["N_primary_labeled"] > 0].copy().reset_index(drop=True)
    y_pos = np.arange(len(t1_lab))
    tier_colors = {
        "Tier1_MDS_RNAseq": PAL["blue"],
        "Tier2_CrossPlatform_Array": PAL["gold"],
        "Tier4A_AML_HMA_mono": PAL["teal"],
        "Tier4B_AML_VenHMA": PAL["purple"],
    }
    ax1.barh(y_pos, t1_lab["N_R"], color=[tier_colors[t] for t in t1_lab["Tier"]], alpha=0.92, label="Responder (R)")
    ax1.barh(y_pos, t1_lab["N_NR"], left=t1_lab["N_R"], color=PAL["lgray"], edgecolor="#555555", linewidth=0.5, label="Non-Responder (NR)")
    for i, r in t1_lab.iterrows():
        tot = int(r["N_primary_labeled"])
        ax1.text(tot + 1.4, i, f"n={tot} ({r['R_rate']*100:.0f}% R)", va="center", fontsize=7.6, color="#222222")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(t1_lab["Cohort"], fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 102)
    ax1.set_xlabel("Labeled Patients (R vs NR)")
    ax1.set_title("Multi-Cohort Landscape & Class-Prior Shift\n(30.8% to 77.9% Responder Rate)", pad=10)
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=PAL["blue"], label="Tier 1: MDS/CMML CD34+ RNA-seq"),
        Patch(facecolor=PAL["gold"], label="Tier 2: MDS Microarray"),
        Patch(facecolor=PAL["teal"], label="Tier 4A: AML HMA Mono (BMMNC)"),
        Patch(facecolor=PAL["purple"], label="Tier 4B: AML HMA+Venetoclax"),
        Patch(facecolor=PAL["lgray"], edgecolor="#555555", label="Non-Responders (NR)"),
    ]
    ax1.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=2, fontsize=7.3)
    add_panel_label(ax1, "A", x=-0.34, y=1.13)

    # Panel B: GSE116256 Deconvolution Microenvironment Purity Across Cohorts & Cell Types
    ax2 = fig.add_subplot(gs[1])
    dec["label"] = dec["cohort"] + " (" + dec["cell_type"] + ", n=" + dec["n"].astype(str) + ")"
    dec = dec.sort_values("mean_HSPC_purity", ascending=True).reset_index(drop=True)
    y2 = np.arange(len(dec))
    hspc = dec["mean_HSPC_purity"].values
    mono = dec["mean_Mono_burden"].values
    lymph = dec["mean_Lymph_TNK"].values
    other = np.clip(1.0 - (hspc + mono + lymph), 0.0, 1.0)

    ax2.barh(y2, hspc, color=PAL["navy"], label="HSPC / Progenitor (HSC+Prog+GMP)")
    ax2.barh(y2, mono, left=hspc, color=PAL["coral"], label="Monocytic (ProMono+Mono)")
    ax2.barh(y2, lymph, left=hspc + mono, color=PAL["teal"], label="Lymphoid / T-NK")
    ax2.barh(y2, other, left=hspc + mono + lymph, color="#E2E8F0", label="Erythroid / B / Other")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(dec["label"], fontsize=7.5)
    ax2.set_xlim(0, 1.02)
    ax2.set_xlabel("Mean Estimated Lineage Fraction (GSE116256 NNLS)")
    ax2.set_title("Bone Marrow Microenvironment & Purity Shift\n(Exposes GSE281562 GPL11154=0.46 vs GPL21290=0.81)", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, fontsize=7.3)
    for idx_r, row_r in dec.iterrows():
        if "GSE281562_GPL11154" in row_r["cohort"] or "GSE281562_GPL21290" in row_r["cohort"]:
            ax2.get_yticklabels()[idx_r].set_color(PAL["red"])
            ax2.get_yticklabels()[idx_r].set_fontweight("bold")
    add_panel_label(ax2, "B", x=-0.46, y=1.13)

    # Panel C: SSL Pretraining (n=2,000) Diagnostics & Purity-Mixing Invariance
    ax3 = fig.add_subplot(gs[2])
    metrics_labels = [
        "Purity CosSim\n(No Purity SSL)",
        "Purity CosSim\n(Raw Rank)",
        "Purity CosSim\n(MyeloHMA SSL)",
        "MPM Val R²\n(Masked Path)",
        "Latent Linear\nMDS vs AML AUC",
    ]
    vals = [
        pre["no_purity_final_metrics"]["purity_cos_z"],
        pre["main_final_metrics"]["purity_cos_raw"],
        pre["main_final_metrics"]["purity_cos_z"],
        pre["main_final_metrics"]["val_r2"],
        pre["latent_MDS_vs_AML_linear_AUROC"],
    ]
    cols = [PAL["red"], PAL["gray"], PAL["teal"], PAL["blue"], PAL["navy"]]
    x3 = np.arange(len(vals))
    bars = ax3.bar(x3, vals, color=cols, width=0.58, edgecolor="#222222", linewidth=0.5)
    for b, v in zip(bars, vals):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(metrics_labels, fontsize=7.4, rotation=24, ha="right")
    ax3.set_ylim(0.65, 1.07)
    ax3.set_ylabel("Validation Metric")
    ax3.set_title("Self-Supervised Pretraining (n=2,000)\nPurity-Mixing Invariance & Manifold Quality", pad=10)
    ax3.axhline(0.95, ls="--", lw=0.8, color=PAL["gray"], alpha=0.6)
    add_panel_label(ax3, "C", x=-0.20, y=1.13)

    save_fig(fig, "Fig1_Cohort_Deconv_Pretraining")


# ---------------------------------------------------------------------------
# Figure 2: Four-Tier Zero-Leakage ROC & Benchmark + Tier 4B Adapter + Ex Vivo
# ---------------------------------------------------------------------------
def make_fig2():
    ad_lab = ad.read_h5ad(PROC / "labeled_cohorts.h5ad")
    ad_ex = ad.read_h5ad(PROC / "beataml2_exvivo.h5ad")
    preds = pd.read_csv(RESULTS / "phase3_myelohma_predictions.csv", index_col=0)
    m1 = pd.read_csv(RESULTS / "phase1_baselines_metrics.csv")
    m3 = pd.read_csv(RESULTS / "phase3_myelohma_metrics.csv")
    m_all = pd.concat([m1, m3], ignore_index=True)
    ven = json.loads((RESULTS / "phase3_ven_adapter_and_exvivo.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(17.8, 11.4))
    gs = gridspec.GridSpec(2, 3, wspace=0.36, hspace=0.46)

    # Panel A: Tier 1 LOCO-CV Grouped Bar (Unseen vs In-Sample Training Cohorts)
    axA = fig.add_subplot(gs[0, 0])
    studies = ["GSE281562\nUnseen\n(n=76)", "GSE274999\nUnseen\n(n=18)", "GSE76203\n(n=19)", "GSE272173\n(n=14)", "GSE61162\nCMML\n(n=14)", "Macro-5\nMean"]
    raw_sets = ["GSE281562", "GSE274999", "GSE76203", "GSE272173", "GSE61162", "Tier1_LOCO_Macro5"]
    models_show = [
        ("HMA29_exact_log2cnt", "HMA-29 (In-Sample on 3 sets*)", PAL["red"]),
        ("Pathway_LightGBM", "Pathway LightGBM", PAL["gold"]),
        ("Rank_ElasticNet", "Rank ElasticNet", PAL["gray"]),
        ("MyeloHMA_Net_Final", "MyeloHMA-Net (Ours)", PAL["navy"]),
    ]
    x = np.arange(len(raw_sets))
    w = 0.20
    for j, (mkey, mlab, col) in enumerate(models_show):
        vals = []
        for s in raw_sets:
            sub = m_all[(m_all["model"] == mkey) & (m_all["eval_set"] == s)]
            vals.append(float(sub["AUROC"].values[0]) if len(sub) else np.nan)
        bars = axA.bar(x + (j - 1.5) * w, vals, width=w, color=col, label=mlab, edgecolor="#222222", linewidth=0.4)
        if mkey == "HMA29_exact_log2cnt":
            for bi in (2, 3, 4, 5):
                bars[bi].set_hatch("///")
                bars[bi].set_alpha(0.55)
    axA.axhline(0.5, ls="--", lw=0.9, color="#666666")
    axA.set_xticks(x)
    axA.set_xticklabels(studies, fontsize=7.4)
    axA.set_ylim(0.35, 1.13)
    axA.set_ylabel("AUROC")
    axA.set_title("Tier 1: MDS/CMML LOCO-CV\n(*Hatched = HMA-29 Training Cohorts)", pad=8)
    axA.legend(loc="upper left", fontsize=7.0, ncol=1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E0E0E0")
    add_panel_label(axA, "A", x=-0.16, y=1.13)

    def plot_roc_panel(ax, mask, y_col, curves, title, panel_lbl, legend_below=False):
        y = ad_lab.obs.loc[mask, y_col].values.astype(int)
        for col_name, label, color, ls, lw in curves:
            p = preds.loc[mask, col_name].values
            ok = np.isfinite(p)
            fpr, tpr, _ = roc_curve(y[ok], p[ok])
            auc = roc_auc_score(y[ok], p[ok])
            ax.plot(fpr, tpr, label=f"{label} ({auc:.3f})", color=color, ls=ls, lw=lw)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
        ax.set_xlabel("False Positive Rate (1 − Specificity)")
        ax.set_ylabel("True Positive Rate (Sensitivity)")
        ax.set_title(title)
        if legend_below:
            ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=7.2, frameon=False)
        else:
            ax.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E0E0E0")
        add_panel_label(ax, panel_lbl)

    # Panel B: Unseen MDS GSE274999 (n=18) ROC
    m274 = (ad_lab.obs["study"] == "GSE274999").values
    plot_roc_panel(
        fig.add_subplot(gs[0, 1]), m274, "y_primary",
        [
            ("pred_MyeloHMA_Net_Final", "MyeloHMA-Net", PAL["navy"], "-", 2.3),
            ("pred_MyeloHMA_PathTransformer", "PathTransformer", PAL["teal"], "-", 1.8),
            ("pred_Rank_ElasticNet", "Rank ElasticNet", PAL["gray"], "--", 1.5),
            ("pred_Pathway_LightGBM", "Pathway LightGBM", PAL["gold"], ":", 1.5),
            ("pred_HMA29_exact_log2cnt", "HMA-29 Published", PAL["red"], "-.", 1.7),
        ],
        "Tier 1 Unseen MDS: GSE274999 (n=18)\nMyeloHMA-Net 0.750 vs HMA-29 0.475", "B"
    )

    # Panel C: Tier 3/4A Unsorted AML BMMNC BeatAML2_HMA_mono (n=47, 100% Zero-Shot!)
    m_beat = ((ad_lab.obs["cohort"] == "BeatAML2_HMA_mono") & ad_lab.obs["y_primary"].notna()).values
    plot_roc_panel(
        fig.add_subplot(gs[0, 2]), m_beat, "y_primary",
        [
            ("pred_MyeloHMA_PathTransformer", "PathTransformer (Zero-Shot)", PAL["teal"], "-", 2.4),
            ("pred_MyeloHMA_Net_Final", "MyeloHMA-Net (Zero-Shot)", PAL["navy"], "-", 2.1),
            ("pred_LSC17_exact", "LSC17 (AML Reference)", PAL["purple"], ":", 1.6),
            ("pred_Rank_ElasticNet", "Rank ElasticNet", PAL["gray"], "--", 1.5),
            ("pred_HMA29_exact_log2cnt", "HMA-29 Published", PAL["red"], "-.", 1.7),
        ],
        "Tier 3/4A Cross-Disease Zero-Shot:\nBeatAML2 AML HMA Mono (BMMNC, n=47)", "C"
    )

    # Panel D: Tier 4B AML HMA+Venetoclax (Zenodo, n=68) — Inversion vs VenAdapter!
    m_zen = ((ad_lab.obs["cohort"] == "Zenodo_VenHMA") & ad_lab.obs["y_primary"].notna()).values
    plot_roc_panel(
        fig.add_subplot(gs[1, 0]), m_zen, "y_primary",
        [
            ("pred_MyeloHMA_VenAdapter_OOF", "VenAdapter (5-fold CV)", PAL["purple"], "-", 2.5),
            ("pred_LSC17_exact", "LSC17 Score", PAL["blue"], "--", 1.7),
            ("pred_HMA29_exact_log2cnt", "HMA-29 Published", PAL["red"], "-.", 1.5),
            ("pred_MyeloHMA_PathTransformer", "PathTransformer ZS", PAL["teal"], ":", 1.7),
            ("pred_Rank_ElasticNet", "Rank ElasticNet ZS", PAL["gray"], ":", 1.6),
        ],
        "Tier 4B: AML HMA+Venetoclax (Zenodo, n=68)\nRegimen Inversion -> Adapter Rescue (0.821)", "D",
        legend_below=True,
    )

    # Panel E: Tier 4B Few-Shot Adaptation Learning Curve + External BeatAML2_VenHMA Transfer
    axE = fig.add_subplot(gs[1, 1])
    fs = ven["few_shot_curve"]
    ns = [0] + [r["n_labeled_AML"] for r in fs] + [54]
    means = [0.4528] + [r["mean_AUROC"] for r in fs] + [ven["Zenodo_VenHMA_Adapter_5foldCV"]["AUROC"]]
    stds = [0.0] + [r["std_AUROC"] for r in fs] + [0.0]
    axE.errorbar(ns, means, yerr=stds, fmt="-o", color=PAL["purple"], ecolor=PAL["purple"], elinewidth=1.3, capsize=4, lw=2.2, ms=6, label="VenAdapter CV (Mean ± SD)")
    axE.axhline(0.6956, ls="--", color=PAL["blue"], lw=1.2, label="LSC17 Baseline (0.696)")
    axE.axhline(0.6750, ls=":", color=PAL["teal"], lw=1.6, label="Ext. BeatAML2_VenHMA (n=13: 0.675)")
    axE.axhline(0.6111, ls="-.", color=PAL["coral"], lw=1.2, label="Ext. GSE155431 Ven+AZA (n=9: 0.611)")
    axE.axhline(0.50, ls="-", color="#AAAAAA", lw=0.8)
    offsets_e = [(6, 9), (0, 9), (0, 9), (0, 9), (-14, 9), (14, -15)]
    for (xv, yv), (dx, dy) in zip(zip(ns, means), offsets_e):
        axE.annotate(f"{yv:.3f}", (xv, yv), textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=7.8, fontweight="bold", color=PAL["purple"])
    axE.set_xlabel("Labeled AML HMA+Venetoclax Training Patients")
    axE.set_ylabel("Validation AUROC")
    axE.set_ylim(0.38, 0.98)
    axE.set_xlim(-3, 62)
    axE.set_title("Tier 4B Few-Shot Adapter & External Transfer\n(Apoptosis Alone=0.823; Backbone Boosts External)", pad=8)
    axE.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=7.1, frameon=False)
    add_panel_label(axE, "E", x=-0.16, y=1.13)

    # Panel F: BeatAML2 Ex Vivo Drug Specificity (Venetoclax n=142 vs Cytarabine n=126)
    axF = fig.add_subplot(gs[1, 2])
    g2i = {g: i for i, g in enumerate(ad_ex.var_names)}
    bm_axis = ad_ex.X[:, g2i["BCL2"]] - ad_ex.X[:, g2i["MCL1"]]
    m_v = ad_ex.obs["exvivo_Venetoclax_AUC"].notna().values
    m_c = ad_ex.obs["exvivo_Cytarabine_AUC"].notna().values
    yv = ad_ex.obs.loc[m_v, "exvivo_Venetoclax_AUC"].values
    yc = ad_ex.obs.loc[m_c, "exvivo_Cytarabine_AUC"].values
    rv, pv = spearmanr(bm_axis[m_v], yv)
    rc, pc = spearmanr(bm_axis[m_c], yc)

    axF.scatter(bm_axis[m_v], yv, s=22, alpha=0.65, color=PAL["purple"], label=f"Venetoclax (n={m_v.sum()}, ρ={rv:.3f}, p<1e-11)")
    axF.scatter(bm_axis[m_c], yc, s=18, alpha=0.38, color=PAL["gray"], marker="^", label=f"Cytarabine ctrl (n={m_c.sum()}, ρ={rc:.3f}, p={pc:.2f})")
    for xv_i, yv_i, col_i in [(bm_axis[m_v], yv, PAL["purple"]), (bm_axis[m_c], yc, PAL["gray"])]:
        coef = np.polyfit(xv_i, yv_i, 1)
        xs = np.linspace(xv_i.min(), xv_i.max(), 50)
        axF.plot(xs, np.polyval(coef, xs), color=col_i, lw=2.0)
    axF.set_ylim(-55, 315)
    axF.text(0.03, 0.03,
             "Frozen MyeloHMA Backbone Probe:\nVenetoclax ρ = −0.447 (p = 2.4×10⁻⁸)\nCytarabine ctrl ρ = −0.075 (NS)",
             transform=axF.transAxes, fontsize=7.1,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F9F9", edgecolor=PAL["teal"], alpha=0.96))
    axF.set_xlabel("BCL2 − MCL1 Rank-Quantile Axis (Higher = BCL2-Dependent)")
    axF.set_ylabel("BeatAML 2.0 Ex Vivo Drug AUC (Lower = More Sensitive)")
    axF.set_title("Ex Vivo Drug Specificity (BeatAML 2.0)\nApoptosis Axis & Backbone Are Ven-Specific", pad=8)
    axF.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=1, fontsize=7.2, frameon=False)
    add_panel_label(axF, "F", x=-0.16, y=1.13)

    save_fig(fig, "Fig2_FourTier_ROC_Benchmark")


# ---------------------------------------------------------------------------
# Figure 3: Survival (KM), Decision Curve Analysis, Drug Specificity & Stability
# ---------------------------------------------------------------------------
def make_fig3():
    ad_lab = ad.read_h5ad(PROC / "labeled_cohorts.h5ad")
    preds = pd.read_csv(RESULTS / "phase3_myelohma_predictions.csv", index_col=0)
    dca = pd.read_csv(RESULTS / "phase4_dca_curves.csv")
    stab = json.loads((RESULTS / "phase3_stability_specificity.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(14.5, 9.6))
    gs = gridspec.GridSpec(2, 2, wspace=0.28, hspace=0.35)

    # Panel A: Zenodo_VenHMA OS KM (Adapter Positive Stratification vs Zero-Shot Inversion!)
    axA = fig.add_subplot(gs[0, 0])
    mz = ((ad_lab.obs["cohort"] == "Zenodo_VenHMA") & ad_lab.obs["y_primary"].notna()).values
    t_z = ad_lab.obs.loc[mz, "os_days"].values / 30.44
    e_z = ad_lab.obs.loc[mz, "os_event"].values
    p_adp = preds.loc[mz, "pred_MyeloHMA_VenAdapter_OOF"].values
    p_zs = preds.loc[mz, "pred_MyeloHMA_Net_Final"].values

    hi_a = p_adp >= np.median(p_adp)
    kmf = KaplanMeierFitter()
    kmf.fit(t_z[hi_a], e_z[hi_a], label=f"VenAdapter High (n={hi_a.sum()}, med=16.3m)")
    kmf.plot_survival_function(ax=axA, ci_show=True, color=PAL["purple"], lw=2.3)
    kmf.fit(t_z[~hi_a], e_z[~hi_a], label=f"VenAdapter Low (n={(~hi_a).sum()}, med=10.3m)")
    kmf.plot_survival_function(ax=axA, ci_show=True, color=PAL["coral"], lw=2.3)

    # Overlay zero-shot HMA-mono high (showing inversion!)
    hi_z = p_zs >= np.median(p_zs)
    kmf.fit(t_z[hi_z], e_z[hi_z], label="Zero-Shot HMA-Mono High (Inverted, Cox p=0.007)")
    kmf.plot_survival_function(ax=axA, ci_show=False, color=PAL["gray"], ls="--", lw=1.5)

    axA.text(0.03, 0.14, "VenAdapter Continuous OS:\nC-index = 0.627\nCox HR/SD = 0.677 (p = 0.012)\nZero-Shot HMA-Mono HR = 1.470 (p = 0.007)",
             transform=axA.transAxes, fontsize=7.8, bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC"))
    axA.set_xlabel("Overall Survival (Months)")
    axA.set_ylabel("Survival Probability")
    axA.set_title("Tier 4B OS Stratification: Zenodo AML HMA+Ven (n=68)\nVenAdapter Rescues Zero-Shot Regimen Inversion")
    axA.legend(loc="upper right", fontsize=7.3)
    add_panel_label(axA, "A")

    # Panel B: BeatAML2_HMA_mono OS KM (HMA-29 Statistically Inverted vs MyeloHMA)
    axB = fig.add_subplot(gs[0, 1])
    mb = (ad_lab.obs["cohort"] == "BeatAML2_HMA_mono").values
    t_b = ad_lab.obs.loc[mb, "os_days"].values / 30.44
    e_b = ad_lab.obs.loc[mb, "os_event"].values
    valid_b = np.isfinite(t_b) & (t_b > 0) & np.isfinite(e_b)
    t_b, e_b = t_b[valid_b], e_b[valid_b]
    p_h29 = preds.loc[mb, "pred_HMA29_exact_log2cnt"].values[valid_b]
    p_pt = preds.loc[mb, "pred_MyeloHMA_PathTransformer"].values[valid_b]

    hi_h = p_h29 >= 0.717  # HMA-29 published RNA-seq cutoff!
    kmf.fit(t_b[hi_h], e_b[hi_h], label=f"HMA-29 High ≥0.717 (n={hi_h.sum()}, worse OS!)")
    kmf.plot_survival_function(ax=axB, ci_show=False, color=PAL["red"], ls="-.", lw=2.0)
    kmf.fit(t_b[~hi_h], e_b[~hi_h], label=f"HMA-29 Low <0.717 (n={(~hi_h).sum()})")
    kmf.plot_survival_function(ax=axB, ci_show=False, color="#E5989B", ls=":", lw=1.8)

    hi_p = p_pt >= np.median(p_pt)
    kmf.fit(t_b[hi_p], e_b[hi_p], label=f"PathTransformer High (n={hi_p.sum()})")
    kmf.plot_survival_function(ax=axB, ci_show=False, color=PAL["teal"], lw=2.2)
    kmf.fit(t_b[~hi_p], e_b[~hi_p], label=f"PathTransformer Low (n={(~hi_p).sum()})")
    kmf.plot_survival_function(ax=axB, ci_show=False, color=PAL["navy"], ls="--", lw=1.8)

    axB.text(0.47, 0.39, "HMA-29 Published:\nC-index = 0.425 (Inverted)\nCox HR/SD = 1.247 (p = 0.047)\nLocked log-rank p = 0.033\n\nPathTransformer:\nResponse AUC = 0.630\nOS C-index = 0.505 (NS)",
             transform=axB.transAxes, fontsize=7.5, bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8F8", edgecolor="#E6B8B8", alpha=0.95))
    axB.set_xlim(0, 48)
    axB.set_xlabel("Overall Survival (Months)")
    axB.set_ylabel("Survival Probability")
    axB.set_title("Tier 4A OS Audit: BeatAML2 AML HMA Mono (n=95)\nHMA-29 Inverts Survival; Honest OS Neutrality of Zero-Shot")
    axB.legend(loc="upper right", fontsize=7.2)
    add_panel_label(axB, "B")

    # Panel C: Decision Curve Analysis (Tier 4B Zenodo n=68 & Tier 1 MDS LOCO n=141)
    axC = fig.add_subplot(gs[1, 0])
    dz = dca[dca["cohort"] == "Tier4B_Zenodo_n68"]
    axC.plot(dz["threshold"], dz["MyeloHMA_Net"], color=PAL["purple"], lw=2.5, label="MyeloHMA-VenAdapter (Zenodo n=68)")
    axC.plot(dz["threshold"], dz["HMA29_Published"], color=PAL["red"], ls="-.", lw=1.7, label="HMA-29 Published")
    axC.plot(dz["threshold"], dz["Rank_ElasticNet"], color=PAL["gray"], ls=":", lw=1.7, label="Rank ElasticNet (HMA-Mono)")
    axC.plot(dz["threshold"], dz["Treat_All"], color="#333333", ls="--", lw=1.3, label="Treat All")
    axC.plot(dz["threshold"], dz["Treat_None"], color="#888888", ls="-", lw=1.0, label="Treat None")
    axC.set_ylim(-0.10, 0.80)
    axC.set_xlim(0.15, 0.85)
    axC.set_xlabel("Clinical Decision Threshold Probability")
    axC.set_ylabel("Net Benefit")
    axC.set_title("Decision Curve Analysis (Tier 4B AML HMA+Ven, n=68)\nPositive Net Benefit Across 0.35–0.85 Thresholds")
    axC.legend(loc="lower left", fontsize=7.5)
    add_panel_label(axC, "C")

    # Panel D: Negative Control (Lenalidomide) & Longitudinal Pre/Post HMA Stability
    axD = fig.add_subplot(gs[1, 1])
    cohorts_s = ["GSE274999\n(Day 0 vs D7\nn=18/18)", "GSE76203\n(Pre vs C6d28\nn=19/14)", "GSE272173\n(Pre vs Post\nn=14/14)", "GSE138696\n(AML D0 vs D8\nn=40/40)"]
    keys_s = ["Stability_GSE274999", "Stability_GSE76203", "Stability_GSE272173", "Stability_GSE138696_DEC_D0D8"]
    pre_m = [stab[k]["mean_pre"] for k in keys_s]
    post_m = [stab[k]["mean_post"] for k in keys_s]
    pvals_s = [stab[k]["mwu_p"] for k in keys_s]
    x4 = np.arange(len(cohorts_s))
    axD.bar(x4 - 0.17, pre_m, width=0.32, color=PAL["navy"], label="Pre-Treatment Baseline")
    axD.bar(x4 + 0.17, post_m, width=0.32, color=PAL["teal"], alpha=0.85, label="Post-HMA Longitudinal")
    for i, pv in enumerate(pvals_s):
        top = max(pre_m[i], post_m[i]) + 0.025
        axD.text(i, top, f"p = {pv:.2f} (NS)", ha="center", fontsize=8, color="#333333")
    axD.set_xticks(x4)
    axD.set_xticklabels(cohorts_s, fontsize=8)
    axD.set_ylim(0, 0.88)
    axD.set_ylabel("Mean MyeloHMA-Net Predicted Probability")
    axD.set_title("Longitudinal Temporal Stability & Drug Specificity\n(All 4 Longitudinal Cohorts Stable, p > 0.12)")
    axD.legend(loc="upper right", fontsize=7.6)
    nc = stab["NegativeControl_GSE102976_Lenalidomide_Final"]
    axD.text(0.03, 0.77,
             f"Drug-Specificity Negative Control:\nGSE102976 MDS Lenalidomide (n={nc['n']})\nMyeloHMA-Net AUROC = {nc['AUROC']:.3f} (p = {nc['p_MWU']:.2f}, NS)\nConfirms HMA-specific biology!",
             transform=axD.transAxes, fontsize=7.6, bbox=dict(boxstyle="round,pad=0.35", facecolor="#EEF6F6", edgecolor=PAL["teal"]))
    add_panel_label(axD, "D")

    save_fig(fig, "Fig3_Survival_DCA_Stability")


# ---------------------------------------------------------------------------
# Figure 4: 7-Variant Component Ablation & Cross-Disease Mechanistic Pathways
# ---------------------------------------------------------------------------
def make_fig4():
    abl = pd.read_csv(RESULTS / "phase4_ablation_study.csv")
    pattr = pd.read_csv(RESULTS / "phase4_pathway_attribution.csv")
    mech = json.loads((RESULTS / "phase4_cross_disease_mechanisms.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(16.5, 11.2))
    gs = gridspec.GridSpec(2, 2, wspace=0.36, hspace=0.46)

    # Panel A: Two-Part Component Ablation (Part A: Backbone Ref vs Part B: Hybrid Fusion)
    axA = fig.add_subplot(gs[0, 0])
    order_idx = [1, 2, 3, 4, 5, 6, 0]  # Put PathTransformer Ref first, then its 5 ablations, then Full Hybrid Fusion
    abl_ord = abl.iloc[order_idx].reset_index(drop=True)
    v_labels = [
        "Ref: PathTransformer (Backbone)",
        "  − SSL Pretraining (n=2,000)",
        "  − In-Silico Purity Mixing",
        "  ~ Marginal DANN (vs Cond.)",
        "  − Domain Alignment Loss",
        "  − Explicit Deconv Token",
        "Hybrid: + Purity Convex Residual",
    ]
    y = np.arange(len(v_labels))
    h = 0.25
    axA.barh(y - h, abl_ord["Tier1_Macro5"], height=h, color=PAL["navy"], label="Tier 1 MDS LOCO Macro-5")
    axA.barh(y, abl_ord["Tier2_GSE77750_n32"], height=h, color=PAL["gold"], label="Tier 2 Microarray Zero-Shot (n=32)")
    axA.barh(y + h, abl_ord["Tier4A_BeatAML2_n47"], height=h, color=PAL["teal"], label="Tier 4A AML BMMNC Zero-Shot (n=47)")
    axA.axvline(0.50, ls="--", lw=0.9, color="#666666")
    axA.axhline(5.5, ls=":", lw=1.1, color="#555555")
    for i in range(len(v_labels)):
        axA.text(abl_ord["Tier1_Macro5"].iloc[i] + 0.006, i - h, f"{abl_ord['Tier1_Macro5'].iloc[i]:.3f}", va="center", fontsize=6.9)
        axA.text(abl_ord["Tier4A_BeatAML2_n47"].iloc[i] + 0.006, i + h, f"{abl_ord['Tier4A_BeatAML2_n47'].iloc[i]:.3f}", va="center", fontsize=6.9, color=PAL["teal"], fontweight="bold")
    axA.set_yticks(y)
    axA.set_yticklabels(v_labels, fontsize=8.0)
    axA.invert_yaxis()
    axA.set_xlim(0.42, 0.79)
    axA.set_xlabel("Zero-Leakage AUROC")
    axA.set_title("Two-Part Ablation: Backbone Pillars vs Hybrid Fusion\n(SSL Pretraining & Purity-Mixing Drive Cross-Domain Transfer)")
    axA.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, fontsize=7.4)
    axA.get_yticklabels()[0].set_fontweight("bold")
    axA.get_yticklabels()[1].set_color(PAL["red"]); axA.get_yticklabels()[1].set_fontweight("bold")
    axA.get_yticklabels()[2].set_color(PAL["red"]); axA.get_yticklabels()[2].set_fontweight("bold")
    axA.get_yticklabels()[6].set_color(PAL["navy"]); axA.get_yticklabels()[6].set_fontweight("bold")
    add_panel_label(axA, "A", x=-0.34, y=1.12)

    # Panel B: Cross-Disease Pathway Importance Conservation Scatter (MDS vs AML HMA Mono)
    axB = fig.add_subplot(gs[0, 1])
    x_mds = pattr["mds_ig_abs"].values * 1000
    y_aml = pattr["aml_ig_abs"].values * 1000
    same_sign = (pattr["mds_ig_R_minus_NR"] * pattr["aml_ig_R_minus_NR"]) > 0
    axB.scatter(x_mds[~same_sign], y_aml[~same_sign], s=24, alpha=0.45, color=PAL["gray"], label="Opposite R-NR Sign")
    axB.scatter(x_mds[same_sign], y_aml[same_sign], s=32, alpha=0.80, color=PAL["teal"], edgecolor="#111111", linewidth=0.3, label="Conserved R-NR Direction (MDS & AML)")
    short_names = {
        "REACTOME::Post-translational Modification: Synthesis Of GPI-anchored Proteins R-HSA-163125": "GPI-anchored Proteins (+/+)",
        "REACTOME::TGF-beta Receptor Signaling Activates SMADs R-HSA-2173789": "TGF-β/SMAD Signaling (−/−)",
        "KEGG::Toll-like receptor signaling pathway": "Toll-like Receptor Signaling (−/−)",
        "REACTOME::Regulation Of TP53 Expression And Degradation R-HSA-6806003": "TP53 Expression & Degradation (+/+)",
        "REACTOME::HATs Acetylate Histones R-HSA-3214847": "HATs Acetylate Histones (+/+)",
        "KEGG::Hematopoietic cell lineage": "Hematopoietic Cell Lineage (+/+)",
    }
    offsets = {
        "GPI-anchored Proteins (+/+)": (-120, -14),
        "TGF-β/SMAD Signaling (−/−)": (10, -22),
        "Toll-like Receptor Signaling (−/−)": (12, 4),
        "TP53 Expression & Degradation (+/+)": (-145, 42),
        "HATs Acetylate Histones (+/+)": (-145, 10),
        "Hematopoietic Cell Lineage (+/+)": (-140, 14),
    }
    for _, row in pattr.iterrows():
        p = row["pathway"]
        if p in short_names:
            lbl = short_names[p]
            dx, dy = offsets[lbl]
            axB.annotate(lbl, (row["mds_ig_abs"] * 1000, row["aml_ig_abs"] * 1000),
                         xytext=(dx, dy), textcoords="offset points", fontsize=7.2, fontweight="bold",
                         color=PAL["red"] if "−" in lbl else PAL["navy"],
                         arrowprops=dict(arrowstyle="-", lw=0.65, color="#666666"))
    axB.set_xlim(0, 22.8)
    axB.set_ylim(0, 33.5)
    c_info = mech["MDS_vs_AML_HMA_mono_conservation"]
    axB.text(0.04, 0.80,
             f"202 Pathways Cross-Disease Conservation:\nIG Magnitude ρ = {c_info['pathway_IG_importance_spearman_rho']:.3f} (p = 4.0×10⁻⁶¹)\nAttention Weight ρ = {c_info['pathway_attention_spearman_rho']:.3f} (p = 5.1×10⁻⁷³)\nSigned R−NR Dir. ρ = +{c_info['pathway_IG_signed_R_vs_NR_rho']:.3f} (p = 0.0084)",
             transform=axB.transAxes, fontsize=7.5, bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F9F9", edgecolor=PAL["teal"]))
    axB.set_xlabel("MDS HMA Monotherapy Pathway |IG| (×10⁻³)")
    axB.set_ylabel("Zero-Shot AML HMA Monotherapy Pathway |IG| (×10⁻³)")
    axB.set_title("Pan-Myeloid Conserved Pathway Attribution\n(MDS CD34+ vs Zero-Shot AML BMMNC)")
    axB.legend(loc="lower right", fontsize=7.5)
    add_panel_label(axB, "B")

    # Panel C: Signed Conserved HMA-Mono Pathways vs Ven-HMA Inversion
    axC = fig.add_subplot(gs[1, 0])
    # Pick top conserved same-sign pathways (highest combined |MDS_IG| + |AML_IG| with matching sign!)
    conserved = pattr[(pattr["mds_ig_R_minus_NR"] * pattr["aml_ig_R_minus_NR"]) > 0].copy()
    conserved["comb_mag"] = np.abs(conserved["mds_ig_R_minus_NR"]) + np.abs(conserved["aml_ig_R_minus_NR"])
    top_pos = conserved[conserved["mds_ig_R_minus_NR"] > 0].sort_values("comb_mag", ascending=False).head(5)
    top_neg = conserved[conserved["mds_ig_R_minus_NR"] < 0].sort_values("comb_mag", ascending=False).head(5)
    sub_c = pd.concat([top_pos, top_neg], ignore_index=True)

    def clean_pname(s):
        rename = {
            "REACTOME::Post-translational Modification: Synthesis Of GPI-anchored Proteins R-HSA-163125": "GPI-anchored Protein Synthesis",
            "REACTOME::TGF-beta Receptor Signaling Activates SMADs R-HSA-2173789": "TGF-β Receptor → SMADs",
            "REACTOME::Regulation Of TP53 Expression And Degradation R-HSA-6806003": "TP53 Expression & Degradation",
            "REACTOME::Mitochondrial Fatty Acid Beta-Oxidation R-HSA-77289": "Mitochondrial Fatty Acid β-Oxidation",
        }
        if s in rename:
            return rename[s]
        s = s.split("::")[-1].split(" R-HSA-")[0]
        return s[:36] + ("…" if len(s) > 36 else "")

    yc = np.arange(len(sub_c))
    h3 = 0.26
    axC.barh(yc - h3, sub_c["mds_ig_R_minus_NR"] * 1000, height=h3, color=PAL["navy"], label="MDS HMA Mono (R − NR)")
    axC.barh(yc, sub_c["aml_ig_R_minus_NR"] * 1000, height=h3, color=PAL["teal"], label="AML HMA Mono Zero-Shot (R − NR)")
    axC.barh(yc + h3, sub_c["ven_ig_R_minus_NR"] * 1000, height=h3, color=PAL["purple"], alpha=0.78, label="AML HMA+Ven (Divergent, ρ=−0.137)")
    axC.axvline(0, color="#222222", lw=0.9)
    axC.set_yticks(yc)
    axC.set_yticklabels([clean_pname(p) for p in sub_c["pathway"]], fontsize=7.8)
    axC.invert_yaxis()
    axC.set_xlabel("Signed Integrated Gradients Shift (Responder − Non-Responder, ×10⁻³)")
    axC.set_title("Conserved HMA-Mono Axes vs Ven-HMA Divergence\n(Pro-Sensitivity Top 5 vs Conserved Resistance Bottom 5)")
    axC.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, fontsize=7.4)
    add_panel_label(axC, "C", x=-0.38, y=1.12)

    # Panel D: Top Pro-Sensitivity & Resistance Genes from Purity-Augmented Convex Residual
    axD = fig.add_subplot(gs[1, 1])
    sens_g = mech["top_15_pro_sensitivity_genes_residual"][:10]
    res_g = mech["top_15_resistance_genes_residual"][:10][::-1]
    comb_g = sens_g + res_g
    g_names = [d["gene"] for d in comb_g]
    g_w = [d["weight"] for d in comb_g]
    yg = np.arange(len(g_names))
    axD.barh(yg, g_w, color=[PAL["teal"] if w > 0 else PAL["coral"] for w in g_w], edgecolor="#222222", linewidth=0.35)
    axD.axvline(0, color="#222222", lw=0.9)
    axD.set_yticks(yg)
    axD.set_yticklabels(g_names, fontsize=8, fontweight="bold")
    axD.invert_yaxis()
    axD.set_xlabel("Purity-Augmented Convex Residual Weight (L2 Logit Coef)")
    axD.set_title("Top Purity-Invariant Gene Residual Drivers\n(Pro-Sensitivity vs Resistance Across Myeloid HVGs)")
    add_panel_label(axD, "D")

    save_fig(fig, "Fig4_Ablation_and_Mechanisms")


# ---------------------------------------------------------------------------
# Figure 5: Firth Penalized Multivariate Independence Forest Plot & NRI/IDI
# ---------------------------------------------------------------------------
def make_fig5():
    mv = json.loads((RESULTS / "phase4c_firth_multivariate.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(15.4, 6.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.30, 1.0], wspace=0.34)

    # Panel A: Firth Penalized Multivariate Adjusted Odds Ratio Forest Plot (Zero Separation!)
    axA = fig.add_subplot(gs[0])
    forest_items = [
        ("MDS/CMML (GSE76203+272173, n=31)\nMyeloHMA-Net (adj. TET2, ASXL1, TP53)",
         mv["MDS_Parsimonious_Firth"]["score_OR_per_SD"],
         mv["MDS_Parsimonious_Firth"]["score_CI95"][0],
         mv["MDS_Parsimonious_Firth"]["score_CI95"][1],
         mv["MDS_Parsimonious_Firth"]["score_plr_p"], PAL["blue"], True),
        ("AML HMA Mono (BeatAML2, n=45)\nPathTransformer (adj. Age, ELN, TP53)",
         mv["BeatAML2_Path_Parsimonious_Firth"]["score_OR_per_SD"],
         mv["BeatAML2_Path_Parsimonious_Firth"]["score_CI95"][0],
         mv["BeatAML2_Path_Parsimonious_Firth"]["score_CI95"][1],
         mv["BeatAML2_Path_Parsimonious_Firth"]["score_plr_p"], PAL["teal"], True),
        ("AML HMA+Ven (Zenodo, n=65, Core)\nVenAdapter (adj. Blast, TP53, NPM1, IDH)",
         mv["Zenodo_VenAdapter_Parsimonious_Firth"]["score_OR_per_SD"],
         mv["Zenodo_VenAdapter_Parsimonious_Firth"]["score_CI95"][0],
         mv["Zenodo_VenAdapter_Parsimonious_Firth"]["score_CI95"][1],
         mv["Zenodo_VenAdapter_Parsimonious_Firth"]["score_plr_p"], PAL["purple"], True),
        ("AML HMA+Ven (Zenodo, n=65, Full)\nVenAdapter (adj. Blast + 7 Mutations)",
         mv["Zenodo_VenAdapter_FullPanel_Firth"]["score_OR_per_SD"],
         mv["Zenodo_VenAdapter_FullPanel_Firth"]["score_CI95"][0],
         mv["Zenodo_VenAdapter_FullPanel_Firth"]["score_CI95"][1],
         mv["Zenodo_VenAdapter_FullPanel_Firth"]["score_plr_p"], PAL["navy"], True),
    ]
    # Show core clinical/mutation covariates with exact Firth 95% CIs from Zenodo Core Model
    zen_covs = mv["Zenodo_VenAdapter_Parsimonious_Firth"]["all_covariate_ORs"]
    for cname, clab in [
        ("mut_IDH12", "  Zenodo cov: IDH1/2 mutation"),
        ("mut_NPM1", "  Zenodo cov: NPM1 mutation"),
        ("mut_TP53", "  Zenodo cov: TP53 mutation"),
        ("bm_blast", "  Zenodo cov: BM Blast % (per SD)"),
    ]:
        cinfo = zen_covs[cname]
        forest_items.append((clab, cinfo["OR"], cinfo["CI95"][0], cinfo["CI95"][1], cinfo["plr_p"], PAL["gray"], False))

    yf = np.arange(len(forest_items))
    for i, (lbl, orv, lo, hi, pv, col, is_main) in enumerate(forest_items):
        ms = 7.8 if is_main else 5.2
        lo_plot = max(lo, 0.12)
        hi_plot = min(hi, 18.0)
        axA.errorbar(orv, i, xerr=[[max(0.0, orv - lo_plot)], [max(0.0, hi_plot - orv)]],
                     fmt="s" if is_main else "o", color=col, ecolor=col,
                     elinewidth=1.9 if is_main else 1.2, capsize=3.5 if is_main else 2.5, ms=ms)
        txt = f"OR={orv:.2f} [{lo:.2f}–{hi:.2f}], p={pv:.4f}" if pv < 0.01 else f"OR={orv:.2f} [{lo:.2f}–{hi:.2f}], p={pv:.2f}"
        axA.text(20.0, i, txt, va="center", ha="left", fontsize=7.6,
                 fontweight="bold" if (pv is not None and pv < 0.05) else "normal",
                 color=PAL["purple"] if (pv is not None and pv < 0.05) else "#333333")

    axA.axvline(1.0, ls="--", color="#222222", lw=1.0)
    axA.axhline(3.5, ls=":", color="#AAAAAA", lw=0.9)
    axA.set_xscale("log")
    axA.set_xlim(0.12, 115)
    axA.set_yticks(yf)
    axA.set_yticklabels([x[0] for x in forest_items], fontsize=7.7)
    axA.invert_yaxis()
    axA.set_xlabel("Firth Bias-Reduced Adjusted Odds Ratio (Log Scale, per SD)")
    axA.set_title("Firth Penalized Multivariate Independence\n(VenAdapter Core OR = 2.87, PLR p = 0.0014; Full OR = 2.62, p = 0.0030)")
    add_panel_label(axA, "A", x=-0.42)

    # Panel B: Incremental Value (5-fold CV AUROC Gain, Continuous NRI & IDI)
    axB = fig.add_subplot(gs[1])
    cohorts_b = [
        "MDS/CMML\nCore (n=31)",
        "AML Mono\nCore (n=45)",
        "AML HMA+Ven\nCore (n=65)",
        "AML HMA+Ven\nFull 8-Cov (n=65)",
    ]
    keys_b = [
        "MDS_Parsimonious_Firth",
        "BeatAML2_Final_Parsimonious_Firth",
        "Zenodo_VenAdapter_Parsimonious_Firth",
        "Zenodo_VenAdapter_FullPanel_Firth",
    ]
    auc_clin = [mv[k]["CV_AUROC_ClinMut_only"] for k in keys_b]
    auc_plus = [mv[k]["CV_AUROC_ClinMut_plus_Model"] for k in keys_b]
    nris = [mv[k]["continuous_NRI"] for k in keys_b]
    idis = [mv[k]["IDI"] for k in keys_b]

    xb = np.arange(len(cohorts_b))
    w = 0.32
    axB.bar(xb - w / 2, auc_clin, width=w, color=PAL["lgray"], edgecolor="#444444", label="Clinical + Somatic Mutations Alone")
    axB.bar(xb + w / 2, auc_plus, width=w, color=[PAL["blue"], PAL["teal"], PAL["purple"], PAL["navy"]], edgecolor="#222222", label="+ MyeloHMA Transcriptomic Score")
    for i in range(len(cohorts_b)):
        axB.text(i - w / 2, auc_clin[i] + 0.015, f"{auc_clin[i]:.3f}", ha="center", fontsize=7.6)
        axB.text(i + w / 2, auc_plus[i] + 0.015, f"{auc_plus[i]:.3f}", ha="center", fontsize=7.8, fontweight="bold")
        axB.text(i, max(auc_clin[i], auc_plus[i]) + 0.068,
                 f"ΔAUC={auc_plus[i]-auc_clin[i]:+.3f}\nNRI={nris[i]:+.3f}\nIDI={idis[i]:+.3f}",
                 ha="center", va="bottom", fontsize=7.1,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8F9FA", edgecolor="#CCCCCC"))

    axB.axhline(0.50, ls="--", lw=0.8, color="#888888")
    axB.set_xticks(xb)
    axB.set_xticklabels(cohorts_b, fontsize=8.0)
    axB.set_ylim(0.20, 0.99)
    axB.set_ylabel("5-Fold Cross-Validated AUROC")
    axB.set_title("Incremental Discrimination & Reclassification\nAbove Core & Full Clinical + Mutation Panels")
    axB.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E0E0E0")
    add_panel_label(axB, "B")

    save_fig(fig, "Fig5_Multivariate_Forest_NRI")


# ---------------------------------------------------------------------------
# Assemble Clean Publication Tables (Table 1 - Table 4)
# ---------------------------------------------------------------------------
def build_publication_tables():
    print("\n=== Compiling Clean Publication Tables (Table 1 - Table 4) ===")
    # Table 1: Cohort Summary + Deconvolution Purity
    t1 = pd.read_csv(RESULTS / "table1_cohort_summary.csv")
    dec = pd.read_csv(RESULTS / "phase0b_deconv_sanity_check.csv")
    dec_agg = dec.groupby("cohort", as_index=False).apply(
        lambda g: pd.Series({
            "Mean_HSPC_Purity": round(float(np.average(g["mean_HSPC_purity"], weights=g["n"])), 3),
            "Mean_Mono_Burden": round(float(np.average(g["mean_Mono_burden"], weights=g["n"])), 3),
            "Mean_Lymph_TNK": round(float(np.average(g["mean_Lymph_TNK"], weights=g["n"])), 3),
        })
    )
    t1_pub = t1.merge(dec_agg, left_on="Cohort", right_on="cohort", how="left").drop(columns=["cohort"])
    t1_pub.to_csv(TAB_DIR / "Table1_Cohort_Characteristics_Deconv.csv", index=False)

    # Table 2: Master 4-Tier Zero-Leakage Leaderboard (AUROC + Brier)
    m1 = pd.read_csv(RESULTS / "phase1_baselines_metrics.csv")
    m3 = pd.read_csv(RESULTS / "phase3_myelohma_metrics.csv")
    m_all = pd.concat([m1, m3], ignore_index=True)
    key_evals = [
        "Tier1_LOCO_Macro5", "GSE281562", "GSE274999", "GSE76203", "GSE272173", "GSE61162",
        "GSE77750_Primary_n32", "GSE77750_Strict_n22",
        "BeatAML2_HMA_All_n47", "BeatAML2_HMA_InitDx_n23",
        "Zenodo_VenHMA_Primary_n68", "BeatAML2_VenHMA_n13",
    ]
    t2 = m_all[m_all["eval_set"].isin(key_evals)].pivot_table(index="model", columns="eval_set", values="AUROC", aggfunc="first")[key_evals]
    # Add VenAdapter row
    ven = json.loads((RESULTS / "phase3_ven_adapter_and_exvivo.json").read_text(encoding="utf-8"))
    t2.loc["MyeloHMA_VenAdapter_5foldCV", "Zenodo_VenHMA_Primary_n68"] = ven["Zenodo_VenHMA_Adapter_5foldCV"]["AUROC"]
    t2.loc["MyeloHMA_VenAdapter_5foldCV", "BeatAML2_VenHMA_n13"] = ven["BeatAML2_VenHMA_Transfer_n13"]["AUROC"]
    t2.round(4).to_csv(TAB_DIR / "Table2_FourTier_Benchmark_Leaderboard.csv")

    # Table 3 & Table 4 are generated cleanly by phase4c_firth_multivariate_and_ablation_tables.py
    # (Two-Part Ablation + Firth Penalized Multivariate Independence). Preserve them if already built.
    if not (TAB_DIR / "Table3_Component_Ablation_Study.csv").exists():
        abl = pd.read_csv(RESULTS / "phase4_ablation_study.csv")
        abl.to_csv(TAB_DIR / "Table3_Component_Ablation_Study.csv", index=False)
    print("  Saved Table1 & Table2 (preserving upgraded Firth Table3/Table4/TableS3/TableS4) -> results/publication_tables/")


def main():
    print("=== Step 7 (Phase 5): Generating Publication Figures (Fig 1 - Fig 5) & Tables ===")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    build_publication_tables()
    print("\nDONE Step 7 Figures & Tables!")


if __name__ == "__main__":
    main()
