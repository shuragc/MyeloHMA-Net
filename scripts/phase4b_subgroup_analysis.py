#!/usr/bin/env python3
"""
Phase 4b: Comprehensive Genomic & Clinical Subgroup Stratification Analysis
===========================================================================
Evaluates MyeloHMA-Net, MyeloHMA-PathTransformer, MyeloHMA-VenAdapter, Rank_ElasticNet,
and HMA-29 across clinically decisive genomic and microenvironment subgroups:
  1. Somatic Driver Mutations:
     - TP53 (mut vs WT) across MDS/CMML, BeatAML2 AML HMA-mono, Zenodo AML Ven-HMA
     - TET2 (mut vs WT), ASXL1 (mut vs WT), TET2-mut/ASXL1-WT (classic HMA-sensitive genotype!)
     - DNMT3A, RUNX1, SRSF2, IDH1/2, NPM1, FLT3
  2. Disease, Drug & Sorting-Purity Strata:
     - Tier 1 Disease: MDS vs CMML (and AZA vs DEC)
     - GSE281562 Platform/Purity Batch: GPL11154 (HSPC 0.46) vs GPL21290 (HSPC 0.81)
     - Microenvironment Polarity: Primitive LSC-high vs Monocytic-high (log2_LSC_vs_Mono)
     - AML Clinical Risk: ELN-2017 Adverse vs Non-Adverse; Initial Dx vs Relapsed/Refractory
  3. Formal Statistical Tests:
     - Per-subgroup AUROC (bootstrap 95% CI), Responder rate, Mean predicted probability
     - Score distribution shift across mutation genotypes (MWU p)
     - Formal Logistic Interaction Test (Response ~ Score + Genotype + Score*Genotype)
     - Within-genotype survival stratification (e.g., TP53-WT vs TP53-mut OS in Zenodo_VenHMA!)

Saves:
  - results/publication_tables/TableS1_Genomic_Clinical_Subgroups.csv
  - results/phase4b_subgroup_details.json
"""

import json
import re
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

from eval_utils import evaluate_binary, evaluate_survival

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TAB_DIR = RESULTS / "publication_tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)


def attach_gse76203_mutations(obs: pd.DataFrame) -> pd.DataFrame:
    """Attach verified GSE76203 Supplementary Table 7 oncogenic somatic mutations (SFRS2 -> SRSF2)."""
    obs = obs.copy()
    g76_mut_path = ROOT / "data" / "non_sequencing" / "clinical_metadata" / "hma29_curated" / "GSE76203_mutation.xlsx"
    if not g76_mut_path.exists():
        return obs
    df_m76 = pd.read_excel(g76_mut_path, sheet_name="Supplementary Table 7", header=None)
    cur_pd, pd_muts = None, {}
    for _, row in df_m76.iterrows():
        v1 = str(row[1]).strip() if pd.notna(row[1]) else ""
        if re.match(r"^PD\d+$", v1):
            cur_pd = v1
            pd_muts.setdefault(cur_pd, set())
        v2 = str(row[2]).strip() if pd.notna(row[2]) else ""
        v3 = str(row[3]).strip() if pd.notna(row[3]) else ""
        if cur_pd and "_" in v2 and "Oncogenic" in v3:
            g = v2.split("_")[0].upper()
            if g == "SFRS2":
                g = "SRSF2"
            pd_muts[cur_pd].add(g)

    for sid in obs.index[obs["study"] == "GSE76203"]:
        m_pd = re.search(r"(PD\d+)", str(obs.at[sid, "patient_id"]))
        if m_pd and m_pd.group(1) in pd_muts:
            gset = pd_muts[m_pd.group(1)]
            for mg in ("TET2", "ASXL1", "TP53", "DNMT3A", "SRSF2", "RUNX1", "IDH1", "IDH2", "U2AF1", "NRAS"):
                col = f"mut_{mg}"
                if col in obs.columns:
                    obs.at[sid, col] = 1.0 if mg in gset else 0.0
    return obs


def interaction_p_value(y, score, group_bin):
    """Formal logistic regression interaction test: logit(P(Y=1)) ~ z(score) + g + z(score)*g."""
    ok = np.isfinite(y) & np.isfinite(score) & np.isfinite(group_bin)
    y, s, g = y[ok].astype(int), score[ok].astype(float), group_bin[ok].astype(float)
    if len(y) < 16 or len(np.unique(y)) < 2 or len(np.unique(g)) < 2:
        return None
    if min((g == 1).sum(), (g == 0).sum()) < 4:
        return None
    s_z = (s - s.mean()) / (s.std() + 1e-6)
    X = pd.DataFrame({"const": 1.0, "score": s_z, "group": g, "inter": s_z * g})
    try:
        res = sm.Logit(y, X).fit(disp=False, maxiter=100)
        p = float(res.pvalues["inter"])
        return round(p, 4) if np.isfinite(p) else None
    except Exception:
        return None


def safe_stratum_row(cohort_label, domain, subgroup, sub_df, primary_col, ref_col="pred_HMA29_exact_log2cnt", eln_col="pred_Rank_ElasticNet", inter_p=None):
    y = sub_df["y_primary"].values
    ok = np.isfinite(y) & np.isfinite(sub_df[primary_col].values)
    sub_df = sub_df.loc[ok]
    n = len(sub_df)
    if n == 0:
        return None
    y = sub_df["y_primary"].values.astype(int)
    n_r = int((y == 1).sum())
    n_nr = int((y == 0).sum())
    p_my = sub_df[primary_col].values.astype(float)
    p_h29 = sub_df[ref_col].values.astype(float) if ref_col in sub_df.columns else np.full(n, np.nan)
    p_el = sub_df[eln_col].values.astype(float) if eln_col in sub_df.columns else np.full(n, np.nan)

    if n_r >= 2 and n_nr >= 2:
        r_my = evaluate_binary(y, p_my, fixed_threshold=0.5, n_boot=400)
        auc_my, ci_lo, ci_hi, p_mwu = r_my["AUROC"], r_my["CI_lo"], r_my["CI_hi"], r_my["p_MWU"]
        auc_h29 = round(float(roc_auc_score(y, p_h29)), 4) if np.isfinite(p_h29).all() else np.nan
        auc_el = round(float(roc_auc_score(y, p_el)), 4) if np.isfinite(p_el).all() else np.nan
    elif n_r >= 1 and n_nr >= 1:
        auc_my = round(float(roc_auc_score(y, p_my)), 4)
        ci_lo, ci_hi, p_mwu = np.nan, np.nan, np.nan
        auc_h29 = round(float(roc_auc_score(y, p_h29)), 4) if np.isfinite(p_h29).all() else np.nan
        auc_el = round(float(roc_auc_score(y, p_el)), 4) if np.isfinite(p_el).all() else np.nan
    else:
        auc_my, ci_lo, ci_hi, p_mwu, auc_h29, auc_el = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

    return {
        "Cohort": cohort_label,
        "Model": primary_col.replace("pred_", ""),
        "Stratification_Axis": domain,
        "Subgroup": subgroup,
        "N": n,
        "N_R": n_r,
        "N_NR": n_nr,
        "Response_Rate": round(n_r / n, 4),
        "Mean_Pred_Prob": round(float(np.mean(p_my)), 4),
        "Model_AUROC": auc_my,
        "CI95_lo": ci_lo,
        "CI95_hi": ci_hi,
        "MWU_p": p_mwu,
        "Rank_ElasticNet_AUROC": auc_el,
        "HMA29_AUROC": auc_h29,
        "Interaction_p": inter_p,
    }


def main():
    print("=== Phase 4b: Comprehensive Genomic & Clinical Subgroup Stratification ===")
    ad_lab = ad.read_h5ad(PROC / "labeled_cohorts.h5ad")
    preds = pd.read_csv(RESULTS / "phase3_myelohma_predictions.csv", index_col=0)
    obs = attach_gse76203_mutations(ad_lab.obs)
    for c in preds.columns:
        if c.startswith("pred_"):
            obs[c] = preds[c]

    obs["mut_IDH12"] = np.where(
        obs["mut_IDH1"].notna() | obs["mut_IDH2"].notna(),
        ((obs["mut_IDH1"].fillna(0) > 0) | (obs["mut_IDH2"].fillna(0) > 0)).astype(float),
        np.nan,
    )
    obs["TET2mut_ASXL1wt"] = np.where(
        obs["mut_TET2"].notna() & obs["mut_ASXL1"].notna(),
        ((obs["mut_TET2"] == 1) & (obs["mut_ASXL1"] == 0)).astype(float),
        np.nan,
    )
    obs["eln_adverse"] = np.where(
        obs["eln2017"].astype(str).str.len() > 0,
        obs["eln2017"].astype(str).str.contains("Adverse", case=False, na=False).astype(float),
        np.nan,
    )

    rows = []
    details = {"genotype_score_shifts": {}, "within_genotype_survival": {}}

    # ------------------------------------------------------------------
    # 1. Tier 1 MDS/CMML (n=141) Clinical, Disease, Drug & Purity Strata
    # ------------------------------------------------------------------
    df_t1 = obs[(obs["tier"] == "Tier1_MDS_RNAseq") & obs["y_primary"].notna()].copy()
    # Disease: MDS vs CMML
    is_cmml = df_t1["study"].isin(["GSE76203", "GSE61162"]).astype(float)
    ip = interaction_p_value(df_t1["y_primary"].values, df_t1["pred_MyeloHMA_Net_Final"].values, is_cmml.values)
    rows.append(safe_stratum_row("Tier1_MDS_CMML", "Disease_Entity", "MDS / MDS-sAML (GSE281562+274999+272173)", df_t1[is_cmml == 0], "pred_MyeloHMA_Net_Final", inter_p=ip))
    rows.append(safe_stratum_row("Tier1_MDS_CMML", "Disease_Entity", "CMML (GSE76203+GSE61162)", df_t1[is_cmml == 1], "pred_MyeloHMA_Net_Final", inter_p=ip))

    # Drug: AZA vs DEC
    is_dec = (df_t1["drug"] == "DEC").astype(float)
    ip = interaction_p_value(df_t1["y_primary"].values, df_t1["pred_MyeloHMA_Net_Final"].values, is_dec.values)
    rows.append(safe_stratum_row("Tier1_MDS_CMML", "HMA_Agent", "Azacitidine (AZA)", df_t1[is_dec == 0], "pred_MyeloHMA_Net_Final", inter_p=ip))
    rows.append(safe_stratum_row("Tier1_MDS_CMML", "HMA_Agent", "Decitabine (DEC, GSE61162)", df_t1[is_dec == 1], "pred_MyeloHMA_Net_Final", inter_p=ip))

    # GSE281562 Platform / Hidden Purity Split
    df_281 = df_t1[df_t1["study"] == "GSE281562"].copy()
    is_hi = (df_281["cohort"] == "GSE281562_GPL21290").astype(float)
    ip = interaction_p_value(df_281["y_primary"].values, df_281["pred_MyeloHMA_Net_Final"].values, is_hi.values)
    rows.append(safe_stratum_row("GSE281562_Unseen", "Platform_Purity", "GPL11154 (Low HSPC Purity=0.46)", df_281[is_hi == 0], "pred_MyeloHMA_Net_Final", inter_p=ip))
    rows.append(safe_stratum_row("GSE281562_Unseen", "Platform_Purity", "GPL21290 (High HSPC Purity=0.81)", df_281[is_hi == 1], "pred_MyeloHMA_Net_Final", inter_p=ip))

    # ------------------------------------------------------------------
    # 2. MDS/CMML Somatic Mutations (GSE76203 + GSE272173, n=31 sequenced)
    # ------------------------------------------------------------------
    df_mds_mut = obs[obs["study"].isin(["GSE76203", "GSE272173"]) & obs["y_primary"].notna() & obs["mut_TET2"].notna()].copy()
    for gcol, gname in [
        ("mut_TET2", "TET2"),
        ("mut_ASXL1", "ASXL1"),
        ("TET2mut_ASXL1wt", "TET2-mut / ASXL1-WT"),
        ("mut_TP53", "TP53"),
        ("mut_DNMT3A", "DNMT3A"),
        ("mut_SRSF2", "SRSF2"),
        ("mut_RUNX1", "RUNX1"),
    ]:
        sub_v = df_mds_mut[df_mds_mut[gcol].notna()]
        m1 = sub_v[gcol] == 1
        m0 = sub_v[gcol] == 0
        ip = interaction_p_value(sub_v["y_primary"].values, sub_v["pred_MyeloHMA_Net_Final"].values, m1.astype(float).values)
        rows.append(safe_stratum_row("MDS_CMML_Mutated", f"Mutation_{gname}", f"{gname}-mut", sub_v[m1], "pred_MyeloHMA_Net_Final", inter_p=ip))
        rows.append(safe_stratum_row("MDS_CMML_Mutated", f"Mutation_{gname}", f"{gname}-WT", sub_v[m0], "pred_MyeloHMA_Net_Final", inter_p=ip))
        if m1.sum() >= 3 and m0.sum() >= 3:
            _, p_sh = mannwhitneyu(sub_v.loc[m1, "pred_MyeloHMA_Net_Final"], sub_v.loc[m0, "pred_MyeloHMA_Net_Final"])
            details["genotype_score_shifts"][f"MDS_{gname}"] = {
                "n_mut": int(m1.sum()), "mean_mut": round(float(sub_v.loc[m1, "pred_MyeloHMA_Net_Final"].mean()), 4),
                "n_wt": int(m0.sum()), "mean_wt": round(float(sub_v.loc[m0, "pred_MyeloHMA_Net_Final"].mean()), 4),
                "mwu_p": round(float(p_sh), 4),
            }

    # ------------------------------------------------------------------
    # 3. Tier 4A AML HMA Monotherapy (BeatAML2_HMA_mono, n=47)
    # ------------------------------------------------------------------
    df_b = obs[(obs["cohort"] == "BeatAML2_HMA_mono") & obs["y_primary"].notna()].copy()
    for pcol in ("pred_MyeloHMA_PathTransformer", "pred_MyeloHMA_Net_Final"):
        # Mutations
        for gcol, gname in [
            ("mut_TP53", "TP53"),
            ("mut_TET2", "TET2"),
            ("mut_ASXL1", "ASXL1"),
            ("TET2mut_ASXL1wt", "TET2-mut / ASXL1-WT"),
            ("mut_DNMT3A", "DNMT3A"),
            ("mut_IDH12", "IDH1/2"),
            ("mut_RUNX1", "RUNX1"),
            ("mut_NPM1", "NPM1"),
            ("mut_SRSF2", "SRSF2"),
        ]:
            sub_v = df_b[df_b[gcol].notna()]
            m1, m0 = sub_v[gcol] == 1, sub_v[gcol] == 0
            ip = interaction_p_value(sub_v["y_primary"].values, sub_v[pcol].values, m1.astype(float).values)
            rows.append(safe_stratum_row("BeatAML2_HMA_Mono", f"Mutation_{gname}", f"{gname}-mut", sub_v[m1], pcol, inter_p=ip))
            rows.append(safe_stratum_row("BeatAML2_HMA_Mono", f"Mutation_{gname}", f"{gname}-WT", sub_v[m0], pcol, inter_p=ip))
            if pcol == "pred_MyeloHMA_PathTransformer" and m1.sum() >= 3 and m0.sum() >= 3:
                _, p_sh = mannwhitneyu(sub_v.loc[m1, pcol], sub_v.loc[m0, pcol])
                details["genotype_score_shifts"][f"BeatAML2_HMA_{gname}"] = {
                    "n_mut": int(m1.sum()), "mean_mut": round(float(sub_v.loc[m1, pcol].mean()), 4),
                    "n_wt": int(m0.sum()), "mean_wt": round(float(sub_v.loc[m0, pcol].mean()), 4),
                    "mwu_p": round(float(p_sh), 4),
                }

        # ELN-2017 Risk, Initial Dx vs Relapsed, Specimen Type (BMMNC vs PBMC), Microenvironment Polarity
        sub_eln = df_b[df_b["eln_adverse"].notna()]
        m_adv = sub_eln["eln_adverse"] == 1
        ip = interaction_p_value(sub_eln["y_primary"].values, sub_eln[pcol].values, m_adv.astype(float).values)
        rows.append(safe_stratum_row("BeatAML2_HMA_Mono", "ELN2017_Risk", "ELN Adverse", sub_eln[m_adv], pcol, inter_p=ip))
        rows.append(safe_stratum_row("BeatAML2_HMA_Mono", "ELN2017_Risk", "ELN Favorable/Intermediate", sub_eln[~m_adv], pcol, inter_p=ip))

        m_init = df_b["is_initial_dx"] == 1
        ip = interaction_p_value(df_b["y_primary"].values, df_b[pcol].values, m_init.astype(float).values)
        rows.append(safe_stratum_row("BeatAML2_HMA_Mono", "Disease_Stage", "Initial Diagnosis", df_b[m_init], pcol, inter_p=ip))
        rows.append(safe_stratum_row("BeatAML2_HMA_Mono", "Disease_Stage", "Relapsed / Secondary / Transformed", df_b[~m_init], pcol, inter_p=ip))

        m_bm = df_b["cell_type"] == "BMMNC"
        ip = interaction_p_value(df_b["y_primary"].values, df_b[pcol].values, m_bm.astype(float).values)
        rows.append(safe_stratum_row("BeatAML2_HMA_Mono", "Specimen_Type", "Unsorted BMMNC", df_b[m_bm], pcol, inter_p=ip))
        rows.append(safe_stratum_row("BeatAML2_HMA_Mono", "Specimen_Type", "Unsorted PBMC", df_b[~m_bm], pcol, inter_p=ip))

        med_lsc = df_b["deconv_log2_LSC_vs_Mono"].median()
        m_prim = df_b["deconv_log2_LSC_vs_Mono"] >= med_lsc
        ip = interaction_p_value(df_b["y_primary"].values, df_b[pcol].values, m_prim.astype(float).values)
        rows.append(safe_stratum_row("BeatAML2_HMA_Mono", "Microenvironment", "Primitive / HSPC-High", df_b[m_prim], pcol, inter_p=ip))
        rows.append(safe_stratum_row("BeatAML2_HMA_Mono", "Microenvironment", "Monocytic-Enriched", df_b[~m_prim], pcol, inter_p=ip))

    # ------------------------------------------------------------------
    # 4. Tier 4B AML HMA+Venetoclax (Zenodo_VenHMA, n=68)
    # ------------------------------------------------------------------
    df_z = obs[(obs["cohort"] == "Zenodo_VenHMA") & obs["y_primary"].notna()].copy()
    pcol_z = "pred_MyeloHMA_VenAdapter_OOF"
    for gcol, gname in [
        ("mut_TP53", "TP53"),
        ("mut_TET2", "TET2"),
        ("mut_ASXL1", "ASXL1"),
        ("mut_DNMT3A", "DNMT3A"),
        ("mut_IDH12", "IDH1/2"),
        ("mut_NPM1", "NPM1"),
        ("mut_RUNX1", "RUNX1"),
        ("mut_FLT3", "FLT3"),
        ("mut_SRSF2", "SRSF2"),
    ]:
        sub_v = df_z[df_z[gcol].notna()]
        m1, m0 = sub_v[gcol] == 1, sub_v[gcol] == 0
        ip = interaction_p_value(sub_v["y_primary"].values, sub_v[pcol_z].values, m1.astype(float).values)
        rows.append(safe_stratum_row("Zenodo_VenHMA", f"Mutation_{gname}", f"{gname}-mut", sub_v[m1], pcol_z, inter_p=ip))
        rows.append(safe_stratum_row("Zenodo_VenHMA", f"Mutation_{gname}", f"{gname}-WT", sub_v[m0], pcol_z, inter_p=ip))
        if m1.sum() >= 3 and m0.sum() >= 3:
            _, p_sh = mannwhitneyu(sub_v.loc[m1, pcol_z], sub_v.loc[m0, pcol_z])
            details["genotype_score_shifts"][f"Zenodo_VenHMA_{gname}"] = {
                "n_mut": int(m1.sum()), "mean_mut": round(float(sub_v.loc[m1, pcol_z].mean()), 4),
                "n_wt": int(m0.sum()), "mean_wt": round(float(sub_v.loc[m0, pcol_z].mean()), 4),
                "mwu_p": round(float(p_sh), 4),
            }
            # Within-genotype OS survival stratification for key AML drivers (TP53, IDH1/2, ASXL1, TET2)
            if gname in ("TP53", "ASXL1", "TET2", "IDH1/2", "NPM1", "RUNX1"):
                for tag, mask_g in [(f"{gname}-mut", m1), (f"{gname}-WT", m0)]:
                    sg = sub_v[mask_g]
                    if len(sg) >= 8 and sg["os_event"].sum() >= 4:
                        sres = evaluate_survival(sg["os_days"].values, sg["os_event"].values, sg[pcol_z].values)
                        details["within_genotype_survival"][f"Zenodo_{tag}"] = sres

    # Zenodo Microenvironment (Primitive vs Monocytic) & Blast Burden (>=50% vs <50%)
    med_z = df_z["deconv_log2_LSC_vs_Mono"].median()
    m_zp = df_z["deconv_log2_LSC_vs_Mono"] >= med_z
    ip = interaction_p_value(df_z["y_primary"].values, df_z[pcol_z].values, m_zp.astype(float).values)
    rows.append(safe_stratum_row("Zenodo_VenHMA", "Microenvironment", "Primitive / LSC-High", df_z[m_zp], pcol_z, inter_p=ip))
    rows.append(safe_stratum_row("Zenodo_VenHMA", "Microenvironment", "Monocytic-Shifted", df_z[~m_zp], pcol_z, inter_p=ip))

    df_zb = df_z[df_z["bm_blast"].notna()]
    m_b50 = df_zb["bm_blast"] >= 50
    ip = interaction_p_value(df_zb["y_primary"].values, df_zb[pcol_z].values, m_b50.astype(float).values)
    rows.append(safe_stratum_row("Zenodo_VenHMA", "BM_Blast_Burden", "BM Blasts ≥ 50%", df_zb[m_b50], pcol_z, inter_p=ip))
    rows.append(safe_stratum_row("Zenodo_VenHMA", "BM_Blast_Burden", "BM Blasts < 50%", df_zb[~m_b50], pcol_z, inter_p=ip))

    # Clean & Save
    df_sub = pd.DataFrame([r for r in rows if r is not None])
    df_sub.to_csv(TAB_DIR / "TableS1_Genomic_Clinical_Subgroups.csv", index=False)
    (RESULTS / "phase4b_subgroup_details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")

    # Print crisp highlights
    print("\n=== KEY GENOMIC & CLINICAL SUBGROUP HIGHLIGHTS ===")
    for cname in ("Tier1_MDS_CMML", "GSE281562_Unseen", "MDS_CMML_Mutated", "BeatAML2_HMA_Mono", "Zenodo_VenHMA"):
        sub = df_sub[df_sub["Cohort"] == cname]
        if cname == "BeatAML2_HMA_Mono":
            sub = sub[sub["Model"] == "MyeloHMA_PathTransformer"]
        print(f"\n--- {cname} ---")
        cols = ["Stratification_Axis", "Subgroup", "N", "N_R", "Response_Rate", "Model_AUROC", "Rank_ElasticNet_AUROC", "HMA29_AUROC", "Interaction_p"]
        print(sub[cols].to_string(index=False))

    print("\n=== GENOTYPE SCORE SHIFTS (MWU) ===")
    for k, v in details["genotype_score_shifts"].items():
        if v["mwu_p"] < 0.15 or any(g in k for g in ("TP53", "TET2", "ASXL1", "IDH1/2", "NPM1")):
            print(f"  {k:24s}: mut(n={v['n_mut']:2d})={v['mean_mut']:.3f} vs WT(n={v['n_wt']:2d})={v['mean_wt']:.3f} (p={v['mwu_p']:.4f})")

    print("\n=== ZENODO WITHIN-GENOTYPE OS STRATIFICATION ===")
    for k, v in details["within_genotype_survival"].items():
        print(f"  {k:20s}: n={v['n']:2d} (ev={v['events']:2d}) | C-index={v['c_index']:.4f} | Cox HR/SD={v['cox_HR_per_SD']:.3f} (p={v['cox_p']:.4f}) | medOS={v['med_OS_high_days']} vs {v['med_OS_low_days']}d")


if __name__ == "__main__":
    main()
