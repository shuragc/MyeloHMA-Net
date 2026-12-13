#!/usr/bin/env python3
"""
Phase 4c: Statistically Rigorous Multivariate Independence (Firth Bias-Reduced Penalized
Logistic Regression + Parsimonious Clinical-Core Models Respecting EPV Guidelines)
AND Restructured Publication Tables (Table 3, Table 4, Table S3).

Eliminates small-sample complete-separation artifacts (e.g., OR = 6e11 for NPM1, OR = 0.0
for RUNX1) and over-parameterized baseline CV collapse (Clin+Mut CV AUROC < 0.45).

Saves:
  - results/phase4c_firth_multivariate.json
  - results/publication_tables/Table3_Component_Ablation_Study.csv
  - results/publication_tables/Table4_Multivariate_Independence_NRI_IDI.csv
  - results/publication_tables/TableS3_VenAdapter_Ablation_and_Calibration.csv
"""

import json
import re
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from firth_logit import fit_firth_logit

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TAB_DIR = RESULTS / "publication_tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)


def attach_gse76203_mutations(obs: pd.DataFrame) -> pd.DataFrame:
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


def compute_nri_idi(y_true, p_old, p_new):
    y = np.asarray(y_true, dtype=np.int32)
    po = np.asarray(p_old, dtype=np.float64)
    pn = np.asarray(p_new, dtype=np.float64)
    ev, nev = (y == 1), (y == 0)
    nri_ev = float((pn[ev] > po[ev]).mean() - (pn[ev] < po[ev]).mean())
    nri_nev = float((pn[nev] < po[nev]).mean() - (pn[nev] > po[nev]).mean())
    idi = float((pn[ev].mean() - pn[nev].mean()) - (po[ev].mean() - po[nev].mean()))
    return {
        "continuous_NRI": round(nri_ev + nri_nev, 4),
        "NRI_events": round(nri_ev, 4),
        "NRI_nonevents": round(nri_nev, 4),
        "IDI": round(idi, 4),
    }


def fit_firth_multivariate(df: pd.DataFrame, y_col: str, score_col: str, cov_cols: list, label: str, spec_type: str):
    sub = df[[y_col, score_col] + cov_cols].dropna().copy()
    kept = []
    for c in cov_cols:
        if sub[c].std() > 1e-6:
            if set(sub[c].unique()).issubset({0.0, 1.0}) and min((sub[c] == 1).sum(), (sub[c] == 0).sum()) < 2:
                continue
            kept.append(c)

    y = sub[y_col].values.astype(int)
    feat_cols = [score_col] + kept
    X_df = sub[feat_cols].copy()
    for c in feat_cols:
        if not set(X_df[c].unique()).issubset({0.0, 1.0}):
            X_df[c] = (X_df[c] - X_df[c].mean()) / (X_df[c].std() + 1e-6)

    X_mat = np.column_stack([np.ones(len(y)), X_df.values])
    fres = fit_firth_logit(X_mat, y)

    all_coefs = {}
    for j, c in enumerate(feat_cols, start=1):
        all_coefs[c] = {
            "OR": round(float(fres["or"][j]), 3),
            "CI95": [round(float(fres["or_ci_lo"][j]), 3), round(float(fres["or_ci_hi"][j]), 3)],
            "wald_p": round(float(fres["wald_p"][j]), 5),
            "plr_p": round(float(fres["plr_p"][j]), 5),
        }

    # Nested 5-fold CV incremental value using L2-regularized logistic regression
    # (standardize continuous covariates strictly within each fold -> zero leakage!)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_base, oof_comb = np.zeros(len(y)), np.zeros(len(y))
    X_raw_base = sub[kept].values.astype(np.float64)
    X_raw_comb = sub[[score_col] + kept].values.astype(np.float64)
    is_bin_base = [set(sub[c].unique()).issubset({0.0, 1.0}) for c in kept]
    is_bin_comb = [False] + is_bin_base

    for ti, vi in skf.split(X_raw_comb, y):
        Xb_tr, Xb_va = X_raw_base[ti].copy(), X_raw_base[vi].copy()
        Xc_tr, Xc_va = X_raw_comb[ti].copy(), X_raw_comb[vi].copy()
        for j, isb in enumerate(is_bin_base):
            if not isb:
                m, s = Xb_tr[:, j].mean(), Xb_tr[:, j].std() + 1e-6
                Xb_tr[:, j] = (Xb_tr[:, j] - m) / s
                Xb_va[:, j] = (Xb_va[:, j] - m) / s
        for j, isb in enumerate(is_bin_comb):
            if not isb:
                m, s = Xc_tr[:, j].mean(), Xc_tr[:, j].std() + 1e-6
                Xc_tr[:, j] = (Xc_tr[:, j] - m) / s
                Xc_va[:, j] = (Xc_va[:, j] - m) / s

        c1 = LogisticRegression(C=0.25, class_weight="balanced", max_iter=500)
        c1.fit(Xb_tr, y[ti])
        oof_base[vi] = c1.predict_proba(Xb_va)[:, 1]

        c2 = LogisticRegression(C=0.25, class_weight="balanced", max_iter=500)
        c2.fit(Xc_tr, y[ti])
        oof_comb[vi] = c2.predict_proba(Xc_va)[:, 1]

    auc_base = float(roc_auc_score(y, oof_base))
    auc_comb = float(roc_auc_score(y, oof_comb))
    nri_idi = compute_nri_idi(y, oof_base, oof_comb)
    epv = round(float(min(y.sum(), (1 - y).sum()) / max(len(feat_cols), 1)), 2)

    return {
        "label": label,
        "specification": spec_type,
        "method": "Firth_Penalized_Logit",
        "n": int(len(sub)),
        "events_R": int(y.sum()),
        "n_predictors": int(len(feat_cols)),
        "min_EPV": epv,
        "covariates_adjusted": kept,
        "score_OR_per_SD": all_coefs[score_col]["OR"],
        "score_CI95": all_coefs[score_col]["CI95"],
        "score_wald_p": all_coefs[score_col]["wald_p"],
        "score_plr_p": all_coefs[score_col]["plr_p"],
        "CV_AUROC_ClinMut_only": round(auc_base, 4),
        "CV_AUROC_ClinMut_plus_Model": round(auc_comb, 4),
        "delta_AUROC": round(auc_comb - auc_base, 4),
        **nri_idi,
        "all_covariate_ORs": all_coefs,
        "converged": bool(fres["converged"]),
    }


def fit_penalized_cox(df: pd.DataFrame, score_col: str, cov_cols: list, label: str, spec_type: str):
    sub = df[["os_days", "os_event", score_col] + cov_cols].dropna().copy()
    sub = sub[sub["os_days"] > 0]
    kept = []
    for c in cov_cols:
        if sub[c].std() > 1e-6:
            if set(sub[c].unique()).issubset({0.0, 1.0}) and min((sub[c] == 1).sum(), (sub[c] == 0).sum()) < 2:
                continue
            kept.append(c)
    cox_df = sub[["os_days", "os_event", score_col] + kept].copy()
    for c in [score_col] + kept:
        if not set(cox_df[c].unique()).issubset({0.0, 1.0}):
            cox_df[c] = (cox_df[c] - cox_df[c].mean()) / (cox_df[c].std() + 1e-6)
    cph = CoxPHFitter(penalizer=0.05)
    cph.fit(cox_df, duration_col="os_days", event_col="os_event")
    hr = float(np.exp(cph.params_[score_col]))
    ci = np.exp(cph.confidence_intervals_.loc[score_col].values)
    p = float(cph.summary.loc[score_col, "p"])
    all_hrs = {}
    for c in [score_col] + kept:
        ci_c = np.exp(cph.confidence_intervals_.loc[c].values)
        all_hrs[c] = {
            "HR": round(float(np.exp(cph.params_[c])), 3),
            "CI95": [round(float(ci_c[0]), 3), round(float(ci_c[1]), 3)],
            "p": round(float(cph.summary.loc[c, "p"]), 5),
        }
    return {
        "label": label,
        "specification": spec_type,
        "method": "Penalized_CoxPH",
        "n": int(len(sub)),
        "deaths": int(sub["os_event"].sum()),
        "covariates_adjusted": kept,
        "score_HR_per_SD": round(hr, 3),
        "score_CI95": [round(float(ci[0]), 3), round(float(ci[1]), 3)],
        "score_multivar_cox_p": round(p, 5),
        "concordance": round(float(cph.concordance_index_), 4),
        "all_covariate_HRs": all_hrs,
    }


def build_restructured_tables(mv_res: dict):
    # ------------------------------------------------------------------
    # Table 3: Clean Two-Part Backbone Ablation + Dual-Stream Hybrid Fusion
    # ------------------------------------------------------------------
    abl = pd.read_csv(RESULTS / "phase4_ablation_study.csv").set_index("Variant")
    ref = abl.loc["2_PathTransformer_Only"]

    def delta_str(val, ref_val):
        d = val - ref_val
        return f"{d:+.4f}"

    t3_rows = []
    backbone_order = [
        ("2_PathTransformer_Only", "Part A: Backbone Reference", "MyeloHMA-PathTransformer (Full SSL + Purity Mixing + Cond. Align + Deconv)"),
        ("3_No_Pretraining", "Part A: Backbone Ablation", "w/o 2,000-Sample SSL Pretraining"),
        ("4_No_Purity_Mixing", "Part A: Backbone Ablation", "w/o In-Silico Purity Mixing (SSL & Finetune)"),
        ("5_Marginal_DANN_vs_Cond", "Part A: Backbone Ablation", "Marginal DANN (replaces Class-Cond. SupCon+MMD)"),
        ("6_No_Domain_Alignment", "Part A: Backbone Ablation", "w/o Domain Alignment Loss"),
        ("7_No_Deconvolution", "Part A: Backbone Ablation", "w/o Explicit Deconvolution Token"),
        ("1_Full_MyeloHMA_Net", "Part B: Hybrid Fusion (+Wide)", "Full MyeloHMA-Net (PathTransformer + Purity-Augmented Convex Gene Residual)"),
    ]
    for key, section, desc in backbone_order:
        r = abl.loc[key]
        is_ref = (key == "2_PathTransformer_Only")
        t3_rows.append({
            "Section": section,
            "Variant": desc,
            "Tier1_Macro5": round(float(r["Tier1_Macro5"]), 4),
            "Delta_Tier1_vs_Ref": "Ref" if is_ref else delta_str(r["Tier1_Macro5"], ref["Tier1_Macro5"]),
            "GSE281562_n76": round(float(r["GSE281562"]), 4),
            "Tier2_Array_n32": round(float(r["Tier2_GSE77750_n32"]), 4),
            "Delta_Array_vs_Ref": "Ref" if is_ref else delta_str(r["Tier2_GSE77750_n32"], ref["Tier2_GSE77750_n32"]),
            "Tier2_Strict_n22": round(float(r["Tier2_GSE77750_n22"]), 4),
            "Tier4A_AML_BMMNC_n47": round(float(r["Tier4A_BeatAML2_n47"]), 4),
            "Delta_AML_vs_Ref": "Ref" if is_ref else delta_str(r["Tier4A_BeatAML2_n47"], ref["Tier4A_BeatAML2_n47"]),
            "Tier4A_InitDx_n23": round(float(r["Tier4A_BeatAML2_InitDx_n23"]), 4),
        })
    pd.DataFrame(t3_rows).to_csv(TAB_DIR / "Table3_Component_Ablation_Study.csv", index=False)

    # ------------------------------------------------------------------
    # Table 4: Firth Penalized Multivariate Independence (Parsimonious + Full)
    # ------------------------------------------------------------------
    t4_rows = []
    for k, v in mv_res.items():
        t4_rows.append({
            "Analysis": k,
            "Specification": v["specification"],
            "Method": v["method"],
            "Cohort_Description": v["label"],
            "N_Complete": v["n"],
            "Events": v.get("events_R", v.get("deaths")),
            "Covariates": ", ".join(v["covariates_adjusted"]),
            "Adj_OR_or_HR_per_SD": v.get("score_OR_per_SD", v.get("score_HR_per_SD")),
            "CI95_lo": v["score_CI95"][0],
            "CI95_hi": v["score_CI95"][1],
            "Multivar_p_PLR_or_Cox": v.get("score_plr_p", v.get("score_multivar_cox_p")),
            "Wald_p": v.get("score_wald_p"),
            "ClinMut_CV_AUROC": v.get("CV_AUROC_ClinMut_only"),
            "PlusModel_CV_AUROC": v.get("CV_AUROC_ClinMut_plus_Model"),
            "Delta_AUROC": v.get("delta_AUROC"),
            "Continuous_NRI": v.get("continuous_NRI"),
            "IDI": v.get("IDI"),
            "Cox_C_index": v.get("concordance"),
        })
    pd.DataFrame(t4_rows).to_csv(TAB_DIR / "Table4_Multivariate_Independence_NRI_IDI.csv", index=False)

    # ------------------------------------------------------------------
    # Table S3: Tier 4B VenAdapter 9-Arm Ablation + External Calibration Audit
    # ------------------------------------------------------------------
    ven_abl = json.loads((RESULTS / "phase3b_ven_adapter_ablation.json").read_text(encoding="utf-8"))
    s3_rows = []
    for arm_name, d in ven_abl["arms"].items():
        s3_rows.append({
            "Ablation_Arm": arm_name,
            "Feature_Set": d["feature_set"],
            "Zenodo_5foldCV_AUROC": d["Zenodo_5foldCV"]["AUROC"],
            "Zenodo_CI95": f"[{d['Zenodo_5foldCV']['CI_lo']:.3f}, {d['Zenodo_5foldCV']['CI_hi']:.3f}]",
            "Zenodo_OS_Cindex": d["Zenodo_OS"]["c_index"],
            "Zenodo_OS_HR": d["Zenodo_OS"]["cox_HR_per_SD"],
            "Zenodo_OS_p": d["Zenodo_OS"]["cox_p"],
            "BeatAML2_VenHMA_n13_AUROC": d["BeatAML2_VenHMA_n13"]["AUROC"],
            "BeatAML2_VenHMA_Locked_Sens": d["BeatAML2_VenHMA_n13"]["Sens"],
            "GSE155431_n9_AUROC": d["GSE155431_VenAZA_n9"]["AUROC"],
            "ExVivo_Venetoclax_n142_rho": d["ExVivo_Venetoclax_n142"]["spearman_rho"],
            "ExVivo_Venetoclax_p": d["ExVivo_Venetoclax_n142"]["p"],
            "ExVivo_Cytarabine_n126_rho": d["ExVivo_Cytarabine_n126"]["spearman_rho"],
        })
    pd.DataFrame(s3_rows).to_csv(TAB_DIR / "TableS3_VenAdapter_Ablation.csv", index=False)

    cal = json.loads((RESULTS / "phase3b_calibration_audit.json").read_text(encoding="utf-8"))
    cal_rows = []
    for k, v in cal.items():
        cal_rows.append({
            "Cohort_Model": k,
            "N": v["n"],
            "Target_R_Rate": v["target_prevalence"],
            "Raw_Mean_Pred": v["mean_pred_raw"],
            "Locked_Cutoff": v["locked_threshold"],
            "AUROC": v["raw_locked"]["AUROC"],
            "Raw_ECE": v["raw_locked"]["ECE"],
            "Raw_Sens": v["raw_locked"]["Sens"],
            "Raw_Spec": v["raw_locked"]["Spec"],
            "Raw_BalAcc": v["raw_locked"]["BalAcc"],
            "UnsupCenter_ECE": v["unsupervised_logit_centered_0.5"]["ECE"],
            "UnsupCenter_Sens": v["unsupervised_logit_centered_0.5"]["Sens"],
            "UnsupCenter_Spec": v["unsupervised_logit_centered_0.5"]["Spec"],
            "UnsupCenter_BalAcc": v["unsupervised_logit_centered_0.5"]["BalAcc"],
        })
    pd.DataFrame(cal_rows).to_csv(TAB_DIR / "TableS4_CrossDomain_Calibration_Audit.csv", index=False)


def main():
    print("=== Phase 4c: Firth Penalized Multivariate Models & Restructured Publication Tables ===")
    ad_lab = ad.read_h5ad(PROC / "labeled_cohorts.h5ad")
    preds = pd.read_csv(RESULTS / "phase3_myelohma_predictions.csv", index_col=0)
    obs = attach_gse76203_mutations(ad_lab.obs)
    for c in preds.columns:
        if c.startswith("pred_"):
            obs[c] = preds[c]

    obs["eln_adverse"] = obs["eln2017"].astype(str).str.contains("Adverse", case=False, na=False).astype(float)
    obs["mut_IDH12"] = ((obs["mut_IDH1"].fillna(0) > 0) | (obs["mut_IDH2"].fillna(0) > 0)).astype(float)

    m_mds = obs["study"].isin(["GSE76203", "GSE272173"]) & obs["y_primary"].notna()
    m_b_resp = (obs["cohort"] == "BeatAML2_HMA_mono") & obs["y_primary"].notna()
    m_b_os = obs["cohort"] == "BeatAML2_HMA_mono"
    m_z = (obs["cohort"] == "Zenodo_VenHMA") & obs["y_primary"].notna()

    mv_res = {}

    # 1. MDS/CMML (Parsimonious clinical-core vs Full-panel Firth)
    mv_res["MDS_Parsimonious_Firth"] = fit_firth_multivariate(
        obs[m_mds], "y_primary", "pred_MyeloHMA_Net_Final",
        ["mut_TET2", "mut_ASXL1", "mut_TP53"],
        "MDS/CMML (GSE76203+272173, n=31): Core mutations (TET2, ASXL1, TP53)",
        "Parsimonious_Primary",
    )
    mv_res["MDS_FullPanel_Firth"] = fit_firth_multivariate(
        obs[m_mds], "y_primary", "pred_MyeloHMA_Net_Final",
        ["mut_TET2", "mut_ASXL1", "mut_TP53", "mut_DNMT3A", "mut_SRSF2", "mut_RUNX1", "deconv_HSPC_purity"],
        "MDS/CMML (GSE76203+272173, n=31): Full 6-mutation + HSPC purity panel",
        "FullPanel_Sensitivity",
    )

    # 2. BeatAML2 AML HMA Monotherapy Response (Parsimonious vs Full-panel Firth)
    mv_res["BeatAML2_Path_Parsimonious_Firth"] = fit_firth_multivariate(
        obs[m_b_resp], "y_primary", "pred_MyeloHMA_PathTransformer",
        ["age", "eln_adverse", "mut_TP53"],
        "BeatAML2 AML HMA Mono (n=45, PathTransformer): Age, ELN Adverse, TP53",
        "Parsimonious_Primary",
    )
    mv_res["BeatAML2_Final_Parsimonious_Firth"] = fit_firth_multivariate(
        obs[m_b_resp], "y_primary", "pred_MyeloHMA_Net_Final",
        ["age", "eln_adverse", "mut_TP53"],
        "BeatAML2 AML HMA Mono (n=45, MyeloHMA-Net): Age, ELN Adverse, TP53",
        "Parsimonious_Primary",
    )
    mv_res["BeatAML2_Path_FullPanel_Firth"] = fit_firth_multivariate(
        obs[m_b_resp], "y_primary", "pred_MyeloHMA_PathTransformer",
        ["age", "eln_adverse", "mut_TP53", "mut_TET2", "mut_ASXL1", "mut_DNMT3A", "mut_NPM1", "mut_IDH12", "mut_RUNX1"],
        "BeatAML2 AML HMA Mono (n=45, PathTransformer): Full Age + ELN + 7-mutation panel",
        "FullPanel_Sensitivity",
    )
    mv_res["BeatAML2_Final_FullPanel_Firth"] = fit_firth_multivariate(
        obs[m_b_resp], "y_primary", "pred_MyeloHMA_Net_Final",
        ["age", "eln_adverse", "mut_TP53", "mut_TET2", "mut_ASXL1", "mut_DNMT3A", "mut_NPM1", "mut_IDH12", "mut_RUNX1"],
        "BeatAML2 AML HMA Mono (n=45, MyeloHMA-Net): Full Age + ELN + 7-mutation panel",
        "FullPanel_Sensitivity",
    )

    # 3. Zenodo AML HMA+Venetoclax Response (Parsimonious vs Full-panel Firth)
    mv_res["Zenodo_VenAdapter_Parsimonious_Firth"] = fit_firth_multivariate(
        obs[m_z], "y_primary", "pred_MyeloHMA_VenAdapter_OOF",
        ["bm_blast", "mut_TP53", "mut_NPM1", "mut_IDH12"],
        "Zenodo AML HMA+Ven (n=65, VenAdapter): BM Blast %, TP53, NPM1, IDH1/2",
        "Parsimonious_Primary",
    )
    mv_res["Zenodo_VenAdapter_FullPanel_Firth"] = fit_firth_multivariate(
        obs[m_z], "y_primary", "pred_MyeloHMA_VenAdapter_OOF",
        ["bm_blast", "mut_TP53", "mut_NPM1", "mut_IDH12", "mut_ASXL1", "mut_DNMT3A", "mut_RUNX1", "mut_FLT3"],
        "Zenodo AML HMA+Ven (n=65, VenAdapter): Full BM Blast % + 7-mutation panel",
        "FullPanel_Sensitivity",
    )

    # 4. Survival Cox PH (Parsimonious & Full)
    mv_res["BeatAML2_HMA_OS_Cox"] = fit_penalized_cox(
        obs[m_b_os], "pred_MyeloHMA_PathTransformer",
        ["age", "eln_adverse", "mut_TP53", "mut_ASXL1", "mut_NPM1", "mut_IDH12", "mut_RUNX1"],
        "BeatAML2 AML HMA Mono OS (n=91): Age, ELN Adverse, 5 mutations",
        "FullPanel_Sensitivity",
    )
    mv_res["Zenodo_VenAdapter_OS_Parsimonious_Cox"] = fit_penalized_cox(
        obs[m_z], "pred_MyeloHMA_VenAdapter_OOF",
        ["bm_blast", "mut_TP53", "mut_NPM1", "mut_IDH12"],
        "Zenodo AML HMA+Ven OS (n=65): BM Blast %, TP53, NPM1, IDH1/2",
        "Parsimonious_Primary",
    )
    mv_res["Zenodo_VenAdapter_OS_FullPanel_Cox"] = fit_penalized_cox(
        obs[m_z], "pred_MyeloHMA_VenAdapter_OOF",
        ["bm_blast", "mut_TP53", "mut_NPM1", "mut_IDH12", "mut_ASXL1", "mut_DNMT3A", "mut_RUNX1", "mut_FLT3"],
        "Zenodo AML HMA+Ven OS (n=65): Full BM Blast % + 7-mutation panel",
        "FullPanel_Sensitivity",
    )

    (RESULTS / "phase4c_firth_multivariate.json").write_text(json.dumps(mv_res, indent=2), encoding="utf-8")
    build_restructured_tables(mv_res)

    print("\n--- Firth Penalized Multivariate Summary ---")
    for k, v in mv_res.items():
        if "score_OR_per_SD" in v:
            max_or = max(c["OR"] for c in v["all_covariate_ORs"].values())
            min_or = min(c["OR"] for c in v["all_covariate_ORs"].values())
            print(f"  {k:38s} | n={v['n']:2d} | OR={v['score_OR_per_SD']:.2f} {v['score_CI95']} | PLR p={v['score_plr_p']:.4f} | CV AUC {v['CV_AUROC_ClinMut_only']:.3f}->{v['CV_AUROC_ClinMut_plus_Model']:.3f} ({v['delta_AUROC']:+.3f}) | NRI={v['continuous_NRI']:+.3f} | finite OR range=[{min_or:.2f}, {max_or:.2f}]")
        else:
            print(f"  {k:38s} | n={v['n']:2d} | HR={v['score_HR_per_SD']:.2f} {v['score_CI95']} | Cox p={v['score_multivar_cox_p']:.4f} | C={v['concordance']:.3f}")

    print("\n--- Restructured Table 3 Preview ---")
    print(pd.read_csv(TAB_DIR / "Table3_Component_Ablation_Study.csv").to_string(index=False))


if __name__ == "__main__":
    main()
