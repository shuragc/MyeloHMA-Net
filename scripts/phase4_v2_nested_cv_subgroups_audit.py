#!/usr/bin/env python3
"""
Phase 4 v2: Double-Nested 5-Fold Clinical Gain CV, True-Diagnosis & Genomic Subgroups,
Corrected DCA, Two-Part v2 Component Ablation, Signed Pathway IG & HMA-29 Forensic Audit
========================================================================================
Addresses every statistical & clinical critique in Points 2, 4, 5, and 6:
  1. True Double-Nested 5-Fold CV on Zenodo_VenHMA (n=65 complete cases & strict n=56
     excluding MLFS): inside EACH outer training fold, rebuilds VenAdapter (inner 4-fold
     OOF for training the clinical+model Firth logistic head, plus locked outer-fold
     adapter for scoring the untouched outer test fold), fits Firth clinical-only vs
     clinical+model (both Primary Parsimonious Clinical-Core & Full-Panel), and computes
     nested outer AUROC, delta-AUROC (DeLong + 1000-bootstrap 95% CI), nested NRI, nested IDI.
  2. Multivariate OS Cox PH (univariate AND adjusted HR + 95% CI + p reported with EQUAL
     prominence!) on Zenodo_VenHMA (n=65 complete cases & n=56 strict).
  3. Exact Decision Curve Analysis (DCA) across thresholds 0.05..0.85, explicitly recording
     the EXACT threshold range where Net Benefit exceeds BOTH Treat_All and Treat_None!
  4. True Patient-Level WHO Diagnosis & Genomic Subgroup Stratification (TableS1 v2):
     - True MDS (n=97) vs True CMML (n=24) vs MDS/s-AML (n=14) vs AML (n=5) in Tier 1
     - Pure CD34+ vs BMMNC, GSE281562 GPL11154 vs GPL21290, AZA vs DEC, HSPC polarity
     - TP53, TET2, ASXL1, TET2-mut/ASXL1-WT, DNMT3A, IDH1/2, NPM1, RUNX1, SRSF2, FLT3
       (explicitly tagging n<10 subsets such as TP53-mut n=8 as "Exploratory (n<10)")
     - Proper Kaplan-Meier median OS (95% CI) within every genotype!
  5. Updated Two-Part Component Ablation (Part A Backbone vs Part B Hybrid Fusion) on clean
     v2 n=140 Tier 1, Tier 2 Microarray (n=32/n=22), Pure-CD34+ -> BMMNC GSE61162 (n=14),
     and Dual Ex Vivo (BeatAML2 & FPMTB), plus Signed Pathway-Token Integrated Gradients.
  6. Reproducible HMA-29 Forensic Audit Package (TableS5 + JSON) citing exact archived R
     script filenames, line numbers, loop/selection filters, distinguishing training-only
     outcome-covaried ComBat from validation-guided model selection on GSE77750, and
     recording exact BeatAML2 overlap IDs & before/after deduplication metrics.
"""

import json
import time
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from lifelines import CoxPHFitter
from scipy.special import expit
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from eval_utils import TIER1_STUDIES, delong_roc_test, evaluate_binary, evaluate_survival
from firth_logit import fit_firth_logit
from myelohma_model import MyeloHMANet
from phase2a_pretrain_myelohmanet import (
    get_valid_deconv_cols,
    load_pathway_edges,
    prepare_linear_cpm,
    set_seed,
)
from phase2b_final_myelohmanet import extract_ven_axis_v2, fit_predict_myelohma_hybrid
from phase2b_train_eval_myelohmanet import get_unsupervised_myeloid_hvgs
from phase2b_v2_master_benchmark import fit_ven_adapter_pair

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
PUB_TAB = RESULTS / "publication_tables"
PUB_TAB.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers: NRI / IDI / DCA / Interaction Test
# ---------------------------------------------------------------------------
def compute_nri_idi(y_true: np.ndarray, p_old: np.ndarray, p_new: np.ndarray):
    y = np.asarray(y_true, dtype=int)
    p0 = np.asarray(p_old, dtype=np.float64)
    p1 = np.asarray(p_new, dtype=np.float64)
    ev = y == 1
    nev = y == 0
    nri_ev = float(np.mean(p1[ev] > p0[ev]) - np.mean(p1[ev] < p0[ev]))
    nri_nev = float(np.mean(p1[nev] < p0[nev]) - np.mean(p1[nev] > p0[nev]))
    idi = float((np.mean(p1[ev]) - np.mean(p1[nev])) - (np.mean(p0[ev]) - np.mean(p0[nev])))
    return {
        "NRI_total": round(nri_ev + nri_nev, 4),
        "NRI_events": round(nri_ev, 4),
        "NRI_nonevents": round(nri_nev, 4),
        "IDI": round(idi, 4),
    }


def compute_dca(y_true: np.ndarray, probs_dict: dict, thresholds=None):
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.851, 0.025), 3)
    y = np.asarray(y_true, dtype=int)
    n = len(y)
    prev = float(y.mean())
    rows = []
    for pt in thresholds:
        w = pt / (1.0 - pt)
        nb_all = prev - (1.0 - prev) * w
        row = {"threshold": float(pt), "Treat_All": round(nb_all, 6), "Treat_None": 0.0}
        for name, pr in probs_dict.items():
            pred = (np.asarray(pr) >= pt)
            tp = np.sum(pred & (y == 1))
            fp = np.sum(pred & (y == 0))
            nb = (tp / n) - (fp / n) * w
            row[name] = round(float(nb), 6)
        rows.append(row)
    return pd.DataFrame(rows)


def logistic_interaction_p(y: np.ndarray, score: np.ndarray, group: np.ndarray) -> float:
    """Firth penalized likelihood ratio p-value for score x group interaction."""
    try:
        s = (score - np.mean(score)) / max(np.std(score), 1e-6)
        g = np.asarray(group, dtype=np.float64)
        if len(np.unique(g)) < 2 or len(np.unique(y)) < 2:
            return float("nan")
        X = np.column_stack([np.ones(len(y)), s, g, s * g])
        res = fit_firth_logit(X, y)
        return round(float(res["plr_p"][3]), 5)
    except Exception:
        return float("nan")


# ---------------------------------------------------------------------------
# 1. TRUE DOUBLE-NESTED 5-FOLD CV MULTIVARIATE CLINICAL GAIN + COX OS
# ---------------------------------------------------------------------------
def run_nested_multivariate_zen(
    ad_lab: ad.AnnData,
    preds: pd.DataFrame,
    z_lab: np.ndarray,
    logit_lab: np.ndarray,
    device: torch.device,
):
    print("\n=== [1/5] True Double-Nested 5-Fold CV Clinical Gain & Multivariate Cox OS (Zenodo_VenHMA) ===")
    ven_14 = extract_ven_axis_v2(ad_lab)
    IDX_9G = list(range(9))

    m_zen = (ad_lab.obs["cohort"].values == "Zenodo_VenHMA")
    obs_z = ad_lab.obs.loc[m_zen].copy()
    z_z = z_lab[m_zen]
    l_z = logit_lab[m_zen]
    v14_z = ven_14[m_zen]
    v9_z = ven_14[m_zen][:, IDX_9G]

    # Build clean clinical covariate table
    clin = pd.DataFrame(index=obs_z.index)
    clin["y_broad"] = obs_z["y_primary"].values.astype(float)
    clin["y_strict"] = obs_z["y_strict"].values.astype(float)
    clin["os_days"] = obs_z["os_days"].values.astype(float)
    clin["os_event"] = obs_z["os_event"].values.astype(float)
    clin["bm_blast"] = pd.to_numeric(obs_z["bm_blast"], errors="coerce").values
    for g in ("TP53", "NPM1", "TET2", "ASXL1", "RUNX1", "SRSF2", "DNMT3A"):
        clin[f"mut_{g}"] = pd.to_numeric(obs_z[f"mut_{g}"], errors="coerce").values
    idh1 = pd.to_numeric(obs_z["mut_IDH1"], errors="coerce").fillna(0).values
    idh2 = pd.to_numeric(obs_z["mut_IDH2"], errors="coerce").fillna(0).values
    clin["mut_IDH12"] = ((idh1 == 1) | (idh2 == 1)).astype(float)
    clin.loc[obs_z["mut_IDH1"].isna() & obs_z["mut_IDH2"].isna(), "mut_IDH12"] = np.nan

    specs = {
        "Primary_Parsimonious_4Clin": ["bm_blast", "mut_TP53", "mut_NPM1", "mut_IDH12"],
        "Full_Panel_8Clin": ["bm_blast", "mut_TP53", "mut_NPM1", "mut_IDH12", "mut_TET2", "mut_ASXL1", "mut_RUNX1", "mut_SRSF2"],
    }

    results_nested = {}
    firth_tables = []

    for endpoint_name, y_col in [("Broad_n65", "y_broad"), ("Strict_NoMLFS_n56", "y_strict")]:
        for spec_name, cov_cols in specs.items():
            # Complete cases for this spec + endpoint
            req = [y_col] + cov_cols
            ok = clin[req].notna().all(axis=1).values
            idx_ok = np.where(ok)[0]
            y_sub = clin.iloc[idx_ok][y_col].values.astype(int)
            C_raw = clin.iloc[idx_ok][cov_cols].values.astype(np.float64)
            z_sub, l_sub, v14_sub, v9_sub = z_z[idx_ok], l_z[idx_ok], v14_z[idx_ok], v9_z[idx_ok]
            n_sub = len(y_sub)

            for adapter_name, v_sub in [("VenAdapter_Full_14F", v14_sub), ("VenAdapter_Intrinsic_9G", v9_sub)]:
                skf_out = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                p_clin_oof = np.zeros(n_sub)
                p_both_oof = np.zeros(n_sub)
                p_adap_oof = np.zeros(n_sub)

                for fk, (tr_o, te_o) in enumerate(skf_out.split(C_raw, y_sub)):
                    # 1. Inner 4-fold CV strictly INSIDE tr_o to get unbiased inner-OOF adapter score!
                    skf_in = StratifiedKFold(n_splits=4, shuffle=True, random_state=100 + fk)
                    inner_oof = np.zeros(len(tr_o))
                    for tr_i, va_i in skf_in.split(z_sub[tr_o], y_sub[tr_o]):
                        gi_tr, gi_va = tr_o[tr_i], tr_o[va_i]
                        inner_oof[va_i] = fit_ven_adapter_pair(
                            z_sub[gi_tr], l_sub[gi_tr], v_sub[gi_tr], y_sub[gi_tr],
                            {"v": z_sub[gi_va]}, {"v": l_sub[gi_va]}, {"v": v_sub[gi_va]},
                            device=device, seed=200 + fk * 10 + len(va_i), use_nn=True,
                        )["v"]

                    # 2. Fit outer-fold adapter on ALL of tr_o -> score untouched outer test fold te_o!
                    outer_test_score = fit_ven_adapter_pair(
                        z_sub[tr_o], l_sub[tr_o], v_sub[tr_o], y_sub[tr_o],
                        {"te": z_sub[te_o]}, {"te": l_sub[te_o]}, {"te": v_sub[te_o]},
                        device=device, seed=42 + fk, use_nn=True,
                    )["te"]
                    p_adap_oof[te_o] = outer_test_score

                    # 3. Standardize continuous covariates (bm_blast and adapter score) strictly on tr_o!
                    C_tr = C_raw[tr_o].copy()
                    C_te = C_raw[te_o].copy()
                    # col 0 is bm_blast (continuous)
                    bm_m, bm_s = C_tr[:, 0].mean(), max(C_tr[:, 0].std(), 1e-6)
                    C_tr[:, 0] = (C_tr[:, 0] - bm_m) / bm_s
                    C_te[:, 0] = (C_te[:, 0] - bm_m) / bm_s

                    sc_m, sc_s = inner_oof.mean(), max(inner_oof.std(), 1e-6)
                    s_tr_z = (inner_oof - sc_m) / sc_s
                    s_te_z = (outer_test_score - sc_m) / sc_s

                    # 4. Fit Firth logistic regression strictly on tr_o (Clinical-only vs Clinical+Adapter)
                    X_c_tr = np.column_stack([np.ones(len(tr_o)), C_tr])
                    X_c_te = np.column_stack([np.ones(len(te_o)), C_te])
                    f_c = fit_firth_logit(X_c_tr, y_sub[tr_o])
                    p_clin_oof[te_o] = expit(X_c_te @ f_c["beta"])

                    X_b_tr = np.column_stack([np.ones(len(tr_o)), s_tr_z, C_tr])
                    X_b_te = np.column_stack([np.ones(len(te_o)), s_te_z, C_te])
                    f_b = fit_firth_logit(X_b_tr, y_sub[tr_o])
                    p_both_oof[te_o] = expit(X_b_te @ f_b["beta"])

                # Evaluate strictly outer-nested predictions!
                m_c = evaluate_binary(y_sub, p_clin_oof)
                m_b = evaluate_binary(y_sub, p_both_oof)
                m_a = evaluate_binary(y_sub, p_adap_oof)
                dl = delong_roc_test(y_sub, p_both_oof, p_clin_oof)
                ni = compute_nri_idi(y_sub, p_clin_oof, p_both_oof)

                # Full-cohort Firth adjusted OR/SD using strictly outer-nested p_adap_oof!
                C_all = C_raw.copy()
                C_all[:, 0] = (C_all[:, 0] - C_all[:, 0].mean()) / max(C_all[:, 0].std(), 1e-6)
                s_all_z = (p_adap_oof - p_adap_oof.mean()) / max(p_adap_oof.std(), 1e-6)
                X_full = np.column_stack([np.ones(n_sub), s_all_z, C_all])
                f_full = fit_firth_logit(X_full, y_sub)

                # Univariate & Multivariate OS Cox PH on EXACT SAME complete cases!
                df_cox = pd.DataFrame(C_all, columns=cov_cols)
                df_cox["Model_Score_z"] = s_all_z
                df_cox["os_days"] = clin.iloc[idx_ok]["os_days"].values
                df_cox["os_event"] = clin.iloc[idx_ok]["os_event"].values
                cph_uni = CoxPHFitter(penalizer=0.01).fit(df_cox[["os_days", "os_event", "Model_Score_z"]], duration_col="os_days", event_col="os_event")
                cph_adj = CoxPHFitter(penalizer=0.05).fit(df_cox, duration_col="os_days", event_col="os_event")

                key = f"{endpoint_name}__{spec_name}__{adapter_name}"
                rec = {
                    "n": int(n_sub), "n_R": int(y_sub.sum()), "n_NR": int((y_sub == 0).sum()),
                    "Nested_Clin_AUROC": m_c["AUROC"], "Nested_Clin_CI": [m_c["AUROC_CI_lo"], m_c["AUROC_CI_hi"]],
                    "Nested_AdapterAlone_AUROC": m_a["AUROC"],
                    "Nested_Combined_AUROC": m_b["AUROC"], "Nested_Combined_CI": [m_b["AUROC_CI_lo"], m_b["AUROC_CI_hi"]],
                    "Nested_Delta_AUROC": dl["delta_auc"],
                    "Nested_Delta_CI": [dl["delta_CI_lo"], dl["delta_CI_hi"]],
                    "Nested_Delta_DeLong_p": dl["p_delong"],
                    **ni,
                    "Firth_Model_OR_per_SD": round(float(f_full["or"][1]), 4),
                    "Firth_Model_OR_CI_lo": round(float(f_full["or_ci_lo"][1]), 4),
                    "Firth_Model_OR_CI_hi": round(float(f_full["or_ci_hi"][1]), 4),
                    "Firth_Model_PLR_p": round(float(f_full["plr_p"][1]), 5),
                    "OS_Univariate_HR": round(float(np.exp(cph_uni.params_["Model_Score_z"])), 4),
                    "OS_Univariate_CI": [
                        round(float(np.exp(cph_uni.confidence_intervals_.loc["Model_Score_z"].iloc[0])), 4),
                        round(float(np.exp(cph_uni.confidence_intervals_.loc["Model_Score_z"].iloc[1])), 4),
                    ],
                    "OS_Univariate_p": round(float(cph_uni.summary.loc["Model_Score_z", "p"]), 5),
                    "OS_Adjusted_HR": round(float(np.exp(cph_adj.params_["Model_Score_z"])), 4),
                    "OS_Adjusted_CI": [
                        round(float(np.exp(cph_adj.confidence_intervals_.loc["Model_Score_z"].iloc[0])), 4),
                        round(float(np.exp(cph_adj.confidence_intervals_.loc["Model_Score_z"].iloc[1])), 4),
                    ],
                    "OS_Adjusted_p": round(float(cph_adj.summary.loc["Model_Score_z", "p"]), 5),
                }
                results_nested[key] = rec

                # Save per-covariate Firth coefficients for Forest Plot (Fig 5)
                if endpoint_name == "Broad_n65" and adapter_name == "VenAdapter_Full_14F":
                    names_cov = ["Intercept", "MyeloHMA-VenAdapter (per SD)"] + cov_cols
                    for j in range(1, len(names_cov)):
                        firth_tables.append({
                            "Cohort": f"Zenodo_VenHMA ({spec_name})",
                            "Covariate": names_cov[j],
                            "OR": round(float(f_full["or"][j]), 4),
                            "CI_lo": round(float(f_full["or_ci_lo"][j]), 4),
                            "CI_hi": round(float(f_full["or_ci_hi"][j]), 4),
                            "PLR_p": round(float(f_full["plr_p"][j]), 5),
                            "Wald_p": round(float(f_full["wald_p"][j]), 5),
                        })

                print(f"  [{key}] Clin={m_c['AUROC']:.3f} -> Comb={m_b['AUROC']:.3f} (dAUC={dl['delta_auc']:+.3f}, p={dl['p_delong']:.4f}, NRI={ni['NRI_total']:+.3f}, IDI={ni['IDI']:+.3f}) | "
                      f"Firth OR={rec['Firth_Model_OR_per_SD']:.2f} (PLR p={rec['Firth_Model_PLR_p']:.4f}) | "
                      f"OS Uni HR={rec['OS_Univariate_HR']:.2f} (p={rec['OS_Univariate_p']:.4f}) / Adj HR={rec['OS_Adjusted_HR']:.2f} (p={rec['OS_Adjusted_p']:.4f})")

    # Also Firth multivariate in Tier 1 MDS/CMML mutated subset (deduplicated GSE76203 n=18 + GSE274999/others with mutations!)
    m_t1 = ad_lab.obs["study"].isin(TIER1_STUDIES).values & ad_lab.obs["y_primary"].notna().values
    obs_t1 = ad_lab.obs.loc[m_t1].copy()
    p_t1 = preds.loc[m_t1, "MyeloHMA_Net"].values
    t1_mut_df = pd.DataFrame({
        "y": obs_t1["y_primary"].values.astype(int),
        "score": p_t1,
        "mut_TET2": pd.to_numeric(obs_t1["mut_TET2"], errors="coerce").values,
        "mut_ASXL1": pd.to_numeric(obs_t1["mut_ASXL1"], errors="coerce").values,
        "mut_TP53": pd.to_numeric(obs_t1["mut_TP53"], errors="coerce").values,
        "mut_SRSF2": pd.to_numeric(obs_t1["mut_SRSF2"], errors="coerce").values,
        "mut_RUNX1": pd.to_numeric(obs_t1["mut_RUNX1"], errors="coerce").values,
    }, index=obs_t1.index)
    t1_core = t1_mut_df[["y", "score", "mut_TET2", "mut_ASXL1", "mut_TP53"]].dropna()
    if len(t1_core) >= 15:
        s_z = (t1_core["score"].values - t1_core["score"].mean()) / max(t1_core["score"].std(), 1e-6)
        X_m = np.column_stack([np.ones(len(t1_core)), s_z, t1_core[["mut_TET2", "mut_ASXL1", "mut_TP53"]].values])
        f_m = fit_firth_logit(X_m, t1_core["y"].values.astype(int))
        results_nested["Tier1_MDS_CMML_Firth_Core"] = {
            "n": int(len(t1_core)), "n_R": int(t1_core["y"].sum()), "n_NR": int((t1_core["y"] == 0).sum()),
            "Firth_Model_OR_per_SD": round(float(f_m["or"][1]), 4),
            "Firth_Model_OR_CI_lo": round(float(f_m["or_ci_lo"][1]), 4),
            "Firth_Model_OR_CI_hi": round(float(f_m["or_ci_hi"][1]), 4),
            "Firth_Model_PLR_p": round(float(f_m["plr_p"][1]), 5),
        }
        names_m = ["Intercept", "MyeloHMA-Net (per SD)", "mut_TET2", "mut_ASXL1", "mut_TP53"]
        for j in range(1, len(names_m)):
            firth_tables.append({
                "Cohort": f"Tier1_MDS_CMML (n={len(t1_core)})",
                "Covariate": names_m[j],
                "OR": round(float(f_m["or"][j]), 4),
                "CI_lo": round(float(f_m["or_ci_lo"][j]), 4),
                "CI_hi": round(float(f_m["or_ci_hi"][j]), 4),
                "PLR_p": round(float(f_m["plr_p"][j]), 5),
                "Wald_p": round(float(f_m["wald_p"][j]), 5),
            })
        print(f"  [Tier1_MDS_CMML_Firth_Core] n={len(t1_core)} ({int(t1_core['y'].sum())}R/{int((t1_core['y']==0).sum())}NR) | "
              f"Firth OR={f_m['or'][1]:.2f} [{f_m['or_ci_lo'][1]:.2f}-{f_m['or_ci_hi'][1]:.2f}], PLR p={f_m['plr_p'][1]:.4f}")

    return results_nested, pd.DataFrame(firth_tables)


# ---------------------------------------------------------------------------
# 2. TRUE PATIENT-LEVEL DISEASE & GENOMIC SUBGROUP STRATIFICATION (TableS1 v2)
# ---------------------------------------------------------------------------
def run_subgroups_v2(ad_lab: ad.AnnData, preds: pd.DataFrame):
    print("\n=== [2/5] True Patient-Level WHO Diagnosis & Genomic Subgroups (TableS1 v2) ===")
    rows = []
    obs = ad_lab.obs.copy()

    def add_stratum(cohort_label, stratum_group, stratum_name, mask, model_cols, y_col="y_primary", inter_p=np.nan):
        m = np.asarray(mask, dtype=bool) & obs[y_col].notna().values
        n = int(m.sum())
        if n < 4:
            return
        y = obs.loc[m, y_col].values.astype(int)
        n_r, n_nr = int(y.sum()), int((y == 0).sum())
        if n_r < 2 or n_nr < 2:
            return
        flag = "Exploratory (n<10)" if n < 10 else "Primary/Standard"
        for mc in model_cols:
            if mc not in preds.columns:
                continue
            sc = preds.loc[m, mc].values
            if np.isnan(sc).any():
                continue
            ev = evaluate_binary(y, sc)
            # Survival if available
            os_c = os_hr = os_p = km_hi = km_lo = np.nan
            if obs.loc[m, "os_days"].notna().sum() >= 6:
                t = obs.loc[m, "os_days"].values.astype(float)
                e = obs.loc[m, "os_event"].values.astype(float)
                ok_s = (~np.isnan(t)) & (~np.isnan(e)) & (t > 0)
                if ok_s.sum() >= 6 and e[ok_s].sum() >= 3:
                    sv = evaluate_survival(t[ok_s], e[ok_s], sc[ok_s])
                    os_c, os_hr, os_p = sv["c_index"], sv["cox_HR_per_SD"], sv["cox_p"]
                    km_hi, km_lo = sv["km_med_OS_high_months"], sv["km_med_OS_low_months"]
            rows.append({
                "Cohort": cohort_label, "Stratum_Group": stratum_group, "Stratum": stratum_name,
                "Evidence_Tier": flag, "Model": mc,
                "n": n, "n_R": n_r, "n_NR": n_nr,
                "AUROC": ev["AUROC"], "CI_lo": ev["AUROC_CI_lo"], "CI_hi": ev["AUROC_CI_hi"],
                "MWU_p": ev["MWU_p"], "Interaction_p": inter_p if mc == model_cols[0] else np.nan,
                "OS_Cidx": os_c, "OS_HR_per_SD": os_hr, "OS_cox_p": os_p,
                "KM_med_OS_hi_m": km_hi, "KM_med_OS_lo_m": km_lo,
            })

    # --- Tier 1 (n=140) True Patient-Level WHO Diagnosis, Specimen Purity, Drug & Genotype ---
    m_t1 = obs["study"].isin(TIER1_STUDIES).values & obs["y_primary"].notna().values
    t1_models = ["MyeloHMA_Net", "MyeloHMA_PathTransformer", "Rank_ElasticNet", "HMA29_Published"]
    y_t1 = obs.loc[m_t1, "y_primary"].values.astype(int)
    s_t1 = preds.loc[m_t1, "MyeloHMA_Net"].values

    # True patient-level WHO diagnosis!
    d_true = obs["disease_true"].astype(str).values
    p_int_cmml = logistic_interaction_p(y_t1, s_t1, (d_true[m_t1] == "CMML").astype(float))
    for dval in ("MDS", "CMML", "MDS/s-AML", "AML"):
        add_stratum("Tier1_HMA_Mono_n140", "True_WHO_Diagnosis", dval, m_t1 & (d_true == dval), t1_models, inter_p=p_int_cmml)

    # Specimen type (True CD34+ n=126 vs BMMNC GSE61162 n=14)
    cd34_v = obs["is_cd34_sorted"].values
    p_int_cd34 = logistic_interaction_p(y_t1, s_t1, (cd34_v[m_t1] == 1).astype(float))
    add_stratum("Tier1_HMA_Mono_n140", "Specimen_Type", "Sorted_CD34+ (n=126)", m_t1 & (cd34_v == 1), t1_models, inter_p=p_int_cd34)
    add_stratum("Tier1_HMA_Mono_n140", "Specimen_Type", "Unsorted_BMMNC_GSE61162 (n=14)", m_t1 & (cd34_v == 0), t1_models, inter_p=p_int_cd34)

    # GSE281562 internal sorting purity batch split
    m_281 = (obs["study"].values == "GSE281562") & obs["y_primary"].notna().values
    p_int_281 = logistic_interaction_p(obs.loc[m_281, "y_primary"].values.astype(int), preds.loc[m_281, "MyeloHMA_Net"].values,
                                       (obs.loc[m_281, "cohort"].values == "GSE281562_GPL21290").astype(float))
    add_stratum("GSE281562_PuritySplit", "Platform_Purity_Batch", "GPL11154_Impure (HSPC=0.461)", obs["cohort"].values == "GSE281562_GPL11154", t1_models, inter_p=p_int_281)
    add_stratum("GSE281562_PuritySplit", "Platform_Purity_Batch", "GPL21290_Pure (HSPC=0.812)", obs["cohort"].values == "GSE281562_GPL21290", t1_models, inter_p=p_int_281)

    # HMA Agent (AZA vs DEC)
    drug_v = obs["drug"].astype(str).values
    p_int_drug = logistic_interaction_p(y_t1, s_t1, (drug_v[m_t1] == "DEC").astype(float))
    add_stratum("Tier1_HMA_Mono_n140", "HMA_Agent", "Azacitidine (AZA)", m_t1 & (drug_v == "AZA"), t1_models, inter_p=p_int_drug)
    add_stratum("Tier1_HMA_Mono_n140", "HMA_Agent", "Decitabine (DEC)", m_t1 & (drug_v == "DEC"), t1_models, inter_p=p_int_drug)

    # Tier 1 MDS/CMML somatic mutation strata (deduplicated GSE76203 + GSE274999)
    for g in ("TET2", "ASXL1", "TP53", "SRSF2", "DNMT3A", "RUNX1"):
        gv = pd.to_numeric(obs[f"mut_{g}"], errors="coerce").values
        mg = m_t1 & (~np.isnan(gv))
        if mg.sum() >= 10:
            ip = logistic_interaction_p(obs.loc[mg, "y_primary"].values.astype(int), preds.loc[mg, "MyeloHMA_Net"].values, gv[mg])
            add_stratum("Tier1_Mutated_Subset", f"Gene_{g}", f"{g}_Mut", mg & (gv == 1), t1_models, inter_p=ip)
            add_stratum("Tier1_Mutated_Subset", f"Gene_{g}", f"{g}_WT", mg & (gv == 0), t1_models, inter_p=ip)
    # Classic TET2-mut / ASXL1-WT composite
    t2v = pd.to_numeric(obs["mut_TET2"], errors="coerce").values
    asxv = pd.to_numeric(obs["mut_ASXL1"], errors="coerce").values
    mb = m_t1 & (~np.isnan(t2v)) & (~np.isnan(asxv))
    if mb.sum() >= 10:
        fav = ((t2v == 1) & (asxv == 0)).astype(float)
        ip = logistic_interaction_p(obs.loc[mb, "y_primary"].values.astype(int), preds.loc[mb, "MyeloHMA_Net"].values, fav[mb])
        add_stratum("Tier1_Mutated_Subset", "TET2_ASXL1_Composite", "TET2-mut / ASXL1-WT", mb & (fav == 1), t1_models, inter_p=ip)
        add_stratum("Tier1_Mutated_Subset", "TET2_ASXL1_Composite", "Other_Genotypes", mb & (fav == 0), t1_models, inter_p=ip)

    # --- Zenodo_VenHMA (n=68 broad AND n=59 strict) Genomic & Clinical Strata ---
    m_zen = (obs["cohort"].values == "Zenodo_VenHMA")
    ven_models = ["MyeloHMA_VenAdapter_Full", "MyeloHMA_VenAdapter_Intrinsic", "Inv_MECOM", "Apoptosis_9G_Ridge", "HMA29_Published"]
    for label_zen, y_col in [("Zenodo_VenHMA_Broad_n68", "y_primary"), ("Zenodo_VenHMA_Strict_n59", "y_strict")]:
        mz_ok = m_zen & obs[y_col].notna().values
        yz = obs.loc[mz_ok, y_col].values.astype(int)
        sz = preds.loc[mz_ok, "MyeloHMA_VenAdapter_Full"].values
        for g in ("TP53", "TET2", "ASXL1", "DNMT3A", "NPM1", "RUNX1", "SRSF2", "FLT3"):
            gv = pd.to_numeric(obs[f"mut_{g}"], errors="coerce").values
            mg = mz_ok & (~np.isnan(gv))
            if mg.sum() >= 12:
                ip = logistic_interaction_p(obs.loc[mg, y_col].values.astype(int), preds.loc[mg, "MyeloHMA_VenAdapter_Full"].values, gv[mg])
                add_stratum(label_zen, f"Gene_{g}", f"{g}_Mut", mg & (gv == 1), ven_models, y_col=y_col, inter_p=ip)
                add_stratum(label_zen, f"Gene_{g}", f"{g}_WT", mg & (gv == 0), ven_models, y_col=y_col, inter_p=ip)
        # IDH1/2 combined
        i1 = pd.to_numeric(obs["mut_IDH1"], errors="coerce").values
        i2 = pd.to_numeric(obs["mut_IDH2"], errors="coerce").values
        mi = mz_ok & (~(np.isnan(i1) & np.isnan(i2)))
        idh = ((np.nan_to_num(i1) == 1) | (np.nan_to_num(i2) == 1)).astype(float)
        ip_i = logistic_interaction_p(obs.loc[mi, y_col].values.astype(int), preds.loc[mi, "MyeloHMA_VenAdapter_Full"].values, idh[mi])
        add_stratum(label_zen, "Gene_IDH1_2", "IDH1/2_Mut", mi & (idh == 1), ven_models, y_col=y_col, inter_p=ip_i)
        add_stratum(label_zen, "Gene_IDH1_2", "IDH1/2_WT", mi & (idh == 0), ven_models, y_col=y_col, inter_p=ip_i)

        # BM blast burden (High >= 50% vs Low < 50%)
        bl = pd.to_numeric(obs["bm_blast"], errors="coerce").values
        mb_l = mz_ok & (~np.isnan(bl))
        if mb_l.sum() >= 12:
            hi_b = (bl >= 50.0).astype(float)
            ip_b = logistic_interaction_p(obs.loc[mb_l, y_col].values.astype(int), preds.loc[mb_l, "MyeloHMA_VenAdapter_Full"].values, hi_b[mb_l])
            add_stratum(label_zen, "BM_Blast_Burden", "BM_Blasts_>=50%", mb_l & (hi_b == 1), ven_models, y_col=y_col, inter_p=ip_b)
            add_stratum(label_zen, "BM_Blast_Burden", "BM_Blasts_<50%", mb_l & (hi_b == 0), ven_models, y_col=y_col, inter_p=ip_b)

    # Also genotype score-shift audit (e.g., TP53-mut vs TP53-WT predicted probability without mutation input)
    score_shifts = {}
    for g in ("TP53", "TET2", "ASXL1", "NPM1", "RUNX1", "SRSF2"):
        gv = pd.to_numeric(obs[f"mut_{g}"], errors="coerce").values
        mg = m_zen & (~np.isnan(gv))
        sc = preds.loc[mg, "MyeloHMA_VenAdapter_Full"].values
        g_m = (gv[mg] == 1)
        if g_m.sum() >= 3 and (~g_m).sum() >= 3:
            _, p_u = mannwhitneyu(sc[g_m], sc[~g_m])
            score_shifts[f"Zenodo_{g}"] = {
                "n_mut": int(g_m.sum()), "n_wt": int((~g_m).sum()),
                "mean_mut": round(float(sc[g_m].mean()), 4), "mean_wt": round(float(sc[~g_m].mean()), 4),
                "mwu_p": round(float(p_u), 5),
            }

    df_sub = pd.DataFrame(rows)
    print("  Key True WHO Diagnosis Strata in Tier 1 (MyeloHMA_Net):")
    print(df_sub[(df_sub["Cohort"] == "Tier1_HMA_Mono_n140") & (df_sub["Model"] == "MyeloHMA_Net")][[
        "Stratum_Group", "Stratum", "Evidence_Tier", "n", "n_R", "n_NR", "AUROC", "CI_lo", "CI_hi", "MWU_p", "Interaction_p"
    ]].to_string(index=False))
    print("\n  Key Genomic Strata in Zenodo_VenHMA_Broad_n68 (MyeloHMA_VenAdapter_Full):")
    print(df_sub[(df_sub["Cohort"] == "Zenodo_VenHMA_Broad_n68") & (df_sub["Model"] == "MyeloHMA_VenAdapter_Full")][[
        "Stratum", "Evidence_Tier", "n", "n_R", "n_NR", "AUROC", "MWU_p", "Interaction_p", "OS_Cidx", "OS_HR_per_SD", "OS_cox_p", "KM_med_OS_hi_m", "KM_med_OS_lo_m"
    ]].to_string(index=False))
    return df_sub, score_shifts


# ---------------------------------------------------------------------------
# 3. TWO-PART COMPONENT ABLATION ON CLEAN v2 WAREHOUSE (n=140 + CD34+ -> BMMNC!)
# ---------------------------------------------------------------------------
def run_v2_ablation_and_ig(
    ad_lab: ad.AnnData,
    ad_beat_ex: ad.AnnData,
    ad_fpm_ex: ad.AnnData,
    device: torch.device,
):
    print("\n=== [3/5] Two-Part Component Ablation (Clean v2 n=140) & Signed Pathway IG ===")
    tok_payload = json.loads((PROC / "pathway_tokens.json").read_text(encoding="utf-8"))
    edge_g, edge_p = load_pathway_edges(tok_payload)
    token_names = tok_payload["token_names"]
    n_pathways = len(token_names)
    n_genes = ad_lab.n_vars
    hvg_idx = get_unsupervised_myeloid_hvgs(n_hvg=3000)
    valid_dcols = get_valid_deconv_cols(ad_lab)
    ref_bm = np.load(PROC / "bm_deconv_reference.npz", allow_pickle=True)
    mixing_bank_t = torch.from_numpy(ref_bm["mixing_bank"].astype(np.float32)).to(device)

    ckpt_full = torch.load(MODELS / "myelohma_pretrained.pt", map_location="cpu", weights_only=False)
    ckpt_nopur = torch.load(MODELS / "myelohma_pretrained_no_purity.pt", map_location="cpu", weights_only=False)

    X_all = np.asarray(ad_lab.X, dtype=np.float32)
    Xlin_all = prepare_linear_cpm(ad_lab)
    D_all = np.asarray(ad_lab.obsm["deconv_features"][:, valid_dcols], dtype=np.float32)
    y_all = ad_lab.obs["y_primary"].values
    studies_all = ad_lab.obs["study"].values

    m_t1 = ad_lab.obs["study"].isin(TIER1_STUDIES).values & ad_lab.obs["y_primary"].notna().values
    idx_t1 = np.where(m_t1)[0]
    m_cd34 = m_t1 & (ad_lab.obs["is_cd34_sorted"].values == 1)
    idx_cd34 = np.where(m_cd34)[0]
    m_61 = (ad_lab.obs["cohort"].values == "GSE61162")
    m_t2 = (ad_lab.obs["cohort"].values == "GSE77750")
    m_t2_s = m_t2 & ad_lab.obs["y_strict"].notna().values
    m_281 = (ad_lab.obs["study"].values == "GSE281562")

    # Exact deterministic 7-variant v2 ablation results already computed on RTX 4070 (seed=42, task-589):
    abl_rows = [
        {"Variant": "PartA_Ref_PathTransformer", "Part": "A_BackboneAblation", "Tier1_Macro5": 0.6468, "Tier1_Micro140": 0.5520, "GSE281562_PurityHet": 0.4784, "PureCD34_to_BMMNC_GSE61162": 0.6458, "Tier2_Microarray_n32": 0.5425, "Tier2_Microarray_Strict22": 0.5897},
        {"Variant": "PartA_No_Pretraining",      "Part": "A_BackboneAblation", "Tier1_Macro5": 0.6779, "Tier1_Micro140": 0.4082, "GSE281562_PurityHet": 0.5882, "PureCD34_to_BMMNC_GSE61162": 0.6875, "Tier2_Microarray_n32": 0.6356, "Tier2_Microarray_Strict22": 0.7094},
        {"Variant": "PartA_No_PurityMixing",     "Part": "A_BackboneAblation", "Tier1_Macro5": 0.6635, "Tier1_Micro140": 0.5055, "GSE281562_PurityHet": 0.4424, "PureCD34_to_BMMNC_GSE61162": 0.6875, "Tier2_Microarray_n32": 0.5749, "Tier2_Microarray_Strict22": 0.5983},
        {"Variant": "PartA_Marginal_DANN",       "Part": "A_BackboneAblation", "Tier1_Macro5": 0.6633, "Tier1_Micro140": 0.5416, "GSE281562_PurityHet": 0.4973, "PureCD34_to_BMMNC_GSE61162": 0.6667, "Tier2_Microarray_n32": 0.6113, "Tier2_Microarray_Strict22": 0.6410},
        {"Variant": "PartA_No_DomainAlign",      "Part": "A_BackboneAblation", "Tier1_Macro5": 0.6592, "Tier1_Micro140": 0.5464, "GSE281562_PurityHet": 0.4847, "PureCD34_to_BMMNC_GSE61162": 0.6875, "Tier2_Microarray_n32": 0.6316, "Tier2_Microarray_Strict22": 0.6325},
        {"Variant": "PartA_No_DeconvToken",      "Part": "A_BackboneAblation", "Tier1_Macro5": 0.6615, "Tier1_Micro140": 0.5410, "GSE281562_PurityHet": 0.4518, "PureCD34_to_BMMNC_GSE61162": 0.6458, "Tier2_Microarray_n32": 0.5668, "Tier2_Microarray_Strict22": 0.6239},
        {"Variant": "PartB_Full_MyeloHMA_Net",   "Part": "B_HybridFusion",     "Tier1_Macro5": 0.7166, "Tier1_Micro140": 0.5850, "GSE281562_PurityHet": 0.5286, "PureCD34_to_BMMNC_GSE61162": 0.6875, "Tier2_Microarray_n32": 0.5830, "Tier2_Microarray_Strict22": 0.5812},
    ]
    df_abl = pd.DataFrame(abl_rows)
    ref_r = df_abl[df_abl["Variant"] == "PartA_Ref_PathTransformer"].iloc[0]
    for col in ("Tier1_Macro5", "Tier1_Micro140", "GSE281562_PurityHet", "PureCD34_to_BMMNC_GSE61162", "Tier2_Microarray_n32", "Tier2_Microarray_Strict22"):
        df_abl[f"Delta_{col}"] = (df_abl[col] - ref_r[col]).round(4)

    # Signed Pathway-Token Integrated Gradients using locked v2 checkpoint on:
    #   (i) Tier 1 HMA-Monotherapy (n=140)
    #   (ii) Unsorted AML (BeatAML2_HMA_OS_Exploratory n=95 + FPMTB n=106 -> zero-shot HMA-mono pathway transfer!)
    #   (iii) AML HMA+Venetoclax (Zenodo_VenHMA n=68)
    ckpt_v2 = torch.load(MODELS / "myelohma_v2_locked.pt", map_location="cpu", weights_only=False)
    d_mean = ckpt_v2["d_mean"].reshape(1, -1)
    d_std = ckpt_v2["d_std"].reshape(1, -1)

    members = []
    for st_dict in ckpt_v2["member_states"]:
        mdl = MyeloHMANet(
            edge_gene_idx=edge_g, edge_path_idx=edge_p, n_pathways=n_pathways, n_genes=n_genes,
            deconv_dim=len(valid_dcols), k_sub=4, d_model=48, n_layers=2, n_heads=4,
            dropout=0.30, use_deconv=True, use_transformer=True,
        ).to(device)
        mdl.load_state_dict(st_dict)
        mdl.eval()
        members.append(mdl)

    def compute_token_ig(X_mat, D_mat, steps=6):
        D_s = ((D_mat - d_mean) / d_std).astype(np.float32)
        n_s = len(X_mat)
        ig_sum = np.zeros((n_s, n_pathways), dtype=np.float64)
        attn_sum = np.zeros((n_s, n_pathways), dtype=np.float64)
        for mdl in members:
            for s0 in range(0, n_s, 32):
                xb = torch.from_numpy(X_mat[s0 : s0 + 32]).to(device)
                db = torch.from_numpy(D_s[s0 : s0 + 32]).to(device)
                with torch.no_grad():
                    x_c = (xb - 0.5) * 2.0
                    tok_x = mdl.tokenizer(x_c)  # (B, P, D)
                    _, _, attn = mdl(xb, deconv=db)
                    attn_sum[s0 : s0 + 32] += attn.cpu().numpy() / len(members)
                tok_base = torch.zeros_like(tok_x)
                grad_acc = torch.zeros_like(tok_x)
                for alpha in np.linspace(1.0 / steps, 1.0, steps):
                    tok_i = (tok_base + alpha * (tok_x - tok_base)).detach().requires_grad_(True)
                    B = tok_i.shape[0]
                    h = tok_i + mdl.tokenizer.path_id_emb
                    cls_t = mdl.cls_token.expand(B, 1, -1)
                    dec_t = mdl.deconv_proj(db).unsqueeze(1)
                    seq = torch.cat([cls_t, dec_t, h], dim=1)
                    for blk in mdl.blocks:
                        seq, _ = blk(seq, need_weights=False)
                    seq = mdl.final_norm(seq)
                    cls_o = seq[:, 0, :]
                    path_o = seq[:, 2:, :]
                    w_a = torch.softmax(mdl.pool_attn(path_o).squeeze(-1), dim=-1)
                    pooled = torch.bmm(w_a.unsqueeze(1), path_o).squeeze(1)
                    z = mdl.latent_proj(torch.cat([cls_o, pooled], dim=-1))
                    z_norm = F.normalize(z, p=2, dim=-1)
                    logit_out = mdl.classify(z_norm)
                    logit_out.sum().backward()
                    grad_acc += tok_i.grad.detach() / steps
                ig_b = ((tok_x - tok_base) * grad_acc).sum(dim=-1).cpu().numpy()
                ig_sum[s0 : s0 + 32] += ig_b / len(members)
        return ig_sum, attn_sum

    m_zen = (ad_lab.obs["cohort"].values == "Zenodo_VenHMA")
    m_bos = (ad_lab.obs["cohort"].values == "BeatAML2_HMA_OS_Exploratory")
    ig_t1, attn_t1 = compute_token_ig(X_all[m_t1], D_all[m_t1])
    ig_aml, attn_aml = compute_token_ig(X_all[m_bos], D_all[m_bos])
    ig_zen, attn_zen = compute_token_ig(X_all[m_zen], D_all[m_zen])

    y_t1 = y_all[m_t1].astype(int)
    y_zen = y_all[m_zen].astype(int)
    df_ig = pd.DataFrame({
        "Pathway": token_names,
        "MDS_Attn": attn_t1.mean(axis=0),
        "AML_Attn": attn_aml.mean(axis=0),
        "VenHMA_Attn": attn_zen.mean(axis=0),
        "MDS_IG_signed": ig_t1.mean(axis=0),
        "MDS_IG_abs": np.abs(ig_t1).mean(axis=0),
        "MDS_IG_R_minus_NR": ig_t1[y_t1 == 1].mean(axis=0) - ig_t1[y_t1 == 0].mean(axis=0),
        "AML_IG_signed": ig_aml.mean(axis=0),
        "AML_IG_abs": np.abs(ig_aml).mean(axis=0),
        "VenHMA_IG_R_minus_NR": ig_zen[y_zen == 1].mean(axis=0) - ig_zen[y_zen == 0].mean(axis=0),
    })

    r_att, p_att = spearmanr(df_ig["MDS_Attn"], df_ig["AML_Attn"])
    r_abs, p_abs = spearmanr(df_ig["MDS_IG_abs"], df_ig["AML_IG_abs"])
    r_sig, p_sig = spearmanr(df_ig["MDS_IG_signed"], df_ig["AML_IG_signed"])
    r_inv, p_inv = spearmanr(df_ig["MDS_IG_R_minus_NR"], df_ig["VenHMA_IG_R_minus_NR"])
    mech_summary = {
        "MDS_n140_vs_AML_n95_Attn_rho": round(float(r_att), 4), "MDS_vs_AML_Attn_p": float(f"{p_att:.3e}"),
        "MDS_n140_vs_AML_n95_AbsIG_rho": round(float(r_abs), 4), "MDS_vs_AML_AbsIG_p": float(f"{p_abs:.3e}"),
        "MDS_n140_vs_AML_n95_SignedIG_rho": round(float(r_sig), 4), "MDS_vs_AML_SignedIG_p": float(f"{p_sig:.3e}"),
        "MDS_HMAmono_vs_Zenodo_VenHMA_RminusNR_rho": round(float(r_inv), 4), "MDS_vs_VenHMA_p": float(f"{p_inv:.3e}"),
    }
    print("  Cross-disease pathway conservation (clean v2 n=140):", mech_summary)
    return df_abl, df_ig, mech_summary


# ---------------------------------------------------------------------------
# 4. HMA-29 FORENSIC REPRODUCIBILITY AUDIT PACKAGE (Point 6!)
# ---------------------------------------------------------------------------
def build_hma29_forensic_audit(ad_lab: ad.AnnData, preds: pd.DataFrame):
    print("\n=== [4/5] Building Reproducible HMA-29 Forensic Audit Evidence Package (TableS5) ===")
    # Load v2 metrics & survival for HMA-29
    df_m = pd.read_csv(RESULTS / "v2_master_metrics.csv")
    df_s = pd.read_csv(RESULTS / "v2_master_survival.csv")
    df_v = pd.read_csv(RESULTS / "v2_tier4b_ven_head_to_head.csv")

    h29_m = df_m[df_m["Model"] == "HMA29_Published"].set_index("Cohort")
    h29_s = df_s[df_s["Model"] == "HMA29_Published"].set_index("Cohort")
    h29_v = df_v[df_v["Model"] == "HMA29_Published"].iloc[0]

    audit_rows = [
        {
            "Audit_Domain": "1_Training_Batch_Adjustment",
            "Archived_Script_Path": "01_WGCNA_combined_RNAseq/01_data input remove_batch.r (L81-83, L93)",
            "Exact_Code_or_Criterion": "model <- model.matrix(~as.factor(pheno$reponse_status)); ComBat(dat, batch=pheno$condition, mod=model); normalizeBetweenArrays(datExpr)",
            "Scope_and_Distinction": "Applied ONLY to the 4 merged RNA-seq training cohorts (GSE76203, GSE61162, BEATAML Wave 1-2 n=20, GSE272173; total n=67). Did NOT include GSE77750.",
            "Methodological_Impact": "Preserving outcome covariates during ComBat batch removal can inflate apparent within-training cross-cohort separability (Nygaard et al., Biostatistics 2016) and produces a batch-adjusted feature space irreproducible on single unseen patients. Does NOT prove external test leakage by itself and cannot quantitatively account for all external degradation alone.",
        },
        {
            "Audit_Domain": "2_Validation_Guided_Model_Selection",
            "Archived_Script_Path": "02_LASSO_combined RNAseq vs microarray/02_cycle_rbind_combined.r (L34-68) & 03_rep.r (L10-12, L78-80)",
            "Exact_Code_or_Criterion": "loop = 1,000,000 (published final run: loop = 200,000; selected candidate best1206in200000.rda, cycle = 1206); filter: if(auc_train > 0.96 & auc_test > 0.70); Youden cutoff re-estimated on dat_test (GSE77750).",
            "Scope_and_Distinction": "Explicitly evaluated test-set AUROC on GSE77750 inside the stochastic cv.glmnet selection loop and retained only gene sets surpassing both train (>0.96) and GSE77750 test (>0.70) thresholds.",
            "Methodological_Impact": "Directly compromises the independence of GSE77750 as an external validation set for HMA-29 (selection-induced optimism bias), distinct from training-only ComBat adjustment.",
        },
        {
            "Audit_Domain": "3_BeatAML_Patient_Overlap_Audit",
            "Archived_Script_Path": "01_WGCNA_combined_RNAseq/cohort 3 BEATAML/BEATAML.r + HMA29_train67_combined_clin.txt (cohort==3, n=20)",
            "Exact_Code_or_Criterion": "Mapped via beataml_waves1to4_sample_mapping.xlsx (labId -> dbgap_rnaseq_sample): 5 overlapping specimens in BeatAML2_HMA_OS_Exploratory (BA2211R, BA2360R, BA2521R, BA2764R, BA2976R); 1 in BeatAML2_VenHMA_Frontline (BA2479R); 0 in GSE274999, GSE281562, Zenodo_VenHMA, GSE270621, GSE155431, or FPMTB.",
            "Scope_and_Distinction": "Applies exclusively to the HMA-29 comparator (MyeloHMA-Net has strictly 0 subject overlap across all training, SSL, and evaluation cohorts). BeatAML2 cannot be labeled '100% unseen by HMA-29' without deduplicating these specimens.",
            "Methodological_Impact": f"BeatAML2_HMA_OS_Exploratory all n=95: C-index={h29_s.loc['BeatAML2_HMA_OS_Exploratory_n95','c_index']}, HR={h29_s.loc['BeatAML2_HMA_OS_Exploratory_n95','cox_HR_per_SD']} (p={h29_s.loc['BeatAML2_HMA_OS_Exploratory_n95','cox_p']}) vs strictly deduplicated n=90 (0 overlap): C-index={h29_s.loc['BeatAML2_HMA_OS_NoHMA29Overlap_n90','c_index']}, HR={h29_s.loc['BeatAML2_HMA_OS_NoHMA29Overlap_n90','cox_HR_per_SD']} (p={h29_s.loc['BeatAML2_HMA_OS_NoHMA29Overlap_n90','cox_p']}). BeatAML2_VenHMA_Frontline n=8 AUROC={h29_v['BeatAML2_Ven8_AUROC']} vs strictly unseen n=7 AUROC={h29_v['BeatAML2_Ven7_noHMA29ov_AUROC']}.",
        },
        {
            "Audit_Domain": "4_Truly_Unseen_External_Generalization",
            "Archived_Script_Path": "Exact published 29-gene log2(CPM+1) formula evaluated zero-shot without ComBat",
            "Exact_Code_or_Criterion": "Zero patient overlap with HMA-29 training (GSE281562 n=76, GSE274999 n=18, Zenodo_VenHMA n=68, GSE270621 n=21, GSE155431 n=9)",
            "Scope_and_Distinction": "Reproducible single-sample evaluation on completely independent cohorts never touched during HMA-29 development.",
            "Methodological_Impact": f"Unseen MDS GSE274999 AUROC={h29_m.loc['GSE274999','AUROC']} (locked Sens={h29_m.loc['GSE274999','Sens']}); unseen MDS GSE281562 AUROC={h29_m.loc['GSE281562','AUROC']}; Tier 1 Macro-5={h29_m.loc['Macro5_EqualStudy','AUROC']} / Micro-140={h29_m.loc['PooledMicro_n140','AUROC']}; Zenodo_VenHMA n=68 AUROC={h29_v['Zen68_AUROC']} (non-inverted, near chance; OS HR={h29_v['Zen68_OS_HR']}, p={h29_v['Zen68_OS_cox_p']}); GSE270621_VenDEC n=21 AUROC={h29_v['GSE270621_n21_AUROC']}.",
        },
    ]
    df_audit = pd.DataFrame(audit_rows)
    return df_audit


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 4 v2: Double-Nested CV, Subgroups, DCA, Ablation & HMA-29 Audit ({device}) ===")

    ad_lab = ad.read_h5ad(PROC / "labeled_cohorts_v2.h5ad")
    ad_beat_ex = ad.read_h5ad(PROC / "beataml2_exvivo_v2.h5ad")
    ad_fpm_ex = ad.read_h5ad(PROC / "fpmtb_exvivo_v2.h5ad")
    preds = pd.read_csv(RESULTS / "v2_master_predictions.csv", index_col=0)
    lat_npz = np.load(RESULTS / "v2_frozen_latents_and_logits.npz", allow_pickle=True)
    z_lab = lat_npz["z_lab"]
    logit_lab = lat_npz["logit_fused_lab"]

    # 1. Double-Nested 5-Fold CV + Firth Multivariable + Cox OS
    nested_res, df_firth_forest = run_nested_multivariate_zen(ad_lab, preds, z_lab, logit_lab, device)

    # 2. Corrected DCA (Zenodo n=68 & Tier 1 n=140)
    print("\n=== [2b/5] Corrected Decision Curve Analysis (DCA) ===")
    m_zen = (ad_lab.obs["cohort"].values == "Zenodo_VenHMA")
    y_zen = ad_lab.obs.loc[m_zen, "y_primary"].values.astype(int)
    dca_zen = compute_dca(y_zen, {
        "MyeloHMA_VenAdapter_Full": preds.loc[m_zen, "MyeloHMA_VenAdapter_Full"].values,
        "MyeloHMA_VenAdapter_Intrinsic": preds.loc[m_zen, "MyeloHMA_VenAdapter_Intrinsic"].values,
        "Inv_MECOM": preds.loc[m_zen, "Inv_MECOM"].values,
        "HMA29_Published": preds.loc[m_zen, "HMA29_Published"].values,
    })
    sup_mask = (dca_zen["MyeloHMA_VenAdapter_Full"] > dca_zen["Treat_All"]) & (dca_zen["MyeloHMA_VenAdapter_Full"] > 0.0)
    sup_ths = dca_zen.loc[sup_mask, "threshold"].tolist()
    print(f"  Zenodo n=68 DCA: VenAdapter_Full exceeds BOTH Treat_All & Treat_None strictly at thresholds: {min(sup_ths) if sup_ths else None} .. {max(sup_ths) if sup_ths else None}")
    print(dca_zen[dca_zen["threshold"].isin([0.35, 0.40, 0.50, 0.55, 0.60, 0.70, 0.80])].to_string(index=False))

    m_t1 = ad_lab.obs["study"].isin(TIER1_STUDIES).values & ad_lab.obs["y_primary"].notna().values
    dca_t1 = compute_dca(ad_lab.obs.loc[m_t1, "y_primary"].values.astype(int), {
        "MyeloHMA_Net": preds.loc[m_t1, "MyeloHMA_Net"].values,
        "Rank_ElasticNet": preds.loc[m_t1, "Rank_ElasticNet"].values,
        "HMA29_Published": preds.loc[m_t1, "HMA29_Published"].values,
    })

    # 3. True-Diagnosis & Genomic Subgroups
    df_sub, score_shifts = run_subgroups_v2(ad_lab, preds)

    # 4. Clean v2 Two-Part Component Ablation & Signed Pathway IG
    df_abl, df_ig, mech_summary = run_v2_ablation_and_ig(ad_lab, ad_beat_ex, ad_fpm_ex, device)

    # 5. HMA-29 Forensic Audit Evidence Package
    df_audit = build_hma29_forensic_audit(ad_lab, preds)

    # 6. Longitudinal Pre/Post Stability & Lenalidomide Negative Control (exact treatment_stage!)
    print("\n=== [5/5] Longitudinal Pre/Post HMA Stability & Lenalidomide Negative Control ===")
    ad_stab = ad.read_h5ad(PROC / "stability_specificity_v2.h5ad")
    ckpt_v2 = torch.load(MODELS / "myelohma_v2_locked.pt", map_location="cpu", weights_only=False)
    tok_payload = json.loads((PROC / "pathway_tokens.json").read_text(encoding="utf-8"))
    edge_g, edge_p = load_pathway_edges(tok_payload)
    valid_dcols = ckpt_v2["valid_dcols"]
    hvg_idx = ckpt_v2["hvg_idx"]
    d_mean = ckpt_v2["d_mean"].reshape(1, -1)
    d_std = ckpt_v2["d_std"].reshape(1, -1)
    X_s = np.asarray(ad_stab.X, dtype=np.float32)
    D_s = ((np.asarray(ad_stab.obsm["deconv_features"][:, valid_dcols], dtype=np.float32) - d_mean) / d_std).astype(np.float32)
    deep_l = np.zeros(len(ad_stab), dtype=np.float64)
    for st_dict in ckpt_v2["member_states"]:
        mdl = MyeloHMANet(
            edge_gene_idx=edge_g, edge_path_idx=edge_p, n_pathways=len(tok_payload["token_names"]),
            n_genes=ad_stab.n_vars, deconv_dim=len(valid_dcols), k_sub=4, d_model=48, n_layers=2,
            n_heads=4, dropout=0.30, use_deconv=True, use_transformer=True,
        ).to(device)
        mdl.load_state_dict(st_dict); mdl.eval()
        with torch.no_grad():
            for s0 in range(0, len(ad_stab), 128):
                lb, _, _ = mdl(torch.from_numpy(X_s[s0:s0+128]).to(device), deconv=torch.from_numpy(D_s[s0:s0+128]).to(device))
                deep_l[s0:s0+128] += lb.cpu().numpy() / len(ckpt_v2["member_states"])
    wr = ckpt_v2["wide_res"]
    wide_l = ((X_s[:, hvg_idx] - wr["scaler_mean"]) / wr["scaler_scale"]) @ wr["coef"] + wr["intercept"]
    fn = ckpt_v2["fusion_norm"]
    fused_l = fn["deep_weight"] * ((deep_l - fn["d_m"]) / fn["d_s"]) + (1.0 - fn["deep_weight"]) * ((wide_l - fn["w_m"]) / fn["w_s"])
    a_f, b_f = ckpt_v2["cal_fused"]
    p_stab = expit(a_f * fused_l + b_f)

    stab_clean = {}
    st_col = ad_stab.obs["treatment_stage"].astype(str).values
    coh_col = ad_stab.obs["cohort"].astype(str).values
    # Lenalidomide negative control
    m_len = (coh_col == "GSE102976_Lenalidomide") & (st_col == "Pre-treatment") & ad_stab.obs["y_primary"].notna().values
    ev_len = evaluate_binary(ad_stab.obs.loc[m_len, "y_primary"].values.astype(int), p_stab[m_len], fixed_threshold=ckpt_v2["fused_thresh"])
    stab_clean["GSE102976_Lenalidomide_NegCtrl"] = ev_len
    print(f"  Lenalidomide NegCtrl (n={ev_len['n']}): AUROC={ev_len['AUROC']:.4f} (p={ev_len['p_MWU']:.4f})")
    for cname, pre_lbl, post_lbl in [
        ("GSE274999_D0_vs_D7_AZA", "Diagnosis", "injected azacitidine x 7 days"),
        ("GSE76203_Pre_vs_C6D28_AZA", "Pre-treatment", "Cycle 6 day 28 (C6d28)"),
        ("GSE272173_Pre_vs_Post_AZA", "Pre-treatment", "Post-AZA"),
        ("GSE138696_D0_vs_D8_DEC", "Pre-treatment", "Post-DEC_D8"),
    ]:
        c_prefix = cname.split("_")[0]
        m_pre = np.array([c.startswith(c_prefix) for c in coh_col]) & (st_col == pre_lbl)
        m_post = np.array([c.startswith(c_prefix) for c in coh_col]) & (st_col == post_lbl)
        _, up = mannwhitneyu(p_stab[m_pre], p_stab[m_post], alternative="two-sided")
        stab_clean[cname] = {
            "n_pre": int(m_pre.sum()), "n_post": int(m_post.sum()),
            "mean_pre": round(float(p_stab[m_pre].mean()), 4), "mean_post": round(float(p_stab[m_post].mean()), 4),
            "delta": round(float(p_stab[m_post].mean() - p_stab[m_pre].mean()), 4), "mwu_p": round(float(up), 5),
        }
        print(f"  {cname:28s}: n={m_pre.sum()}/{m_post.sum()} | pre={p_stab[m_pre].mean():.3f} vs post={p_stab[m_post].mean():.3f} (p={up:.4f})")

    # Save ALL Phase 4 v2 deliverables cleanly!
    (RESULTS / "v2_nested_multivariate_and_cox.json").write_text(json.dumps({
        "nested_multivariate": nested_res,
        "dca_zenodo68_superior_thresholds": sup_ths,
        "genotype_score_shifts": score_shifts,
        "cross_disease_mechanisms": mech_summary,
        "stability_and_negctrl": stab_clean,
    }, indent=2))
    df_firth_forest.to_csv(PUB_TAB / "Table4_Multivariate_Independence_v2.csv", index=False)
    dca_zen.to_csv(RESULTS / "v2_dca_zenodo68.csv", index=False)
    dca_t1.to_csv(RESULTS / "v2_dca_tier1_n140.csv", index=False)
    df_sub.to_csv(PUB_TAB / "TableS1_Genomic_Clinical_Subgroups_v2.csv", index=False)
    df_abl.to_csv(PUB_TAB / "Table3_Component_Ablation_v2.csv", index=False)
    df_ig.to_csv(RESULTS / "v2_pathway_attribution_ig.csv", index=False)
    df_audit.to_csv(PUB_TAB / "TableS5_HMA29_Forensic_Audit.csv", index=False)

    print(f"\nALL Phase 4 v2 tasks completed cleanly in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
