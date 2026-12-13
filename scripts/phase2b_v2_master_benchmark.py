#!/usr/bin/env python3
"""
Phase 2b/3 v2 Master Zero-Leakage Benchmark & External Validation Pipeline
===========================================================================
Implements all 6 rigorous pre-submission methodological upgrades:
  1. Uses cleaned v2 warehouse (`labeled_cohorts_v2.h5ad`, n=386; `beataml2_exvivo_v2.h5ad`, n=153;
     `fpmtb_exvivo_v2.h5ad`, n=106; `stability_specificity_v2.h5ad`, n=222):
     - GSE76203 deduplicated (n=18 unique patients, exact Table S1 WHO diagnoses)
     - GSE61162 corrected to BMMNC (is_cd34_sorted=0)
     - BeatAML2_HMA_mono (n=47) WITHDRAWN from clinical response (retained strictly as
       BeatAML2_HMA_OS_Exploratory n=95 / n=90 excl. 5 HMA-29 overlaps)
     - BeatAML2_VenHMA_Frontline strictly verified (n=8 InitialDx+Induction / n=7 excl. 1 HMA-29 overlap)
     - NEW untouched external AML Ven+Dec clinical cohort: GSE270621_VenDEC (n=21: 9R/12NR)
     - NEW untouched external AML paired ex vivo cohort: FPMTB Zenodo 7274740 (n=106: AZA/DEC/VEN/AraC/LEN)
  2. Pre-specified Primary Model (`MyeloHMA-Net`) reported side-by-side with `MyeloHMA-PathTransformer`,
     strongest linear baseline (`Rank_ElasticNet`), fixed-pathway ML (`Pathway_Ridge/XGBoost/LightGBM`),
     `LSC17`, and exact published `HMA-29`. Both Macro-5 AND Pooled Micro-AUROC reported.
  3. Strict Pure-CD34+-Only Training Sensitivity Analysis (n=126, excluding BMMNC GSE61162) testing
     true CD34+ -> BMMNC zero-shot transfer on GSE61162, GSE77750, and BeatAML2/FPMTB ex vivo HMA.
  4. Tier 4B AML HMA+Venetoclax Head-to-Head Incremental Value on SAME Zenodo patients (broad n=68
     AND strict excl. 9 MLFS n=59) and SAME 5 folds:
     Inv_MECOM (-MECOM), BCL2-MCL1, LSC17, HMA-29, MyeloHMA_Net_ZeroShot, Rank_ElasticNet_ZeroShot,
     Frozen_PathTransformer_LinearProbe, Apoptosis_9G_Ridge, Apoptosis_14F_Ridge,
     MyeloHMA_VenAdapter_Full, MyeloHMA_VenAdapter_Intrinsic -> paired DeLong delta + 95% CI!
  5. Locked Zero-Shot External Transfer across THREE untouched clinical Ven-HMA cohorts
     (GSE270621_VenDEC n=21, BeatAML2_VenHMA_Frontline n=8 [n=7 no-HMA29-ov], GSE155431 n=9;
     pooled external n=38) + BOTH BeatAML2 (n=153, incl. strictly outside-SSL subset) and
     FPMTB (n=106, 100% outside-SSL) paired ex vivo drug screens!
  6. Unified Kaplan-Meier median OS + 95% CI + Number-at-Risk tables strictly on the SAME n=68
     (and strict n=59) treated Zenodo patients (zero untreated samples!).
"""

import json
import time
import warnings
from pathlib import Path

import anndata as ad
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy.special import expit, logit
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from eval_utils import (
    LOIO_GROUPS,
    TIER1_STUDIES,
    delong_roc_test,
    evaluate_binary,
    evaluate_survival,
    find_youden_threshold,
)
from myelohma_model import MyeloHMANet, VenetoclaxResidualAdapter
from phase2a_pretrain_myelohmanet import (
    get_valid_deconv_cols,
    load_pathway_edges,
    prepare_linear_cpm,
    set_seed,
)
from phase2b_final_myelohmanet import (
    extract_ven_axis_v2,
    fit_predict_myelohma_hybrid,
)
from phase2b_train_eval_myelohmanet import (
    compute_cohort_class_weights,
    get_unsupervised_myeloid_hvgs,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
NONSEQ = ROOT / "data" / "non_sequencing"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
PUB_TAB = RESULTS / "publication_tables"
PUB_TAB.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Unsupervised Logit Centering Helper (Zero Test Labels!)
# ---------------------------------------------------------------------------
def unsupervised_logit_center(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    z = logit(p)
    z_c = z - np.median(z)
    return expit(z_c)


def eval_with_centering(y_true, y_prob, locked_thresh=0.5):
    m_raw = evaluate_binary(y_true, y_prob, fixed_threshold=locked_thresh)
    p_cen = unsupervised_logit_center(y_prob)
    m_cen = evaluate_binary(y_true, p_cen, fixed_threshold=0.5)
    m_raw["Sens_unsupervised_centered"] = m_cen["Sens"]
    m_raw["Spec_unsupervised_centered"] = m_cen["Spec"]
    m_raw["BAcc_unsupervised_centered"] = m_cen["BAcc"]
    m_raw["ECE_unsupervised_centered"] = m_cen["ECE"]
    return m_raw


# ---------------------------------------------------------------------------
# Exact Published Signatures: HMA-29 (Guo 2026) & LSC17 (Ng 2016)
# ---------------------------------------------------------------------------
def score_published_signatures(adata: ad.AnnData) -> dict:
    pdir = NONSEQ / "pathway_priors"
    g2i = {g: i for i, g in enumerate(adata.var_names)}

    # HMA-29 (Guo et al. 2026) on log2(CPM+1) / log2_norm
    h29 = json.loads((pdir / "HMA29_Guo2026_weights.json").read_text())
    w29 = h29["weights"]
    b29 = float(h29.get("intercept", 0.0))
    Xlog = np.asarray(adata.layers["log2_norm"], dtype=np.float64)
    # Match Guo et al. exact formula using log2_norm (or log2(raw+1) for counts)
    Xraw = np.asarray(adata.layers["raw_expr"], dtype=np.float64)
    assays = adata.obs["assay"].fillna("RNA-seq").astype(str).values
    lin_h29 = np.full(adata.n_obs, b29, dtype=np.float64)
    for g, w in w29.items():
        if g in g2i:
            j = g2i[g]
            # Use log2(CPM+1) consistently across RNA-seq and log2_norm for microarray (single-sample)
            lin_h29 += float(w) * Xlog[:, j]
    p_h29 = expit(lin_h29)

    # LSC17 (Ng et al. 2016) on rank-quantile X
    lsc = json.loads((pdir / "LSC17_Ng2016_weights.json").read_text())["weights"]
    Xrk = np.asarray(adata.X, dtype=np.float64)
    s_lsc = np.zeros(adata.n_obs, dtype=np.float64)
    for g, w in lsc.items():
        if g in g2i:
            s_lsc += float(w) * Xrk[:, g2i[g]]
    # Standardize LSC17 into probability-like [0,1] via sigmoid of robust z (ranking invariant)
    p_lsc = expit((s_lsc - np.median(s_lsc)) / max(np.std(s_lsc), 1e-6))

    return {"HMA29_Published": p_h29, "HMA29_raw_logit": lin_h29, "LSC17": p_lsc, "LSC17_raw": s_lsc}


# ---------------------------------------------------------------------------
# Standard Zero-Leakage Baselines (Rank_ElasticNet, Pathway_Ridge/XGB/LGBM)
# ---------------------------------------------------------------------------
def fit_predict_baselines(X_tr, P_tr, y_tr, study_tr, X_te_dict, P_te_dict, hvg_idx, seed=42):
    uniq_st = sorted(np.unique(study_tr))
    st2id = {s: i for i, s in enumerate(uniq_st)}
    dom_tr = np.array([st2id[s] for s in study_tr], dtype=np.int64)
    w_tr = compute_cohort_class_weights(y_tr, dom_tr)

    strat_key = [f"{s}_{int(y)}" for s, y in zip(study_tr, y_tr)]
    use_strat = strat_key if pd.Series(strat_key).value_counts().min() >= 5 else y_tr
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    out_probs = {m: {} for m in ("Rank_ElasticNet", "Pathway_Ridge", "Pathway_XGBoost", "Pathway_LightGBM")}
    out_thresh = {}

    # 1. Rank_ElasticNet (over 3,000 unsupervised myeloid HVGs)
    sc_g = StandardScaler()
    Xg_tr = sc_g.fit_transform(X_tr[:, hvg_idx])
    best_cfg, best_auc = (0.05, 0.3), -1.0
    for c in (0.01, 0.05, 0.2):
        for l1r in (0.15, 0.5):
            oof = np.zeros(len(y_tr))
            for ti, vi in skf.split(Xg_tr, use_strat):
                clf = LogisticRegression(
                    penalty="elasticnet", solver="saga", C=c, l1_ratio=l1r,
                    max_iter=600, random_state=seed
                )
                clf.fit(Xg_tr[ti], y_tr[ti], sample_weight=w_tr[ti])
                oof[vi] = clf.predict_proba(Xg_tr[vi])[:, 1]
            auc = roc_auc_score(y_tr, oof)
            if auc > best_auc:
                best_auc, best_cfg = auc, (c, l1r)
    oof_en = np.zeros(len(y_tr))
    for ti, vi in skf.split(Xg_tr, use_strat):
        clf = LogisticRegression(
            penalty="elasticnet", solver="saga", C=best_cfg[0], l1_ratio=best_cfg[1],
            max_iter=600, random_state=seed
        )
        clf.fit(Xg_tr[ti], y_tr[ti], sample_weight=w_tr[ti])
        oof_en[vi] = clf.predict_proba(Xg_tr[vi])[:, 1]
    out_thresh["Rank_ElasticNet"] = find_youden_threshold(y_tr, oof_en)
    clf_en = LogisticRegression(
        penalty="elasticnet", solver="saga", C=best_cfg[0], l1_ratio=best_cfg[1],
        max_iter=800, random_state=seed
    )
    clf_en.fit(Xg_tr, y_tr, sample_weight=w_tr)
    for k, Xte in X_te_dict.items():
        out_probs["Rank_ElasticNet"][k] = clf_en.predict_proba(sc_g.transform(Xte[:, hvg_idx]))[:, 1]

    # 2. Pathway_Ridge
    sc_p = StandardScaler()
    Xp_tr = sc_p.fit_transform(P_tr)
    best_c, best_auc = 0.05, -1.0
    for c in (0.005, 0.02, 0.1, 0.5):
        oof = np.zeros(len(y_tr))
        for ti, vi in skf.split(Xp_tr, use_strat):
            clf = LogisticRegression(C=c, penalty="l2", max_iter=500, random_state=seed)
            clf.fit(Xp_tr[ti], y_tr[ti], sample_weight=w_tr[ti])
            oof[vi] = clf.predict_proba(Xp_tr[vi])[:, 1]
        auc = roc_auc_score(y_tr, oof)
        if auc > best_auc:
            best_auc, best_c = auc, c
    oof_pr = np.zeros(len(y_tr))
    for ti, vi in skf.split(Xp_tr, use_strat):
        clf = LogisticRegression(C=best_c, penalty="l2", max_iter=500, random_state=seed)
        clf.fit(Xp_tr[ti], y_tr[ti], sample_weight=w_tr[ti])
        oof_pr[vi] = clf.predict_proba(Xp_tr[vi])[:, 1]
    out_thresh["Pathway_Ridge"] = find_youden_threshold(y_tr, oof_pr)
    clf_pr = LogisticRegression(C=best_c, penalty="l2", max_iter=500, random_state=seed)
    clf_pr.fit(Xp_tr, y_tr, sample_weight=w_tr)
    for k, Pte in P_te_dict.items():
        out_probs["Pathway_Ridge"][k] = clf_pr.predict_proba(sc_p.transform(Pte))[:, 1]

    # 3. Pathway_XGBoost
    oof_x = np.zeros(len(y_tr))
    for ti, vi in skf.split(P_tr, use_strat):
        m = xgb.XGBClassifier(
            n_estimators=120, max_depth=3, learning_rate=0.04, subsample=0.8,
            colsample_bytree=0.5, reg_lambda=5.0, random_state=seed, eval_metric="logloss", verbosity=0
        )
        m.fit(P_tr[ti], y_tr[ti], sample_weight=w_tr[ti])
        oof_x[vi] = m.predict_proba(P_tr[vi])[:, 1]
    out_thresh["Pathway_XGBoost"] = find_youden_threshold(y_tr, oof_x)
    m_x = xgb.XGBClassifier(
        n_estimators=120, max_depth=3, learning_rate=0.04, subsample=0.8,
        colsample_bytree=0.5, reg_lambda=5.0, random_state=seed, eval_metric="logloss", verbosity=0
    )
    m_x.fit(P_tr, y_tr, sample_weight=w_tr)
    for k, Pte in P_te_dict.items():
        out_probs["Pathway_XGBoost"][k] = m_x.predict_proba(Pte)[:, 1]

    # 4. Pathway_LightGBM
    oof_l = np.zeros(len(y_tr))
    for ti, vi in skf.split(P_tr, use_strat):
        m = lgb.LGBMClassifier(
            n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, min_child_samples=8,
            random_state=seed, verbose=-1
        )
        m.fit(P_tr[ti], y_tr[ti], sample_weight=w_tr[ti])
        oof_l[vi] = m.predict_proba(P_tr[vi])[:, 1]
    out_thresh["Pathway_LightGBM"] = find_youden_threshold(y_tr, oof_l)
    m_l = lgb.LGBMClassifier(
        n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, min_child_samples=8,
        random_state=seed, verbose=-1
    )
    m_l.fit(P_tr, y_tr, sample_weight=w_tr)
    for k, Pte in P_te_dict.items():
        out_probs["Pathway_LightGBM"][k] = m_l.predict_proba(Pte)[:, 1]

    return out_probs, out_thresh


# ---------------------------------------------------------------------------
# Tier 4B AML HMA+Venetoclax Head-to-Head + Locked External Validation
# ---------------------------------------------------------------------------
def fit_ven_adapter_pair(z_tr, l_tr, v_tr, y_tr, z_te_dict, l_te_dict, v_te_dict, device, seed=42, use_nn=True):
    """Fit hybrid VenAdapter (50% balanced L2 logit + 50% VenetoclaxResidualAdapter) strictly on training fold."""
    sc = StandardScaler()
    v_tr_s = sc.fit_transform(v_tr)
    F_tr = np.hstack([l_tr.reshape(-1, 1), v_tr_s])
    clf = LogisticRegression(C=0.15, class_weight="balanced", max_iter=500, random_state=seed)
    clf.fit(F_tr, y_tr)

    if use_nn:
        set_seed(seed)
        adapter = VenetoclaxResidualAdapter(d_latent=z_tr.shape[1], d_ven_axis=v_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(adapter.parameters(), lr=5e-3, weight_decay=0.12)
        vt_tr = torch.from_numpy(v_tr_s.astype(np.float32)).to(device)
        zt_tr = torch.from_numpy(z_tr.astype(np.float32)).to(device)
        lt_tr = torch.from_numpy(l_tr.astype(np.float32)).to(device)
        yt_tr = torch.from_numpy(y_tr.astype(np.float32)).to(device)
        pos_w = torch.tensor([(y_tr == 0).sum() / max((y_tr == 1).sum(), 1)], device=device)
        adapter.train()
        for _ in range(120):
            loss = F.binary_cross_entropy_with_logits(adapter(lt_tr, zt_tr, vt_tr), yt_tr, pos_weight=pos_w)
            opt.zero_grad(); loss.backward(); opt.step()
        adapter.eval()

    preds = {}
    for k in z_te_dict:
        v_te_s = sc.transform(v_te_dict[k])
        F_te = np.hstack([l_te_dict[k].reshape(-1, 1), v_te_s])
        p_lin = clf.predict_proba(F_te)[:, 1]
        if use_nn:
            with torch.no_grad():
                p_nn = torch.sigmoid(adapter(
                    torch.from_numpy(l_te_dict[k].astype(np.float32)).to(device),
                    torch.from_numpy(z_te_dict[k].astype(np.float32)).to(device),
                    torch.from_numpy(v_te_s.astype(np.float32)).to(device),
                )).cpu().numpy()
            preds[k] = 0.5 * p_lin + 0.5 * p_nn
        else:
            preds[k] = p_lin
    return preds


def run_tier4b_head_to_head_and_external(
    ad_lab: ad.AnnData,
    ad_beat_ex: ad.AnnData,
    ad_fpm_ex: ad.AnnData,
    full_out: dict,
    base_full_probs: dict,
    pub_lab: dict,
    pub_beat_ex: dict,
    pub_fpm_ex: dict,
    device: torch.device,
):
    print("\n" + "=" * 75)
    print("TIER 4B: HEAD-TO-HEAD INCREMENTAL VALUE & LOCKED EXTERNAL VEN-HMA VALIDATION")
    print("=" * 75)

    g2i = {g: i for i, g in enumerate(ad_lab.var_names)}
    ven_lab_14 = extract_ven_axis_v2(ad_lab)
    ven_beat_14 = extract_ven_axis_v2(ad_beat_ex)
    ven_fpm_14 = extract_ven_axis_v2(ad_fpm_ex)

    # 9 cell-intrinsic apoptosis/MECOM genes & ratios (indices 0..8 of ven_axis_14 — zero sorting-purity shift!)
    # [BCL2, MCL1, BCL2L1, BCL2A1, MECOM, CD34, BCL2-MCL1, BCL2-BCL2L1, BCL2-BCL2A1]
    IDX_9G = list(range(9))

    # Extract masks for Zenodo (n=68 broad, n=59 strict) and 3 untouched external Ven-HMA cohorts
    m_zen = (ad_lab.obs["cohort"].values == "Zenodo_VenHMA")
    m_g270 = (ad_lab.obs["cohort"].values == "GSE270621_VenDEC")
    m_bv = (ad_lab.obs["cohort"].values == "BeatAML2_VenHMA_Frontline")
    m_g155 = (ad_lab.obs["cohort"].values == "GSE155431")

    y_zen_broad = ad_lab.obs.loc[m_zen, "y_primary"].values.astype(int)
    y_zen_strict_raw = ad_lab.obs.loc[m_zen, "y_strict"].values
    m_zen_strict_rel = ~np.isnan(y_zen_strict_raw)  # 59 patients (excludes 9 MLFS!)

    z_all = full_out["te_z"]["all_lab"]
    l_all = full_out["fused_logits"]["all_lab"]
    p_myelo_zs = full_out["fused_probs"]["all_lab"]
    p_en_zs = base_full_probs["Rank_ElasticNet"]["all_lab"]

    # Convenience dictionaries for external evaluation
    ext_masks = {
        "GSE270621_VenDEC": m_g270,
        "BeatAML2_VenHMA_Frontline": m_bv,
        "GSE155431": m_g155,
    }
    ext_z = {k: z_all[m] for k, m in ext_masks.items()}
    ext_z["BeatAML2_ExVivo"] = full_out["te_z"]["beat_ex"]
    ext_z["FPMTB_ExVivo"] = full_out["te_z"]["fpm_ex"]

    ext_l = {k: l_all[m] for k, m in ext_masks.items()}
    ext_l["BeatAML2_ExVivo"] = full_out["fused_logits"]["beat_ex"]
    ext_l["FPMTB_ExVivo"] = full_out["fused_logits"]["fpm_ex"]

    ext_v14 = {k: ven_lab_14[m] for k, m in ext_masks.items()}
    ext_v14["BeatAML2_ExVivo"] = ven_beat_14
    ext_v14["FPMTB_ExVivo"] = ven_fpm_14

    ext_v9 = {k: v[:, IDX_9G] for k, v in ext_v14.items()}

    # 11 comparators on Zenodo_VenHMA (SAME 5 folds, seed=42!)
    z_zen, l_zen, v14_zen, v9_zen = z_all[m_zen], l_all[m_zen], ven_lab_14[m_zen], ven_lab_14[m_zen][:, IDX_9G]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_preds = {
        "Inv_MECOM": 1.0 - ad_lab.X[m_zen, g2i["MECOM"]],
        "BCL2_minus_MCL1": expit(4.0 * (ad_lab.X[m_zen, g2i["BCL2"]] - ad_lab.X[m_zen, g2i["MCL1"]])),
        "LSC17": pub_lab["LSC17"][m_zen],
        "HMA29_Published": pub_lab["HMA29_Published"][m_zen],
        "MyeloHMA_Net_ZeroShot": p_myelo_zs[m_zen],
        "Rank_ElasticNet_ZeroShot": p_en_zs[m_zen],
        "Frozen_PathTransformer_LinearProbe": np.zeros(len(y_zen_broad)),
        "Apoptosis_9G_Ridge": np.zeros(len(y_zen_broad)),
        "Apoptosis_14F_Ridge": np.zeros(len(y_zen_broad)),
        "MyeloHMA_VenAdapter_Intrinsic": np.zeros(len(y_zen_broad)),
        "MyeloHMA_VenAdapter_Full": np.zeros(len(y_zen_broad)),
    }

    for fk, (ti, vi) in enumerate(skf.split(z_zen, y_zen_broad)):
        # Frozen PathTransformer 48-d latent linear probe (ZERO apoptosis genes!)
        sc_z = StandardScaler()
        clf_z = LogisticRegression(C=0.2, class_weight="balanced", max_iter=500, random_state=42 + fk)
        clf_z.fit(sc_z.fit_transform(z_zen[ti]), y_zen_broad[ti])
        oof_preds["Frozen_PathTransformer_LinearProbe"][vi] = clf_z.predict_proba(sc_z.transform(z_zen[vi]))[:, 1]

        # Apoptosis 9-gene Ridge (ZERO MyeloHMA!)
        sc_9 = StandardScaler()
        clf_9 = LogisticRegression(C=0.15, class_weight="balanced", max_iter=500, random_state=42 + fk)
        clf_9.fit(sc_9.fit_transform(v9_zen[ti]), y_zen_broad[ti])
        oof_preds["Apoptosis_9G_Ridge"][vi] = clf_9.predict_proba(sc_9.transform(v9_zen[vi]))[:, 1]

        # Apoptosis+Diff 14-feature Ridge (ZERO MyeloHMA!)
        sc_14 = StandardScaler()
        clf_14 = LogisticRegression(C=0.15, class_weight="balanced", max_iter=500, random_state=42 + fk)
        clf_14.fit(sc_14.fit_transform(v14_zen[ti]), y_zen_broad[ti])
        oof_preds["Apoptosis_14F_Ridge"][vi] = clf_14.predict_proba(sc_14.transform(v14_zen[vi]))[:, 1]

        # Full VenAdapter (frozen MyeloHMA + 14F)
        p_full = fit_ven_adapter_pair(
            z_zen[ti], l_zen[ti], v14_zen[ti], y_zen_broad[ti],
            {"v": z_zen[vi]}, {"v": l_zen[vi]}, {"v": v14_zen[vi]},
            device=device, seed=42 + fk, use_nn=True,
        )["v"]
        oof_preds["MyeloHMA_VenAdapter_Full"][vi] = p_full

        # Intrinsic VenAdapter (frozen MyeloHMA + 9G cell-intrinsic, sorting-purity-invariant!)
        p_intr = fit_ven_adapter_pair(
            z_zen[ti], l_zen[ti], v9_zen[ti], y_zen_broad[ti],
            {"v": z_zen[vi]}, {"v": l_zen[vi]}, {"v": v9_zen[vi]},
            device=device, seed=42 + fk, use_nn=True,
        )["v"]
        oof_preds["MyeloHMA_VenAdapter_Intrinsic"][vi] = p_intr

    # Also run strict n=59 (excluding 9 MLFS!) 5-fold CV cleanly from scratch so zero MLFS labels enter training!
    z_59, l_59, v14_59, v9_59 = z_zen[m_zen_strict_rel], l_zen[m_zen_strict_rel], v14_zen[m_zen_strict_rel], v9_zen[m_zen_strict_rel]
    y_59 = y_zen_strict_raw[m_zen_strict_rel].astype(int)
    skf59 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_59 = {
        "Inv_MECOM": oof_preds["Inv_MECOM"][m_zen_strict_rel],
        "BCL2_minus_MCL1": oof_preds["BCL2_minus_MCL1"][m_zen_strict_rel],
        "LSC17": oof_preds["LSC17"][m_zen_strict_rel],
        "HMA29_Published": oof_preds["HMA29_Published"][m_zen_strict_rel],
        "MyeloHMA_Net_ZeroShot": oof_preds["MyeloHMA_Net_ZeroShot"][m_zen_strict_rel],
        "Rank_ElasticNet_ZeroShot": oof_preds["Rank_ElasticNet_ZeroShot"][m_zen_strict_rel],
        "Frozen_PathTransformer_LinearProbe": np.zeros(len(y_59)),
        "Apoptosis_9G_Ridge": np.zeros(len(y_59)),
        "Apoptosis_14F_Ridge": np.zeros(len(y_59)),
        "MyeloHMA_VenAdapter_Intrinsic": np.zeros(len(y_59)),
        "MyeloHMA_VenAdapter_Full": np.zeros(len(y_59)),
    }
    for fk, (ti, vi) in enumerate(skf59.split(z_59, y_59)):
        sc_z = StandardScaler()
        clf_z = LogisticRegression(C=0.2, class_weight="balanced", max_iter=500, random_state=42 + fk)
        clf_z.fit(sc_z.fit_transform(z_59[ti]), y_59[ti])
        oof_59["Frozen_PathTransformer_LinearProbe"][vi] = clf_z.predict_proba(sc_z.transform(z_59[vi]))[:, 1]

        sc_9 = StandardScaler()
        clf_9 = LogisticRegression(C=0.15, class_weight="balanced", max_iter=500, random_state=42 + fk)
        clf_9.fit(sc_9.fit_transform(v9_59[ti]), y_59[ti])
        oof_59["Apoptosis_9G_Ridge"][vi] = clf_9.predict_proba(sc_9.transform(v9_59[vi]))[:, 1]

        sc_14 = StandardScaler()
        clf_14 = LogisticRegression(C=0.15, class_weight="balanced", max_iter=500, random_state=42 + fk)
        clf_14.fit(sc_14.fit_transform(v14_59[ti]), y_59[ti])
        oof_59["Apoptosis_14F_Ridge"][vi] = clf_14.predict_proba(sc_14.transform(v14_59[vi]))[:, 1]

        oof_59["MyeloHMA_VenAdapter_Full"][vi] = fit_ven_adapter_pair(
            z_59[ti], l_59[ti], v14_59[ti], y_59[ti],
            {"v": z_59[vi]}, {"v": l_59[vi]}, {"v": v14_59[vi]},
            device=device, seed=42 + fk, use_nn=True,
        )["v"]
        oof_59["MyeloHMA_VenAdapter_Intrinsic"][vi] = fit_ven_adapter_pair(
            z_59[ti], l_59[ti], v9_59[ti], y_59[ti],
            {"v": z_59[vi]}, {"v": l_59[vi]}, {"v": v9_59[vi]},
            device=device, seed=42 + fk, use_nn=True,
        )["v"]

    # Lock models on full Zenodo_VenHMA (n=68) -> STRICTLY ZERO-SHOT on ALL external cohorts & ex vivo!
    locked_thresh_ven = {m: find_youden_threshold(y_zen_broad, oof_preds[m]) for m in oof_preds}
    ext_preds = {m: {} for m in oof_preds}

    # Direct formula comparators
    for k, msk in ext_masks.items():
        ext_preds["Inv_MECOM"][k] = 1.0 - ad_lab.X[msk, g2i["MECOM"]]
        ext_preds["BCL2_minus_MCL1"][k] = expit(4.0 * (ad_lab.X[msk, g2i["BCL2"]] - ad_lab.X[msk, g2i["MCL1"]]))
        ext_preds["LSC17"][k] = pub_lab["LSC17"][msk]
        ext_preds["HMA29_Published"][k] = pub_lab["HMA29_Published"][msk]
        ext_preds["MyeloHMA_Net_ZeroShot"][k] = p_myelo_zs[msk]
        ext_preds["Rank_ElasticNet_ZeroShot"][k] = p_en_zs[msk]

    for k, ad_ex, pub_ex, ex_key in [
        ("BeatAML2_ExVivo", ad_beat_ex, pub_beat_ex, "beat_ex"),
        ("FPMTB_ExVivo", ad_fpm_ex, pub_fpm_ex, "fpm_ex"),
    ]:
        ext_preds["Inv_MECOM"][k] = 1.0 - ad_ex.X[:, g2i["MECOM"]]
        ext_preds["BCL2_minus_MCL1"][k] = expit(4.0 * (ad_ex.X[:, g2i["BCL2"]] - ad_ex.X[:, g2i["MCL1"]]))
        ext_preds["LSC17"][k] = pub_ex["LSC17"]
        ext_preds["HMA29_Published"][k] = pub_ex["HMA29_Published"]
        ext_preds["MyeloHMA_Net_ZeroShot"][k] = full_out["fused_probs"][ex_key]
        ext_preds["Rank_ElasticNet_ZeroShot"][k] = base_full_probs["Rank_ElasticNet"][ex_key]

    # Fit locked Zenodo-trained heads
    sc_z = StandardScaler()
    clf_z = LogisticRegression(C=0.2, class_weight="balanced", max_iter=500, random_state=42)
    clf_z.fit(sc_z.fit_transform(z_zen), y_zen_broad)
    for k in ext_z:
        ext_preds["Frozen_PathTransformer_LinearProbe"][k] = clf_z.predict_proba(sc_z.transform(ext_z[k]))[:, 1]

    sc_9 = StandardScaler()
    clf_9 = LogisticRegression(C=0.15, class_weight="balanced", max_iter=500, random_state=42)
    clf_9.fit(sc_9.fit_transform(v9_zen), y_zen_broad)
    for k in ext_v9:
        ext_preds["Apoptosis_9G_Ridge"][k] = clf_9.predict_proba(sc_9.transform(ext_v9[k]))[:, 1]

    sc_14 = StandardScaler()
    clf_14 = LogisticRegression(C=0.15, class_weight="balanced", max_iter=500, random_state=42)
    clf_14.fit(sc_14.fit_transform(v14_zen), y_zen_broad)
    for k in ext_v14:
        ext_preds["Apoptosis_14F_Ridge"][k] = clf_14.predict_proba(sc_14.transform(ext_v14[k]))[:, 1]

    # Locked ensemble over 5 seeds for neural adapters
    p_full_ext = {k: np.zeros(len(ext_z[k])) for k in ext_z}
    p_intr_ext = {k: np.zeros(len(ext_z[k])) for k in ext_z}
    for s_k in range(5):
        pf = fit_ven_adapter_pair(z_zen, l_zen, v14_zen, y_zen_broad, ext_z, ext_l, ext_v14, device, seed=42 + s_k * 11, use_nn=True)
        pi = fit_ven_adapter_pair(z_zen, l_zen, v9_zen, y_zen_broad, ext_z, ext_l, ext_v9, device, seed=42 + s_k * 11, use_nn=True)
        for k in ext_z:
            p_full_ext[k] += pf[k] / 5.0
            p_intr_ext[k] += pi[k] / 5.0
    ext_preds["MyeloHMA_VenAdapter_Full"] = p_full_ext
    ext_preds["MyeloHMA_VenAdapter_Intrinsic"] = p_intr_ext

    # Few-shot curve on Zenodo_VenHMA (n=68)
    few_shot = {}
    for n_tr in (10, 20, 35, 50):
        aucs = []
        for rep in range(10):
            rng = np.random.RandomState(100 + rep)
            pos_i = np.where(y_zen_broad == 1)[0]
            neg_i = np.where(y_zen_broad == 0)[0]
            n_neg = max(2, int(round(n_tr * len(neg_i) / len(y_zen_broad))))
            n_pos = n_tr - n_neg
            tr_idx = np.concatenate([
                rng.choice(pos_i, size=min(n_pos, len(pos_i) - 2), replace=False),
                rng.choice(neg_i, size=min(n_neg, len(neg_i) - 2), replace=False),
            ])
            te_idx = np.setdiff1d(np.arange(len(y_zen_broad)), tr_idx)
            pr = fit_ven_adapter_pair(
                z_zen[tr_idx], l_zen[tr_idx], v14_zen[tr_idx], y_zen_broad[tr_idx],
                {"t": z_zen[te_idx]}, {"t": l_zen[te_idx]}, {"t": v14_zen[te_idx]},
                device=device, seed=100 + rep, use_nn=True,
            )["t"]
            aucs.append(float(roc_auc_score(y_zen_broad[te_idx], pr)))
        few_shot[str(n_tr)] = {"mean_AUROC": round(float(np.mean(aucs)), 4), "sd_AUROC": round(float(np.std(aucs)), 4)}

    # Evaluate ALL 11 comparators across Zenodo (n=68 & n=59) + 3 External Clinical Cohorts + Pooled External (n=38)
    rows_ven = []
    delong_ven = []

    y_g270 = ad_lab.obs.loc[m_g270, "y_primary"].values.astype(int)
    y_bv = ad_lab.obs.loc[m_bv, "y_primary"].values.astype(int)
    m_bv_no_ov = (ad_lab.obs.loc[m_bv, "hma29_train_overlap"].values == 0)
    y_g155 = ad_lab.obs.loc[m_g155, "y_primary"].values.astype(int)
    y_pool_ext = np.concatenate([y_g270, y_bv, y_g155])

    for m in oof_preds:
        th = locked_thresh_ven[m]
        m68 = eval_with_centering(y_zen_broad, oof_preds[m], locked_thresh=th)
        m59 = eval_with_centering(y_59, oof_59[m], locked_thresh=find_youden_threshold(y_59, oof_59[m]))
        m270 = eval_with_centering(y_g270, ext_preds[m]["GSE270621_VenDEC"], locked_thresh=th)
        mbv = eval_with_centering(y_bv, ext_preds[m]["BeatAML2_VenHMA_Frontline"], locked_thresh=th)
        mbv7 = eval_with_centering(y_bv[m_bv_no_ov], ext_preds[m]["BeatAML2_VenHMA_Frontline"][m_bv_no_ov], locked_thresh=th)
        m155 = eval_with_centering(y_g155, ext_preds[m]["GSE155431"], locked_thresh=th)
        p_pool = np.concatenate([
            ext_preds[m]["GSE270621_VenDEC"],
            ext_preds[m]["BeatAML2_VenHMA_Frontline"],
            ext_preds[m]["GSE155431"],
        ])
        mpool = eval_with_centering(y_pool_ext, p_pool, locked_thresh=th)

        # Survival on SAME n=68 treated & n=59 strict!
        t68 = ad_lab.obs.loc[m_zen, "os_days"].values.astype(float)
        e68 = ad_lab.obs.loc[m_zen, "os_event"].values.astype(float)
        sv68 = evaluate_survival(t68, e68, oof_preds[m], cutoff=th)
        sv59 = evaluate_survival(t68[m_zen_strict_rel], e68[m_zen_strict_rel], oof_59[m], cutoff=find_youden_threshold(y_59, oof_59[m]))

        row = {
            "Model": m,
            "Zen68_AUROC": m68["AUROC"], "Zen68_CI_lo": m68["AUROC_CI_lo"], "Zen68_CI_hi": m68["AUROC_CI_hi"],
            "Zen68_AUPRC": m68["AUPRC"], "Zen68_Brier": m68["Brier"], "Zen68_MWU_p": m68["MWU_p"],
            "Zen59_AUROC": m59["AUROC"], "Zen59_CI_lo": m59["AUROC_CI_lo"], "Zen59_CI_hi": m59["AUROC_CI_hi"],
            "GSE270621_n21_AUROC": m270["AUROC"], "GSE270621_CI_lo": m270["AUROC_CI_lo"], "GSE270621_CI_hi": m270["AUROC_CI_hi"],
            "GSE270621_Sens_locked": m270["Sens"], "GSE270621_Spec_locked": m270["Spec"],
            "GSE270621_Sens_cen": m270["Sens_unsupervised_centered"], "GSE270621_Spec_cen": m270["Spec_unsupervised_centered"],
            "BeatAML2_Ven8_AUROC": mbv["AUROC"], "BeatAML2_Ven8_Sens_locked": mbv["Sens"], "BeatAML2_Ven8_Sens_cen": mbv["Sens_unsupervised_centered"],
            "BeatAML2_Ven7_noHMA29ov_AUROC": mbv7["AUROC"],
            "GSE155431_n9_AUROC": m155["AUROC"],
            "PooledExt_n38_AUROC": mpool["AUROC"], "PooledExt_CI_lo": mpool["AUROC_CI_lo"], "PooledExt_CI_hi": mpool["AUROC_CI_hi"],
            "PooledExt_Sens_locked": mpool["Sens"], "PooledExt_Spec_locked": mpool["Spec"],
            "PooledExt_Sens_cen": mpool["Sens_unsupervised_centered"], "PooledExt_Spec_cen": mpool["Spec_unsupervised_centered"],
            "Zen68_OS_Cidx": sv68["c_index"], "Zen68_OS_HR": sv68["cox_HR_per_SD"],
            "Zen68_OS_HR_lo": sv68["cox_CI_lo"], "Zen68_OS_HR_hi": sv68["cox_CI_hi"], "Zen68_OS_cox_p": sv68["cox_p"],
            "Zen68_KM_med_hi_m": sv68["km_med_OS_high_months"], "Zen68_KM_med_lo_m": sv68["km_med_OS_low_months"],
            "Zen68_KM_logrank_p": sv68["logrank_p_median"],
            "Zen59_OS_Cidx": sv59["c_index"], "Zen59_OS_HR": sv59["cox_HR_per_SD"], "Zen59_OS_cox_p": sv59["cox_p"],
            "Zen59_KM_med_hi_m": sv59["km_med_OS_high_months"], "Zen59_KM_med_lo_m": sv59["km_med_OS_low_months"],
        }
        rows_ven.append(row)

    df_ven = pd.DataFrame(rows_ven)
    print("\n--- Tier 4B Head-to-Head Summary (Zenodo n=68 / n=59 & External n=21 / n=8 / n=9 / Pooled n=38) ---")
    print(df_ven[[
        "Model", "Zen68_AUROC", "Zen59_AUROC", "GSE270621_n21_AUROC",
        "BeatAML2_Ven8_AUROC", "GSE155431_n9_AUROC", "PooledExt_n38_AUROC",
        "Zen68_OS_HR", "Zen68_OS_cox_p", "Zen68_KM_med_hi_m", "Zen68_KM_med_lo_m"
    ]].to_string(index=False))

    # Paired DeLong comparisons on SAME patients / SAME folds!
    for ref_m in ("MyeloHMA_VenAdapter_Full", "MyeloHMA_VenAdapter_Intrinsic"):
        for cmp_m in ("Inv_MECOM", "BCL2_minus_MCL1", "LSC17", "HMA29_Published", "MyeloHMA_Net_ZeroShot",
                      "Frozen_PathTransformer_LinearProbe", "Apoptosis_9G_Ridge", "Apoptosis_14F_Ridge"):
            dl68 = delong_roc_test(y_zen_broad, oof_preds[ref_m], oof_preds[cmp_m])
            dl59 = delong_roc_test(y_59, oof_59[ref_m], oof_59[cmp_m])
            p_ref_ext = np.concatenate([ext_preds[ref_m]["GSE270621_VenDEC"], ext_preds[ref_m]["BeatAML2_VenHMA_Frontline"], ext_preds[ref_m]["GSE155431"]])
            p_cmp_ext = np.concatenate([ext_preds[cmp_m]["GSE270621_VenDEC"], ext_preds[cmp_m]["BeatAML2_VenHMA_Frontline"], ext_preds[cmp_m]["GSE155431"]])
            dlext = delong_roc_test(y_pool_ext, p_ref_ext, p_cmp_ext)
            dl270 = delong_roc_test(y_g270, ext_preds[ref_m]["GSE270621_VenDEC"], ext_preds[cmp_m]["GSE270621_VenDEC"])
            delong_ven.append({
                "Ref_Model": ref_m, "Comparator": cmp_m,
                "Zen68_delta": dl68["delta_auc"], "Zen68_CI": f"[{dl68['delta_CI_lo']:+.3f}, {dl68['delta_CI_hi']:+.3f}]", "Zen68_p": dl68["p_delong"],
                "Zen59_delta": dl59["delta_auc"], "Zen59_p": dl59["p_delong"],
                "GSE270621_delta": dl270["delta_auc"], "GSE270621_p": dl270["p_delong"],
                "PooledExt38_delta": dlext["delta_auc"], "PooledExt38_CI": f"[{dlext['delta_CI_lo']:+.3f}, {dlext['delta_CI_hi']:+.3f}]", "PooledExt38_p": dlext["p_delong"],
            })

    # Dual Independent Ex Vivo Drug Sensitivity Validation: BeatAML 2.0 (AUC: lower=sensitive!) & FPMTB (sDSS: higher=sensitive!)
    exvivo_rows = []
    # 1. BeatAML 2.0 ex vivo (AUC: negative Spearman rho = higher predicted sensitivity -> lower AUC -> MORE sensitive!)
    in_ssl = ad_beat_ex.obs["in_ssl_pretrain"].values.astype(int)
    for drug_col, drug_name in [
        ("exvivo_Azacytidine_AUC", "Azacytidine"),
        ("exvivo_Venetoclax_AUC", "Venetoclax"),
        ("exvivo_Cytarabine_AUC", "Cytarabine"),
    ]:
        y_auc = ad_beat_ex.obs[drug_col].values.astype(float)
        for subset_name, sub_mask in [("All_Paired", np.ones(len(y_auc), dtype=bool)), ("Outside_SSL_Strict", in_ssl == 0)]:
            m_ok = (~np.isnan(y_auc)) & sub_mask
            for m_name in ("MyeloHMA_Net_ZeroShot", "MyeloHMA_PathTransformer_ZeroShot", "Rank_ElasticNet_ZeroShot",
                           "HMA29_Published", "LSC17", "Inv_MECOM", "BCL2_minus_MCL1",
                           "Frozen_PathTransformer_LinearProbe", "Apoptosis_9G_Ridge",
                           "MyeloHMA_VenAdapter_Intrinsic", "MyeloHMA_VenAdapter_Full"):
                if m_name == "MyeloHMA_PathTransformer_ZeroShot":
                    sc_v = full_out["deep_probs"]["beat_ex"]
                else:
                    sc_v = ext_preds[m_name]["BeatAML2_ExVivo"]
                rho, p = spearmanr(sc_v[m_ok], y_auc[m_ok])
                exvivo_rows.append({
                    "Cohort": "BeatAML2_ExVivo", "Subset": subset_name, "Drug": drug_name,
                    "Metric_Direction": "AUC (neg rho = sensitive)", "n": int(m_ok.sum()),
                    "Model": m_name, "Spearman_rho": round(float(rho), 4), "p_value": float(f"{p:.3e}"),
                })

    # 2. FPMTB Zenodo 7274740 ex vivo (100% outside SSL! sDSS: POSITIVE Spearman rho = higher score -> higher sDSS -> MORE sensitive!)
    for drug_col, drug_name in [
        ("sdss_Azacitidine", "Azacitidine"),
        ("sdss_Decitabine", "Decitabine"),
        ("sdss_Venetoclax", "Venetoclax"),
        ("sdss_Cytarabine", "Cytarabine"),
        ("sdss_Lenalidomide", "Lenalidomide"),
    ]:
        y_sdss = ad_fpm_ex.obs[drug_col].values.astype(float)
        m_ok = ~np.isnan(y_sdss)
        for m_name in ("MyeloHMA_Net_ZeroShot", "MyeloHMA_PathTransformer_ZeroShot", "Rank_ElasticNet_ZeroShot",
                       "HMA29_Published", "LSC17", "Inv_MECOM", "BCL2_minus_MCL1",
                       "Frozen_PathTransformer_LinearProbe", "Apoptosis_9G_Ridge",
                       "MyeloHMA_VenAdapter_Intrinsic", "MyeloHMA_VenAdapter_Full"):
            if m_name == "MyeloHMA_PathTransformer_ZeroShot":
                sc_v = full_out["deep_probs"]["fpm_ex"]
            else:
                sc_v = ext_preds[m_name]["FPMTB_ExVivo"]
            rho, p = spearmanr(sc_v[m_ok], y_sdss[m_ok])
            exvivo_rows.append({
                "Cohort": "FPMTB_Zenodo7274740_ExVivo", "Subset": "100pct_Outside_SSL", "Drug": drug_name,
                "Metric_Direction": "sDSS (pos rho = sensitive)", "n": int(m_ok.sum()),
                "Model": m_name, "Spearman_rho": round(float(rho), 4), "p_value": float(f"{p:.3e}"),
            })

    df_exvivo = pd.DataFrame(exvivo_rows)
    print("\n--- Dual Independent Ex Vivo Validation (Key Venetoclax & HMA Drugs) ---")
    print(df_exvivo[
        df_exvivo["Model"].isin(["MyeloHMA_Net_ZeroShot", "MyeloHMA_PathTransformer_ZeroShot",
                                 "Frozen_PathTransformer_LinearProbe", "BCL2_minus_MCL1",
                                 "Inv_MECOM", "Apoptosis_9G_Ridge", "MyeloHMA_VenAdapter_Intrinsic", "MyeloHMA_VenAdapter_Full"]) &
        (df_exvivo["Subset"] != "Outside_SSL_Strict")
    ].pivot_table(index="Model", columns=["Cohort", "Drug"], values="Spearman_rho").to_string())

    return {
        "df_ven": df_ven,
        "df_delong_ven": pd.DataFrame(delong_ven),
        "df_exvivo": df_exvivo,
        "oof_preds_68": oof_preds,
        "oof_preds_59": oof_59,
        "ext_preds": ext_preds,
        "locked_thresh_ven": locked_thresh_ven,
        "few_shot": few_shot,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 2b/3 v2 Master Benchmark (Device: {device}) ===")

    ad_lab = ad.read_h5ad(PROC / "labeled_cohorts_v2.h5ad")
    ad_beat_ex = ad.read_h5ad(PROC / "beataml2_exvivo_v2.h5ad")
    ad_fpm_ex = ad.read_h5ad(PROC / "fpmtb_exvivo_v2.h5ad")
    ad_stab = ad.read_h5ad(PROC / "stability_specificity_v2.h5ad")

    tok_payload = json.loads((PROC / "pathway_tokens.json").read_text(encoding="utf-8"))
    pretrained_ckpt = torch.load(MODELS / "myelohma_pretrained.pt", map_location="cpu", weights_only=False)
    edge_g, edge_p = load_pathway_edges(tok_payload)
    n_pathways = len(tok_payload["token_names"])
    n_genes = ad_lab.n_vars
    hvg_idx = get_unsupervised_myeloid_hvgs(n_hvg=3000)

    ref_bm = np.load(PROC / "bm_deconv_reference.npz", allow_pickle=True)
    mixing_bank_t = torch.from_numpy(ref_bm["mixing_bank"].astype(np.float32)).to(device)
    valid_dcols = get_valid_deconv_cols(ad_lab)

    # Precompute arrays
    X_all = np.asarray(ad_lab.X, dtype=np.float32)
    Xlin_all = prepare_linear_cpm(ad_lab)
    D_all = np.asarray(ad_lab.obsm["deconv_features"][:, valid_dcols], dtype=np.float32)
    P_all = np.asarray(ad_lab.obsm["pathway_scores"], dtype=np.float32)

    X_bex = np.asarray(ad_beat_ex.X, dtype=np.float32)
    D_bex = np.asarray(ad_beat_ex.obsm["deconv_features"][:, valid_dcols], dtype=np.float32)
    P_bex = np.asarray(ad_beat_ex.obsm["pathway_scores"], dtype=np.float32)

    X_fex = np.asarray(ad_fpm_ex.X, dtype=np.float32)
    D_fex = np.asarray(ad_fpm_ex.obsm["deconv_features"][:, valid_dcols], dtype=np.float32)
    P_fex = np.asarray(ad_fpm_ex.obsm["pathway_scores"], dtype=np.float32)

    X_stab = np.asarray(ad_stab.X, dtype=np.float32)
    D_stab = np.asarray(ad_stab.obsm["deconv_features"][:, valid_dcols], dtype=np.float32)
    P_stab = np.asarray(ad_stab.obsm["pathway_scores"], dtype=np.float32)

    # Published signatures
    pub_lab = score_published_signatures(ad_lab)
    pub_beat_ex = score_published_signatures(ad_beat_ex)
    pub_fpm_ex = score_published_signatures(ad_fpm_ex)
    pub_stab = score_published_signatures(ad_stab)

    # Prediction master DataFrame for labeled_cohorts_v2 (n=386)
    pred_df = pd.DataFrame(index=ad_lab.obs.index)
    for col in ["cohort", "study", "institution", "disease_true", "cell_type", "is_cd34_sorted",
                "drug", "y_primary", "y_strict", "os_days", "os_event", "hma29_train_overlap",
                "deconv_HSPC_purity", "deconv_Mono_burden", "deconv_Lymphoid_TNK"]:
        if col in ad_lab.obs.columns:
            pred_df[col] = ad_lab.obs[col].values
    pred_df["HMA29_Published"] = pub_lab["HMA29_Published"]
    pred_df["LSC17"] = pub_lab["LSC17"]

    # =========================================================================
    # 1. TIER 1 HMA-MONOTHERAPY RNA-SEQ LOCO-CV (n=140 across 5 studies)
    # =========================================================================
    print("\n=== [1/5] Tier 1 HMA-Monotherapy RNA-seq LOCO-CV (n=140, 5 studies) ===")
    m_t1 = ad_lab.obs["study"].isin(TIER1_STUDIES).values & ad_lab.obs["y_primary"].notna().values
    idx_t1 = np.where(m_t1)[0]
    studies_all = ad_lab.obs["study"].values
    y_all = ad_lab.obs["y_primary"].values

    models_t1 = ["MyeloHMA_Net", "MyeloHMA_PathTransformer", "Rank_ElasticNet", "Pathway_Ridge", "Pathway_XGBoost", "Pathway_LightGBM"]
    loco_probs = {m: np.full(len(ad_lab), np.nan) for m in models_t1}
    loco_logits_deep = np.full(len(ad_lab), np.nan)
    loco_logits_fused = np.full(len(ad_lab), np.nan)
    loco_thresh = {m: {} for m in models_t1}

    for st in TIER1_STUDIES:
        te_idx = np.where(m_t1 & (studies_all == st))[0]
        tr_idx = np.where(m_t1 & (studies_all != st))[0]
        print(f"  LOCO held-out: {st:10s} (n_te={len(te_idx):2d}, n_tr={len(tr_idx):3d})...")
        out = fit_predict_myelohma_hybrid(
            X_all[tr_idx], Xlin_all[tr_idx], D_all[tr_idx], y_all[tr_idx].astype(int), studies_all[tr_idx],
            {"te": X_all[te_idx]}, {"te": D_all[te_idx]},
            pretrained_ckpt, edge_g, edge_p, n_pathways, n_genes, hvg_idx,
            mixing_bank_t, device, n_splits=5, seed=42, epochs=75,
        )
        loco_probs["MyeloHMA_Net"][te_idx] = out["fused_probs"]["te"]
        loco_probs["MyeloHMA_PathTransformer"][te_idx] = out["deep_probs"]["te"]
        loco_logits_deep[te_idx] = out["deep_logits"]["te"]
        loco_logits_fused[te_idx] = out["fused_logits"]["te"]
        loco_thresh["MyeloHMA_Net"][st] = out["fused_thresh"]
        loco_thresh["MyeloHMA_PathTransformer"][st] = out["deep_thresh"]

        b_pr, b_th = fit_predict_baselines(
            X_all[tr_idx], P_all[tr_idx], y_all[tr_idx].astype(int), studies_all[tr_idx],
            {"te": X_all[te_idx]}, {"te": P_all[te_idx]}, hvg_idx, seed=42,
        )
        for bm in ("Rank_ElasticNet", "Pathway_Ridge", "Pathway_XGBoost", "Pathway_LightGBM"):
            loco_probs[bm][te_idx] = b_pr[bm]["te"]
            loco_thresh[bm][st] = b_th[bm]

    # =========================================================================
    # 2. LEAVE-ONE-INSTITUTION-OUT (LOIO-CV, n=140, 3 institution groups)
    # =========================================================================
    print("\n=== [2/5] Tier 1 Leave-One-Institution-Out (LOIO-CV, n=140) ===")
    loio_probs = {m: np.full(len(ad_lab), np.nan) for m in ("MyeloHMA_Net", "MyeloHMA_PathTransformer", "Rank_ElasticNet")}
    for inst_name, st_list in LOIO_GROUPS.items():
        te_idx = np.where(m_t1 & np.isin(studies_all, st_list))[0]
        tr_idx = np.where(m_t1 & (~np.isin(studies_all, st_list)))[0]
        print(f"  LOIO held-out: {inst_name:16s} ({st_list}, n_te={len(te_idx)}, n_tr={len(tr_idx)})...")
        out = fit_predict_myelohma_hybrid(
            X_all[tr_idx], Xlin_all[tr_idx], D_all[tr_idx], y_all[tr_idx].astype(int), studies_all[tr_idx],
            {"te": X_all[te_idx]}, {"te": D_all[te_idx]},
            pretrained_ckpt, edge_g, edge_p, n_pathways, n_genes, hvg_idx,
            mixing_bank_t, device, n_splits=5, seed=42, epochs=75,
        )
        loio_probs["MyeloHMA_Net"][te_idx] = out["fused_probs"]["te"]
        loio_probs["MyeloHMA_PathTransformer"][te_idx] = out["deep_probs"]["te"]
        b_pr, _ = fit_predict_baselines(
            X_all[tr_idx], P_all[tr_idx], y_all[tr_idx].astype(int), studies_all[tr_idx],
            {"te": X_all[te_idx]}, {"te": P_all[te_idx]}, hvg_idx, seed=42,
        )
        loio_probs["Rank_ElasticNet"][te_idx] = b_pr["Rank_ElasticNet"]["te"]

    # =========================================================================
    # 3. LOCKED PRODUCTION MODELS:
    #    (A) Full Tier 1 (n=140, 5 studies) -> models/myelohma_v2_locked.pt
    #    (B) Strict Pure-CD34+-Only Sensitivity (n=126, EXCLUDING BMMNC GSE61162!)
    # =========================================================================
    print("\n=== [3/5] Training Locked Full Tier 1 (n=140) & Strict Pure-CD34+-Only (n=126) ===")
    X_te_all = {"all_lab": X_all, "beat_ex": X_bex, "fpm_ex": X_fex, "stab": X_stab}
    D_te_all = {"all_lab": D_all, "beat_ex": D_bex, "fpm_ex": D_fex, "stab": D_stab}
    P_te_all = {"all_lab": P_all, "beat_ex": P_bex, "fpm_ex": P_fex, "stab": P_stab}

    full_out = fit_predict_myelohma_hybrid(
        X_all[idx_t1], Xlin_all[idx_t1], D_all[idx_t1], y_all[idx_t1].astype(int), studies_all[idx_t1],
        X_te_all, D_te_all,
        pretrained_ckpt, edge_g, edge_p, n_pathways, n_genes, hvg_idx,
        mixing_bank_t, device, n_splits=5, seed=42, epochs=75, return_artifacts=True,
    )
    base_full_probs, base_full_thresh = fit_predict_baselines(
        X_all[idx_t1], P_all[idx_t1], y_all[idx_t1].astype(int), studies_all[idx_t1],
        X_te_all, P_te_all, hvg_idx, seed=42,
    )

    # Save locked v2 checkpoint
    torch.save({
        "version": "v2_clean_zero_leakage_n140",
        "member_states": full_out["member_states"],
        "wide_res": full_out["wide_res"],
        "deep_thresh": full_out["deep_thresh"],
        "fused_thresh": full_out["fused_thresh"],
        "cal_deep": full_out["cal_deep"],
        "cal_fused": full_out["cal_fused"],
        "fusion_norm": full_out["fusion_norm"],
        "d_mean": full_out["d_mean"],
        "d_std": full_out["d_std"],
        "valid_dcols": valid_dcols,
        "hvg_idx": hvg_idx,
    }, MODELS / "myelohma_v2_locked.pt")
    print(f"  Saved locked v2 checkpoint -> {MODELS / 'myelohma_v2_locked.pt'}")

    # Strict Pure-CD34+-Only Sensitivity Training (n=126, excluding BMMNC GSE61162!)
    m_cd34_only = m_t1 & (ad_lab.obs["is_cd34_sorted"].values == 1)
    idx_cd34 = np.where(m_cd34_only)[0]
    print(f"  Strict Pure-CD34+-Only training set: n={len(idx_cd34)} (studies={sorted(np.unique(studies_all[idx_cd34]))})")
    cd34_out = fit_predict_myelohma_hybrid(
        X_all[idx_cd34], Xlin_all[idx_cd34], D_all[idx_cd34], y_all[idx_cd34].astype(int), studies_all[idx_cd34],
        X_te_all, D_te_all,
        pretrained_ckpt, edge_g, edge_p, n_pathways, n_genes, hvg_idx,
        mixing_bank_t, device, n_splits=5, seed=42, epochs=75,
    )
    base_cd34_probs, base_cd34_thresh = fit_predict_baselines(
        X_all[idx_cd34], P_all[idx_cd34], y_all[idx_cd34].astype(int), studies_all[idx_cd34],
        X_te_all, P_te_all, hvg_idx, seed=42,
    )

    # Assemble master prediction table (for Tier 1 use LOCO OOF; for external cohorts use locked full Tier 1!)
    for m in models_t1:
        arr = full_out["fused_probs"]["all_lab"].copy() if m == "MyeloHMA_Net" else (
            full_out["deep_probs"]["all_lab"].copy() if m == "MyeloHMA_PathTransformer" else base_full_probs[m]["all_lab"].copy()
        )
        arr[idx_t1] = loco_probs[m][idx_t1]
        pred_df[m] = arr

    for m in ("MyeloHMA_Net", "MyeloHMA_PathTransformer", "Rank_ElasticNet"):
        pred_df[f"{m}_LOIO"] = loio_probs[m]
    pred_df["MyeloHMA_Net_CD34Only"] = cd34_out["fused_probs"]["all_lab"]
    pred_df["MyeloHMA_PathTransformer_CD34Only"] = cd34_out["deep_probs"]["all_lab"]
    pred_df["Rank_ElasticNet_CD34Only"] = base_cd34_probs["Rank_ElasticNet"]["all_lab"]
    pred_df["MyeloHMA_Net_logit"] = full_out["fused_logits"]["all_lab"]
    pred_df["MyeloHMA_PathTransformer_logit"] = full_out["deep_logits"]["all_lab"]
    pred_df.loc[pred_df.index[idx_t1], "MyeloHMA_Net_logit"] = loco_logits_fused[idx_t1]
    pred_df.loc[pred_df.index[idx_t1], "MyeloHMA_PathTransformer_logit"] = loco_logits_deep[idx_t1]

    # Save 48-d frozen latent embeddings for downstream Phase 4 nested CV & attribution
    np.savez_compressed(
        RESULTS / "v2_frozen_latents_and_logits.npz",
        obs_names=np.array(ad_lab.obs_names),
        z_lab=full_out["te_z"]["all_lab"].astype(np.float32),
        logit_fused_lab=full_out["fused_logits"]["all_lab"].astype(np.float32),
        logit_deep_lab=full_out["deep_logits"]["all_lab"].astype(np.float32),
        z_beat_ex=full_out["te_z"]["beat_ex"].astype(np.float32),
        z_fpm_ex=full_out["te_z"]["fpm_ex"].astype(np.float32),
    )

    # =========================================================================
    # 4. TIER 4B HEAD-TO-HEAD & EXTERNAL VEN-HMA + DUAL EX VIVO VALIDATION
    # =========================================================================
    t4b = run_tier4b_head_to_head_and_external(
        ad_lab, ad_beat_ex, ad_fpm_ex, full_out, base_full_probs,
        pub_lab, pub_beat_ex, pub_fpm_ex, device,
    )
    # Add VenAdapter predictions into pred_df
    m_zen = (ad_lab.obs["cohort"].values == "Zenodo_VenHMA")
    for m_col in ("MyeloHMA_VenAdapter_Full", "MyeloHMA_VenAdapter_Intrinsic",
                  "Apoptosis_9G_Ridge", "Apoptosis_14F_Ridge", "Frozen_PathTransformer_LinearProbe",
                  "Inv_MECOM", "BCL2_minus_MCL1"):
        arr = np.full(len(ad_lab), np.nan)
        arr[m_zen] = t4b["oof_preds_68"][m_col]
        for k_ext in ("GSE270621_VenDEC", "BeatAML2_VenHMA_Frontline", "GSE155431"):
            mk = (ad_lab.obs["cohort"].values == k_ext)
            arr[mk] = t4b["ext_preds"][m_col][k_ext]
        pred_df[m_col] = arr

    # =========================================================================
    # 5. COMPILE ALL BENCHMARK METRICS, CD34+ TRANSFER, SURVIVAL & STABILITY
    # =========================================================================
    print("\n=== [5/5] Compiling Master v2 Metrics, Pure-CD34+ Transfer, Survival & Stability ===")
    all_models = ["MyeloHMA_Net", "MyeloHMA_PathTransformer", "Rank_ElasticNet",
                  "Pathway_Ridge", "Pathway_XGBoost", "Pathway_LightGBM", "LSC17", "HMA29_Published"]
    metric_rows = []

    # Tier 1 per-study + Macro-5 + Pooled Micro (n=140)
    for m in all_models:
        per_st_aucs = []
        for st in TIER1_STUDIES:
            msk = m_t1 & (studies_all == st)
            th = loco_thresh[m][st] if m in loco_thresh else (0.5338 if m == "HMA29_Published" else 0.5)
            res = eval_with_centering(y_all[msk].astype(int), pred_df.loc[msk, m].values, locked_thresh=th)
            per_st_aucs.append(res["AUROC"])
            metric_rows.append({"Tier": "Tier1_LOCO", "Cohort": st, "Model": m, **res})
        # Macro-5 summary row
        metric_rows.append({
            "Tier": "Tier1_LOCO_Summary", "Cohort": "Macro5_EqualStudy", "Model": m,
            "n": 140, "n_pos": int(y_all[m_t1].sum()), "n_neg": int((y_all[m_t1] == 0).sum()),
            "AUROC": round(float(np.mean(per_st_aucs)), 4),
        })
        # Pooled Micro-AUROC (n=140 equal weight per patient!)
        th_med = float(np.median(list(loco_thresh[m].values()))) if m in loco_thresh else (0.5338 if m == "HMA29_Published" else 0.5)
        res_micro = eval_with_centering(y_all[m_t1].astype(int), pred_df.loc[m_t1, m].values, locked_thresh=th_med)
        metric_rows.append({"Tier": "Tier1_LOCO_Summary", "Cohort": "PooledMicro_n140", "Model": m, **res_micro})

    # LOIO-CV summary
    for m in ("MyeloHMA_Net", "MyeloHMA_PathTransformer", "Rank_ElasticNet"):
        for inst_name, st_list in LOIO_GROUPS.items():
            msk = m_t1 & np.isin(studies_all, st_list)
            res = eval_with_centering(y_all[msk].astype(int), pred_df.loc[msk, f"{m}_LOIO"].values, locked_thresh=0.5)
            metric_rows.append({"Tier": "Tier1_LOIO", "Cohort": inst_name, "Model": m, **res})

    # Tier 2 Microarray Zero-Shot (GSE77750 n=32 primary & n=22 strict)
    m_t2 = (ad_lab.obs["cohort"].values == "GSE77750")
    m_t2_s = m_t2 & ad_lab.obs["y_strict"].notna().values
    for m in all_models:
        th = full_out["fused_thresh"] if m == "MyeloHMA_Net" else (
            full_out["deep_thresh"] if m == "MyeloHMA_PathTransformer" else (
                base_full_thresh[m] if m in base_full_thresh else (0.5338 if m == "HMA29_Published" else 0.5)
            )
        )
        res32 = eval_with_centering(y_all[m_t2].astype(int), pred_df.loc[m_t2, m].values, locked_thresh=th)
        res22 = eval_with_centering(ad_lab.obs.loc[m_t2_s, "y_strict"].values.astype(int), pred_df.loc[m_t2_s, m].values, locked_thresh=th)
        metric_rows.append({"Tier": "Tier2_Microarray", "Cohort": "GSE77750_n32", "Model": m, **res32})
        metric_rows.append({"Tier": "Tier2_Microarray", "Cohort": "GSE77750_Strict_n22", "Model": m, **res22})

    # Pure-CD34+-Only Sensitivity Transfer (trained strictly on n=126 sorted CD34+ -> zero-shot BMMNC GSE61162, GSE77750, ex vivo HMA!)
    cd34_transfer_rows = []
    m_61 = (ad_lab.obs["cohort"].values == "GSE61162")
    for m, p_lab_arr, p_bex_arr, p_fex_arr, th in [
        ("MyeloHMA_Net_CD34Only", cd34_out["fused_probs"]["all_lab"], cd34_out["fused_probs"]["beat_ex"], cd34_out["fused_probs"]["fpm_ex"], cd34_out["fused_thresh"]),
        ("MyeloHMA_PathTransformer_CD34Only", cd34_out["deep_probs"]["all_lab"], cd34_out["deep_probs"]["beat_ex"], cd34_out["deep_probs"]["fpm_ex"], cd34_out["deep_thresh"]),
        ("Rank_ElasticNet_CD34Only", base_cd34_probs["Rank_ElasticNet"]["all_lab"], base_cd34_probs["Rank_ElasticNet"]["beat_ex"], base_cd34_probs["Rank_ElasticNet"]["fpm_ex"], base_cd34_thresh["Rank_ElasticNet"]),
    ]:
        r61 = eval_with_centering(y_all[m_61].astype(int), p_lab_arr[m_61], locked_thresh=th)
        r32 = eval_with_centering(y_all[m_t2].astype(int), p_lab_arr[m_t2], locked_thresh=th)
        r22 = eval_with_centering(ad_lab.obs.loc[m_t2_s, "y_strict"].values.astype(int), p_lab_arr[m_t2_s], locked_thresh=th)
        # BeatAML2 ex vivo Azacytidine (all & outside-SSL) & FPMTB ex vivo Azacitidine/Decitabine
        y_b_aza = ad_beat_ex.obs["exvivo_Azacytidine_AUC"].values.astype(float)
        mb_ok = ~np.isnan(y_b_aza)
        mb_no_ssl = mb_ok & (ad_beat_ex.obs["in_ssl_pretrain"].values == 0)
        rho_b_all, p_b_all = spearmanr(p_bex_arr[mb_ok], y_b_aza[mb_ok])
        rho_b_out, p_b_out = spearmanr(p_bex_arr[mb_no_ssl], y_b_aza[mb_no_ssl])
        rho_f_aza, p_f_aza = spearmanr(p_fex_arr, ad_fpm_ex.obs["sdss_Azacitidine"].values)
        rho_f_dec, p_f_dec = spearmanr(p_fex_arr, ad_fpm_ex.obs["sdss_Decitabine"].values)
        rho_f_ara, p_f_ara = spearmanr(p_fex_arr, ad_fpm_ex.obs["sdss_Cytarabine"].values)
        cd34_transfer_rows.append({
            "Model": m,
            "GSE61162_BMMNC_n14_AUROC": r61["AUROC"], "GSE61162_CI": f"[{r61['AUROC_CI_lo']:.3f}, {r61['AUROC_CI_hi']:.3f}]",
            "GSE77750_n32_AUROC": r32["AUROC"], "GSE77750_Strict22_AUROC": r22["AUROC"],
            "BeatAML2_ExVivo_AZA_rho_n151": round(float(rho_b_all), 4), "BeatAML2_ExVivo_AZA_p": round(float(p_b_all), 4),
            "BeatAML2_ExVivo_AZA_OutSSL_rho_n61": round(float(rho_b_out), 4), "BeatAML2_ExVivo_AZA_OutSSL_p": round(float(p_b_out), 4),
            "FPMTB_ExVivo_AZA_rho_n106": round(float(rho_f_aza), 4), "FPMTB_ExVivo_AZA_p": round(float(p_f_aza), 4),
            "FPMTB_ExVivo_DEC_rho_n106": round(float(rho_f_dec), 4), "FPMTB_ExVivo_DEC_p": round(float(p_f_dec), 4),
            "FPMTB_ExVivo_AraC_negctrl_rho": round(float(rho_f_ara), 4),
        })
    df_cd34_transfer = pd.DataFrame(cd34_transfer_rows)

    # Survival Table (Proper KM Medians + 95% CI!) across:
    #   - BeatAML2_HMA_OS_Exploratory (n=95 all & n=90 excl. 5 HMA-29 overlaps!)
    #   - TCGA_LAML_HMA (n=13)
    #   - Zenodo_VenHMA treated n=68 (broad) & n=59 (strict excl. 9 MLFS) — unified cohort!
    surv_rows = []
    m_bos = (ad_lab.obs["cohort"].values == "BeatAML2_HMA_OS_Exploratory") & ad_lab.obs["os_days"].notna().values
    m_bos90 = m_bos & (ad_lab.obs["hma29_train_overlap"].values == 0)
    m_tcga = (ad_lab.obs["cohort"].values == "TCGA_LAML_HMA") & ad_lab.obs["os_days"].notna().values

    for coh_name, msk in [
        ("BeatAML2_HMA_OS_Exploratory_n95", m_bos),
        ("BeatAML2_HMA_OS_NoHMA29Overlap_n90", m_bos90),
        ("TCGA_LAML_HMA_n13", m_tcga),
    ]:
        t = ad_lab.obs.loc[msk, "os_days"].values.astype(float)
        e = ad_lab.obs.loc[msk, "os_event"].values.astype(float)
        for m in ("MyeloHMA_Net", "MyeloHMA_PathTransformer", "Rank_ElasticNet", "LSC17", "HMA29_Published"):
            th = full_out["fused_thresh"] if m == "MyeloHMA_Net" else (0.717 if m == "HMA29_Published" else 0.5)
            sv = evaluate_survival(t, e, pred_df.loc[msk, m].values, cutoff=th)
            surv_rows.append({"Cohort": coh_name, "Model": m, **sv})

    # Zenodo n=68 & n=59 unified survival (all key models!)
    m_zen_s59 = m_zen & ad_lab.obs["y_strict"].notna().values
    for coh_name, msk, oof_map in [
        ("Zenodo_VenHMA_Treated_n68", m_zen, t4b["oof_preds_68"]),
        ("Zenodo_VenHMA_Strict_NoMLFS_n59", m_zen_s59, t4b["oof_preds_59"]),
    ]:
        t = ad_lab.obs.loc[msk, "os_days"].values.astype(float)
        e = ad_lab.obs.loc[msk, "os_event"].values.astype(float)
        for m in ("MyeloHMA_Net_ZeroShot", "Rank_ElasticNet_ZeroShot", "HMA29_Published", "LSC17",
                  "Inv_MECOM", "BCL2_minus_MCL1", "Frozen_PathTransformer_LinearProbe",
                  "Apoptosis_9G_Ridge", "Apoptosis_14F_Ridge",
                  "MyeloHMA_VenAdapter_Intrinsic", "MyeloHMA_VenAdapter_Full"):
            sv = evaluate_survival(t, e, oof_map[m], cutoff=t4b["locked_thresh_ven"][m])
            surv_rows.append({"Cohort": coh_name, "Model": m, **sv})

    # Stability & Negative Control (stability_specificity_v2.h5ad)
    p_stab_net = full_out["fused_probs"]["stab"]
    p_stab_pt = full_out["deep_probs"]["stab"]
    stab_res = {}
    m_len = (ad_stab.obs["cohort"].values == "GSE102976_Lenalidomide") & ad_stab.obs["y_primary"].notna().values
    if m_len.sum() >= 10:
        y_len = ad_stab.obs.loc[m_len, "y_primary"].values.astype(int)
        stab_res["GSE102976_Lenalidomide_NegCtrl"] = {
            "n": int(m_len.sum()),
            "MyeloHMA_Net": eval_with_centering(y_len, p_stab_net[m_len], locked_thresh=full_out["fused_thresh"]),
            "MyeloHMA_PathTransformer": eval_with_centering(y_len, p_stab_pt[m_len], locked_thresh=full_out["deep_thresh"]),
            "HMA29_Published": eval_with_centering(y_len, pub_stab["HMA29_Published"][m_len], locked_thresh=0.5338),
        }
    for coh in sorted(ad_stab.obs["cohort"].unique()):
        if "Lenalidomide" in str(coh):
            continue
        mc = (ad_stab.obs["cohort"].values == coh)
        tp = ad_stab.obs.loc[mc, "timepoint"].astype(str).values if "timepoint" in ad_stab.obs.columns else np.array([""] * mc.sum())
        pre_m = mc & np.array([t.lower().startswith(("pre", "day0", "d0", "base", "c1d1")) for t in ad_stab.obs["timepoint"].astype(str).values]) if "timepoint" in ad_stab.obs.columns else np.zeros(len(ad_stab), dtype=bool)
        post_m = mc & (~pre_m)
        if pre_m.sum() >= 3 and post_m.sum() >= 3:
            u_stat, u_p = mannwhitneyu(p_stab_net[pre_m], p_stab_net[post_m], alternative="two-sided")
            stab_res[coh] = {
                "n_pre": int(pre_m.sum()), "n_post": int(post_m.sum()),
                "mean_pre": round(float(p_stab_net[pre_m].mean()), 4),
                "mean_post": round(float(p_stab_net[post_m].mean()), 4),
                "delta": round(float(p_stab_net[post_m].mean() - p_stab_net[pre_m].mean()), 4),
                "mwu_p": round(float(u_p), 5),
            }

    # Save ALL v2 outputs cleanly
    df_metrics = pd.DataFrame(metric_rows)
    df_surv = pd.DataFrame(surv_rows)
    df_metrics.to_csv(RESULTS / "v2_master_metrics.csv", index=False)
    df_surv.to_csv(RESULTS / "v2_master_survival.csv", index=False)
    pred_df.to_csv(RESULTS / "v2_master_predictions.csv")
    df_cd34_transfer.to_csv(RESULTS / "v2_cd34_only_transfer.csv", index=False)
    t4b["df_ven"].to_csv(RESULTS / "v2_tier4b_ven_head_to_head.csv", index=False)
    t4b["df_delong_ven"].to_csv(RESULTS / "v2_tier4b_ven_delong.csv", index=False)
    t4b["df_exvivo"].to_csv(RESULTS / "v2_dual_exvivo_validation.csv", index=False)
    (RESULTS / "v2_stability_and_fewshot.json").write_text(json.dumps({
        "stability_specificity": stab_res,
        "few_shot_zenodo68": t4b["few_shot"],
        "locked_thresholds_tier1": {
            "MyeloHMA_Net": round(float(full_out["fused_thresh"]), 4),
            "MyeloHMA_PathTransformer": round(float(full_out["deep_thresh"]), 4),
            **{k: round(float(v), 4) for k, v in base_full_thresh.items()},
        },
        "locked_thresholds_ven68": {k: round(float(v), 4) for k, v in t4b["locked_thresh_ven"].items()},
    }, indent=2))

    # Print key summaries
    print("\n================ MASTER v2 RESULTS SUMMARY ================")
    print("\n[1] Tier 1 LOCO-CV (n=140): Macro-5 vs Pooled Micro vs Tier 2 Microarray:")
    piv = df_metrics[df_metrics["Cohort"].isin([
        "GSE281562", "GSE274999", "GSE76203", "GSE272173", "GSE61162",
        "Macro5_EqualStudy", "PooledMicro_n140", "GSE77750_n32", "GSE77750_Strict_n22"
    ])].pivot_table(index="Model", columns="Cohort", values="AUROC")
    cols_ord = ["GSE281562", "GSE274999", "GSE76203", "GSE272173", "GSE61162",
                "Macro5_EqualStudy", "PooledMicro_n140", "GSE77750_n32", "GSE77750_Strict_n22"]
    print(piv[[c for c in cols_ord if c in piv.columns]].to_string())

    print("\n[2] Strict Pure-CD34+-Only (n=126) Zero-Shot Transfer to BMMNC & Ex Vivo:")
    print(df_cd34_transfer.to_string(index=False))

    print("\n[3] Tier 4B Paired DeLong Comparisons (VenAdapter_Full & Intrinsic vs Baselines):")
    print(t4b["df_delong_ven"].to_string(index=False))

    print("\n[4] Corrected Kaplan-Meier Survival Summary:")
    print(df_surv[[
        "Cohort", "Model", "n", "events", "c_index", "cox_HR_per_SD", "cox_p",
        "km_med_OS_high_months", "km_med_OS_low_months", "logrank_p_median"
    ]].to_string(index=False))

    print(f"\nALL Phase 2b/3 v2 tasks completed in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
