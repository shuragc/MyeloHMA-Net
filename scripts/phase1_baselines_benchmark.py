#!/usr/bin/env python3
"""
Step 3 (Phase 1): Strict Zero-Leakage Baseline Benchmark Suite across ALL 4 Validation Tiers.

Evaluates 6 strong, leak-free baselines under identical LOCO-CV, Leave-One-Institution-Out (LOIO),
and Zero-Shot External Transfer (Tier 2 Array, Tier 3/4A AML HMA Monotherapy + OS,
Tier 4B AML HMA+Venetoclax + OS + Ex vivo Venetoclax/Cytarabine, Negative Control GSE102976):
  1. HMA29_exact          : Published 29-gene signature (Guo et al., Ann Hematol 2026)
  2. LSC17_exact          : Published 17-gene stemness score (Ng et al., Nature 2016)
  3. Rank_ElasticNet      : Single-sample Rank-Quantile HVGs + L2/ElasticNet Logistic Regression
  4. Pathway_Ridge        : Single-sample Pathway Tokens + Two-Tier Deconv + L2 Logistic Regression
  5. Pathway_XGBoost      : Single-sample Pathway Tokens + Two-Tier Deconv + regularized XGBoost
  6. Pathway_LightGBM     : Single-sample Pathway Tokens + Two-Tier Deconv + regularized LightGBM
  (Optional 7. Pathway_TabPFN if weights accessible without auth)

Saves:
  - results/phase1_baselines_metrics.csv
  - results/phase1_baselines_predictions.parquet
  - results/phase1_baselines_survival.csv
"""

import json
import warnings
from pathlib import Path

import anndata as ad
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from eval_utils import (
    LOIO_GROUPS,
    TIER1_STUDIES,
    evaluate_binary,
    evaluate_survival,
    find_youden_threshold,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
NONSEQ = ROOT / "data" / "non_sequencing"
RESULTS = ROOT / "results"


def compute_hma29_raw_score(adata: ad.AnnData, use_log2_norm: bool = True) -> np.ndarray:
    w_dict = json.loads((NONSEQ / "pathway_priors/HMA29_Guo2026_weights.json").read_text())["weights"]
    genes = list(adata.var_names)
    g2i = {g: i for i, g in enumerate(genes)}
    mat = adata.layers["log2_norm"] if use_log2_norm else np.log2(np.clip(adata.layers["raw_expr"], 0, None) + 1.0)
    sc = np.zeros(adata.n_obs, dtype=np.float64)
    for g, w in w_dict.items():
        if g in g2i:
            sc += mat[:, g2i[g]] * float(w)
    return sc


def compute_lsc17_raw_score(adata: ad.AnnData) -> np.ndarray:
    raw = json.loads((NONSEQ / "pathway_priors/LSC17_Ng2016_weights.json").read_text())
    weights = raw["weights"]
    aliases = raw.get("aliases", {})
    g2i = {g: i for i, g in enumerate(adata.var_names)}
    mat = adata.X  # rank-quantile so cross-platform comparable
    sc = np.zeros(adata.n_obs, dtype=np.float64)
    for g, w in weights.items():
        cg = g if g in g2i else aliases.get(g, g)
        if cg in g2i:
            sc += mat[:, g2i[cg]] * float(w)
    # Negate so higher score = lower stemness = higher expected HMA sensitivity (direction calibrated in train)
    return -sc


def get_pathway_deconv_matrix(adata: ad.AnnData) -> np.ndarray:
    return np.hstack([adata.obsm["pathway_scores"], adata.obsm["deconv_features"]]).astype(np.float32)


def fit_predict_rank_enet(X_tr, y_tr, X_te, seed=42):
    # Strictly select top 2,000 high-variance genes inside training set only (zero leakage!)
    stds = X_tr.std(axis=0)
    top_idx = np.argsort(stds)[::-1][:2000]
    Xtr = X_tr[:, top_idx]
    Xte = X_te[:, top_idx]
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xte = scaler.transform(Xte)

    # Inner 5-fold CV for C selection
    best_c, best_auc = 0.05, -1.0
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for c in (0.005, 0.02, 0.05, 0.2, 1.0):
        oof = np.zeros(len(y_tr))
        for ti, vi in skf.split(Xtr, y_tr):
            clf = LogisticRegression(C=c, penalty="l2", class_weight="balanced", max_iter=1000, random_state=seed)
            clf.fit(Xtr[ti], y_tr[ti])
            oof[vi] = clf.predict_proba(Xtr[vi])[:, 1]
        auc = evaluate_binary(y_tr, oof, n_boot=10)["AUROC"]
        if auc > best_auc:
            best_auc, best_c = auc, c

    # Train final model + lock threshold via inner OOF Youden
    oof_best = np.zeros(len(y_tr))
    for ti, vi in skf.split(Xtr, y_tr):
        clf = LogisticRegression(C=best_c, penalty="l2", class_weight="balanced", max_iter=1000, random_state=seed)
        clf.fit(Xtr[ti], y_tr[ti])
        oof_best[vi] = clf.predict_proba(Xtr[vi])[:, 1]
    thresh = find_youden_threshold(y_tr, oof_best)

    clf = LogisticRegression(C=best_c, penalty="l2", class_weight="balanced", max_iter=1000, random_state=seed)
    clf.fit(Xtr, y_tr)
    return clf.predict_proba(Xte)[:, 1], thresh


def fit_predict_pathway_ridge(X_tr, y_tr, X_te, seed=42):
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_tr)
    Xte = scaler.transform(X_te)

    best_c, best_auc = 0.05, -1.0
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for c in (0.003, 0.01, 0.03, 0.1, 0.5, 2.0):
        oof = np.zeros(len(y_tr))
        for ti, vi in skf.split(Xtr, y_tr):
            clf = LogisticRegression(C=c, penalty="l2", class_weight="balanced", max_iter=1000, random_state=seed)
            clf.fit(Xtr[ti], y_tr[ti])
            oof[vi] = clf.predict_proba(Xtr[vi])[:, 1]
        auc = evaluate_binary(y_tr, oof, n_boot=10)["AUROC"]
        if auc > best_auc:
            best_auc, best_c = auc, c

    oof_best = np.zeros(len(y_tr))
    for ti, vi in skf.split(Xtr, y_tr):
        clf = LogisticRegression(C=best_c, penalty="l2", class_weight="balanced", max_iter=1000, random_state=seed)
        clf.fit(Xtr[ti], y_tr[ti])
        oof_best[vi] = clf.predict_proba(Xtr[vi])[:, 1]
    thresh = find_youden_threshold(y_tr, oof_best)

    clf = LogisticRegression(C=best_c, penalty="l2", class_weight="balanced", max_iter=1000, random_state=seed)
    clf.fit(Xtr, y_tr)
    return clf.predict_proba(Xte)[:, 1], thresh


def fit_predict_pathway_xgb(X_tr, y_tr, X_te, seed=42):
    pos_w = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y_tr))
    preds = []
    for k, (ti, vi) in enumerate(skf.split(X_tr, y_tr)):
        model = xgb.XGBClassifier(
            n_estimators=120,
            max_depth=2,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.4,
            reg_alpha=1.0,
            reg_lambda=8.0,
            min_child_weight=3,
            scale_pos_weight=pos_w,
            eval_metric="logloss",
            random_state=seed + k,
            n_jobs=8,
        )
        model.fit(X_tr[ti], y_tr[ti])
        oof[vi] = model.predict_proba(X_tr[vi])[:, 1]
        preds.append(model.predict_proba(X_te)[:, 1])
    thresh = find_youden_threshold(y_tr, oof)
    return np.mean(preds, axis=0), thresh


def fit_predict_pathway_lgb(X_tr, y_tr, X_te, seed=42):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y_tr))
    preds = []
    for k, (ti, vi) in enumerate(skf.split(X_tr, y_tr)):
        model = lgb.LGBMClassifier(
            n_estimators=120,
            max_depth=2,
            num_leaves=4,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.4,
            reg_alpha=1.0,
            reg_lambda=8.0,
            min_child_samples=8,
            class_weight="balanced",
            random_state=seed + k,
            verbose=-1,
            n_jobs=8,
        )
        model.fit(X_tr[ti], y_tr[ti])
        oof[vi] = model.predict_proba(X_tr[vi])[:, 1]
        preds.append(model.predict_proba(X_te)[:, 1])
    thresh = find_youden_threshold(y_tr, oof)
    return np.mean(preds, axis=0), thresh


def try_fit_predict_tabpfn(X_tr, y_tr, X_te, seed=42):
    from tabpfn import TabPFNClassifier
    # Select top 80 pathway/deconv features by univariate Mann-Whitney inside training fold only
    scores = []
    for j in range(X_tr.shape[1]):
        x1 = X_tr[y_tr == 1, j]
        x0 = X_tr[y_tr == 0, j]
        d = abs(x1.mean() - x0.mean()) / (np.sqrt(x1.var() + x0.var()) + 1e-6)
        scores.append(d)
    top_idx = np.argsort(scores)[::-1][:80]
    clf = TabPFNClassifier(device="cuda", random_state=seed)
    clf.fit(X_tr[:, top_idx], y_tr)
    prob = clf.predict_proba(X_te[:, top_idx])[:, 1]
    return prob, 0.5


def run_all_baselines():
    print("=== Step 3 (Phase 1): Running Strict Zero-Leakage Baseline Benchmark Suite ===")
    ad_lab = ad.read_h5ad(PROC / "labeled_cohorts.h5ad")
    ad_ex = ad.read_h5ad(PROC / "beataml2_exvivo.h5ad")
    ad_stab = ad.read_h5ad(PROC / "stability_specificity.h5ad")

    t1_mask = ad_lab.obs["tier"] == "Tier1_MDS_RNAseq"
    t1_idx = np.where(t1_mask)[0]
    ext_idx = np.where(~t1_mask)[0]

    X_rank_all = ad_lab.X
    X_path_all = get_pathway_deconv_matrix(ad_lab)
    y_all = ad_lab.obs["y_primary"].values
    studies_all = ad_lab.obs["study"].astype(str).values

    # Pre-compute fixed signature baselines (zero training!)
    hma29_cpm = compute_hma29_raw_score(ad_lab, use_log2_norm=True)
    hma29_raw = compute_hma29_raw_score(ad_lab, use_log2_norm=False)
    lsc17_sc = compute_lsc17_raw_score(ad_lab)

    # Check if TabPFN works (offline/cached or HF download)
    use_tabpfn = False
    try:
        print("  Testing TabPFN v2 availability on CUDA...")
        _p, _ = try_fit_predict_tabpfn(X_path_all[t1_idx[:40]], y_all[t1_idx[:40]].astype(int), X_path_all[t1_idx[40:50]])
        use_tabpfn = np.all(np.isfinite(_p))
        print("  TabPFN v2 AVAILABLE on CUDA!")
    except Exception as e:
        print(f"  TabPFN v2 skipped (needs HuggingFace token/download): {type(e).__name__}: {str(e)[:120]}")

    models = {
        "HMA29_exact_log2cnt": {"type": "fixed", "scores": hma29_raw, "cutoff_rna": 0.717, "cutoff_arr": 0.5338},
        "HMA29_exact_log2cpm": {"type": "fixed", "scores": hma29_cpm, "cutoff_rna": 0.6338, "cutoff_arr": 0.5338},
        "LSC17_exact": {"type": "fixed", "scores": lsc17_sc, "cutoff_rna": 0.0, "cutoff_arr": 0.0},
        "Rank_ElasticNet": {"type": "ml", "feat": "rank", "fn": fit_predict_rank_enet},
        "Pathway_Ridge": {"type": "ml", "feat": "path", "fn": fit_predict_pathway_ridge},
        "Pathway_XGBoost": {"type": "ml", "feat": "path", "fn": fit_predict_pathway_xgb},
        "Pathway_LightGBM": {"type": "ml", "feat": "path", "fn": fit_predict_pathway_lgb},
    }
    if use_tabpfn:
        models["Pathway_TabPFN"] = {"type": "ml", "feat": "path", "fn": try_fit_predict_tabpfn}

    metric_rows = []
    surv_rows = []
    pred_table = ad_lab.obs[["cohort", "study", "institution", "tier", "assay", "cell_type", "disease", "drug", "regimen_class", "y_primary", "y_strict"]].copy()

    for mname, cfg in models.items():
        print(f"\n--- Evaluating Baseline: {mname} ---")
        oof_loco = np.full(ad_lab.n_obs, np.nan, dtype=np.float64)
        oof_loio = np.full(ad_lab.n_obs, np.nan, dtype=np.float64)
        loco_cutoffs = {}

        if cfg["type"] == "fixed":
            sc = cfg["scores"]
            oof_loco[:] = sc
            oof_loio[t1_idx] = sc[t1_idx]
            # For LSC17 calibrate cutoff strictly on Tier 1
            if mname == "LSC17_exact":
                c_t1 = find_youden_threshold(y_all[t1_idx].astype(int), sc[t1_idx])
                cut_rna = cut_arr = c_t1
            else:
                cut_rna = cfg["cutoff_rna"]
                cut_arr = cfg["cutoff_arr"]
            for st in TIER1_STUDIES:
                loco_cutoffs[st] = cut_rna
            ext_cut_rna, ext_cut_arr = cut_rna, cut_arr
        else:
            X_feat = X_rank_all if cfg["feat"] == "rank" else X_path_all
            # 1) Strict Tier 1 LOCO-CV (leave 1 entire study out at a time)
            for st in TIER1_STUDIES:
                te_m = t1_mask & (studies_all == st)
                tr_m = t1_mask & (studies_all != st)
                probs, thresh = cfg["fn"](X_feat[tr_m], y_all[tr_m].astype(int), X_feat[te_m])
                oof_loco[te_m] = probs
                loco_cutoffs[st] = thresh

            # 2) Strict Leave-One-Institution-Out (LOIO: hold out Pimanda UNSW & Figueroa Group together)
            for inst, st_list in LOIO_GROUPS.items():
                te_m = t1_mask & np.isin(studies_all, st_list)
                tr_m = t1_mask & (~np.isin(studies_all, st_list))
                probs, _ = cfg["fn"](X_feat[tr_m], y_all[tr_m].astype(int), X_feat[te_m])
                oof_loio[te_m] = probs

            # 3) Fit on FULL Tier 1 (n=141) -> strictly Zero-Shot evaluate on Tier 2 / 3 / 4A / 4B!
            probs_ext, ext_thresh = cfg["fn"](X_feat[t1_idx], y_all[t1_idx].astype(int), X_feat[ext_idx])
            oof_loco[ext_idx] = probs_ext
            ext_cut_rna = ext_cut_arr = ext_thresh

        pred_table[f"pred_{mname}"] = oof_loco
        pred_table[f"pred_loio_{mname}"] = oof_loio

        # --- Collect Metrics across ALL Tiers ---
        # Tier 1 per-study LOCO
        study_aucs = []
        for st in TIER1_STUDIES:
            m = t1_mask & (studies_all == st)
            res = evaluate_binary(y_all[m], oof_loco[m], fixed_threshold=loco_cutoffs[st])
            study_aucs.append(res["AUROC"])
            metric_rows.append({"model": mname, "tier": "Tier1_LOCO", "eval_set": st, **res})
        # GSE281562 platform-stratified
        for plat_c in ("GSE281562_GPL11154", "GSE281562_GPL21290"):
            m = ad_lab.obs["cohort"] == plat_c
            res = evaluate_binary(y_all[m], oof_loco[m], fixed_threshold=loco_cutoffs["GSE281562"])
            metric_rows.append({"model": mname, "tier": "Tier1_LOCO_Platform", "eval_set": plat_c, **res})
        # Tier 1 Macro & Micro LOCO
        res_micro = evaluate_binary(y_all[t1_idx], oof_loco[t1_idx], fixed_threshold=float(np.median(list(loco_cutoffs.values()))))
        metric_rows.append({"model": mname, "tier": "Tier1_Summary", "eval_set": "Tier1_LOCO_Micro_n141", **res_micro})
        metric_rows.append({"model": mname, "tier": "Tier1_Summary", "eval_set": "Tier1_LOCO_Macro5", "n": 141, "n_R": 62, "n_NR": 79, "AUROC": round(float(np.mean(study_aucs)), 4)})
        # Tier 1 LOIO
        res_loio = evaluate_binary(y_all[t1_idx], oof_loio[t1_idx], fixed_threshold=0.5)
        metric_rows.append({"model": mname, "tier": "Tier1_Summary", "eval_set": "Tier1_LOIO_Micro_n141", **res_loio})

        # Tier 2: GSE77750 Microarray Zero-Shot (Primary R vs SD+PD n=32 & Strict R vs PD n=22)
        m77 = ad_lab.obs["cohort"] == "GSE77750"
        r77_p = evaluate_binary(ad_lab.obs.loc[m77, "y_primary"].values, oof_loco[m77], fixed_threshold=ext_cut_arr)
        metric_rows.append({"model": mname, "tier": "Tier2_Array_ZeroShot", "eval_set": "GSE77750_Primary_n32", **r77_p})
        m77s = m77 & ad_lab.obs["y_strict"].notna()
        r77_s = evaluate_binary(ad_lab.obs.loc[m77s, "y_strict"].values, oof_loco[m77s], fixed_threshold=ext_cut_arr)
        metric_rows.append({"model": mname, "tier": "Tier2_Array_ZeroShot", "eval_set": "GSE77750_Strict_n22", **r77_s})

        # Tier 3/4A: BeatAML2 HMA Monotherapy (All n=47 & Strict Initial Dx n=23)
        mb = (ad_lab.obs["cohort"] == "BeatAML2_HMA_mono") & ad_lab.obs["y_primary"].notna()
        rb_all = evaluate_binary(ad_lab.obs.loc[mb, "y_primary"].values, oof_loco[mb], fixed_threshold=ext_cut_rna)
        metric_rows.append({"model": mname, "tier": "Tier4A_AML_HMA_Mono", "eval_set": "BeatAML2_HMA_All_n47", **rb_all})
        mb_init = mb & (ad_lab.obs["is_initial_dx"] == 1)
        rb_init = evaluate_binary(ad_lab.obs.loc[mb_init, "y_primary"].values, oof_loco[mb_init], fixed_threshold=ext_cut_rna)
        metric_rows.append({"model": mname, "tier": "Tier4A_AML_HMA_Mono", "eval_set": "BeatAML2_HMA_InitDx_n23", **rb_init})

        # Tier 4B: AML HMA + Venetoclax Zero-Shot (Zenodo n=68/59, BeatAML2 VenHMA n=13, GSE155431 n=9)
        mz = (ad_lab.obs["cohort"] == "Zenodo_VenHMA") & ad_lab.obs["y_primary"].notna()
        rz_p = evaluate_binary(ad_lab.obs.loc[mz, "y_primary"].values, oof_loco[mz], fixed_threshold=ext_cut_rna)
        metric_rows.append({"model": mname, "tier": "Tier4B_AML_VenHMA_ZS", "eval_set": "Zenodo_VenHMA_Primary_n68", **rz_p})
        mzs = (ad_lab.obs["cohort"] == "Zenodo_VenHMA") & ad_lab.obs["y_strict"].notna()
        rz_s = evaluate_binary(ad_lab.obs.loc[mzs, "y_strict"].values, oof_loco[mzs], fixed_threshold=ext_cut_rna)
        metric_rows.append({"model": mname, "tier": "Tier4B_AML_VenHMA_ZS", "eval_set": "Zenodo_VenHMA_Strict_n59", **rz_s})
        mbv = (ad_lab.obs["cohort"] == "BeatAML2_VenHMA") & ad_lab.obs["y_primary"].notna()
        rbv = evaluate_binary(ad_lab.obs.loc[mbv, "y_primary"].values, oof_loco[mbv], fixed_threshold=ext_cut_rna)
        metric_rows.append({"model": mname, "tier": "Tier4B_AML_VenHMA_ZS", "eval_set": "BeatAML2_VenHMA_n13", **rbv})

        # Survival evaluations (BeatAML2 HMA mono OS n=95, TCGA HMA OS n=13, Zenodo VenHMA OS n=74)
        for cname in ("BeatAML2_HMA_mono", "TCGA_LAML_HMA", "Zenodo_VenHMA"):
            mc = ad_lab.obs["cohort"] == cname
            sres = evaluate_survival(
                ad_lab.obs.loc[mc, "os_days"].values,
                ad_lab.obs.loc[mc, "os_event"].values,
                oof_loco[mc],
                cutoff=ext_cut_rna,
            )
            surv_rows.append({"model": mname, "cohort": cname, **sres})

        print(
            f"  Tier1 Macro5={np.mean(study_aucs):.4f} | GSE281562={study_aucs[0]:.4f} | "
            f"LOIO={res_loio['AUROC']:.4f} | Tier2_GSE77750(n32/n22)={r77_p['AUROC']:.4f}/{r77_s['AUROC']:.4f} | "
            f"Tier4A_BeatAML(n47/n23)={rb_all['AUROC']:.4f}/{rb_init['AUROC']:.4f} | "
            f"Tier4B_Zenodo(n68)={rz_p['AUROC']:.4f}"
        )

    df_m = pd.DataFrame(metric_rows)
    df_s = pd.DataFrame(surv_rows)
    df_m.to_csv(RESULTS / "phase1_baselines_metrics.csv", index=False)
    df_s.to_csv(RESULTS / "phase1_baselines_survival.csv", index=False)
    pred_table.to_csv(RESULTS / "phase1_baselines_predictions.csv")

    # Compact leaderboard pivot
    key_sets = [
        "Tier1_LOCO_Macro5", "GSE281562", "GSE76203", "GSE274999", "GSE272173", "GSE61162",
        "Tier1_LOIO_Micro_n141", "GSE77750_Primary_n32", "GSE77750_Strict_n22",
        "BeatAML2_HMA_All_n47", "BeatAML2_HMA_InitDx_n23", "Zenodo_VenHMA_Primary_n68", "BeatAML2_VenHMA_n13",
    ]
    piv = df_m[df_m["eval_set"].isin(key_sets)].pivot(index="model", columns="eval_set", values="AUROC")[key_sets]
    print("\n=== PHASE 1 BASELINE LEADERBOARD (AUROC) ===")
    print(piv.to_string())
    print("\n=== PHASE 1 SURVIVAL SUMMARY (C-index / Cox HR / Logrank p) ===")
    print(df_s[["model", "cohort", "n", "c_index", "cox_HR_per_SD", "cox_p", "logrank_p_median"]].to_string(index=False))
    print("\nDONE Step 3 (Phase 1)!")


if __name__ == "__main__":
    run_all_baselines()
