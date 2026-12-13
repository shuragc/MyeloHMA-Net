#!/usr/bin/env python3
"""
Phase 3b: Rigorous VenetoclaxResidualAdapter Ablation, Sorting-Purity Shift Audit,
and Cross-Platform Threshold / Intercept Recalibration Diagnostics.

Specifically answers two critical peer-review questions:
  1. How much of MyeloHMA-VenAdapter's performance comes from the frozen MyeloHMA-Net
     backbone vs the known BCL2/BCL-xL/MCL1/MECOM apoptosis axis alone?
  2. Why did the original 14-feature VenAdapter lose sensitivity on unsorted BeatAML2_VenHMA
     (Sens=12.5%) and lose correlation with BeatAML2 ex vivo Venetoclax AUC (rho=+0.076)?
     Hypothesis: Including sorting-sensitive deconvolution columns (deconv_HSPC_purity,
     deconv_log2_LSC_vs_Mono) in a Zenodo-fitted StandardScaler creates massive negative
     distribution shift when applied to unsorted BMMNC BeatAML2 specimens.

Saves:
  - results/phase3b_ven_adapter_ablation.json
  - results/phase3b_calibration_audit.json
"""

import json
import time
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from eval_utils import delong_roc_test, evaluate_binary, evaluate_survival, find_youden_threshold
from myelohma_model import MyeloHMANet, VenetoclaxResidualAdapter
from phase2a_pretrain_myelohmanet import get_valid_deconv_cols, set_seed

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def compute_locked_backbone_outputs(ad_obj: ad.AnnData, ckpt: dict, deconv_keep: list, device: torch.device):
    """Exact inference of frozen 5-member MyeloHMA-PathTransformer from locked checkpoint."""
    n_pathways = len(ckpt["edge_p"]) if False else int(np.max(ckpt["edge_p"])) + 1
    n_genes = ad_obj.n_vars
    X = ad_obj.X.astype(np.float32)
    D_raw = ad_obj.obsm["deconv_features"][:, deconv_keep].astype(np.float32)
    d_mean = ckpt["deconv_mean"].reshape(1, -1)
    d_std = ckpt["deconv_std"].reshape(1, -1)
    D = ((D_raw - d_mean) / d_std).astype(np.float32)

    n = X.shape[0]
    d_model = ckpt["config"]["d_model"]
    logits_sum = np.zeros(n, dtype=np.float64)
    z_sum = np.zeros((n, d_model), dtype=np.float64)

    for st in ckpt["member_states"]:
        m = MyeloHMANet(
            ckpt["edge_g"], ckpt["edge_p"], n_pathways, n_genes,
            deconv_dim=len(deconv_keep), k_sub=4, d_model=d_model,
            n_layers=ckpt["config"]["n_layers"], n_heads=ckpt["config"]["n_heads"],
            dropout=0.30, use_deconv=True,
        ).to(device)
        m.load_state_dict(st)
        m.eval()
        lp, zp = [], []
        with torch.no_grad():
            for s0 in range(0, n, 128):
                xb = torch.from_numpy(X[s0 : s0 + 128]).to(device)
                db = torch.from_numpy(D[s0 : s0 + 128]).to(device)
                lb, zb, _ = m(xb, deconv=db)
                lp.append(lb.cpu().numpy())
                zp.append(zb.cpu().numpy())
        logits_sum += np.concatenate(lp) / len(ckpt["member_states"])
        z_sum += np.vstack(zp) / len(ckpt["member_states"])

    return z_sum.astype(np.float32), logits_sum.astype(np.float32)


def extract_ven_feature_sets(adata: ad.AnnData) -> dict:
    """Build original 14-feature set vs sorting-purity-robust cell-intrinsic subsets."""
    pnames = list(adata.uns["pathway_token_names"])
    p2i = {p: i for i, p in enumerate(pnames)}
    P = adata.obsm["pathway_scores"]
    g2i = {g: i for i, g in enumerate(adata.var_names)}
    X = adata.X

    def gcol(g):
        return X[:, g2i[g]] if g in g2i else np.full(adata.n_obs, 0.5)

    bcl2, mcl1, bcl2l1, bcl2a1 = gcol("BCL2"), gcol("MCL1"), gcol("BCL2L1"), gcol("BCL2A1")
    mecom, cd34 = gcol("MECOM"), gcol("CD34")
    p_bcl2 = P[:, p2i["CUSTOM::CUSTOM_BCL2_APOPTOSIS_VEN"]] if "CUSTOM::CUSTOM_BCL2_APOPTOSIS_VEN" in p2i else np.zeros(adata.n_obs)
    p_lsc17 = P[:, p2i["CUSTOM::CUSTOM_LSC17_STEMNESS"]] if "CUSTOM::CUSTOM_LSC17_STEMNESS" in p2i else np.zeros(adata.n_obs)
    p_mono = P[:, p2i["CUSTOM::CUSTOM_MONOCYTIC_DIFF_VEN_RES"]] if "CUSTOM::CUSTOM_MONOCYTIC_DIFF_VEN_RES" in p2i else np.zeros(adata.n_obs)
    d_lsc_mono = adata.obs["deconv_log2_LSC_vs_Mono"].values.astype(np.float32)
    d_hspc = adata.obs["deconv_HSPC_purity"].values.astype(np.float32)

    intrinsic_9 = np.column_stack([
        bcl2, mcl1, bcl2l1, bcl2a1, mecom, cd34,
        bcl2 - mcl1, bcl2 - bcl2l1, bcl2 - bcl2a1,
    ]).astype(np.float32)

    intrinsic_12 = np.column_stack([
        intrinsic_9, p_bcl2, p_lsc17, p_mono,
    ]).astype(np.float32)

    orig_14 = np.column_stack([
        intrinsic_12, d_lsc_mono, d_hspc,
    ]).astype(np.float32)

    no_hspc_13 = np.column_stack([
        intrinsic_12, d_lsc_mono,
    ]).astype(np.float32)

    return {
        "orig_14": orig_14,
        "no_hspc_13": no_hspc_13,
        "intrinsic_12": intrinsic_12,
        "intrinsic_9": intrinsic_9,
    }


def fit_predict_arm(
    mode: str,
    z_tr, l_tr, v_tr, y_tr,
    z_te, l_te, v_te,
    device: torch.device,
    seed: int = 42,
):
    """
    Evaluate ablation arms with identical regularization budget:
      - 'backbone_only': Frozen MyeloHMA-PathTransformer (logit + z_norm) linear/residual probe
      - 'ven_only': Apoptosis/differentiation axis alone (50% balanced L2 Logistic + 50% MLP head)
      - 'adapter_hybrid': Frozen MyeloHMA (logit + z_norm) + Ven axis (50% balanced L2 Logistic + 50% VenetoclaxResidualAdapter)
      - 'adapter_logit_only': Frozen MyeloHMA logit + Ven axis (no 48-d z_norm residual)
    """
    if mode == "backbone_only":
        sc = StandardScaler()
        F_tr = sc.fit_transform(np.hstack([l_tr.reshape(-1, 1), z_tr]))
        F_te = sc.transform(np.hstack([l_te.reshape(-1, 1), z_te]))
        clf = LogisticRegression(C=0.15, class_weight="balanced", max_iter=500, random_state=seed)
        clf.fit(F_tr, y_tr)
        return clf.predict_proba(F_te)[:, 1]

    sc = StandardScaler()
    V_tr_s = sc.fit_transform(v_tr)
    V_te_s = sc.transform(v_te)

    if mode == "ven_only":
        clf = LogisticRegression(C=0.15, class_weight="balanced", max_iter=500, random_state=seed)
        clf.fit(V_tr_s, y_tr)
        p_lin = clf.predict_proba(V_te_s)[:, 1]

        set_seed(seed)
        head = nn.Sequential(
            nn.LayerNorm(v_tr.shape[1]),
            nn.Dropout(0.3),
            nn.Linear(v_tr.shape[1], 8),
            nn.GELU(),
            nn.Linear(8, 1),
        ).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=5e-3, weight_decay=0.12)
        vt_tr = torch.from_numpy(V_tr_s.astype(np.float32)).to(device)
        vt_te = torch.from_numpy(V_te_s.astype(np.float32)).to(device)
        yt_tr = torch.from_numpy(y_tr.astype(np.float32)).to(device)
        pos_w = torch.tensor([(y_tr == 0).sum() / max((y_tr == 1).sum(), 1)], device=device)
        head.train()
        for _ in range(120):
            loss = F.binary_cross_entropy_with_logits(head(vt_tr).squeeze(-1), yt_tr, pos_weight=pos_w)
            opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            p_nn = torch.sigmoid(head(vt_te).squeeze(-1)).cpu().numpy()
        return 0.5 * p_lin + 0.5 * p_nn

    if mode in ("adapter_hybrid", "adapter_logit_only"):
        F_tr = np.hstack([l_tr.reshape(-1, 1), V_tr_s])
        F_te = np.hstack([l_te.reshape(-1, 1), V_te_s])
        clf = LogisticRegression(C=0.15, class_weight="balanced", max_iter=500, random_state=seed)
        clf.fit(F_tr, y_tr)
        p_lin = clf.predict_proba(F_te)[:, 1]

        set_seed(seed)
        adapter = VenetoclaxResidualAdapter(d_latent=z_tr.shape[1], d_ven_axis=v_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(adapter.parameters(), lr=5e-3, weight_decay=0.12)
        vt_tr = torch.from_numpy(V_tr_s.astype(np.float32)).to(device)
        vt_te = torch.from_numpy(V_te_s.astype(np.float32)).to(device)
        zt_tr = torch.from_numpy(z_tr.astype(np.float32)).to(device)
        zt_te = torch.from_numpy(z_te.astype(np.float32)).to(device)
        lt_tr = torch.from_numpy(l_tr.astype(np.float32)).to(device)
        lt_te = torch.from_numpy(l_te.astype(np.float32)).to(device)
        yt_tr = torch.from_numpy(y_tr.astype(np.float32)).to(device)
        pos_w = torch.tensor([(y_tr == 0).sum() / max((y_tr == 1).sum(), 1)], device=device)
        if mode == "adapter_logit_only":
            zt_tr = torch.zeros_like(zt_tr)
            zt_te = torch.zeros_like(zt_te)
        adapter.train()
        for _ in range(120):
            loss = F.binary_cross_entropy_with_logits(adapter(lt_tr, zt_tr, vt_tr), yt_tr, pos_weight=pos_w)
            opt.zero_grad(); loss.backward(); opt.step()
        adapter.eval()
        with torch.no_grad():
            p_nn = torch.sigmoid(adapter(lt_te, zt_te, vt_te)).cpu().numpy()
        return 0.5 * p_lin + 0.5 * p_nn

    raise ValueError(mode)


def run_calibration_audit(ad_lab: ad.AnnData):
    """
    Quantify platform/prior intercept shift across external cohorts (GSE77750, BeatAML2_HMA_mono,
    BeatAML2_VenHMA) and evaluate simple prevalence-based intercept recalibration (TRIPOD+AI).
    """
    preds = pd.read_csv(RESULTS / "phase3_myelohma_predictions.csv", index_col=0)
    obs = ad_lab.obs.copy()
    cal_report = {}

    def recalibrate_prior_intercept(p_raw, prev_source, prev_target):
        p_clip = np.clip(p_raw, 1e-4, 1.0 - 1e-4)
        l_raw = logit(p_clip)
        # Standard Bayesian prior-shift intercept shift (Elkan 2001 / Steyerberg TRIPOD)
        delta = logit(np.clip(prev_target, 0.05, 0.95)) - logit(np.clip(prev_source, 0.05, 0.95))
        return expit(l_raw + delta)

    def recalibrate_center_intercept(p_raw, prev_target):
        """Unsupervised score-centering + target prior intercept adjustment (zero target labels needed!)."""
        p_clip = np.clip(p_raw, 1e-4, 1.0 - 1e-4)
        l_raw = logit(p_clip)
        l_centered = l_raw - np.mean(l_raw) + logit(np.clip(prev_target, 0.05, 0.95))
        return expit(l_centered)

    t1_mask = (obs["tier"] == "Tier1_MDS_RNAseq").values
    prev_t1 = float(obs.loc[t1_mask, "y_primary"].mean())  # 0.4397

    eval_specs = [
        ("Tier2_GSE77750_n32_Final", (obs["cohort"] == "GSE77750").values, "pred_MyeloHMA_Net_Final", 0.4306, prev_t1),
        ("Tier2_GSE77750_n32_Path", (obs["cohort"] == "GSE77750").values, "pred_MyeloHMA_PathTransformer", 0.4720, prev_t1),
        ("Tier4A_BeatAML2_n47_Path", ((obs["cohort"] == "BeatAML2_HMA_mono") & obs["y_primary"].notna()).values, "pred_MyeloHMA_PathTransformer", 0.4720, prev_t1),
        ("Tier4A_BeatAML2_n47_Final", ((obs["cohort"] == "BeatAML2_HMA_mono") & obs["y_primary"].notna()).values, "pred_MyeloHMA_Net_Final", 0.4306, prev_t1),
    ]
    for name, mask, col, locked_th, src_prev in eval_specs:
        y = obs.loc[mask, "y_primary"].values.astype(int)
        p = preds.loc[mask, col].values.astype(float)
        r_raw = evaluate_binary(y, p, fixed_threshold=locked_th, n_boot=200)
        # Unsupervised logit centering to neutral 0.50 prior (uses zero test labels!)
        p_unsup = recalibrate_center_intercept(p, 0.50)
        r_unsup = evaluate_binary(y, p_unsup, fixed_threshold=0.50, n_boot=200)
        # Oracle prevalence-only intercept recalibration (Steyerberg calibration-in-the-large)
        p_citl = recalibrate_center_intercept(p, float(y.mean()))
        r_citl = evaluate_binary(y, p_citl, fixed_threshold=float(y.mean()), n_boot=200)
        cal_report[name] = {
            "n": int(len(y)),
            "target_prevalence": round(float(y.mean()), 4),
            "mean_pred_raw": round(float(p.mean()), 4),
            "locked_threshold": locked_th,
            "raw_locked": {k: r_raw[k] for k in ("AUROC", "Brier", "ECE", "Sens", "Spec", "BalAcc")},
            "unsupervised_logit_centered_0.5": {k: r_unsup[k] for k in ("AUROC", "Brier", "ECE", "Sens", "Spec", "BalAcc")},
            "calibration_in_the_large": {k: r_citl[k] for k in ("AUROC", "Brier", "ECE", "Sens", "Spec", "BalAcc")},
        }
    return cal_report


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 3b: VenAdapter Ablation, Purity-Shift Audit & Calibration Diagnostics ({device}) ===")

    ad_lab = ad.read_h5ad(PROC / "labeled_cohorts.h5ad")
    ad_ex = ad.read_h5ad(PROC / "beataml2_exvivo.h5ad")
    ckpt = torch.load(MODELS / "myelohma_final_locked.pt", map_location="cpu", weights_only=False)
    deconv_keep = get_valid_deconv_cols(ad_lab)

    # Extract masks
    mz = ((ad_lab.obs["cohort"] == "Zenodo_VenHMA") & ad_lab.obs["y_primary"].notna()).values
    mbv = ((ad_lab.obs["cohort"] == "BeatAML2_VenHMA") & ad_lab.obs["y_primary"].notna()).values
    m155 = ((ad_lab.obs["cohort"] == "GSE155431") & ad_lab.obs["y_primary"].notna()).values

    z_zen, l_zen = compute_locked_backbone_outputs(ad_lab[mz], ckpt, deconv_keep, device)
    z_bv, l_bv = compute_locked_backbone_outputs(ad_lab[mbv], ckpt, deconv_keep, device)
    z_155, l_155 = compute_locked_backbone_outputs(ad_lab[m155], ckpt, deconv_keep, device)
    z_ex, l_ex = compute_locked_backbone_outputs(ad_ex, ckpt, deconv_keep, device)

    y_zen = ad_lab.obs.loc[mz, "y_primary"].values.astype(int)
    y_bv = ad_lab.obs.loc[mbv, "y_primary"].values.astype(int)
    y_155 = ad_lab.obs.loc[m155, "y_primary"].values.astype(int)
    os_days_zen = ad_lab.obs.loc[mz, "os_days"].values
    os_ev_zen = ad_lab.obs.loc[mz, "os_event"].values

    v_zen_map = extract_ven_feature_sets(ad_lab[mz])
    v_bv_map = extract_ven_feature_sets(ad_lab[mbv])
    v_155_map = extract_ven_feature_sets(ad_lab[m155])
    v_ex_map = extract_ven_feature_sets(ad_ex)

    # Audit feature shift between sorted Zenodo and unsorted BeatAML2_VenHMA / BeatAML2_exvivo!
    feat_names_14 = [
        "BCL2", "MCL1", "BCL2L1", "BCL2A1", "MECOM", "CD34",
        "BCL2-MCL1", "BCL2-BCL2L1", "BCL2-BCL2A1",
        "Path_BCL2", "Path_LSC17", "Path_Mono",
        "deconv_log2_LSC_vs_Mono", "deconv_HSPC_purity",
    ]
    shift_rows = []
    for j, fn in enumerate(feat_names_14):
        mu_z = float(v_zen_map["orig_14"][:, j].mean())
        sd_z = float(v_zen_map["orig_14"][:, j].std()) + 1e-6
        mu_bv = float(v_bv_map["orig_14"][:, j].mean())
        mu_ex = float(v_ex_map["orig_14"][:, j].mean())
        shift_rows.append({
            "feature": fn,
            "zenodo_mean": round(mu_z, 4),
            "zenodo_sd": round(sd_z, 4),
            "beataml_ven_mean": round(mu_bv, 4),
            "beataml_ven_zshift": round((mu_bv - mu_z) / sd_z, 3),
            "beataml_exvivo_mean": round(mu_ex, 4),
            "beataml_exvivo_zshift": round((mu_ex - mu_z) / sd_z, 3),
        })
    print("\n--- Feature Distribution Z-Shift (Unsorted BeatAML2 vs Sorted Zenodo StandardScaler) ---")
    print(pd.DataFrame(shift_rows).to_string(index=False))

    arms = [
        ("1_Backbone_Only_LinearProbe", "backbone_only", "orig_14"),
        ("2_VenAxis14_Alone_NoBackbone", "ven_only", "orig_14"),
        ("3_VenAxis12_Intrinsic_Alone_NoBackbone", "ven_only", "intrinsic_12"),
        ("4_VenAxis9_Genes_Alone_NoBackbone", "ven_only", "intrinsic_9"),
        ("5_Adapter_Orig14_WithPurity", "adapter_hybrid", "orig_14"),
        ("6_Adapter_NoHSPC13", "adapter_hybrid", "no_hspc_13"),
        ("7_Adapter_PurityRobust12", "adapter_hybrid", "intrinsic_12"),
        ("8_Adapter_PurityRobust9", "adapter_hybrid", "intrinsic_9"),
        ("9_Adapter_LogitOnly_PurityRobust12", "adapter_logit_only", "intrinsic_12"),
    ]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    m_v = ad_ex.obs["exvivo_Venetoclax_AUC"].notna().values
    m_c = ad_ex.obs["exvivo_Cytarabine_AUC"].notna().values
    yv_ex = ad_ex.obs.loc[m_v, "exvivo_Venetoclax_AUC"].values
    yc_ex = ad_ex.obs.loc[m_c, "exvivo_Cytarabine_AUC"].values

    arm_results = {}
    oof_store = {}
    bv_store = {}
    summary_rows = []

    print("\n--- 9-Arm Venetoclax Adapter Ablation & Sorting-Purity Transfer Audit ---")
    for arm_name, mode, fkey in arms:
        vz, vbv, v155, vex = v_zen_map[fkey], v_bv_map[fkey], v_155_map[fkey], v_ex_map[fkey]
        oof = np.zeros(len(y_zen), dtype=np.float64)
        p_bv_folds, p_155_folds, p_ex_folds = [], [], []
        for k, (ti, vi) in enumerate(skf.split(z_zen, y_zen)):
            oof[vi] = fit_predict_arm(mode, z_zen[ti], l_zen[ti], vz[ti], y_zen[ti], z_zen[vi], l_zen[vi], vz[vi], device, seed=42 + k)
            p_bv_folds.append(fit_predict_arm(mode, z_zen[ti], l_zen[ti], vz[ti], y_zen[ti], z_bv, l_bv, vbv, device, seed=42 + k))
            p_155_folds.append(fit_predict_arm(mode, z_zen[ti], l_zen[ti], vz[ti], y_zen[ti], z_155, l_155, v155, device, seed=42 + k))
            p_ex_folds.append(fit_predict_arm(mode, z_zen[ti], l_zen[ti], vz[ti], y_zen[ti], z_ex, l_ex, vex, device, seed=42 + k))

        p_bv = np.mean(p_bv_folds, axis=0)
        p_155 = np.mean(p_155_folds, axis=0)
        p_ex = np.mean(p_ex_folds, axis=0)

        th = find_youden_threshold(y_zen, oof)
        r_zen = evaluate_binary(y_zen, oof, fixed_threshold=th, n_boot=500)
        r_bv = evaluate_binary(y_bv, p_bv, fixed_threshold=th, n_boot=500)
        r_155 = evaluate_binary(y_155, p_155, fixed_threshold=th, n_boot=300)
        os_zen = evaluate_survival(os_days_zen, os_ev_zen, oof, cutoff=th)

        rv, pv = spearmanr(p_ex[m_v], yv_ex)
        rc, pc = spearmanr(p_ex[m_c], yc_ex)

        oof_store[arm_name] = oof
        bv_store[arm_name] = p_bv
        arm_results[arm_name] = {
            "mode": mode,
            "feature_set": fkey,
            "Zenodo_5foldCV": r_zen,
            "Zenodo_OS": os_zen,
            "BeatAML2_VenHMA_n13": r_bv,
            "GSE155431_VenAZA_n9": r_155,
            "ExVivo_Venetoclax_n142": {"spearman_rho": round(float(rv), 4), "p": float(f"{pv:.3e}")},
            "ExVivo_Cytarabine_n126": {"spearman_rho": round(float(rc), 4), "p": round(float(pc), 4)},
        }
        summary_rows.append({
            "Arm": arm_name,
            "Zen_AUC": r_zen["AUROC"],
            "Zen_OS_C": os_zen["c_index"],
            "Zen_OS_p": os_zen["cox_p"],
            "BeatVen_AUC": r_bv["AUROC"],
            "BeatVen_Sens": r_bv["Sens"],
            "BeatVen_BalAcc": r_bv["BalAcc"],
            "GSE155_AUC": r_155["AUROC"],
            "ExVivo_Ven_rho": round(float(rv), 4),
            "ExVivo_Ven_p": f"{pv:.2e}",
            "ExVivo_AraC_rho": round(float(rc), 4),
        })

    df_sum = pd.DataFrame(summary_rows)
    print(df_sum.to_string(index=False))

    # Key Paired DeLong comparisons on Zenodo_VenHMA (n=68)
    delong_pairs = [
        ("5_Adapter_Orig14_WithPurity", "2_VenAxis14_Alone_NoBackbone"),
        ("7_Adapter_PurityRobust12", "3_VenAxis12_Intrinsic_Alone_NoBackbone"),
        ("7_Adapter_PurityRobust12", "5_Adapter_Orig14_WithPurity"),
        ("7_Adapter_PurityRobust12", "1_Backbone_Only_LinearProbe"),
        ("5_Adapter_Orig14_WithPurity", "1_Backbone_Only_LinearProbe"),
    ]
    delong_res = {}
    print("\n--- Paired DeLong Tests on Zenodo_VenHMA (n=68) ---")
    for a, b in delong_pairs:
        dl = delong_roc_test(y_zen, oof_store[a], oof_store[b])
        delong_res[f"{a}_vs_{b}"] = dl
        print(f"  {a} ({dl['auc_a']:.4f}) vs {b} ({dl['auc_b']:.4f}) | delta={dl['delta_auc']:+.4f}, p={dl['p_delong']:.4f}")

    # Few-shot curve for Purity-Robust 12-feature Adapter (for clean comparison!)
    few_shot_pr12 = []
    vz12 = v_zen_map["intrinsic_12"]
    n_zen = len(y_zen)
    for n_shot in (10, 20, 35, 50):
        aucs = []
        for s in range(10):
            rng = np.random.default_rng(100 + s)
            pos_i, neg_i = np.where(y_zen == 1)[0], np.where(y_zen == 0)[0]
            n_neg_s = max(2, min(len(neg_i) - 3, int(round(n_shot * len(neg_i) / n_zen))))
            n_pos_s = n_shot - n_neg_s
            tr_i = np.concatenate([rng.choice(pos_i, n_pos_s, replace=False), rng.choice(neg_i, n_neg_s, replace=False)])
            te_i = np.setdiff1d(np.arange(n_zen), tr_i)
            p_te = fit_predict_arm("adapter_hybrid", z_zen[tr_i], l_zen[tr_i], vz12[tr_i], y_zen[tr_i], z_zen[te_i], l_zen[te_i], vz12[te_i], device, seed=s)
            aucs.append(roc_auc_score(y_zen[te_i], p_te))
        few_shot_pr12.append({"n_labeled_AML": n_shot, "mean_AUROC": round(float(np.mean(aucs)), 4), "std_AUROC": round(float(np.std(aucs)), 4)})

    cal_report = run_calibration_audit(ad_lab)
    print("\n--- Cross-Platform / Cross-Cell-Type Threshold Calibration Audit ---")
    for k, v in cal_report.items():
        print(f"  {k:28s} | raw(th={v['locked_threshold']:.2f}) Sens={v['raw_locked']['Sens']:.2f} Spec={v['raw_locked']['Spec']:.2f} BalAcc={v['raw_locked']['BalAcc']:.3f} ECE={v['raw_locked']['ECE']:.3f} -> UnsupCenter BalAcc={v['unsupervised_logit_centered_0.5']['BalAcc']:.3f} ECE={v['unsupervised_logit_centered_0.5']['ECE']:.3f}")

    out_payload = {
        "feature_shift_audit": shift_rows,
        "arms": arm_results,
        "delong_comparisons": delong_res,
        "few_shot_purity_robust_12": few_shot_pr12,
    }
    (RESULTS / "phase3b_ven_adapter_ablation.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    (RESULTS / "phase3b_calibration_audit.json").write_text(json.dumps(cal_report, indent=2), encoding="utf-8")
    print(f"\nSaved phase3b_ven_adapter_ablation.json & phase3b_calibration_audit.json in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
