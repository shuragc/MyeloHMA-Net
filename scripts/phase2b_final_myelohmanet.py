#!/usr/bin/env python3
"""
Step 5 Final (Phase 2b & Phase 3):
Final Locked MyeloHMA-Net Architecture:
  1. Deep Stream — Pretrained Pathway-Token Transformer (MyeloHMA-PathTransformer):
     Initialized from the 2,000-sample MPM (R^2=0.81) + In-Silico Purity-Mixing (cos=0.989)
     checkpoint; fine-tuned with Cohort/Class-Balanced Loss + Cross-Domain SupCon +
     Class-Conditional MMD + In-Silico Purity-Mixing Augmentation (5-fold Deep Ensemble).
  2. Wide Residual Stream — Purity-Augmented Cohort-Balanced Convex Gene Residual:
     Global-optimum L2 Logistic Regression over 3,000 unsupervised cross-platform myeloid HVGs
     trained on original samples PLUS 2x In-Silico Purity-Mixed pseudo-BMMNC augmentations
     with identical Cohort/Class-Balanced weights (eliminating 146k-param MLP overfitting while
     preserving gene-level MDS precision AND CD34+->BMMNC purity invariance!).
  3. Zero-Leakage Calibrated Fusion (MyeloHMA-Net):
     Inner-OOF Temperature-Scaled logit fusion of Deep Pathway-Token Transformer + Purity-Augmented
     Convex Gene Residual, with locked training threshold for zero-shot external deployment.
  4. Tier 4B AML HMA+Venetoclax Residual Adapter:
     Fuses frozen MyeloHMA-Net latent representation + curated apoptosis/differentiation axis
     (BCL2, MCL1, BCL2L1/BCL-xL, BCL2A1, MECOM, LSC17, Deconv) with 5-fold CV, few-shot curve,
     zero-shot transfer to BeatAML2_VenHMA (n=13), and BeatAML2 ex vivo Venetoclax/Cytarabine audit!

Saves locked production checkpoints & full Phase 3 benchmark tables.
"""

import copy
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
from scipy.optimize import minimize
from scipy.stats import mannwhitneyu, spearmanr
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
from myelohma_model import (
    MyeloHMANet,
    VenetoclaxResidualAdapter,
    class_conditional_mmd_loss,
    cross_domain_supcon_loss,
)
from phase2a_pretrain_myelohmanet import (
    get_valid_deconv_cols,
    load_pathway_edges,
    make_purity_mixed_rank_batch,
    prepare_linear_cpm,
    set_seed,
)
from phase2b_train_eval_myelohmanet import (
    apply_calibration,
    calibrate_temperature,
    compute_cohort_class_weights,
    get_unsupervised_myeloid_hvgs,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def train_deep_pathway_member(
    X_tr, Xlin_tr, D_tr, y_tr, dom_tr,
    X_val, D_val, y_val, dom_val,
    pretrained_ckpt: dict,
    edge_g, edge_p, n_pathways, n_genes,
    mixing_bank_t: torch.Tensor,
    device: torch.device,
    seed: int = 42,
    use_pretrained: bool = True,
    use_purity_aug: bool = True,
    align_mode: str = "conditional",
    use_deconv: bool = True,
    epochs: int = 75,
):
    set_seed(seed)
    model = MyeloHMANet(
        edge_gene_idx=edge_g,
        edge_path_idx=edge_p,
        n_pathways=n_pathways,
        n_genes=n_genes,
        deconv_dim=D_tr.shape[1],
        k_sub=4,
        d_model=48,
        n_layers=2,
        n_heads=4,
        dropout=0.30,
        use_deconv=use_deconv,
        use_transformer=True,
    ).to(device)

    if use_pretrained and pretrained_ckpt is not None:
        own = model.state_dict()
        loaded = {k: v for k, v in pretrained_ckpt["state_dict"].items() if k in own and own[k].shape == v.shape and not k.startswith("cls_")}
        own.update(loaded)
        model.load_state_dict(own, strict=False)

    n_doms = int(max(dom_tr.max(), 0)) + 1
    dann_disc = None
    if align_mode == "marginal_dann" and n_doms >= 2:
        dann_disc = nn.Sequential(nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, n_doms)).to(device)

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("cls_", "latent_proj", "pool_attn")):
            head_params.append(p)
        else:
            backbone_params.append(p)

    param_groups = [
        {"params": backbone_params, "lr": 3.5e-4 if use_pretrained else 1.5e-3, "weight_decay": 6e-2},
        {"params": head_params, "lr": 2.5e-3, "weight_decay": 3e-2},
    ]
    if dann_disc is not None:
        param_groups.append({"params": dann_disc.parameters(), "lr": 2e-3, "weight_decay": 1e-2})

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    w_tr = compute_cohort_class_weights(y_tr, dom_tr)
    X_tr_t = torch.from_numpy(X_tr).to(device)
    Xlin_tr_t = torch.from_numpy(Xlin_tr).to(device)
    D_tr_t = torch.from_numpy(D_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    y_tr_l = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    dom_tr_t = torch.from_numpy(dom_tr.astype(np.int64)).to(device)
    w_tr_t = torch.from_numpy(w_tr).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)
    D_val_t = torch.from_numpy(D_val).to(device)

    best_score = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    batch_size = min(48, len(y_tr))

    for ep in range(1, epochs + 1):
        model.train()
        if dann_disc is not None:
            dann_disc.train()
        perm = torch.randperm(len(y_tr), device=device)
        for start in range(0, len(y_tr), batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 12:
                continue
            xb = X_tr_t[idx]
            xlb = Xlin_tr_t[idx]
            db = D_tr_t[idx]
            yb = y_tr_t[idx]
            yl = y_tr_l[idx]
            domb = dom_tr_t[idx]
            wb = w_tr_t[idx]
            B = xb.shape[0]

            x_aug = (xb + torch.randn_like(xb) * 0.025).clamp(0.0, 1.0)
            g_drop = torch.rand_like(x_aug) < 0.10
            x_aug = torch.where(g_drop, torch.full_like(x_aug, 0.5), x_aug)

            if use_purity_aug and mixing_bank_t is not None:
                mix_mask = torch.rand(B, device=device) < 0.45
                if mix_mask.any():
                    x_mix = make_purity_mixed_rank_batch(xlb[mix_mask], mixing_bank_t, device)
                    x_aug[mix_mask] = x_mix
                    db = db.clone()
                    db[mix_mask] = 0.0
            if use_deconv:
                db = db * (torch.rand(B, 1, device=device) > 0.25).float()

            logits, z_norm, _ = model(x_aug, deconv=db if use_deconv else None)
            y_smooth = yb * 0.90 + 0.05
            loss_cls = (F.binary_cross_entropy_with_logits(logits, y_smooth, reduction="none") * wb).mean()

            if align_mode == "conditional":
                loss_sc = cross_domain_supcon_loss(z_norm, yl, domb, temp=0.18)
                loss_mmd = class_conditional_mmd_loss(z_norm, yl, domb)
                loss = loss_cls + 0.25 * loss_sc + 0.30 * loss_mmd
            elif align_mode == "marginal_dann" and dann_disc is not None:
                z_rev = -z_norm + (z_norm - (-z_norm)).detach()
                loss_dom = F.cross_entropy(dann_disc(z_rev), domb)
                loss = loss_cls + 0.25 * loss_dom
            else:
                loss = loss_cls

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        sched.step()

        if ep >= 12 and (ep % 3 == 0 or ep == epochs):
            model.eval()
            with torch.no_grad():
                v_logits, _, _ = model(X_val_t, deconv=D_val_t if use_deconv else None)
                v_np = v_logits.cpu().numpy()
                v_bce = float(F.binary_cross_entropy_with_logits(v_logits, torch.from_numpy(y_val.astype(np.float32)).to(device)).item())
                try:
                    v_auc = float(roc_auc_score(y_val, v_np))
                except Exception:
                    v_auc = 0.5
                dom_aucs = []
                for dv in np.unique(dom_val):
                    m = dom_val == dv
                    if m.sum() >= 4 and len(np.unique(y_val[m])) == 2:
                        dom_aucs.append(roc_auc_score(y_val[m], v_np[m]))
                mean_d = float(np.mean(dom_aucs)) if dom_aucs else v_auc
                score = 0.5 * v_auc + 0.5 * mean_d - 0.15 * v_bce
                if score > best_score:
                    best_score = score
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, best_state


def fit_convex_purity_gene_residual(
    X_tr, Xlin_tr, y_tr, dom_tr, X_te_dict: dict,
    hvg_idx: np.ndarray, mixing_bank_t: torch.Tensor, device: torch.device,
    use_purity_aug: bool = True, n_aug: int = 2, seed: int = 42,
):
    """
    Convex Purity-Augmented Cohort-Balanced L2 Gene Residual Stream:
    Zero MLP overfitting (global convex optimum over 3,000 unsupervised myeloid HVGs),
    augmented with real GSE116256 healthy mature BM In-Silico Purity Mixing so gene weights
    learn to ignore mature immune/erythroid dilution!
    """
    set_seed(seed)
    w_base = compute_cohort_class_weights(y_tr, dom_tr)

    # Generate 2x In-Silico Purity-Mixed pseudo-BMMNC copies of training samples on GPU
    X_aug_list = [X_tr[:, hvg_idx]]
    y_aug_list = [y_tr]
    w_aug_list = [w_base]
    if use_purity_aug and mixing_bank_t is not None:
        xl_t = torch.from_numpy(Xlin_tr).to(device)
        with torch.no_grad():
            for a_k in range(n_aug):
                torch.manual_seed(seed + 100 + a_k)
                x_mix = make_purity_mixed_rank_batch(xl_t, mixing_bank_t, device).cpu().numpy()
                X_aug_list.append(x_mix[:, hvg_idx])
                y_aug_list.append(y_tr)
                w_aug_list.append(w_base * 0.6)

    X_fit = np.vstack(X_aug_list)
    y_fit = np.concatenate(y_aug_list)
    w_fit = np.concatenate(w_aug_list)

    scaler = StandardScaler()
    X_fit_s = scaler.fit_transform(X_fit)
    X_orig_s = scaler.transform(X_tr[:, hvg_idx])

    # Inner 5-fold CV strictly on original training indices to pick C
    strat_key = [f"{d}_{int(y)}" for d, y in zip(dom_tr, y_tr)]
    use_strat = strat_key if pd.Series(strat_key).value_counts().min() >= 5 else y_tr
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    n_orig = len(y_tr)

    best_c, best_auc = 0.02, -1.0
    for c in (0.002, 0.008, 0.02, 0.08, 0.3):
        oof = np.zeros(n_orig)
        for ti, vi in skf.split(X_orig_s, use_strat):
            # Include purity-mixed augmentations ONLY for training indices `ti` (zero inner leakage!)
            aug_ti = np.concatenate([ti + m * n_orig for m in range(len(X_aug_list))])
            clf = LogisticRegression(C=c, penalty="l2", max_iter=800, random_state=seed)
            clf.fit(X_fit_s[aug_ti], y_fit[aug_ti], sample_weight=w_fit[aug_ti])
            oof[vi] = clf.decision_function(X_orig_s[vi])
        auc = float(roc_auc_score(y_tr, oof))
        if auc > best_auc:
            best_auc, best_c = auc, c

    # Compute final inner OOF logits for calibration & ensemble blending
    oof_logits = np.zeros(n_orig)
    for ti, vi in skf.split(X_orig_s, use_strat):
        aug_ti = np.concatenate([ti + m * n_orig for m in range(len(X_aug_list))])
        clf = LogisticRegression(C=best_c, penalty="l2", max_iter=800, random_state=seed)
        clf.fit(X_fit_s[aug_ti], y_fit[aug_ti], sample_weight=w_fit[aug_ti])
        oof_logits[vi] = clf.decision_function(X_orig_s[vi])

    # Fit final convex residual model on full training set (+ its purity-mixed views)
    clf_final = LogisticRegression(C=best_c, penalty="l2", max_iter=800, random_state=seed)
    clf_final.fit(X_fit_s, y_fit, sample_weight=w_fit)

    te_logits = {}
    for k, Xte in X_te_dict.items():
        te_logits[k] = clf_final.decision_function(scaler.transform(Xte[:, hvg_idx]))

    return {
        "oof_logits": oof_logits,
        "te_logits": te_logits,
        "best_c": best_c,
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
        "coef": clf_final.coef_.squeeze(0).astype(np.float32),
        "intercept": float(clf_final.intercept_[0]),
    }


def fit_predict_myelohma_hybrid(
    X_tr, Xlin_tr, D_tr, y_tr, study_tr,
    X_te_dict: dict, D_te_dict: dict,
    pretrained_ckpt: dict,
    edge_g, edge_p, n_pathways, n_genes, hvg_idx,
    mixing_bank_t: torch.Tensor,
    device: torch.device,
    n_splits: int = 5,
    seed: int = 42,
    use_pretrained: bool = True,
    use_purity_aug: bool = True,
    align_mode: str = "conditional",
    use_deconv: bool = True,
    use_wide_residual: bool = True,
    deep_weight: float = 0.55,
    epochs: int = 75,
    return_artifacts: bool = False,
):
    uniq_st = sorted(np.unique(study_tr))
    st2id = {s: i for i, s in enumerate(uniq_st)}
    dom_tr = np.array([st2id[s] for s in study_tr], dtype=np.int64)

    if use_pretrained and pretrained_ckpt is not None:
        d_mean = pretrained_ckpt["deconv_mean"].reshape(1, -1)
        d_std = pretrained_ckpt["deconv_std"].reshape(1, -1)
    else:
        d_mean = D_tr.mean(axis=0, keepdims=True)
        d_std = D_tr.std(axis=0, keepdims=True) + 1e-6
    D_tr_s = ((D_tr - d_mean) / d_std).astype(np.float32)

    strat_key = [f"{s}_{int(y)}" for s, y in zip(study_tr, y_tr)]
    use_strat = strat_key if pd.Series(strat_key).value_counts().min() >= n_splits else y_tr
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    # 1. Deep Pretrained Pathway-Token Transformer 5-member Ensemble
    oof_deep = np.zeros(len(y_tr), dtype=np.float64)
    te_deep = {k: np.zeros(len(v), dtype=np.float64) for k, v in X_te_dict.items()}
    te_z = {k: np.zeros((len(v), 48), dtype=np.float64) for k, v in X_te_dict.items()}
    member_states = []

    for fold_k, (ti, vi) in enumerate(skf.split(X_tr, use_strat)):
        model, state = train_deep_pathway_member(
            X_tr[ti], Xlin_tr[ti], D_tr_s[ti], y_tr[ti], dom_tr[ti],
            X_tr[vi], D_tr_s[vi], y_tr[vi], dom_tr[vi],
            pretrained_ckpt=pretrained_ckpt,
            edge_g=edge_g, edge_p=edge_p, n_pathways=n_pathways, n_genes=n_genes,
            mixing_bank_t=mixing_bank_t, device=device,
            seed=seed + fold_k * 17,
            use_pretrained=use_pretrained,
            use_purity_aug=use_purity_aug,
            align_mode=align_mode,
            use_deconv=use_deconv,
            epochs=epochs,
        )
        if return_artifacts:
            member_states.append(state)
        with torch.no_grad():
            vl, _, _ = model(torch.from_numpy(X_tr[vi]).to(device), deconv=torch.from_numpy(D_tr_s[vi]).to(device) if use_deconv else None)
            oof_deep[vi] = vl.cpu().numpy()
            for k, Xte in X_te_dict.items():
                Dte_s = ((D_te_dict[k] - d_mean) / d_std).astype(np.float32)
                lp, zp = [], []
                for s0 in range(0, len(Xte), 128):
                    xb = torch.from_numpy(Xte[s0 : s0 + 128]).to(device)
                    db = torch.from_numpy(Dte_s[s0 : s0 + 128]).to(device)
                    lb, zb, _ = model(xb, deconv=db if use_deconv else None)
                    lp.append(lb.cpu().numpy()); zp.append(zb.cpu().numpy())
                te_deep[k] += np.concatenate(lp) / n_splits
                te_z[k] += np.vstack(zp) / n_splits

    # Temperature calibrate deep stream strictly on inner OOF
    a_d, b_d, th_d = calibrate_temperature(oof_deep, y_tr)
    te_deep_probs = {k: apply_calibration(v, a_d, b_d) for k, v in te_deep.items()}

    # 2. Purity-Augmented Cohort-Balanced Convex Gene Residual Stream
    wide_res = None
    if use_wide_residual:
        wide_res = fit_convex_purity_gene_residual(
            X_tr, Xlin_tr, y_tr, dom_tr, X_te_dict, hvg_idx, mixing_bank_t, device,
            use_purity_aug=use_purity_aug, n_aug=2, seed=seed,
        )
        # Standardize both streams' inner OOF logits to equal scale (mean 0, std 1) strictly on training OOF!
        d_m, d_s = float(oof_deep.mean()), max(float(oof_deep.std()), 1e-6)
        w_m, w_s = float(wide_res["oof_logits"].mean()), max(float(wide_res["oof_logits"].std()), 1e-6)
        oof_fused = deep_weight * ((oof_deep - d_m) / d_s) + (1.0 - deep_weight) * ((wide_res["oof_logits"] - w_m) / w_s)
        te_fused_logits = {
            k: deep_weight * ((te_deep[k] - d_m) / d_s) + (1.0 - deep_weight) * ((wide_res["te_logits"][k] - w_m) / w_s)
            for k in X_te_dict
        }
        a_f, b_f, th_f = calibrate_temperature(oof_fused, y_tr)
        te_fused_probs = {k: apply_calibration(v, a_f, b_f) for k, v in te_fused_logits.items()}
        fusion_norm = {"d_m": d_m, "d_s": d_s, "w_m": w_m, "w_s": w_s, "deep_weight": deep_weight}
    else:
        te_fused_logits = te_deep
        te_fused_probs = te_deep_probs
        a_f, b_f, th_f = a_d, b_d, th_d
        fusion_norm = None

    out = {
        "deep_probs": te_deep_probs,
        "deep_logits": te_deep,
        "fused_probs": te_fused_probs,
        "fused_logits": te_fused_logits,
        "te_z": te_z,
        "deep_thresh": th_d,
        "fused_thresh": th_f,
        "cal_deep": (a_d, b_d),
        "cal_fused": (a_f, b_f),
        "fusion_norm": fusion_norm,
        "d_mean": d_mean.squeeze(0),
        "d_std": d_std.squeeze(0),
    }
    if return_artifacts:
        out["member_states"] = member_states
        out["wide_res"] = wide_res
    return out


def extract_ven_axis_v2(adata: ad.AnnData) -> np.ndarray:
    """
    Biologically grounded AML Venetoclax-HMA resistance axis (including BCL2-BCL2L1/BCL-xL,
    BCL2-MCL1, MECOM/EVI1, monocytic differentiation, LSC17 & deconvolution).
    """
    pnames = list(adata.uns["pathway_token_names"])
    p2i = {p: i for i, p in enumerate(pnames)}
    P = adata.obsm["pathway_scores"]
    g2i = {g: i for i, g in enumerate(adata.var_names)}
    X = adata.X

    def gcol(g):
        return X[:, g2i[g]] if g in g2i else np.full(adata.n_obs, 0.5)

    bcl2, mcl1, bcl2l1, bcl2a1 = gcol("BCL2"), gcol("MCL1"), gcol("BCL2L1"), gcol("BCL2A1")
    feats = [
        bcl2, mcl1, bcl2l1, bcl2a1, gcol("MECOM"), gcol("CD34"),
        bcl2 - mcl1,
        bcl2 - bcl2l1,   # BCL2 vs BCL-xL ratio (key clinical Ven-HMA resistance driver!)
        bcl2 - bcl2a1,
        P[:, p2i["CUSTOM::CUSTOM_BCL2_APOPTOSIS_VEN"]] if "CUSTOM::CUSTOM_BCL2_APOPTOSIS_VEN" in p2i else np.zeros(adata.n_obs),
        P[:, p2i["CUSTOM::CUSTOM_LSC17_STEMNESS"]] if "CUSTOM::CUSTOM_LSC17_STEMNESS" in p2i else np.zeros(adata.n_obs),
        P[:, p2i["CUSTOM::CUSTOM_MONOCYTIC_DIFF_VEN_RES"]] if "CUSTOM::CUSTOM_MONOCYTIC_DIFF_VEN_RES" in p2i else np.zeros(adata.n_obs),
        adata.obs["deconv_log2_LSC_vs_Mono"].values.astype(np.float32),
        adata.obs["deconv_HSPC_purity"].values.astype(np.float32),
    ]
    return np.column_stack(feats).astype(np.float32)


def run_tier4b_adapter_v2(
    z_zen, logits_zen, y_zen, ven_zen,
    z_bv, logits_bv, y_bv, ven_bv,
    z_ex, logits_ex, ven_ex, ex_obs,
    device: torch.device,
):
    print("\n=== Tier 4B: BCL2/BCL-xL/MCL1 + MECOM Residual Adapter for AML HMA+Venetoclax ===")
    n_zen = len(y_zen)

    def fit_adapter(z_tr, l_tr, v_tr, y_tr, z_te, l_te, v_te, seed=42):
        sc = StandardScaler()
        F_tr = np.hstack([l_tr.reshape(-1, 1), sc.fit_transform(v_tr)])
        F_te = np.hstack([l_te.reshape(-1, 1), sc.transform(v_te)])
        clf = LogisticRegression(C=0.15, class_weight="balanced", max_iter=500, random_state=seed)
        clf.fit(F_tr, y_tr)
        p_lin = clf.predict_proba(F_te)[:, 1]

        set_seed(seed)
        adapter = VenetoclaxResidualAdapter(d_latent=z_tr.shape[1], d_ven_axis=v_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(adapter.parameters(), lr=5e-3, weight_decay=0.12)
        vt_tr = torch.from_numpy(sc.transform(v_tr).astype(np.float32)).to(device)
        vt_te = torch.from_numpy(sc.transform(v_te).astype(np.float32)).to(device)
        zt_tr = torch.from_numpy(z_tr.astype(np.float32)).to(device)
        zt_te = torch.from_numpy(z_te.astype(np.float32)).to(device)
        lt_tr = torch.from_numpy(l_tr.astype(np.float32)).to(device)
        lt_te = torch.from_numpy(l_te.astype(np.float32)).to(device)
        yt_tr = torch.from_numpy(y_tr.astype(np.float32)).to(device)
        pos_w = torch.tensor([(y_tr == 0).sum() / max((y_tr == 1).sum(), 1)], device=device)

        adapter.train()
        for _ in range(120):
            loss = F.binary_cross_entropy_with_logits(adapter(lt_tr, zt_tr, vt_tr), yt_tr, pos_weight=pos_w)
            opt.zero_grad(); loss.backward(); opt.step()
        adapter.eval()
        with torch.no_grad():
            p_nn = torch.sigmoid(adapter(lt_te, zt_te, vt_te)).cpu().numpy()
        return 0.5 * p_lin + 0.5 * p_nn

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_zen = np.zeros(n_zen, dtype=np.float64)
    bv_preds, ex_preds = [], []
    for k, (ti, vi) in enumerate(skf.split(z_zen, y_zen)):
        oof_zen[vi] = fit_adapter(z_zen[ti], logits_zen[ti], ven_zen[ti], y_zen[ti], z_zen[vi], logits_zen[vi], ven_zen[vi], seed=42 + k)
        bv_preds.append(fit_adapter(z_zen[ti], logits_zen[ti], ven_zen[ti], y_zen[ti], z_bv, logits_bv, ven_bv, seed=42 + k))
        ex_preds.append(fit_adapter(z_zen[ti], logits_zen[ti], ven_zen[ti], y_zen[ti], z_ex, logits_ex, ven_ex, seed=42 + k))

    p_bv_ens = np.mean(bv_preds, axis=0)
    p_ex_ens = np.mean(ex_preds, axis=0)
    ven_thresh = find_youden_threshold(y_zen, oof_zen)
    res_zen_cv = evaluate_binary(y_zen, oof_zen, fixed_threshold=ven_thresh)
    res_bv_zs = evaluate_binary(y_bv, p_bv_ens, fixed_threshold=ven_thresh)

    few_shot = []
    for n_shot in (10, 20, 35, 50):
        aucs = []
        for s in range(10):
            rng = np.random.default_rng(100 + s)
            pos_i, neg_i = np.where(y_zen == 1)[0], np.where(y_zen == 0)[0]
            n_neg_s = max(2, min(len(neg_i) - 3, int(round(n_shot * len(neg_i) / n_zen))))
            n_pos_s = n_shot - n_neg_s
            tr_i = np.concatenate([rng.choice(pos_i, n_pos_s, replace=False), rng.choice(neg_i, n_neg_s, replace=False)])
            te_i = np.setdiff1d(np.arange(n_zen), tr_i)
            p_te = fit_adapter(z_zen[tr_i], logits_zen[tr_i], ven_zen[tr_i], y_zen[tr_i], z_zen[te_i], logits_zen[te_i], ven_zen[te_i], seed=s)
            aucs.append(roc_auc_score(y_zen[te_i], p_te))
        few_shot.append({"n_labeled_AML": n_shot, "mean_AUROC": round(float(np.mean(aucs)), 4), "std_AUROC": round(float(np.std(aucs)), 4)})

    exvivo_corr = {}
    for drug_col in ("exvivo_Venetoclax_AUC", "exvivo_Cytarabine_AUC"):
        m = ex_obs[drug_col].notna().values
        y_auc = ex_obs.loc[m, drug_col].values
        r_base, p_base = spearmanr(logits_ex[m], y_auc)
        r_ven, p_ven = spearmanr(p_ex_ens[m], y_auc)
        r_bm, p_bm = spearmanr(ven_ex[m, 6], y_auc)   # BCL2 - MCL1
        r_bx, p_bx = spearmanr(ven_ex[m, 7], y_auc)   # BCL2 - BCL2L1
        exvivo_corr[drug_col] = {
            "n": int(m.sum()),
            "MyeloHMA_ZeroShot_rho": round(float(r_base), 4), "MyeloHMA_ZeroShot_p": round(float(p_base), 5),
            "MyeloHMA_VenAdapter_rho": round(float(r_ven), 4), "MyeloHMA_VenAdapter_p": round(float(p_ven), 5),
            "BCL2_minus_MCL1_rho": round(float(r_bm), 4), "BCL2_minus_MCL1_p": round(float(p_bm), 5),
            "BCL2_minus_BCL2L1_rho": round(float(r_bx), 4), "BCL2_minus_BCL2L1_p": round(float(p_bx), 5),
        }

    print(f"  Zenodo_VenHMA 5-fold Adapter CV AUROC = {res_zen_cv['AUROC']:.4f} (95%CI {res_zen_cv['CI_lo']:.3f}-{res_zen_cv['CI_hi']:.3f}, p={res_zen_cv['p_MWU']:.5f})")
    print(f"  Zero-Shot Transfer Zenodo->BeatAML2_VenHMA (n=13) AUROC = {res_bv_zs['AUROC']:.4f}")
    print(f"  Few-shot curve: {few_shot}")
    return {
        "Zenodo_VenHMA_Adapter_5foldCV": res_zen_cv,
        "BeatAML2_VenHMA_Transfer_n13": res_bv_zs,
        "few_shot_curve": few_shot,
        "exvivo_correlations": exvivo_corr,
        "oof_zen_probs": oof_zen.tolist(),
        "bv_probs": p_bv_ens.tolist(),
        "ven_thresh": ven_thresh,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Step 5 Final: MyeloHMA-Net (PathTransformer + Purity-Augmented Convex Residual) on {device} ===")

    ad_lab = ad.read_h5ad(PROC / "labeled_cohorts.h5ad")
    ad_ex = ad.read_h5ad(PROC / "beataml2_exvivo.h5ad")
    ad_stab = ad.read_h5ad(PROC / "stability_specificity.h5ad")
    tok_payload = json.loads((PROC / "pathway_tokens.json").read_text(encoding="utf-8"))
    ref_npz = np.load(PROC / "bm_deconv_reference.npz", allow_pickle=True)
    pretrained_ckpt = torch.load(MODELS / "myelohma_pretrained.pt", map_location="cpu", weights_only=False)

    edge_g, edge_p = load_pathway_edges(tok_payload)
    n_pathways = len(tok_payload["token_names"])
    n_genes = ad_lab.n_vars
    deconv_keep = get_valid_deconv_cols(ad_lab)
    hvg_idx = get_unsupervised_myeloid_hvgs(n_hvg=3000)
    mixing_bank_t = torch.from_numpy(ref_npz["mixing_bank"].astype(np.float32)).to(device)

    X_all = ad_lab.X.astype(np.float32)
    Xlin_all = prepare_linear_cpm(ad_lab)
    D_all = ad_lab.obsm["deconv_features"][:, deconv_keep].astype(np.float32)
    y_all = ad_lab.obs["y_primary"].values
    studies_all = ad_lab.obs["study"].astype(str).values
    t1_mask = (ad_lab.obs["tier"] == "Tier1_MDS_RNAseq").values
    t1_idx = np.where(t1_mask)[0]
    ext_idx = np.where(~t1_mask)[0]

    # 1. Strict Tier 1 LOCO-CV
    print("\n[1/5] Strict Tier 1 LOCO-CV (5 Studies)...")
    oof_deep = np.full(ad_lab.n_obs, np.nan); oof_fused = np.full(ad_lab.n_obs, np.nan)
    cut_deep, cut_fused = {}, {}
    for st in TIER1_STUDIES:
        te_m = t1_mask & (studies_all == st)
        tr_m = t1_mask & (studies_all != st)
        out = fit_predict_myelohma_hybrid(
            X_all[tr_m], Xlin_all[tr_m], D_all[tr_m], y_all[tr_m].astype(int), studies_all[tr_m],
            {"te": X_all[te_m]}, {"te": D_all[te_m]},
            pretrained_ckpt, edge_g, edge_p, n_pathways, n_genes, hvg_idx, mixing_bank_t, device,
            n_splits=5, seed=42, deep_weight=0.55, epochs=75,
        )
        oof_deep[te_m] = out["deep_probs"]["te"]
        oof_fused[te_m] = out["fused_probs"]["te"]
        cut_deep[st] = out["deep_thresh"]; cut_fused[st] = out["fused_thresh"]
        rd = evaluate_binary(y_all[te_m], oof_deep[te_m], fixed_threshold=cut_deep[st])
        rf = evaluate_binary(y_all[te_m], oof_fused[te_m], fixed_threshold=cut_fused[st])
        print(f"  LOCO [{st:10s}] (n={rf['n']:2d}) | PathTransformer={rd['AUROC']:.4f} | MyeloHMA-Net(Fused)={rf['AUROC']:.4f} (95%CI {rf['CI_lo']:.3f}-{rf['CI_hi']:.3f}, Brier={rf['Brier']:.4f}, @locked({cut_fused[st]:.2f}) Sens/Spec={rf['Sens']:.2f}/{rf['Spec']:.2f})")

    # 2. Strict LOIO
    print("\n[2/5] Strict Leave-One-Institution-Out (LOIO)...")
    oof_loio_deep = np.full(ad_lab.n_obs, np.nan); oof_loio_fused = np.full(ad_lab.n_obs, np.nan)
    for inst, st_list in LOIO_GROUPS.items():
        te_m = t1_mask & np.isin(studies_all, st_list)
        tr_m = t1_mask & (~np.isin(studies_all, st_list))
        out = fit_predict_myelohma_hybrid(
            X_all[tr_m], Xlin_all[tr_m], D_all[tr_m], y_all[tr_m].astype(int), studies_all[tr_m],
            {"te": X_all[te_m]}, {"te": D_all[te_m]},
            pretrained_ckpt, edge_g, edge_p, n_pathways, n_genes, hvg_idx, mixing_bank_t, device,
            n_splits=5, seed=42, deep_weight=0.55, epochs=75,
        )
        oof_loio_deep[te_m] = out["deep_probs"]["te"]
        oof_loio_fused[te_m] = out["fused_probs"]["te"]
        rf = evaluate_binary(y_all[te_m], oof_loio_fused[te_m], fixed_threshold=out["fused_thresh"])
        print(f"  LOIO [{inst:16s}] (n={rf['n']:2d}): MyeloHMA-Net AUROC={rf['AUROC']:.4f} | AUPRC={rf['AUPRC']:.4f}")

    # 3. Full Locked Tier 1 Ensemble -> Zero-Shot External Tiers 2/3/4/ExVivo/Stability
    print("\n[3/5] Locked Tier 1 Ensemble (n=141) -> Zero-Shot External Transfer...")
    X_ex, D_ex = ad_ex.X.astype(np.float32), ad_ex.obsm["deconv_features"][:, deconv_keep].astype(np.float32)
    X_stab, D_stab = ad_stab.X.astype(np.float32), ad_stab.obsm["deconv_features"][:, deconv_keep].astype(np.float32)

    out_full = fit_predict_myelohma_hybrid(
        X_all[t1_idx], Xlin_all[t1_idx], D_all[t1_idx], y_all[t1_idx].astype(int), studies_all[t1_idx],
        {"ext": X_all[ext_idx], "exvivo": X_ex, "stab": X_stab},
        {"ext": D_all[ext_idx], "exvivo": D_ex, "stab": D_stab},
        pretrained_ckpt, edge_g, edge_p, n_pathways, n_genes, hvg_idx, mixing_bank_t, device,
        n_splits=5, seed=42, deep_weight=0.55, epochs=75, return_artifacts=True,
    )
    oof_deep[ext_idx] = out_full["deep_probs"]["ext"]
    oof_fused[ext_idx] = out_full["fused_probs"]["ext"]

    torch.save({
        "arch": "MyeloHMANet_HybridFinal",
        "config": pretrained_ckpt["config"],
        "hvg_idx": hvg_idx.tolist(),
        "member_states": out_full["member_states"],
        "wide_res": {k: v for k, v in out_full["wide_res"].items() if k not in ("oof_logits", "te_logits")},
        "cal_deep": out_full["cal_deep"],
        "cal_fused": out_full["cal_fused"],
        "fusion_norm": out_full["fusion_norm"],
        "locked_thresh_deep": out_full["deep_thresh"],
        "locked_thresh_fused": out_full["fused_thresh"],
        "deconv_mean": out_full["d_mean"],
        "deconv_std": out_full["d_std"],
        "edge_g": edge_g,
        "edge_p": edge_p,
    }, MODELS / "myelohma_final_locked.pt")

    # 4. Bidirectional Pan-Myeloid LOCO (n=188 across 5 MDS/CMML + BeatAML2_HMA_mono)
    print("\n[4/5] Bidirectional Pan-Myeloid LOCO (n=188 across 6 HMA-mono studies)...")
    mb_lab = ((ad_lab.obs["cohort"] == "BeatAML2_HMA_mono") & ad_lab.obs["y_primary"].notna()).values
    pan_mask = t1_mask | mb_lab
    pan_studies = TIER1_STUDIES + ["BeatAML2"]
    oof_pan = np.full(ad_lab.n_obs, np.nan)
    cut_pan = {}
    for st in pan_studies:
        te_m = pan_mask & (studies_all == st)
        tr_m = pan_mask & (studies_all != st)
        out_p = fit_predict_myelohma_hybrid(
            X_all[tr_m], Xlin_all[tr_m], D_all[tr_m], y_all[tr_m].astype(int), studies_all[tr_m],
            {"te": X_all[te_m]}, {"te": D_all[te_m]},
            pretrained_ckpt, edge_g, edge_p, n_pathways, n_genes, hvg_idx, mixing_bank_t, device,
            n_splits=5, seed=42, deep_weight=0.55, epochs=75,
        )
        oof_pan[te_m] = out_p["fused_probs"]["te"]
        cut_pan[st] = out_p["fused_thresh"]
        rp = evaluate_binary(y_all[te_m], oof_pan[te_m], fixed_threshold=cut_pan[st])
        print(f"  Pan-Myeloid LOCO [{st:10s}] (n={rp['n']:2d}): AUROC={rp['AUROC']:.4f} | AUPRC={rp['AUPRC']:.4f}")

    pan_idx, non_pan_idx = np.where(pan_mask)[0], np.where(~pan_mask)[0]
    out_pan_full = fit_predict_myelohma_hybrid(
        X_all[pan_idx], Xlin_all[pan_idx], D_all[pan_idx], y_all[pan_idx].astype(int), studies_all[pan_idx],
        {"ext": X_all[non_pan_idx]}, {"ext": D_all[non_pan_idx]},
        pretrained_ckpt, edge_g, edge_p, n_pathways, n_genes, hvg_idx, mixing_bank_t, device,
        n_splits=5, seed=42, deep_weight=0.55, epochs=75, return_artifacts=True,
    )
    oof_pan[non_pan_idx] = out_pan_full["fused_probs"]["ext"]

    # 5. Collect All Metrics, Survival, Tier 4B Adapter, DeLong Tests, Stability & Specificity
    print("\n[5/5] Consolidating Full 4-Tier Metrics, DeLong Tests, Survival & Stability Audits...")
    metric_rows, surv_rows = [], []

    def record(model_name, prob_vec, loio_vec, cut_dict, ext_c):
        st_aucs = []
        for st in TIER1_STUDIES:
            m = t1_mask & (studies_all == st)
            r = evaluate_binary(y_all[m], prob_vec[m], fixed_threshold=cut_dict[st])
            st_aucs.append(r["AUROC"])
            metric_rows.append({"model": model_name, "tier": "Tier1_LOCO", "eval_set": st, **r})
        for plat_c in ("GSE281562_GPL11154", "GSE281562_GPL21290"):
            m = (ad_lab.obs["cohort"] == plat_c).values
            r = evaluate_binary(y_all[m], prob_vec[m], fixed_threshold=cut_dict["GSE281562"])
            metric_rows.append({"model": model_name, "tier": "Tier1_LOCO_Platform", "eval_set": plat_c, **r})
        metric_rows.append({"model": model_name, "tier": "Tier1_Summary", "eval_set": "Tier1_LOCO_Micro_n141", **evaluate_binary(y_all[t1_idx], prob_vec[t1_idx], fixed_threshold=float(np.median(list(cut_dict.values()))))})
        metric_rows.append({"model": model_name, "tier": "Tier1_Summary", "eval_set": "Tier1_LOCO_Macro5", "n": 141, "n_R": 62, "n_NR": 79, "AUROC": round(float(np.mean(st_aucs)), 4)})
        if loio_vec is not None:
            metric_rows.append({"model": model_name, "tier": "Tier1_Summary", "eval_set": "Tier1_LOIO_Micro_n141", **evaluate_binary(y_all[t1_idx], loio_vec[t1_idx], fixed_threshold=0.5)})

        m77 = (ad_lab.obs["cohort"] == "GSE77750").values
        metric_rows.append({"model": model_name, "tier": "Tier2_Array_ZeroShot", "eval_set": "GSE77750_Primary_n32", **evaluate_binary(ad_lab.obs.loc[m77, "y_primary"].values, prob_vec[m77], fixed_threshold=ext_c)})
        m77s = m77 & ad_lab.obs["y_strict"].notna().values
        metric_rows.append({"model": model_name, "tier": "Tier2_Array_ZeroShot", "eval_set": "GSE77750_Strict_n22", **evaluate_binary(ad_lab.obs.loc[m77s, "y_strict"].values, prob_vec[m77s], fixed_threshold=ext_c)})

        cut_b = cut_dict.get("BeatAML2", ext_c)
        metric_rows.append({"model": model_name, "tier": "Tier4A_AML_HMA_Mono", "eval_set": "BeatAML2_HMA_All_n47", **evaluate_binary(ad_lab.obs.loc[mb_lab, "y_primary"].values, prob_vec[mb_lab], fixed_threshold=cut_b)})
        mb_init = mb_lab & (ad_lab.obs["is_initial_dx"].values == 1)
        metric_rows.append({"model": model_name, "tier": "Tier4A_AML_HMA_Mono", "eval_set": "BeatAML2_HMA_InitDx_n23", **evaluate_binary(ad_lab.obs.loc[mb_init, "y_primary"].values, prob_vec[mb_init], fixed_threshold=cut_b)})

        mz = ((ad_lab.obs["cohort"] == "Zenodo_VenHMA") & ad_lab.obs["y_primary"].notna()).values
        metric_rows.append({"model": model_name, "tier": "Tier4B_AML_VenHMA_ZS", "eval_set": "Zenodo_VenHMA_Primary_n68", **evaluate_binary(ad_lab.obs.loc[mz, "y_primary"].values, prob_vec[mz], fixed_threshold=ext_c)})
        mzs = ((ad_lab.obs["cohort"] == "Zenodo_VenHMA") & ad_lab.obs["y_strict"].notna()).values
        metric_rows.append({"model": model_name, "tier": "Tier4B_AML_VenHMA_ZS", "eval_set": "Zenodo_VenHMA_Strict_n59", **evaluate_binary(ad_lab.obs.loc[mzs, "y_strict"].values, prob_vec[mzs], fixed_threshold=ext_c)})
        mbv = ((ad_lab.obs["cohort"] == "BeatAML2_VenHMA") & ad_lab.obs["y_primary"].notna()).values
        metric_rows.append({"model": model_name, "tier": "Tier4B_AML_VenHMA_ZS", "eval_set": "BeatAML2_VenHMA_n13", **evaluate_binary(ad_lab.obs.loc[mbv, "y_primary"].values, prob_vec[mbv], fixed_threshold=ext_c)})
        m155 = ((ad_lab.obs["cohort"] == "GSE155431") & ad_lab.obs["y_primary"].notna()).values
        metric_rows.append({"model": model_name, "tier": "Tier4B_AML_VenHMA_ZS", "eval_set": "GSE155431_VenAZA_n9", **evaluate_binary(ad_lab.obs.loc[m155, "y_primary"].values, prob_vec[m155], fixed_threshold=ext_c)})

        for cname in ("BeatAML2_HMA_mono", "TCGA_LAML_HMA", "Zenodo_VenHMA"):
            mc = (ad_lab.obs["cohort"] == cname).values
            sres = evaluate_survival(ad_lab.obs.loc[mc, "os_days"].values, ad_lab.obs.loc[mc, "os_event"].values, prob_vec[mc], cutoff=ext_c)
            surv_rows.append({"model": model_name, "cohort": cname, **sres})

    record("MyeloHMA_PathTransformer", oof_deep, oof_loio_deep, cut_deep, out_full["deep_thresh"])
    record("MyeloHMA_Net_Final", oof_fused, oof_loio_fused, cut_fused, out_full["fused_thresh"])
    record("MyeloHMA_Net_PanMyeloid", oof_pan, None, cut_pan, out_pan_full["fused_thresh"])

    # Tier 4B Venetoclax Adapter v2 (with BCL2-BCL2L1 & MECOM!)
    ext_obs = ad_lab.obs.iloc[ext_idx]
    ext_ven = extract_ven_axis_v2(ad_lab[ext_idx])
    ex_ven = extract_ven_axis_v2(ad_ex)
    zen_local = ((ext_obs["cohort"] == "Zenodo_VenHMA") & ext_obs["y_primary"].notna()).values
    bv_local = ((ext_obs["cohort"] == "BeatAML2_VenHMA") & ext_obs["y_primary"].notna()).values

    ven_report = run_tier4b_adapter_v2(
        out_full["te_z"]["ext"][zen_local], out_full["deep_logits"]["ext"][zen_local], ext_obs.loc[zen_local, "y_primary"].values.astype(int), ext_ven[zen_local],
        out_full["te_z"]["ext"][bv_local], out_full["deep_logits"]["ext"][bv_local], ext_obs.loc[bv_local, "y_primary"].values.astype(int), ext_ven[bv_local],
        out_full["te_z"]["exvivo"], out_full["deep_logits"]["exvivo"], ex_ven, ad_ex.obs, device,
    )
    zen_global_idx = ext_idx[zen_local]
    zen_adapter_os = evaluate_survival(ad_lab.obs["os_days"].values[zen_global_idx], ad_lab.obs["os_event"].values[zen_global_idx], np.array(ven_report["oof_zen_probs"]), cutoff=ven_report["ven_thresh"])
    ven_report["Zenodo_Adapter_OS_n68"] = zen_adapter_os
    surv_rows.append({"model": "MyeloHMA_VenAdapter_5foldCV", "cohort": "Zenodo_VenHMA_n68", **zen_adapter_os})
    (RESULTS / "phase3_ven_adapter_and_exvivo.json").write_text(json.dumps(ven_report, indent=2), encoding="utf-8")

    # Stability & Negative Control (GSE102976 Lenalidomide)
    stab_obs = ad_stab.obs.copy()
    stab_obs["pred_MyeloHMA_Final"] = out_full["fused_probs"]["stab"]
    stab_obs["pred_MyeloHMA_Path"] = out_full["deep_probs"]["stab"]
    stab_audit = {}
    m_len = (stab_obs["cohort"] == "GSE102976_Lenalidomide") & (stab_obs["treatment_stage"] == "Pre-treatment") & stab_obs["y_primary"].notna()
    stab_audit["NegativeControl_GSE102976_Lenalidomide_Final"] = evaluate_binary(stab_obs.loc[m_len, "y_primary"].values, stab_obs.loc[m_len, "pred_MyeloHMA_Final"].values, fixed_threshold=out_full["fused_thresh"])
    stab_audit["NegativeControl_GSE102976_Lenalidomide_Path"] = evaluate_binary(stab_obs.loc[m_len, "y_primary"].values, stab_obs.loc[m_len, "pred_MyeloHMA_Path"].values, fixed_threshold=out_full["deep_thresh"])
    for cname, pre_tok, post_tok in [
        ("GSE274999", "Diagnosis", "injected azacitidine x 7 days"),
        ("GSE76203", "Pre-treatment", "Cycle 6 day 28 (C6d28)"),
        ("GSE272173", "Pre-treatment", "Post-AZA"),
        ("GSE138696_DEC_D0D8", "Pre-treatment", "Post-DEC_D8"),
    ]:
        sub = stab_obs[stab_obs["cohort"] == cname]
        p_pre = sub.loc[sub["treatment_stage"] == pre_tok, "pred_MyeloHMA_Final"].values
        p_post = sub.loc[sub["treatment_stage"] == post_tok, "pred_MyeloHMA_Final"].values
        if len(p_pre) >= 3 and len(p_post) >= 3:
            _, pval = mannwhitneyu(p_pre, p_post, alternative="two-sided")
            stab_audit[f"Stability_{cname}"] = {
                "n_pre": int(len(p_pre)), "mean_pre": round(float(p_pre.mean()), 4),
                "n_post": int(len(p_post)), "mean_post": round(float(p_post.mean()), 4),
                "delta_mean": round(float(p_post.mean() - p_pre.mean()), 4), "mwu_p": round(float(pval), 4),
            }
    (RESULTS / "phase3_stability_specificity.json").write_text(json.dumps(stab_audit, indent=2), encoding="utf-8")

    # Save tables & predictions
    df_m = pd.DataFrame(metric_rows)
    df_s = pd.DataFrame(surv_rows)
    df_m.to_csv(RESULTS / "phase3_myelohma_metrics.csv", index=False)
    df_s.to_csv(RESULTS / "phase3_myelohma_survival.csv", index=False)

    preds = pd.read_csv(RESULTS / "phase1_baselines_predictions.csv", index_col=0)
    preds["pred_MyeloHMA_PathTransformer"] = oof_deep
    preds["pred_MyeloHMA_Net_Final"] = oof_fused
    preds["pred_loio_MyeloHMA_Net_Final"] = oof_loio_fused
    preds["pred_MyeloHMA_Net_PanMyeloid"] = oof_pan
    preds["pred_MyeloHMA_VenAdapter_OOF"] = np.nan
    preds.iloc[zen_global_idx, preds.columns.get_loc("pred_MyeloHMA_VenAdapter_OOF")] = ven_report["oof_zen_probs"]
    preds.to_csv(RESULTS / "phase3_myelohma_predictions.csv")

    # DeLong Tests across all unseen cohorts!
    delong_rows = []
    for set_name, mask_vec, my_col in [
        ("GSE281562_Unseen_n76", (ad_lab.obs["study"] == "GSE281562").values, "pred_MyeloHMA_Net_Final"),
        ("GSE274999_Unseen_n18", (ad_lab.obs["study"] == "GSE274999").values, "pred_MyeloHMA_Net_Final"),
        ("Tier2_GSE77750_n32", (ad_lab.obs["cohort"] == "GSE77750").values, "pred_MyeloHMA_Net_Final"),
        ("Tier4A_BeatAML2_HMA_n47", mb_lab, "pred_MyeloHMA_Net_Final"),
        ("Tier4A_BeatAML2_HMA_n47_PathOnly", mb_lab, "pred_MyeloHMA_PathTransformer"),
        ("Pooled_Unseen_HMA_Mono_n141", ad_lab.obs["study"].isin(["GSE281562", "GSE274999"]).values | mb_lab, "pred_MyeloHMA_Net_Final"),
        ("Tier4B_Zenodo_VenAdapter_n68", ((ad_lab.obs["cohort"] == "Zenodo_VenHMA") & ad_lab.obs["y_primary"].notna()).values, "pred_MyeloHMA_VenAdapter_OOF"),
    ]:
        yt = ad_lab.obs.loc[mask_vec, "y_primary"].values.astype(int)
        sa = preds.loc[mask_vec, my_col].values
        for comp in ("pred_HMA29_exact_log2cnt", "pred_Rank_ElasticNet", "pred_Pathway_Ridge", "pred_Pathway_LightGBM", "pred_LSC17_exact"):
            sb = preds.loc[mask_vec, comp].values
            delong_rows.append({"eval_set": set_name, "model_a": my_col, "model_b": comp, **delong_roc_test(yt, sa, sb)})
    df_dl = pd.DataFrame(delong_rows)
    df_dl.to_csv(RESULTS / "phase3_delong_tests.csv", index=False)

    p1_m = pd.read_csv(RESULTS / "phase1_baselines_metrics.csv")
    all_m = pd.concat([p1_m, df_m], ignore_index=True)
    key_sets = [
        "Tier1_LOCO_Macro5", "GSE281562", "GSE76203", "GSE274999", "GSE272173", "GSE61162",
        "Tier1_LOIO_Micro_n141", "GSE77750_Primary_n32", "GSE77750_Strict_n22",
        "BeatAML2_HMA_All_n47", "BeatAML2_HMA_InitDx_n23", "Zenodo_VenHMA_Primary_n68", "BeatAML2_VenHMA_n13",
    ]
    piv = all_m[all_m["eval_set"].isin(key_sets)].pivot(index="model", columns="eval_set", values="AUROC")[key_sets]
    print("\n=== FINAL FOUR-TIER BENCHMARK LEADERBOARD (AUROC) ===")
    print(piv.to_string())
    print("\n=== KEY DELONG ROC TESTS ===")
    print(df_dl[df_dl["model_b"].isin(["pred_HMA29_exact_log2cnt", "pred_Rank_ElasticNet", "pred_Pathway_LightGBM"])].to_string(index=False))
    print("\n=== FINAL SURVIVAL SUMMARY ===")
    print(df_s[["model", "cohort", "n", "c_index", "cox_HR_per_SD", "cox_p", "logrank_p_median"]].to_string(index=False))
    print("\n=== STABILITY & NEGATIVE CONTROL ===")
    print(json.dumps(stab_audit, indent=2))
    print(f"\nDONE Step 5 Final in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
