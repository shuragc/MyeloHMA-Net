#!/usr/bin/env python3
"""
Step 5 (Phase 2b & Phase 3 - Upgraded Dual-Stream Wide & Deep MyeloHMA-Net):
Combines:
  - Frozen Pretrained Pathway-Token Transformer Backbone (preserving the 2,000-sample
    MPM R^2=0.81 + Purity-Invariance cos=0.989 myeloid pathway manifold without small-sample
    forgetting!) + Trainable Pathway Attention Pooling
  - Strongly Regularized Wide Unsupervised-HVG Residual Stream (top 3,000 myeloid HVGs selected
    100% unsupervised from the 2,000-sample unlabeled pretraining corpus — ZERO label leakage!)
  - Gated Fusion + Cohort/Class-Balanced Loss + Cross-Domain SupCon + Class-Conditional MMD +
    In-Silico Purity-Mixing Augmentation + 5-Fold Deep Ensemble + Temperature Calibration

Evaluates across ALL 4 Tiers + Bidirectional Pan-Myeloid LOCO + Tier 4B Venetoclax Residual Adapter
+ BeatAML2 ex vivo Venetoclax/Cytarabine + Temporal Stability & Lenalidomide Negative Control!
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
    MyeloHMADualStreamNet,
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

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def get_unsupervised_myeloid_hvgs(n_hvg: int = 3000) -> np.ndarray:
    """
    Select top N high-variance myeloid genes STRICTLY from the 2,000-sample UNLABELED
    pretraining corpus (combining RNA-seq & Microarray rank variance so selected genes
    are consistently informative across platforms with ZERO test-label leakage!).
    """
    cache_path = PROC / f"unsupervised_myeloid_hvgs_{n_hvg}.json"
    if cache_path.exists():
        return np.array(json.loads(cache_path.read_text())["indices"], dtype=np.int64)
    ad_pre = ad.read_h5ad(PROC / "pretrain_unlabeled.h5ad")
    m_rna = (ad_pre.obs["assay"] == "RNA-seq").values
    m_arr = (ad_pre.obs["assay"] == "Microarray").values
    # Geometric mean of RNA-seq std and Microarray std ensures cross-platform informative HVGs!
    std_rna = ad_pre.X[m_rna].std(axis=0)
    std_arr = ad_pre.X[m_arr].std(axis=0)
    score = np.sqrt(std_rna * std_arr)
    idx = np.argsort(score)[::-1][:n_hvg]
    idx = np.sort(idx)
    cache_path.write_text(json.dumps({"n_hvg": n_hvg, "indices": idx.tolist(), "genes": [str(ad_pre.var_names[i]) for i in idx]}), encoding="utf-8")
    return idx


def compute_cohort_class_weights(y: np.ndarray, domains: np.ndarray) -> np.ndarray:
    w = np.ones(len(y), dtype=np.float32)
    for d in np.unique(domains):
        dm = domains == d
        n_d = dm.sum()
        cw = 1.0 / np.sqrt(max(n_d, 1.0))
        for c in (0, 1):
            cm = dm & (y == c)
            n_dc = cm.sum()
            if n_dc > 0:
                w[cm] = cw * (0.5 * n_d / n_dc)
    return (w / np.mean(w)).astype(np.float32)


def calibrate_temperature(oof_logits: np.ndarray, y_true: np.ndarray):
    y = y_true.astype(np.float64)
    z = oof_logits.astype(np.float64)

    def nll(params):
        a, b = params
        p = 1.0 / (1.0 + np.exp(-np.clip(a * z + b, -20, 20)))
        eps = 1e-7
        return -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)) + 0.02 * (a - 1.0) ** 2 + 0.02 * b ** 2

    res = minimize(nll, x0=[1.0, 0.0], bounds=[(0.25, 4.0), (-2.5, 2.5)], method="L-BFGS-B")
    a, b = float(res.x[0]), float(res.x[1])
    cal_probs = 1.0 / (1.0 + np.exp(-np.clip(a * z + b, -20, 20)))
    thresh = float(np.clip(find_youden_threshold(y_true, cal_probs), 0.35, 0.65))
    return a, b, thresh


def apply_calibration(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(a * logits + b, -20, 20)))).astype(np.float64)


def train_dual_member(
    X_tr, Xlin_tr, D_tr, y_tr, dom_tr,
    X_val, D_val, y_val, dom_val,
    pretrained_ckpt: dict,
    edge_g, edge_p, n_pathways, n_genes, hvg_idx,
    mixing_bank_t: torch.Tensor,
    device: torch.device,
    seed: int = 42,
    use_pretrained: bool = True,
    use_purity_aug: bool = True,
    align_mode: str = "conditional",
    use_deconv: bool = True,
    use_wide: bool = True,
    use_deep: bool = True,
    freeze_transformer: bool = True,
    epochs: int = 70,
):
    set_seed(seed)
    deep_net = MyeloHMANet(
        edge_gene_idx=edge_g,
        edge_path_idx=edge_p,
        n_pathways=n_pathways,
        n_genes=n_genes,
        deconv_dim=D_tr.shape[1],
        k_sub=4,
        d_model=48,
        n_layers=2,
        n_heads=4,
        dropout=0.25,
        use_deconv=use_deconv,
        use_transformer=True,
    )
    if use_pretrained and pretrained_ckpt is not None:
        own = deep_net.state_dict()
        loaded = {k: v for k, v in pretrained_ckpt["state_dict"].items() if k in own and own[k].shape == v.shape and not k.startswith("cls_")}
        own.update(loaded)
        deep_net.load_state_dict(own, strict=False)

    model = MyeloHMADualStreamNet(
        deep_backbone=deep_net,
        hvg_indices=hvg_idx,
        d_model=48,
        dropout=0.50,
        freeze_transformer=(freeze_transformer and use_pretrained),
        use_wide=use_wide,
        use_deep=use_deep,
    ).to(device)

    n_doms = int(max(dom_tr.max(), 0)) + 1
    dann_disc = None
    if align_mode == "marginal_dann" and n_doms >= 2:
        dann_disc = nn.Sequential(nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, n_doms)).to(device)

    wide_params, other_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("wide_encoder"):
            wide_params.append(p)
        else:
            other_params.append(p)

    # Strong L2 weight decay on Wide HVG encoder (acts like neural ElasticNet/Ridge!)
    param_groups = [
        {"params": wide_params, "lr": 1.2e-3, "weight_decay": 0.25},
        {"params": other_params, "lr": 2.0e-3, "weight_decay": 0.05},
    ]
    if dann_disc is not None:
        param_groups.append({"params": dann_disc.parameters(), "lr": 2e-3, "weight_decay": 0.02})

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
    batch_size = min(56, len(y_tr))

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

            # Augmentation: rank jitter + random gene masking + In-Silico Purity Mixing!
            x_aug = (xb + torch.randn_like(xb) * 0.03).clamp(0.0, 1.0)
            g_drop = torch.rand_like(x_aug) < 0.15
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
                loss = loss_cls + 0.25 * loss_sc + 0.35 * loss_mmd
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

        if ep >= 10 and (ep % 3 == 0 or ep == epochs):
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


def fit_predict_dual_ensemble(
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
    use_wide: bool = True,
    use_deep: bool = True,
    freeze_transformer: bool = True,
    epochs: int = 70,
    return_states: bool = False,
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
    vc = pd.Series(strat_key).value_counts()
    use_strat = strat_key if vc.min() >= n_splits else y_tr
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof_logits = np.zeros(len(y_tr), dtype=np.float64)
    te_logits_acc = {k: np.zeros(len(v), dtype=np.float64) for k, v in X_te_dict.items()}
    te_z_acc = {k: np.zeros((len(v), 48), dtype=np.float64) for k, v in X_te_dict.items()}
    member_states = []

    for fold_k, (ti, vi) in enumerate(skf.split(X_tr, use_strat)):
        model, state = train_dual_member(
            X_tr[ti], Xlin_tr[ti], D_tr_s[ti], y_tr[ti], dom_tr[ti],
            X_tr[vi], D_tr_s[vi], y_tr[vi], dom_tr[vi],
            pretrained_ckpt=pretrained_ckpt,
            edge_g=edge_g, edge_p=edge_p, n_pathways=n_pathways, n_genes=n_genes, hvg_idx=hvg_idx,
            mixing_bank_t=mixing_bank_t, device=device,
            seed=seed + fold_k * 17,
            use_pretrained=use_pretrained,
            use_purity_aug=use_purity_aug,
            align_mode=align_mode,
            use_deconv=use_deconv,
            use_wide=use_wide,
            use_deep=use_deep,
            freeze_transformer=freeze_transformer,
            epochs=epochs,
        )
        if return_states:
            member_states.append(state)

        with torch.no_grad():
            vl, _, _ = model(torch.from_numpy(X_tr[vi]).to(device), deconv=torch.from_numpy(D_tr_s[vi]).to(device) if use_deconv else None)
            oof_logits[vi] = vl.cpu().numpy()

            for k, Xte in X_te_dict.items():
                Dte_s = ((D_te_dict[k] - d_mean) / d_std).astype(np.float32)
                l_parts, z_parts = [], []
                for s0 in range(0, len(Xte), 128):
                    xb = torch.from_numpy(Xte[s0 : s0 + 128]).to(device)
                    db = torch.from_numpy(Dte_s[s0 : s0 + 128]).to(device)
                    lb, zb, _ = model(xb, deconv=db if use_deconv else None)
                    l_parts.append(lb.cpu().numpy())
                    z_parts.append(zb.cpu().numpy())
                te_logits_acc[k] += np.concatenate(l_parts) / n_splits
                te_z_acc[k] += np.vstack(z_parts) / n_splits

    cal_a, cal_b, locked_thresh = calibrate_temperature(oof_logits, y_tr)
    te_probs = {k: apply_calibration(v, cal_a, cal_b) for k, v in te_logits_acc.items()}

    out = {
        "te_probs": te_probs,
        "te_logits": te_logits_acc,
        "te_z": te_z_acc,
        "cal_a": cal_a,
        "cal_b": cal_b,
        "locked_thresh": locked_thresh,
        "d_mean": d_mean.squeeze(0),
        "d_std": d_std.squeeze(0),
    }
    if return_states:
        out["member_states"] = member_states
    return out


def extract_ven_axis_features(adata: ad.AnnData) -> np.ndarray:
    pnames = list(adata.uns["pathway_token_names"])
    p2i = {p: i for i, p in enumerate(pnames)}
    P = adata.obsm["pathway_scores"]
    g2i = {g: i for i, g in enumerate(adata.var_names)}
    X = adata.X

    feats = []
    for g in ("BCL2", "MCL1", "BCL2L1", "BCL2A1", "CD14", "S100A9", "CD34"):
        feats.append(X[:, g2i[g]] if g in g2i else np.full(adata.n_obs, 0.5))
    bcl2 = X[:, g2i["BCL2"]] if "BCL2" in g2i else np.full(adata.n_obs, 0.5)
    mcl1 = X[:, g2i["MCL1"]] if "MCL1" in g2i else np.full(adata.n_obs, 0.5)
    bcl2a1 = X[:, g2i["BCL2A1"]] if "BCL2A1" in g2i else np.full(adata.n_obs, 0.5)
    feats.append(bcl2 - mcl1)
    feats.append(bcl2 - bcl2a1)
    for pn in ("CUSTOM::CUSTOM_BCL2_APOPTOSIS_VEN", "CUSTOM::CUSTOM_MONOCYTIC_DIFF_VEN_RES", "CUSTOM::CUSTOM_LSC17_STEMNESS"):
        feats.append(P[:, p2i[pn]] if pn in p2i else np.zeros(adata.n_obs))
    feats.append(adata.obs["deconv_log2_LSC_vs_Mono"].values.astype(np.float32))
    feats.append(adata.obs["deconv_HSPC_purity"].values.astype(np.float32))
    return np.column_stack(feats).astype(np.float32)


def run_tier4b_ven_adapter(
    z_zen, logits_zen, y_zen, ven_zen,
    z_bv, logits_bv, y_bv, ven_bv,
    z_ex, logits_ex, ven_ex, ex_obs,
    device: torch.device,
):
    print("\n=== Tier 4B: Lightweight BCL2/Monocytic Residual Adapter for AML HMA+Venetoclax ===")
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
        opt = torch.optim.AdamW(adapter.parameters(), lr=5e-3, weight_decay=0.1)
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
            out = adapter(lt_tr, zt_tr, vt_tr)
            loss = F.binary_cross_entropy_with_logits(out, yt_tr, pos_weight=pos_w)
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
            pos_i = np.where(y_zen == 1)[0]
            neg_i = np.where(y_zen == 0)[0]
            n_neg_s = max(2, min(len(neg_i) - 3, int(round(n_shot * len(neg_i) / n_zen))))
            n_pos_s = n_shot - n_neg_s
            tr_i = np.concatenate([rng.choice(pos_i, n_pos_s, replace=False), rng.choice(neg_i, n_neg_s, replace=False)])
            te_i = np.setdiff1d(np.arange(n_zen), tr_i)
            p_te = fit_adapter(z_zen[tr_i], logits_zen[tr_i], ven_zen[tr_i], y_zen[tr_i], z_zen[te_i], logits_zen[te_i], ven_zen[te_i], seed=s)
            aucs.append(roc_auc_score(y_zen[te_i], p_te))
        few_shot.append({"n_labeled_AML": n_shot, "mean_AUROC": round(float(np.mean(aucs)), 4), "std_AUROC": round(float(np.std(aucs)), 4)})

    # Check ex vivo drug sensitivity correlation (BeatAML2 probit AUC: lower AUC = higher ex vivo drug sensitivity)
    exvivo_corr = {}
    for drug_col in ("exvivo_Venetoclax_AUC", "exvivo_Cytarabine_AUC"):
        m = ex_obs[drug_col].notna().values
        y_auc = ex_obs.loc[m, drug_col].values
        r_base, p_base = spearmanr(logits_ex[m], y_auc)
        r_ven, p_ven = spearmanr(p_ex_ens[m], y_auc)
        # Also check BCL2-MCL1 direct ex vivo correlation for biological sign reference
        r_bm, p_bm = spearmanr(ven_ex[m, 7], y_auc)  # col 7 is BCL2 - MCL1
        exvivo_corr[drug_col] = {
            "n": int(m.sum()),
            "MyeloHMA_ZeroShot_rho": round(float(r_base), 4),
            "MyeloHMA_ZeroShot_p": round(float(p_base), 5),
            "MyeloHMA_VenAdapter_rho": round(float(r_ven), 4),
            "MyeloHMA_VenAdapter_p": round(float(p_ven), 5),
            "BCL2_minus_MCL1_rho": round(float(r_bm), 4),
            "BCL2_minus_MCL1_p": round(float(p_bm), 5),
        }

    print(f"  Zenodo_VenHMA 5-fold Adapter CV AUROC = {res_zen_cv['AUROC']:.4f} (95%CI {res_zen_cv['CI_lo']:.3f}-{res_zen_cv['CI_hi']:.3f}, p={res_zen_cv['p_MWU']:.5f})")
    print(f"  Zero-Shot Transfer Zenodo->BeatAML2_VenHMA (n=13) AUROC = {res_bv_zs['AUROC']:.4f}")
    print(f"  Few-shot curve: {few_shot}")
    print(f"  BeatAML2 ex vivo correlations: {json.dumps(exvivo_corr, indent=2)}")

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
    print(f"=== Step 5 (Upgraded Dual-Stream Wide & Deep MyeloHMA-Net) on {device} ===")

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
    print(f"Loaded 3,000 unsupervised cross-platform myeloid HVGs (0 label leakage) + pretrained backbone!")

    X_all = ad_lab.X.astype(np.float32)
    Xlin_all = prepare_linear_cpm(ad_lab)
    D_all = ad_lab.obsm["deconv_features"][:, deconv_keep].astype(np.float32)
    y_all = ad_lab.obs["y_primary"].values
    studies_all = ad_lab.obs["study"].astype(str).values
    t1_mask = (ad_lab.obs["tier"] == "Tier1_MDS_RNAseq").values
    t1_idx = np.where(t1_mask)[0]
    ext_idx = np.where(~t1_mask)[0]

    # 1. Strict Tier 1 LOCO-CV
    print("\n[1/5] Strict Tier 1 LOCO-CV (5 Studies, Dual-Stream Wide & Deep Ensemble)...")
    oof_loco_prob = np.full(ad_lab.n_obs, np.nan, dtype=np.float64)
    oof_loco_logit = np.full(ad_lab.n_obs, np.nan, dtype=np.float64)
    loco_cutoffs = {}

    for st in TIER1_STUDIES:
        te_m = t1_mask & (studies_all == st)
        tr_m = t1_mask & (studies_all != st)
        out = fit_predict_dual_ensemble(
            X_all[tr_m], Xlin_all[tr_m], D_all[tr_m], y_all[tr_m].astype(int), studies_all[tr_m],
            {"te": X_all[te_m]}, {"te": D_all[te_m]},
            pretrained_ckpt, edge_g, edge_p, n_pathways, n_genes, hvg_idx, mixing_bank_t, device,
            n_splits=5, seed=42, epochs=70,
        )
        oof_loco_prob[te_m] = out["te_probs"]["te"]
        oof_loco_logit[te_m] = out["te_logits"]["te"]
        loco_cutoffs[st] = out["locked_thresh"]
        res_st = evaluate_binary(y_all[te_m], oof_loco_prob[te_m], fixed_threshold=loco_cutoffs[st])
        print(f"  LOCO [{st:10s}] (n={res_st['n']:2d}): AUROC={res_st['AUROC']:.4f} (95%CI {res_st['CI_lo']:.3f}-{res_st['CI_hi']:.3f}) | AUPRC={res_st['AUPRC']:.4f} | Brier={res_st['Brier']:.4f} | @locked({loco_cutoffs[st]:.2f}) Sens/Spec={res_st['Sens']:.2f}/{res_st['Spec']:.2f}")

    # 2. Strict Leave-One-Institution-Out (LOIO)
    print("\n[2/5] Strict Leave-One-Institution-Out (LOIO)...")
    oof_loio_prob = np.full(ad_lab.n_obs, np.nan, dtype=np.float64)
    for inst, st_list in LOIO_GROUPS.items():
        te_m = t1_mask & np.isin(studies_all, st_list)
        tr_m = t1_mask & (~np.isin(studies_all, st_list))
        out = fit_predict_dual_ensemble(
            X_all[tr_m], Xlin_all[tr_m], D_all[tr_m], y_all[tr_m].astype(int), studies_all[tr_m],
            {"te": X_all[te_m]}, {"te": D_all[te_m]},
            pretrained_ckpt, edge_g, edge_p, n_pathways, n_genes, hvg_idx, mixing_bank_t, device,
            n_splits=5, seed=42, epochs=70,
        )
        oof_loio_prob[te_m] = out["te_probs"]["te"]
        r_i = evaluate_binary(y_all[te_m], oof_loio_prob[te_m], fixed_threshold=out["locked_thresh"])
        print(f"  LOIO [{inst:16s}] (n={r_i['n']:2d}): AUROC={r_i['AUROC']:.4f} | AUPRC={r_i['AUPRC']:.4f}")

    # 3. Locked Tier 1 Ensemble -> Zero-Shot External Tiers 2/3/4/Stability
    print("\n[3/5] Training Locked Tier 1 Ensemble (n=141) -> Zero-Shot External Transfer...")
    X_ex = ad_ex.X.astype(np.float32)
    D_ex = ad_ex.obsm["deconv_features"][:, deconv_keep].astype(np.float32)
    X_stab = ad_stab.X.astype(np.float32)
    D_stab = ad_stab.obsm["deconv_features"][:, deconv_keep].astype(np.float32)

    out_full = fit_predict_dual_ensemble(
        X_all[t1_idx], Xlin_all[t1_idx], D_all[t1_idx], y_all[t1_idx].astype(int), studies_all[t1_idx],
        {"ext": X_all[ext_idx], "exvivo": X_ex, "stab": X_stab},
        {"ext": D_all[ext_idx], "exvivo": D_ex, "stab": D_stab},
        pretrained_ckpt, edge_g, edge_p, n_pathways, n_genes, hvg_idx, mixing_bank_t, device,
        n_splits=5, seed=42, epochs=70, return_states=True,
    )
    oof_loco_prob[ext_idx] = out_full["te_probs"]["ext"]
    oof_loco_logit[ext_idx] = out_full["te_logits"]["ext"]
    ext_thresh = out_full["locked_thresh"]

    torch.save({
        "arch": "MyeloHMADualStreamNet",
        "config": pretrained_ckpt["config"],
        "hvg_idx": hvg_idx.tolist(),
        "member_states": out_full["member_states"],
        "cal_a": out_full["cal_a"],
        "cal_b": out_full["cal_b"],
        "locked_thresh": ext_thresh,
        "deconv_mean": out_full["d_mean"],
        "deconv_std": out_full["d_std"],
        "edge_g": edge_g,
        "edge_p": edge_p,
    }, MODELS / "myelohma_tier1_ensemble.pt")

    # 4. Bidirectional Pan-Myeloid LOCO (5 MDS/CMML + BeatAML2_HMA_mono, n=188)
    print("\n[4/5] Bidirectional Pan-Myeloid LOCO (n=188 across 6 MDS/CMML/AML HMA-mono studies)...")
    mb_lab = ((ad_lab.obs["cohort"] == "BeatAML2_HMA_mono") & ad_lab.obs["y_primary"].notna()).values
    pan_mask = t1_mask | mb_lab
    pan_studies = TIER1_STUDIES + ["BeatAML2"]
    oof_pan_prob = np.full(ad_lab.n_obs, np.nan, dtype=np.float64)
    pan_cutoffs = {}
    for st in pan_studies:
        te_m = pan_mask & (studies_all == st)
        tr_m = pan_mask & (studies_all != st)
        out_p = fit_predict_dual_ensemble(
            X_all[tr_m], Xlin_all[tr_m], D_all[tr_m], y_all[tr_m].astype(int), studies_all[tr_m],
            {"te": X_all[te_m]}, {"te": D_all[te_m]},
            pretrained_ckpt, edge_g, edge_p, n_pathways, n_genes, hvg_idx, mixing_bank_t, device,
            n_splits=5, seed=42, epochs=70,
        )
        oof_pan_prob[te_m] = out_p["te_probs"]["te"]
        pan_cutoffs[st] = out_p["locked_thresh"]
        rp = evaluate_binary(y_all[te_m], oof_pan_prob[te_m], fixed_threshold=pan_cutoffs[st])
        print(f"  Pan-Myeloid LOCO [{st:10s}] (n={rp['n']:2d}): AUROC={rp['AUROC']:.4f} | AUPRC={rp['AUPRC']:.4f}")

    pan_idx = np.where(pan_mask)[0]
    non_pan_idx = np.where(~pan_mask)[0]
    out_pan_full = fit_predict_dual_ensemble(
        X_all[pan_idx], Xlin_all[pan_idx], D_all[pan_idx], y_all[pan_idx].astype(int), studies_all[pan_idx],
        {"ext": X_all[non_pan_idx]}, {"ext": D_all[non_pan_idx]},
        pretrained_ckpt, edge_g, edge_p, n_pathways, n_genes, hvg_idx, mixing_bank_t, device,
        n_splits=5, seed=42, epochs=70, return_states=True,
    )
    oof_pan_prob[non_pan_idx] = out_pan_full["te_probs"]["ext"]
    pan_ext_thresh = out_pan_full["locked_thresh"]

    torch.save({
        "arch": "MyeloHMADualStreamNet",
        "config": pretrained_ckpt["config"],
        "hvg_idx": hvg_idx.tolist(),
        "member_states": out_pan_full["member_states"],
        "cal_a": out_pan_full["cal_a"],
        "cal_b": out_pan_full["cal_b"],
        "locked_thresh": pan_ext_thresh,
        "deconv_mean": out_pan_full["d_mean"],
        "deconv_std": out_pan_full["d_std"],
        "edge_g": edge_g,
        "edge_p": edge_p,
    }, MODELS / "myelohma_panmyeloid_ensemble.pt")

    # 5. Collect Full Metrics, Survival, DeLong Tests, Tier 4B Adapter, & Stability/Specificity!
    print("\n[5/5] Computing Full Metrics, Survival, Tier 4B Adapter, & Stability/Specificity...")
    metric_rows, surv_rows = [], []

    def record_all_tiers(model_name, prob_vec, loio_vec, cut_dict, ext_c):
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
        r_mic = evaluate_binary(y_all[t1_idx], prob_vec[t1_idx], fixed_threshold=float(np.median(list(cut_dict.values()))))
        metric_rows.append({"model": model_name, "tier": "Tier1_Summary", "eval_set": "Tier1_LOCO_Micro_n141", **r_mic})
        metric_rows.append({"model": model_name, "tier": "Tier1_Summary", "eval_set": "Tier1_LOCO_Macro5", "n": 141, "n_R": 62, "n_NR": 79, "AUROC": round(float(np.mean(st_aucs)), 4)})
        if loio_vec is not None:
            r_loio = evaluate_binary(y_all[t1_idx], loio_vec[t1_idx], fixed_threshold=0.5)
            metric_rows.append({"model": model_name, "tier": "Tier1_Summary", "eval_set": "Tier1_LOIO_Micro_n141", **r_loio})

        m77 = (ad_lab.obs["cohort"] == "GSE77750").values
        metric_rows.append({"model": model_name, "tier": "Tier2_Array_ZeroShot", "eval_set": "GSE77750_Primary_n32", **evaluate_binary(ad_lab.obs.loc[m77, "y_primary"].values, prob_vec[m77], fixed_threshold=ext_c)})
        m77s = m77 & ad_lab.obs["y_strict"].notna().values
        metric_rows.append({"model": model_name, "tier": "Tier2_Array_ZeroShot", "eval_set": "GSE77750_Strict_n22", **evaluate_binary(ad_lab.obs.loc[m77s, "y_strict"].values, prob_vec[m77s], fixed_threshold=ext_c)})

        mb = ((ad_lab.obs["cohort"] == "BeatAML2_HMA_mono") & ad_lab.obs["y_primary"].notna()).values
        cut_b = cut_dict.get("BeatAML2", ext_c)
        metric_rows.append({"model": model_name, "tier": "Tier4A_AML_HMA_Mono", "eval_set": "BeatAML2_HMA_All_n47", **evaluate_binary(ad_lab.obs.loc[mb, "y_primary"].values, prob_vec[mb], fixed_threshold=cut_b)})
        mb_init = mb & (ad_lab.obs["is_initial_dx"].values == 1)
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

    record_all_tiers("MyeloHMA_Net_Tier1", oof_loco_prob, oof_loio_prob, loco_cutoffs, ext_thresh)
    record_all_tiers("MyeloHMA_Net_PanMyeloid", oof_pan_prob, None, pan_cutoffs, pan_ext_thresh)

    ext_obs = ad_lab.obs.iloc[ext_idx]
    ext_z = out_full["te_z"]["ext"]
    ext_l = out_full["te_logits"]["ext"]
    ext_ven = extract_ven_axis_features(ad_lab[ext_idx])
    ex_ven = extract_ven_axis_features(ad_ex)

    zen_local = ((ext_obs["cohort"] == "Zenodo_VenHMA") & ext_obs["y_primary"].notna()).values
    bv_local = ((ext_obs["cohort"] == "BeatAML2_VenHMA") & ext_obs["y_primary"].notna()).values

    ven_report = run_tier4b_ven_adapter(
        ext_z[zen_local], ext_l[zen_local], ext_obs.loc[zen_local, "y_primary"].values.astype(int), ext_ven[zen_local],
        ext_z[bv_local], ext_l[bv_local], ext_obs.loc[bv_local, "y_primary"].values.astype(int), ext_ven[bv_local],
        out_full["te_z"]["exvivo"], out_full["te_logits"]["exvivo"], ex_ven, ad_ex.obs, device,
    )
    zen_global_idx = ext_idx[zen_local]
    zen_adapter_os = evaluate_survival(
        ad_lab.obs["os_days"].values[zen_global_idx],
        ad_lab.obs["os_event"].values[zen_global_idx],
        np.array(ven_report["oof_zen_probs"]),
        cutoff=ven_report["ven_thresh"],
    )
    ven_report["Zenodo_Adapter_OS_n68"] = zen_adapter_os
    surv_rows.append({"model": "MyeloHMA_VenAdapter_5foldCV", "cohort": "Zenodo_VenHMA_n68", **zen_adapter_os})
    (RESULTS / "phase3_ven_adapter_and_exvivo.json").write_text(json.dumps(ven_report, indent=2), encoding="utf-8")

    # Stability & Negative Control
    stab_probs = out_full["te_probs"]["stab"]
    stab_obs = ad_stab.obs.copy()
    stab_obs["pred_MyeloHMA"] = stab_probs
    stab_audit = {}
    m_len = (stab_obs["cohort"] == "GSE102976_Lenalidomide") & (stab_obs["treatment_stage"] == "Pre-treatment") & stab_obs["y_primary"].notna()
    stab_audit["NegativeControl_GSE102976_Lenalidomide"] = evaluate_binary(
        stab_obs.loc[m_len, "y_primary"].values, stab_obs.loc[m_len, "pred_MyeloHMA"].values, fixed_threshold=ext_thresh
    )
    for cname, pre_tok, post_tok in [
        ("GSE274999", "Diagnosis", "injected azacitidine x 7 days"),
        ("GSE76203", "Pre-treatment", "Cycle 6 day 28 (C6d28)"),
        ("GSE272173", "Pre-treatment", "Post-AZA"),
        ("GSE138696_DEC_D0D8", "Pre-treatment", "Post-DEC_D8"),
    ]:
        sub = stab_obs[stab_obs["cohort"] == cname]
        p_pre = sub.loc[sub["treatment_stage"] == pre_tok, "pred_MyeloHMA"].values
        p_post = sub.loc[sub["treatment_stage"] == post_tok, "pred_MyeloHMA"].values
        if len(p_pre) >= 3 and len(p_post) >= 3:
            _, pval = mannwhitneyu(p_pre, p_post, alternative="two-sided")
            stab_audit[f"Stability_{cname}"] = {
                "n_pre": int(len(p_pre)), "mean_pre": round(float(p_pre.mean()), 4),
                "n_post": int(len(p_post)), "mean_post": round(float(p_post.mean()), 4),
                "delta_mean": round(float(p_post.mean() - p_pre.mean()), 4),
                "mwu_p": round(float(pval), 4),
            }
    (RESULTS / "phase3_stability_specificity.json").write_text(json.dumps(stab_audit, indent=2), encoding="utf-8")

    # Save metrics, survival, predictions & DeLong comparisons vs HMA-29 and Rank_ElasticNet!
    df_m = pd.DataFrame(metric_rows)
    df_s = pd.DataFrame(surv_rows)
    df_m.to_csv(RESULTS / "phase3_myelohma_metrics.csv", index=False)
    df_s.to_csv(RESULTS / "phase3_myelohma_survival.csv", index=False)

    preds_p1 = pd.read_csv(RESULTS / "phase1_baselines_predictions.csv", index_col=0)
    preds_p1["pred_MyeloHMA_Net_Tier1"] = oof_loco_prob
    preds_p1["pred_loio_MyeloHMA_Net_Tier1"] = oof_loio_prob
    preds_p1["pred_MyeloHMA_Net_PanMyeloid"] = oof_pan_prob
    preds_p1["pred_MyeloHMA_VenAdapter_OOF"] = np.nan
    preds_p1.iloc[zen_global_idx, preds_p1.columns.get_loc("pred_MyeloHMA_VenAdapter_OOF")] = ven_report["oof_zen_probs"]
    preds_p1.to_csv(RESULTS / "phase3_myelohma_predictions.csv")

    # Paired DeLong tests on completely unseen cohorts!
    delong_rows = []
    for set_name, mask_vec, y_col, my_col in [
        ("GSE281562_Unseen_n76", (ad_lab.obs["study"] == "GSE281562").values, "y_primary", "pred_MyeloHMA_Net_Tier1"),
        ("GSE274999_Unseen_n18", (ad_lab.obs["study"] == "GSE274999").values, "y_primary", "pred_MyeloHMA_Net_Tier1"),
        ("Pooled_Unseen_MDS_n94", ad_lab.obs["study"].isin(["GSE281562", "GSE274999"]).values, "y_primary", "pred_MyeloHMA_Net_Tier1"),
        ("Tier2_GSE77750_n32", (ad_lab.obs["cohort"] == "GSE77750").values, "y_primary", "pred_MyeloHMA_Net_Tier1"),
        ("Tier4A_BeatAML2_HMA_n47", mb_lab, "y_primary", "pred_MyeloHMA_Net_Tier1"),
        ("Pooled_Unseen_PanMyeloid_n141", ad_lab.obs["study"].isin(["GSE281562", "GSE274999"]).values | mb_lab, "y_primary", "pred_MyeloHMA_Net_Tier1"),
        ("Tier4B_Zenodo_VenAdapter_n68", ((ad_lab.obs["cohort"] == "Zenodo_VenHMA") & ad_lab.obs["y_primary"].notna()).values, "y_primary", "pred_MyeloHMA_VenAdapter_OOF"),
    ]:
        yt = ad_lab.obs.loc[mask_vec, y_col].values.astype(int)
        sa = preds_p1.loc[mask_vec, my_col].values
        for comp in ("pred_HMA29_exact_log2cnt", "pred_Rank_ElasticNet", "pred_Pathway_Ridge", "pred_Pathway_LightGBM", "pred_LSC17_exact"):
            sb = preds_p1.loc[mask_vec, comp].values
            dl = delong_roc_test(yt, sa, sb)
            delong_rows.append({"eval_set": set_name, "model_a": my_col, "model_b": comp, **dl})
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
    print("\n=== FULL FOUR-TIER BENCHMARK LEADERBOARD (PHASE 1 + DUAL-STREAM MYELOHMA-NET) ===")
    print(piv.to_string())
    print("\n=== KEY DELONG ROC TESTS (MyeloHMA-Net vs Baselines on Truly Unseen Cohorts) ===")
    print(df_dl[df_dl["model_b"].isin(["pred_HMA29_exact_log2cnt", "pred_Rank_ElasticNet", "pred_Pathway_LightGBM"])].to_string(index=False))
    print("\n=== MYELOHMA-NET SURVIVAL SUMMARY ===")
    print(df_s[["model", "cohort", "n", "c_index", "cox_HR_per_SD", "cox_p", "logrank_p_median"]].to_string(index=False))
    print(f"\nDONE Step 5 (Upgraded Dual-Stream) in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
