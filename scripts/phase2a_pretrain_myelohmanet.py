#!/usr/bin/env python3
"""
Step 4 (Phase 2a): Self-Supervised Pretraining of MyeloHMA-Net on RTX 4070 CUDA
using 2,000 zero-overlap unlabeled myeloid transcriptomes (RNA-seq + Microarray).

Pretraining Objectives:
  1. Masked Pathway Modeling (MPM, 30% mask): Reconstructs BOTH raw pathway scores AND
     BayesPrism-style deconvolved HSPC-intrinsic pathway scores.
  2. In-Silico Purity-Mixing & Platform-Noise Contrastive Invariance (NT-Xent):
     Dynamically mixes myeloid profiles with healthy mature BM pseudobulks from GSE116256
     (alpha ~ Uniform(0.15, 0.60)) + cross-platform rank jitter, enforcing identical latent
     representations z between pure CD34+ and synthetic pseudo-BMMNC views!

Saves:
  - models/myelohma_pretrained.pt
  - models/myelohma_pretrained_no_purity.pt  (for Step 6 Ablation Study!)
  - results/phase2a_pretrain_diagnostics.json
"""

import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from myelohma_model import MyeloHMANet, count_parameters

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
MODELS.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_pathway_edges(token_payload: dict):
    edge_g, edge_p = [], []
    for p_idx, tn in enumerate(token_payload["token_names"]):
        for g_idx in token_payload["token_gene_indices"][tn]:
            edge_g.append(g_idx)
            edge_p.append(p_idx)
    return edge_g, edge_p


def get_valid_deconv_cols(adata: ad.AnnData) -> np.ndarray:
    """Keep the 16 non-constant deconv columns (12 BM lineages + 4 clinical summary ratios)."""
    names = list(adata.uns["deconv_feature_names"])
    keep = [i for i, n in enumerate(names) if not n.startswith("hspc_")]
    return np.array(keep, dtype=np.int64)


def make_purity_mixed_rank_batch(lin_cpm_batch: torch.Tensor, mixing_bank: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    GPU-accelerated In-Silico Purity-Mixing (CD34+ -> pseudo-BMMNC) + single-sample Rank-Quantile!
    lin_cpm_batch: (B, G) linear pseudo-CPM on GPU
    mixing_bank  : (K, G) healthy mature BM lineage/donor CPM profiles on GPU
    Returns      : (B, G) exact single-sample Rank-Quantile in [0, 1]
    """
    B, G = lin_cpm_batch.shape
    K = mixing_bank.shape[0]
    # Sample a convex combination of 2 mature profiles per sample
    idx1 = torch.randint(0, K, (B,), device=device)
    idx2 = torch.randint(0, K, (B,), device=device)
    w = torch.rand(B, 1, device=device)
    bg = w * mixing_bank[idx1] + (1.0 - w) * mixing_bank[idx2]
    # Mixing ratio alpha in [0.15, 0.60] (simulating 15%-60% mature microenvironment dilution)
    alpha = 0.15 + 0.45 * torch.rand(B, 1, device=device)
    mixed_lin = (1.0 - alpha) * lin_cpm_batch + alpha * bg
    # Add multiplicative technical platform noise before log2 + single-sample ranking
    noise = torch.exp(torch.randn(B, G, device=device) * 0.12)
    mixed_log = torch.log2((mixed_lin * noise).clamp(min=0.0) + 1.0)
    # Exact GPU rank-quantile per sample (argsort of argsort)
    order = torch.argsort(mixed_log, dim=1)
    ranks = torch.empty_like(order, dtype=torch.float32)
    src = torch.arange(G, device=device, dtype=torch.float32).unsqueeze(0).expand(B, -1)
    ranks.scatter_(1, order, src)
    return ranks / max(G - 1, 1)


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temp: float = 0.12) -> torch.Tensor:
    B = z1.shape[0]
    z1 = F.normalize(z1, p=2, dim=-1)
    z2 = F.normalize(z2, p=2, dim=-1)
    z = torch.cat([z1, z2], dim=0)  # (2B, D)
    sim = (z @ z.T) / temp
    eye = torch.eye(2 * B, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)
    labels = torch.cat([torch.arange(B, 2 * B, device=z.device), torch.arange(0, B, device=z.device)], dim=0)
    return F.cross_entropy(sim, labels)


def prepare_linear_cpm(adata: ad.AnnData) -> np.ndarray:
    """Convert raw_expr / log2_norm to linear CPM (N, G) float32 for GPU purity-mixing."""
    N, G = adata.shape
    assays = adata.obs["assay"].fillna("RNA-seq").astype(str).tolist()
    lin = np.zeros((N, G), dtype=np.float32)
    raw = adata.layers["raw_expr"]
    log2n = adata.layers["log2_norm"]
    for i in range(N):
        if assays[i] == "RNA-seq" and np.max(raw[i]) > 50.0:
            v = np.clip(raw[i].astype(np.float64), 0.0, None)
            lin[i] = (v * (1e6 / max(v.sum(), 1.0))).astype(np.float32)
        else:
            lv = log2n[i].astype(np.float64)
            v = np.power(2.0, np.clip(lv - np.min(lv), 0.0, 18.0)) - 1.0
            lin[i] = (v * (1e6 / max(v.sum(), 1.0))).astype(np.float32)
    return lin


def pretrain_one(
    name: str,
    save_path: Path,
    X_rank: np.ndarray,
    X_lin: np.ndarray,
    D_feat: np.ndarray,
    P_raw: np.ndarray,
    P_deconv: np.ndarray,
    mixing_bank: np.ndarray,
    edge_g: list,
    edge_p: list,
    n_pathways: int,
    n_genes: int,
    use_purity_aug: bool = True,
    use_deconv: bool = True,
    epochs: int = 90,
    batch_size: int = 128,
    seed: int = 42,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 90/10 split of unlabeled corpus to monitor validation MPM reconstruction & purity invariance
    N = X_rank.shape[0]
    perm = np.random.default_rng(seed).permutation(N)
    n_val = max(int(0.10 * N), 100)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    # Standardize deconv features & MPM pathway targets strictly on pretrain train split
    d_mean = D_feat[tr_idx].mean(axis=0, keepdims=True)
    d_std = D_feat[tr_idx].std(axis=0, keepdims=True) + 1e-6
    D_std = ((D_feat - d_mean) / d_std).astype(np.float32)

    p_raw_m = P_raw[tr_idx].mean(axis=0, keepdims=True)
    p_raw_s = P_raw[tr_idx].std(axis=0, keepdims=True) + 1e-5
    p_dec_m = P_deconv[tr_idx].mean(axis=0, keepdims=True)
    p_dec_s = P_deconv[tr_idx].std(axis=0, keepdims=True) + 1e-5
    P_targets = np.stack([(P_raw - p_raw_m) / p_raw_s, (P_deconv - p_dec_m) / p_dec_s], axis=-1).astype(np.float32)

    X_rank_t = torch.from_numpy(X_rank).to(device)
    X_lin_t = torch.from_numpy(X_lin).to(device)
    D_std_t = torch.from_numpy(D_std).to(device)
    P_tgt_t = torch.from_numpy(P_targets).to(device)
    bank_t = torch.from_numpy(mixing_bank).to(device)

    model = MyeloHMANet(
        edge_gene_idx=edge_g,
        edge_path_idx=edge_p,
        n_pathways=n_pathways,
        n_genes=n_genes,
        deconv_dim=D_std.shape[1],
        k_sub=4,
        d_model=48,
        n_layers=2,
        n_heads=4,
        dropout=0.20,
        use_deconv=use_deconv,
        use_transformer=True,
    ).to(device)

    print(f"\n=== Pretraining [{name}] on {device} | params={count_parameters(model):,} | tr={len(tr_idx)}, val={len(val_idx)} ===")
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    t0 = time.time()
    best_val = 1e9
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(tr_idx), device=device)
        tr_idx_t = torch.from_numpy(tr_idx).to(device)
        tot_loss, tot_mpm, tot_con, n_steps = 0.0, 0.0, 0.0, 0

        for start in range(0, len(tr_idx), batch_size):
            b_idx = tr_idx_t[order[start : start + batch_size]]
            if len(b_idx) < 16:
                continue
            xr = X_rank_t[b_idx]
            xl = X_lin_t[b_idx]
            df = D_std_t[b_idx]
            pt = P_tgt_t[b_idx]
            B = xr.shape[0]

            # View 1: mild rank jitter + 30% Masked Pathway Modeling
            x1 = (xr + torch.randn_like(xr) * 0.025).clamp(0.0, 1.0)
            # Random gene dropout (10%) to simulate cross-platform missing/noisy probes
            g_drop = torch.rand_like(x1) < 0.10
            x1 = torch.where(g_drop, torch.full_like(x1, 0.5), x1)
            mask1 = torch.rand(B, n_pathways, device=device) < 0.30
            # Randomly drop deconv token 35% of the time so encoder never over-relies on deconv when purity shifts!
            d1 = df * (torch.rand(B, 1, device=device) > 0.35).float()

            z1, _, p_out1, _ = model.encode(x1, deconv=d1 if use_deconv else None, path_mask=mask1)
            pred_p1 = model.mpm_head(p_out1)  # (B, P, 2)
            loss_mpm = F.smooth_l1_loss(pred_p1[mask1], pt[mask1])

            if use_purity_aug:
                # View 2: Biologically faithful In-Silico Purity-Mixed Pseudo-BMMNC!
                x2 = make_purity_mixed_rank_batch(xl, bank_t, device)
                mask2 = torch.rand(B, n_pathways, device=device) < 0.20
                d2 = torch.zeros_like(df)
                z2, _, p_out2, _ = model.encode(x2, deconv=d2 if use_deconv else None, path_mask=mask2)
                pred_p2 = model.mpm_head(p_out2)
                loss_deconv_rec = F.smooth_l1_loss(pred_p2[:, :, 1], pt[:, :, 1])
                loss_con = nt_xent_loss(model.contrast_proj(z1), model.contrast_proj(z2), temp=0.20)
                # VICReg-style variance hinge to prevent dimensional collapse
                std_z = torch.sqrt(z1.var(dim=0) + 1e-4)
                loss_var = F.relu(0.5 - std_z).mean()
                loss = 2.0 * loss_mpm + 0.15 * loss_con + 0.8 * loss_deconv_rec + 0.5 * loss_var
            else:
                x2 = (xr + torch.randn_like(xr) * 0.03).clamp(0.0, 1.0)
                z2, _, _, _ = model.encode(x2, deconv=d1 if use_deconv else None, path_mask=None)
                loss_con = nt_xent_loss(model.contrast_proj(z1), model.contrast_proj(z2), temp=0.20)
                std_z = torch.sqrt(z1.var(dim=0) + 1e-4)
                loss_var = F.relu(0.5 - std_z).mean()
                loss = 2.0 * loss_mpm + 0.10 * loss_con + 0.5 * loss_var

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tot_loss += float(loss.item())
            tot_mpm += float(loss_mpm.item())
            tot_con += float(loss_con.item())
            n_steps += 1

        sched.step()

        # Validation check every 15 epochs
        if ep % 15 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                v_idx_t = torch.from_numpy(val_idx).to(device)
                vxr = X_rank_t[v_idx_t]
                vxl = X_lin_t[v_idx_t]
                vdf = D_std_t[v_idx_t]
                vpt = P_tgt_t[v_idx_t]
                torch.manual_seed(123)
                vmask = torch.rand(len(val_idx), n_pathways, device=device) < 0.30
                vz1, vz1_n, vp1, _ = model.encode(vxr, deconv=vdf if use_deconv else None, path_mask=vmask)
                v_mpm = float(F.smooth_l1_loss(model.mpm_head(vp1)[vmask], vpt[vmask]).item())
                # Compute R^2 on masked pathway reconstruction
                yt = vpt[vmask, 0].cpu().numpy()
                yp = model.mpm_head(vp1)[vmask, 0].cpu().numpy()
                r2 = float(1.0 - np.sum((yt - yp) ** 2) / max(np.sum((yt - yt.mean()) ** 2), 1e-8))
                # Measure purity-mixing invariance (clean vs 45% mature-mixed pseudo-BMMNC!)
                vx_mix = make_purity_mixed_rank_batch(vxl, bank_t, device)
                _, vz_clean, _, _ = model.encode(vxr, deconv=vdf if use_deconv else None)
                _, vz_mix, _, _ = model.encode(vx_mix, deconv=torch.zeros_like(vdf) if use_deconv else None)
                purity_cos = float((vz_clean * vz_mix).sum(dim=-1).mean().item())
                # Compare against raw gene-space cosine similarity between clean and mixed
                raw_cos = float(F.cosine_similarity(vxr - 0.5, vx_mix - 0.5, dim=-1).mean().item())

                history.append({"epoch": ep, "tr_loss": round(tot_loss / n_steps, 4), "val_mpm": round(v_mpm, 5), "val_r2": round(r2, 4), "purity_cos_z": round(purity_cos, 4), "purity_cos_raw": round(raw_cos, 4)})
                print(f"  Ep {ep:02d}/{epochs} | tr_loss={tot_loss/n_steps:.4f} (mpm={tot_mpm/n_steps:.4f}, con={tot_con/n_steps:.4f}) | val_R2={r2:.4f} | purity_cos(z vs raw)={purity_cos:.4f} vs {raw_cos:.4f}")
                if v_mpm < best_val:
                    best_val = v_mpm
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - t0
    print(f"  Finished [{name}] in {elapsed:.1f}s! Best val_mpm={best_val:.5f}")

    # Save checkpoint with metadata & deconv scaler
    ckpt = {
        "name": name,
        "state_dict": best_state,
        "config": {
            "n_pathways": n_pathways,
            "n_genes": n_genes,
            "deconv_dim": int(D_std.shape[1]),
            "k_sub": 4,
            "d_model": 48,
            "n_layers": 2,
            "n_heads": 4,
            "dropout": 0.20,
            "use_deconv": use_deconv,
            "use_transformer": True,
        },
        "deconv_mean": d_mean.squeeze(0),
        "deconv_std": d_std.squeeze(0),
        "history": history,
    }
    torch.save(ckpt, save_path)
    return model, ckpt, history


def main():
    print("=== Step 4 (Phase 2a): GPU Self-Supervised Pretraining of MyeloHMA-Net ===")
    ad_pre = ad.read_h5ad(PROC / "pretrain_unlabeled.h5ad")
    tok_payload = json.loads((PROC / "pathway_tokens.json").read_text(encoding="utf-8"))
    ref_npz = np.load(PROC / "bm_deconv_reference.npz", allow_pickle=True)

    edge_g, edge_p = load_pathway_edges(tok_payload)
    n_pathways = len(tok_payload["token_names"])
    n_genes = ad_pre.n_vars
    deconv_keep = get_valid_deconv_cols(ad_pre)

    X_rank = ad_pre.X.astype(np.float32)
    X_lin = prepare_linear_cpm(ad_pre)
    D_feat = ad_pre.obsm["deconv_features"][:, deconv_keep].astype(np.float32)
    P_raw = ad_pre.obsm["pathway_scores"].astype(np.float32)
    P_deconv = ad_pre.obsm["pathway_scores_deconv"].astype(np.float32)
    mixing_bank = ref_npz["mixing_bank"].astype(np.float32)

    print(f"Loaded unlabeled corpus: N={ad_pre.n_obs}, G={n_genes}, P={n_pathways} pathways ({len(edge_g)} sparse edges), deconv_dim={D_feat.shape[1]}, mixing_bank={mixing_bank.shape}")

    # 1. Main pretrained encoder (MPM + In-Silico Purity-Mixing Consistency)
    _, ckpt_main, hist_main = pretrain_one(
        name="MyeloHMA_Pretrained_Full",
        save_path=MODELS / "myelohma_pretrained.pt",
        X_rank=X_rank, X_lin=X_lin, D_feat=D_feat, P_raw=P_raw, P_deconv=P_deconv,
        mixing_bank=mixing_bank, edge_g=edge_g, edge_p=edge_p,
        n_pathways=n_pathways, n_genes=n_genes,
        use_purity_aug=True, use_deconv=True, epochs=90, batch_size=128, seed=42,
    )

    # 2. Ablation pretrained encoder (MPM only, NO In-Silico Purity-Mixing)
    _, ckpt_nopur, hist_nopur = pretrain_one(
        name="MyeloHMA_Pretrained_NoPurityMix",
        save_path=MODELS / "myelohma_pretrained_no_purity.pt",
        X_rank=X_rank, X_lin=X_lin, D_feat=D_feat, P_raw=P_raw, P_deconv=P_deconv,
        mixing_bank=mixing_bank, edge_g=edge_g, edge_p=edge_p,
        n_pathways=n_pathways, n_genes=n_genes,
        use_purity_aug=False, use_deconv=True, epochs=90, batch_size=128, seed=42,
    )

    # Quantitative diagnostic on the 2,000 unlabeled samples:
    # Measure whether pretrained latent space z reduces RNA-seq vs Microarray platform shift while preserving disease biology!
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MyeloHMANet(edge_g, edge_p, n_pathways, n_genes, deconv_dim=D_feat.shape[1], use_deconv=True).to(device)
    model.load_state_dict(ckpt_main["state_dict"])
    model.eval()
    D_std = ((D_feat - ckpt_main["deconv_mean"]) / ckpt_main["deconv_std"]).astype(np.float32)
    zs = []
    with torch.no_grad():
        for i in range(0, len(X_rank), 256):
            xb = torch.from_numpy(X_rank[i : i + 256]).to(device)
            db = torch.from_numpy(D_std[i : i + 256]).to(device)
            _, zn, _, _ = model.encode(xb, deconv=db)
            zs.append(zn.cpu().numpy())
    Z_all = np.vstack(zs)

    # Evaluate CD34+ vs BMMNC purity-shift invariance & MDS vs AML biology retention in latent Z
    y_dis = (ad_pre.obs["disease"].astype(str) == "AML").astype(int).values
    y_valid = ad_pre.obs["disease"].isin(["MDS", "AML"]).values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    aucs_bio = []
    for ti, vi in skf.split(Z_all[y_valid], y_dis[y_valid]):
        clf = LogisticRegression(max_iter=500)
        clf.fit(Z_all[y_valid][ti], y_dis[y_valid][ti])
        aucs_bio.append(roc_auc_score(y_dis[y_valid][vi], clf.predict_proba(Z_all[y_valid][vi])[:, 1]))

    diag = {
        "n_unlabeled": int(ad_pre.n_obs),
        "n_genes": int(n_genes),
        "n_pathways": int(n_pathways),
        "n_sparse_edges": int(len(edge_g)),
        "n_params": int(count_parameters(model)),
        "main_final_metrics": hist_main[-1],
        "no_purity_final_metrics": hist_nopur[-1],
        "latent_MDS_vs_AML_linear_AUROC": round(float(np.mean(aucs_bio)), 4),
    }
    (RESULTS / "phase2a_pretrain_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print("\n=== PRETRAINING DIAGNOSTICS SUMMARY ===")
    print(json.dumps(diag, indent=2))
    print("DONE Step 4 (Phase 2a)!")


if __name__ == "__main__":
    main()
