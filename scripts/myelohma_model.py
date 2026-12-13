#!/usr/bin/env python3
"""
MyeloHMA-Net Core PyTorch Architecture:
  1. Learnable Signed Sparse Pathway Tokenizer (Gene -> 202 Biological Pathway Tokens):
     Uses a masked sparse edge gather/projection so each pathway learns signed multi-aspect
     sub-projections over ONLY its member genes (preserving opposing pro- vs anti-sensitivity
     directions inside every pathway while cutting parameters ~85x vs dense gene layers).
  2. Lightweight Pre-LN Pathway-Token Transformer Encoder (2 layers, 4 heads, d_model=48):
     Captures cross-pathway nonlinear interactions (Cell Cycle x Epigenetics x Stemness x
     Metabolism x Microenvironment Deconvolution Context) with interpretable attention weights.
  3. Self-Supervised Pretraining Heads:
     - Masked Pathway Modeling (MPM) decoder reconstructing both pathway summaries and
       deconvolved HSPC-intrinsic pathway states
     - Contrastive Projection Head for In-Silico Purity-Mixing (CD34+ <-> BMMNC) invariance
  4. Supervised Domain-Generalized Classification Head:
     - Normalized Cosine / Bottleneck Classifier + Class-Conditional Cross-Domain SupCon
     - Optional Lightweight Residual Adapter for Tier 4B (AML HMA + Venetoclax)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SparsePathwayTokenizer(nn.Module):
    """
    Sparse biologically-informed Gene -> Pathway Tokenizer.
    Each pathway p aggregates ONLY its member genes via K=4 learnable signed projections
    (allowing opposing pro-sensitive and anti-sensitive genes within the same pathway to
    reinforce rather than cancel out), then maps to d_model.
    """

    def __init__(self, edge_gene_idx, edge_path_idx, n_pathways: int, n_genes: int, k_sub: int = 4, d_model: int = 48, dropout: float = 0.15):
        super().__init__()
        self.n_pathways = n_pathways
        self.n_genes = n_genes
        self.k_sub = k_sub
        self.d_model = d_model

        eg = torch.as_tensor(edge_gene_idx, dtype=torch.long)
        ep = torch.as_tensor(edge_path_idx, dtype=torch.long)
        self.register_buffer("edge_gene_idx", eg)
        self.register_buffer("edge_path_idx", ep)

        # Degree normalization per pathway (sqrt(|G_p|) keeps variance O(1) across small & large pathways)
        deg = torch.zeros(n_pathways, dtype=torch.float32)
        deg.index_add_(0, ep, torch.ones_like(ep, dtype=torch.float32))
        self.register_buffer("path_inv_sqrt_deg", 1.0 / torch.sqrt(deg.clamp(min=1.0)))

        # Learnable signed weights per (gene -> pathway) edge across k_sub sub-aspects
        n_edges = len(edge_gene_idx)
        self.edge_weight = nn.Parameter(torch.empty(n_edges, k_sub))
        nn.init.normal_(self.edge_weight, mean=0.0, std=0.5)
        # Initialize aspect 0 near +1.0 (smooth signed mean anchor) while aspects 1..k_sub-1 are random signed
        with torch.no_grad():
            self.edge_weight[:, 0] = 0.8 + 0.2 * torch.randn(n_edges)

        self.path_bias = nn.Parameter(torch.zeros(n_pathways, k_sub))
        self.sub_to_tok = nn.Sequential(
            nn.LayerNorm(k_sub),
            nn.Linear(k_sub, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        # Learnable pathway identity embedding (so Transformer knows which biological pathway each token is)
        self.path_id_emb = nn.Parameter(torch.randn(1, n_pathways, d_model) * 0.02)

    def forward(self, x_centered: torch.Tensor) -> torch.Tensor:
        """
        x_centered: (B, n_genes) centered single-sample Rank-Quantile in [-1, 1]
        Returns: (B, n_pathways, d_model)
        """
        B = x_centered.shape[0]
        # Gather member gene values along all biological edges: (B, n_edges)
        vals = x_centered[:, self.edge_gene_idx]  # (B, E)
        # Weighted signed contributions: (B, E, k_sub)
        contrib = vals.unsqueeze(-1) * self.edge_weight.unsqueeze(0)
        # Scatter-add into pathway buckets: (B, n_pathways, k_sub)
        out = torch.zeros(B, self.n_pathways, self.k_sub, device=x_centered.device, dtype=x_centered.dtype)
        idx = self.edge_path_idx.view(1, -1, 1).expand(B, -1, self.k_sub)
        out.scatter_add_(1, idx, contrib)
        out = out * self.path_inv_sqrt_deg.view(1, -1, 1) + self.path_bias.unsqueeze(0)
        tok = self.sub_to_tok(out)
        return tok


class TransformerBlockWithAttn(nn.Module):
    def __init__(self, d_model: int = 48, n_heads: int = 4, d_ff: int = 96, dropout: float = 0.20):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, need_weights: bool = False):
        h = self.norm1(x)
        attn_out, attn_w = self.attn(h, h, h, need_weights=need_weights, average_attn_weights=True)
        x = x + self.drop1(attn_out)
        x = x + self.ff(self.norm2(x))
        return x, attn_w


class MyeloHMANet(nn.Module):
    """
    Lightweight Biologically-Informed Pathway-Token Transformer for Pan-Myeloid HMA Response.
    """

    def __init__(
        self,
        edge_gene_idx,
        edge_path_idx,
        n_pathways: int,
        n_genes: int,
        deconv_dim: int = 16,
        k_sub: int = 4,
        d_model: int = 48,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.25,
        use_deconv: bool = True,
        use_transformer: bool = True,
    ):
        super().__init__()
        self.n_pathways = n_pathways
        self.n_genes = n_genes
        self.d_model = d_model
        self.use_deconv = use_deconv
        self.use_transformer = use_transformer

        self.tokenizer = SparsePathwayTokenizer(
            edge_gene_idx=edge_gene_idx,
            edge_path_idx=edge_path_idx,
            n_pathways=n_pathways,
            n_genes=n_genes,
            k_sub=k_sub,
            d_model=d_model,
            dropout=dropout * 0.7,
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        if use_deconv:
            self.deconv_proj = nn.Sequential(
                nn.LayerNorm(deconv_dim),
                nn.Linear(deconv_dim, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.LayerNorm(d_model),
            )

        if use_transformer:
            self.blocks = nn.ModuleList([
                TransformerBlockWithAttn(d_model=d_model, n_heads=n_heads, d_ff=d_model * 2, dropout=dropout)
                for _ in range(n_layers)
            ])
        else:
            self.blocks = nn.ModuleList()

        self.final_norm = nn.LayerNorm(d_model)
        # Attention pooling over pathway tokens (gives direct per-pathway importance weights!)
        self.pool_attn = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )
        # Combined patient latent embedding z (CLS + Attention-pooled pathways -> d_model)
        self.latent_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Pretraining heads
        # 1) Masked Pathway Modeling decoder: predicts [raw_pathway_score, deconv_hspc_pathway_score]
        self.mpm_head = nn.Linear(d_model, 2)
        # 2) Contrastive projection head for In-Silico Purity-Mixing invariance
        self.contrast_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Supervised Cosine Classifier (immune to arbitrary logit norm explosion across domains!)
        self.cls_weight = nn.Parameter(torch.empty(1, d_model))
        nn.init.xavier_uniform_(self.cls_weight)
        self.cls_scale = nn.Parameter(torch.tensor(4.0))
        self.cls_bias = nn.Parameter(torch.tensor(0.0))

    def encode(self, x_rank: torch.Tensor, deconv: torch.Tensor = None, path_mask: torch.Tensor = None, return_attn: bool = False):
        """
        x_rank: (B, n_genes) in [0, 1] -> centered to [-1, 1] internally
        deconv: (B, deconv_dim)
        path_mask: optional boolean (B, n_pathways) True where masked for MPM pretraining
        """
        B = x_rank.shape[0]
        x_c = (x_rank - 0.5) * 2.0
        p_toks = self.tokenizer(x_c)  # (B, P, D) without path_id_emb yet

        if path_mask is not None:
            m_tok = self.mask_token.expand(B, self.n_pathways, -1)
            p_toks = torch.where(path_mask.unsqueeze(-1), m_tok, p_toks)
        # Always add pathway identity embedding AFTER masking so Transformer knows which pathway to reconstruct!
        p_toks = p_toks + self.tokenizer.path_id_emb

        cls_t = self.cls_token.expand(B, 1, -1)
        if self.use_deconv and deconv is not None:
            d_tok = self.deconv_proj(deconv).unsqueeze(1)  # (B, 1, D)
            seq = torch.cat([cls_t, d_tok, p_toks], dim=1)
            p_offset = 2
        else:
            seq = torch.cat([cls_t, p_toks], dim=1)
            p_offset = 1

        last_attn = None
        for blk in self.blocks:
            seq, last_attn = blk(seq, need_weights=return_attn)
        seq = self.final_norm(seq)

        cls_out = seq[:, 0, :]                  # (B, D)
        path_out = seq[:, p_offset:, :]         # (B, P, D)

        # Attention pooling over the 202 pathway tokens
        pool_logits = self.pool_attn(path_out).squeeze(-1)  # (B, P)
        pool_weights = F.softmax(pool_logits, dim=-1)       # (B, P)
        path_pooled = torch.bmm(pool_weights.unsqueeze(1), path_out).squeeze(1)  # (B, D)

        z = self.latent_proj(torch.cat([cls_out, path_pooled], dim=-1))  # (B, D)
        z_norm = F.normalize(z, p=2, dim=-1)

        if return_attn:
            return z, z_norm, path_out, pool_weights, last_attn
        return z, z_norm, path_out, pool_weights

    def classify(self, z_norm: torch.Tensor) -> torch.Tensor:
        w_norm = F.normalize(self.cls_weight, p=2, dim=-1)
        logit = (z_norm @ w_norm.T).squeeze(-1) * self.cls_scale.clamp(1.0, 10.0) + self.cls_bias
        return logit

    def forward(self, x_rank: torch.Tensor, deconv: torch.Tensor = None, return_attn: bool = False):
        res = self.encode(x_rank, deconv=deconv, path_mask=None, return_attn=return_attn)
        z, z_norm, path_out, pool_weights = res[:4]
        logit = self.classify(z_norm)
        if return_attn:
            return logit, z_norm, pool_weights, res[4]
        return logit, z_norm, pool_weights


class MyeloHMADualStreamNet(nn.Module):
    """
    Upgraded Dual-Stream (Wide & Deep) MyeloHMA-Net:
      - Deep Stream: Pretrained Pathway-Token Transformer (frozen or ultra-low-LR backbone
        preserving the 2,000-sample purity-invariant myeloid pathway manifold, plus trainable
        pathway attention pooling & latent projection -> z_deep)
      - Wide Stream: Strongly regularized purity-invariant bottleneck over unsupervised myeloid
        HVGs (selected 100% from the unlabeled pretraining corpus -> z_wide)
      - Gated Residual Fusion: Combines z_deep and z_wide in normalized Cosine latent space so
        both pathway-level cross-disease generalization AND gene-level MDS precision are retained!
    """

    def __init__(
        self,
        deep_backbone: MyeloHMANet,
        hvg_indices,
        d_model: int = 48,
        dropout: float = 0.45,
        freeze_transformer: bool = True,
        use_wide: bool = True,
        use_deep: bool = True,
    ):
        super().__init__()
        self.deep = deep_backbone
        self.use_wide = use_wide
        self.use_deep = use_deep
        self.register_buffer("hvg_idx", torch.as_tensor(hvg_indices, dtype=torch.long))
        n_hvg = len(hvg_indices)

        if freeze_transformer:
            for name, p in self.deep.named_parameters():
                if name.startswith(("tokenizer.", "blocks.", "cls_token", "mask_token", "mpm_head", "contrast_proj")):
                    p.requires_grad = False

        if use_wide:
            self.wide_encoder = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(n_hvg, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout * 0.7),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )
            # Initialize wide projection gently so deep pretrained manifold anchors training
            nn.init.xavier_uniform_(self.wide_encoder[1].weight, gain=0.5)
            nn.init.xavier_uniform_(self.wide_encoder[5].weight, gain=0.5)

        # Learnable per-sample gating between Deep Pathway Transformer and Wide HVG stream
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 2, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        # Unified Cosine Classifier on fused normalized latent z
        self.cls_weight = nn.Parameter(torch.empty(1, d_model))
        nn.init.xavier_uniform_(self.cls_weight)
        self.cls_scale = nn.Parameter(torch.tensor(4.0))
        self.cls_bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, x_rank: torch.Tensor, deconv: torch.Tensor = None, return_attn: bool = False):
        res_d = self.deep.encode(x_rank, deconv=deconv if self.deep.use_deconv else None, path_mask=None, return_attn=return_attn)
        _, z_deep_n, _, pool_weights = res_d[:4]

        if self.use_wide and self.use_deep:
            x_hvg = (x_rank[:, self.hvg_idx] - 0.5) * 2.0
            z_wide = self.wide_encoder(x_hvg)
            z_wide_n = F.normalize(z_wide, p=2, dim=-1)
            g = torch.sigmoid(self.gate_net(torch.cat([z_deep_n, z_wide_n], dim=-1)))  # (B, 1)
            z_fused = F.normalize(g * z_deep_n + (1.0 - g) * z_wide_n, p=2, dim=-1)
        elif self.use_wide:
            x_hvg = (x_rank[:, self.hvg_idx] - 0.5) * 2.0
            z_fused = F.normalize(self.wide_encoder(x_hvg), p=2, dim=-1)
        else:
            z_fused = z_deep_n

        w_norm = F.normalize(self.cls_weight, p=2, dim=-1)
        logit = (z_fused @ w_norm.T).squeeze(-1) * self.cls_scale.clamp(1.0, 10.0) + self.cls_bias
        if return_attn:
            return logit, z_fused, pool_weights, res_d[4]
        return logit, z_fused, pool_weights


class VenetoclaxResidualAdapter(nn.Module):
    """
    Tier 4B Lightweight Residual Adapter for AML HMA + Venetoclax:
    Keeps the frozen HMA-sensitivity backbone score + adds a regularized low-capacity
    residual branch over BCL2/MCL1 apoptosis & monocytic differentiation axis + latent z.
    """

    def __init__(self, d_latent: int = 48, d_ven_axis: int = 12):
        super().__init__()
        self.base_scale = nn.Parameter(torch.tensor(0.5))
        self.ven_head = nn.Sequential(
            nn.LayerNorm(d_ven_axis),
            nn.Dropout(0.3),
            nn.Linear(d_ven_axis, 8),
            nn.GELU(),
            nn.Linear(8, 1),
        )
        self.latent_resid = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(d_latent, 1),
        )

    def forward(self, base_logit: torch.Tensor, z_norm: torch.Tensor, ven_feats: torch.Tensor) -> torch.Tensor:
        return self.base_scale * base_logit + self.ven_head(ven_feats).squeeze(-1) + 0.3 * self.latent_resid(z_norm).squeeze(-1)


# ---------------------------------------------------------------------------
# Class-Conditional Domain-Invariant Losses (Immune to Severe Class-Prior Shift!)
# ---------------------------------------------------------------------------
def cross_domain_supcon_loss(z_norm: torch.Tensor, y: torch.Tensor, domains: torch.Tensor, temp: float = 0.15) -> torch.Tensor:
    """
    Class-Conditional Cross-Domain Supervised Contrastive Loss:
    Pulls together same-class samples FROM DIFFERENT COHORTS (upweighting cross-domain positives 2x)
    and pushes apart opposite-class samples regardless of cohort!
    Mathematically immune to severe P(Y|D) label-shift across cohorts (33% vs 68% R rate).
    """
    B = z_norm.shape[0]
    if B < 4:
        return z_norm.new_tensor(0.0)
    sim = (z_norm @ z_norm.T) / temp
    eye = torch.eye(B, device=z_norm.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)

    y_eq = (y.unsqueeze(0) == y.unsqueeze(1)) & (~eye)
    d_diff = (domains.unsqueeze(0) != domains.unsqueeze(1)) & (~eye)
    # Prefer cross-domain same-class positives; fall back to any same-class positive if batch lacks cross-domain pair
    pos_weights = y_eq.float() * (1.0 + 1.5 * d_diff.float())
    valid_anchors = pos_weights.sum(dim=1) > 0
    if not valid_anchors.any():
        return z_norm.new_tensor(0.0)

    log_prob = F.log_softmax(sim, dim=1)
    loss_per_anchor = -(pos_weights * log_prob).sum(dim=1) / pos_weights.sum(dim=1).clamp(min=1e-6)
    return loss_per_anchor[valid_anchors].mean()


def class_conditional_mmd_loss(z_norm: torch.Tensor, y: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
    """
    Class-Conditional Mean/Covariance Alignment (Aligns P(Z | Y=c, D_i) across cohorts
    SEPARATELY for Y=1 and Y=0 — never distorting class priors!).
    """
    loss = z_norm.new_tensor(0.0)
    n_terms = 0
    uniq_d = torch.unique(domains)
    if len(uniq_d) < 2:
        return loss
    for cls_val in (0, 1):
        cls_mask = y == cls_val
        if cls_mask.sum() < 4:
            continue
        means = []
        for d in uniq_d:
            m = cls_mask & (domains == d)
            if m.sum() >= 2:
                means.append(z_norm[m].mean(dim=0))
        if len(means) >= 2:
            M = torch.stack(means, dim=0)
            grand = M.mean(dim=0, keepdim=True)
            loss = loss + ((M - grand) ** 2).mean()
            n_terms += 1
    return loss / max(n_terms, 1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
