#!/usr/bin/env python3
"""
Step 6 (Phase 4):
  A. Rigorous 7-Variant Component Ablation Study (zero-leakage across Tier 1 LOCO,
     Tier 2 Microarray GSE77750, Tier 3/4A Unsorted BMMNC AML BeatAML2_HMA_mono!)
  B. Pathway-Level Mechanistic Interpretability (Pathway Attention + Signed Integrated
     Gradients comparing MDS vs AML HMA Monotherapy conserved resistance axes + top genes)
  C. Multivariate Clinical & Genomic Independence Analysis (Logistic & Cox PH adjusting for
     Age, BM Blast %, ELN/IPSS-R, TP53, TET2, ASXL1, DNMT3A, NPM1, IDH1/2, RUNX1;
     plus continuous NRI, IDI, and Decision Curve Analysis Net Benefit!)

Saves:
  - results/phase4_ablation_study.csv
  - results/phase4_pathway_attribution.csv
  - results/phase4_cross_disease_mechanisms.json
  - results/phase4_multivariate_independence.json
  - results/phase4_dca_curves.csv
"""

import json
import time
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
import torch.nn.functional as F
from lifelines import CoxPHFitter
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from eval_utils import TIER1_STUDIES, evaluate_binary
from myelohma_model import MyeloHMANet
from phase2a_pretrain_myelohmanet import (
    get_valid_deconv_cols,
    load_pathway_edges,
    prepare_linear_cpm,
)
from phase2b_final_myelohmanet import fit_predict_myelohma_hybrid
from phase2b_train_eval_myelohmanet import get_unsupervised_myeloid_hvgs

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


# ---------------------------------------------------------------------------
# Part A: 7-Variant Component Ablation Study
# ---------------------------------------------------------------------------
def run_ablation_study(ad_lab, pretrained_full, pretrained_nopur, edge_g, edge_p, n_pathways, n_genes, hvg_idx, mixing_bank_t, deconv_keep, device):
    print("\n=== [Part A] Running 7-Variant Zero-Leakage Component Ablation Study ===")
    X_all = ad_lab.X.astype(np.float32)
    Xlin_all = prepare_linear_cpm(ad_lab)
    D_all = ad_lab.obsm["deconv_features"][:, deconv_keep].astype(np.float32)
    y_all = ad_lab.obs["y_primary"].values
    studies_all = ad_lab.obs["study"].astype(str).values
    t1_mask = (ad_lab.obs["tier"] == "Tier1_MDS_RNAseq").values
    t1_idx = np.where(t1_mask)[0]
    m77 = (ad_lab.obs["cohort"] == "GSE77750").values
    m77s = m77 & ad_lab.obs["y_strict"].notna().values
    mb = ((ad_lab.obs["cohort"] == "BeatAML2_HMA_mono") & ad_lab.obs["y_primary"].notna()).values
    mb_init = mb & (ad_lab.obs["is_initial_dx"].values == 1)

    variants = [
        ("1_Full_MyeloHMA_Net", dict(ckpt=pretrained_full, use_pretrained=True, use_purity_aug=True, align_mode="conditional", use_deconv=True, use_wide_residual=True)),
        ("2_PathTransformer_Only", dict(ckpt=pretrained_full, use_pretrained=True, use_purity_aug=True, align_mode="conditional", use_deconv=True, use_wide_residual=False)),
        ("3_No_Pretraining", dict(ckpt=None, use_pretrained=False, use_purity_aug=True, align_mode="conditional", use_deconv=True, use_wide_residual=False)),
        ("4_No_Purity_Mixing", dict(ckpt=pretrained_nopur, use_pretrained=True, use_purity_aug=False, align_mode="conditional", use_deconv=True, use_wide_residual=False)),
        ("5_Marginal_DANN_vs_Cond", dict(ckpt=pretrained_full, use_pretrained=True, use_purity_aug=True, align_mode="marginal_dann", use_deconv=True, use_wide_residual=False)),
        ("6_No_Domain_Alignment", dict(ckpt=pretrained_full, use_pretrained=True, use_purity_aug=True, align_mode="none", use_deconv=True, use_wide_residual=False)),
        ("7_No_Deconvolution", dict(ckpt=pretrained_full, use_pretrained=True, use_purity_aug=True, align_mode="conditional", use_deconv=False, use_wide_residual=False)),
    ]

    rows = []
    for vname, kw in variants:
        ckpt = kw.pop("ckpt")
        oof_t1 = np.full(ad_lab.n_obs, np.nan)
        st_aucs = {}
        for st in TIER1_STUDIES:
            te_m = t1_mask & (studies_all == st)
            tr_m = t1_mask & (studies_all != st)
            out = fit_predict_myelohma_hybrid(
                X_all[tr_m], Xlin_all[tr_m], D_all[tr_m], y_all[tr_m].astype(int), studies_all[tr_m],
                {"te": X_all[te_m]}, {"te": D_all[te_m]},
                ckpt, edge_g, edge_p, n_pathways, n_genes, hvg_idx, mixing_bank_t, device,
                n_splits=5, seed=42, epochs=75, **kw,
            )
            oof_t1[te_m] = out["fused_probs"]["te"]
            st_aucs[st] = evaluate_binary(y_all[te_m], oof_t1[te_m], fixed_threshold=out["fused_thresh"], n_boot=50)["AUROC"]

        # Full Tier 1 -> External Zero-Shot (Tier 2 Array + Tier 3/4A BeatAML2 BMMNC)
        out_ext = fit_predict_myelohma_hybrid(
            X_all[t1_idx], Xlin_all[t1_idx], D_all[t1_idx], y_all[t1_idx].astype(int), studies_all[t1_idx],
            {"g77": X_all[m77], "beat": X_all[mb]},
            {"g77": D_all[m77], "beat": D_all[mb]},
            ckpt, edge_g, edge_p, n_pathways, n_genes, hvg_idx, mixing_bank_t, device,
            n_splits=5, seed=42, epochs=75, **kw,
        )
        ext_th = out_ext["fused_thresh"]
        p77 = out_ext["fused_probs"]["g77"]
        pbeat = out_ext["fused_probs"]["beat"]
        # Map strict GSE77750 & InitDx BeatAML2
        sub_s = ad_lab.obs.loc[m77, "y_strict"].notna().values
        sub_i = (ad_lab.obs.loc[mb, "is_initial_dx"].values == 1)

        r77_p = evaluate_binary(ad_lab.obs.loc[m77, "y_primary"].values, p77, fixed_threshold=ext_th, n_boot=50)
        r77_s = evaluate_binary(ad_lab.obs.loc[m77s, "y_strict"].values, p77[sub_s], fixed_threshold=ext_th, n_boot=50)
        rb_all = evaluate_binary(ad_lab.obs.loc[mb, "y_primary"].values, pbeat, fixed_threshold=ext_th, n_boot=50)
        rb_init = evaluate_binary(ad_lab.obs.loc[mb_init, "y_primary"].values, pbeat[sub_i], fixed_threshold=ext_th, n_boot=50)

        row = {
            "Variant": vname,
            "Tier1_Macro5": round(float(np.mean(list(st_aucs.values()))), 4),
            "GSE281562": st_aucs["GSE281562"],
            "GSE76203": st_aucs["GSE76203"],
            "GSE274999": st_aucs["GSE274999"],
            "GSE272173": st_aucs["GSE272173"],
            "GSE61162": st_aucs["GSE61162"],
            "Tier2_GSE77750_n32": r77_p["AUROC"],
            "Tier2_GSE77750_n22": r77_s["AUROC"],
            "Tier4A_BeatAML2_n47": rb_all["AUROC"],
            "Tier4A_BeatAML2_InitDx_n23": rb_init["AUROC"],
            "Tier2_Brier": r77_p["Brier"],
            "Tier4A_Brier": rb_all["Brier"],
            "Composite_Mean_External": round(float(np.mean([np.mean(list(st_aucs.values())), r77_p["AUROC"], rb_all["AUROC"]])), 4),
        }
        rows.append(row)
        print(f"  {vname:26s} | Macro5={row['Tier1_Macro5']:.4f} | GSE281562={row['GSE281562']:.4f} | Tier2_Arr={row['Tier2_GSE77750_n32']:.4f} | Tier4A_AML={row['Tier4A_BeatAML2_n47']:.4f} | Composite={row['Composite_Mean_External']:.4f}")

    df_abl = pd.DataFrame(rows)
    df_abl.to_csv(RESULTS / "phase4_ablation_study.csv", index=False)
    return df_abl


# ---------------------------------------------------------------------------
# Part B: Pathway-Level Mechanistic Attribution (MDS vs AML Conservation)
# ---------------------------------------------------------------------------
def run_pathway_attribution(ad_lab, tok_payload, deconv_keep, device):
    print("\n=== [Part B] Pathway-Level Mechanistic Attribution (Attention + Signed Integrated Gradients) ===")
    ckpt = torch.load(MODELS / "myelohma_final_locked.pt", map_location="cpu", weights_only=False)
    pnames = tok_payload["token_names"]
    n_p = len(pnames)
    d_mean = ckpt["deconv_mean"].reshape(1, -1)
    d_std = ckpt["deconv_std"].reshape(1, -1)

    # Instantiate all 5 locked ensemble members
    members = []
    for st in ckpt["member_states"]:
        m = MyeloHMANet(
            ckpt["edge_g"], ckpt["edge_p"], n_p, ad_lab.n_vars,
            deconv_dim=len(deconv_keep), k_sub=4, d_model=48, n_layers=2, n_heads=4, dropout=0.30, use_deconv=True,
        ).to(device)
        m.load_state_dict(st)
        m.eval()
        members.append(m)

    def compute_group_attribution(sub_ad):
        X = torch.from_numpy(sub_ad.X.astype(np.float32)).to(device)
        D_raw = sub_ad.obsm["deconv_features"][:, deconv_keep].astype(np.float32)
        D = torch.from_numpy(((D_raw - d_mean) / d_std).astype(np.float32)).to(device)
        B = X.shape[0]

        attn_acc = np.zeros((B, n_p), dtype=np.float64)
        ig_acc = np.zeros((B, n_p), dtype=np.float64)

        for m in members:
            # 1) Attention pooling weights
            with torch.no_grad():
                _, _, pw = m(X, deconv=D)
                attn_acc += pw.cpu().numpy() / len(members)

            # 2) Signed Pathway-Token Integrated Gradients (5 steps along pathway token embeddings -> logit!)
            # Compute token embeddings first, then integrate gradient from zero-baseline token to actual token
            with torch.no_grad():
                x_c = (X - 0.5) * 2.0
                p_toks_target = m.tokenizer(x_c) + m.tokenizer.path_id_emb  # (B, P, D)
                p_toks_base = m.tokenizer.path_id_emb.expand(B, -1, -1)     # neutral pathway identity baseline
                d_tok = m.deconv_proj(D).unsqueeze(1)
                cls_t = m.cls_token.expand(B, 1, -1)

            ig_m = torch.zeros(B, n_p, device=device)
            steps = 6
            for alpha in np.linspace(1.0 / steps, 1.0, steps):
                pt = (p_toks_base + float(alpha) * (p_toks_target - p_toks_base)).detach().requires_grad_(True)
                seq = torch.cat([cls_t, d_tok, pt], dim=1)
                for blk in m.blocks:
                    seq, _ = blk(seq, need_weights=False)
                seq = m.final_norm(seq)
                cls_o = seq[:, 0, :]
                path_o = seq[:, 2:, :]
                pw_l = F.softmax(m.pool_attn(path_o).squeeze(-1), dim=-1)
                pp = torch.bmm(pw_l.unsqueeze(1), path_o).squeeze(1)
                z = m.latent_proj(torch.cat([cls_o, pp], dim=-1))
                zn = F.normalize(z, p=2, dim=-1)
                logit = m.classify(zn)
                grads = torch.autograd.grad(logit.sum(), pt)[0]  # (B, P, D)
                # Signed contribution along (target - baseline)
                ig_m += (grads * (p_toks_target - p_toks_base)).sum(dim=-1).detach() / steps

            ig_acc += ig_m.cpu().numpy() / len(members)
        return attn_acc, ig_acc

    m_mds = (ad_lab.obs["tier"] == "Tier1_MDS_RNAseq").values
    m_aml = ((ad_lab.obs["cohort"] == "BeatAML2_HMA_mono") & ad_lab.obs["y_primary"].notna()).values
    m_ven = ((ad_lab.obs["cohort"] == "Zenodo_VenHMA") & ad_lab.obs["y_primary"].notna()).values

    attn_mds, ig_mds = compute_group_attribution(ad_lab[m_mds])
    attn_aml, ig_aml = compute_group_attribution(ad_lab[m_aml])
    attn_ven, ig_ven = compute_group_attribution(ad_lab[m_ven])

    y_mds = ad_lab.obs.loc[m_mds, "y_primary"].values.astype(int)
    y_aml = ad_lab.obs.loc[m_aml, "y_primary"].values.astype(int)
    y_ven = ad_lab.obs.loc[m_ven, "y_primary"].values.astype(int)

    # Signed differential pathway attribution (mean IG in Responders minus Non-Responders)
    # Plus absolute attribution magnitude (importance)
    df_attr = pd.DataFrame({
        "pathway": pnames,
        "mds_attn_mean": attn_mds.mean(axis=0),
        "aml_attn_mean": attn_aml.mean(axis=0),
        "mds_ig_abs": np.abs(ig_mds).mean(axis=0),
        "aml_ig_abs": np.abs(ig_aml).mean(axis=0),
        "mds_ig_R_minus_NR": ig_mds[y_mds == 1].mean(axis=0) - ig_mds[y_mds == 0].mean(axis=0),
        "aml_ig_R_minus_NR": ig_aml[y_aml == 1].mean(axis=0) - ig_aml[y_aml == 0].mean(axis=0),
        "ven_ig_R_minus_NR": ig_ven[y_ven == 1].mean(axis=0) - ig_ven[y_ven == 0].mean(axis=0),
        "mds_pathway_auc": [roc_auc_score(y_mds, ad_lab[m_mds].obsm["pathway_scores"][:, j]) for j in range(n_p)],
        "aml_pathway_auc": [roc_auc_score(y_aml, ad_lab[m_aml].obsm["pathway_scores"][:, j]) for j in range(n_p)],
        "ven_pathway_auc": [roc_auc_score(y_ven, ad_lab[m_ven].obsm["pathway_scores"][:, j]) for j in range(n_p)],
    })
    df_attr["pan_myeloid_ig_score"] = 0.5 * (df_attr["mds_ig_abs"] / (df_attr["mds_ig_abs"].max() + 1e-8) + df_attr["aml_ig_abs"] / (df_attr["aml_ig_abs"].max() + 1e-8))
    df_attr = df_attr.sort_values("pan_myeloid_ig_score", ascending=False)
    df_attr.to_csv(RESULTS / "phase4_pathway_attribution.csv", index=False)

    # Quantify Cross-Disease Conservation between MDS & AML HMA Monotherapy!
    r_attn, p_attn = spearmanr(df_attr["mds_attn_mean"], df_attr["aml_attn_mean"])
    r_ig_abs, p_ig_abs = spearmanr(df_attr["mds_ig_abs"], df_attr["aml_ig_abs"])
    r_ig_dir, p_ig_dir = spearmanr(df_attr["mds_ig_R_minus_NR"], df_attr["aml_ig_R_minus_NR"])
    r_ven_dir, p_ven_dir = spearmanr(df_attr["mds_ig_R_minus_NR"], df_attr["ven_ig_R_minus_NR"])

    # Also extract Top positive & negative genes from Convex Gene Residual branch!
    hvg_idx = ckpt["hvg_idx"]
    w_coef = ckpt["wide_res"]["coef"]
    hvg_genes = [str(ad_lab.var_names[i]) for i in hvg_idx]
    gene_order = np.argsort(w_coef)
    top_resist_genes = [{"gene": hvg_genes[i], "weight": round(float(w_coef[i]), 5)} for i in gene_order[:15]]
    top_sens_genes = [{"gene": hvg_genes[i], "weight": round(float(w_coef[i]), 5)} for i in gene_order[::-1][:15]]

    mech = {
        "MDS_vs_AML_HMA_mono_conservation": {
            "pathway_attention_spearman_rho": round(float(r_attn), 4), "p": round(float(p_attn), 6),
            "pathway_IG_importance_spearman_rho": round(float(r_ig_abs), 4), "p_ig": round(float(p_ig_abs), 6),
            "pathway_IG_signed_R_vs_NR_rho": round(float(r_ig_dir), 4), "p_dir": round(float(p_ig_dir), 6),
        },
        "MDS_HMA_vs_AML_VenHMA_divergence": {
            "pathway_IG_signed_R_vs_NR_rho": round(float(r_ven_dir), 4), "p": round(float(p_ven_dir), 6),
        },
        "top_15_panmyeloid_pathways": df_attr[["pathway", "mds_ig_abs", "aml_ig_abs", "mds_ig_R_minus_NR", "aml_ig_R_minus_NR", "mds_pathway_auc", "aml_pathway_auc"]].head(15).to_dict(orient="records"),
        "top_15_pro_sensitivity_genes_residual": top_sens_genes,
        "top_15_resistance_genes_residual": top_resist_genes,
    }
    (RESULTS / "phase4_cross_disease_mechanisms.json").write_text(json.dumps(mech, indent=2), encoding="utf-8")

    print(f"  Cross-disease Pathway Conservation (MDS vs AML HMA mono): Attention rho={r_attn:.4f} (p={p_attn:.2e}) | IG magnitude rho={r_ig_abs:.4f} (p={p_ig_abs:.2e}) | Signed R-NR rho={r_ig_dir:.4f} (p={p_ig_dir:.2e})")
    print(f"  Regimen Divergence (MDS HMA mono vs AML Ven-HMA): Signed R-NR rho={r_ven_dir:+.4f} (p={p_ven_dir:.4f})")
    print("  Top 10 Pan-Myeloid Conserved Pathways:")
    for _, r in df_attr.head(10).iterrows():
        print(f"    {r['pathway']:48s} | MDS_IG={r['mds_ig_R_minus_NR']:+.4f} | AML_IG={r['aml_ig_R_minus_NR']:+.4f} | MDS_AUC={r['mds_pathway_auc']:.3f} | AML_AUC={r['aml_pathway_auc']:.3f}")
    return df_attr, mech


# ---------------------------------------------------------------------------
# Part C: Multivariate Clinical & Genomic Independence + NRI / IDI + DCA
# ---------------------------------------------------------------------------
def compute_nri_idi(y_true, p_old, p_new):
    y = np.asarray(y_true, dtype=np.int32)
    po = np.asarray(p_old, dtype=np.float64)
    pn = np.asarray(p_new, dtype=np.float64)
    ev = y == 1
    nev = y == 0
    # Continuous NRI (Pencina et al., Stat Med 2011)
    nri_ev = float((pn[ev] > po[ev]).mean() - (pn[ev] < po[ev]).mean())
    nri_nev = float((pn[nev] < po[nev]).mean() - (pn[nev] > po[nev]).mean())
    nri = nri_ev + nri_nev
    # IDI
    idi = float((pn[ev].mean() - pn[nev].mean()) - (po[ev].mean() - po[nev].mean()))
    return {"continuous_NRI": round(nri, 4), "NRI_events": round(nri_ev, 4), "NRI_nonevents": round(nri_nev, 4), "IDI": round(idi, 4)}


def compute_dca(y_true, prob_dict: dict, thresholds=None) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.round(np.linspace(0.10, 0.85, 31), 3)
    y = np.asarray(y_true, dtype=np.int32)
    n = len(y)
    prev = y.mean()
    rows = []
    for pt in thresholds:
        w = pt / (1.0 - pt)
        row = {"threshold": float(pt), "Treat_All": float(prev - (1.0 - prev) * w), "Treat_None": 0.0}
        for name, p in prob_dict.items():
            pred = np.asarray(p) >= pt
            tp = ((pred == 1) & (y == 1)).sum()
            fp = ((pred == 1) & (y == 0)).sum()
            row[name] = float(tp / n - (fp / n) * w)
        rows.append(row)
    return pd.DataFrame(rows)


def fit_multivariate_logistic(df: pd.DataFrame, y_col: str, score_col: str, cov_cols: list, label: str):
    sub = df[[y_col, score_col] + cov_cols].dropna().copy()
    if len(sub) < 15 or sub[y_col].nunique() < 2:
        return {"label": label, "n": len(sub), "status": "insufficient_n"}
    # Keep non-constant covariates with >= 3 minority events
    kept = []
    for c in cov_cols:
        if sub[c].std() > 1e-6:
            if set(sub[c].unique()).issubset({0.0, 1.0}) and min((sub[c] == 1).sum(), (sub[c] == 0).sum()) < 2:
                continue
            kept.append(c)

    y = sub[y_col].values.astype(int)
    # Standardize continuous features for interpretable OR per SD
    X_df = sub[[score_col] + kept].copy()
    for c in X_df.columns:
        if not set(X_df[c].unique()).issubset({0.0, 1.0}):
            X_df[c] = (X_df[c] - X_df[c].mean()) / (X_df[c].std() + 1e-6)

    # Statsmodels GLM Binomial (falls back to regularized Logit if quasi-separation occurs)
    X_sm = sm.add_constant(X_df)
    try:
        res = sm.Logit(y, X_sm).fit(disp=False, maxiter=200)
        or_val = float(np.exp(res.params[score_col]))
        ci = np.exp(res.conf_int().loc[score_col].values)
        p_val = float(res.pvalues[score_col])
        all_coefs = {
            c: {"OR": round(float(np.exp(res.params[c])), 3), "p": round(float(res.pvalues[c]), 5)}
            for c in X_df.columns
        }
    except Exception:
        res = sm.Logit(y, X_sm).fit_regularized(alpha=0.1, disp=False)
        or_val = float(np.exp(res.params[score_col]))
        ci = [np.nan, np.nan]
        p_val = np.nan
        all_coefs = {c: {"OR": round(float(np.exp(res.params[c])), 3)} for c in X_df.columns}

    # Cross-validated incremental value (Clinical+Mutation alone vs Clinical+Mutation + MyeloHMA Score!)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_base, oof_comb = np.zeros(len(y)), np.zeros(len(y))
    X_base = X_df[kept].values if kept else np.zeros((len(y), 1))
    X_comb = X_df[[score_col] + kept].values
    for ti, vi in skf.split(X_comb, y):
        c1 = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)
        c1.fit(X_base[ti], y[ti])
        oof_base[vi] = c1.predict_proba(X_base[vi])[:, 1]
        c2 = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)
        c2.fit(X_comb[ti], y[ti])
        oof_comb[vi] = c2.predict_proba(X_comb[vi])[:, 1]

    auc_base = float(roc_auc_score(y, oof_base))
    auc_comb = float(roc_auc_score(y, oof_comb))
    nri_idi = compute_nri_idi(y, oof_base, oof_comb)

    return {
        "label": label,
        "n": int(len(sub)),
        "events_R": int(y.sum()),
        "covariates_adjusted": kept,
        "score_OR_per_SD": round(or_val, 3),
        "score_CI95": [round(float(ci[0]), 3) if np.isfinite(ci[0]) else None, round(float(ci[1]), 3) if np.isfinite(ci[1]) else None],
        "score_multivar_p": round(p_val, 5) if np.isfinite(p_val) else None,
        "CV_AUROC_ClinMut_only": round(auc_base, 4),
        "CV_AUROC_ClinMut_plus_Model": round(auc_comb, 4),
        "delta_AUROC": round(auc_comb - auc_base, 4),
        **nri_idi,
        "all_covariate_ORs": all_coefs,
    }


def fit_multivariate_cox(df: pd.DataFrame, score_col: str, cov_cols: list, label: str):
    sub = df[["os_days", "os_event", score_col] + cov_cols].dropna().copy()
    sub = sub[sub["os_days"] > 0]
    if len(sub) < 15 or sub["os_event"].sum() < 5:
        return {"label": label, "n": len(sub), "status": "insufficient_n"}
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
    return {
        "label": label,
        "n": int(len(sub)),
        "deaths": int(sub["os_event"].sum()),
        "covariates_adjusted": kept,
        "score_HR_per_SD": round(hr, 3),
        "score_CI95": [round(float(ci[0]), 3), round(float(ci[1]), 3)],
        "score_multivar_cox_p": round(p, 5),
        "concordance": round(float(cph.concordance_index_), 4),
    }


def run_multivariate_and_dca(ad_lab):
    print("\n=== [Part C] Multivariate Clinical/Genomic Independence & Decision Curve Analysis ===")
    preds = pd.read_csv(RESULTS / "phase3_myelohma_predictions.csv", index_col=0)
    obs = ad_lab.obs.copy()
    for c in preds.columns:
        if c.startswith("pred_"):
            obs[c] = preds[c]

    results = {}

    # 1. Pooled MDS/CMML with Somatic Mutations (GSE76203 SuppTable7 + GSE272173)
    g76_mut_path = ROOT / "data" / "non_sequencing" / "clinical_metadata" / "hma29_curated" / "GSE76203_mutation.xlsx"
    if g76_mut_path.exists():
        import re as _re
        df_m76 = pd.read_excel(g76_mut_path, sheet_name="Supplementary Table 7", header=None)
        cur_pd, pd_muts = None, {}
        for _, row in df_m76.iterrows():
            v1 = str(row[1]).strip() if pd.notna(row[1]) else ""
            if _re.match(r"^PD\d+$", v1):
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
            m_pd = _re.search(r"(PD\d+)", str(obs.at[sid, "patient_id"]))
            if m_pd and m_pd.group(1) in pd_muts:
                gset = pd_muts[m_pd.group(1)]
                for mg in ("TET2", "ASXL1", "TP53", "DNMT3A", "SRSF2", "RUNX1", "IDH1", "IDH2", "U2AF1", "NRAS"):
                    col = f"mut_{mg}"
                    if col in obs.columns:
                        obs.at[sid, col] = 1.0 if mg in gset else 0.0

    m_mds_mut = obs["study"].isin(["GSE76203", "GSE272173"]) & obs["y_primary"].notna()
    results["MDS_GSE76203_GSE272173_Logistic"] = fit_multivariate_logistic(
        obs[m_mds_mut], "y_primary", "pred_MyeloHMA_Net_Final",
        ["mut_TET2", "mut_ASXL1", "mut_TP53", "mut_DNMT3A", "mut_SRSF2", "mut_RUNX1", "deconv_HSPC_purity"],
        "MDS/CMML (GSE76203+GSE272173) adj. for somatic mutations + HSPC purity",
    )

    # 2. BeatAML2 HMA Monotherapy (Response n=47 & OS n=95)
    obs["eln_adverse"] = obs["eln2017"].astype(str).str.contains("Adverse", case=False, na=False).astype(float)
    obs["mut_IDH12"] = ((obs["mut_IDH1"].fillna(0) > 0) | (obs["mut_IDH2"].fillna(0) > 0)).astype(float)
    m_b_resp = (obs["cohort"] == "BeatAML2_HMA_mono") & obs["y_primary"].notna()
    results["BeatAML2_HMA_Response_Logistic_PathTransformer"] = fit_multivariate_logistic(
        obs[m_b_resp], "y_primary", "pred_MyeloHMA_PathTransformer",
        ["age", "eln_adverse", "mut_TP53", "mut_TET2", "mut_ASXL1", "mut_DNMT3A", "mut_NPM1", "mut_IDH12", "mut_RUNX1"],
        "BeatAML2 AML HMA Monotherapy Response (adj. Age, ELN Adverse, 7 driver mutations)",
    )
    results["BeatAML2_HMA_Response_Logistic_Final"] = fit_multivariate_logistic(
        obs[m_b_resp], "y_primary", "pred_MyeloHMA_Net_Final",
        ["age", "eln_adverse", "mut_TP53", "mut_TET2", "mut_ASXL1", "mut_DNMT3A", "mut_NPM1", "mut_IDH12", "mut_RUNX1"],
        "BeatAML2 AML HMA Monotherapy Response (MyeloHMA-Net Final, adj. Age, ELN, mutations)",
    )
    m_b_os = obs["cohort"] == "BeatAML2_HMA_mono"
    results["BeatAML2_HMA_OS_Cox"] = fit_multivariate_cox(
        obs[m_b_os], "pred_MyeloHMA_PathTransformer",
        ["age", "eln_adverse", "mut_TP53", "mut_ASXL1", "mut_NPM1", "mut_IDH12", "mut_RUNX1"],
        "BeatAML2 AML HMA Monotherapy OS (n=95, adj. Age, ELN Adverse, mutations)",
    )

    # 3. Zenodo_VenHMA (AML HMA + Venetoclax Response n=68 & OS n=68)
    m_z = (obs["cohort"] == "Zenodo_VenHMA") & obs["y_primary"].notna()
    results["Zenodo_VenHMA_Response_Logistic"] = fit_multivariate_logistic(
        obs[m_z], "y_primary", "pred_MyeloHMA_VenAdapter_OOF",
        ["bm_blast", "mut_TP53", "mut_NPM1", "mut_IDH12", "mut_ASXL1", "mut_DNMT3A", "mut_RUNX1", "mut_FLT3"],
        "Zenodo AML HMA+Venetoclax Response (n=68, adj. BM Blast % + 7 Mayo/ELN driver mutations)",
    )
    results["Zenodo_VenHMA_OS_Cox"] = fit_multivariate_cox(
        obs[m_z], "pred_MyeloHMA_VenAdapter_OOF",
        ["bm_blast", "mut_TP53", "mut_NPM1", "mut_IDH12", "mut_ASXL1", "mut_DNMT3A", "mut_RUNX1", "mut_FLT3"],
        "Zenodo AML HMA+Venetoclax OS (n=68, adj. BM Blast % + 7 Mayo/ELN driver mutations)",
    )

    (RESULTS / "phase4_multivariate_independence.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Decision Curve Analysis (DCA) on Pooled Tier 1 LOCO (n=141), Tier 2 Array (n=32), Tier 4A BeatAML2 (n=47), Tier 4B Zenodo (n=68)
    dca_frames = []
    for cname, mask, col_my in [
        ("Tier1_LOCO_n141", (obs["tier"] == "Tier1_MDS_RNAseq").values, "pred_MyeloHMA_Net_Final"),
        ("Tier2_GSE77750_n32", (obs["cohort"] == "GSE77750").values, "pred_MyeloHMA_Net_Final"),
        ("Tier4A_BeatAML2_n47", m_b_resp.values, "pred_MyeloHMA_PathTransformer"),
        ("Tier4B_Zenodo_n68", m_z.values, "pred_MyeloHMA_VenAdapter_OOF"),
    ]:
        yt = obs.loc[mask, "y_primary"].values.astype(int)
        # Convert HMA29 raw score to sigmoid-scaled prob using its published RNA/Array cutoff for fair DCA display
        cut_h = 0.5338 if "GSE77750" in cname else 0.717
        p_hma29 = 1.0 / (1.0 + np.exp(-3.0 * (obs.loc[mask, "pred_HMA29_exact_log2cnt"].values - cut_h)))
        df_d = compute_dca(yt, {
            "MyeloHMA_Net": obs.loc[mask, col_my].values,
            "Rank_ElasticNet": obs.loc[mask, "pred_Rank_ElasticNet"].values,
            "HMA29_Published": p_hma29,
        })
        df_d["cohort"] = cname
        dca_frames.append(df_d)
    pd.concat(dca_frames, ignore_index=True).to_csv(RESULTS / "phase4_dca_curves.csv", index=False)

    for k, v in results.items():
        print(f"  [{k}] n={v.get('n')} | OR/HR={v.get('score_OR_per_SD', v.get('score_HR_per_SD'))} (p={v.get('score_multivar_p', v.get('score_multivar_cox_p'))}) | ClinMut_AUC={v.get('CV_AUROC_ClinMut_only')} -> +Model={v.get('CV_AUROC_ClinMut_plus_Model')} (NRI={v.get('continuous_NRI')}, IDI={v.get('IDI')})")
    return results


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Step 6 (Phase 4): Ablation Study, Pathway Attribution & Multivariate Independence on {device} ===")

    ad_lab = ad.read_h5ad(PROC / "labeled_cohorts.h5ad")
    tok_payload = json.loads((PROC / "pathway_tokens.json").read_text(encoding="utf-8"))
    ref_npz = np.load(PROC / "bm_deconv_reference.npz", allow_pickle=True)
    pretrained_full = torch.load(MODELS / "myelohma_pretrained.pt", map_location="cpu", weights_only=False)
    pretrained_nopur = torch.load(MODELS / "myelohma_pretrained_no_purity.pt", map_location="cpu", weights_only=False)

    edge_g, edge_p = load_pathway_edges(tok_payload)
    n_pathways = len(tok_payload["token_names"])
    n_genes = ad_lab.n_vars
    deconv_keep = get_valid_deconv_cols(ad_lab)
    hvg_idx = get_unsupervised_myeloid_hvgs(n_hvg=3000)
    mixing_bank_t = torch.from_numpy(ref_npz["mixing_bank"].astype(np.float32)).to(device)

    run_ablation_study(ad_lab, pretrained_full, pretrained_nopur, edge_g, edge_p, n_pathways, n_genes, hvg_idx, mixing_bank_t, deconv_keep, device)
    run_pathway_attribution(ad_lab, tok_payload, deconv_keep, device)
    run_multivariate_and_dca(ad_lab)
    print(f"\nDONE Step 6 (Phase 4) in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
