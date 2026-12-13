#!/usr/bin/env python3
"""
MyeloHMA-Net Single-Sample Zero-Leakage Inference CLI Tool
==========================================================
Predicts hypomethylating agent (HMA: azacitidine / decitabine) treatment response
probability for a SINGLE patient (or batch of independent patients) strictly from
one sample's transcriptome — ZERO cohort statistics, ZERO ComBat/z-score leakage,
and completely scale-invariant across RNA-seq counts, TPM/FPKM, and Microarray!

Outputs for each patient:
  1. Calibrated HMA response probability (`MyeloHMA-Net` Final + `PathTransformer` stream)
  2. Ensemble epistemic uncertainty (SD across 5-fold locked models)
  3. Clinical call using the locked training threshold (`Responder-like` vs `Resistant-like`)
  4. Single-sample GSE116256 Bone Marrow Microenvironment Deconvolution (HSPC purity,
     Monocytic burden, Lymphoid/T-NK fraction, log2 LSC-vs-Mono ratio)
  5. Patient-specific top 5 Pro-Sensitivity & top 5 Resistance biological pathways
     computed via Signed Pathway-Token Integrated Gradients
  6. AML HMA+Venetoclax Companion Apoptosis Axis readout (BCL2, MCL1, BCL2L1/BCL-xL,
     MECOM, BCL2-MCL1, BCL2-BCL2L1 rank quantiles)

Usage:
  python scripts/predict_single_patient.py --input examples/sample_patient.csv --output report.json
  python scripts/predict_single_patient.py --input cohort.tsv --assay Microarray --output results.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import nnls
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from myelohma_model import MyeloHMANet
from phase0b_deconv_and_pathways import BM_LINEAGES, select_marker_indices

PROC = ROOT / "data" / "processed"
NONSEQ = ROOT / "data" / "non_sequencing"
MODELS = ROOT / "models"


def build_symbol_mapper() -> dict:
    """Build HGNC canonical symbol / previous-symbol / unique-alias / Ensembl mapper."""
    hgnc_path = NONSEQ / "gene_annotations" / "hgnc_complete_set.txt"
    df = pd.read_csv(hgnc_path, sep="\t", low_memory=False)
    pc = df[(df["status"] == "Approved") & (df["locus_group"] == "protein-coding gene")].copy()
    approved = set(pc["symbol"].dropna().astype(str))
    sym_map = {s: s for s in approved}
    ens_map = {}
    prev_map, alias_cnt, alias_map = {}, {}, {}

    for _, row in pc.iterrows():
        sym = str(row["symbol"])
        eid = row.get("ensembl_gene_id")
        if pd.notna(eid) and str(eid).startswith("ENSG"):
            ens_map[str(eid).split(".")[0]] = sym
        ps = row.get("prev_symbol")
        if pd.notna(ps):
            for tok in str(ps).split("|"):
                tok = tok.strip()
                if tok and tok not in approved:
                    prev_map[tok] = sym
        al = row.get("alias_symbol")
        if pd.notna(al):
            for tok in str(al).split("|"):
                tok = tok.strip()
                if tok and tok not in approved and tok not in prev_map:
                    alias_cnt[tok] = alias_cnt.get(tok, 0) + 1
                    alias_map[tok] = sym

    sym_map.update(prev_map)
    for tok, sym in alias_map.items():
        if alias_cnt[tok] == 1 and tok not in sym_map:
            sym_map[tok] = sym
    return {"symbol": sym_map, "ensembl": ens_map}


def preprocess_single_sample(
    raw_series: pd.Series,
    canonical_genes: list,
    mappers: dict,
    sig_bm: np.ndarray,
    bm_markers: np.ndarray,
    assay: str = "auto",
):
    """
    Strictly single-sample preprocessing matching Phase 0 & Phase 0b bit-for-bit:
      1. Map gene IDs (HGNC symbols, aliases, or Ensembl IDs) to 17,192 canonical genes.
      2. Compute single-sample Rank-Quantile in [0, 1] across canonical genes.
      3. Compute single-sample NNLS BM Deconvolution (12 GSE116256 lineages + 4 summary ratios = 16 dims).
    """
    idx_str = [str(g).strip() for g in raw_series.index]
    is_ens = sum(g.startswith("ENSG") for g in idx_str[:200]) > len(idx_str[:200]) * 0.5
    smap = mappers["ensembl"] if is_ens else mappers["symbol"]

    mapped_vals = {}
    for g_raw, val in zip(idx_str, raw_series.values):
        if pd.isna(val):
            continue
        key = g_raw.split(".")[0] if is_ens else g_raw
        cg = smap.get(key) or (None if is_ens else smap.get(key.upper()))
        if cg is not None:
            mapped_vals[cg] = mapped_vals.get(cg, 0.0) + float(val)

    n_genes = len(canonical_genes)
    v = np.full(n_genes, np.nan, dtype=np.float64)
    n_matched = 0
    for i, g in enumerate(canonical_genes):
        if g in mapped_vals:
            v[i] = mapped_vals[g]
            n_matched += 1
    coverage = n_matched / n_genes
    if n_matched < 500:
        raise ValueError(f"Only {n_matched}/{n_genes} canonical protein-coding genes matched. Check gene ID column.")

    nan_mask = np.isnan(v)
    if nan_mask.any():
        v = np.where(nan_mask, np.nanmedian(v), v)

    max_v = float(np.nanmax(v))
    is_linear_counts = (assay == "RNA-seq" and max_v > 50.0) or (assay == "auto" and max_v > 50.0)

    if is_linear_counts:
        s = float(np.sum(np.clip(v, 0.0, None)))
        lin_cpm = np.clip(v, 0.0, None) * (1e6 / max(s, 1.0))
        lv = np.log2(lin_cpm + 1.0)
        detected_scale = "Linear Counts / TPM (converted to CPM + log2(CPM+1))"
    else:
        lv = v.copy()
        v_lin = np.power(2.0, np.clip(lv - np.min(lv), 0.0, 20.0)) - 1.0
        lin_cpm = v_lin * (1e6 / max(float(v_lin.sum()), 1.0))
        detected_scale = "Log2 / Microarray / VST scale"

    r = rankdata(lv, method="average")
    x_rank = ((r - 1.0) / max(n_genes - 1, 1)).astype(np.float32)

    # Single-sample NNLS Bone Marrow Deconvolution (12 GSE116256 lineages)
    A_bm = sig_bm[:, bm_markers].T.astype(np.float64)
    w_bm, _ = nnls(A_bm, lin_cpm[bm_markers])
    w_sum = float(w_bm.sum())
    fracs = (w_bm / w_sum).astype(np.float32) if w_sum > 0 else np.full(len(BM_LINEAGES), 1.0 / len(BM_LINEAGES), dtype=np.float32)

    idx_hsc = BM_LINEAGES.index("HSC_HSPC")
    idx_prog = BM_LINEAGES.index("Prog")
    idx_gmp = BM_LINEAGES.index("GMP")
    idx_pm = BM_LINEAGES.index("ProMono")
    idx_mono = BM_LINEAGES.index("Mono_Myeloid")
    idx_t = BM_LINEAGES.index("T_cell")
    idx_ctl = BM_LINEAGES.index("CTL_CD8")
    idx_nk = BM_LINEAGES.index("NK_cell")

    hspc_purity = float(fracs[idx_hsc] + fracs[idx_prog] + fracs[idx_gmp])
    mono_burden = float(fracs[idx_pm] + fracs[idx_mono])
    lsc_vs_mono = float(np.log2((fracs[idx_hsc] + fracs[idx_prog] + 0.01) / (mono_burden + 0.01)))
    lymph_tnk = float(fracs[idx_t] + fracs[idx_ctl] + fracs[idx_nk])

    # Exact 16-column feature vector matching `get_valid_deconv_cols()` (12 BM lineages + 4 summary features)
    deconv_vec = np.concatenate([fracs, np.array([hspc_purity, mono_burden, lsc_vs_mono, lymph_tnk], dtype=np.float32)])
    deconv_dict = {f"bm_{l}": round(float(fracs[i]), 4) for i, l in enumerate(BM_LINEAGES)}
    deconv_dict.update({
        "HSPC_purity": round(hspc_purity, 4),
        "Mono_burden": round(mono_burden, 4),
        "log2_LSC_vs_Mono": round(lsc_vs_mono, 4),
        "Lymphoid_TNK": round(lymph_tnk, 4),
    })
    return x_rank, deconv_vec, deconv_dict, coverage, detected_scale


def apply_cal(logit: float, a: float, b: float) -> float:
    z = np.clip(a * logit + b, -30.0, 30.0)
    return float(1.0 / (1.0 + np.exp(-z)))


def predict_patient(
    x_rank: np.ndarray,
    deconv_vec: np.ndarray,
    members: list,
    ckpt: dict,
    canonical_genes: list,
    pathway_names: list,
    device: torch.device,
) -> dict:
    d_mean = ckpt["deconv_mean"].astype(np.float32)
    d_std = ckpt["deconv_std"].astype(np.float32)
    d_s = (deconv_vec - d_mean) / d_std

    xt = torch.from_numpy(x_rank[None, :]).to(device)
    dt = torch.from_numpy(d_s[None, :]).to(device)

    member_logits = []
    ig_acc = np.zeros(len(pathway_names), dtype=np.float64)

    for m in members:
        with torch.no_grad():
            logit_m, _, _ = m(xt, deconv=dt)
            member_logits.append(float(logit_m.item()))

            # Signed Pathway-Token Integrated Gradients for individualized pathway explanation
            x_c = (xt - 0.5) * 2.0
            p_target = m.tokenizer(x_c) + m.tokenizer.path_id_emb
            p_base = m.tokenizer.path_id_emb.expand(1, -1, -1)
            d_tok = m.deconv_proj(dt).unsqueeze(1)
            cls_t = m.cls_token.expand(1, 1, -1)

        ig_m = torch.zeros(len(pathway_names), device=device)
        steps = 6
        for alpha in np.linspace(1.0 / steps, 1.0, steps):
            pt = (p_base + float(alpha) * (p_target - p_base)).detach().requires_grad_(True)
            seq = torch.cat([cls_t, d_tok, pt], dim=1)
            for blk in m.blocks:
                seq, _ = blk(seq, need_weights=False)
            seq = m.final_norm(seq)
            cls_o, path_o = seq[:, 0, :], seq[:, 2:, :]
            pw_l = F.softmax(m.pool_attn(path_o).squeeze(-1), dim=-1)
            pp = torch.bmm(pw_l.unsqueeze(1), path_o).squeeze(1)
            z = m.latent_proj(torch.cat([cls_o, pp], dim=-1))
            zn = F.normalize(z, p=2, dim=-1)
            lg = m.classify(zn)
            grads = torch.autograd.grad(lg.sum(), pt)[0]
            ig_m += (grads * (p_target - p_base)).sum(dim=-1).squeeze(0).detach() / steps
        ig_acc += ig_m.cpu().numpy() / len(members)

    deep_logit = float(np.mean(member_logits))
    a_d, b_d = ckpt["cal_deep"]
    prob_deep = apply_cal(deep_logit, a_d, b_d)
    member_probs = [apply_cal(ml, a_d, b_d) for ml in member_logits]
    ens_sd = float(np.std(member_probs))

    # Purity-Augmented Convex Gene Residual + Standardized Fusion
    hvg_idx = np.array(ckpt["hvg_idx"], dtype=np.int64)
    wr = ckpt["wide_res"]
    x_hvg_s = (x_rank[hvg_idx] - wr["scaler_mean"]) / wr["scaler_scale"]
    wide_logit = float(np.dot(x_hvg_s, wr["coef"]) + wr["intercept"])

    fn = ckpt["fusion_norm"]
    fused_logit = fn["deep_weight"] * ((deep_logit - fn["d_m"]) / fn["d_s"]) + (1.0 - fn["deep_weight"]) * ((wide_logit - fn["w_m"]) / fn["w_s"])
    a_f, b_f = ckpt["cal_fused"]
    prob_fused = apply_cal(fused_logit, a_f, b_f)

    th_f = float(ckpt["locked_thresh_fused"])
    th_d = float(ckpt["locked_thresh_deep"])
    if prob_fused >= th_f + 0.05:
        call = "Responder-like (High Confidence)"
    elif prob_fused >= th_f:
        call = "Responder-like (Borderline)"
    elif prob_fused >= th_f - 0.05:
        call = "Resistant-like (Borderline)"
    else:
        call = "Resistant-like (High Confidence)"

    order = np.argsort(ig_acc)
    top_resist = [{"pathway": pathway_names[i], "ig_contribution": round(float(ig_acc[i]), 5)} for i in order[:5]]
    top_sens = [{"pathway": pathway_names[i], "ig_contribution": round(float(ig_acc[i]), 5)} for i in order[::-1][:5]]

    g2i = {g: i for i, g in enumerate(canonical_genes)}
    def gr(g):
        return round(float(x_rank[g2i[g]]), 4) if g in g2i else None

    bcl2, mcl1, bcl2l1, mecom = gr("BCL2"), gr("MCL1"), gr("BCL2L1"), gr("MECOM")
    ven_axis = {
        "BCL2_rank": bcl2,
        "MCL1_rank": mcl1,
        "BCL2L1_BCLxL_rank": bcl2l1,
        "MECOM_EVI1_rank": mecom,
        "BCL2_minus_MCL1": round(bcl2 - mcl1, 4) if (bcl2 is not None and mcl1 is not None) else None,
        "BCL2_minus_BCL2L1": round(bcl2 - bcl2l1, 4) if (bcl2 is not None and bcl2l1 is not None) else None,
        "clinical_note": "For AML HMA+Venetoclax regimens, low BCL2-BCL2L1 / low BCL2-MCL1 or elevated MECOM (>0.80) indicates Venetoclax resistance risk.",
    }

    return {
        "MyeloHMA_Net_Final_prob": round(prob_fused, 4),
        "MyeloHMA_PathTransformer_prob": round(prob_deep, 4),
        "ensemble_uncertainty_SD": round(ens_sd, 4),
        "locked_threshold_Final": round(th_f, 4),
        "locked_threshold_PathTransformer": round(th_d, 4),
        "predicted_class": call,
        "top_5_pro_sensitivity_pathways": top_sens,
        "top_5_resistance_pathways": top_resist,
        "aml_venetoclax_apoptosis_axis": ven_axis,
    }


def main():
    parser = argparse.ArgumentParser(description="MyeloHMA-Net Single-Sample Pan-Myeloid HMA Response Predictor")
    parser.add_argument("--input", required=True, help="CSV or TSV file: first column = gene symbol/Ensembl ID, remaining columns = sample(s)")
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    parser.add_argument("--assay", default="auto", choices=["auto", "RNA-seq", "Microarray"], help="Assay hint (default: auto-detect linear vs log2)")
    parser.add_argument("--model", default=str(MODELS / "myelohma_final_locked.pt"), help="Path to locked MyeloHMA-Net checkpoint")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    args = parser.parse_args()

    inp = Path(args.input)
    sep = "\t" if inp.suffix.lower() in (".tsv", ".txt") else ","
    df = pd.read_csv(inp, sep=sep, index_col=0)
    if df.shape[1] == 0:
        raise ValueError("Input table must have gene IDs in the first column and >= 1 sample expression column.")

    canonical_genes = json.loads((PROC / "canonical_genes.json").read_text(encoding="utf-8"))
    tok_payload = json.loads((PROC / "pathway_tokens.json").read_text(encoding="utf-8"))
    pathway_names = tok_payload["token_names"]
    ref_npz = np.load(PROC / "bm_deconv_reference.npz", allow_pickle=True)
    sig_bm = ref_npz["sig_bm"]
    bm_markers = select_marker_indices(sig_bm, top_k_per_type=120)
    mappers = build_symbol_mapper()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)

    members = []
    for st in ckpt["member_states"]:
        m = MyeloHMANet(
            ckpt["edge_g"], ckpt["edge_p"], len(pathway_names), len(canonical_genes),
            deconv_dim=len(ckpt["deconv_mean"]), k_sub=4, d_model=48, n_layers=2, n_heads=4, dropout=0.30, use_deconv=True,
        ).to(device)
        m.load_state_dict(st)
        m.eval()
        members.append(m)

    reports = {}
    for col in df.columns:
        x_rank, d_vec, d_dict, cov, scale_info = preprocess_single_sample(
            df[col], canonical_genes, mappers, sig_bm, bm_markers, assay=args.assay
        )
        pred = predict_patient(x_rank, d_vec, members, ckpt, canonical_genes, pathway_names, device)
        reports[str(col)] = {
            "sample_id": str(col),
            "canonical_gene_coverage_pct": round(cov * 100.0, 2),
            "detected_input_scale": scale_info,
            "prediction": pred,
            "bm_microenvironment_deconvolution": d_dict,
        }
        print(f"\n=== Sample: {col} (Gene Coverage: {cov*100:.1f}%, {scale_info}) ===")
        print(f"  MyeloHMA-Net Final Prob      : {pred['MyeloHMA_Net_Final_prob']:.4f}  (Locked Cutoff: {pred['locked_threshold_Final']:.4f})")
        print(f"  MyeloHMA-PathTransformer Prob: {pred['MyeloHMA_PathTransformer_prob']:.4f}  (Ensemble SD: +/-{pred['ensemble_uncertainty_SD']:.4f})")
        print(f"  Clinical Call                : {pred['predicted_class']}")
        print(f"  BM Deconvolution             : HSPC={d_dict['HSPC_purity']:.3f} | Mono={d_dict['Mono_burden']:.3f} | Lymph/T-NK={d_dict['Lymphoid_TNK']:.3f} | log2(LSC/Mono)={d_dict['log2_LSC_vs_Mono']:+.2f}")
        print(f"  Top Pro-Sensitivity Pathway  : {pred['top_5_pro_sensitivity_pathways'][0]['pathway']} ({pred['top_5_pro_sensitivity_pathways'][0]['ig_contribution']:+.4f})")
        print(f"  Top Resistance Pathway       : {pred['top_5_resistance_pathways'][0]['pathway']} ({pred['top_5_resistance_pathways'][0]['ig_contribution']:+.4f})")
        va = pred["aml_venetoclax_apoptosis_axis"]
        print(f"  Ven-HMA Apoptosis Axis       : BCL2-MCL1={va['BCL2_minus_MCL1']} | BCL2-BCL2L1={va['BCL2_minus_BCL2L1']} | MECOM={va['MECOM_EVI1_rank']}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"\nSaved full JSON report -> {out_path}")


if __name__ == "__main__":
    main()
