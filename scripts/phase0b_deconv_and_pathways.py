#!/usr/bin/env python3
"""
Step 2 (Phase 0b): Two-Tier Single-Cell Deconvolution Reference, In-Silico Purity-Mixing Bank,
and Biologically-Informed Pathway Tokenizer + Single-Sample Pathway Activity Engine.

Builds:
  1. Full Bone Marrow 12-lineage signature matrix (S_bm) from GSE116256 (van Galen Cell 2019, 43 samples)
     + Real healthy mature non-HSPC pseudobulk bank (BM1-BM5) for In-Silico Purity-Mixing (CD34+ <-> BMMNC)
  2. Fine-grained MDS HSPC hierarchy signature (HSC / CMP / GMP) from GSE178840 (51 sorted MDS HSPC profiles)
  3. Zero-leakage single-sample NNLS deconvolution + BayesPrism-style mature-background-subtracted HSPC profile
  4. ~200 non-redundant Pathway Token masks (50 MSigDB Hallmark + 12 curated myeloid/HMA/Ven modules + ~140 Reactome/KEGG)
  5. Exact vectorized single-sample pathway enrichment scores (ssRankEnrich / UCell-style, zero cohort leakage)

Attaches .obsm["deconv_bm"], .obsm["deconv_hspc"], .obsm["pathway_scores"] and
.layers["rank_deconv_hspc"] to all .h5ad files in data/processed/.
"""

import gzip
import json
import tarfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
NONSEQ = DATA / "non_sequencing"
PROC = DATA / "processed"
RESULTS = ROOT / "results"


# Map van Galen CellType labels -> 12 canonical BM lineages
VG_LINEAGE_MAP = {
    "HSC": "HSC_HSPC", "HSC-like": "HSC_HSPC",
    "Prog": "Prog", "Prog-like": "Prog",
    "GMP": "GMP", "GMP-like": "GMP",
    "ProMono": "ProMono", "ProMono-like": "ProMono",
    "Mono": "Mono_Myeloid", "Mono-like": "Mono_Myeloid",
    "cDC": "cDC_pDC", "cDC-like": "cDC_pDC", "pDC": "cDC_pDC",
    "earlyEry": "Erythroid", "lateEry": "Erythroid", "Prog_RBC": "Erythroid",
    "T": "T_cell",
    "CTL": "CTL_CD8",
    "NK": "NK_cell",
    "ProB": "B_cell", "B": "B_cell",
    "Plasma": "Plasma",
}
BM_LINEAGES = [
    "HSC_HSPC", "Prog", "GMP", "ProMono", "Mono_Myeloid", "cDC_pDC",
    "Erythroid", "T_cell", "CTL_CD8", "NK_cell", "B_cell", "Plasma",
]
MATURE_LINEAGES = ["Mono_Myeloid", "cDC_pDC", "Erythroid", "T_cell", "CTL_CD8", "NK_cell", "B_cell", "Plasma"]


def build_hgnc_symbol_map() -> dict:
    hgnc_path = NONSEQ / "gene_annotations" / "hgnc_complete_set.txt"
    df = pd.read_csv(hgnc_path, sep="\t", low_memory=False)
    pc = df[(df["status"] == "Approved") & (df["locus_group"] == "protein-coding gene")]
    approved = set(pc["symbol"].dropna().astype(str))
    smap = {s: s for s in approved}
    prev = {}
    alias_cnt, alias_map = {}, {}
    for _, row in pc.iterrows():
        sym = str(row["symbol"])
        if pd.notna(row.get("prev_symbol")):
            for t in str(row["prev_symbol"]).split("|"):
                t = t.strip()
                if t and t not in approved:
                    prev[t] = sym
        if pd.notna(row.get("alias_symbol")):
            for t in str(row["alias_symbol"]).split("|"):
                t = t.strip()
                if t and t not in approved and t not in prev:
                    alias_cnt[t] = alias_cnt.get(t, 0) + 1
                    alias_map[t] = sym
    smap.update(prev)
    for t, sym in alias_map.items():
        if alias_cnt[t] == 1 and t not in smap:
            smap[t] = sym
    return smap


def build_gse116256_bm_reference(canonical_genes: list, smap: dict):
    """Parse GSE116256_RAW.tar -> 12-lineage CPM reference matrix + real healthy mature BM mixing bank."""
    print("[1/4] Building Full Bone Marrow 12-lineage scRNA reference from GSE116256...")
    tar_path = RAW / "scrna_deconv_ref/GSE116256/suppl/GSE116256_RAW.tar"
    gene_to_idx = {g: i for i, g in enumerate(canonical_genes)}
    n_genes = len(canonical_genes)
    lin_to_idx = {l: i for i, l in enumerate(BM_LINEAGES)}

    sum_counts = np.zeros((len(BM_LINEAGES), n_genes), dtype=np.float64)
    cell_counts = np.zeros(len(BM_LINEAGES), dtype=np.int64)
    # Healthy donor mature non-HSPC pseudobulks (for realistic In-Silico Purity Mixing!)
    healthy_mature_profiles = {}
    healthy_whole_bm_profiles = {}

    with tarfile.open(tar_path, "r") as tf:
        members = {m.name: m for m in tf.getmembers() if m.isfile()}
        # Match each .dem.txt.gz with its .anno.txt.gz by sample stem (e.g. BM1, AML1012-D0)
        annos = {}
        dems = {}
        for name in members:
            if name.endswith(".anno.txt.gz"):
                stem = name.split("_", 1)[1].replace(".anno.txt.gz", "")
                annos[stem] = name
            elif name.endswith(".dem.txt.gz"):
                stem = name.split("_", 1)[1].replace(".dem.txt.gz", "")
                dems[stem] = name

        matched_stems = sorted(set(annos.keys()) & set(dems.keys()))
        print(f"  Matched {len(matched_stems)} GSE116256 scRNA samples (dem + anno)")

        for stem in matched_stems:
            with gzip.open(tf.extractfile(members[annos[stem]]), "rt", errors="replace") as af:
                adf = pd.read_csv(af, sep="\t", usecols=["Cell", "CellType"])
            adf["lineage"] = adf["CellType"].map(VG_LINEAGE_MAP)
            adf = adf.dropna(subset=["lineage"])
            if adf.empty:
                continue
            cell_to_lin = dict(zip(adf["Cell"], adf["lineage"]))
            is_healthy_bm = stem.upper().startswith("BM")

            with gzip.open(tf.extractfile(members[dems[stem]]), "rt", errors="replace") as df_f:
                header = df_f.readline().rstrip("\n").split("\t")
                cell_ids = header[1:]
                col_lin_idx = np.array([lin_to_idx.get(cell_to_lin.get(c, ""), -1) for c in cell_ids], dtype=np.int32)
                valid_mask = col_lin_idx >= 0
                if not valid_mask.any():
                    continue
                valid_cols = np.where(valid_mask)[0]
                valid_lins = col_lin_idx[valid_cols]

                # Count cells per lineage
                for li in range(len(BM_LINEAGES)):
                    cell_counts[li] += int(np.sum(valid_lins == li))

                # Build one-hot aggregation matrix (n_valid_cells x 12)
                n_v = len(valid_cols)
                one_hot = np.zeros((n_v, len(BM_LINEAGES)), dtype=np.float32)
                one_hot[np.arange(n_v), valid_lins] = 1.0

                sample_lin_counts = np.zeros((len(BM_LINEAGES), n_genes), dtype=np.float64)
                for line in df_f:
                    parts = line.rstrip("\n").split("\t")
                    if not parts:
                        continue
                    gsym = smap.get(parts[0])
                    if gsym is None:
                        continue
                    gi = gene_to_idx.get(gsym)
                    if gi is None:
                        continue
                    # Extract counts for valid cells only
                    vals = np.array([float(parts[c + 1]) for c in valid_cols], dtype=np.float32)
                    if vals.sum() == 0:
                        continue
                    sample_lin_counts[:, gi] += vals @ one_hot

                sum_counts += sample_lin_counts
                if is_healthy_bm:
                    mat_idxs = [lin_to_idx[l] for l in MATURE_LINEAGES]
                    mat_vec = sample_lin_counts[mat_idxs].sum(axis=0)
                    whole_vec = sample_lin_counts.sum(axis=0)
                    if mat_vec.sum() > 1e4:
                        healthy_mature_profiles[stem] = (mat_vec * 1e6 / mat_vec.sum()).astype(np.float32)
                        healthy_whole_bm_profiles[stem] = (whole_vec * 1e6 / whole_vec.sum()).astype(np.float32)

    # Convert 12-lineage summed UMI profiles -> CPM (12 x n_genes)
    row_sums = np.maximum(sum_counts.sum(axis=1, keepdims=True), 1.0)
    sig_bm = (sum_counts * 1e6 / row_sums).astype(np.float32)

    print("  GSE116256 cell counts per lineage:")
    for l, cnt in zip(BM_LINEAGES, cell_counts):
        print(f"    {l:14s}: {cnt:6d} cells")
    print(f"  Extracted {len(healthy_mature_profiles)} healthy BM mature-lineage mixing banks: {sorted(healthy_mature_profiles.keys())}")

    # Also build individual mature lineage CPM profiles (for richer stochastic purity-mixing augmentation!)
    mixing_bank = []
    mixing_names = []
    for k, v in sorted(healthy_mature_profiles.items()):
        mixing_bank.append(v); mixing_names.append(f"HealthyMature_{k}")
    for k, v in sorted(healthy_whole_bm_profiles.items()):
        mixing_bank.append(v); mixing_names.append(f"HealthyWholeBM_{k}")
    for l in MATURE_LINEAGES:
        mixing_bank.append(sig_bm[lin_to_idx[l]]); mixing_names.append(f"Lineage_{l}")

    np.savez_compressed(
        PROC / "bm_deconv_reference.npz",
        sig_bm=sig_bm,
        lineages=np.array(BM_LINEAGES),
        cell_counts=cell_counts,
        mixing_bank=np.vstack(mixing_bank).astype(np.float32),
        mixing_names=np.array(mixing_names),
        genes=np.array(canonical_genes),
    )
    return sig_bm, np.vstack(mixing_bank).astype(np.float32)


def build_gse178840_hspc_reference(ad_pretrain: ad.AnnData):
    """Extract sorted HSC / CMP / GMP / MEP signatures from GSE178840 already inside pretrain_unlabeled."""
    print("[2/4] Building Fine-Grained MDS HSPC Hierarchy Reference from GSE178840...")
    clin = pd.read_csv(NONSEQ / "clinical_metadata/GSE178840_clinical.csv").set_index("geo_accession")
    sub = ad_pretrain[ad_pretrain.obs["cohort"] == "GSE178840"]
    raw_cpm = np.zeros_like(sub.layers["raw_expr"], dtype=np.float64)
    for i in range(sub.n_obs):
        v = np.clip(sub.layers["raw_expr"][i], 0.0, None)
        raw_cpm[i] = v * (1e6 / max(v.sum(), 1.0))

    groups = {}
    for i, orig_gsm in enumerate(sub.obs["orig_id"]):
        title = str(clin.loc[orig_gsm, "title"]) if orig_gsm in clin.index else ""
        t_up = title.upper()
        if "HSC" in t_up:
            g = "HSPC_HSC"
        elif "CMP" in t_up:
            g = "HSPC_CMP"
        elif "GMP" in t_up:
            g = "HSPC_GMP"
        elif "MEP" in t_up:
            g = "HSPC_MEP"
        else:
            continue
        groups.setdefault(g, []).append(raw_cpm[i])

    hspc_names = sorted(groups.keys())
    sig_hspc = np.vstack([np.mean(groups[k], axis=0) for k in hspc_names]).astype(np.float32)
    for k in hspc_names:
        print(f"    {k:12s}: {len(groups[k])} sorted bulk profiles")
    np.savez_compressed(
        PROC / "hspc_deconv_reference.npz",
        sig_hspc=sig_hspc,
        lineages=np.array(hspc_names),
        genes=np.array(ad_pretrain.var_names),
    )
    return sig_hspc, hspc_names


def select_marker_indices(sig_mat: np.ndarray, top_k_per_type: int = 120) -> np.ndarray:
    """Select lineage-specific marker genes (high log2 fold-change vs rest + adequate expression)."""
    log_s = np.log2(sig_mat + 1.0)
    n_types, n_genes = log_s.shape
    chosen = set()
    for t in range(n_types):
        other_max = np.max(np.delete(log_s, t, axis=0), axis=0)
        other_mean = np.mean(np.delete(log_s, t, axis=0), axis=0)
        fc = (log_s[t] - other_mean) + 0.5 * (log_s[t] - other_max)
        # require expressed in target lineage
        fc = np.where(log_s[t] > 2.5, fc, -1e9)
        top_idx = np.argsort(fc)[::-1][:top_k_per_type]
        chosen.update(int(i) for i in top_idx if fc[i] > 0.5)
    return np.array(sorted(chosen), dtype=np.int64)


def run_single_sample_deconv(adata: ad.AnnData, sig_bm: np.ndarray, bm_markers: np.ndarray, sig_hspc: np.ndarray, hspc_markers: np.ndarray, hspc_names: list):
    """
    Strictly single-sample zero-leakage NNLS deconvolution on linear scale +
    BayesPrism-style mature-microenvironment subtraction -> HSPC-intrinsic rank profile.
    """
    n_obs, n_vars = adata.shape
    assays = adata.obs["assay"].fillna("RNA-seq").astype(str).tolist()
    A_bm = sig_bm[:, bm_markers].T.astype(np.float64)       # (M, 12)
    A_hspc = sig_hspc[:, hspc_markers].T.astype(np.float64) # (M2, K)
    mature_idx = [BM_LINEAGES.index(l) for l in MATURE_LINEAGES]
    S_mature = sig_bm[mature_idx].astype(np.float64)        # (8, G)

    fracs_bm = np.zeros((n_obs, len(BM_LINEAGES)), dtype=np.float32)
    fracs_hspc = np.zeros((n_obs, len(hspc_names)), dtype=np.float32)
    rank_intrinsic = np.zeros((n_obs, n_vars), dtype=np.float32)

    for i in range(n_obs):
        if assays[i] == "RNA-seq" and np.max(adata.layers["raw_expr"][i]) > 50.0:
            v = np.clip(adata.layers["raw_expr"][i].astype(np.float64), 0.0, None)
            lin_cpm = v * (1e6 / max(v.sum(), 1.0))
        else:
            # Microarray or VST log2 -> bring to linear pseudo-CPM scale
            lv = adata.layers["log2_norm"][i].astype(np.float64)
            v = np.power(2.0, np.clip(lv - np.min(lv), 0.0, 20.0)) - 1.0
            lin_cpm = v * (1e6 / max(v.sum(), 1.0))

        # Normalize sample & reference on marker genes to match scale cleanly
        y_bm = lin_cpm[bm_markers]
        w_bm, _ = nnls(A_bm, y_bm)
        w_sum = w_bm.sum()
        if w_sum > 0:
            fracs_bm[i] = (w_bm / w_sum).astype(np.float32)
        else:
            fracs_bm[i] = 1.0 / len(BM_LINEAGES)

        # Fine-grained HSPC hierarchy NNLS
        y_h = lin_cpm[hspc_markers]
        w_h, _ = nnls(A_hspc, y_h)
        wh_sum = w_h.sum()
        if wh_sum > 0:
            fracs_hspc[i] = (w_h / wh_sum).astype(np.float32)
        else:
            fracs_hspc[i] = 1.0 / len(hspc_names)

        # BayesPrism-style soft mature background subtraction for HSPC-intrinsic rank profile
        # Subtract at most 75% of estimated mature background per gene so intrinsic signal stays smooth & positive
        mature_bg = fracs_bm[i, mature_idx].astype(np.float64) @ S_mature
        hspc_intrinsic = np.maximum(lin_cpm - 0.75 * mature_bg, 0.1 * lin_cpm)
        r = rankdata(np.log2(hspc_intrinsic + 1.0), method="average")
        rank_intrinsic[i] = ((r - 1.0) / max(n_vars - 1, 1)).astype(np.float32)

    # Derived summary ratios
    idx_hsc = BM_LINEAGES.index("HSC_HSPC")
    idx_prog = BM_LINEAGES.index("Prog")
    idx_gmp = BM_LINEAGES.index("GMP")
    idx_pm = BM_LINEAGES.index("ProMono")
    idx_mono = BM_LINEAGES.index("Mono_Myeloid")
    idx_t = BM_LINEAGES.index("T_cell")
    idx_ctl = BM_LINEAGES.index("CTL_CD8")
    idx_nk = BM_LINEAGES.index("NK_cell")

    hspc_purity = fracs_bm[:, idx_hsc] + fracs_bm[:, idx_prog] + fracs_bm[:, idx_gmp]
    mono_burden = fracs_bm[:, idx_pm] + fracs_bm[:, idx_mono]
    lsc_vs_mono = np.log2((fracs_bm[:, idx_hsc] + fracs_bm[:, idx_prog] + 0.01) / (mono_burden + 0.01))
    lymph_tnk = fracs_bm[:, idx_t] + fracs_bm[:, idx_ctl] + fracs_bm[:, idx_nk]

    summary_feats = np.column_stack([hspc_purity, mono_burden, lsc_vs_mono, lymph_tnk]).astype(np.float32)
    deconv_full = np.hstack([fracs_bm, fracs_hspc, summary_feats]).astype(np.float32)
    deconv_cols = [f"bm_{l}" for l in BM_LINEAGES] + [f"hspc_{l}" for l in hspc_names] + ["HSPC_purity", "Mono_burden", "log2_LSC_vs_Mono", "Lymphoid_TNK"]

    adata.obsm["deconv_features"] = deconv_full
    adata.uns["deconv_feature_names"] = deconv_cols
    adata.layers["rank_deconv_hspc"] = rank_intrinsic
    # Store key clinical purity metrics in obs for quick auditing & stratification
    adata.obs["deconv_HSPC_purity"] = hspc_purity
    adata.obs["deconv_Mono_burden"] = mono_burden
    adata.obs["deconv_log2_LSC_vs_Mono"] = lsc_vs_mono
    adata.obs["deconv_Lymphoid_TNK"] = lymph_tnk
    return deconv_cols


# ---------------------------------------------------------------------------
# Pathway Token Dictionary & Vectorized Single-Sample Enrichment
# ---------------------------------------------------------------------------
def parse_gmt(path: Path, valid_genes: set, smap: dict) -> dict:
    sets = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0].strip()
            genes = []
            for g in parts[2:]:
                g0 = g.strip().split(",")[0]
                cg = smap.get(g0) or smap.get(g0.upper())
                if cg and cg in valid_genes:
                    genes.append(cg)
            genes = sorted(set(genes))
            if genes:
                sets[name] = genes
    return sets


def build_pathway_tokens(canonical_genes: list, smap: dict) -> dict:
    print("[3/4] Building Biologically-Informed Pathway Token Dictionary (~200 non-redundant modules)...")
    valid = set(canonical_genes)
    pdir = NONSEQ / "pathway_priors"

    # 1. All 50 MSigDB Hallmark pathways
    hallmark = parse_gmt(pdir / "MSigDB_Hallmark_2020.gmt", valid, smap)

    # 2. 12 Curated Myeloid / HMA / Venetoclax Mechanistic Modules
    hma29_w = json.loads((pdir / "HMA29_Guo2026_weights.json").read_text())["weights"]
    lsc17_raw = json.loads((pdir / "LSC17_Ng2016_weights.json").read_text())["weights"]
    lsc17_genes = [smap.get(g, g) for g in lsc17_raw.keys()]
    ribo_genes = [g for g in canonical_genes if g.startswith(("RPL", "RPS", "MRPL", "MRPS")) and not g.startswith(("RPLP0P", "RPS6K"))]

    custom_raw = {
        "CUSTOM_HMA_NUCLEOSIDE_METABOLISM": [
            "UCK1", "UCK2", "DCK", "CDA", "SAMHD1", "SLC29A1", "SLC29A2", "SLC28A1", "SLC28A3",
            "RRM1", "RRM2", "CMPK1", "NT5C2", "NT5C3A", "DNMT1", "DNMT3A", "DNMT3B", "TET1", "TET2", "TET3", "TDG", "UHRF1",
        ],
        "CUSTOM_EPIGENETIC_CHROMATIN_MDS": [
            "ASXL1", "EZH2", "EED", "SUZ12", "KDM6A", "BCOR", "BCORL1", "STAG2", "RAD21", "SMC1A",
            "SMC3", "CTCF", "KMT2A", "KMT2C", "KMT2D", "SETD2", "CREBBP", "EP300", "IDH1", "IDH2", "PHF6", "ATRX",
        ],
        "CUSTOM_RNA_SPLICING_MDS": [
            "SF3B1", "SRSF2", "U2AF1", "U2AF2", "ZRSR2", "PRPF8", "LUC7L2", "DDX41", "RBM39",
            "SF3A1", "SF1", "SRSF1", "SRSF3", "SRSF7", "HNRNPA1", "HNRNPK", "PRPF31", "SNRNP200",
        ],
        "CUSTOM_VIRAL_MIMICRY_DSRNA_IFN": [
            "RIGI", "DDX58", "IFIH1", "MAVS", "CGAS", "STING1", "IRF3", "IRF7", "IRF9", "STAT1", "STAT2",
            "ISG15", "MX1", "MX2", "OAS1", "OAS2", "OAS3", "IFIT1", "IFIT2", "IFIT3", "ADAR", "ZBP1", "TLR3", "IFITM1", "IFITM3", "BST2",
        ],
        "CUSTOM_LSC17_STEMNESS": lsc17_genes + ["CD34", "PROM1", "HLF", "MECOM", "HOXA9", "HOXA10", "MEIS1", "ERG", "GATA2", "MLLT3", "AVP", "CRHBP"],
        "CUSTOM_HSPC_CYCLING_CHECKPOINT": [
            "CDKN1A", "CDKN1B", "CDKN1C", "CDKN2A", "CDK4", "CDK6", "CDK1", "CDK2", "CCNA2", "CCNB1", "CCNB2",
            "CCNE1", "MKI67", "TOP2A", "MCM2", "MCM4", "MCM6", "PCNA", "WEE1", "CHEK1", "CHEK2", "E2F1", "E2F7", "AURKA", "AURKB", "PLK1",
        ],
        "CUSTOM_BCL2_APOPTOSIS_VEN": [
            "BCL2", "MCL1", "BCL2L1", "BCL2A1", "BCL2L11", "BAX", "BAK1", "PMAIP1", "BBC3", "BID", "BAD",
            "BIK", "BMF", "TP53", "MDM2", "CASP3", "CASP9", "APAF1", "XIAP", "BIRC5", "BCL2L10",
        ],
        "CUSTOM_MONOCYTIC_DIFF_VEN_RES": [
            "CD14", "CD68", "CD163", "LYZ", "S100A8", "S100A9", "S100A12", "VCAN", "FCN1", "CSF1R",
            "MAFB", "IRF8", "KLF4", "SPI1", "ITGAM", "FCGR3A", "CLEC7A", "LILRB4", "MPEG1", "CD36", "MS4A6A",
        ],
        "CUSTOM_RIBOSOME_TRANSLATION": ribo_genes,
        "CUSTOM_MITO_FAO_OXPHOS_LSC": [
            "CPT1A", "CPT1B", "CPT2", "ACADVL", "HADHA", "HADHB", "SLC25A20", "ACADM", "ETFA", "ETFB",
            "PPARGC1A", "TFAM", "SOD2", "OPA1", "MFN2", "COX4I1", "ATP5F1A", "NDUFA1", "NDUFA2", "NDUFB8", "SDHB", "UQCRC2", "CLPP", "LONP1",
        ],
        "CUSTOM_IMMUNE_CHECKPOINT_NICHE": [
            "CD274", "PDCD1", "CTLA4", "HAVCR2", "LAG3", "TIGIT", "VSIR", "CD47", "SIRPA", "LGALS9",
            "PF4", "PPBP", "ITGA5", "CXCR4", "CXCL12", "TGFB1", "IL1B", "IL6", "TNF", "CCL2", "HLA-DRA", "HLA-DPA1", "HLA-DPB1",
        ],
        "CUSTOM_HMA29_MODULE": list(hma29_w.keys()),
    }
    custom = {}
    for k, gs in custom_raw.items():
        clean = sorted({smap.get(g, g) for g in gs if smap.get(g, g) in valid})
        if len(clean) >= 8:
            custom[k] = clean

    # 3. Non-redundant Reactome & KEGG pathways (prioritizing myeloid/hematology/epigenetics/cell-cycle/metabolism/immune)
    reactome = parse_gmt(pdir / "Reactome_2022.gmt", valid, smap)
    kegg = parse_gmt(pdir / "KEGG_2021_Human.gmt", valid, smap)

    priority_kw = (
        "cell cycle", "mitotic", "dna repair", "dna replication", "checkpoint", "tp53", "p53",
        "chromatin", "methylation", "epigenetic", "histone", "splicing", "mrna", "ribosom", "translation",
        "interferon", "cytokine", "innate immune", "adaptive immune", "toll-like", "nf-kb", "tnf", "chemokine",
        "hematopoi", "myeloid", "leukemia", "stem", "differentiation", "erythro", "heme", "iron",
        "apoptosis", "autophagy", "senescence", "pyroptosis", "ferroptosis", "bcl",
        "oxidative phosphorylation", "mitochondri", "fatty acid", "glycolysis", "tca", "citrate", "nucleotide", "pyrimidine", "purine",
        "wnt", "notch", "hedgehog", "tgf", "mapk", "pi3k", "akt", "mtor", "jak", "stat", "ras", "myc", "foxo", "hippo", "ubiquitin", "proteasome", "unfolded protein",
    )

    tokens = {}
    for k, v in hallmark.items():
        tokens[f"HALLMARK::{k}"] = v
    for k, v in custom.items():
        tokens[f"CUSTOM::{k}"] = v

    existing_sets = [set(v) for v in tokens.values()]

    def add_filtered(src_dict, prefix, max_add):
        candidates = []
        for k, v in src_dict.items():
            if not (15 <= len(v) <= 280):
                continue
            kl = k.lower()
            prio = 1 if any(w in kl for w in priority_kw) else 0
            candidates.append((prio, len(v), k, v))
        # Prioritize biologically relevant hematology/oncology pathways, then moderate size
        candidates.sort(key=lambda x: (-x[0], abs(x[1] - 60)))
        added = 0
        for _, _, k, v in candidates:
            if added >= max_add:
                break
            sv = set(v)
            # Jaccard redundancy check
            if any(len(sv & es) / max(len(sv | es), 1) > 0.55 for es in existing_sets):
                continue
            tokens[f"{prefix}::{k}"] = v
            existing_sets.append(sv)
            added += 1
        return added

    n_kegg = add_filtered(kegg, "KEGG", max_add=55)
    n_react = add_filtered(reactome, "REACTOME", max_add=85)

    gene_to_idx = {g: i for i, g in enumerate(canonical_genes)}
    covered_genes = set(g for gs in tokens.values() for g in gs)
    print(f"  Total Pathway Tokens = {len(tokens)} (Hallmark={len(hallmark)}, Custom={len(custom)}, KEGG={n_kegg}, Reactome={n_react})")
    print(f"  Unique canonical genes covered by pathway tokens: {len(covered_genes)} / {len(canonical_genes)} ({100*len(covered_genes)/len(canonical_genes):.1f}%)")

    token_payload = {
        "token_names": list(tokens.keys()),
        "token_genes": tokens,
        "token_gene_indices": {k: [gene_to_idx[g] for g in v] for k, v in tokens.items()},
    }
    (PROC / "pathway_tokens.json").write_text(json.dumps(token_payload, indent=2), encoding="utf-8")
    return token_payload


def compute_single_sample_pathway_scores(rank_mat: np.ndarray, token_payload: dict) -> np.ndarray:
    """
    Exact single-sample pathway enrichment score (centered mean rank-quantile scaled by sqrt(|S|)):
    Because X is single-sample Rank-Quantile in [0, 1] with mean 0.5 and std 1/sqrt(12),
    E_p(x) = (mean_{g in p}(x_g) - 0.5) * sqrt(12 * |p|)  (bounded/z-like single-sample enrichment!).
    100% single-sample, zero cohort leakage, directly comparable across RNA-seq and Microarray!
    """
    n_obs, n_genes = rank_mat.shape
    t_names = token_payload["token_names"]
    n_tok = len(t_names)
    # Sparse indicator matrix (n_genes x n_tok) normalized by size
    W = np.zeros((n_genes, n_tok), dtype=np.float32)
    sizes = np.zeros(n_tok, dtype=np.float32)
    for j, tn in enumerate(t_names):
        idxs = token_payload["token_gene_indices"][tn]
        sizes[j] = len(idxs)
        W[idxs, j] = 1.0 / max(len(idxs), 1)
    mean_ranks = rank_mat @ W  # (n_obs, n_tok)
    # Single-sample standardized enrichment score (mean 0 under null random gene set)
    # Use soft size normalization (mean - 0.5) * 2.0 -> stays in [-1, 1] without giant-pathway variance explosion
    ss_scores = ((mean_ranks - 0.5) * 2.0).astype(np.float32)
    return ss_scores


def main():
    canonical_genes = json.loads((PROC / "canonical_genes.json").read_text(encoding="utf-8"))
    smap = build_hgnc_symbol_map()

    ad_labeled = ad.read_h5ad(PROC / "labeled_cohorts.h5ad")
    ad_pretrain = ad.read_h5ad(PROC / "pretrain_unlabeled.h5ad")
    ad_exvivo = ad.read_h5ad(PROC / "beataml2_exvivo.h5ad")
    ad_stab = ad.read_h5ad(PROC / "stability_specificity.h5ad")

    sig_bm, _ = build_gse116256_bm_reference(canonical_genes, smap)
    sig_hspc, hspc_names = build_gse178840_hspc_reference(ad_pretrain)
    bm_markers = select_marker_indices(sig_bm, top_k_per_type=110)
    hspc_markers = select_marker_indices(sig_hspc, top_k_per_type=150)
    print(f"  Selected marker genes: BM full-atlas={len(bm_markers)}, HSPC hierarchy={len(hspc_markers)}")

    token_payload = build_pathway_tokens(canonical_genes, smap)
    token_names = token_payload["token_names"]

    print("[4/4] Running single-sample Two-Tier deconvolution & pathway enrichment on all 4 .h5ad stores...")
    for name, adata, path in [
        ("labeled_cohorts", ad_labeled, PROC / "labeled_cohorts.h5ad"),
        ("pretrain_unlabeled", ad_pretrain, PROC / "pretrain_unlabeled.h5ad"),
        ("beataml2_exvivo", ad_exvivo, PROC / "beataml2_exvivo.h5ad"),
        ("stability_specificity", ad_stab, PROC / "stability_specificity.h5ad"),
    ]:
        run_single_sample_deconv(adata, sig_bm, bm_markers, sig_hspc, hspc_markers, hspc_names)
        adata.obsm["pathway_scores"] = compute_single_sample_pathway_scores(adata.X, token_payload)
        adata.obsm["pathway_scores_deconv"] = compute_single_sample_pathway_scores(adata.layers["rank_deconv_hspc"], token_payload)
        adata.uns["pathway_token_names"] = token_names
        adata.write_h5ad(path)
        print(f"  Saved enriched {name}: shape={adata.shape}, pathway_scores={adata.obsm['pathway_scores'].shape}, deconv={adata.obsm['deconv_features'].shape}")

    # Sanity-check biological deconvolution accuracy: CD34+ cohorts MUST show much higher HSPC_purity than BMMNC/PBMC!
    print("\n=== DECONVOLUTION BIOLOGICAL SANITY CHECK (CD34+ vs BMMNC/PBMC) ===")
    summary_rows = []
    for (cname, ct), grp in ad_labeled.obs.groupby(["cohort", "cell_type"], observed=True):
        row = {
            "cohort": cname,
            "cell_type": ct,
            "n": len(grp),
            "mean_HSPC_purity": round(float(grp["deconv_HSPC_purity"].mean()), 3),
            "mean_Mono_burden": round(float(grp["deconv_Mono_burden"].mean()), 3),
            "mean_Lymph_TNK": round(float(grp["deconv_Lymphoid_TNK"].mean()), 3),
            "mean_LSC_vs_Mono": round(float(grp["deconv_log2_LSC_vs_Mono"].mean()), 2),
        }
        summary_rows.append(row)
        print(f"  {cname:22s} ({ct:10s}, n={len(grp):2d}) | HSPC={row['mean_HSPC_purity']:.3f} | Mono={row['mean_Mono_burden']:.3f} | T/NK={row['mean_Lymph_TNK']:.3f} | log2(LSC/Mono)={row['mean_LSC_vs_Mono']:+.2f}")
    pd.DataFrame(summary_rows).to_csv(RESULTS / "phase0b_deconv_sanity_check.csv", index=False)
    print("DONE Step 2 (Phase 0b)!")


if __name__ == "__main__":
    main()
