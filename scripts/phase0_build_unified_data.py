#!/usr/bin/env python3
"""
Phase 0.5: Build the zero-leakage, HGNC-standardized multi-cohort AnnData (.h5ad) warehouse
for MyeloHMA-Net (MDS / CMML / AML HMA & Ven-HMA response prediction).

Outputs under data/processed/:
  - labeled_cohorts.h5ad       : All clinically labeled baseline MDS/CMML/AML cohorts (Tier 1-4)
  - pretrain_unlabeled.h5ad    : ~2,100+ unlabeled myeloid RNA-seq + Microarray profiles (0 overlap w/ labeled)
  - beataml2_exvivo.h5ad       : BeatAML 2.0 ex vivo Venetoclax & Cytarabine drug AUC profiles
  - stability_specificity.h5ad : Pre/post-HMA stability cohorts + GSE102976 Lenalidomide negative control
  - canonical_genes.json       : Approved HGNC protein-coding canonical gene list

Audit outputs under results/:
  - table1_cohort_summary.csv
  - phase0_leakage_and_overlap_audit.json
"""

import csv
import gzip
import io
import json
import re
import tarfile
import zipfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
NONSEQ = DATA / "non_sequencing"
CURATED = NONSEQ / "clinical_metadata" / "hma29_curated"
PROC = DATA / "processed"
RESULTS = ROOT / "results"
PROC.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)


def smart_open(path: Path):
    with open(path, "rb") as fb:
        magic = fb.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# 1. HGNC Approved Protein-Coding Gene Mapping
# ---------------------------------------------------------------------------
def build_hgnc_maps():
    hgnc_path = NONSEQ / "gene_annotations" / "hgnc_complete_set.txt"
    df = pd.read_csv(hgnc_path, sep="\t", low_memory=False)
    pc = df[(df["status"] == "Approved") & (df["locus_group"] == "protein-coding gene")].copy()
    approved_set = set(pc["symbol"].dropna().astype(str))

    ens_to_sym = {}
    entrez_to_sym = {}
    refseq_to_sym = {}
    sym_to_canonical = {s: s for s in approved_set}
    prev_to_sym = {}
    alias_counts = {}
    alias_to_sym = {}

    for _, row in pc.iterrows():
        sym = str(row["symbol"])
        eid = row.get("ensembl_gene_id")
        if pd.notna(eid) and str(eid).startswith("ENSG"):
            ens_to_sym[str(eid).split(".")[0]] = sym
        ez = row.get("entrez_id")
        if pd.notna(ez):
            try:
                entrez_to_sym[str(int(float(ez)))] = sym
            except Exception:
                pass
        rs = row.get("refseq_accession")
        if pd.notna(rs):
            for tok in str(rs).split("|"):
                tok = tok.strip().split(".")[0]
                if tok:
                    refseq_to_sym[tok] = sym
        ps = row.get("prev_symbol")
        if pd.notna(ps):
            for tok in str(ps).split("|"):
                tok = tok.strip()
                if tok and tok not in approved_set:
                    prev_to_sym[tok] = sym
        al = row.get("alias_symbol")
        if pd.notna(al):
            for tok in str(al).split("|"):
                tok = tok.strip()
                if tok and tok not in approved_set and tok not in prev_to_sym:
                    alias_counts[tok] = alias_counts.get(tok, 0) + 1
                    alias_to_sym[tok] = sym

    for tok, sym in prev_to_sym.items():
        sym_to_canonical[tok] = sym
    for tok, sym in alias_to_sym.items():
        if alias_counts[tok] == 1 and tok not in sym_to_canonical:
            sym_to_canonical[tok] = sym

    print(f"[HGNC] Approved protein-coding={len(approved_set)}, Ensembl={len(ens_to_sym)}, Entrez={len(entrez_to_sym)}, RefSeq={len(refseq_to_sym)}")
    return {
        "approved": approved_set,
        "ensembl": ens_to_sym,
        "entrez": entrez_to_sym,
        "refseq": refseq_to_sym,
        "symbol": sym_to_canonical,
    }


def map_index_to_hgnc(df: pd.DataFrame, id_type: str, hgnc: dict, agg: str = "sum") -> pd.DataFrame:
    """Map gene-indexed DataFrame (genes x samples) to canonical HGNC protein-coding symbols."""
    idx = df.index.astype(str)
    mapped = []
    if id_type == "ensembl":
        emap = hgnc["ensembl"]
        for g in idx:
            mapped.append(emap.get(g.split(".")[0]))
    elif id_type == "entrez":
        zmap = hgnc["entrez"]
        for g in idx:
            g0 = g.strip().split(".")[0]
            mapped.append(zmap.get(g0))
    elif id_type == "symbol":
        smap = hgnc["symbol"]
        for g in idx:
            g0 = g.strip()
            mapped.append(smap.get(g0) or smap.get(g0.upper()))
    else:
        raise ValueError(id_type)

    out = df.copy()
    out["_hgnc"] = mapped
    out = out[out["_hgnc"].notna()]
    if agg == "sum":
        out = out.groupby("_hgnc", sort=True).sum(numeric_only=True)
    else:
        out = out.groupby("_hgnc", sort=True).mean(numeric_only=True)
    out.index.name = "gene"
    return out


def parse_gpl_probe_map(gpl_name: str, hgnc: dict) -> dict:
    """Parse GEO GPL soft file -> {probe_id: canonical_hgnc_symbol}."""
    p = NONSEQ / "gene_annotations" / f"{gpl_name}.soft.gz"
    probe_map = {}
    smap = hgnc["symbol"]
    zmap = hgnc["entrez"]
    rmap = hgnc["refseq"]

    with smart_open(p) as f:
        in_table = False
        header = None
        for raw_line in f:
            line = raw_line.strip("\r\n")
            if not line:
                continue
            if line.startswith("!platform_table_begin"):
                in_table = True
                continue
            if line.startswith("!platform_table_end"):
                break
            if not in_table:
                continue
            parts = line.split("\t")
            if header is None:
                header = parts
                col_idx = {c: i for i, c in enumerate(header)}
                continue
            if not parts:
                continue
            pid = parts[0].strip()
            sym = None
            # Try Entrez ID first if present
            for ec in ("Entrez_Gene_ID", "ENTREZ_GENE_ID"):
                if ec in col_idx and col_idx[ec] < len(parts):
                    val = parts[col_idx[ec]].strip().split("///")[0].strip()
                    if val in zmap:
                        sym = zmap[val]
                        break
            # Try Symbol column
            if sym is None:
                for sc in ("Symbol", "Gene Symbol", "ILMN_Gene"):
                    if sc in col_idx and col_idx[sc] < len(parts):
                        val = parts[col_idx[sc]].strip().split("///")[0].strip()
                        if val in smap:
                            sym = smap[val]
                            break
            # Try Affymetrix gene_assignment (GPL17586)
            if sym is None and "gene_assignment" in col_idx and col_idx["gene_assignment"] < len(parts):
                ga = parts[col_idx["gene_assignment"]]
                if "//" in ga:
                    for block in ga.split("///"):
                        segs = [s.strip() for s in block.split("//")]
                        if len(segs) >= 2 and segs[1] in smap:
                            sym = smap[segs[1]]
                            break
            # Try RefSeq / GB_ACC / GB_LIST (GPL16686, GPL5188)
            if sym is None:
                for rc in ("RefSeq_ID", "GB_ACC", "GB_LIST"):
                    if rc in col_idx and col_idx[rc] < len(parts):
                        for tok in re.split(r"[,;\s/|]+", parts[col_idx[rc]].strip()):
                            t0 = tok.split(".")[0]
                            if t0 in rmap:
                                sym = rmap[t0]
                                break
                        if sym:
                            break
            if sym is not None:
                probe_map[pid] = sym
    print(f"  [GPL] {gpl_name}: mapped {len(probe_map)} probes -> {len(set(probe_map.values()))} HGNC genes")
    return probe_map


def parse_series_matrix_expr(gz_path: Path, probe_map: dict) -> pd.DataFrame:
    """Read GEO series_matrix expression table -> (HGNC genes x GSM samples) using single-sample probe mean."""
    rows = []
    cols = None
    in_tab = False
    with smart_open(gz_path) as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                in_tab = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if not in_tab:
                continue
            parts = [p.strip().strip('"') for p in line.rstrip("\r\n").split("\t")]
            if cols is None:
                cols = parts[1:]
                continue
            if len(parts) < len(cols) + 1:
                continue
            pid = parts[0]
            sym = probe_map.get(pid)
            if sym is None:
                continue
            vals = []
            ok = True
            for v in parts[1 : len(cols) + 1]:
                try:
                    vals.append(float(v))
                except ValueError:
                    vals.append(np.nan)
            rows.append((sym, vals))

    if not rows:
        return pd.DataFrame()
    syms = [r[0] for r in rows]
    mat = np.array([r[1] for r in rows], dtype=np.float32)
    df = pd.DataFrame(mat, index=syms, columns=cols)
    df.index.name = "gene"
    # Single-sample zero-leakage aggregation across probes of same gene
    df = df.groupby(level=0, sort=True).mean()
    # If linear intensity (max > 100), log2(max(x,0)+1) per sample
    if np.nanpercentile(df.values, 99) > 50:
        df = np.log2(np.clip(df, a_min=0.0, a_max=None) + 1.0)
    return df


# ---------------------------------------------------------------------------
# 2. Load Individual Labeled & Auxiliary Cohorts
# ---------------------------------------------------------------------------
def load_gse281562(hgnc):
    c1 = pd.read_csv(NONSEQ / "clinical_metadata/GSE281562-GPL11154_clinical.csv")
    c1["platform_batch"] = "GPL11154"
    c2 = pd.read_csv(NONSEQ / "clinical_metadata/GSE281562-GPL21290_clinical.csv")
    c2["platform_batch"] = "GPL21290"
    clin = pd.concat([c1, c2], ignore_index=True).set_index("geo_accession")

    tar_path = RAW / "mds_hma_labeled/GSE281562/suppl/GSE281562_RAW.tar"
    series_dict = {}
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            gsm = m.name.split("_")[0]
            if gsm not in clin.index:
                continue
            with gzip.open(tf.extractfile(m), "rt", errors="replace") as gf:
                s = pd.read_csv(gf, sep="\t", header=None, names=["eid", "cnt"])
            s = s[~s["eid"].astype(str).str.startswith("__")]
            series_dict[gsm] = s.set_index("eid")["cnt"].astype(np.float32)
    expr = pd.DataFrame(series_dict)
    expr = map_index_to_hgnc(expr, "ensembl", hgnc, agg="sum")

    labeled_rows, healthy_rows = [], []
    for gsm, r in clin.iterrows():
        if gsm not in expr.columns:
            continue
        indiv = str(r.get("individual", ""))
        resp = str(r.get("responder", ""))
        geno = str(r.get("genotype", ""))
        plat = r["platform_batch"]
        if indiv == "MDS patient" and resp in ("Responder", "NonResp"):
            y = 1.0 if resp == "Responder" else 0.0
            labeled_rows.append({
                "sample_id": f"GSE281562_{gsm}",
                "orig_id": gsm,
                "patient_id": str(r.get("title", gsm)),
                "cohort": f"GSE281562_{plat}",
                "study": "GSE281562",
                "institution": "Figueroa_Miami_Italy",
                "tier": "Tier1_MDS_RNAseq",
                "platform": f"RNAseq_{plat}",
                "assay": "RNA-seq",
                "cell_type": "CD34+",
                "disease": "MDS",
                "drug": "AZA",
                "regimen_class": "HMA_mono",
                "treatment_stage": "Pre-treatment",
                "y_primary": y,
                "y_strict": y,
                "age": pd.to_numeric(r.get("age"), errors="coerce"),
                "sex": str(r.get("sex", "")),
            })
        elif geno == "Healthy":
            healthy_rows.append({
                "sample_id": f"GSE281562_Healthy_{gsm}",
                "orig_id": gsm,
                "cohort": "GSE281562_Healthy",
                "assay": "RNA-seq",
                "cell_type": "CD34+",
                "disease": "Healthy",
            })
    obs_lab = pd.DataFrame(labeled_rows).set_index("sample_id")
    expr_lab = expr[obs_lab["orig_id"].tolist()].copy()
    expr_lab.columns = obs_lab.index

    obs_h = pd.DataFrame(healthy_rows).set_index("sample_id")
    expr_h = expr[obs_h["orig_id"].tolist()].copy()
    expr_h.columns = obs_h.index
    return expr_lab, obs_lab, expr_h, obs_h


def load_gse274999(hgnc):
    clin = pd.read_csv(NONSEQ / "clinical_metadata/GSE274999_clinical.csv")
    cnt_path = RAW / "mds_hma_labeled/GSE274999/suppl/GSE274999_oralAZA-STAR-counts.txt.gz"
    df = pd.read_csv(cnt_path, sep="\t")
    df = df.set_index("Geneid").iloc[:, 5:].astype(np.float32)
    expr = map_index_to_hgnc(df, "ensembl", hgnc, agg="sum")

    lab_rows, stab_rows = [], []
    for _, r in clin.iterrows():
        jt = str(r["description"]).strip()
        gsm = str(r["geo_accession"]).strip()
        if jt not in expr.columns:
            continue
        pat = str(r["title"]).split("_")[0]
        dis = str(r.get("disease", "MDS"))
        grp = str(r.get("group", ""))
        tx = str(r.get("treatment", ""))
        y = 1.0 if grp == "responder" else (0.0 if grp == "non-responder" else np.nan)
        rec = {
            "sample_id": f"GSE274999_{gsm}",
            "orig_id": jt,
            "patient_id": f"GSE274999_{pat}",
            "cohort": "GSE274999",
            "study": "GSE274999",
            "institution": "Pimanda_UNSW",
            "tier": "Tier1_MDS_RNAseq",
            "platform": "RNAseq_GPL24676",
            "assay": "RNA-seq",
            "cell_type": "CD34+",
            "disease": dis,
            "drug": "AZA",
            "regimen_class": "HMA_mono",
            "treatment_stage": tx,
            "y_primary": y,
            "y_strict": y,
        }
        stab_rows.append(rec)
        if tx == "Diagnosis" and not np.isnan(y):
            lab_rows.append(rec)

    obs_lab = pd.DataFrame(lab_rows).set_index("sample_id")
    expr_lab = expr[obs_lab["orig_id"].tolist()].copy()
    expr_lab.columns = obs_lab.index

    obs_stab = pd.DataFrame(stab_rows).set_index("sample_id")
    expr_stab = expr[obs_stab["orig_id"].tolist()].copy()
    expr_stab.columns = obs_stab.index
    return expr_lab, obs_lab, expr_stab, obs_stab


def load_gse76203(hgnc):
    clin = pd.read_csv(NONSEQ / "clinical_metadata/GSE76203_clinical.csv").set_index("geo_accession")
    cur_clin = pd.read_csv(CURATED / "GSE76203_clin.txt", sep="\t").set_index("ID")

    # Parse somatic mutations per patient ID (PDxxxx)
    mut_df = pd.read_excel(CURATED / "GSE76203_mutation.xlsx", skiprows=1)
    pat_muts = {}
    if "Patient" in mut_df.columns and "Gene" in mut_df.columns:
        for pat, g in mut_df.groupby("Patient"):
            pat_muts[str(pat).strip()] = set(g["Gene"].dropna().astype(str).str.upper())

    tar_path = RAW / "mds_hma_labeled/GSE76203/suppl/GSE76203_RAW.tar"
    series_dict = {}
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            gsm = m.name.split("_")[0]
            with gzip.open(tf.extractfile(m), "rt", errors="replace") as gf:
                s = pd.read_csv(gf, sep="\t")
            series_dict[gsm] = s.set_index(s.columns[0])[s.columns[1]].astype(np.float32)
    expr = pd.DataFrame(series_dict)
    expr = map_index_to_hgnc(expr, "ensembl", hgnc, agg="sum")

    lab_rows, stab_rows = [], []
    key_mut_genes = ["TP53", "TET2", "ASXL1", "DNMT3A", "RUNX1", "SRSF2", "SF3B1", "U2AF1", "IDH1", "IDH2", "NRAS", "KRAS"]
    for gsm, r in clin.iterrows():
        if gsm not in expr.columns:
            continue
        pat = str(r.get("title", gsm)).strip()
        stage = str(r.get("treatment stage", ""))
        pheno = str(r.get("phenotype", ""))
        y = 1.0 if "Non-Responder" not in pheno and "Responder" in pheno else (0.0 if "Non-Responder" in pheno else np.nan)
        dis = "MDS"
        if gsm in cur_clin.index and cur_clin.loc[gsm, "CMML"] == 1:
            dis = "CMML"
        rec = {
            "sample_id": f"GSE76203_{gsm}",
            "orig_id": gsm,
            "patient_id": f"GSE76203_{pat}",
            "cohort": "GSE76203",
            "study": "GSE76203",
            "institution": "Pimanda_UNSW",
            "tier": "Tier1_MDS_RNAseq",
            "platform": "RNAseq_GPL11154",
            "assay": "RNA-seq",
            "cell_type": "CD34+",
            "disease": dis,
            "drug": "AZA",
            "regimen_class": "HMA_mono",
            "treatment_stage": stage,
            "y_primary": y,
            "y_strict": y,
        }
        pm = pat_muts.get(pat, None)
        for mg in key_mut_genes:
            rec[f"mut_{mg}"] = (1.0 if mg in pm else 0.0) if pm is not None else np.nan
        stab_rows.append(rec)
        if stage == "Pre-treatment" and not np.isnan(y):
            lab_rows.append(rec)

    obs_lab = pd.DataFrame(lab_rows).set_index("sample_id")
    expr_lab = expr[obs_lab["orig_id"].tolist()].copy()
    expr_lab.columns = obs_lab.index

    obs_stab = pd.DataFrame(stab_rows).set_index("sample_id")
    expr_stab = expr[obs_stab["orig_id"].tolist()].copy()
    expr_stab.columns = obs_stab.index
    return expr_lab, obs_lab, expr_stab, obs_stab


def load_gse272173(hgnc):
    geo_clin = pd.read_csv(NONSEQ / "clinical_metadata/GSE272173_clinical.csv").set_index("geo_accession")
    cur_clin = pd.read_csv(CURATED / "GSE272173_clin.txt", sep="\t").set_index("ID")
    # Rich clinical covariates (Supplementary Table 1)
    supp = pd.read_excel(CURATED / "GSE272173_clinical.xlsx", skiprows=2)
    supp_pre = supp[supp["Treatment"].astype(str).str.upper().str.contains("PRE", na=False)].copy()
    supp_by_pair = {}
    for _, sr in supp_pre.iterrows():
        try:
            pnum = int(float(sr["Sample Pair"]))
            supp_by_pair[pnum] = sr
        except Exception:
            pass
    # Somatic mutations
    mut_df = pd.read_excel(CURATED / "GSE272173_mutation.xlsx")
    pair_muts = {}
    for _, mr in mut_df.iterrows():
        s_str = str(mr.get("Sample", ""))
        m = re.search(r"(\d+)", s_str)
        g = str(mr.get("Gene", "")).strip().upper()
        if m and g and g != "NAN":
            pair_muts.setdefault(int(m.group(1)), set()).add(g)

    cnt = pd.read_csv(RAW / "mds_hma_labeled/GSE272173/suppl/GSE272173_count.txt.gz", sep="\t").set_index("ENSG").astype(np.float32)
    expr = map_index_to_hgnc(cnt, "ensembl", hgnc, agg="sum")

    lab_rows, stab_rows = [], []
    key_mut_genes = ["TP53", "TET2", "ASXL1", "DNMT3A", "RUNX1", "SRSF2", "SF3B1", "U2AF1", "IDH1", "IDH2", "NRAS", "KRAS"]
    for gsm, r in geo_clin.iterrows():
        title = str(r.get("title", ""))
        m = re.match(r"Patient_(\d+)\s+(pre|post)-AZA", title, flags=re.I)
        if not m:
            continue
        pnum = int(m.group(1))
        stage_tok = m.group(2).lower()
        col_name = f"P{pnum}_{stage_tok}"
        if col_name not in expr.columns:
            continue
        y = np.nan
        if gsm in cur_clin.index:
            rv = cur_clin.loc[gsm, "response"]
            if pd.notna(rv):
                y = float(rv)
        sr = supp_by_pair.get(pnum)
        rec = {
            "sample_id": f"GSE272173_{gsm}",
            "orig_id": col_name,
            "patient_id": f"GSE272173_P{pnum}",
            "cohort": "GSE272173",
            "study": "GSE272173",
            "institution": "Salamanca_Spain",
            "tier": "Tier1_MDS_RNAseq",
            "platform": "RNAseq_GPL20301",
            "assay": "RNA-seq",
            "cell_type": "CD34+",
            "disease": str(sr["MDS/AML"]).strip() if sr is not None and pd.notna(sr.get("MDS/AML")) else "MDS",
            "drug": "AZA",
            "regimen_class": "HMA_mono",
            "treatment_stage": "Pre-treatment" if stage_tok == "pre" else "Post-AZA",
            "y_primary": y,
            "y_strict": y,
            "age": pd.to_numeric(sr.get("Age (years)"), errors="coerce") if sr is not None else np.nan,
            "sex": str(sr.get("Sex (male/female)", "")) if sr is not None else "",
            "bm_blast": pd.to_numeric(sr.get("Bone Marrow Blast (%)"), errors="coerce") if sr is not None else np.nan,
            "ipssr_score": pd.to_numeric(sr.get("IPSS-R Score"), errors="coerce") if sr is not None else np.nan,
        }
        pm = pair_muts.get(pnum, set())
        for mg in key_mut_genes:
            rec[f"mut_{mg}"] = 1.0 if mg in pm else 0.0
        stab_rows.append(rec)
        if stage_tok == "pre" and not np.isnan(y):
            lab_rows.append(rec)

    obs_lab = pd.DataFrame(lab_rows).set_index("sample_id")
    expr_lab = expr[obs_lab["orig_id"].tolist()].copy()
    expr_lab.columns = obs_lab.index

    obs_stab = pd.DataFrame(stab_rows).set_index("sample_id")
    expr_stab = expr[obs_stab["orig_id"].tolist()].copy()
    expr_stab.columns = obs_stab.index
    return expr_lab, obs_lab, expr_stab, obs_stab


def load_gse61162(hgnc):
    cur_clin = pd.read_csv(CURATED / "GSE61162_clin.txt", sep="\t").set_index("ID")
    df = pd.read_csv(RAW / "mds_hma_labeled/GSE61162/GSE61162.txt", sep="\t")
    df = df.set_index("GeneID").astype(np.float32)
    expr = map_index_to_hgnc(df, "entrez", hgnc, agg="sum")

    rows = []
    for gsm, r in cur_clin.iterrows():
        if gsm not in expr.columns:
            continue
        y = float(r["response"])
        rows.append({
            "sample_id": f"GSE61162_{gsm}",
            "orig_id": gsm,
            "patient_id": f"GSE61162_{gsm}",
            "cohort": "GSE61162",
            "study": "GSE61162",
            "institution": "Figueroa_Meldi_CMML",
            "tier": "Tier1_MDS_RNAseq",
            "platform": "RNAseq_GPL11154",
            "assay": "RNA-seq",
            "cell_type": "CD34+",
            "disease": "CMML",
            "drug": "DEC",
            "regimen_class": "HMA_mono",
            "treatment_stage": "Pre-treatment",
            "y_primary": y,
            "y_strict": y,
        })
    obs = pd.DataFrame(rows).set_index("sample_id")
    expr_lab = expr[obs["orig_id"].tolist()].copy()
    expr_lab.columns = obs.index
    return expr_lab, obs


def load_gse77750(hgnc, gpl10558_map):
    clin = pd.read_csv(NONSEQ / "clinical_metadata/GSE77750_clinical.csv").set_index("geo_accession")
    expr = parse_series_matrix_expr(RAW / "mds_hma_labeled/GSE77750/GSE77750_series_matrix.txt.gz", gpl10558_map)

    lab_rows, h_rows = [], []
    for gsm, r in clin.iterrows():
        if gsm not in expr.columns:
            continue
        diag = str(r.get("diagnosis", "")).strip()
        title = str(r.get("title", "")).lower().replace(" ", "")
        if "healthy" in diag.lower():
            h_rows.append({
                "sample_id": f"GSE77750_Healthy_{gsm}",
                "orig_id": gsm,
                "cohort": "GSE77750_Healthy",
                "assay": "Microarray",
                "cell_type": "CD34+",
                "disease": "Healthy",
            })
            continue
        if "treatment_response" in title:
            y_prim, y_strict, resp_cat = 1.0, 1.0, "Responder"
        elif "progressed_disease" in title:
            y_prim, y_strict, resp_cat = 0.0, 0.0, "PD"
        elif "stable_disease" in title:
            y_prim, y_strict, resp_cat = 0.0, np.nan, "SD"
        else:
            continue
        dis_group = "AML" if "AML" in diag else ("CMML" if "CMML" in diag else "MDS")
        lab_rows.append({
            "sample_id": f"GSE77750_{gsm}",
            "orig_id": gsm,
            "patient_id": f"GSE77750_{gsm}",
            "cohort": "GSE77750",
            "study": "GSE77750",
            "institution": "Prague_Belickova",
            "tier": "Tier2_CrossPlatform_Array",
            "platform": "Microarray_GPL10558",
            "assay": "Microarray",
            "cell_type": "CD34+",
            "disease": dis_group,
            "disease_detail": diag,
            "drug": "AZA",
            "regimen_class": "HMA_mono",
            "treatment_stage": "Pre-treatment",
            "response_detail": resp_cat,
            "y_primary": y_prim,
            "y_strict": y_strict,
            "age": pd.to_numeric(r.get("age"), errors="coerce"),
            "sex": str(r.get("gender", "")),
        })
    obs_lab = pd.DataFrame(lab_rows).set_index("sample_id")
    expr_lab = expr[obs_lab["orig_id"].tolist()].copy()
    expr_lab.columns = obs_lab.index

    obs_h = pd.DataFrame(h_rows).set_index("sample_id")
    expr_h = expr[obs_h["orig_id"].tolist()].copy()
    expr_h.columns = obs_h.index
    return expr_lab, obs_lab, expr_h, obs_h


def load_beataml2(hgnc):
    bdir = RAW / "aml_hma_transfer/BeatAML2"
    clin = pd.read_excel(bdir / "beataml_wv1to4_clinical.xlsx")
    cnt_df = pd.read_csv(bdir / "beataml_waves1to4_counts_dbgap.txt", sep="\t")
    cnt_mat = cnt_df.set_index("stable_id").iloc[:, 3:].astype(np.float32)
    expr = map_index_to_hgnc(cnt_mat, "ensembl", hgnc, agg="sum")

    # WES mutations joined via dbgap_dnaseq_sample -> dbgap_subject_id
    mut_df = pd.read_csv(bdir / "beataml_wes_wv1to4_mutations_dbgap.txt", sep="\t", usecols=["dbgap_sample_id", "symbol"])
    dna_to_subj = clin.dropna(subset=["dbgap_dnaseq_sample", "dbgap_subject_id"]).set_index("dbgap_dnaseq_sample")["dbgap_subject_id"].to_dict()
    mut_df["dbgap_subject_id"] = mut_df["dbgap_sample_id"].map(dna_to_subj)
    subj_muts = mut_df.dropna(subset=["dbgap_subject_id"]).groupby("dbgap_subject_id")["symbol"].apply(lambda s: set(s.dropna().astype(str).str.upper())).to_dict()
    wes_subjects = set(clin.dropna(subset=["dbgap_dnaseq_sample", "dbgap_subject_id"])["dbgap_subject_id"].unique()) | set(subj_muts.keys())
    key_mut_genes = ["TP53", "TET2", "ASXL1", "DNMT3A", "NPM1", "IDH1", "IDH2", "RUNX1", "FLT3", "NRAS", "KRAS", "SRSF2", "SF3B1", "U2AF1", "BCOR", "STAG2"]

    c_rna = clin[clin["dbgap_rnaseq_sample"].astype(str).isin(expr.columns)].copy()
    # Prioritize Initial Diagnosis when deduplicating per subject
    stage_rank = {"Initial Diagnosis": 0, "Residual": 1, "Relapse": 2, "Unknown": 3, "Remission": 4}
    c_rna["_stage_rank"] = c_rna["diseaseStageAtSpecimenCollection"].map(lambda x: stage_rank.get(str(x), 5))
    c_rna["_has_resp"] = c_rna["responseToInductionTx"].isin(["Complete Response", "Complete Response i", "Refractory"]).astype(int)

    reg = c_rna["currentRegimen"].fillna("").astype(str)
    mono_mask = reg.str.strip().str.lower().isin(["azacitidine", "decitabine", "vidaza", "dacogen"])
    ven_mask = reg.str.contains("azacit|decitab|vidaza", case=False) & reg.str.contains("venetoclax|abt-199", case=False)

    def build_rows(sub_df, cohort_name, tier_name, reg_class):
        sub_df = sub_df.sort_values(["_has_resp", "_stage_rank"], ascending=[False, True]).drop_duplicates("dbgap_subject_id")
        rows = []
        for _, r in sub_df.iterrows():
            sid = str(r["dbgap_rnaseq_sample"])
            subj = r["dbgap_subject_id"]
            resp = str(r.get("responseToInductionTx", ""))
            y = 1.0 if resp in ("Complete Response", "Complete Response i") else (0.0 if resp == "Refractory" else np.nan)
            stage = str(r.get("diseaseStageAtSpecimenCollection", ""))
            spec = str(r.get("specimenType", ""))
            cell_t = "BMMNC" if "Bone Marrow" in spec else ("PBMC" if "Peripheral" in spec else "BMMNC")
            drug_str = "DEC" if "decit" in str(r["currentRegimen"]).lower() else "AZA"
            os_ev = 1.0 if str(r.get("vitalStatus", "")).lower() == "dead" else (0.0 if str(r.get("vitalStatus", "")).lower() == "alive" else np.nan)
            rec = {
                "sample_id": f"{cohort_name}_{sid}",
                "orig_id": sid,
                "patient_id": f"BeatAML_{subj}",
                "cohort": cohort_name,
                "study": "BeatAML2",
                "institution": "OHSU_BeatAML",
                "tier": tier_name,
                "platform": "RNAseq_BeatAML2",
                "assay": "RNA-seq",
                "cell_type": cell_t,
                "disease": "AML",
                "drug": f"{drug_str}+VEN" if reg_class == "HMA_Ven" else drug_str,
                "regimen_class": reg_class,
                "treatment_stage": stage,
                "is_initial_dx": int("Initial" in stage),
                "y_primary": y,
                "y_strict": y,
                "age": pd.to_numeric(r.get("ageAtDiagnosis"), errors="coerce"),
                "sex": str(r.get("consensus_sex", "")),
                "bm_blast": pd.to_numeric(r.get("%.Blasts.in.BM", r.get("percentBlastsInBM", np.nan)), errors="coerce"),
                "eln2017": str(r.get("ELN2017", "")),
                "os_days": pd.to_numeric(r.get("overallSurvival"), errors="coerce"),
                "os_event": os_ev,
            }
            has_wes = subj in wes_subjects
            pm = subj_muts.get(subj, set())
            for mg in key_mut_genes:
                rec[f"mut_{mg}"] = (1.0 if mg in pm else 0.0) if has_wes else np.nan
            rows.append(rec)
        return pd.DataFrame(rows).set_index("sample_id"), set(sub_df["dbgap_subject_id"].unique())

    obs_mono, mono_subjs = build_rows(c_rna[mono_mask], "BeatAML2_HMA_mono", "Tier4A_AML_HMA_mono", "HMA_mono")
    obs_ven, ven_subjs = build_rows(c_rna[ven_mask], "BeatAML2_VenHMA", "Tier4B_AML_VenHMA", "HMA_Ven")
    used_subjs = mono_subjs | ven_subjs

    # Strictly unlabeled BeatAML2 AML subjects for pretraining (ZERO subject overlap with HMA/Ven test cohorts!)
    unlab = c_rna[~c_rna["dbgap_subject_id"].isin(used_subjs)].sort_values("_stage_rank").drop_duplicates("dbgap_subject_id")
    # Also exclude any patient whose cumulativeTreatmentRegimens mentions HMA to be ultra-clean
    cum = unlab["cumulativeTreatmentRegimens"].fillna("").astype(str)
    unlab_clean = unlab[~cum.str.contains("azacit|decitab|vidaza|dacogen", case=False)]
    unlab_rows = []
    for _, r in unlab_clean.iterrows():
        sid = str(r["dbgap_rnaseq_sample"])
        spec = str(r.get("specimenType", ""))
        unlab_rows.append({
            "sample_id": f"BeatAML2_unlab_{sid}",
            "orig_id": sid,
            "cohort": "BeatAML2_unlabeled",
            "assay": "RNA-seq",
            "cell_type": "BMMNC" if "Bone Marrow" in spec else "PBMC",
            "disease": "AML",
        })
    obs_unlab = pd.DataFrame(unlab_rows).set_index("sample_id")

    # Ex vivo Venetoclax & Cytarabine AUC dataset
    drugs = pd.read_csv(bdir / "beataml_probit_curve_fits_v4_dbgap.txt", sep="\t", usecols=["dbgap_rnaseq_sample", "inhibitor", "auc", "ic50"])
    ex_rows = {}
    for drug_name in ("Venetoclax", "Cytarabine"):
        sub_d = drugs[(drugs["inhibitor"] == drug_name) & (drugs["dbgap_rnaseq_sample"].astype(str).isin(expr.columns))]
        sub_d = sub_d.groupby("dbgap_rnaseq_sample")["auc"].mean()
        for sid, auc_val in sub_d.items():
            ex_rows.setdefault(str(sid), {"orig_id": str(sid)})[f"exvivo_{drug_name}_AUC"] = float(auc_val)
    obs_ex = pd.DataFrame(list(ex_rows.values()))
    obs_ex["sample_id"] = "BeatAML2_exvivo_" + obs_ex["orig_id"]
    obs_ex = obs_ex.set_index("sample_id")
    # Join subject_id & clinical stage
    sid_meta = c_rna.drop_duplicates("dbgap_rnaseq_sample").set_index("dbgap_rnaseq_sample")
    obs_ex["patient_id"] = obs_ex["orig_id"].map(lambda s: f"BeatAML_{sid_meta.loc[s, 'dbgap_subject_id']}" if s in sid_meta.index else s)
    obs_ex["cohort"] = "BeatAML2_exvivo"
    obs_ex["assay"] = "RNA-seq"
    obs_ex["cell_type"] = "BMMNC"
    obs_ex["disease"] = "AML"

    expr_mono = expr[obs_mono["orig_id"].tolist()].copy(); expr_mono.columns = obs_mono.index
    expr_ven = expr[obs_ven["orig_id"].tolist()].copy(); expr_ven.columns = obs_ven.index
    expr_unlab = expr[obs_unlab["orig_id"].tolist()].copy(); expr_unlab.columns = obs_unlab.index
    expr_ex = expr[obs_ex["orig_id"].tolist()].copy(); expr_ex.columns = obs_ex.index
    return (expr_mono, obs_mono), (expr_ven, obs_ven), (expr_unlab, obs_unlab), (expr_ex, obs_ex)


def load_zenodo_venhma(hgnc):
    zdir = RAW / "aml_hma_transfer/Zenodo_17777357_VenHMA"
    clin = pd.read_excel(zdir / "File1_Cohort_annotation_113pts.xlsx")
    clin["Study_subject_str"] = clin["Study_subject"].astype(str).str.strip()

    # Read Salmon raw gene counts from Raw_RNAseq_data.zip (100% verified!)
    zpath = zdir / "Raw_RNAseq_data.zip"
    series_dict = {}
    with zipfile.ZipFile(zpath) as zf:
        for name in zf.namelist():
            if "__MACOSX" in name or not name.endswith(".quant.genes.sf"):
                continue
            pt_id = Path(name).name.split(".")[0]
            with zf.open(name) as f:
                df = pd.read_csv(f, sep="\t", usecols=["Name", "NumReads"])
            series_dict[pt_id] = df.set_index("Name")["NumReads"].astype(np.float32)
    expr = pd.DataFrame(series_dict)
    expr = map_index_to_hgnc(expr, "ensembl", hgnc, agg="sum")

    key_mut_genes = ["TP53", "TET2", "ASXL1", "DNMT3A", "NPM1", "IDH1", "IDH2", "RUNX1", "FLT3_itd", "FLT3_tkd", "NRAS", "KRAS", "SRSF2", "SF3B1", "U2AF1", "BCOR", "STAG2"]
    rows = []
    for _, r in clin.iterrows():
        pid = r["Study_subject_str"]
        if pid not in expr.columns:
            continue
        rg = str(r.get("Response_group", "")).strip()
        br = str(r.get("Best_response_VEN/HMA", "")).strip()
        y_prim = 1.0 if rg == "responder" else (0.0 if rg == "refractory" else np.nan)
        y_strict = 1.0 if br in ("CR", "CRi", "CRh") else (0.0 if br == "RD" else np.nan)
        os_ev = 1.0 if str(r.get("status", "")).lower() == "dead" else (0.0 if str(r.get("status", "")).lower() == "alive" else np.nan)
        rec = {
            "sample_id": f"ZenodoVenHMA_{pid}",
            "orig_id": pid,
            "patient_id": f"Zenodo_{pid}",
            "cohort": "Zenodo_VenHMA",
            "study": "Zenodo_17777357",
            "institution": "HemaSphere_VenHMA",
            "tier": "Tier4B_AML_VenHMA",
            "platform": f"RNAseq_Batch{int(r['RNASeq_Batch'])}" if pd.notna(r.get("RNASeq_Batch")) else "RNAseq_Zenodo",
            "assay": "RNA-seq",
            "cell_type": str(r.get("Enriched_cells_RNA", "CD34+")),
            "disease": "AML",
            "drug": "HMA+VEN",
            "regimen_class": "HMA_Ven",
            "treatment_stage": "Pre-treatment",
            "response_detail": br,
            "y_primary": y_prim,
            "y_strict": y_strict,
            "bm_blast": pd.to_numeric(r.get("blasts_bm_scr"), errors="coerce"),
            "fab": str(r.get("FAB", "")),
            "os_days": pd.to_numeric(r.get("OS_time_months"), errors="coerce") * 30.4375,
            "os_event": os_ev,
            "pheno_cd34_cd38_neg": pd.to_numeric(r.get("Phenotype_CD34+CD38-"), errors="coerce"),
            "pheno_cd117_cd34_neg": pd.to_numeric(r.get("Phenotype_CD117+CD34-"), errors="coerce"),
        }
        for mg in key_mut_genes:
            if mg in clin.columns:
                val = str(r.get(mg, "")).strip()
                out_k = "mut_FLT3" if mg in ("FLT3_itd", "FLT3_tkd") else f"mut_{mg}"
                cur_v = rec.get(out_k, 0.0)
                rec[out_k] = max(cur_v, 1.0 if val == "Yes" else 0.0)
        rows.append(rec)
    obs = pd.DataFrame(rows).set_index("sample_id")
    expr_lab = expr[obs["orig_id"].tolist()].copy()
    expr_lab.columns = obs.index
    return expr_lab, obs


def load_tcga_laml(hgnc):
    tdir = RAW / "aml_hma_transfer/TCGA_LAML"
    # TCGA_VST_normalized.txt is samples x genes
    vst = pd.read_csv(tdir / "TCGA_VST_normalized.txt", sep="\t", index_col=0).T.astype(np.float32)
    expr = map_index_to_hgnc(vst, "symbol", hgnc, agg="mean")
    hma_clin = pd.read_csv(tdir / "TCGA_HMA15_clin.txt", sep="\t").set_index("ID")

    lab_rows, unlab_rows = [], []
    for sid in expr.columns:
        if sid in hma_clin.index:
            r = hma_clin.loc[sid]
            lab_rows.append({
                "sample_id": f"TCGA_HMA_{sid}",
                "orig_id": sid,
                "patient_id": sid,
                "cohort": "TCGA_LAML_HMA",
                "study": "TCGA_LAML",
                "institution": "TCGA",
                "tier": "Tier4A_AML_HMA_mono",
                "platform": "RNAseq_TCGA_VST",
                "assay": "RNA-seq",
                "cell_type": "BMMNC",
                "disease": "AML",
                "drug": "DEC" if "decit" in str(r["treatment"]).lower() else "AZA",
                "regimen_class": "HMA_mono",
                "treatment_stage": "Pre-treatment",
                "y_primary": np.nan,
                "y_strict": np.nan,
                "age": pd.to_numeric(r.get("Age"), errors="coerce"),
                "os_days": pd.to_numeric(r.get("OS"), errors="coerce"),
                "os_event": pd.to_numeric(r.get("OS_status"), errors="coerce"),
                "dfs_days": pd.to_numeric(r.get("DFS"), errors="coerce"),
                "dfs_event": pd.to_numeric(r.get("DFS_status"), errors="coerce"),
            })
        else:
            unlab_rows.append({
                "sample_id": f"TCGA_unlab_{sid}",
                "orig_id": sid,
                "cohort": "TCGA_LAML_unlabeled",
                "assay": "RNA-seq",
                "cell_type": "BMMNC",
                "disease": "AML",
            })
    obs_lab = pd.DataFrame(lab_rows).set_index("sample_id")
    expr_lab = expr[obs_lab["orig_id"].tolist()].copy(); expr_lab.columns = obs_lab.index
    obs_u = pd.DataFrame(unlab_rows).set_index("sample_id")
    expr_u = expr[obs_u["orig_id"].tolist()].copy(); expr_u.columns = obs_u.index
    return expr_lab, obs_lab, expr_u, obs_u


def load_gse155431(hgnc):
    p = RAW / "aml_hma_transfer/GSE155431/suppl/GSE155431_responder_non_responder_genecounts_FAO.txt.gz"
    df = pd.read_csv(p, sep="\t").set_index("NAME").iloc[:, 1:].astype(np.float32)
    expr = map_index_to_hgnc(df, "symbol", hgnc, agg="sum")
    rows = []
    for col in expr.columns:
        # MRD.neg.PROG.neg = deep durable responder (1), MRD.pos.PROG.pos = refractory/progressive (0)
        if "PROG.neg" in col:
            y_prim = 1.0
            y_strict = 1.0 if "MRD.neg" in col else np.nan
        else:
            y_prim = 0.0
            y_strict = 0.0
        rows.append({
            "sample_id": f"GSE155431_{col}",
            "orig_id": col,
            "patient_id": f"GSE155431_{col}",
            "cohort": "GSE155431",
            "study": "GSE155431",
            "institution": "Colorado_Jordan_Pollyea",
            "tier": "Tier4B_AML_VenHMA",
            "platform": "RNAseq_GPL16791",
            "assay": "RNA-seq",
            "cell_type": "LSC_sorted",
            "disease": "AML",
            "drug": "AZA+VEN",
            "regimen_class": "HMA_Ven",
            "treatment_stage": "Pre-treatment",
            "y_primary": y_prim,
            "y_strict": y_strict,
        })
    obs = pd.DataFrame(rows).set_index("sample_id")
    expr_lab = expr[obs["orig_id"].tolist()].copy(); expr_lab.columns = obs.index
    return expr_lab, obs


# ---------------------------------------------------------------------------
# 3. Unlabeled Myeloid Pretraining Pool
# ---------------------------------------------------------------------------
def load_pretrain_extra(hgnc, gpl570_map):
    expr_list, obs_list = [], []

    # GSE114922 (131 MDS CD34+ RNA-seq counts)
    df114 = pd.read_csv(RAW / "myeloid_pretrain/GSE114922/suppl/GSE114922_Count_table.txt.gz", sep="\t").set_index("ensembl_ID").astype(np.float32)
    e114 = map_index_to_hgnc(df114, "ensembl", hgnc, agg="sum")
    o114 = pd.DataFrame([{"sample_id": f"GSE114922_{c}", "orig_id": c, "cohort": "GSE114922", "assay": "RNA-seq", "cell_type": "CD34+", "disease": "MDS"} for c in e114.columns]).set_index("sample_id")
    e114.columns = o114.index
    expr_list.append(e114); obs_list.append(o114)

    # GSE111085 (67 MDS CD34+ edgeR normalized expression)
    df111 = pd.read_csv(RAW / "myeloid_pretrain/GSE111085/suppl/GSE111085_MDS_genes_edgeR.txt.gz", sep="\t").set_index("gene.name").astype(np.float32)
    e111 = map_index_to_hgnc(df111, "symbol", hgnc, agg="mean")
    o111 = pd.DataFrame([{"sample_id": f"GSE111085_{c}", "orig_id": c, "cohort": "GSE111085", "assay": "RNA-seq", "cell_type": "CD34+", "disease": "MDS"} for c in e111.columns]).set_index("sample_id")
    e111.columns = o111.index
    expr_list.append(e111); obs_list.append(o111)

    # GSE159543 (14 CMML CD34+ featureCounts)
    df159 = pd.read_csv(RAW / "myeloid_pretrain/GSE159543/suppl/GSE159543_raw_feature_counts.txt.gz", sep="\t").set_index("Geneid").iloc[:, 5:].astype(np.float32)
    e159 = map_index_to_hgnc(df159, "ensembl", hgnc, agg="sum")
    o159 = pd.DataFrame([{"sample_id": f"GSE159543_{c}", "orig_id": c, "cohort": "GSE159543", "assay": "RNA-seq", "cell_type": "CD34+", "disease": "CMML"} for c in e159.columns]).set_index("sample_id")
    e159.columns = o159.index
    expr_list.append(e159); obs_list.append(o159)

    # GSE178840 (51 sorted HSC/CMP/GMP MDS bulk RNA-seq)
    s178 = {}
    with tarfile.open(RAW / "scrna_deconv_ref/GSE178840/suppl/GSE178840_RAW.tar") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            gsm = m.name.split("_")[0]
            with gzip.open(tf.extractfile(m), "rt", errors="replace") as gf:
                df = pd.read_csv(gf, sep="\t", header=None)
            if df.shape[1] >= 2:
                # detect header row
                try:
                    float(df.iloc[0, 1])
                except ValueError:
                    df = df.iloc[1:]
                df = df[~df.iloc[:, 0].astype(str).str.startswith("__")]
                s178[gsm] = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values, index=df.iloc[:, 0].astype(str)).astype(np.float32)
    if s178:
        e178_raw = pd.DataFrame(s178)
        id_type = "ensembl" if str(e178_raw.index[0]).startswith("ENSG") else "symbol"
        e178 = map_index_to_hgnc(e178_raw, id_type, hgnc, agg="sum")
        o178 = pd.DataFrame([{"sample_id": f"GSE178840_{c}", "orig_id": c, "cohort": "GSE178840", "assay": "RNA-seq", "cell_type": "HSPC_sorted", "disease": "MDS"} for c in e178.columns]).set_index("sample_id")
        e178.columns = o178.index
        expr_list.append(e178); obs_list.append(o178)

    # Microarray GPL570 pretraining pool: GSE19429 (200), GSE58831 (176), GSE15061 (870)
    for gse, ct, dis in [
        ("GSE19429", "CD34+", "MDS"),
        ("GSE58831", "CD34+", "MDS"),
        ("GSE15061", "BMMNC", "MDS_AML"),
    ]:
        e_arr = parse_series_matrix_expr(RAW / f"myeloid_pretrain/{gse}/{gse}_series_matrix.txt.gz", gpl570_map)
        o_arr = pd.DataFrame([{"sample_id": f"{gse}_{c}", "orig_id": c, "cohort": gse, "assay": "Microarray", "cell_type": ct, "disease": dis} for c in e_arr.columns]).set_index("sample_id")
        e_arr.columns = o_arr.index
        expr_list.append(e_arr); obs_list.append(o_arr)

    return expr_list, obs_list


# ---------------------------------------------------------------------------
# 4. Stability & Drug-Specificity Negative Control (GSE102976, GSE138696, GSE40442)
# ---------------------------------------------------------------------------
def load_stability_arrays(hgnc):
    expr_list, obs_list = [], []
    # GSE102976: Lenalidomide in MDS (Negative control for HMA drug specificity!)
    m16686 = parse_gpl_probe_map("GPL16686", hgnc)
    e102 = parse_series_matrix_expr(RAW / "stability_and_specificity/GSE102976/GSE102976_series_matrix.txt.gz", m16686)
    c102 = pd.read_csv(RAW / "stability_and_specificity/GSE102976/GSE102976_full_clin.txt", sep="\t").set_index("ID")
    rows102 = []
    for gsm in e102.columns:
        if gsm not in c102.index:
            continue
        r = c102.loc[gsm]
        y = float(r["response"]) if pd.notna(r["response"]) else np.nan
        stage = "Pre-treatment" if r["pre-treatment"] == 1 else "Post-Lenalidomide"
        rows102.append({
            "sample_id": f"GSE102976_{gsm}",
            "orig_id": gsm,
            "patient_id": gsm,
            "cohort": "GSE102976_Lenalidomide",
            "study": "GSE102976",
            "assay": "Microarray",
            "cell_type": "BMMNC",
            "disease": "MDS",
            "drug": "Lenalidomide",
            "regimen_class": "NegativeControl_LEN",
            "treatment_stage": stage,
            "y_primary": y,
        })
    o102 = pd.DataFrame(rows102).set_index("sample_id")
    e102 = e102[o102["orig_id"].tolist()].copy(); e102.columns = o102.index
    expr_list.append(e102); obs_list.append(o102)

    # GSE138696: AML Day 0 vs Day 8 Decitabine
    m17586 = parse_gpl_probe_map("GPL17586", hgnc)
    e138 = parse_series_matrix_expr(RAW / "stability_and_specificity/GSE138696/GSE138696_series_matrix.txt.gz", m17586)
    c138 = pd.read_csv(RAW / "stability_and_specificity/GSE138696/GSE138696_clin.txt", sep="\t")
    id_col = c138.columns[0]
    c138 = c138.set_index(id_col)
    rows138 = []
    for gsm in e138.columns:
        st = "Post-DEC"
        if gsm in c138.index:
            row_str = " ".join(str(v) for v in c138.loc[gsm].values).lower()
            st = "Pre-treatment" if ("d0" in row_str or "day 0" in row_str or "pre" in row_str or "control" in row_str) else "Post-DEC_D8"
        rows138.append({
            "sample_id": f"GSE138696_{gsm}",
            "orig_id": gsm,
            "patient_id": gsm,
            "cohort": "GSE138696_DEC_D0D8",
            "study": "GSE138696",
            "assay": "Microarray",
            "cell_type": "AML_blasts",
            "disease": "AML",
            "drug": "DEC",
            "regimen_class": "Stability_PrePost",
            "treatment_stage": st,
            "y_primary": np.nan,
        })
    o138 = pd.DataFrame(rows138).set_index("sample_id")
    e138 = e138[o138["orig_id"].tolist()].copy(); e138.columns = o138.index
    expr_list.append(e138); obs_list.append(o138)

    return expr_list, obs_list


# ---------------------------------------------------------------------------
# 5. Single-Sample Transformations & AnnData Assembly
# ---------------------------------------------------------------------------
def to_single_sample_rank_and_log2(raw_mat: np.ndarray, assays: list) -> tuple:
    """
    Zero-leakage single-sample normalization:
      - log2_norm: log2(CPM + 1) for RNA-seq raw counts (or keep log2 for Microarray/VST)
      - rank_quantile: single-sample percentile rank in [0, 1] across canonical genes (ties averaged)
    """
    n_samples, n_genes = raw_mat.shape
    log2_norm = np.zeros_like(raw_mat, dtype=np.float32)
    rank_q = np.zeros_like(raw_mat, dtype=np.float32)

    for i in range(n_samples):
        v = raw_mat[i].astype(np.float64)
        nan_mask = np.isnan(v)
        if nan_mask.any():
            v = np.where(nan_mask, np.nanmedian(v), v)
        if assays[i] == "RNA-seq" and np.nanmax(v) > 50.0:
            # Raw counts -> CPM -> log2(CPM + 1)
            s = np.sum(np.clip(v, 0.0, None))
            cpm = np.clip(v, 0.0, None) * (1e6 / max(s, 1.0))
            lv = np.log2(cpm + 1.0)
        else:
            lv = v
        log2_norm[i] = lv.astype(np.float32)
        # Single-sample rank-quantile in [0, 1]
        r = rankdata(lv, method="average")
        rank_q[i] = ((r - 1.0) / max(n_genes - 1, 1)).astype(np.float32)

    return rank_q, log2_norm


def assemble_anndata(expr_dfs: list, obs_dfs: list, canonical_genes: list) -> ad.AnnData:
    obs = pd.concat(obs_dfs, axis=0, sort=False)
    # Reindex each cohort onto canonical_genes (missing filled with NaN -> handled per-sample)
    mats = []
    for e in expr_dfs:
        sub = e.reindex(canonical_genes)
        mats.append(sub.values.T.astype(np.float32))
    raw_mat = np.vstack(mats)
    assays = obs["assay"].fillna("RNA-seq").astype(str).tolist()
    rank_q, log2_norm = to_single_sample_rank_and_log2(raw_mat, assays)

    # Convert object columns to clean strings so h5ad writes cleanly
    for col in obs.columns:
        if obs[col].dtype == object:
            obs[col] = obs[col].fillna("").astype(str)

    adata = ad.AnnData(
        X=rank_q,
        obs=obs,
        var=pd.DataFrame(index=pd.Index(canonical_genes, name="gene")),
    )
    adata.layers["log2_norm"] = log2_norm
    adata.layers["raw_expr"] = np.nan_to_num(raw_mat, nan=0.0).astype(np.float32)
    return adata


def main():
    print("=== Phase 0.5: Building Zero-Leakage Unified Multi-Cohort Data Warehouse ===")
    hgnc = build_hgnc_maps()
    gpl10558_map = parse_gpl_probe_map("GPL10558", hgnc)
    gpl570_map = parse_gpl_probe_map("GPL570", hgnc)

    print("\n[1/4] Loading Layer 1 & 2 Labeled Cohorts...")
    e281, o281, e281_h, o281_h = load_gse281562(hgnc)
    e274, o274, e274_s, o274_s = load_gse274999(hgnc)
    e76, o76, e76_s, o76_s = load_gse76203(hgnc)
    e272, o272, e272_s, o272_s = load_gse272173(hgnc)
    e61, o61 = load_gse61162(hgnc)
    e77, o77, e77_h, o77_h = load_gse77750(hgnc, gpl10558_map)
    (eb_mono, ob_mono), (eb_ven, ob_ven), (eb_u, ob_u), (eb_ex, ob_ex) = load_beataml2(hgnc)
    ezen, ozen = load_zenodo_venhma(hgnc)
    etcga, otcga, etcga_u, otcga_u = load_tcga_laml(hgnc)
    e155, o155 = load_gse155431(hgnc)

    labeled_exprs = [e281, e274, e76, e272, e61, e77, eb_mono, eb_ven, ezen, etcga, e155]
    labeled_obs = [o281, o274, o76, o272, o61, o77, ob_mono, ob_ven, ozen, otcga, o155]

    print("\n[2/4] Loading Layer 3 Unlabeled Myeloid Pretraining Pool...")
    pre_extra_e, pre_extra_o = load_pretrain_extra(hgnc, gpl570_map)
    pre_exprs = [e281_h, e77_h, eb_u, etcga_u] + pre_extra_e
    pre_obs = [o281_h, o77_h, ob_u, otcga_u] + pre_extra_o

    print("\n[3/4] Loading Stability & Drug-Specificity Negative Control Cohorts...")
    stab_arr_e, stab_arr_o = load_stability_arrays(hgnc)
    stab_exprs = [e274_s, e76_s, e272_s] + stab_arr_e
    stab_obs = [o274_s, o76_s, o272_s] + stab_arr_o

    # Determine canonical HGNC protein-coding gene intersection across all major RNA-seq + GPL10558 + GPL570
    core_gene_sets = [set(e.index) for e in [e281, e274, e76, e272, e61, e77, eb_mono, ezen]]
    shared_core = set.intersection(*core_gene_sets)
    # Also intersect with GPL570 pretrain so RNA-seq + Microarray share exact gene set
    shared_all = sorted(shared_core & set(pre_extra_e[-1].index))
    print(f"\n[GENE SPACE] Intersection across all 8 core labeled cohorts = {len(shared_core)}; with GPL570 = {len(shared_all)}")

    # Verify HMA-29 and LSC17 coverage in canonical_genes
    hma29_genes = set(json.loads((NONSEQ / "pathway_priors/HMA29_Guo2026_weights.json").read_text())["weights"].keys())
    lsc17_raw = json.loads((NONSEQ / "pathway_priors/LSC17_Ng2016_weights.json").read_text())
    lsc17_genes = {hgnc["symbol"].get(g, g) for g in lsc17_raw["weights"].keys()}
    missing_hma29 = hma29_genes - set(shared_all)
    missing_lsc17 = lsc17_genes - set(shared_all)
    print(f"  HMA-29 in canonical_genes: {len(hma29_genes - missing_hma29)}/29 (missing: {missing_hma29})")
    print(f"  LSC17 in canonical_genes: {len(lsc17_genes - missing_lsc17)}/17 (missing: {missing_lsc17})")
    # Add back any HMA-29 / LSC17 genes present in core RNA-seq even if absent from GPL570
    canonical_genes = sorted(set(shared_all) | (hma29_genes & shared_core) | (lsc17_genes & shared_core))
    (PROC / "canonical_genes.json").write_text(json.dumps(canonical_genes, indent=2), encoding="utf-8")

    print("\n[4/4] Assembling and Saving Zero-Leakage .h5ad Files...")
    ad_labeled = assemble_anndata(labeled_exprs, labeled_obs, canonical_genes)
    ad_pretrain = assemble_anndata(pre_exprs, pre_obs, canonical_genes)
    ad_exvivo = assemble_anndata([eb_ex], [ob_ex], canonical_genes)
    ad_stab = assemble_anndata(stab_exprs, stab_obs, canonical_genes)

    ad_labeled.write_h5ad(PROC / "labeled_cohorts.h5ad")
    ad_pretrain.write_h5ad(PROC / "pretrain_unlabeled.h5ad")
    ad_exvivo.write_h5ad(PROC / "beataml2_exvivo.h5ad")
    ad_stab.write_h5ad(PROC / "stability_specificity.h5ad")

    # Leakage & Duplicate Patient Audit:
    # 1) Check BeatAML subject overlap between labeled and pretrain
    lab_pats = set(ad_labeled.obs["patient_id"].astype(str))
    pre_ids = set(ad_pretrain.obs["orig_id"].astype(str))
    lab_orig = set(ad_labeled.obs["orig_id"].astype(str))
    overlap_orig = lab_orig & pre_ids

    # 2) Check pairwise Spearman correlation between GSE76203 and GSE274999 (same Pimanda lab!)
    m76 = ad_labeled[ad_labeled.obs["cohort"] == "GSE76203"].X
    m274 = ad_labeled[ad_labeled.obs["cohort"] == "GSE274999"].X
    id76 = ad_labeled[ad_labeled.obs["cohort"] == "GSE76203"].obs["patient_id"].tolist()
    id274 = ad_labeled[ad_labeled.obs["cohort"] == "GSE274999"].obs["patient_id"].tolist()
    corr_mat = np.corrcoef(m76, m274)[: len(id76), len(id76) :]
    max_corr = float(np.max(corr_mat))
    mi, mj = np.unravel_index(np.argmax(corr_mat), corr_mat.shape)
    pimanda_check = {
        "n_GSE76203": len(id76),
        "n_GSE274999": len(id274),
        "max_pairwise_rank_corr": round(max_corr, 4),
        "closest_pair": [id76[int(mi)], id274[int(mj)]],
        "median_pairwise_rank_corr": round(float(np.median(corr_mat)), 4),
        "suspected_duplicate_gt_0.97": bool(max_corr > 0.97),
    }

    # Generate Table 1 cohort summary
    t1_rows = []
    for cname, grp in ad_labeled.obs.groupby("cohort", sort=False):
        y_p = grp["y_primary"].dropna()
        y_s = grp["y_strict"].dropna()
        os_n = grp["os_days"].notna().sum() if "os_days" in grp.columns else 0
        t1_rows.append({
            "Cohort": cname,
            "Tier": grp["tier"].iloc[0],
            "Assay": grp["assay"].iloc[0],
            "CellType": "/".join(sorted(grp["cell_type"].unique())),
            "Disease": "/".join(sorted(grp["disease"].unique())),
            "Drug": "/".join(sorted(grp["drug"].unique())),
            "N_total": len(grp),
            "N_primary_labeled": len(y_p),
            "N_R": int((y_p == 1).sum()),
            "N_NR": int((y_p == 0).sum()),
            "R_rate": round(float((y_p == 1).mean()), 3) if len(y_p) else np.nan,
            "N_strict_labeled": len(y_s),
            "N_OS": int(os_n),
        })
    t1 = pd.DataFrame(t1_rows)
    t1.to_csv(RESULTS / "table1_cohort_summary.csv", index=False, encoding="utf-8-sig")

    audit_info = {
        "canonical_genes": len(canonical_genes),
        "labeled_shape": list(ad_labeled.shape),
        "pretrain_shape": list(ad_pretrain.shape),
        "pretrain_cohort_counts": ad_pretrain.obs["cohort"].value_counts().to_dict(),
        "exvivo_shape": list(ad_exvivo.shape),
        "stability_shape": list(ad_stab.shape),
        "stability_cohort_counts": ad_stab.obs["cohort"].value_counts().to_dict(),
        "orig_id_overlap_labeled_vs_pretrain": sorted(overlap_orig),
        "pimanda_lab_overlap_check": pimanda_check,
    }
    (RESULTS / "phase0_leakage_and_overlap_audit.json").write_text(json.dumps(audit_info, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== TABLE 1: LABELED COHORTS SUMMARY ===")
    print(t1.to_string(index=False))
    print("\n=== PRETRAIN UNLABELED CORPUS ===")
    print(f"Total unlabeled profiles: {ad_pretrain.n_obs} x {ad_pretrain.n_vars} genes")
    for k, v in audit_info["pretrain_cohort_counts"].items():
        print(f"  {k:24s}: {v}")
    print("\n=== LEAKAGE & OVERLAP AUDIT ===")
    print(f"  Overlap orig_id (labeled vs pretrain): {len(overlap_orig)}")
    print(f"  Pimanda lab GSE76203 vs GSE274999 max rank-corr: {pimanda_check['max_pairwise_rank_corr']} (median={pimanda_check['median_pairwise_rank_corr']}, suspected_dup={pimanda_check['suspected_duplicate_gt_0.97']})")
    print("DONE Phase 0.5!")


if __name__ == "__main__":
    main()
