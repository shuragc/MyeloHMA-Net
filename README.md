# MyeloHMA-Net (v2.0.0)

<!-- ZENODO-DOI-BADGE:START -->
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25156014.svg)](https://doi.org/10.5281/zenodo.25156014)
<!-- ZENODO-DOI-BADGE:END -->

**Purity-Invariant Pathway-Token Deep Learning for Hypomethylating Agent Response Across Myeloid Neoplasms: Multi-Cohort Validation, Regimen Boundaries, and Reproducibility Audit**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-orange.svg)](https://pytorch.org/)

Zero-leakage, single-sample transcriptomic deep learning framework (`MyeloHMA-Net`) and TRIPOD+AI-compliant pan-myeloid benchmark spanning **2,867 non-overlapping myeloid transcriptomes** across four disjoint pools:
- **Pool 1 (`n = 2,000`)**: Unlabeled myeloid profiles for self-supervised pretraining (0 overlap with clinical cohorts).
- **Pool 2 (`n = 386` unique patients, 12 clinical cohorts)**: `278` primary response-labeled patients across MDS, CMML, and AML (HMA monotherapy & HMA+Venetoclax) + `108` exploratory OS-only AML patients.
- **Pool 3 (`n = 259` paired same-specimen *ex vivo* AML screens)**: BeatAML 2.0 (`n = 153`) and FPMTB Zenodo `7274740` (`n = 106`, 100% outside SSL).
- **Pool 4 (`n = 222`)**: Four pre- vs on-/post-HMA longitudinal cohorts + non-HMA MDS lenalidomide negative control (`GSE102976`, `n = 50`).

---

## Key Highlights (v2 Locked Benchmark)

- **Strictly Single-Sample, Zero-Leakage Preprocessing**: Per-sample Rank-Quantile scaling onto 17,192 canonical HGNC protein-coding genes + single-sample NNLS bone marrow deconvolution (`GSE116256`, 40,307 single cells, 12 lineages) — zero `ComBat`, zero cohort z-scoring, scale-invariant across RNA-seq counts, TPM, and Microarray.
- **Self-Supervised Purity-Invariant Pathway-Token Transformer**: 131,697-parameter sparse biological tokenizer (202 pathways, 17,747 edges) pretrained on 2,000 unlabeled myeloid profiles via Masked Pathway Modeling ($R^2 = 0.8095$) + *In-Silico* Purity-Mixing Contrastive Learning (purity cosine invariance **0.9889** vs 0.8445 without purity SSL), fused with a purity-augmented convex gene residual (`models/myelohma_v2_locked.pt`).
- **Pre-Specified Tier 1 LOCO-CV (`n = 140`) & Pure-CD34+ → Unsorted BMMNC Transfer (`n = 126`)**:
  - `MyeloHMA-Net` leads both equal-study **Macro-5 (`0.7165`)** and pooled **Micro-140 (`0.5850`)** AUROC among all zero-leakage methods (`GSE274999` = **0.7625**; true WHO CMML `n = 24` = **0.7630**, $p = 0.037$).
  - Trained exclusively on verified sorted CD34+ studies (`n = 126`), `MyeloHMA-Net` transfers zero-shot to unsorted BMMNC `GSE61162` (**0.6875**) and same-specimen BeatAML 2.0 *ex vivo* azacytidine sensitivity (`n = 151`, $\rho = -0.223, p = 0.0058$; strictly outside-SSL `n = 61`, $\rho = -0.310, p = 0.015$), whereas `Rank_ElasticNet` collapses ($p = 0.365$).
- **Regimen Boundary in AML HMA+Venetoclax (`n = 68` Internal + `n = 38` Untouched External)**:
  - Zero-shot HMA-monotherapy `MyeloHMA-Net` inverts in mixed-line AML HMA+Ven (`Zenodo` `n = 68`: AUROC = `0.449`, OS HR = `1.50`, $p = 0.0075$, KM median `8.8 vs 21.1` months).
  - `MyeloHMA-VenAdapter` reaches `Zenodo` AUROC = **0.819** (strict excl. MLFS `n = 59` = **0.747**; double-nested clinical gain $\Delta\text{AUROC} = +0.154$, Firth OR = `2.94`, $p = 0.0011$) and pooled untouched external transfer (`n = 38`: **0.619**; verified frontline BeatAML2 `n = 8`: **0.800**), outperforming single-gene `-MECOM` externally (`0.492`) while transparently matching parsimonious 9-gene apoptosis ridge regression (`0.843` / `0.586`, $p = 0.40$).

---

## Quick Start: Single-Patient Zero-Leakage Inference CLI

Run single-patient inference directly on CPU or GPU using the locked v2 checkpoint (`models/myelohma_v2_locked.pt`) — accepts raw counts, TPM/FPKM, or Microarray log2 CSV/TSV with HGNC gene symbols or Ensembl IDs:

```bash
pip install -r requirements.txt

python scripts/predict_single_patient.py \
  --input examples/example_two_patients.csv \
  --output examples/example_predictions.json \
  --cpu
```

Outputs per patient:
1. Calibrated HMA-monotherapy response probability (`MyeloHMA-Net` Final + `PathTransformer`) & 5-fold ensemble epistemic uncertainty (SD).
2. Single-sample `GSE116256` 12-lineage bone marrow microenvironment deconvolution (`HSPC_purity`, `Mono_burden`, `Lymphoid_TNK`, `log2_LSC_vs_Mono`).
3. Individualized Top-5 pro-sensitivity & Top-5 resistance pathway attributions (Signed Pathway-Token Integrated Gradients).
4. Companion AML HMA+Venetoclax apoptosis-axis readout (`BCL2−MCL1`, `BCL2−BCL2L1`, `MECOM`).

> **Research-Use Disclaimer**: Locked probability thresholds can drift under assay/platform shifts (unsupervised logit centering is recommended for batch deployment) and should **not** be used to withhold clinical HMA or HMA+Venetoclax therapy.

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `scripts/predict_single_patient.py` | Standalone zero-leakage single-patient inference CLI (defaults to `models/myelohma_v2_locked.pt`) |
| `scripts/myelohma_model.py` | `SparsePathwayTokenizer`, `MyeloHMANet`, `VenetoclaxResidualAdapter`, class-conditional SupCon & MMD losses |
| `scripts/firth_logit.py` | Exact Firth bias-reduced penalized logistic regression & Heinze–Schemper PLR tests |
| `scripts/phase0_build_unified_data.py` | Unified `.h5ad` warehouse builder & overlap audit |
| `scripts/phase0b_deconv_and_pathways.py` | `GSE116256` single-cell NNLS deconvolution & 202 sparse pathway tokens |
| `scripts/phase2a_pretrain_myelohmanet.py` | GPU self-supervised pretraining (`n = 2,000` unlabeled myeloid profiles) |
| `scripts/phase2b_v2_master_benchmark.py` | v2 master benchmark (Tier 1 LOCO/LOIO, Pure-CD34+ transfer, dual *ex vivo* screens, 11-comparator Tier 4B) |
| `scripts/phase4_v2_nested_cv_subgroups_audit.py` | Double-nested 5-fold CV, Firth multivariable models, WHO/genomic subgroups, & `HMA-29` script-level audit |
| `scripts/phase5_v2_generate_all_figures.py` | Publication figure generator (Figures 1–6, 300 DPI PNG + vector PDF) |
| `models/myelohma_v2_locked.pt` | Locked 5-member v2 `MyeloHMA-Net` checkpoint (`n = 140` clean zero-leakage) |
| `models/myelohma_pretrained.pt` | Self-supervised pretrained backbone (`n = 2,000` with purity mixing) |
| `models/myelohma_pretrained_no_purity.pt` | Ablation pretrained backbone (`n = 2,000` without purity mixing) |
| `data/processed/` | Lightweight inference assets (`canonical_genes.json`, `pathway_tokens.json`, `bm_deconv_reference.npz`, HVGs) |
| `data/non_sequencing/` | HGNC canonical gene mapping table & curated pathway prior GMT/weight files |
| `examples/` | Sample two-patient expression CSV & verified JSON inference report |
| `results/publication_tables/` | Manuscript Tables 1–4 and Additional Files Tables S1–S5 (CSV) |

---

## Data Availability & Full Reproduction

All primary datasets are publicly available from their original repositories (raw third-party patient matrices are **not** redistributed here):
- **NCBI GEO**: `GSE281562`, `GSE274999`, `GSE76203`, `GSE272173`, `GSE61162`, `GSE77750`, `GSE270621`, `GSE155431`, `GSE116256`, `GSE102976`, `GSE138696`, `GSE114922`, `GSE111085`, `GSE156008`, `GSE159543`, `GSE178840`, `GSE19429`, `GSE58831`, `GSE15061`
- **BeatAML 2.0**: https://github.com/biodev/beataml2.0_data
- **TCGA-LAML**: Genomic Data Commons (GDC)
- **Zenodo Clinical & Ex Vivo Cohorts**: `doi:10.5281/zenodo.17777357` (Vänttinen et al., *HemaSphere* 2026) and `doi:10.5281/zenodo.7274740` (FPMTB; Malani et al., *Cancer Discov* 2022)

## Citation

See [`CITATION.cff`](CITATION.cff) for machine-readable citation metadata.
