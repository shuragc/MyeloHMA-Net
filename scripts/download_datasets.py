#!/usr/bin/env python3
"""
Download public MDS/CMML/AML HMA transcriptomic datasets and non-sequencing
reference resources (clinical metadata, mutations, ex vivo drug sensitivity,
pathway gene sets, gene ID mappings, platform annotations).

Uses Python standard library only (no third-party dependencies required).
"""

import argparse
import gzip
import hashlib
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "Mozilla/5.0 (compatible; MyeloidHMAPredictorResearch/1.0)"
MAX_FILE_BYTES = 450 * 1024 * 1024  # 450 MB cap per single file
REQUEST_DELAY = 0.35


def make_opener():
    ctx = ssl.create_default_context()
    handler = urllib.request.HTTPSHandler(context=ctx)
    opener = urllib.request.build_opener(handler)
    opener.addheaders = [("User-Agent", USER_AGENT)]
    return opener


OPENER = make_opener()


def check_network() -> bool:
    """Quick connectivity check so sandboxed runs fail fast instead of hanging."""
    test_url = "https://ftp.ncbi.nlm.nih.gov/geo/"
    try:
        req = urllib.request.Request(test_url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with OPENER.open(req, timeout=10) as resp:
            return resp.status < 400
    except Exception as e:
        print(f"NETWORK_UNAVAILABLE: {e}", file=sys.stderr, flush=True)
        return False


def http_get_text(url: str, timeout: int = 35, retries: int = 2) -> str:
    last_err = None
    for attempt in range(retries + 1):
        time.sleep(REQUEST_DELAY * (attempt + 1))
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with OPENER.open(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception as e:
            last_err = e
    raise last_err


def http_head_size(url: str, timeout: int = 20):
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with OPENER.open(req, timeout=timeout) as resp:
            cl = resp.headers.get("Content-Length")
            return int(cl) if cl and cl.isdigit() else None
    except Exception:
        return None


def download_file(url: str, dest: Path, max_bytes: int = MAX_FILE_BYTES, timeout: int = 180, retries: int = 2) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "url": url,
        "path": str(dest),
        "status": "pending",
        "size_bytes": 0,
        "sha256": None,
        "note": "",
    }
    if dest.exists() and dest.stat().st_size > 0:
        record["status"] = "exists"
        record["size_bytes"] = dest.stat().st_size
        print(f"    [EXISTS] {dest.name} ({record['size_bytes']/1024**2:.2f} MB)", flush=True)
        return record

    est_size = http_head_size(url)
    if est_size is not None and est_size > max_bytes:
        record["status"] = "skipped_too_large"
        record["size_bytes"] = est_size
        record["note"] = f"File size {est_size / 1024**2:.1f} MB exceeds limit {max_bytes / 1024**2:.0f} MB"
        print(f"    [SKIP >{max_bytes/1024**2:.0f}MB] {dest.name} ({est_size/1024**2:.1f} MB)", flush=True)
        return record

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for attempt in range(retries + 1):
        time.sleep(REQUEST_DELAY * (attempt + 1))
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            h = hashlib.sha256()
            total = 0
            with OPENER.open(req, timeout=timeout) as resp, open(tmp_dest, "wb") as f:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        f.close()
                        tmp_dest.unlink(missing_ok=True)
                        record["status"] = "skipped_too_large"
                        record["size_bytes"] = total
                        record["note"] = f"Stream exceeded {max_bytes / 1024**2:.0f} MB"
                        print(f"    [SKIP >{max_bytes/1024**2:.0f}MB] {dest.name}", flush=True)
                        return record
                    f.write(chunk)
                    h.update(chunk)
            tmp_dest.replace(dest)
            record["status"] = "downloaded"
            record["size_bytes"] = total
            record["sha256"] = h.hexdigest()[:16]
            print(f"    [OK] {dest.name} ({total/1024**2:.2f} MB)", flush=True)
            return record
        except Exception as e:
            tmp_dest.unlink(missing_ok=True)
            last_err = e
    record["status"] = "failed"
    record["note"] = str(last_err)
    print(f"    [FAIL] {dest.name}: {last_err}", flush=True)
    return record


def geo_series_prefix(gse: str) -> str:
    num = gse.replace("GSE", "")
    if len(num) <= 3:
        return "GSEnnn"
    return "GSE" + num[:-3] + "nnn"


def geo_platform_prefix(gpl: str) -> str:
    num = gpl.replace("GPL", "")
    if len(num) <= 3:
        return "GPLnnn"
    return "GPL" + num[:-3] + "nnn"


def list_apache_dir(url: str) -> list:
    try:
        html = http_get_text(url, timeout=30)
    except Exception:
        return []
    hrefs = re.findall(r'href="([^"]+)"', html)
    files = []
    for h in hrefs:
        if (
            h.startswith("?")
            or h.startswith("/")
            or h.startswith("../")
            or h.startswith("#")
            or h.endswith("/")
            or "://" in h
            or ":" in h
            or "/" in h
        ):
            continue
        files.append(h)
    return sorted(set(files))


def inspect_series_matrix(gz_path: Path) -> dict:
    info = {"samples": 0, "title": "", "platform": "", "characteristics_keys": []}
    if not gz_path.exists():
        return info
    try:
        keys = set()
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("!Series_title"):
                    info["title"] = line.split("\t", 1)[1].strip().strip('"')
                elif line.startswith("!Series_platform_id"):
                    info["platform"] = line.split("\t", 1)[1].strip().strip('"')
                elif line.startswith("!Sample_geo_accession"):
                    parts = line.rstrip("\n").split("\t")[1:]
                    info["samples"] = len([p for p in parts if p.strip()])
                elif line.startswith("!Sample_characteristics_ch"):
                    parts = line.rstrip("\t\n").split("\t")[1:8]
                    for p in parts:
                        p = p.strip().strip('"')
                        if ":" in p:
                            keys.add(p.split(":", 1)[0].strip())
                elif line.startswith("!series_matrix_table_begin"):
                    break
        info["characteristics_keys"] = sorted(keys)[:20]
    except Exception as e:
        info["error"] = str(e)
    return info


def download_geo_series(gse: str, out_dir: Path, include_suppl: bool = True, max_suppl_mb: int = 300) -> dict:
    prefix = geo_series_prefix(gse)
    base_url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}"
    entry = {"accession": gse, "dir": str(out_dir), "files": [], "matrix_summary": []}

    # 1. Series matrix (contains clinical/sample metadata + microarray expression)
    matrix_url = f"{base_url}/matrix/"
    matrix_files = list_apache_dir(matrix_url)
    for fn in matrix_files:
        if fn.endswith(".txt.gz"):
            res = download_file(matrix_url + fn, out_dir / fn, max_bytes=MAX_FILE_BYTES)
            entry["files"].append(res)
            if res["status"] in ("downloaded", "exists"):
                entry["matrix_summary"].append(inspect_series_matrix(out_dir / fn))

    # 2. Supplementary files (RNA-seq counts / TPM / clinical tables)
    if include_suppl:
        suppl_url = f"{base_url}/suppl/"
        suppl_files = list_apache_dir(suppl_url)
        for fn in suppl_files:
            lower = fn.lower()
            if any(lower.endswith(ext) for ext in (".idat.gz", ".bam", ".fastq.gz", ".bed.gz", ".bw", ".bigwig", ".cel.gz")):
                entry["files"].append({
                    "url": suppl_url + fn,
                    "path": str(out_dir / "suppl" / fn),
                    "status": "skipped_non_expression",
                    "size_bytes": 0,
                    "note": "Skipped raw/binary file",
                })
                continue
            res = download_file(
                suppl_url + fn,
                out_dir / "suppl" / fn,
                max_bytes=max_suppl_mb * 1024 * 1024,
            )
            entry["files"].append(res)

    return entry


def download_beataml2(out_dir: Path) -> dict:
    entry = {"accession": "BeatAML2", "dir": str(out_dir), "files": []}
    api_url = "https://api.github.com/repos/biodev/beataml2.0_data/contents"
    target_keywords = [
        "clinical.xlsx",
        "counts_dbgap",
        "probit_curve_fits",
        "mutations_dbgap",
        "sample_mapping",
        "drug_families",
    ]
    items = []
    default_branch = "main"
    try:
        repo_meta = json.loads(http_get_text("https://api.github.com/repos/biodev/beataml2.0_data"))
        default_branch = repo_meta.get("default_branch", "main")
        items = json.loads(http_get_text(api_url))
    except Exception as e:
        entry["api_warning"] = f"GitHub API fallback triggered: {e}"
        # Direct known filenames fallback
        known_files = [
            "beataml_wv1to4_clinical.xlsx",
            "beataml_waves1to4_norm_exp_dbgap.txt",
            "beataml_waves1to4_counts_dbgap.txt",
            "beataml_probit_curve_fits_v4_dbgap.txt",
            "beataml_wes_wv1to4_mutations_dbgap.txt",
            "beataml_waves1to4_sample_mapping.xlsx",
            "beataml_drug_families.xlsx",
        ]
        items = [
            {
                "type": "file",
                "name": fn,
                "download_url": f"https://raw.githubusercontent.com/biodev/beataml2.0_data/{default_branch}/{fn}",
            }
            for fn in known_files
        ]

    for item in items:
        if not isinstance(item, dict) or item.get("type") != "file":
            continue
        name = item.get("name", "")
        if not any(k in name.lower() for k in target_keywords):
            continue
        dl_url = item.get("download_url")
        if not dl_url:
            continue
        dest = out_dir / name
        res = download_file(dl_url, dest, max_bytes=350 * 1024 * 1024)
        # Detect Git LFS pointer file and re-fetch via media.githubusercontent.com
        if res["status"] in ("downloaded", "exists") and dest.exists() and dest.stat().st_size < 1024:
            try:
                head_txt = dest.read_text(encoding="utf-8", errors="ignore")
                if "git-lfs.github.com/spec/v1" in head_txt:
                    dest.unlink()
                    lfs_url = f"https://media.githubusercontent.com/media/biodev/beataml2.0_data/{default_branch}/{urllib.parse.quote(name)}"
                    print(f"    [LFS] Re-fetching {name} via Git LFS media URL...", flush=True)
                    res = download_file(lfs_url, dest, max_bytes=350 * 1024 * 1024)
                    res["note"] = (res.get("note", "") + " [fetched via Git LFS media URL]").strip()
            except Exception:
                pass
        entry["files"].append(res)
    return entry


def download_zenodo_record(record_id: str, out_dir: Path) -> dict:
    entry = {"accession": f"Zenodo_{record_id}", "dir": str(out_dir), "files": []}
    api_url = f"https://zenodo.org/api/records/{record_id}"
    try:
        meta = json.loads(http_get_text(api_url))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "record_metadata.json").write_text(
            json.dumps({
                "id": meta.get("id"),
                "doi": meta.get("doi"),
                "title": meta.get("metadata", {}).get("title"),
                "publication_date": meta.get("metadata", {}).get("publication_date"),
                "files": [{"key": f.get("key"), "size": f.get("size")} for f in meta.get("files", [])],
            }, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        for fobj in meta.get("files", []):
            fname = fobj.get("key")
            links = fobj.get("links", {})
            furl = links.get("content") or links.get("self")
            if not fname:
                continue
            if not furl or not furl.endswith("/content"):
                furl = f"https://zenodo.org/records/{record_id}/files/{urllib.parse.quote(fname)}?download=1"
            res = download_file(furl, out_dir / fname, max_bytes=350 * 1024 * 1024)
            entry["files"].append(res)
    except Exception as e:
        entry["error"] = str(e)
        print(f"    [FAIL] Zenodo {record_id}: {e}", flush=True)
    return entry


def download_non_sequencing_priors(base_dir: Path) -> dict:
    entry = {"accession": "NonSequencingPriors", "dir": str(base_dir), "files": []}

    pathway_dir = base_dir / "pathway_priors"
    enrichr_libs = {
        "MSigDB_Hallmark_2020.gmt": "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=MSigDB_Hallmark_2020",
        "KEGG_2021_Human.gmt": "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=KEGG_2021_Human",
        "Reactome_2022.gmt": "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=Reactome_2022",
        "GO_Biological_Process_2023.gmt": "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=GO_Biological_Process_2023",
        "WikiPathway_2023_Human.gmt": "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=WikiPathway_2023_Human",
    }
    for fname, url in enrichr_libs.items():
        entry["files"].append(download_file(url, pathway_dir / fname, max_bytes=100 * 1024 * 1024))

    annot_dir = base_dir / "gene_annotations"
    hgnc_url = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
    entry["files"].append(download_file(hgnc_url, annot_dir / "hgnc_complete_set.txt", max_bytes=100 * 1024 * 1024))

    for gpl in ("GPL10558", "GPL570"):
        p_prefix = geo_platform_prefix(gpl)
        p_url = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{p_prefix}/{gpl}/annot/"
        p_files = list_apache_dir(p_url)
        for fn in p_files:
            if fn.endswith(".annot.gz"):
                entry["files"].append(download_file(p_url + fn, annot_dir / fn, max_bytes=100 * 1024 * 1024))

    lsc17 = {
        "source": "Ng et al., Nature 2016 (A 17-gene stemness score for rapid determination of risk in acute leukaemia)",
        "weights": {
            "DNMT3B": 0.0874, "ZBTB46": -0.0347, "NYNRIN": 0.00865, "ARHGAP22": -0.0138,
            "LAPTM4B": 0.00582, "MMRN1": 0.0258, "DPYSL3": 0.0284, "KIAA0125": 0.0196,
            "CDK6": -0.0704, "CPXM1": -0.0258, "SOCS2": 0.0271, "SMIM24": -0.0226,
            "EMP1": 0.0146, "NGFRAP1": 0.0465, "CD34": 0.0338, "AKR1C3": -0.0402,
            "GPR56": 0.0501
        },
        "aliases": {"KIAA0125": "FAM30A", "NGFRAP1": "BEX3", "GPR56": "ADGRG1"}
    }
    pathway_dir.mkdir(parents=True, exist_ok=True)
    lsc_path = pathway_dir / "LSC17_Ng2016_weights.json"
    lsc_path.write_text(json.dumps(lsc17, indent=2), encoding="utf-8")
    entry["files"].append({
        "url": "curated_from_Ng_Nature_2016",
        "path": str(lsc_path),
        "status": "downloaded",
        "size_bytes": lsc_path.stat().st_size,
    })

    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".", help="Project root directory")
    parser.add_argument(
        "--stage",
        choices=["all", "core", "pretrain", "priors"],
        default="all",
        help="Which subset to download",
    )
    args = parser.parse_args()

    if not check_network():
        sys.exit(2)

    root = Path(args.root).resolve()
    data_dir = root / "data"
    raw_dir = data_dir / "raw"
    nonseq_dir = data_dir / "non_sequencing"

    manifest = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": args.stage, "datasets": []}

    if args.stage in ("all", "core"):
        print("=== [1/4] Downloading Core MDS/CMML HMA-Labeled Cohorts ===", flush=True)
        # GSE77750 microarray matrix (47,324 probes) is already complete inside series_matrix.txt.gz
        mds_cohorts = [
            ("GSE281562", True, 350),
            ("GSE274999", True, 350),
            ("GSE76203", True, 350),
            ("GSE272173", True, 350),
            ("GSE77750", False, 100),
            ("GSE61162", True, 350),
        ]
        for gse, inc_suppl, cap_mb in mds_cohorts:
            print(f"  -> {gse}", flush=True)
            manifest["datasets"].append(
                download_geo_series(gse, raw_dir / "mds_hma_labeled" / gse, include_suppl=inc_suppl, max_suppl_mb=cap_mb)
            )

        print("=== [2/4] Downloading AML HMA / Ven-HMA Transfer Validation Cohorts ===", flush=True)
        print("  -> BeatAML 2.0 (clinical, RNA-seq, drug AUC, WES mutations)", flush=True)
        manifest["datasets"].append(download_beataml2(raw_dir / "aml_hma_transfer" / "BeatAML2"))

        print("  -> Zenodo 17777357 (HemaSphere AML Ven-HMA: 113 clinical + 74 RNA-seq)", flush=True)
        manifest["datasets"].append(download_zenodo_record("17777357", raw_dir / "aml_hma_transfer" / "Zenodo_17777357_VenHMA"))

        for gse in ("GSE155431", "GSE156008"):
            print(f"  -> {gse}", flush=True)
            manifest["datasets"].append(
                download_geo_series(gse, raw_dir / "aml_hma_transfer" / gse, include_suppl=True, max_suppl_mb=250)
            )

    if args.stage in ("all", "pretrain"):
        print("=== [3/4] Downloading Unlabeled Myeloid Pretraining & Deconvolution Reference Cohorts ===", flush=True)
        pretrain_cohorts = [
            ("GSE114922", True, 200),
            ("GSE111085", True, 200),
            ("GSE183328", True, 200),
            ("GSE63569", True, 150),
            ("GSE159543", True, 200),
            ("GSE19429", False, 100),
            ("GSE58831", False, 100),
            ("GSE15061", False, 100),
        ]
        for gse, inc_suppl, cap_mb in pretrain_cohorts:
            print(f"  -> {gse}", flush=True)
            manifest["datasets"].append(
                download_geo_series(gse, raw_dir / "myeloid_pretrain" / gse, include_suppl=inc_suppl, max_suppl_mb=cap_mb)
            )

        # Two-tier deconvolution references:
        # - GSE116256 (van Galen Cell 2019): Full Bone Marrow (HSPCs + mature myeloid/immune) for BMMNC & purity-mixing
        # - GSE137429 / GSE178840: Fine-grained Lin-CD34+ MDS HSPC hierarchy
        for gse in ("GSE116256", "GSE178840", "GSE137429"):
            print(f"  -> {gse} (deconvolution reference)", flush=True)
            manifest["datasets"].append(
                download_geo_series(gse, raw_dir / "scrna_deconv_ref" / gse, include_suppl=True, max_suppl_mb=350)
            )

    if args.stage in ("all", "priors"):
        print("=== [4/4] Downloading Non-Sequencing Biological Priors & Gene/Platform Annotations ===", flush=True)
        manifest["datasets"].append(download_non_sequencing_priors(nonseq_dir))

    manifest_path = data_dir / f"manifest_{args.stage}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    ok, skipped, failed = 0, 0, 0
    total_bytes = 0
    for ds in manifest["datasets"]:
        for f in ds.get("files", []):
            st = f.get("status", "")
            if st in ("downloaded", "exists"):
                ok += 1
                total_bytes += f.get("size_bytes", 0)
            elif st.startswith("skipped"):
                skipped += 1
            else:
                failed += 1
    print(f"\nDONE [{args.stage}]: ok={ok}, skipped={skipped}, failed={failed}, total={total_bytes/1024**2:.1f} MB", flush=True)
    print(f"Manifest saved to: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
