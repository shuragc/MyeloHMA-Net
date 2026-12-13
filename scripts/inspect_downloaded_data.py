#!/usr/bin/env python3
"""
Audit all downloaded GEO series matrices, supplementary files, BeatAML 2.0,
Zenodo Ven-HMA, and non-sequencing biological priors.
Extracts clinical metadata tables from GEO series_matrix.txt.gz into CSVs
under data/non_sequencing/clinical_metadata/.

Fixes column-misalignment issues common in GEO series matrices (e.g. GSE76203)
by parsing `!Sample_characteristics_ch*` per-sample via `key: value` prefixes
instead of assuming fixed row alignment across samples.
"""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path


def parse_geo_clinical(gz_path: Path, out_csv: Path) -> dict:
    sample_ids = []
    scalar_fields = {}
    char_lines = []
    expr_rows = 0
    in_table = False
    series_title = ""
    platform_id = ""

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!Series_title"):
                series_title = line.split("\t", 1)[1].strip().strip('"')
                continue
            if line.startswith("!Series_platform_id"):
                platform_id = line.split("\t", 1)[1].strip().strip('"')
                continue
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                in_table = False
                continue
            if in_table:
                if line.strip():
                    expr_rows += 1
                continue
            if line.startswith("!Sample_"):
                parts = [p.strip().strip('"') for p in line.rstrip("\n").split("\t")]
                key = parts[0].replace("!Sample_", "")
                vals = parts[1:]
                if key == "geo_accession":
                    sample_ids = vals
                elif key.startswith("characteristics_ch"):
                    char_lines.append(vals)
                elif key in ("title", "source_name_ch1", "organism_ch1", "platform_id", "description"):
                    col = key
                    if col in scalar_fields:
                        col = f"{key}_{len(scalar_fields)}"
                    scalar_fields[col] = vals

    # Parse characteristics per-sample by `key: value` prefix so misaligned GEO rows never corrupt labels
    n_samples = len(sample_ids)
    sample_records = []
    char_col_order = []
    char_col_seen = set()

    for i in range(n_samples):
        rec = {"geo_accession": sample_ids[i]}
        for k, vals in scalar_fields.items():
            rec[k] = vals[i] if i < len(vals) else ""
        unlabeled_idx = 0
        for cl in char_lines:
            raw_v = cl[i] if i < len(cl) else ""
            if not raw_v:
                continue
            if ":" in raw_v:
                ck, cv = raw_v.split(":", 1)
                ck_norm = ck.strip().lower()
                cv = cv.strip()
            else:
                unlabeled_idx += 1
                ck_norm = f"characteristic_unlabeled_{unlabeled_idx}"
                cv = raw_v
            if ck_norm in rec and rec[ck_norm] and rec[ck_norm] != cv:
                rec[ck_norm] = f"{rec[ck_norm]}; {cv}"
            else:
                rec[ck_norm] = cv
            if ck_norm not in char_col_seen:
                char_col_seen.add(ck_norm)
                char_col_order.append(ck_norm)
        sample_records.append(rec)

    all_cols = ["geo_accession"] + list(scalar_fields.keys()) + char_col_order

    if sample_records:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=all_cols, extrasaction="ignore")
            w.writeheader()
            for rec in sample_records:
                w.writerow({c: rec.get(c, "") for c in all_cols})

    # Compact summary of key categorical characteristics
    char_summary = {}
    for ck in char_col_order:
        counts = Counter(rec.get(ck, "<NA>") or "<NA>" for rec in sample_records)
        if len(counts) <= 12:
            char_summary[ck] = dict(counts.most_common())
        else:
            char_summary[ck] = {"_unique_values": len(counts), "_top5": dict(counts.most_common(5))}

    return {
        "matrix_file": gz_path.name,
        "series_title": series_title,
        "platform_id": platform_id,
        "n_samples": n_samples,
        "n_expr_rows": max(0, expr_rows - 1),
        "clinical_columns": all_cols[1:],
        "characteristics_summary": char_summary,
        "exported_csv": str(out_csv) if sample_records else None,
    }


def main():
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    clin_dir = root / "data" / "non_sequencing" / "clinical_metadata"
    clin_dir.mkdir(parents=True, exist_ok=True)

    audit = {"geo_series": [], "other_dirs": []}

    for gz in sorted(raw_dir.rglob("*_series_matrix.txt.gz")):
        rel = gz.relative_to(raw_dir)
        gse = gz.parent.name
        stem = gz.name.replace("_series_matrix.txt.gz", "")
        out_csv = clin_dir / f"{stem}_clinical.csv"
        info = parse_geo_clinical(gz, out_csv)
        info["category"] = rel.parts[0]
        info["accession"] = gse
        suppl_dir = gz.parent / "suppl"
        if suppl_dir.exists():
            info["suppl_files"] = [
                {"name": p.name, "size_mb": round(p.stat().st_size / 1024**2, 2)}
                for p in sorted(suppl_dir.iterdir())
                if p.is_file()
            ]
        else:
            info["suppl_files"] = []
        audit["geo_series"].append(info)

    for folder in (
        raw_dir / "aml_hma_transfer" / "BeatAML2",
        raw_dir / "aml_hma_transfer" / "Zenodo_17777357_VenHMA",
        root / "data" / "non_sequencing" / "pathway_priors",
        root / "data" / "non_sequencing" / "gene_annotations",
    ):
        if folder.exists():
            audit["other_dirs"].append({
                "dir": str(folder.relative_to(root)),
                "files": [
                    {"name": p.name, "size_mb": round(p.stat().st_size / 1024**2, 2)}
                    for p in sorted(folder.iterdir())
                    if p.is_file()
                ],
            })

    out_json = root / "data" / "audit_summary.json"
    out_json.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Audited {len(audit['geo_series'])} GEO series matrices. Summary saved to {out_json}")
    for g in audit["geo_series"]:
        suppl_str = ", ".join(f"{s['name']}({s['size_mb']}MB)" for s in g["suppl_files"][:4])
        print(f"  [{g['category']}] {g['accession']} ({g['platform_id']}): n={g['n_samples']}, expr_rows={g['n_expr_rows']}, suppl=[{suppl_str}]")
    for od in audit["other_dirs"]:
        f_str = ", ".join(f"{f['name']}({f['size_mb']}MB)" for f in od["files"])
        print(f"  [OTHER] {od['dir']}: [{f_str}]")


if __name__ == "__main__":
    main()
