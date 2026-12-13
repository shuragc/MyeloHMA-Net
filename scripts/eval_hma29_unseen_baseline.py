#!/usr/bin/env python3
"""
Step 1 / Phase 1 Motivation Audit:
Exact zero-shot evaluation of the published HMA-29 model (Guo et al., Annals of Hematology 2026)
on two brand-new unseen 2025-2026 public cohorts already on disk:
  1) GSE281562 (2026 JCI, n=76 labeled MDS CD34+ AZA; split across GPL11154 n=26 & GPL21290 n=50)
  2) GSE274999 (2025 Nat Commun, n=18 treatment-naive Diagnosis CD34+ AZA; MDS/AML/CMML)

Uses pure Python standard library (zero external packages required) so it can run prior to venv setup.
Evaluates three faithful expression transforms:
  - log2_counts:  log2(raw_count + 1)  [exact single-sample formula in Guo et al. 2026]
  - log2_cpm:     log2(CPM + 1)        [library-size normalized]
  - quantile_log2: within-cohort quantile-normalized log2(raw_count + 1)
"""

import csv
import gzip
import json
import math
import random
import tarfile
from pathlib import Path

# Official Ensembl Gene IDs mapped via R 4.4.2 org.Hs.eg.db (primary Ensembl IDs + alternate haplotypes)
SYMBOL_TO_ENSEMBL = {
    "DDX11": ["ENSG00000013573"],
    "TNPO3": ["ENSG00000064419"],
    "ABCA7": ["ENSG00000064687"],
    "MCM6": ["ENSG00000076003"],
    "CTTN": ["ENSG00000085733", "ENSG00000288401"],
    "HIRA": ["ENSG00000100084"],
    "POLE2": ["ENSG00000100479"],
    "MTMR4": ["ENSG00000108389"],
    "CNRIP1": ["ENSG00000119865"],
    "TNFAIP6": ["ENSG00000123610"],
    "DEK": ["ENSG00000124795"],
    "MIS18BP1": ["ENSG00000129534"],
    "DSCC1": ["ENSG00000136982"],
    "BMP2K": ["ENSG00000138756"],
    "GUCD1": ["ENSG00000138867"],
    "TAF5": ["ENSG00000148835"],
    "CENPH": ["ENSG00000153044"],
    "SLFN13": ["ENSG00000154760"],
    "PAQR4": ["ENSG00000162073"],
    "FCGR3B": ["ENSG00000162747"],
    "KIF15": ["ENSG00000163808", "ENSG00000280610"],
    "RAD21": ["ENSG00000164754"],
    "LOXHD1": ["ENSG00000167210"],
    "FEN1": ["ENSG00000168496"],
    "RNF26": ["ENSG00000173456"],
    "NFATC2IP": ["ENSG00000176953"],
    "CENPP": ["ENSG00000188312", "ENSG00000291348"],
    "EPHB4": ["ENSG00000196411"],
    "BLM": ["ENSG00000197299"],
}
ENSEMBL_TO_SYMBOL = {eid: sym for sym, eids in SYMBOL_TO_ENSEMBL.items() for eid in eids}


def compute_auroc(y_true, scores):
    pairs = sorted(zip(scores, y_true), key=lambda x: x[0])
    n = len(pairs)
    n_pos = sum(y_true)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Average ranks for ties (1-based)
    rank_sum_pos = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j + 1
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def compute_auprc(y_true, scores):
    pairs = sorted(zip(scores, y_true), key=lambda x: x[0], reverse=True)
    n_pos = sum(y_true)
    if n_pos == 0:
        return float("nan")
    tp = 0
    fp = 0
    ap = 0.0
    for s, y in pairs:
        if y == 1:
            tp += 1
            ap += tp / (tp + fp)
        else:
            fp += 1
    return ap / n_pos


def bootstrap_ci(y_true, scores, metric_fn, n_boot=2000, seed=42):
    rng = random.Random(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        yt = [y_true[i] for i in idx]
        if sum(yt) == 0 or sum(yt) == n:
            continue
        sc = [scores[i] for i in idx]
        vals.append(metric_fn(yt, sc))
    vals.sort()
    if not vals:
        return (float("nan"), float("nan"))
    lo = vals[int(0.025 * len(vals))]
    hi = vals[int(0.975 * len(vals))]
    return (lo, hi)


def mann_whitney_p_approx(y_true, scores):
    # Two-sided normal approximation with continuity correction
    n1 = sum(y_true)
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    auc = compute_auroc(y_true, scores)
    u = auc * n1 * n0
    mean_u = n1 * n0 / 2.0
    std_u = math.sqrt(n1 * n0 * (n1 + n0 + 1) / 12.0)
    if std_u == 0:
        return 1.0
    z = (abs(u - mean_u) - 0.5) / std_u
    return math.erfc(z / math.sqrt(2.0))


def fixed_cutoff_metrics(y_true, scores, cutoff):
    tp = fp = tn = fn = 0
    for y, s in zip(y_true, scores):
        pred = 1 if s > cutoff else 0
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 1:
            fp += 1
        elif y == 0 and pred == 0:
            tn += 1
        else:
            fn += 1
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    acc = (tp + tn) / len(y_true) if y_true else float("nan")
    return {"cutoff": cutoff, "TP": tp, "FP": fp, "TN": tn, "FN": fn, "sensitivity": round(sens, 4), "specificity": round(spec, 4), "accuracy": round(acc, 4)}


def quantile_normalize_samples(sample_log_dicts):
    """Exact column-wise quantile normalization across samples for shared genes."""
    sids = list(sample_log_dicts.keys())
    if not sids:
        return {}
    genes = sorted(sample_log_dicts[sids[0]].keys())
    n_genes = len(genes)
    n_samples = len(sids)

    # Sort each sample and compute mean profile across sorted ranks
    sorted_vals = []
    rank_orders = []
    for sid in sids:
        d = sample_log_dicts[sid]
        order = sorted(range(n_genes), key=lambda idx: d[genes[idx]])
        rank_orders.append(order)
        sorted_vals.append([d[genes[idx]] for idx in order])

    mean_profile = [
        sum(sorted_vals[s][r] for s in range(n_samples)) / n_samples
        for r in range(n_genes)
    ]

    # Map back (handling ties by averaging mean_profile over tied rank positions)
    qn_out = {}
    for s_idx, sid in enumerate(sids):
        order = rank_orders[s_idx]
        vals = sorted_vals[s_idx]
        res = {}
        i = 0
        while i < n_genes:
            j = i
            while j + 1 < n_genes and vals[j + 1] == vals[i]:
                j += 1
            avg_m = sum(mean_profile[k] for k in range(i, j + 1)) / (j - i + 1)
            for k in range(i, j + 1):
                res[genes[order[k]]] = avg_m
            i = j + 1
        qn_out[sid] = res
    return qn_out


def score_hma29(expr_by_sample, weights):
    scores = {}
    found_genes = set()
    for sid, gdict in expr_by_sample.items():
        sc = 0.0
        for g, w in weights.items():
            if g in gdict:
                found_genes.add(g)
                sc += gdict[g] * w
        scores[sid] = sc
    return scores, sorted(found_genes)


def load_gse281562(root: Path):
    clin_dir = root / "data" / "non_sequencing" / "clinical_metadata"
    clin = {}
    for plat, fn in [("GPL11154", "GSE281562-GPL11154_clinical.csv"), ("GPL21290", "GSE281562-GPL21290_clinical.csv")]:
        with open(clin_dir / fn, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                row["platform_batch"] = plat
                clin[row["geo_accession"]] = row

    tar_path = root / "data" / "raw" / "mds_hma_labeled" / "GSE281562" / "suppl" / "GSE281562_RAW.tar"
    raw_hma = {}
    lib_sizes = {}
    all_log_for_qn = {}

    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            gsm = m.name.split("_")[0]
            if gsm not in clin:
                continue
            fobj = tf.extractfile(m)
            gcounts = {}
            tot = 0.0
            hma_counts = {}
            with gzip.open(fobj, "rt", encoding="utf-8", errors="replace") as gf:
                for line in gf:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 2 or parts[0].startswith("__"):
                        continue
                    eid = parts[0].split(".")[0]
                    try:
                        c = float(parts[1])
                    except ValueError:
                        continue
                    tot += c
                    gcounts[eid] = c
                    sym = ENSEMBL_TO_SYMBOL.get(eid)
                    if sym:
                        hma_counts[sym] = hma_counts.get(sym, 0.0) + c
            lib_sizes[gsm] = tot
            raw_hma[gsm] = hma_counts
            all_log_for_qn[gsm] = {k: math.log2(v + 1.0) for k, v in gcounts.items()}

    # Build 3 transforms (only keeping HMA-29 genes after full-transcriptome QN)
    t_log2 = {sid: {g: math.log2(c + 1.0) for g, c in d.items()} for sid, d in raw_hma.items()}
    t_cpm = {
        sid: {g: math.log2((c * 1e6 / max(lib_sizes[sid], 1.0)) + 1.0) for g, c in d.items()}
        for sid, d in raw_hma.items()
    }
    qn_full = quantile_normalize_samples(all_log_for_qn)
    t_qn = {}
    for sid, qdict in qn_full.items():
        d = {}
        for sym, eids in SYMBOL_TO_ENSEMBL.items():
            vals = [qdict[e] for e in eids if e in qdict]
            if vals:
                d[sym] = max(vals)
        t_qn[sid] = d

    return clin, {"log2_counts": t_log2, "log2_cpm": t_cpm, "quantile_log2": t_qn}


def load_gse274999(root: Path):
    clin_path = root / "data" / "non_sequencing" / "clinical_metadata" / "GSE274999_clinical.csv"
    clin = {}
    desc_to_gsm = {}
    with open(clin_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            clin[row["geo_accession"]] = row
            desc_to_gsm[row["description"].strip()] = row["geo_accession"]

    cnt_path = root / "data" / "raw" / "mds_hma_labeled" / "GSE274999" / "suppl" / "GSE274999_oralAZA-STAR-counts.txt.gz"
    raw_hma = {}
    lib_sizes = {}
    all_log_for_qn = {}

    with gzip.open(cnt_path, "rt", encoding="utf-8", errors="replace") as f:
        header = f.readline().rstrip("\n").split("\t")
        sample_cols = header[6:]
        sids = [desc_to_gsm[c] for c in sample_cols if c in desc_to_gsm]
        col_indices = [(6 + i, desc_to_gsm[c]) for i, c in enumerate(sample_cols) if c in desc_to_gsm]
        for sid in sids:
            raw_hma[sid] = {}
            lib_sizes[sid] = 0.0
            all_log_for_qn[sid] = {}
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            eid = parts[0].split(".")[0]
            sym = ENSEMBL_TO_SYMBOL.get(eid)
            for idx, sid in col_indices:
                c = float(parts[idx])
                lib_sizes[sid] += c
                all_log_for_qn[sid][eid] = math.log2(c + 1.0)
                if sym:
                    raw_hma[sid][sym] = raw_hma[sid].get(sym, 0.0) + c

    t_log2 = {sid: {g: math.log2(c + 1.0) for g, c in d.items()} for sid, d in raw_hma.items()}
    t_cpm = {
        sid: {g: math.log2((c * 1e6 / max(lib_sizes[sid], 1.0)) + 1.0) for g, c in d.items()}
        for sid, d in raw_hma.items()
    }
    qn_full = quantile_normalize_samples(all_log_for_qn)
    t_qn = {}
    for sid, qdict in qn_full.items():
        d = {}
        for sym, eids in SYMBOL_TO_ENSEMBL.items():
            vals = [qdict[e] for e in eids if e in qdict]
            if vals:
                d[sym] = max(vals)
        t_qn[sid] = d

    return clin, {"log2_counts": t_log2, "log2_cpm": t_cpm, "quantile_log2": t_qn}


def evaluate_subset(name, sids, y_map, score_map, cutoffs):
    y_true = [y_map[s] for s in sids]
    scores = [score_map[s] for s in sids]
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    auroc = compute_auroc(y_true, scores)
    ci_lo, ci_hi = bootstrap_ci(y_true, scores, compute_auroc)
    auprc = compute_auprc(y_true, scores)
    p_val = mann_whitney_p_approx(y_true, scores)
    mean_r = sum(sc for sc, y in zip(scores, y_true) if y == 1) / max(n_pos, 1)
    mean_nr = sum(sc for sc, y in zip(scores, y_true) if y == 0) / max(n_neg, 1)
    res = {
        "subset": name,
        "n_total": len(y_true),
        "n_R": n_pos,
        "n_NR": n_neg,
        "R_rate": round(n_pos / len(y_true), 4),
        "mean_score_R": round(mean_r, 4),
        "mean_score_NR": round(mean_nr, 4),
        "AUROC": round(auroc, 4),
        "AUROC_95CI": [round(ci_lo, 4), round(ci_hi, 4)],
        "AUPRC": round(auprc, 4),
        "p_value_MWU": round(p_val, 4),
        "fixed_cutoffs": {k: fixed_cutoff_metrics(y_true, scores, v) for k, v in cutoffs.items()},
    }
    return res


def main():
    root = Path(__file__).resolve().parent.parent
    w_path = root / "data" / "non_sequencing" / "pathway_priors" / "HMA29_Guo2026_weights.json"
    hma29 = json.loads(w_path.read_text(encoding="utf-8"))
    weights = hma29["weights"]
    cutoffs = {
        "rnaseq_batch_adj_0.6338": hma29["reported_cutoffs"]["rnaseq_batch_adjusted"],
        "rnaseq_unadj_0.717": hma29["reported_cutoffs"]["rnaseq_unadjusted_log2"],
    }

    report = {"model": "HMA-29 (exact Guo et al. 2026 weights)", "cohorts": {}}

    # 1. GSE281562
    clin281, expr281 = load_gse281562(root)
    y281 = {}
    for sid, r in clin281.items():
        if r.get("individual") == "MDS patient" and r.get("responder") in ("Responder", "NonResp"):
            y281[sid] = 1 if r["responder"] == "Responder" else 0
    sids_all = sorted(y281.keys())
    sids_11154 = [s for s in sids_all if clin281[s]["platform_batch"] == "GPL11154"]
    sids_21290 = [s for s in sids_all if clin281[s]["platform_batch"] == "GPL21290"]

    report["cohorts"]["GSE281562"] = {}
    for tname, texpr in expr281.items():
        scores, found = score_hma29(texpr, weights)
        report["cohorts"]["GSE281562"][tname] = {
            "genes_matched": len(found),
            "all_MDS_n76": evaluate_subset("GSE281562_all_MDS", sids_all, y281, scores, cutoffs),
            "GPL11154_n26": evaluate_subset("GSE281562_GPL11154", sids_11154, y281, scores, cutoffs),
            "GPL21290_n50": evaluate_subset("GSE281562_GPL21290", sids_21290, y281, scores, cutoffs),
        }

    # 2. GSE274999
    clin274, expr274 = load_gse274999(root)
    y274_diag = {}
    for sid, r in clin274.items():
        if r.get("treatment") == "Diagnosis" and r.get("group") in ("responder", "non-responder"):
            y274_diag[sid] = 1 if r["group"] == "responder" else 0
    sids_diag = sorted(y274_diag.keys())
    sids_diag_mds = [s for s in sids_diag if clin274[s]["disease"] == "MDS"]

    report["cohorts"]["GSE274999"] = {}
    for tname, texpr in expr274.items():
        scores, found = score_hma29(texpr, weights)
        report["cohorts"]["GSE274999"][tname] = {
            "genes_matched": len(found),
            "Diagnosis_all_n18": evaluate_subset("GSE274999_Diagnosis_all", sids_diag, y274_diag, scores, cutoffs),
            "Diagnosis_MDS_only_n11": evaluate_subset("GSE274999_Diagnosis_MDS", sids_diag_mds, y274_diag, scores, cutoffs),
        }

    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "phase1_hma29_unseen_audit.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Pretty console summary
    print("=== HMA-29 EXACT ZERO-SHOT BENCHMARK ON BRAND-NEW 2025-2026 COHORTS ===")
    for cname, tmap in report["cohorts"].items():
        print(f"\n--- {cname} ---")
        for tname, res in tmap.items():
            print(f"  [{tname}] matched={res['genes_matched']}/29")
            for subk, v in res.items():
                if subk == "genes_matched":
                    continue
                c063 = v["fixed_cutoffs"]["rnaseq_batch_adj_0.6338"]
                c071 = v["fixed_cutoffs"]["rnaseq_unadj_0.717"]
                print(
                    f"    {v['subset']:24s} (n={v['n_total']:2d}, {v['n_R']:2d}R/{v['n_NR']:2d}NR) | "
                    f"AUROC={v['AUROC']:.4f} (95%CI {v['AUROC_95CI'][0]:.3f}-{v['AUROC_95CI'][1]:.3f}, p={v['p_value_MWU']:.4f}) | "
                    f"AUPRC={v['AUPRC']:.4f} | mean(R/NR)={v['mean_score_R']:.3f}/{v['mean_score_NR']:.3f} | "
                    f"@0.634 Sens/Spec={c063['sensitivity']:.2f}/{c063['specificity']:.2f} | "
                    f"@0.717 Sens/Spec={c071['sensitivity']:.2f}/{c071['specificity']:.2f}"
                )
    print(f"\nSaved full audit to: {out_json}")


if __name__ == "__main__":
    main()
