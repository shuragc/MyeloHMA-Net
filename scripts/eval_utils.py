#!/usr/bin/env python3
"""
Shared publication-grade zero-leakage evaluation utilities:
  - AUROC + 1000-bootstrap 95% CI, AUPRC, Brier Score, ECE
  - Locked-threshold Sens, Spec, PPV, NPV, Balanced Accuracy, F1
  - Exact Fast DeLong ROC comparison test (Sun & Xu 2014)
  - Survival metrics (Harrell's C-index, Cox HR + 95% CI + p, KM log-rank p)
  - Standard cohort & institutional split definitions
"""

import math
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index, median_survival_times


TIER1_STUDIES = ["GSE281562", "GSE76203", "GSE274999", "GSE272173", "GSE61162"]

# Leave-One-Institution-Out groups (groups studies from the same lab/PI together!)
LOIO_GROUPS = {
    "Pimanda_UNSW": ["GSE76203", "GSE274999"],
    "Figueroa_Group": ["GSE281562", "GSE61162"],
    "Salamanca_Spain": ["GSE272173"],
}


def find_youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    fpr, tpr, thresh = roc_curve(y_true, y_prob)
    j = tpr - fpr
    idx = int(np.argmax(j))
    t = float(thresh[idx])
    if not np.isfinite(t):
        return 0.5
    return t


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if b == n_bins - 1 else y_prob < hi)
        if mask.any():
            acc = y_true[mask].mean()
            conf = y_prob[mask].mean()
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def evaluate_binary(y_true, y_prob, fixed_threshold: float = 0.5, n_boot: int = 1000, seed: int = 42) -> dict:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    valid = np.isfinite(y_true) & np.isfinite(y_prob)
    y_true = y_true[valid]
    y_prob = y_prob[valid]

    n = len(y_true)
    n_pos = int(y_true.sum())
    n_neg = n - n_pos
    if n == 0 or n_pos == 0 or n_neg == 0:
        return {"n": n, "n_R": n_pos, "n_NR": n_neg, "AUROC": np.nan, "AUPRC": np.nan}

    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))

    # Bootstrap 95% CI
    rng = np.random.default_rng(seed)
    boot_aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.sum() == 0 or yt.sum() == n:
            continue
        boot_aucs.append(roc_auc_score(yt, y_prob[idx]))
    ci_lo = float(np.percentile(boot_aucs, 2.5)) if boot_aucs else np.nan
    ci_hi = float(np.percentile(boot_aucs, 97.5)) if boot_aucs else np.nan

    # Mann-Whitney U two-sided p-value
    pos_scores = y_prob[y_true == 1]
    neg_scores = y_prob[y_true == 0]
    try:
        _, p_mwu = stats.mannwhitneyu(pos_scores, neg_scores, alternative="two-sided")
        p_mwu = float(p_mwu)
    except Exception:
        p_mwu = np.nan

    # Probability calibration metrics (when y_prob in [0, 1])
    if y_prob.min() >= 0.0 and y_prob.max() <= 1.0:
        brier = float(brier_score_loss(y_true, y_prob))
        ece = compute_ece(y_true, y_prob, n_bins=5)
    else:
        brier = np.nan
        ece = np.nan

    # Fixed-threshold classification metrics (zero test-set threshold tuning!)
    y_pred = (y_prob >= fixed_threshold).astype(np.int32)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1) if (tp + fp) > 0 else np.nan
    npv = tn / max(tn + fn, 1) if (tn + fn) > 0 else np.nan
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    return {
        "n": n,
        "n_R": n_pos,
        "n_NR": n_neg,
        "AUROC": round(auroc, 4),
        "CI_lo": round(ci_lo, 4),
        "CI_hi": round(ci_hi, 4),
        "AUROC_CI_lo": round(ci_lo, 4),
        "AUROC_CI_hi": round(ci_hi, 4),
        "AUPRC": round(auprc, 4),
        "p_MWU": round(p_mwu, 5) if np.isfinite(p_mwu) else np.nan,
        "MWU_p": round(p_mwu, 5) if np.isfinite(p_mwu) else np.nan,
        "Brier": round(brier, 4) if np.isfinite(brier) else np.nan,
        "ECE": round(ece, 4) if np.isfinite(ece) else np.nan,
        "cutoff": round(fixed_threshold, 4),
        "Sens": round(sens, 4),
        "Spec": round(spec, 4),
        "PPV": round(ppv, 4) if np.isfinite(ppv) else np.nan,
        "NPV": round(npv, 4) if np.isfinite(npv) else np.nan,
        "BalAcc": round(bacc, 4),
        "BAcc": round(bacc, 4),
        "F1": round(f1, 4),
    }


# Exact Fast DeLong Test (Sun & Xu, IEEE Signal Processing Letters 2014)
def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=np.float64)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N, dtype=np.float64)
    T2[J] = T + 1
    return T2


def _fast_delong(preds_sorted_transposed, label_1_count):
    m = label_1_count
    n = preds_sorted_transposed.shape[1] - m
    pos_examples = preds_sorted_transposed[:, :m]
    neg_examples = preds_sorted_transposed[:, m:]
    k = preds_sorted_transposed.shape[0]
    tx = np.empty([k, m], dtype=np.float64)
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos_examples[r, :])
        ty[r, :] = _compute_midrank(neg_examples[r, :])
        tz[r, :] = _compute_midrank(preds_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_test(y_true, scores_a, scores_b) -> dict:
    """Two-sided paired DeLong test comparing AUROC(scores_a) vs AUROC(scores_b)."""
    y_true = np.asarray(y_true, dtype=np.int32)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(sa) & np.isfinite(sb)
    y_true, sa, sb = y_true[mask], sa[mask], sb[mask]
    m = int(y_true.sum())
    if m < 2 or (len(y_true) - m) < 2:
        return {"auc_a": np.nan, "auc_b": np.nan, "delta_auc": np.nan, "delta_CI_lo": np.nan, "delta_CI_hi": np.nan, "z": np.nan, "p_delong": np.nan}
    order = np.argsort(-y_true)
    preds = np.vstack([sa[order], sb[order]])
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    if var <= 1e-12:
        return {"auc_a": round(float(aucs[0]), 4), "auc_b": round(float(aucs[1]), 4), "delta_auc": round(diff, 4), "delta_CI_lo": round(diff, 4), "delta_CI_hi": round(diff, 4), "z": 0.0, "p_delong": 1.0}
    se = math.sqrt(var)
    z = diff / se
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "auc_a": round(float(aucs[0]), 4),
        "auc_b": round(float(aucs[1]), 4),
        "delta_auc": round(diff, 4),
        "delta_CI_lo": round(diff - 1.959964 * se, 4),
        "delta_CI_hi": round(diff + 1.959964 * se, 4),
        "z": round(z, 3),
        "p_delong": round(p, 5),
    }


def evaluate_survival(os_days, os_event, resp_prob, cutoff: float = 0.5) -> dict:
    """
    Evaluate prognostic value of HMA response probability (higher p_HMA -> expected better OS).
    """
    t = np.asarray(os_days, dtype=np.float64)
    e = np.asarray(os_event, dtype=np.int32)
    p = np.asarray(resp_prob, dtype=np.float64)
    mask = np.isfinite(t) & (t > 0) & np.isfinite(e) & np.isfinite(p)
    t, e, p = t[mask], e[mask], p[mask]
    if len(t) < 8 or e.sum() < 3:
        return {"n": int(len(t)), "events": int(e.sum()), "c_index": np.nan}

    # C-index: higher predicted response probability -> longer survival
    c_idx = float(concordance_index(t, p, e))
    # Median split (for clean unbiased stratification) & locked cutoff split
    med = float(np.median(p))
    hi_med = p >= med
    res_med = logrank_test(t[hi_med], t[~hi_med], event_observed_A=e[hi_med], event_observed_B=e[~hi_med])

    hi_cut = p >= cutoff
    if hi_cut.sum() >= 3 and (~hi_cut).sum() >= 3:
        res_cut = logrank_test(t[hi_cut], t[~hi_cut], event_observed_A=e[hi_cut], event_observed_B=e[~hi_cut])
        p_cut = float(res_cut.p_value)
    else:
        p_cut = np.nan

    # Univariate Cox PH (standardized resp_prob -> HR per 1-SD increase in predicted response)
    p_std = (p - p.mean()) / max(p.std(), 1e-6)
    df_cox = pd.DataFrame({"t": t, "e": e, "score_z": p_std})
    try:
        cph = CoxPHFitter(penalizer=0.01)
        cph.fit(df_cox, duration_col="t", event_col="e")
        hr = float(np.exp(cph.params_["score_z"]))
        ci_l = float(np.exp(cph.confidence_intervals_.loc["score_z"].iloc[0]))
        ci_h = float(np.exp(cph.confidence_intervals_.loc["score_z"].iloc[1]))
        p_cox = float(cph.summary.loc["score_z", "p"])
    except Exception:
        hr = ci_l = ci_h = p_cox = np.nan

    # Proper Kaplan-Meier median OS (accounting for right-censoring) + 95% CI
    def _km_median(ts, es):
        kmf = KaplanMeierFitter().fit(ts, event_observed=es)
        med_v = float(kmf.median_survival_time_)
        try:
            ci_df = median_survival_times(kmf.confidence_interval_)
            lo = float(ci_df.iloc[0, 0])
            hi = float(ci_df.iloc[0, 1])
        except Exception:
            lo, hi = np.nan, np.nan
        return (
            round(med_v, 1) if np.isfinite(med_v) else np.nan,
            round(lo, 1) if np.isfinite(lo) else np.nan,
            round(hi, 1) if np.isfinite(hi) else np.nan,
        )

    km_hi_d, km_hi_lo_d, km_hi_hi_d = _km_median(t[hi_med], e[hi_med])
    km_lo_d, km_lo_lo_d, km_lo_hi_d = _km_median(t[~hi_med], e[~hi_med])
    d2m = lambda x: round(x / 30.4375, 2) if np.isfinite(x) else np.nan

    return {
        "n": int(len(t)),
        "events": int(e.sum()),
        "c_index": round(c_idx, 4),
        "cox_HR_per_SD": round(hr, 4) if np.isfinite(hr) else np.nan,
        "cox_CI_lo": round(ci_l, 4) if np.isfinite(ci_l) else np.nan,
        "cox_CI_hi": round(ci_h, 4) if np.isfinite(ci_h) else np.nan,
        "cox_p": round(p_cox, 5) if np.isfinite(p_cox) else np.nan,
        "logrank_p_median": round(float(res_med.p_value), 5),
        "logrank_p_locked": round(p_cut, 5) if np.isfinite(p_cut) else np.nan,
        "km_med_OS_high_days": km_hi_d,
        "km_med_OS_high_CI_lo_days": km_hi_lo_d,
        "km_med_OS_high_CI_hi_days": km_hi_hi_d,
        "km_med_OS_low_days": km_lo_d,
        "km_med_OS_low_CI_lo_days": km_lo_lo_d,
        "km_med_OS_low_CI_hi_days": km_lo_hi_d,
        "km_med_OS_high_months": d2m(km_hi_d),
        "km_med_OS_high_CI_lo_months": d2m(km_hi_lo_d),
        "km_med_OS_high_CI_hi_months": d2m(km_hi_hi_d),
        "km_med_OS_low_months": d2m(km_lo_d),
        "km_med_OS_low_CI_lo_months": d2m(km_lo_lo_d),
        "km_med_OS_low_CI_hi_months": d2m(km_lo_hi_d),
    }
