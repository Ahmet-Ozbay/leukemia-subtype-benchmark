"""
Performance metrics (Rubric 6.5), confidence interval aggregation, and paired
statistical comparison tests (Nadeau-Bengio corrected t-test, Wilcoxon, Holm-Bonferroni).
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import scipy.stats as stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

PRIMARY_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "roc_auc",
    "pr_auc",
)


def compute_binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
) -> Dict[str, float]:
    """
    Computes all mandatory binary classification metrics (ALL=0, AML=1):
    Accuracy, Balanced Accuracy, Precision, Recall/Sensitivity, Specificity,
    F1, ROC-AUC, PR-AUC, log-loss, and confusion matrix counts (tn, fp, fn, tp).
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    yprob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)

    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    has_both_classes = len(np.unique(yt)) == 2
    roc_auc = float(roc_auc_score(yt, yprob)) if has_both_classes else 0.5
    pr_auc = float(average_precision_score(yt, yprob)) if np.sum(yt == 1) > 0 else 0.0
    ll = float(log_loss(yt, yprob, labels=[0, 1]))

    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, pos_label=1, zero_division=0)),
        "recall": float(recall_score(yt, yp, pos_label=1, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(yt, yp, pos_label=1, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "log_loss": ll,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def aggregate_fold_metrics(fold_metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregates per-fold metric dicts into mean, std, 95% Student-t CI, median, IQR,
    and summed confusion matrix counts.
    """
    if not fold_metrics:
        raise ValueError("fold_metrics must not be empty.")

    k = len(fold_metrics)
    summary: Dict[str, Any] = {"n_folds": k}

    extra_numeric = [m for m in ("fit_time_sec", "predict_time_sec") if m in fold_metrics[0]]
    for key in list(PRIMARY_METRICS) + ["log_loss"] + extra_numeric:
        vals = np.asarray([float(f[key]) for f in fold_metrics], dtype=float)
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals, ddof=1)) if k > 1 else 0.0
        if k > 1 and std_val > 0.0:
            t_crit = float(stats.t.ppf(0.975, df=k - 1))
            half_width = t_crit * (std_val / np.sqrt(k))
        else:
            half_width = 0.0

        ci_low = mean_val - half_width
        ci_high = mean_val + half_width
        if key in PRIMARY_METRICS:
            ci_low = max(0.0, ci_low)
            ci_high = min(1.0, ci_high)

        q25, q75 = np.percentile(vals, [25, 75])
        summary[key] = {
            "mean": mean_val,
            "std": std_val,
            "ci95_low": float(ci_low),
            "ci95_high": float(ci_high),
            "median": float(np.median(vals)),
            "iqr": float(q75 - q25),
        }

    summary["confusion_matrix_sum"] = {
        "tn": int(sum(int(f["tn"]) for f in fold_metrics)),
        "fp": int(sum(int(f["fp"]) for f in fold_metrics)),
        "fn": int(sum(int(f["fn"]) for f in fold_metrics)),
        "tp": int(sum(int(f["tp"]) for f in fold_metrics)),
    }
    return summary


def nadeau_bengio_ttest(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_train: float,
    n_test: float,
) -> Dict[str, float]:
    """
    Computes Nadeau & Bengio (2003) corrected resampled paired t-test alongside
    paired Wilcoxon signed-rank test across repeated CV folds.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if len(a) != len(b):
        raise ValueError(f"Paired score lengths differ: {len(a)} vs {len(b)}.")
    k = len(a)
    if k < 2:
        raise ValueError("At least 2 paired folds are required.")

    diffs = a - b
    mean_diff = float(np.mean(diffs))
    var_diff = float(np.var(diffs, ddof=1))
    corr_factor = (1.0 / k) + (float(n_test) / float(n_train))
    var_corr = corr_factor * var_diff

    if var_corr <= 1e-15:
        t_stat = 0.0
        p_t = 1.0 if abs(mean_diff) <= 1e-15 else 0.0
    else:
        t_stat = float(mean_diff / np.sqrt(var_corr))
        p_t = float(2.0 * stats.t.sf(abs(t_stat), df=k - 1))

    if np.allclose(diffs, 0.0):
        w_stat, p_w = 0.0, 1.0
    else:
        try:
            w_res = stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
            w_stat, p_w = float(w_res.statistic), float(w_res.pvalue)
        except ValueError:
            w_stat, p_w = 0.0, 1.0

    return {
        "n_folds": k,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": mean_diff,
        "std_diff": float(np.sqrt(var_diff)),
        "t_stat_nb": t_stat,
        "p_value_nb": p_t,
        "wilcoxon_stat": w_stat,
        "p_value_wilcoxon": p_w,
    }


def apply_holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Applies step-down Holm-Bonferroni multiple-testing correction."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, (m - rank) * float(p_val))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted
