"""
Phase 5 Publication-Grade Benchmark Visualization Suite (F6 / B1 / B2 / RQ1-RQ3).

Consumes strictly tracked summary and plot-cache files under ``outputs/tables/``
so all figures regenerate deterministically on any fresh repository clone:
  - fig7_zero_leakage_pipeline
  - fig8_cv_score_boxplots
  - fig9_roc_pr_curves
  - fig10_confusion_matrices
  - fig11_k_ablation_and_random_paradox
  - fig12_hyperparameter_sensitivity
  - fig13_neural_loss_curves_and_transfer
  - fig14_cross_platform_transfer_heatmap
  - fig15_feature_importance_and_biomarkers
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, TABLES_DIR
from src.visualization.style import (
    MODEL_DISPLAY_NAMES,
    apply_style,
    get_model_style,
    save_figure,
)

ALL_MODEL_KEYS: Tuple[str, ...] = (
    "logreg",
    "svm",
    "rf",
    "mlp",
    "ft_transformer",
    "tabpfn_v2",
    "tabpfn_v35",
)

SHORT_MODEL_NAMES: Dict[str, str] = {
    "logreg": "LogReg",
    "svm": "SVM",
    "rf": "RF",
    "mlp": "MLP (B1)",
    "ft_transformer": "FT-Trans. (B2)",
    "tabpfn_v2": "TabPFN v2",
    "tabpfn_v35": "TabPFN-3.5",
    "mlp_finetuned": "MLP (FT)",
    "random": "Random",
}

CANONICAL_BIOMARKERS = {"CD19", "CD33", "CST3", "FAH", "LYZ", "MME", "MPO"}


def _load_cache(tables_dir: Path) -> Dict[str, Any]:
    cache_path = tables_dir / "plot_data_cache.json"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing plot cache: {cache_path}. Run python -m src.visualization.plot_cache")
    return json.loads(cache_path.read_text(encoding="utf-8"))


def _add_panel_badge(ax: plt.Axes, badge: str, title: str, x: float = -0.02, y: float = 1.04) -> None:
    ax.set_title(f"{badge} {title}", loc="left", fontweight="bold", pad=8)


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str,
    ec: str,
    lw: float = 1.3,
    fontsize: float = 8.2,
    bold_first_line: bool = True,
) -> None:
    patch = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)
    if bold_first_line and "\n" in text:
        first, rest = text.split("\n", 1)
        ax.text(
            x + w / 2,
            y + h * 0.68,
            first,
            ha="center",
            va="center",
            fontsize=fontsize + 0.4,
            fontweight="bold",
            color="#111111",
        )
        ax.text(
            x + w / 2,
            y + h * 0.31,
            rest,
            ha="center",
            va="center",
            fontsize=fontsize - 0.3,
            color="#222222",
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold_first_line else "normal",
            color="#111111",
        )


def _draw_arrow(ax: plt.Axes, start: Tuple[float, float], end: Tuple[float, float], color: str = "#333333") -> None:
    arr = patches.FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=5,head_width=3",
        linewidth=1.3,
        color=color,
        mutation_scale=1.0,
    )
    ax.add_patch(arr)


# ==============================================================================
# Figure 7: Zero-Leakage Experimental Pipeline Diagram (Section 5.2 Methods)
# ==============================================================================
def plot_zero_leakage_pipeline(preset: str = "academic") -> plt.Figure:
    apply_style(preset)
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    is_gray = preset == "grayscale"
    c_data = "#EFEFEF" if is_gray else "#EBF3FA"
    c_split = "#E5E5E5" if is_gray else "#FFF4E5"
    c_pipe = "#F5F5F5" if is_gray else "#EEF8F3"
    c_model = "#E8E8E8" if is_gray else "#F3EFFA"
    c_eval = "#ECECEC" if is_gray else "#FDECEC"
    ec_dark = "#333333" if is_gray else "#2B2D42"

    # Outer Fold Leakage Boundary Container
    outer_box = patches.FancyBboxPatch(
        (0.245, 0.34),
        0.515,
        0.58,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="#FAFAFA",
        edgecolor="#B2182B" if not is_gray else "#222222",
        linewidth=1.5,
        linestyle="--",
    )
    ax.add_patch(outer_box)
    ax.text(
        0.502,
        0.90,
        "Strict Fold-Isolated Inner Boundary (Train Fold Only - Zero Test Contact)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#B2182B" if not is_gray else "#111111",
    )

    # Row 1: Within-Cohort 5x5 Nested CV Pipeline
    _draw_box(
        ax,
        0.02,
        0.54,
        0.185,
        0.27,
        "Harmonized Cohorts\nGolub (n=72, Hu6800)\nGSE51082 (n=66, U133A)\nMILE (n=1,292, U133+ 2.0)\n5,428 Shared HUGO Genes",
        fc=c_data,
        ec="#0072B2" if not is_gray else ec_dark,
        fontsize=7.9,
    )
    _draw_box(
        ax,
        0.265,
        0.65,
        0.145,
        0.19,
        "5x5 Stratified\nOuter Split\nSeeds {42..101112}\n(25 Outer Folds)",
        fc=c_split,
        ec="#D55E00" if not is_gray else ec_dark,
        fontsize=7.9,
    )
    _draw_box(
        ax,
        0.435,
        0.65,
        0.155,
        0.19,
        "Fold-Internal\nPreprocessing\nProbeCollapser (Train)\nLog2 + Z-Score",
        fc=c_pipe,
        ec="#009E73" if not is_gray else ec_dark,
        fontsize=7.9,
    )
    _draw_box(
        ax,
        0.615,
        0.65,
        0.130,
        0.19,
        "Selector &\nAuto-k Grid\nANOVA / MI / Rand\nk in {3..5428}",
        fc=c_pipe,
        ec="#009E73" if not is_gray else ec_dark,
        fontsize=7.9,
    )

    # Inner Tuning & 7 Model Families
    _draw_box(
        ax,
        0.265,
        0.37,
        0.220,
        0.20,
        "Inner 5-Fold Tuning\nClassical: 30 Optuna TPE Trials\nNeural: Early-Stop Val Split\nTabPFN: Zero-Tuning Context",
        fc=c_model,
        ec="#6A4C93" if not is_gray else ec_dark,
        fontsize=7.8,
    )
    _draw_box(
        ax,
        0.515,
        0.37,
        0.230,
        0.20,
        "7 Model Families\nLogReg | SVM | RF\nMLP (B1) | MILE->Golub FT\nFT-Transformer | TabPFN v2 & 3.5",
        fc=c_model,
        ec="#6A4C93" if not is_gray else ec_dark,
        fontsize=7.8,
    )

    # Evaluation Column
    _draw_box(
        ax,
        0.795,
        0.56,
        0.185,
        0.30,
        "Outer Test Eval\nMean +/- SD & 95% CI\nNadeau-Bengio & Wilcoxon\nSHAP + Perm. Importance\nGolub 38/34 Fixed Split",
        fc=c_eval,
        ec="#B2182B" if not is_gray else ec_dark,
        fontsize=7.9,
    )

    # Bottom Row: Safeguards & Cross-Platform Transfer
    _draw_box(
        ax,
        0.02,
        0.06,
        0.29,
        0.18,
        "Negative Null Control (Ambroise 2002)\nGaussian Noise (n=72, p=1,000)\nYields ROC-AUC ~ 0.50 (Zero Leakage)",
        fc="#F3F3F3" if is_gray else "#F7F7F7",
        ec="#555555",
        fontsize=7.8,
    )
    _draw_box(
        ax,
        0.35,
        0.06,
        0.34,
        0.18,
        "Zero-Shot Cross-Platform Transfer (6 Pairs)\nn=1 Per-Sample Rank Normalization\nZero Target Cohort Statistics Used",
        fc=c_data,
        ec="#0072B2" if not is_gray else ec_dark,
        fontsize=7.8,
    )
    _draw_box(
        ax,
        0.73,
        0.06,
        0.25,
        0.18,
        "Pretrained Flagship Export\n9 Checkpoints + SHA-256\nSingle-Command run_all.py",
        fc=c_eval,
        ec=ec_dark,
        fontsize=7.8,
    )

    # Arrows cleanly routed (orthogonal elbow from Selector -> Inner 5-Fold Tuning)
    _draw_arrow(ax, (0.205, 0.745), (0.265, 0.745))
    _draw_arrow(ax, (0.410, 0.745), (0.435, 0.745))
    _draw_arrow(ax, (0.590, 0.745), (0.615, 0.745))
    ax.plot([0.680, 0.680, 0.375], [0.650, 0.612, 0.612], color="#333333", linewidth=1.3)
    _draw_arrow(ax, (0.375, 0.612), (0.375, 0.570))
    _draw_arrow(ax, (0.485, 0.470), (0.515, 0.470))
    _draw_arrow(ax, (0.745, 0.470), (0.795, 0.660))
    _draw_arrow(ax, (0.112, 0.540), (0.112, 0.245))
    _draw_arrow(ax, (0.175, 0.540), (0.350, 0.165))
    _draw_arrow(ax, (0.885, 0.560), (0.855, 0.245))

    fig.suptitle(
        "Figure 7: Zero-Leakage Nested Cross-Validation, Cross-Platform Transfer, and Null-Control Architecture",
        fontsize=10.5,
        fontweight="bold",
        y=0.98,
    )
    return fig


# ==============================================================================
# Figure 8: Multi-Cohort CV Score Boxplots (F6)
# ==============================================================================
def plot_cv_score_boxplots(cache: Dict[str, Any], tables_dir: Path, preset: str = "academic") -> plt.Figure:
    apply_style(preset)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.7), sharey=True)
    cohorts = [("golub", "Golub et al. (n=72, 25 Folds)"), ("gse51082", "GSE51082 (n=66, 25 Folds)"), ("mile", "MILE Study (n=1,292, 25 Folds)")]

    for ax, (cohort, title), badge in zip(axes, cohorts, ["(a)", "(b)", "(c)"]):
        c_scores = cache["cv_fold_scores"][cohort]
        order = list(ALL_MODEL_KEYS) + (["mlp_finetuned"] if cohort == "golub" and "mlp_finetuned" in c_scores else [])
        data = [c_scores[m]["balanced_accuracy"] for m in order]
        labels = [SHORT_MODEL_NAMES[m] for m in order]
        styles = [get_model_style(m, preset) for m in order]

        bp = ax.boxplot(
            data,
            patch_artist=True,
            widths=0.56,
            showmeans=True,
            meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 4.5},
            medianprops={"color": "#111111", "linewidth": 1.4},
            whiskerprops={"linewidth": 1.0, "color": "#444444"},
            capprops={"linewidth": 1.0, "color": "#444444"},
            flierprops={"marker": "", "alpha": 0},
        )
        rng = np.random.default_rng(42)
        for idx, (box, st, vals) in enumerate(zip(bp["boxes"], styles, data), start=1):
            box.set_facecolor(st["color"])
            box.set_alpha(0.55)
            box.set_edgecolor("#222222")
            jitter = rng.normal(0.0, 0.06, size=len(vals))
            ax.scatter(
                np.full(len(vals), idx) + jitter,
                vals,
                s=14,
                color=st["color"],
                edgecolor="#222222",
                linewidth=0.35,
                alpha=0.75,
                zorder=3,
            )

        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(labels, rotation=28, ha="right")
        _add_panel_badge(ax, badge, title)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        sns.despine(ax=ax)

        if cohort == "golub":
            ax.text(
                0.52,
                0.08,
                "MILE->Golub FT:\n0.987 ± 0.028\n(p_Wilc-Holm = 0.047 vs. scratch)",
                transform=ax.transAxes,
                fontsize=7.3,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFF9F9", "edgecolor": "#B2182B", "alpha": 0.9},
            )
        elif cohort == "gse51082":
            ax.text(
                0.50,
                0.10,
                "All 7 Models Reach\n1.000 ± 0.000 Ceiling\n(n=66 small cohort)",
                transform=ax.transAxes,
                fontsize=7.5,
                ha="center",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7F7F7", "edgecolor": "#666666", "alpha": 0.9},
            )
        elif cohort == "mile":
            ax.text(
                0.42,
                0.08,
                "TabPFN v2 (0.983) & 3.5 (0.984)\n> RF (0.978)\n(p_Wilc-Holm = 0.006 & 0.017)",
                transform=ax.transAxes,
                fontsize=7.3,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F4F8FC", "edgecolor": "#0072B2", "alpha": 0.9},
            )

    axes[0].set_ylabel("Outer Fold Balanced Accuracy (5x5 Nested CV)")
    axes[0].set_ylim(0.76, 1.02)
    fig.suptitle(
        "Figure 8: Repeated 5x5 Nested Cross-Validation Balanced Accuracy Across Models and Cohorts (Auto-k)",
        fontsize=10.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig


# ==============================================================================
# Figure 9: Mean ROC & Precision-Recall Curves with ±1 SD Confidence Bands
# ==============================================================================
def plot_roc_pr_curves(cache: Dict[str, Any], preset: str = "academic") -> plt.Figure:
    apply_style(preset)
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.6))
    specs = [
        ("golub", "roc", axes[0, 0], "(a)", "Golub (n=72): Mean ROC ± 1 SD (25 Folds)"),
        ("golub", "pr", axes[0, 1], "(b)", "Golub (n=72): Mean Precision-Recall ± 1 SD"),
        ("mile", "roc", axes[1, 0], "(c)", "MILE (n=1,292): Mean ROC ± 1 SD (25 Folds)"),
        ("mile", "pr", axes[1, 1], "(d)", "MILE (n=1,292): Mean Precision-Recall ± 1 SD"),
    ]

    for cohort, kind, ax, badge, title in specs:
        curves = cache["roc_pr_curves"][cohort]
        if kind == "roc":
            ax.plot([0, 1], [0, 1], linestyle=":", color="#888888", linewidth=1.0, label="Chance (AUC=0.50)")
        else:
            baseline = 25 / 72 if cohort == "golub" else 542 / 1292
            ax.axhline(baseline, linestyle=":", color="#888888", linewidth=1.0, label=f"Prevalence ({baseline:.2f})")

        # Inset zoom for ROC corner where curves cluster near 1.0
        inset = None
        if kind == "roc":
            inset = ax.inset_axes([0.44, 0.14, 0.50, 0.44])
            inset.set_xlim(0.0, 0.18)
            inset.set_ylim(0.82, 1.01)
            inset.grid(True, linestyle="--", alpha=0.35)
            inset.tick_params(labelsize=6.8)

        for model in ALL_MODEL_KEYS:
            c = curves[model]
            st = get_model_style(model, preset)
            grid = np.asarray(c["grid"])
            if kind == "roc":
                y_m = np.asarray(c["tpr_mean"])
                y_s = np.asarray(c["tpr_std"])
                lbl = f"{SHORT_MODEL_NAMES[model]} ({c['roc_auc_mean']:.3f})"
            else:
                y_m = np.asarray(c["precision_mean"])
                y_s = np.asarray(c["precision_std"])
                lbl = f"{SHORT_MODEL_NAMES[model]} ({c['pr_auc_mean']:.3f})"

            ax.plot(
                grid,
                y_m,
                color=st["color"],
                linestyle=st["linestyle"],
                linewidth=1.55,
                label=lbl,
            )
            ax.fill_between(
                grid,
                np.clip(y_m - y_s, 0.0, 1.0),
                np.clip(y_m + y_s, 0.0, 1.0),
                color=st["color"],
                alpha=0.07,
            )
            if inset is not None:
                inset.plot(grid, y_m, color=st["color"], linestyle=st["linestyle"], linewidth=1.2)

        _add_panel_badge(ax, badge, title)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(0.0, 1.03)
        ax.set_xlabel("False Positive Rate" if kind == "roc" else "Recall (Sensitivity)")
        ax.set_ylabel("True Positive Rate" if kind == "roc" else "Precision")
        ax.grid(True, linestyle="--", alpha=0.4)
        if kind == "roc":
            ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.72), fontsize=7.0, frameon=True, ncol=1)
        else:
            ax.legend(loc="lower left", fontsize=7.0, frameon=True, ncol=1)
        sns.despine(ax=ax)

    fig.suptitle(
        "Figure 9: Mean ROC and Precision-Recall Trajectories with Confidence Bands Across 25 Nested CV Folds",
        fontsize=10.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    return fig


# ==============================================================================
# Figure 10: Confusion Matrices (Golub 38/34 Fixed Split + 25-Fold Outer CV)
# ==============================================================================
def plot_confusion_matrices(cache: Dict[str, Any], preset: str = "academic") -> plt.Figure:
    apply_style(preset)
    cmap = "Greys" if preset == "grayscale" else "Blues"
    fig = plt.figure(figsize=(13.2, 6.2))
    gs = fig.add_gridspec(2, 6, hspace=0.45, wspace=0.28)

    fixed_list = cache["confusion_matrices"]["golub_fixed_38_34"]
    for idx, entry in enumerate(fixed_list):
        ax = fig.add_subplot(gs[0, idx])
        mat = np.array([[entry["tn"], entry["fp"]], [entry["fn"], entry["tp"]]], dtype=float)
        row_pct = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0) * 100.0
        ax.imshow(row_pct, cmap=cmap, vmin=0, vmax=100, aspect="equal")
        for r in range(2):
            for c_idx in range(2):
                val = int(mat[r, c_idx])
                pct = row_pct[r, c_idx]
                txt_col = "white" if pct > 55 else "#111111"
                ax.text(c_idx, r, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=txt_col, fontsize=8.0, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["ALL", "AML"], fontsize=7.8)
        ax.set_yticklabels(["ALL", "AML"] if idx == 0 else ["", ""], fontsize=7.8)
        if idx == 0:
            ax.set_ylabel("True (38/34)")
        ax.set_xlabel("Predicted")
        ax.set_title(
            f"{SHORT_MODEL_NAMES[entry['model']]}\nBalAcc={entry['balanced_accuracy']:.3f}",
            fontsize=8.3,
            fontweight="bold",
        )

    # Bottom Row: 4 aggregated 25-fold outer CV matrices centered across columns
    agg_items = [
        ("Golub 25-Fold Agg.", cache["confusion_matrices"]["nested_cv_agg"]["golub"][0], 0),
        ("Golub 25-Fold Agg.", cache["confusion_matrices"]["nested_cv_agg"]["golub"][1], 1),
        ("MILE 25-Fold Agg.", cache["confusion_matrices"]["nested_cv_agg"]["mile"][0], 3),
        ("MILE 25-Fold Agg.", cache["confusion_matrices"]["nested_cv_agg"]["mile"][1], 4),
    ]
    for subtitle, entry, col_idx in agg_items:
        ax = fig.add_subplot(gs[1, col_idx])
        mat = np.array([[entry["tn"], entry["fp"]], [entry["fn"], entry["tp"]]], dtype=float)
        row_pct = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0) * 100.0
        ax.imshow(row_pct, cmap=cmap, vmin=0, vmax=100, aspect="equal")
        for r in range(2):
            for c_idx in range(2):
                val = int(mat[r, c_idx])
                pct = row_pct[r, c_idx]
                txt_col = "white" if pct > 55 else "#111111"
                ax.text(c_idx, r, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=txt_col, fontsize=7.5, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["ALL", "AML"], fontsize=7.8)
        show_left = col_idx in (0, 3)
        ax.set_yticklabels(["ALL", "AML"] if show_left else ["", ""], fontsize=7.8)
        if show_left:
            ax.set_ylabel("True Subtype")
        ax.set_xlabel("Predicted")
        ax.set_title(
            f"{subtitle}\n{SHORT_MODEL_NAMES[entry['model']]} ({entry['balanced_accuracy_mean']:.3f})",
            fontsize=8.2,
            fontweight="bold",
        )

    # Hide unused spacer slots on row 2
    for empty_col in (2, 5):
        ax_e = fig.add_subplot(gs[1, empty_col])
        ax_e.axis("off")

    fig.text(0.5, 0.94, "(a) Independent Held-Out Golub 38/34 Test Split (k=50, n_test=34)", ha="center", fontsize=9.3, fontweight="bold")
    fig.text(0.5, 0.45, "(b) Aggregated 25-Fold Outer Nested CV Confusion Matrices (Auto-k)", ha="center", fontsize=9.3, fontweight="bold")
    fig.suptitle(
        "Figure 10: Confusion Matrices Across Golub 38/34 Fixed Split and 5x5 Nested CV",
        fontsize=10.5,
        fontweight="bold",
        y=0.99,
    )
    return fig


# ==============================================================================
# Figure 11: Feature Count (k) Ablation & Random Subset Paradox (RQ1 / F6)
# ==============================================================================
def plot_k_ablation_and_random_paradox(cache: Dict[str, Any], preset: str = "academic") -> plt.Figure:
    apply_style(preset)
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))
    k_vals = ["3", "6", "15", "50", "100", "500", "5428"]
    x_pos = np.arange(len(k_vals))

    def _get_series(cohort: str, model: str, selector: str) -> Tuple[List[float], List[float], List[float]]:
        rows = {
            str(r["k_spec"]): r
            for r in cache["k_ablation"][cohort]
            if r["model"] == model and r["selector"] == selector
        }
        xs, ys, es = [], [], []
        for idx, k in enumerate(k_vals):
            if k in rows:
                xs.append(idx)
                ys.append(rows[k]["bal_acc_mean"])
                es.append(rows[k]["bal_acc_std"])
        return xs, ys, es

    # (a) Golub Supervised vs Random (M=30)
    ax = axes[0]
    plot_specs_a = [
        ("svm", "mi", "SVM (MI)"),
        ("ft_transformer", "anova", "FT-Trans. (ANOVA)"),
        ("tabpfn_v35", "mi", "TabPFN-3.5 (MI)"),
        ("logreg", "anova", "LogReg (ANOVA)"),
        ("svm", "random", "SVM Random (M=30)"),
        ("logreg", "random", "LogReg Random (M=30)"),
    ]
    for model, sel, label in plot_specs_a:
        style_key = "random" if sel == "random" else model
        st = get_model_style(style_key, preset)
        ls = ":" if sel == "random" else st["linestyle"]
        xs, ys, _ = _get_series("golub", model, sel)
        ax.plot(xs, ys, marker=st["marker"], linestyle=ls, color=st["color"], markersize=5, linewidth=1.6, label=label)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(k_vals)
    ax.set_ylim(0.54, 1.01)
    ax.set_xlabel("Selected Feature Budget (k Genes)")
    ax.set_ylabel("Mean Outer Balanced Accuracy")
    _add_panel_badge(ax, "(a)", "Golub (n=72): Supervised vs. Random (M=30)")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.0, frameon=True)
    sns.despine(ax=ax)

    # (b) MILE Feature Scaling (Classical + B1/B2)
    ax = axes[1]
    for model, sel in [
        ("svm", "mi"),
        ("tabpfn_v35", "mi"),
        ("tabpfn_v2", "mi"),
        ("ft_transformer", "mi"),
        ("mlp", "mi"),
        ("rf", "anova"),
        ("svm", "random"),
    ]:
        style_key = "random" if sel == "random" else model
        st = get_model_style(style_key, preset)
        lbl = "SVM Random (M=30)" if sel == "random" else f"{SHORT_MODEL_NAMES[model]}"
        xs, ys, _ = _get_series("mile", model, sel)
        ax.plot(xs, ys, marker=st["marker"], linestyle=":" if sel == "random" else st["linestyle"], color=st["color"], markersize=5, linewidth=1.6, label=lbl)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(k_vals)
    ax.set_ylim(0.58, 1.005)
    ax.set_xlabel("Selected Feature Budget (k Genes)")
    ax.set_ylabel("Mean Outer Balanced Accuracy")
    _add_panel_badge(ax, "(b)", "MILE (n=1,292): k-Sweep Across All Paradigms")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.0, frameon=True, ncol=2)
    sns.despine(ax=ax)

    # (c) Random Subset Paradox: Accuracy vs. Jaccard Stability (Golub k=50 vs MILE k=50)
    ax = axes[2]
    stab = cache["interpretability"]["stability_and_biomarkers"]
    golub_svm_bal = next(r["bal_acc_mean"] for r in cache["k_ablation"]["golub"] if r["model"] == "svm" and r["selector"] == "anova" and r["k_spec"] == "50")
    golub_rand_bal = next(r["bal_acc_mean"] for r in cache["k_ablation"]["golub"] if r["model"] == "svm" and r["selector"] == "random" and r["k_spec"] == "500")
    golub_svm_jac = next(r["jaccard_mean"] for r in stab if r["cohort"] == "golub" and r["model"] == "svm" and r["selector"] == "anova")
    golub_rand_jac = next(r["jaccard_mean"] for r in stab if r["cohort"] == "golub" and r["model"] == "svm" and r["selector"] == "random")
    mile_svm_bal = next(r["bal_acc_mean"] for r in cache["k_ablation"]["mile"] if r["model"] == "svm" and r["selector"] == "anova" and r["k_spec"] == "50")
    mile_rand_bal = next(r["bal_acc_mean"] for r in cache["k_ablation"]["mile"] if r["model"] == "svm" and r["selector"] == "random" and r["k_spec"] == "500")
    mile_svm_jac = next(r["jaccard_mean"] for r in stab if r["cohort"] == "mile" and r["model"] == "svm" and r["selector"] == "anova")
    mile_rand_jac = next(r["jaccard_mean"] for r in stab if r["cohort"] == "mile" and r["model"] == "svm" and r["selector"] == "random")

    cats = ["Golub\nANOVA", "Golub\nRand-500", "MILE\nANOVA", "MILE\nRand-500"]
    accs = [golub_svm_bal, golub_rand_bal, mile_svm_bal, mile_rand_bal]
    jacs = [golub_svm_jac, golub_rand_jac, mile_svm_jac, mile_rand_jac]
    cx = np.arange(len(cats))
    w = 0.36
    c1 = "#0072B2" if preset != "grayscale" else "#2B2B2B"
    c2 = "#D55E00" if preset != "grayscale" else "#888888"
    b1 = ax.bar(cx - w / 2, accs, width=w, color=c1, edgecolor="#222222", label="Balanced Accuracy")
    b2 = ax.bar(cx + w / 2, jacs, width=w, color=c2, edgecolor="#222222", hatch="//", label="Fold Jaccard Stability (k=50)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=7.2)

    ax.set_xticks(cx)
    ax.set_xticklabels(cats)
    ax.set_ylim(0.0, 1.24)
    ax.set_ylabel("Score [0, 1]")
    _add_panel_badge(ax, "(c)", "Resolving the Random Subset Paradox")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper center", ncol=2, fontsize=6.9, frameon=True)
    sns.despine(ax=ax)

    fig.suptitle(
        "Figure 11: Feature-Budget Ablation (k-Sweep) and Resolution of the Random Subset Paradox",
        fontsize=10.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig


# ==============================================================================
# Figure 12: Hyperparameter Sensitivity & Computational Cost Pareto (F6 / Sec 5.2)
# ==============================================================================
def plot_hyperparameter_sensitivity(
    cache: Dict[str, Any],
    tables_dir: Path,
    preset: str = "academic",
) -> plt.Figure:
    apply_style(preset)
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2))
    trials = cache["hyperparam_trials"]

    # (a) LogReg: Regularization C vs Inner ROC-AUC
    ax = axes[0, 0]
    df_lr = pd.DataFrame(trials["logreg"])
    df_lr["log10_C"] = np.log10(df_lr["C"].clip(lower=1e-6))
    df_lr["penalty_regime"] = np.where(df_lr["l1_ratio"] >= 0.67, "L1-heavy (>=0.67)", np.where(df_lr["l1_ratio"] <= 0.33, "L2-heavy (<=0.33)", "Balanced ElasticNet"))
    regimes = [("L2-heavy (<=0.33)", "#0072B2" if preset != "grayscale" else "#222222", "o"),
               ("Balanced ElasticNet", "#009E73" if preset != "grayscale" else "#555555", "s"),
               ("L1-heavy (>=0.67)", "#D55E00" if preset != "grayscale" else "#888888", "^")]
    for reg, col, mk in regimes:
        sub = df_lr[df_lr["penalty_regime"] == reg]
        ax.scatter(sub["log10_C"], sub["mean_roc_auc"], s=14, alpha=0.35, color=col, marker=mk)
        bins = np.linspace(sub["log10_C"].min(), sub["log10_C"].max(), 8)
        sub = sub.assign(bin=pd.cut(sub["log10_C"], bins=bins, include_lowest=True))
        grp = sub.groupby("bin", observed=True)[["log10_C", "mean_roc_auc"]].mean().dropna()
        ax.plot(grp["log10_C"], grp["mean_roc_auc"], color=col, marker=mk, linewidth=1.8, markersize=5, label=reg)
    ax.set_xlabel(r"$\log_{10}(C)$ (Inverse Regularization Strength)")
    ax.set_ylabel("Inner 5-Fold ROC-AUC (Golub)")
    ax.set_ylim(0.45, 1.03)
    _add_panel_badge(ax, "(a)", "LogReg Optuna Trials: C & ElasticNet Regime")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=7.3, frameon=True)
    sns.despine(ax=ax)

    # (b) SVM: Kernel & C Sensitivity
    ax = axes[0, 1]
    df_svm = pd.DataFrame(trials["svm"])
    df_svm["log10_C"] = np.log10(df_svm["C"].clip(lower=1e-6))
    for kern, col, mk, ls in [
        ("linear", "#D55E00" if preset != "grayscale" else "#111111", "s", "-"),
        ("rbf", "#56B4E9" if preset != "grayscale" else "#777777", "o", "--"),
    ]:
        sub = df_svm[df_svm["kernel"] == kern]
        ax.scatter(sub["log10_C"], sub["mean_roc_auc"], s=14, alpha=0.32, color=col, marker=mk)
        bins = np.linspace(sub["log10_C"].min(), sub["log10_C"].max(), 9)
        grp = sub.assign(bin=pd.cut(sub["log10_C"], bins=bins, include_lowest=True)).groupby("bin", observed=True)[["log10_C", "mean_roc_auc"]].mean().dropna()
        ax.plot(grp["log10_C"], grp["mean_roc_auc"], color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=5, label=f"SVM ({kern})")
    ax.set_xlabel(r"$\log_{10}(C)$ (Margin Penalty)")
    ax.set_ylabel("Inner 5-Fold ROC-AUC (Golub)")
    ax.set_ylim(0.45, 1.03)
    _add_panel_badge(ax, "(b)", "SVM Optuna Trials: Linear vs. RBF Kernel")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)
    sns.despine(ax=ax)

    # (c) Random Forest: max_depth & n_estimators Sensitivity
    ax = axes[1, 0]
    df_rf = pd.DataFrame(trials["rf"])
    df_rf["depth_lbl"] = df_rf["max_depth"].apply(lambda d: "None" if d == -1 else str(int(d)))
    depth_order = [d for d in ["3", "5", "8", "12", "None"] if d in set(df_rf["depth_lbl"])]
    n_est_vals = sorted(df_rf["n_estimators"].unique())
    piv = df_rf.pivot_table(index="depth_lbl", columns="n_estimators", values="mean_roc_auc", aggfunc="mean").reindex(depth_order)
    sns.heatmap(
        piv,
        ax=ax,
        annot=True,
        fmt=".3f",
        cmap="Greys" if preset == "grayscale" else "YlGnBu",
        cbar_kws={"label": "Mean Inner ROC-AUC"},
        annot_kws={"fontsize": 7.8},
    )
    ax.set_xlabel("Number of Trees (n_estimators)")
    ax.set_ylabel("Max Tree Depth")
    _add_panel_badge(ax, "(c)", "Random Forest Sensitivity (Inner ROC-AUC)")

    # (d) Runtime vs Accuracy Pareto Frontier (Golub & MILE Auto-k)
    ax = axes[1, 1]
    rt_df = pd.read_csv(tables_dir / "runtime_cost_comparison.csv")
    mile_offsets = {
        "mlp": (-28, -13),
        "tabpfn_v35": (-8, 9),
        "tabpfn_v2": (-16, -13),
        "ft_transformer": (-10, 9),
        "logreg": (6, -9),
        "svm": (6, 4),
        "rf": (-18, 8),
    }
    for cohort in ("golub", "mile"):
        sub = rt_df[rt_df["cohort"] == cohort]
        for _, r in sub.iterrows():
            mod = str(r["model"])
            st = get_model_style(mod, preset)
            msize = 70 if cohort == "golub" else 105
            alpha = 0.60 if cohort == "golub" else 0.95
            ax.scatter(
                r["fit_time_sec_mean"],
                r["balanced_accuracy_mean"],
                s=msize,
                color=st["color"],
                marker=st["marker"],
                edgecolor="#111111" if cohort == "mile" else "#555555",
                linewidth=1.1 if cohort == "mile" else 0.7,
                alpha=alpha,
            )
            if cohort == "mile":
                dx, dy = mile_offsets.get(mod, (5, 4))
                ax.annotate(
                    SHORT_MODEL_NAMES[mod],
                    (r["fit_time_sec_mean"], r["balanced_accuracy_mean"]),
                    textcoords="offset points",
                    xytext=(dx, dy),
                    fontsize=7.0,
                )
    # Compact legend for cohort shape clarity
    ax.scatter([], [], s=65, color="#FFFFFF", edgecolor="#555555", alpha=0.8, label="Golub (small markers)")
    ax.scatter([], [], s=95, color="#FFFFFF", edgecolor="#111111", linewidth=1.2, label="MILE (bold + labeled)")
    ax.set_xscale("log")
    ax.set_xlim(0.12, 95.0)
    ax.set_xlabel("Mean Fit Time per Outer Fold (seconds, log scale)")
    ax.set_ylabel("Auto-k Balanced Accuracy")
    ax.set_ylim(0.942, 0.992)
    _add_panel_badge(ax, "(d)", "Accuracy vs. Fit-Time Pareto Cost")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", fontsize=7.3, frameon=True)
    sns.despine(ax=ax)

    fig.suptitle(
        "Figure 12: Inner-CV Hyperparameter Sensitivity (750 Trials/Model) & Computational Cost Efficiency",
        fontsize=10.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    return fig


# ==============================================================================
# Figure 13: Neural Training/Validation Loss Curves & MILE->Golub Transfer (B1/B2)
# ==============================================================================
def plot_neural_loss_curves_and_transfer(tables_dir: Path, preset: str = "academic") -> plt.Figure:
    apply_style(preset)
    lc = json.loads((tables_dir / "phase4_loss_curves.json").read_text(encoding="utf-8"))
    xfer_df = pd.read_csv(tables_dir / "phase4_mlp_transfer_ablation.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))

    def _plot_curve(ax: plt.Axes, key: str, label_prefix: str, col_tr: str, col_va: str, max_ep: int = 75) -> None:
        curve = [pt for pt in lc[key]["mean_curve"] if pt["epoch"] <= max_ep and pt.get("n_folds_active", 25) >= 5]
        ep = np.array([pt["epoch"] for pt in curve])
        tr_m = np.array([pt["train_loss_mean"] for pt in curve])
        va_m = np.array([pt["val_loss_mean"] for pt in curve])
        va_s = np.array([pt.get("val_loss_std", 0.0) for pt in curve])
        ax.plot(ep, tr_m, color=col_tr, linestyle="--", linewidth=1.4, label=f"{label_prefix} Train")
        ax.plot(ep, va_m, color=col_va, linestyle="-", linewidth=1.8, label=f"{label_prefix} Val")
        ax.fill_between(ep, np.maximum(0.0, va_m - va_s), va_m + va_s, color=col_va, alpha=0.10)
        best_idx = int(np.argmin(va_m))
        ax.scatter([ep[best_idx]], [va_m[best_idx]], color=col_va, edgecolor="black", s=45, zorder=5)

    # (a) Regularized MLP (B1) Loss Curves
    ax = axes[0]
    _plot_curve(ax, "golub__mlp__mi__k_auto", "Golub Auto-k", "#56B4E9" if preset != "grayscale" else "#777777", "#0072B2" if preset != "grayscale" else "#222222")
    _plot_curve(ax, "mile__mlp__mi__k_auto", "MILE Auto-k", "#CC79A7" if preset != "grayscale" else "#999999", "#B2182B" if preset != "grayscale" else "#000000")
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Weighted BCE Loss (± 1 SD)")
    ax.set_ylim(0.0, 1.05)
    _add_panel_badge(ax, "(a)", "Regularized MLP (B1): Convergence")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)
    sns.despine(ax=ax)

    # (b) FT-Transformer (B2) Early-Stopping Prevention
    ax = axes[1]
    _plot_curve(ax, "golub__ft_transformer__anova__k_auto", "Golub Auto-k", "#E69F00" if preset != "grayscale" else "#777777", "#D55E00" if preset != "grayscale" else "#222222")
    _plot_curve(ax, "mile__ft_transformer__mi__k_50", "MILE k=50", "#009E73" if preset != "grayscale" else "#555555", "#006837" if preset != "grayscale" else "#000000")
    ax.annotate(
        "Patience window\nrebound -> early-stop\nrestores best weights",
        xy=(48, 0.095),
        xytext=(31, 0.42),
        arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 1.0},
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFFDF7", "edgecolor": "#555555"},
    )
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Weighted BCE Loss (± 1 SD)")
    ax.set_ylim(0.0, 1.05)
    _add_panel_badge(ax, "(b)", "FT-Transformer (B2): Early Stopping")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)
    sns.despine(ax=ax)

    # (c) MILE -> Golub MLP Transfer Ablation (per_sample_rank)
    ax = axes[2]
    sub = xfer_df[(xfer_df["scaler_mode"] == "per_sample_rank") & (xfer_df["selector"] == "anova")].copy()
    k_cats = ["50", "500", "5428", "auto"]
    modes = [
        ("scratch", "Golub Scratch", "#7F7F7F" if preset != "grayscale" else "#AAAAAA", "//"),
        ("zero_shot", "MILE Zero-Shot", "#56B4E9" if preset != "grayscale" else "#666666", ".."),
        ("finetuned", "MILE->Golub Fine-Tuned", "#B2182B" if preset != "grayscale" else "#1A1A1A", ""),
    ]
    cx = np.arange(len(k_cats))
    bw = 0.25
    for m_idx, (mode, lbl, col, ht) in enumerate(modes):
        vals, err_lo, err_hi = [], [], []
        for k in k_cats:
            row = sub[(sub["k_spec"].astype(str) == k) & (sub["transfer_mode"] == mode)].iloc[0]
            mu = float(row["balanced_accuracy_mean"])
            vals.append(mu)
            err_lo.append(max(0.0, mu - float(row["balanced_accuracy_ci95_low"])))
            err_hi.append(max(0.0, float(row["balanced_accuracy_ci95_high"]) - mu))
        offset = (m_idx - 1) * bw
        bars = ax.bar(
            cx + offset,
            vals,
            width=bw,
            yerr=[err_lo, err_hi],
            capsize=2.5,
            color=col,
            edgecolor="#222222",
            hatch=ht,
            label=lbl,
        )
        for bar, v in zip(bars, vals):
            if mode == "finetuned":
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")

    ax.text(0.03, 0.14, "Auto-k Fine-Tuned = 0.987\n(p_Wilc-Holm = 0.047 vs. Scratch)", transform=ax.transAxes, fontsize=7.2, bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF9F9", "edgecolor": "#B2182B"})
    ax.set_xticks(cx)
    ax.set_xticklabels(["k=50", "k=500", "k=5428", "Auto-k"])
    ax.set_ylim(0.55, 1.07)
    ax.set_ylabel("Golub Outer Balanced Accuracy (95% CI)")
    _add_panel_badge(ax, "(c)", "MILE->Golub MLP Transfer (Rank)")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.0, frameon=True)
    sns.despine(ax=ax)

    fig.suptitle(
        "Figure 13: Neural Convergence Diagnostics, Early-Stopping Protection, and MILE-to-Golub Transfer Ablation",
        fontsize=10.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig


# ==============================================================================
# Figure 14: Zero-Shot 6-Direction Cross-Platform Transfer Heatmaps (RQ3)
# ==============================================================================
def plot_cross_platform_transfer_heatmap(tables_dir: Path, preset: str = "academic") -> plt.Figure:
    apply_style(preset)
    c_xfer = pd.read_csv(tables_dir / "cross_platform_transfer_summary.csv")
    p_xfer = pd.read_csv(tables_dir / "phase4_cross_platform_transfer.csv")
    df = pd.concat([c_xfer, p_xfer], ignore_index=True)
    df["k_spec"] = df["k_spec"].astype(str)
    df = df[(df["k_spec"] == "auto") & (df["selector"].isin(["anova", "mi"]))].copy()
    df["pair"] = df["source_cohort"].str.upper() + " -> " + df["target_cohort"].str.upper()

    # Best supervised selector per (scaler, pair, model) at Auto-k
    agg = (
        df.sort_values("balanced_accuracy", ascending=False)
        .groupby(["scaler_mode", "pair", "model"], as_index=False)
        .first()
    )

    pairs = [
        "GOLUB -> GSE51082",
        "GSE51082 -> GOLUB",
        "GOLUB -> MILE",
        "MILE -> GOLUB",
        "GSE51082 -> MILE",
        "MILE -> GSE51082",
    ]
    scalers = [
        ("source_zscore", "(a) Naive Source Z-Score"),
        ("per_sample_zscore", "(b) n=1 Per-Sample Z-Score"),
        ("per_sample_rank", "(c) n=1 Per-Sample Rank"),
    ]
    col_labels = [SHORT_MODEL_NAMES[m] for m in ALL_MODEL_KEYS]
    cmap = "Greys" if preset == "grayscale" else "RdYlGn"

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), sharey=True)
    for ax_idx, (ax, (sc_key, title)) in enumerate(zip(axes, scalers)):
        piv = (
            agg[agg["scaler_mode"] == sc_key]
            .pivot(index="pair", columns="model", values="balanced_accuracy")
            .reindex(index=pairs, columns=list(ALL_MODEL_KEYS))
        )
        piv.columns = col_labels
        sns.heatmap(
            piv,
            ax=ax,
            vmin=0.48,
            vmax=1.0,
            cmap=cmap,
            annot=True,
            fmt=".3f",
            cbar=(ax_idx == 2),
            cbar_kws={"label": "Zero-Shot Balanced Accuracy"} if ax_idx == 2 else {},
            annot_kws={"fontsize": 7.5},
            linewidths=0.4,
            linecolor="#DDDDDD",
        )
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.set_xlabel("Model Family (Auto-k)")
        ax.set_xticklabels(col_labels, rotation=28, ha="right", fontsize=7.8)
        if ax_idx == 0:
            ax.set_ylabel("Directed Transfer Pair")
        else:
            ax.set_ylabel("")

    fig.suptitle(
        "Figure 14: Zero-Shot Cross-Platform Transfer Across 6 Directed Pairs & 3 Normalization Schemes",
        fontsize=10.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig


# ==============================================================================
# Figure 15: Consensus Feature Importance & Canonical Biomarker Recovery (F6 / F7)
# ==============================================================================
def plot_feature_importance_and_biomarkers(cache: Dict[str, Any], preset: str = "academic") -> plt.Figure:
    apply_style(preset)
    interp = cache["interpretability"]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.7))

    def _plot_top_genes(ax: plt.Axes, rows: List[Dict[str, Any]], badge: str, title: str) -> None:
        ordered = list(reversed(rows[:15]))
        genes = [r["gene"] + (" *" if r["is_canonical"] else "") for r in ordered]
        scores = [r["consensus_score"] for r in ordered]
        c_canon = "#D55E00" if preset != "grayscale" else "#1A1A1A"
        c_other = "#0072B2" if preset != "grayscale" else "#8C8C8C"
        colors = [c_canon if r["is_canonical"] else c_other for r in ordered]
        bars = ax.barh(range(len(genes)), scores, color=colors, edgecolor="#222222", linewidth=0.5)
        for bar, r in zip(bars, ordered):
            ax.text(bar.get_width() + 0.015, bar.get_y() + bar.get_height() / 2, f"{r['consensus_score']:.2f}", va="center", fontsize=7.0)
        ax.set_yticks(range(len(genes)))
        ax.set_yticklabels(genes, fontsize=7.8)
        for tick_lbl, r in zip(ax.get_yticklabels(), ordered):
            if r["is_canonical"]:
                tick_lbl.set_fontweight("bold")
                tick_lbl.set_color("#B2182B" if preset != "grayscale" else "#000000")
        ax.set_xlim(0.0, 1.15)
        ax.set_xlabel("Normalized Consensus SHAP Score")
        _add_panel_badge(ax, badge, title)
        ax.grid(axis="x", linestyle="--", alpha=0.45)
        sns.despine(ax=ax)

    _plot_top_genes(axes[0], interp["golub_top15_consensus"], "(a)", "Golub Top-15 Consensus Genes (*=Canonical)")
    _plot_top_genes(axes[1], interp["mile_top15_consensus"], "(b)", "MILE Top-15 Consensus Genes (*=Canonical)")

    # (c) Canonical Biomarker Recovery (/7) vs Fold Jaccard Stability
    ax = axes[2]
    stab = interp["stability_and_biomarkers"]
    items = [
        ("Golub LogReg", "golub", "logreg", "anova"),
        ("Golub MLP", "golub", "mlp", "anova"),
        ("Golub FT-Trans.", "golub", "ft_transformer", "anova"),
        ("Golub Random", "golub", "logreg", "random"),
        ("MILE LogReg", "mile", "logreg", "anova"),
        ("MILE MLP", "mile", "mlp", "anova"),
        ("MILE FT-Trans.", "mile", "ft_transformer", "anova"),
    ]
    labels, bio_frac, jaccard = [], [], []
    for lbl, coh, mod, sel in items:
        row = next(r for r in stab if r["cohort"] == coh and r["model"] == mod and r["selector"] == sel)
        labels.append(lbl)
        bio_frac.append(row["biomarkers_mean"] / 7.0)
        jaccard.append(row["jaccard_mean"])

    cy = np.arange(len(labels))
    h = 0.36
    c_bio = "#009E73" if preset != "grayscale" else "#333333"
    c_jac = "#56B4E9" if preset != "grayscale" else "#999999"
    b1 = ax.barh(cy + h / 2, bio_frac, height=h, color=c_bio, edgecolor="#222222", label="Canonical Recovery (/7)")
    b2 = ax.barh(cy - h / 2, jaccard, height=h, color=c_jac, edgecolor="#222222", hatch="//", label="Fold Jaccard Stability")
    for bar, frac in zip(b1, bio_frac):
        ax.text(bar.get_width() + 0.015, bar.get_y() + bar.get_height() / 2, f"{frac*7:.1f}/7", va="center", fontsize=6.8)
    for bar, jval in zip(b2, jaccard):
        ax.text(bar.get_width() + 0.015, bar.get_y() + bar.get_height() / 2, f"{jval:.2f}", va="center", fontsize=6.8)

    ax.set_yticks(cy)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.set_xlim(0.0, 1.15)
    ax.set_xlabel("Proportion [0, 1] (k=50)")
    _add_panel_badge(ax, "(c)", "Biomarker Recovery & Fold Stability")
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.legend(loc="center right", fontsize=7.2, frameon=True)
    sns.despine(ax=ax)

    fig.suptitle(
        "Figure 15: Model Interpretability, Canonical Hallmarks (CST3, CD33, MPO, FAH, CD19, LYZ, MME), & Stability",
        fontsize=10.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig


def generate_all_benchmark_figures(
    style: str = "academic",
    out_dir: Path = FIGURES_DIR,
    tables_dir: Path = TABLES_DIR,
    figures: Optional[Sequence[str]] = None,
) -> Dict[str, Tuple[Path, Optional[Path]]]:
    """Generates Phase 5 benchmark figures (fig7-fig15) as 300 DPI PNG + vector PDF."""
    cache = _load_cache(tables_dir)
    registry = {
        "fig7": ("fig7_zero_leakage_pipeline", lambda: plot_zero_leakage_pipeline(preset=style)),
        "fig8": ("fig8_cv_score_boxplots", lambda: plot_cv_score_boxplots(cache, tables_dir, preset=style)),
        "fig9": ("fig9_roc_pr_curves", lambda: plot_roc_pr_curves(cache, preset=style)),
        "fig10": ("fig10_confusion_matrices", lambda: plot_confusion_matrices(cache, preset=style)),
        "fig11": ("fig11_k_ablation_and_random_paradox", lambda: plot_k_ablation_and_random_paradox(cache, preset=style)),
        "fig12": ("fig12_hyperparameter_sensitivity", lambda: plot_hyperparameter_sensitivity(cache, tables_dir, preset=style)),
        "fig13": ("fig13_neural_loss_curves_and_transfer", lambda: plot_neural_loss_curves_and_transfer(tables_dir, preset=style)),
        "fig14": ("fig14_cross_platform_transfer_heatmap", lambda: plot_cross_platform_transfer_heatmap(tables_dir, preset=style)),
        "fig15": ("fig15_feature_importance_and_biomarkers", lambda: plot_feature_importance_and_biomarkers(cache, preset=style)),
    }

    selected = list(registry.keys()) if figures is None else list(figures)
    outputs: Dict[str, Tuple[Path, Optional[Path]]] = {}
    for key in selected:
        if key not in registry:
            raise ValueError(f"Unknown figure key '{key}'. Expected one of {list(registry.keys())}")
        fname, builder = registry[key]
        fig = builder()
        outputs[key] = save_figure(fig, fname, out_dir=out_dir, dpi=300, save_pdf=True, close=True)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 5 F6 publication benchmark figures.")
    parser.add_argument("--style", choices=["academic", "grayscale", "vibrant"], default="academic")
    parser.add_argument("--out-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--figures", type=str, default="", help="Comma-separated subset e.g. fig7,fig9")
    args = parser.parse_args()

    figs = [f.strip() for f in args.figures.split(",") if f.strip()] or None
    out = generate_all_benchmark_figures(style=args.style, out_dir=args.out_dir, figures=figs)
    for key, (png_p, pdf_p) in out.items():
        print(f"{key}: {png_p.name} + {pdf_p.name if pdf_p else 'no-pdf'}")


if __name__ == "__main__":
    main()
