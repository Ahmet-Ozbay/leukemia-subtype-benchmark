"""
MILE Study (GSE13159) Exploratory Data Analysis & 3-Cohort Cross-Platform Alignment.

Generates:
1. Figure 6 (outputs/figures/fig6_mile_eda_and_3cohort_alignment.{png,pdf}):
   (a) MILE DQN3 normalized expression distribution (min/max/median/skewness).
   (b) MILE acute subtype 2D PCA (n=1,292: 750 ALL vs. 542 AML) with silhouette score.
   (c) MILE tissue confounding diagnostic (BM vs. PB across all 5 superclasses, Fisher test).
   (d) 3-cohort cross-platform harmonization PCA (Golub + GSE51082 + MILE on shared HUGO genes).
2. Quantitative summary JSON (outputs/tables/mile_eda_summary.json) containing exact
   class/stage/tissue counts, Fisher exact test OR & CI, UMAP/PCA silhouettes,
   canonical biomarker effect sizes, and 3-way genome-wide Spearman concordance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import FIGURES_DIR, GLOBAL_SEED, TABLES_DIR
from src.data.io import load_dataset
from src.visualization.dge import CANONICAL_BIOMARKERS, compute_differential_expression
from src.visualization.style import apply_style, save_figure
from src.visualization.utils import get_feature_and_label_matrices


def _woolf_odds_ratio_ci(a: int, b: int, c: int, d: int) -> Tuple[float, Tuple[float, float]]:
    """Computes Odds Ratio (a*d)/(b*c) and 95% Woolf confidence interval."""
    # Add 0.5 Haldane-Anscombe correction only if any cell is zero
    if min(a, b, c, d) == 0:
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    else:
        aa, bb, cc, dd = float(a), float(b), float(c), float(d)
    or_val = (aa * dd) / (bb * cc)
    se_log = np.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    ci_low = float(np.exp(np.log(or_val) - 1.96 * se_log))
    ci_high = float(np.exp(np.log(or_val) + 1.96 * se_log))
    return float(or_val), (ci_low, ci_high)


def _prepare_golub_log2(X_golub: pd.DataFrame) -> pd.DataFrame:
    """Applies log2(x+1) transformation to linear Golub intensity values."""
    arr = np.log2(np.maximum(X_golub.to_numpy(dtype=float), 0.0) + 1.0)
    return pd.DataFrame(arr, index=X_golub.index, columns=X_golub.columns)


def compute_mile_eda_summary(
    df_mile_genes: pd.DataFrame,
    df_meta_full: pd.DataFrame,
    df_golub_harm: pd.DataFrame,
    df_gse_harm: pd.DataFrame,
    df_mile_harm: pd.DataFrame,
    seed: int = GLOBAL_SEED,
) -> Dict[str, Any]:
    """
    Computes exact quantitative EDA diagnostics for MILE (GSE13159) and 3-cohort concordance.
    """
    X_mile, y_mile = get_feature_and_label_matrices(df_mile_genes)
    vals = X_mile.to_numpy(dtype=float).ravel()

    # 1. Distribution stats
    dist_stats = {
        "n_samples_acute": int(len(df_mile_genes)),
        "n_genes": int(X_mile.shape[1]),
        "n_nan": int(np.isnan(vals).sum()),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "median": float(np.median(vals)),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "skewness": float(stats.skew(vals)),
    }

    # 2. Class & Stage counts from full metadata
    total_samples = int(len(df_meta_full))
    disease_counts = {str(k): int(v) for k, v in df_meta_full["disease"].value_counts().items()}
    subtype_counts = {str(k): int(v) for k, v in df_meta_full["subtype"].value_counts().items()}

    acute_meta = df_meta_full[df_meta_full["label"].isin([0, 1])]
    stage_ct = (
        pd.crosstab(acute_meta["subtype"], acute_meta["stage"])
        if "stage" in acute_meta.columns
        else pd.DataFrame()
    )
    stage_breakdown = {
        str(st): {str(col): int(stage_ct.loc[st, col]) for col in stage_ct.columns}
        for st in stage_ct.index
    }

    # 3. Tissue confounding on acute ALL vs. AML (Fisher exact test)
    ct_tissue = pd.crosstab(df_meta_full["subtype"], df_meta_full["tissue"])
    for col in ("Bone marrow", "Peripheral blood"):
        if col not in ct_tissue.columns:
            ct_tissue[col] = 0

    tissue_breakdown = {
        str(st): {str(col): int(ct_tissue.loc[st, col]) for col in ct_tissue.columns}
        for st in ct_tissue.index
    }

    all_bm = int(ct_tissue.loc["ALL", "Bone marrow"]) if "ALL" in ct_tissue.index else 0
    all_pb = int(ct_tissue.loc["ALL", "Peripheral blood"]) if "ALL" in ct_tissue.index else 0
    aml_bm = int(ct_tissue.loc["AML", "Bone marrow"]) if "AML" in ct_tissue.index else 0
    aml_pb = int(ct_tissue.loc["AML", "Peripheral blood"]) if "AML" in ct_tissue.index else 0
    fisher_res = stats.fisher_exact([[all_bm, all_pb], [aml_bm, aml_pb]])
    or_val, or_ci = _woolf_odds_ratio_ci(all_bm, all_pb, aml_bm, aml_pb)

    tissue_stats = {
        "contingency_acute_ALL_vs_AML": {
            "ALL": {"Bone marrow": all_bm, "Peripheral blood": all_pb},
            "AML": {"Bone marrow": aml_bm, "Peripheral blood": aml_pb},
        },
        "odds_ratio_pb_in_aml_vs_all": float(fisher_res.statistic) if not np.isnan(fisher_res.statistic) else or_val,
        "woolf_95_ci": [or_ci[0], or_ci[1]],
        "fisher_p_value": float(fisher_res.pvalue),
        "all_classes_tissue_breakdown": tissue_breakdown,
    }

    # 4. Unsupervised PCA & UMAP separability on MILE
    X_mile_s = StandardScaler().fit_transform(X_mile.to_numpy(dtype=float))
    n_comp = min(15, X_mile_s.shape[0], X_mile_s.shape[1])
    pca = PCA(n_components=n_comp, random_state=seed)
    X_pca = pca.fit_transform(X_mile_s)
    sil_pca_2d = (
        float(silhouette_score(X_pca[:, :2], y_mile.values))
        if len(np.unique(y_mile.values)) > 1 and n_comp >= 2
        else 0.0
    )

    sil_umap_2d = None
    try:
        import umap

        n_neighbors = min(15, len(X_mile_s) - 1)
        if n_neighbors >= 2 and len(np.unique(y_mile.values)) > 1:
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=n_neighbors,
                metric="cosine",
                random_state=seed,
            )
            X_umap = reducer.fit_transform(X_mile_s)
            sil_umap_2d = float(silhouette_score(X_umap, y_mile.values))
    except Exception:
        sil_umap_2d = None

    manifold_stats = {
        "pca_pc1_var_pct": float(pca.explained_variance_ratio_[0] * 100.0) if n_comp >= 1 else 0.0,
        "pca_pc2_var_pct": float(pca.explained_variance_ratio_[1] * 100.0) if n_comp >= 2 else 0.0,
        "pca_cumvar_15_pct": float(np.sum(pca.explained_variance_ratio_[:15]) * 100.0),
        "pca_2d_silhouette": sil_pca_2d,
        "umap_2d_silhouette": sil_umap_2d,
    }

    # 5. DGE & Canonical Biomarkers on harmonized space + 3-way Spearman concordance
    X_g_raw, y_g = get_feature_and_label_matrices(df_golub_harm)
    X_g_log = _prepare_golub_log2(X_g_raw)
    X_s, y_s = get_feature_and_label_matrices(df_gse_harm)
    X_m, y_m = get_feature_and_label_matrices(df_mile_harm)

    dge_g = compute_differential_expression(X_g_log, y_g).set_index("gene")
    dge_s = compute_differential_expression(X_s, y_s).set_index("gene")
    dge_m = compute_differential_expression(X_m, y_m).set_index("gene")

    biomarker_stats = {}
    all_mask_m = (y_m == 0).values
    aml_mask_m = (y_m == 1).values
    for gene in sorted(CANONICAL_BIOMARKERS):
        if gene not in X_m.columns:
            continue
        v_all = X_m.loc[all_mask_m, gene].to_numpy(dtype=float)
        v_aml = X_m.loc[aml_mask_m, gene].to_numpy(dtype=float)
        pooled_sd = np.sqrt(((len(v_aml) - 1) * np.var(v_aml, ddof=1) + (len(v_all) - 1) * np.var(v_all, ddof=1)) / max(1, len(v_aml) + len(v_all) - 2))
        cohens_d = float((np.mean(v_aml) - np.mean(v_all)) / pooled_sd) if pooled_sd > 0 else 0.0
        biomarker_stats[gene] = {
            "mean_ALL_dqn3": float(np.mean(v_all)),
            "mean_AML_dqn3": float(np.mean(v_aml)),
            "diff_AML_minus_ALL": float(np.mean(v_aml) - np.mean(v_all)),
            "cohens_d": cohens_d,
            "t_stat": float(dge_m.loc[gene, "t_stat"]),
            "p_welch": float(dge_m.loc[gene, "p_welch"]),
            "fdr_welch": float(dge_m.loc[gene, "fdr_welch"]),
            "fdr_mwu": float(dge_m.loc[gene, "fdr_mwu"]),
            "rank_by_p_welch": int(dge_m.index.get_loc(gene)) + 1,
        }

    def _pair_concordance(dge_a: pd.DataFrame, dge_b: pd.DataFrame) -> Dict[str, Any]:
        common = dge_a.index.intersection(dge_b.index)
        t_a = dge_a.loc[common, "t_stat"].to_numpy(dtype=float)
        t_b = dge_b.loc[common, "t_stat"].to_numpy(dtype=float)
        rho_signed, p_signed = stats.spearmanr(t_a, t_b)
        rho_abs, p_abs = stats.spearmanr(np.abs(t_a), np.abs(t_b))

        top50_a = set(dge_a.sort_values("p_welch").head(50).index)
        top50_b = set(dge_b.sort_values("p_welch").head(50).index)
        overlap = sorted(top50_a & top50_b)
        hyper_p = float(stats.hypergeom.sf(len(overlap) - 1, len(common), 50, 50)) if len(common) >= 50 else 1.0
        return {
            "n_shared_genes": int(len(common)),
            "signed_spearman_rho": float(rho_signed),
            "signed_spearman_p": float(p_signed),
            "unsigned_spearman_rho": float(rho_abs),
            "unsigned_spearman_p": float(p_abs),
            "top50_overlap_count": int(len(overlap)),
            "top50_overlap_genes": overlap,
            "top50_hypergeom_p": hyper_p,
        }

    concordance = {
        "golub_vs_mile": _pair_concordance(dge_g, dge_m),
        "gse51082_vs_mile": _pair_concordance(dge_s, dge_m),
        "golub_vs_gse51082": _pair_concordance(dge_g, dge_s),
    }

    return {
        "total_samples": total_samples,
        "subtype_counts_full": subtype_counts,
        "disease_counts_full": disease_counts,
        "acute_stage_breakdown": stage_breakdown,
        "distribution_dqn3": dist_stats,
        "tissue_confounding": tissue_stats,
        "manifold_separability": manifold_stats,
        "canonical_biomarkers_mile": biomarker_stats,
        "cross_platform_concordance": concordance,
    }


def plot_mile_eda(
    df_mile_genes: pd.DataFrame,
    df_meta_full: pd.DataFrame,
    df_golub_harm: pd.DataFrame,
    df_gse_harm: pd.DataFrame,
    df_mile_harm: pd.DataFrame,
    style_cfg: Optional[Dict[str, Any]] = None,
    sample_size: int = 100000,
    seed: int = GLOBAL_SEED,
) -> plt.Figure:
    """
    Renders 2x2 publication-grade Figure 6 for MILE EDA and 3-cohort alignment:
      (a) MILE DQN3 normalized expression distribution
      (b) MILE acute subtype 2D PCA (ALL vs. AML)
      (c) MILE tissue confounding diagnostic (BM vs. PB with Fisher test)
      (d) 3-cohort cross-platform PCA (Golub + GSE51082 + MILE)
    """
    if style_cfg is None:
        style_cfg = apply_style("grayscale")

    palette = style_cfg["palette"]
    color_all = palette.get(0, "#333333")
    color_aml = palette.get(1, "#999999")

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.8))
    rng = np.random.RandomState(seed)

    # --- Panel (a): MILE DQN3 Expression Distribution ---
    ax_a = axes[0, 0]
    X_mile, y_mile = get_feature_and_label_matrices(df_mile_genes)
    vals = X_mile.to_numpy(dtype=float).ravel()
    med_v = float(np.median(vals))
    skew_v = float(stats.skew(vals))
    std_v = float(np.std(vals))
    n_draw = min(sample_size, len(vals))
    sample_vals = rng.choice(vals, size=n_draw, replace=False)

    sns.histplot(
        sample_vals,
        bins=45,
        kde=True,
        ax=ax_a,
        color="#444444",
        edgecolor="#222222",
        stat="density",
        alpha=0.35,
    )
    ax_a.axvline(med_v, color="black", linestyle="--", linewidth=1.0, label=f"Median: {med_v:.3f}")
    ax_a.set_title(
        f"(a) MILE (GSE13159) - DQN3 Normalized Intensity\n"
        f"(Skew: {skew_v:.2f}, Median: {med_v:.3f}, Std: {std_v:.3f})",
        fontweight="bold",
        fontsize=8.2,
    )
    ax_a.set_xlabel("DQN3 Beta-Quantile Normalized Signal", fontsize=7.8)
    ax_a.set_ylabel("Density", fontsize=7.8)
    ax_a.set_xlim(0.0, 1.0)
    ax_a.legend(loc="upper right", frameon=False, fontsize=7.0)

    # --- Panel (b): MILE Acute Subtype 2D PCA ---
    ax_b = axes[0, 1]
    X_mile_s = StandardScaler().fit_transform(X_mile.to_numpy(dtype=float))
    n_comp_b = min(2, X_mile_s.shape[0], X_mile_s.shape[1])
    pca_b = PCA(n_components=n_comp_b, random_state=seed)
    X_pca_b = pca_b.fit_transform(X_mile_s)
    pc1_b = pca_b.explained_variance_ratio_[0] * 100.0
    pc2_b = pca_b.explained_variance_ratio_[1] * 100.0 if n_comp_b >= 2 else 0.0
    sil_b = (
        float(silhouette_score(X_pca_b[:, :2], y_mile.values))
        if len(np.unique(y_mile.values)) > 1 and n_comp_b >= 2
        else 0.0
    )

    mask_all = (y_mile.values == 0)
    mask_aml = (y_mile.values == 1)
    ax_b.scatter(
        X_pca_b[mask_all, 0],
        X_pca_b[mask_all, 1] if n_comp_b >= 2 else np.zeros(mask_all.sum()),
        c=color_all,
        marker="o",
        s=14,
        alpha=0.55,
        edgecolor="black",
        linewidth=0.25,
        label=f"ALL (n={mask_all.sum()})",
    )
    ax_b.scatter(
        X_pca_b[mask_aml, 0],
        X_pca_b[mask_aml, 1] if n_comp_b >= 2 else np.zeros(mask_aml.sum()),
        c=color_aml,
        marker="s",
        s=14,
        alpha=0.60,
        edgecolor="black",
        linewidth=0.25,
        label=f"AML (n={mask_aml.sum()})",
    )
    ax_b.set_title(
        f"(b) MILE Acute Subtype 2D PCA (n={len(df_mile_genes):,}, s={sil_b:.2f})",
        fontweight="bold",
        fontsize=8.2,
        pad=22,
    )
    ax_b.set_xlabel(f"PC1 ({pc1_b:.1f}%)", fontsize=7.8)
    ax_b.set_ylabel(f"PC2 ({pc2_b:.1f}%)", fontsize=7.8)
    ax_b.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.0,
    )

    # --- Panel (c): MILE Tissue Confounding Diagnostic ---
    ax_c = axes[1, 0]
    ct = pd.crosstab(df_meta_full["subtype"], df_meta_full["tissue"])
    for t_col in ("Bone marrow", "Peripheral blood"):
        if t_col not in ct.columns:
            ct[t_col] = 0

    preferred = ["AML", "ALL", "CML", "MDS", "CLL", "Non-leukemia"]
    order = [s for s in preferred if s in ct.index] + [s for s in ct.index if s not in preferred]

    groups = []
    for st in order:
        bm = int(ct.loc[st, "Bone marrow"])
        pb = int(ct.loc[st, "Peripheral blood"])
        tot = bm + pb
        mark = "*" if st not in ("ALL", "AML") else ""
        disp = "Non-leuk." if st == "Non-leukemia" else st
        groups.append((f"{disp} (n={tot}){mark}", bm, pb))

    if "ALL" in ct.index and "AML" in ct.index:
        fisher_res = stats.fisher_exact(
            [
                [int(ct.loc["ALL", "Bone marrow"]), int(ct.loc["ALL", "Peripheral blood"])],
                [int(ct.loc["AML", "Bone marrow"]), int(ct.loc["AML", "Peripheral blood"])],
            ]
        )
    else:
        fisher_res = stats.SignificanceResult(statistic=1.0, pvalue=1.0)

    y_pos = np.arange(len(groups))
    bm_pcts = [(bm / (bm + pb)) * 100.0 if (bm + pb) > 0 else 0.0 for _, bm, pb in groups]
    pb_pcts = [(pb / (bm + pb)) * 100.0 if (bm + pb) > 0 else 0.0 for _, bm, pb in groups]

    ax_c.barh(y_pos, bm_pcts, color="#2b2b2b", edgecolor="black", linewidth=0.5, height=0.55, label="Bone Marrow (BM)")
    ax_c.barh(y_pos, pb_pcts, left=bm_pcts, color="#9a9a9a", edgecolor="black", linewidth=0.5, height=0.55, label="Peripheral Blood (PB)")
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([g[0] for g in groups], fontsize=7.2)
    ax_c.set_xlabel("Tissue Proportion (%)", fontsize=7.8)
    ax_c.set_xlim(0, 100)
    ax_c.set_title(
        f"(c) MILE Tissue Source Diagnostic (n={len(df_meta_full):,})\n"
        f"(ALL vs. AML: Fisher OR={fisher_res.statistic:.2f}, p={fisher_res.pvalue:.3f})",
        fontweight="bold",
        fontsize=8.0,
        pad=20,
    )
    ax_c.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=6.8,
    )

    # --- Panel (d): 3-Cohort Cross-Platform Harmonization PCA ---
    ax_d = axes[1, 1]
    X_g_raw, y_g = get_feature_and_label_matrices(df_golub_harm)
    X_s_raw, y_s = get_feature_and_label_matrices(df_gse_harm)
    X_m_raw, y_m = get_feature_and_label_matrices(df_mile_harm)

    X_g_s = StandardScaler().fit_transform(_prepare_golub_log2(X_g_raw).to_numpy(dtype=float))
    X_s_s = StandardScaler().fit_transform(X_s_raw.to_numpy(dtype=float))
    X_m_s = StandardScaler().fit_transform(X_m_raw.to_numpy(dtype=float))

    X_comb = np.vstack([X_g_s, X_s_s, X_m_s])
    n_comp_d = min(2, X_comb.shape[0], X_comb.shape[1])
    pca_d = PCA(n_components=n_comp_d, random_state=seed)
    X_pca_d = pca_d.fit_transform(X_comb)
    pc1_d = pca_d.explained_variance_ratio_[0] * 100.0
    pc2_d = pca_d.explained_variance_ratio_[1] * 100.0 if n_comp_d >= 2 else 0.0

    n_g = len(df_golub_harm)
    n_s = len(df_gse_harm)
    c_g = X_pca_d[:n_g]
    c_s = X_pca_d[n_g : n_g + n_s]
    c_m = X_pca_d[n_g + n_s :]

    # Plot MILE first as dense background points, then smaller cohorts on top
    for label_val, name_str, col_val in [(0, "ALL", color_all), (1, "AML", color_aml)]:
        m_m = (y_m.values == label_val)
        ax_d.scatter(
            c_m[m_m, 0],
            c_m[m_m, 1] if n_comp_d >= 2 else np.zeros(m_m.sum()),
            c=col_val,
            marker="^",
            s=11,
            alpha=0.35,
            edgecolor="black",
            linewidth=0.2,
            label=f"MILE {name_str} (n={m_m.sum()})",
        )
    for label_val, name_str, col_val in [(0, "ALL", color_all), (1, "AML", color_aml)]:
        m_s = (y_s.values == label_val)
        ax_d.scatter(
            c_s[m_s, 0],
            c_s[m_s, 1] if n_comp_d >= 2 else np.zeros(m_s.sum()),
            c=col_val,
            marker="D",
            s=22,
            alpha=0.80,
            edgecolor="black",
            linewidth=0.45,
            label=f"GSE51082 {name_str} (n={m_s.sum()})",
        )
    for label_val, name_str, col_val in [(0, "ALL", color_all), (1, "AML", color_aml)]:
        m_g = (y_g.values == label_val)
        ax_d.scatter(
            c_g[m_g, 0],
            c_g[m_g, 1] if n_comp_d >= 2 else np.zeros(m_g.sum()),
            c=col_val,
            marker="o",
            s=24,
            alpha=0.90,
            edgecolor="black",
            linewidth=0.5,
            label=f"Golub {name_str} (n={m_g.sum()})",
        )

    ax_d.set_title(
        f"(d) 3-Cohort Cross-Platform PCA ({X_g_raw.shape[1]:,} Shared Genes)",
        fontweight="bold",
        fontsize=8.2,
        pad=32,
    )
    ax_d.set_xlabel(f"PC1 ({pc1_d:.1f}%)", fontsize=7.8)
    ax_d.set_ylabel(f"PC2 ({pc2_d:.1f}%)", fontsize=7.8)
    ax_d.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=6.0,
    )

    fig.tight_layout(h_pad=2.2, w_pad=1.8)
    return fig


def generate_figure_6(
    style_cfg: Optional[Dict[str, Any]] = None,
    dpi: int = 300,
    save_pdf: bool = True,
    out_dir: Path = FIGURES_DIR,
    tables_dir: Path = TABLES_DIR,
) -> Tuple[Path, Path]:
    """Loads MILE & harmonized datasets, computes summary JSON, and renders Figure 6."""
    if style_cfg is None:
        style_cfg = apply_style("grayscale")

    df_mile_genes = load_dataset("mile", level="genes")
    df_meta_full = load_dataset("mile", level="probes", split="metadata")
    df_golub_harm = load_dataset("golub", level="harmonized")
    df_gse_harm = load_dataset("gse51082", level="harmonized")
    df_mile_harm = load_dataset("mile", level="harmonized")

    summary = compute_mile_eda_summary(
        df_mile_genes=df_mile_genes,
        df_meta_full=df_meta_full,
        df_golub_harm=df_golub_harm,
        df_gse_harm=df_gse_harm,
        df_mile_harm=df_mile_harm,
    )

    tables_dir.mkdir(parents=True, exist_ok=True)
    summary_path = tables_dir / "mile_eda_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"    [+] Saved MILE EDA summary -> {summary_path}")

    fig = plot_mile_eda(
        df_mile_genes=df_mile_genes,
        df_meta_full=df_meta_full,
        df_golub_harm=df_golub_harm,
        df_gse_harm=df_gse_harm,
        df_mile_harm=df_mile_harm,
        style_cfg=style_cfg,
    )
    png_path, _ = save_figure(
        fig,
        name="fig6_mile_eda_and_3cohort_alignment",
        out_dir=out_dir,
        dpi=dpi,
        save_pdf=save_pdf,
        close=True,
    )
    print(f"    [+] Saved Figure 6 -> {png_path}")
    return png_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate MILE (GSE13159) EDA figure and quantitative summary JSON."
    )
    parser.add_argument(
        "--style",
        choices=["grayscale", "academic", "vibrant"],
        default="grayscale",
        help="Visual style preset (default: 'grayscale').",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Raster DPI (default: 300).")
    parser.add_argument("--no-pdf", action="store_true", help="Disable vector PDF export.")
    args = parser.parse_args()

    style_cfg = apply_style(args.style)
    generate_figure_6(style_cfg=style_cfg, dpi=args.dpi, save_pdf=not args.no_pdf)
    print("\n[OK] MILE EDA pipeline finished successfully.")


if __name__ == "__main__":
    main()
