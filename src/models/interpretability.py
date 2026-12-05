"""
Model interpretability, SHAP & Permutation Feature Importance, cross-fold
selection stability (Jaccard index), and canonical biomarker recovery.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import shap
from sklearn.cluster import KMeans
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.features.collapser import ProbeCollapser
from src.models.classifiers import build_classifier
from src.models.nested_cv import separate_features_and_labels
from src.models.transformers import (
    DeterministicMISelector,
    Log2Transform,
    OptionalStandardScaler,
    RandomGeneSelector,
    SafeANOVAFeatureSelector,
)
from src.visualization.dge import CANONICAL_BIOMARKERS


def compute_jaccard_stability(fold_gene_lists: List[List[str]]) -> Dict[str, Any]:
    """
    Computes mean and std pairwise Jaccard index across all fold pairs,
    plus per-gene selection frequency across folds.
    """
    n_folds = len(fold_gene_lists)
    if n_folds < 2:
        return {"mean_jaccard": 1.0, "std_jaccard": 0.0, "gene_frequencies": {}}

    sets = [set(g) for g in fold_gene_lists]
    jaccards: List[float] = []
    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            union = len(sets[i] | sets[j])
            inter = len(sets[i] & sets[j])
            jaccards.append(float(inter / union) if union > 0 else 1.0)

    freq = Counter(g for s in sets for g in s)
    gene_freq = {g: int(cnt) for g, cnt in freq.most_common()}

    return {
        "n_folds": n_folds,
        "mean_jaccard": float(np.mean(jaccards)),
        "std_jaccard": float(np.std(jaccards, ddof=1)) if len(jaccards) > 1 else 0.0,
        "gene_frequencies": gene_freq,
    }


def compute_biomarker_recovery(
    fold_gene_lists: List[List[str]],
    biomarkers: Sequence[str] = tuple(sorted(CANONICAL_BIOMARKERS)),
) -> Dict[str, Any]:
    """
    Quantifies how reliably each canonical ALL/AML biomarker is recovered across outer folds.
    """
    n_folds = max(1, len(fold_gene_lists))
    bm_list = list(biomarkers)
    per_marker = {}
    counts_per_fold = []

    for genes in fold_gene_lists:
        gset = set(genes)
        counts_per_fold.append(sum(1 for bm in bm_list if bm in gset))

    for bm in bm_list:
        hits = sum(1 for genes in fold_gene_lists if bm in set(genes))
        per_marker[bm] = {
            "fold_hits": int(hits),
            "recovery_rate": float(hits / n_folds),
        }

    return {
        "n_folds": len(fold_gene_lists),
        "mean_biomarkers_per_fold": float(np.mean(counts_per_fold)) if counts_per_fold else 0.0,
        "std_biomarkers_per_fold": float(np.std(counts_per_fold, ddof=1)) if len(counts_per_fold) > 1 else 0.0,
        "per_biomarker": per_marker,
    }


def _extract_positive_shap(shap_vals: Any, n_samples: int, n_features: int) -> np.ndarray:
    """Normalizes SHAP output shapes across LinearExplainer, TreeExplainer, and KernelExplainer."""
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0], dtype=float)
    else:
        arr = np.asarray(shap_vals, dtype=float)

    if arr.ndim == 3:
        # shape (n_samples, n_features, 2) -> positive class index 1
        arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    if arr.shape != (n_samples, n_features):
        arr = arr.reshape(n_samples, n_features)
    return arr


def compute_outer_fold_interpretability(
    df_probes: pd.DataFrame,
    outer_splits: List[Dict[str, Any]],
    exp_result: Dict[str, Any],
    mapping_df: Optional[pd.DataFrame],
    target_genes: Optional[Sequence[str]],
    is_linear: bool = True,
    n_perm_repeats: int = 20,
    max_shap_k: int = 500,
) -> Dict[str, Any]:
    """
    Computes SHAP values, Permutation Feature Importance, Jaccard stability,
    and canonical biomarker recovery strictly on outer test folds for a completed
    nested CV experiment.
    """
    cfg = exp_result["config"]
    model_name = cfg["model"]
    selector_name = cfg["selector"]
    folds = exp_result["folds"]

    X_full, y_series = separate_features_and_labels(df_probes)
    y_full = y_series.to_numpy(dtype=int)

    fold_gene_lists: List[List[str]] = []
    shap_scores: Dict[str, List[float]] = {}
    perm_scores: Dict[str, List[float]] = {}

    for sp, fold_res in zip(outer_splits, folds):
        tr_idx = np.asarray(sp["train_idx"], dtype=int)
        te_idx = np.asarray(sp["test_idx"], dtype=int)
        X_tr = X_full.iloc[tr_idx]
        y_tr = y_full[tr_idx]
        X_te = X_full.iloc[te_idx]
        y_te = y_full[te_idx]
        seed = int(sp["seed"]) * 1000 + int(sp["fold"])

        if selector_name == "random":
            # Use draw 0 on outer fold for random subset interpretability baseline
            fold_genes = list(fold_res.get("selected_genes_draw0", []))
            fold_gene_lists.append(fold_genes)
            k_sel = len(fold_genes)
            best_params = {}
        else:
            fold_genes = list(fold_res["selected_genes"])
            fold_gene_lists.append(fold_genes)
            k_sel = int(fold_res["selected_k"])
            best_params = dict(fold_res["best_params"])

        if selector_name == "random":
            # Random baseline only needs stability & biomarker recovery; skip heavy SHAP across 500 random draws
            continue

        pre_steps = []
        if mapping_df is not None:
            pre_steps.append(
                (
                    "collapse",
                    ProbeCollapser(
                        mapping_df=mapping_df,
                        strategy=cfg.get("collapse_strategy", "max_variance"),
                        target_genes=target_genes,
                    ),
                )
            )
        pre_steps.append(("log2", Log2Transform(apply=is_linear)))
        pre_steps.append(("scaler", OptionalStandardScaler(enabled=cfg.get("use_scaling", True))))

        if selector_name in ("anova", "all_features"):
            sel = SafeANOVAFeatureSelector(k=k_sel)
        elif selector_name == "mi":
            sel = DeterministicMISelector(k=k_sel, random_state=seed)
        else:
            sel = RandomGeneSelector(k=k_sel, random_state=seed)
        pre_steps.append(("selector", sel))

        pre_pipe = Pipeline(pre_steps)
        X_tr_sel = pre_pipe.fit_transform(X_tr, y_tr)
        X_te_sel = pre_pipe.transform(X_te)
        sel_names = list(X_tr_sel.columns)

        X_tr_np = X_tr_sel.to_numpy(dtype=float)
        X_te_np = X_te_sel.to_numpy(dtype=float)

        clf = build_classifier(
            model_name=model_name,
            params=best_params,
            seed=seed,
            class_weight=cfg.get("class_weight", "balanced"),
        )
        clf.fit(X_tr_np, y_tr)

        # 1. Permutation Feature Importance on outer test fold
        perm_res = permutation_importance(
            clf,
            X_te_np,
            y_te,
            scoring="roc_auc",
            n_repeats=n_perm_repeats,
            random_state=seed,
            n_jobs=1,
        )
        for g, imp in zip(sel_names, perm_res.importances_mean):
            perm_scores.setdefault(g, []).append(float(imp))

        # 2. SHAP values on outer test fold (skip slow KernelExplainer if k > max_shap_k)
        if k_sel <= max_shap_k:
            if model_name == "logreg":
                explainer = shap.LinearExplainer(clf, X_tr_np)
                sv = _extract_positive_shap(explainer.shap_values(X_te_np), len(X_te_np), len(sel_names))
            elif model_name == "rf":
                explainer = shap.TreeExplainer(clf)
                sv = _extract_positive_shap(explainer.shap_values(X_te_np), len(X_te_np), len(sel_names))
            elif model_name == "svm":
                n_bg = min(10, len(X_tr_np))
                if n_bg < len(X_tr_np):
                    bg = KMeans(n_clusters=n_bg, n_init=5, random_state=seed).fit(X_tr_np).cluster_centers_
                else:
                    bg = X_tr_np
                explainer = shap.KernelExplainer(lambda x: clf.predict_proba(x)[:, 1], bg)
                sv = _extract_positive_shap(
                    explainer.shap_values(X_te_np, nsamples=min(100, 2 * len(sel_names) + 20), silent=True),
                    len(X_te_np),
                    len(sel_names),
                )
            else:
                sv = None

            if sv is not None:
                mean_abs_sv = np.mean(np.abs(sv), axis=0)
                for g, s_val in zip(sel_names, mean_abs_sv):
                    shap_scores.setdefault(g, []).append(float(s_val))

    stability = compute_jaccard_stability(fold_gene_lists)
    biomarker_rec = compute_biomarker_recovery(fold_gene_lists)

    # Aggregate top genes across folds
    n_folds = len(folds)
    gene_freq = stability["gene_frequencies"]
    ranked_genes = []
    for gene, count in gene_freq.items():
        # Include zeros for folds where the gene wasn't selected when computing global mean
        sh_vals = shap_scores.get(gene, [])
        pm_vals = perm_scores.get(gene, [])
        ranked_genes.append(
            {
                "gene": gene,
                "is_canonical_biomarker": gene in CANONICAL_BIOMARKERS,
                "selection_count": int(count),
                "selection_freq": float(count / n_folds),
                "mean_abs_shap_when_selected": float(np.mean(sh_vals)) if sh_vals else 0.0,
                "mean_abs_shap_global": float(np.sum(sh_vals) / n_folds) if sh_vals else 0.0,
                "mean_perm_imp_when_selected": float(np.mean(pm_vals)) if pm_vals else 0.0,
                "mean_perm_imp_global": float(np.sum(pm_vals) / n_folds) if pm_vals else 0.0,
            }
        )

    ranked_genes.sort(
        key=lambda r: (r["mean_abs_shap_global"], r["mean_perm_imp_global"], r["selection_freq"]),
        reverse=True,
    )

    return {
        "exp_id": exp_result["exp_id"],
        "model": model_name,
        "selector": selector_name,
        "k_spec": cfg["k_spec"],
        "jaccard_stability": stability,
        "biomarker_recovery": biomarker_rec,
        "top_genes": ranked_genes[:50],
    }
