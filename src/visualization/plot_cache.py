"""
Compact plot-data cache & unified summary/runtime table builder (Phase 5).

Reads cached per-fold experiment JSONs from ``outputs/experiments/`` and Phase 2-4
CSV/JSON tables from ``outputs/tables/`` to produce compact, git-tracked artifacts:
  - ``outputs/tables/plot_data_cache.json`` (< 5 MB)
  - ``outputs/tables/unified_benchmark_summary.{csv,md}``
  - ``outputs/tables/runtime_cost_comparison.{csv,md}``

Once generated, all Phase 5 publication figures (``fig7``-``fig15``) and unified tables
regenerate deterministically without requiring the multi-GB raw experiment cache.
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

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from src.config import EXPERIMENTS_DIR, TABLES_DIR

ALL_MODELS: Tuple[str, ...] = (
    "logreg",
    "svm",
    "rf",
    "mlp",
    "ft_transformer",
    "tabpfn_v2",
    "tabpfn_v35",
)
CLASSICAL_MODELS: Tuple[str, ...] = ("logreg", "svm", "rf")
DEEP_MODELS: Tuple[str, ...] = ("mlp", "ft_transformer", "tabpfn_v2", "tabpfn_v35")
COHORTS: Tuple[str, ...] = ("golub", "gse51082", "mile")
CANONICAL_BIOMARKERS: Tuple[str, ...] = ("CD19", "CD33", "CST3", "FAH", "LYZ", "MME", "MPO")

HARDWARE_LABELS: Dict[str, str] = {
    "logreg": "CPU (Intel/AMD, saga)",
    "svm": "CPU (libsvm / liblinear)",
    "rf": "CPU (multi-core)",
    "mlp": "NVIDIA RTX 3050 Ti (4 GB CUDA)",
    "ft_transformer": "NVIDIA RTX 3050 Ti (4 GB CUDA, bf16)",
    "tabpfn_v2": "NVIDIA RTX 3050 Ti (4 GB CUDA)",
    "tabpfn_v35": "RTX 3050 Ti CUDA (CPU fallback MILE k>=400)",
}

DISPLAY_NAMES: Dict[str, str] = {
    "logreg": "LogReg (ElasticNet)",
    "svm": "SVM (Linear/RBF)",
    "rf": "Random Forest",
    "mlp": "Regularized MLP (B1)",
    "ft_transformer": "FT-Transformer (B2)",
    "tabpfn_v2": "TabPFN v2 (B2)",
    "tabpfn_v35": "TabPFN-3.5 (B2)",
    "mlp_finetuned": "MLP (MILE->Golub FT)",
}


def _round_list(vals: Sequence[float], digits: int = 5) -> List[float]:
    return [round(float(v), digits) for v in vals]


def _load_summary_df(cohort: str, tables_dir: Path) -> pd.DataFrame:
    """Combines Phase 2/3 classical and Phase 4 deep/foundation summary tables."""
    c_path = tables_dir / f"{cohort}_nested_cv_summary.csv"
    p_path = tables_dir / f"phase4_{cohort}_summary.csv"
    frames: List[pd.DataFrame] = []
    if c_path.exists():
        frames.append(pd.read_csv(c_path))
    if p_path.exists():
        frames.append(pd.read_csv(p_path))
    if not frames:
        raise FileNotFoundError(f"No summary CSVs found for cohort '{cohort}' in {tables_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["k_spec"] = df["k_spec"].astype(str)
    return df


def _select_best_auto_rows(df: pd.DataFrame) -> Dict[str, pd.Series]:
    """Selects the top supervised (anova/mi) Auto-k row per model."""
    sub = df[(df["k_spec"] == "auto") & (df["selector"].isin(["anova", "mi"]))]
    best_df = (
        sub.sort_values(
            ["model", "balanced_accuracy_mean", "roc_auc_mean"],
            ascending=[True, False, False],
        )
        .groupby("model", as_index=False)
        .first()
    )
    return {str(row["model"]): row for _, row in best_df.iterrows()}


def _find_experiment_json(cohort: str, model: str, exp_id: str, exp_dir: Path) -> Path:
    """Resolves cached per-fold experiment JSON across classical and Phase 4 directories."""
    sub_dir = exp_dir / ("deep" if model in DEEP_MODELS else cohort)
    candidate = sub_dir / f"{exp_id}.json"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Expected experiment cache missing: {candidate}")


def _extract_cv_fold_scores(
    tables_dir: Path,
    exp_dir: Path,
) -> Dict[str, Dict[str, Any]]:
    """Extracts 25-fold BalAcc & ROC-AUC vectors for all 7 models across 3 cohorts."""
    out: Dict[str, Dict[str, Any]] = {}
    for cohort in COHORTS:
        df = _load_summary_df(cohort, tables_dir)
        best_rows = _select_best_auto_rows(df)
        cohort_dict: Dict[str, Any] = {}
        for model in ALL_MODELS:
            if model not in best_rows:
                continue
            row = best_rows[model]
            exp_path = _find_experiment_json(cohort, model, str(row["exp_id"]), exp_dir)
            payload = json.loads(exp_path.read_text(encoding="utf-8"))
            folds = payload.get("folds", [])
            bal_accs = _round_list([f["metrics"]["balanced_accuracy"] for f in folds])
            roc_aucs = _round_list([f["metrics"]["roc_auc"] for f in folds])
            cohort_dict[model] = {
                "exp_id": str(row["exp_id"]),
                "selector": str(row["selector"]),
                "k_spec": "auto",
                "n_folds": len(folds),
                "balanced_accuracy": bal_accs,
                "roc_auc": roc_aucs,
                "mean_bal_acc": round(float(row["balanced_accuracy_mean"]), 5),
                "std_bal_acc": round(float(row["balanced_accuracy_std"]), 5),
            }

        # Add MILE -> Golub fine-tuned MLP on Golub panel
        if cohort == "golub":
            ft_path = exp_dir / "deep_mlp_transfer" / "mlp_transfer__per_sample_rank__anova__k_auto__finetuned.json"
            if ft_path.exists():
                ft_payload = json.loads(ft_path.read_text(encoding="utf-8"))
                folds = ft_payload.get("folds", [])
                bal_accs = _round_list([f["metrics"]["balanced_accuracy"] for f in folds])
                roc_aucs = _round_list([f["metrics"]["roc_auc"] for f in folds])
                cohort_dict["mlp_finetuned"] = {
                    "exp_id": ft_payload.get("exp_id", "mlp_transfer__per_sample_rank__anova__k_auto__finetuned"),
                    "selector": "anova (MILE->Golub rank)",
                    "k_spec": "auto",
                    "n_folds": len(folds),
                    "balanced_accuracy": bal_accs,
                    "roc_auc": roc_aucs,
                    "mean_bal_acc": round(float(np.mean(bal_accs)), 5),
                    "std_bal_acc": round(float(np.std(bal_accs, ddof=1)), 5),
                }
        out[cohort] = cohort_dict
    return out


def _compute_mean_roc_pr(folds: List[Dict[str, Any]], n_grid: int = 201) -> Dict[str, Any]:
    """Interpolates 25 outer-fold ROC and PR curves onto a uniform 201-point grid."""
    grid = np.linspace(0.0, 1.0, n_grid)
    tprs: List[np.ndarray] = []
    precs: List[np.ndarray] = []
    roc_aucs: List[float] = []
    pr_aucs: List[float] = []

    for fold in folds:
        y_true = np.asarray(fold["y_true"], dtype=int)
        y_prob = np.asarray(fold["y_prob"], dtype=float)
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        interp_tpr = np.interp(grid, fpr, tpr)
        interp_tpr[0] = 0.0
        interp_tpr[-1] = 1.0
        tprs.append(interp_tpr)
        roc_aucs.append(float(auc(fpr, tpr)))

        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        # Recall from precision_recall_curve is descending from 1.0 to 0.0
        rev_rec = recall[::-1]
        rev_prec = precision[::-1]
        interp_prec = np.interp(grid, rev_rec, rev_prec)
        precs.append(interp_prec)
        pr_aucs.append(float(fold["metrics"].get("pr_auc", auc(rev_rec, rev_prec))))

    tpr_mat = np.vstack(tprs)
    prec_mat = np.vstack(precs)
    return {
        "grid": _round_list(grid, 4),
        "tpr_mean": _round_list(np.mean(tpr_mat, axis=0), 5),
        "tpr_std": _round_list(np.std(tpr_mat, axis=0, ddof=1), 5),
        "precision_mean": _round_list(np.mean(prec_mat, axis=0), 5),
        "precision_std": _round_list(np.std(prec_mat, axis=0, ddof=1), 5),
        "roc_auc_mean": round(float(np.mean(roc_aucs)), 5),
        "roc_auc_std": round(float(np.std(roc_aucs, ddof=1)), 5),
        "pr_auc_mean": round(float(np.mean(pr_aucs)), 5),
        "pr_auc_std": round(float(np.std(pr_aucs, ddof=1)), 5),
    }


def _extract_roc_pr_curves(
    tables_dir: Path,
    exp_dir: Path,
    cohorts: Sequence[str] = ("golub", "mile"),
) -> Dict[str, Dict[str, Any]]:
    """Builds mean ± SD ROC and PR curves on Golub and MILE for all 7 models."""
    out: Dict[str, Dict[str, Any]] = {}
    for cohort in cohorts:
        df = _load_summary_df(cohort, tables_dir)
        best_rows = _select_best_auto_rows(df)
        cohort_curves: Dict[str, Any] = {}
        for model in ALL_MODELS:
            if model not in best_rows:
                continue
            row = best_rows[model]
            exp_path = _find_experiment_json(cohort, model, str(row["exp_id"]), exp_dir)
            payload = json.loads(exp_path.read_text(encoding="utf-8"))
            curve_stats = _compute_mean_roc_pr(payload.get("folds", []))
            curve_stats["selector"] = str(row["selector"])
            curve_stats["exp_id"] = str(row["exp_id"])
            cohort_curves[model] = curve_stats
        out[cohort] = cohort_curves
    return out


def _extract_confusion_matrices(tables_dir: Path) -> Dict[str, Any]:
    """Extracts exact fixed-split (38/34) and 25-fold aggregated confusion matrices."""
    gf = pd.read_csv(tables_dir / "golub_fixed_split_38_34.csv")
    pf = pd.read_csv(tables_dir / "phase4_golub_fixed_split_38_34.csv")
    fixed_specs = [
        ("logreg", "mi", "50", gf),
        ("svm", "mi", "50", gf),
        ("rf", "anova", "50", gf),
        ("mlp", "mi", "50", pf),
        ("ft_transformer", "anova", "50", pf),
        ("tabpfn_v35", "anova", "50", pf),
    ]
    fixed_out: List[Dict[str, Any]] = []
    for model, sel, k_val, frame in fixed_specs:
        sub = frame[(frame["model"] == model) & (frame["selector"] == sel) & (frame["k_spec"].astype(str) == k_val)]
        row = sub.iloc[0]
        fixed_out.append(
            {
                "model": model,
                "display_name": DISPLAY_NAMES[model],
                "selector": sel,
                "k": int(row["selected_k"]),
                "tn": int(row["tn"]),
                "fp": int(row["fp"]),
                "fn": int(row["fn"]),
                "tp": int(row["tp"]),
                "balanced_accuracy": round(float(row["balanced_accuracy"]), 5),
                "roc_auc": round(float(row["roc_auc"]), 5),
            }
        )

    nested_out: Dict[str, List[Dict[str, Any]]] = {}
    for cohort in ("golub", "mile"):
        best_rows = _select_best_auto_rows(_load_summary_df(cohort, tables_dir))
        rows_list: List[Dict[str, Any]] = []
        for model in ("svm", "tabpfn_v35"):
            row = best_rows[model]
            rows_list.append(
                {
                    "model": model,
                    "display_name": DISPLAY_NAMES[model],
                    "selector": str(row["selector"]),
                    "tn": int(row["cm_tn"]),
                    "fp": int(row["cm_fp"]),
                    "fn": int(row["cm_fn"]),
                    "tp": int(row["cm_tp"]),
                    "balanced_accuracy_mean": round(float(row["balanced_accuracy_mean"]), 5),
                }
            )
        nested_out[cohort] = rows_list

    return {"golub_fixed_38_34": fixed_out, "nested_cv_agg": nested_out}


def _extract_hyperparam_trials(exp_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Extracts compact inner-CV Optuna trial records across all 25 Golub outer folds."""
    trials_out: Dict[str, List[Dict[str, Any]]] = {}
    for model in CLASSICAL_MODELS:
        exp_path = exp_dir / "golub" / f"golub__{model}__mi__k_auto.json"
        payload = json.loads(exp_path.read_text(encoding="utf-8"))
        records: List[Dict[str, Any]] = []
        for fold in payload.get("folds", []):
            fold_id = int(fold["fold_id"])
            for tr in fold.get("trials", []):
                params = tr.get("params", {})
                rec: Dict[str, Any] = {
                    "fold_id": fold_id,
                    "k": int(tr["k"]),
                    "mean_roc_auc": round(float(tr["mean_roc_auc"]), 5),
                }
                if model == "logreg":
                    rec["C"] = round(float(params["C"]), 6)
                    rec["l1_ratio"] = round(float(params["l1_ratio"]), 4)
                elif model == "svm":
                    rec["C"] = round(float(params["C"]), 6)
                    rec["kernel"] = str(params["kernel"])
                elif model == "rf":
                    md = params.get("max_depth")
                    rec["max_depth"] = -1 if md is None else int(md)
                    rec["n_estimators"] = int(params["n_estimators"])
                    mf = params.get("max_features")
                    rec["max_features"] = str(mf)
                records.append(rec)
        trials_out[model] = records
    return trials_out


def _extract_k_ablation(tables_dir: Path) -> Dict[str, Any]:
    """Consolidates k-sweep accuracy and stability across Golub and MILE."""
    k_order = ["3", "6", "15", "50", "100", "500", "5428", "auto"]
    out: Dict[str, Any] = {}
    for cohort in ("golub", "mile"):
        df = _load_summary_df(cohort, tables_dir)
        sub = df[df["k_spec"].isin(k_order)].copy()
        records: List[Dict[str, Any]] = []
        for _, row in sub.iterrows():
            records.append(
                {
                    "model": str(row["model"]),
                    "selector": str(row["selector"]),
                    "k_spec": str(row["k_spec"]),
                    "bal_acc_mean": round(float(row["balanced_accuracy_mean"]), 5),
                    "bal_acc_std": round(float(row["balanced_accuracy_std"]), 5),
                    "roc_auc_mean": round(float(row["roc_auc_mean"]), 5),
                    "fit_time_sec_mean": round(float(row["fit_time_sec_mean"]), 5),
                }
            )
        out[cohort] = records
    return out


def _extract_interpretability(tables_dir: Path) -> Dict[str, Any]:
    """Extracts top-15 consensus genes, Jaccard stability, and biomarker recovery."""
    golub_c = json.loads((tables_dir / "golub_interpretability_summary.json").read_text(encoding="utf-8"))
    mile_c = json.loads((tables_dir / "mile_interpretability_summary.json").read_text(encoding="utf-8"))
    phase4_i = json.loads((tables_dir / "phase4_interpretability_summary.json").read_text(encoding="utf-8"))

    stability_rows: List[Dict[str, Any]] = []
    for cohort_name, items in [("golub", golub_c), ("mile", mile_c)]:
        for item in items:
            if str(item["k_spec"]) != "50":
                continue
            stability_rows.append(
                {
                    "cohort": cohort_name,
                    "model": str(item["model"]),
                    "selector": str(item["selector"]),
                    "jaccard_mean": round(float(item["jaccard_stability"]["mean_jaccard"]), 5),
                    "jaccard_std": round(float(item["jaccard_stability"]["std_jaccard"]), 5),
                    "biomarkers_mean": round(float(item["biomarker_recovery"]["mean_biomarkers_per_fold"]), 4),
                    "biomarkers_std": round(float(item["biomarker_recovery"]["std_biomarkers_per_fold"]), 4),
                }
            )

    for item in phase4_i:
        stability_rows.append(
            {
                "cohort": str(item["cohort"]),
                "model": str(item["model"]),
                "selector": str(item["selector"]),
                "jaccard_mean": round(float(item["jaccard_mean"]), 5),
                "jaccard_std": round(float(item["jaccard_std"]), 5),
                "biomarkers_mean": round(float(item["mean_biomarkers_per_fold"]), 4),
                "biomarkers_std": 0.0,
            }
        )

    def _top_genes_consensus(classical_items: List[Dict[str, Any]], target_sel: str = "anova") -> List[Dict[str, Any]]:
        # Aggregate normalized SHAP / permutation scores across LogReg, SVM, RF at k=50
        gene_scores: Dict[str, List[float]] = {}
        gene_freqs: Dict[str, List[float]] = {}
        for item in classical_items:
            if str(item["k_spec"]) != "50" or str(item["selector"]) != target_sel:
                continue
            genes = item.get("top_genes", [])
            if not genes:
                continue
            max_shap = max((float(g.get("mean_abs_shap_global", 0.0)) for g in genes), default=1.0) or 1.0
            for g in genes:
                sym = str(g["gene"])
                norm_s = float(g.get("mean_abs_shap_global", 0.0)) / max_shap
                gene_scores.setdefault(sym, []).append(norm_s)
                gene_freqs.setdefault(sym, []).append(float(g.get("selection_freq", 0.0)))

        consensus: List[Dict[str, Any]] = []
        for sym, scores in gene_scores.items():
            consensus.append(
                {
                    "gene": sym,
                    "is_canonical": sym in CANONICAL_BIOMARKERS,
                    "consensus_score": round(float(np.mean(scores)), 5),
                    "mean_selection_freq": round(float(np.mean(gene_freqs[sym])), 4),
                }
            )
        consensus.sort(key=lambda r: (r["consensus_score"], r["mean_selection_freq"]), reverse=True)
        return consensus[:15]

    return {
        "stability_and_biomarkers": stability_rows,
        "golub_top15_consensus": _top_genes_consensus(golub_c, "anova"),
        "mile_top15_consensus": _top_genes_consensus(mile_c, "anova"),
        "phase4_top_genes": {
            f"{it['cohort']}_{it['model']}_{it['selector']}": it.get("top_genes", [])[:15]
            for it in phase4_i
        },
    }


def build_plot_data_cache(
    tables_dir: Path = TABLES_DIR,
    exp_dir: Path = EXPERIMENTS_DIR,
    out_path: Optional[Path] = None,
) -> Path:
    """
    Extracts compact plot cache JSON from cached Phase 2-4 experiment outputs.
    """
    target_path = out_path or (tables_dir / "plot_data_cache.json")
    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "cv_fold_scores": _extract_cv_fold_scores(tables_dir, exp_dir),
        "roc_pr_curves": _extract_roc_pr_curves(tables_dir, exp_dir, cohorts=("golub", "mile")),
        "confusion_matrices": _extract_confusion_matrices(tables_dir),
        "hyperparam_trials": _extract_hyperparam_trials(exp_dir),
        "k_ablation": _extract_k_ablation(tables_dir),
        "interpretability": _extract_interpretability(tables_dir),
    }
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return target_path


def _format_pm(mean: float, std: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def build_unified_tables(
    tables_dir: Path = TABLES_DIR,
    out_dir: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """
    Builds master ``unified_benchmark_summary.{csv,md}`` and
    ``runtime_cost_comparison.{csv,md}`` directly from tracked summary CSVs.
    """
    target_dir = out_dir or tables_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, Any]] = []
    runtime_rows: List[Dict[str, Any]] = []

    for cohort in COHORTS:
        df = _load_summary_df(cohort, tables_dir)
        best_rows = _select_best_auto_rows(df)
        for model in ALL_MODELS:
            if model not in best_rows:
                continue
            row = best_rows[model]
            summary_rows.append(
                {
                    "cohort": cohort,
                    "protocol": "5x5_nested_cv_auto_k",
                    "model": model,
                    "display_name": DISPLAY_NAMES[model],
                    "selector": str(row["selector"]),
                    "selected_k_median": float(row["selected_k_median"]),
                    "accuracy_mean": round(float(row["accuracy_mean"]), 5),
                    "accuracy_std": round(float(row["accuracy_std"]), 5),
                    "balanced_accuracy_mean": round(float(row["balanced_accuracy_mean"]), 5),
                    "balanced_accuracy_std": round(float(row["balanced_accuracy_std"]), 5),
                    "balanced_accuracy_ci95_low": round(float(row["balanced_accuracy_ci95_low"]), 5),
                    "balanced_accuracy_ci95_high": round(float(row["balanced_accuracy_ci95_high"]), 5),
                    "precision_mean": round(float(row["precision_mean"]), 5),
                    "precision_std": round(float(row["precision_std"]), 5),
                    "recall_mean": round(float(row["recall_mean"]), 5),
                    "recall_std": round(float(row["recall_std"]), 5),
                    "specificity_mean": round(float(row["specificity_mean"]), 5),
                    "specificity_std": round(float(row["specificity_std"]), 5),
                    "f1_mean": round(float(row["f1_mean"]), 5),
                    "f1_std": round(float(row["f1_std"]), 5),
                    "roc_auc_mean": round(float(row["roc_auc_mean"]), 5),
                    "roc_auc_std": round(float(row["roc_auc_std"]), 5),
                }
            )
            runtime_rows.append(
                {
                    "cohort": cohort,
                    "model": model,
                    "display_name": DISPLAY_NAMES[model],
                    "selector": str(row["selector"]),
                    "balanced_accuracy_mean": round(float(row["balanced_accuracy_mean"]), 5),
                    "fit_time_sec_mean": round(float(row["fit_time_sec_mean"]), 5),
                    "fit_time_sec_std": round(float(row["fit_time_sec_std"]), 5),
                    "predict_time_sec_mean": round(float(row["predict_time_sec_mean"]), 5),
                    "predict_time_sec_std": round(float(row["predict_time_sec_std"]), 5),
                    "total_wall_sec": round(float(row["total_wall_sec"]), 3),
                    "hardware": HARDWARE_LABELS[model],
                }
            )

    # Append MILE -> Golub Fine-Tuned MLP Auto-k rows
    p4_xfer = pd.read_csv(tables_dir / "phase4_mlp_transfer_ablation.csv")
    ft_sub = p4_xfer[
        (p4_xfer["scaler_mode"] == "per_sample_rank")
        & (p4_xfer["k_spec"].astype(str) == "auto")
        & (p4_xfer["transfer_mode"] == "finetuned")
    ].sort_values("balanced_accuracy_mean", ascending=False)
    if not ft_sub.empty:
        row = ft_sub.iloc[0]
        summary_rows.append(
            {
                "cohort": "golub",
                "protocol": "5x5_nested_cv_mile_finetuned_auto_k",
                "model": "mlp_finetuned",
                "display_name": DISPLAY_NAMES["mlp_finetuned"],
                "selector": str(row["selector"]),
                "selected_k_median": float(row["selected_k_median"]),
                "accuracy_mean": round(float(row["accuracy_mean"]), 5),
                "accuracy_std": round(float(row["accuracy_std"]), 5),
                "balanced_accuracy_mean": round(float(row["balanced_accuracy_mean"]), 5),
                "balanced_accuracy_std": round(float(row["balanced_accuracy_std"]), 5),
                "balanced_accuracy_ci95_low": round(float(row["balanced_accuracy_ci95_low"]), 5),
                "balanced_accuracy_ci95_high": round(float(row["balanced_accuracy_ci95_high"]), 5),
                "precision_mean": round(float(row["precision_mean"]), 5),
                "precision_std": round(float(row["precision_std"]), 5),
                "recall_mean": round(float(row["recall_mean"]), 5),
                "recall_std": round(float(row["recall_std"]), 5),
                "specificity_mean": round(float(row["specificity_mean"]), 5),
                "specificity_std": round(float(row["specificity_std"]), 5),
                "f1_mean": round(float(row["f1_mean"]), 5),
                "f1_std": round(float(row["f1_std"]), 5),
                "roc_auc_mean": round(float(row["roc_auc_mean"]), 5),
                "roc_auc_std": round(float(row["roc_auc_std"]), 5),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    runtime_df = pd.DataFrame(runtime_rows)

    summary_csv = target_dir / "unified_benchmark_summary.csv"
    runtime_csv = target_dir / "runtime_cost_comparison.csv"
    summary_df.to_csv(summary_csv, index=False)
    runtime_df.to_csv(runtime_csv, index=False)

    # Human-readable Markdown companions
    summary_md_rows = [
        "| Cohort | Protocol | Model | Sel. | Acc. | Bal. Acc. | Prec. | Recall | Spec. | F1 | ROC-AUC |",
        "|:---|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary_df.iterrows():
        summary_md_rows.append(
            f"| {r['cohort']} | {r['protocol']} | {r['display_name']} | {r['selector']} | "
            f"{_format_pm(r['accuracy_mean'], r['accuracy_std'])} | "
            f"{_format_pm(r['balanced_accuracy_mean'], r['balanced_accuracy_std'])} | "
            f"{_format_pm(r['precision_mean'], r['precision_std'])} | "
            f"{_format_pm(r['recall_mean'], r['recall_std'])} | "
            f"{_format_pm(r['specificity_mean'], r['specificity_std'])} | "
            f"{_format_pm(r['f1_mean'], r['f1_std'])} | "
            f"{_format_pm(r['roc_auc_mean'], r['roc_auc_std'])} |"
        )
    (target_dir / "unified_benchmark_summary.md").write_text("\n".join(summary_md_rows) + "\n", encoding="utf-8")

    runtime_md_rows = [
        "| Cohort | Model | Sel. | Bal. Acc. | Fit Time/Fold (s) | Predict Time/Fold (s) | Total Wall (s) | Hardware |",
        "|:---|:---|:---|---:|---:|---:|---:|:---|",
    ]
    for _, r in runtime_df.iterrows():
        runtime_md_rows.append(
            f"| {r['cohort']} | {r['display_name']} | {r['selector']} | "
            f"{r['balanced_accuracy_mean']:.4f} | "
            f"{_format_pm(r['fit_time_sec_mean'], r['fit_time_sec_std'])} | "
            f"{r['predict_time_sec_mean']:.4f} ± {r['predict_time_sec_std']:.4f} | "
            f"{r['total_wall_sec']:.1f} | {r['hardware']} |"
        )
    (target_dir / "runtime_cost_comparison.md").write_text("\n".join(runtime_md_rows) + "\n", encoding="utf-8")

    return summary_csv, runtime_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compact plot cache and unified Phase 5 tables.")
    parser.add_argument("--tables-only", action="store_true", help="Only rebuild unified/runtime tables from tracked CSVs.")
    args = parser.parse_args()

    if not args.tables_only:
        cache_path = build_plot_data_cache()
        size_mb = cache_path.stat().st_size / (1024 * 1024)
        print(f"Wrote {cache_path} ({size_mb:.2f} MB)")

    summary_csv, runtime_csv = build_unified_tables()
    print(f"Wrote {summary_csv} and {runtime_csv}")


if __name__ == "__main__":
    main()
