"""
Classifier factories, Optuna hyperparameter search spaces, compact Monte Carlo grids,
and hyperparameter search-space table exporter (Rubric 6.4).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from src.config import TABLES_DIR
from src.data.annotations.harmonizer import df_to_markdown

SEARCH_SPACE_SPECS: List[Dict[str, str]] = [
    {
        "Model": "L1/ElasticNet Logistic Regression",
        "Key": "logreg",
        "Parameter": "C (inverse regularization)",
        "Range / Values": "[1e-3, 1e2]",
        "Scale": "Log-uniform",
        "Fixed / Notes": "penalty='elasticnet', solver='saga', class_weight='balanced'",
    },
    {
        "Model": "L1/ElasticNet Logistic Regression",
        "Key": "logreg",
        "Parameter": "l1_ratio (L1 vs L2 mix)",
        "Range / Values": "[0.0, 1.0]",
        "Scale": "Linear uniform",
        "Fixed / Notes": "0.0 = pure Ridge (L2); 1.0 = pure Lasso (L1)",
    },
    {
        "Model": "Support Vector Machine (SVM)",
        "Key": "svm",
        "Parameter": "kernel",
        "Range / Values": "{linear, rbf}",
        "Scale": "Categorical",
        "Fixed / Notes": "probability=True, class_weight='balanced'",
    },
    {
        "Model": "Support Vector Machine (SVM)",
        "Key": "svm",
        "Parameter": "C (margin penalty)",
        "Range / Values": "[1e-3, 1e3]",
        "Scale": "Log-uniform",
        "Fixed / Notes": "Shared across linear and RBF kernels",
    },
    {
        "Model": "Support Vector Machine (SVM)",
        "Key": "svm",
        "Parameter": "gamma (RBF bandwidth)",
        "Range / Values": "{scale, auto} or [1e-5, 1e-1]",
        "Scale": "Categorical / Log-uniform",
        "Fixed / Notes": "Active only when kernel='rbf'",
    },
    {
        "Model": "Random Forest (RF)",
        "Key": "rf",
        "Parameter": "n_estimators",
        "Range / Values": "{100, 200, 300, 500}",
        "Scale": "Categorical",
        "Fixed / Notes": "class_weight='balanced'",
    },
    {
        "Model": "Random Forest (RF)",
        "Key": "rf",
        "Parameter": "max_depth",
        "Range / Values": "{None, 3, 5, 10, 20}",
        "Scale": "Categorical",
        "Fixed / Notes": "Controls tree complexity under small n",
    },
    {
        "Model": "Random Forest (RF)",
        "Key": "rf",
        "Parameter": "min_samples_leaf",
        "Range / Values": "{1, 2, 4}",
        "Scale": "Categorical",
        "Fixed / Notes": "Prevents single-sample terminal leaves",
    },
    {
        "Model": "Random Forest (RF)",
        "Key": "rf",
        "Parameter": "max_features",
        "Range / Values": "{sqrt, log2, 0.3, 0.5}",
        "Scale": "Categorical",
        "Fixed / Notes": "Subspace fraction per split",
    },
]


def export_search_space_table(out_dir: Path = TABLES_DIR) -> pd.DataFrame:
    """Persists hyperparameter search-space table to CSV and Markdown (Rubric 6.4)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(SEARCH_SPACE_SPECS)
    csv_path = out_dir / "hyperparameter_search_spaces.csv"
    md_path = out_dir / "hyperparameter_search_spaces.md"
    df.to_csv(csv_path, index=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Hyperparameter Search Spaces (Optuna TPE Inner 5-Fold CV)\n\n")
        f.write(df_to_markdown(df))
        f.write("\n")
    return df


def suggest_hyperparams(trial: optuna.Trial, model_name: str) -> Dict[str, Any]:
    """Samples model hyperparameters for an Optuna trial."""
    if model_name == "logreg":
        return {
            "C": float(trial.suggest_float("C", 1e-3, 1e2, log=True)),
            "l1_ratio": float(trial.suggest_float("l1_ratio", 0.0, 1.0)),
        }

    if model_name == "svm":
        kernel = str(trial.suggest_categorical("kernel", ["linear", "rbf"]))
        C = float(trial.suggest_float("C", 1e-3, 1e3, log=True))
        params: Dict[str, Any] = {"kernel": kernel, "C": C}
        if kernel == "rbf":
            gamma_mode = str(trial.suggest_categorical("gamma_mode", ["scale", "auto", "float"]))
            if gamma_mode == "float":
                params["gamma"] = float(trial.suggest_float("gamma_val", 1e-5, 1e-1, log=True))
            else:
                params["gamma"] = gamma_mode
        else:
            params["gamma"] = "scale"
        return params

    if model_name == "rf":
        return {
            "n_estimators": int(trial.suggest_categorical("n_estimators", [100, 200, 300, 500])),
            "max_depth": trial.suggest_categorical("max_depth", [None, 3, 5, 10, 20]),
            "min_samples_leaf": int(trial.suggest_categorical("min_samples_leaf", [1, 2, 4])),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5]),
        }

    raise ValueError(f"Unknown model_name '{model_name}'. Expected 'logreg', 'svm', or 'rf'.")


def get_compact_grid(model_name: str, compact_mode: str = "full") -> List[Dict[str, Any]]:
    """
    Returns compact, well-regularized inner-CV hyperparameter grid for leak-free
    tuning of Monte Carlo random feature subsets.
    """
    if compact_mode not in ("full", "streamlined"):
        raise ValueError(f"Unknown compact_mode '{compact_mode}'. Expected 'full' or 'streamlined'.")

    if model_name == "logreg":
        return [
            {"C": c, "l1_ratio": l1}
            for c in (0.01, 0.1, 1.0, 10.0)
            for l1 in (0.0, 0.5, 1.0)
        ]

    if model_name == "svm":
        grid = [{"kernel": "linear", "C": c, "gamma": "scale"} for c in (0.01, 0.1, 1.0, 10.0)]
        grid.extend({"kernel": "rbf", "C": c, "gamma": "scale"} for c in (0.1, 1.0, 10.0))
        return grid

    if model_name == "rf":
        if compact_mode == "streamlined":
            return [
                {
                    "n_estimators": 100,
                    "max_depth": md,
                    "min_samples_leaf": 2,
                    "max_features": mf,
                }
                for md in (None, 8)
                for mf in ("sqrt", 0.5)
            ]
        return [
            {
                "n_estimators": 200,
                "max_depth": md,
                "min_samples_leaf": msl,
                "max_features": mf,
            }
            for md in (None, 5)
            for msl in (1, 2)
            for mf in ("sqrt", 0.5)
        ]

    raise ValueError(f"Unknown model_name '{model_name}'. Expected 'logreg', 'svm', or 'rf'.")


def build_classifier(
    model_name: str,
    params: Dict[str, Any],
    seed: int = 42,
    class_weight: Optional[str] = "balanced",
    fast_solver: bool = False,
):
    """Constructs an untrained scikit-learn classifier from hyperparameters."""
    if model_name == "logreg":
        c_val = float(params.get("C", 1.0))
        l1_ratio = float(params.get("l1_ratio", 0.5))
        if l1_ratio <= 1e-6:
            return LogisticRegression(
                penalty="l2",
                solver="lbfgs",
                C=c_val,
                class_weight=class_weight,
                max_iter=2000,
                tol=1e-3,
                random_state=int(seed),
            )
        if l1_ratio >= 1.0 - 1e-6:
            return LogisticRegression(
                penalty="l1",
                solver="liblinear",
                C=c_val,
                class_weight=class_weight,
                max_iter=2000,
                tol=1e-3,
                random_state=int(seed),
            )
        return LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            C=c_val,
            l1_ratio=l1_ratio,
            class_weight=class_weight,
            max_iter=2000 if fast_solver else 5000,
            tol=2e-3 if fast_solver else 1e-3,
            random_state=int(seed),
        )

    if model_name == "svm":
        return SVC(
            kernel=str(params.get("kernel", "linear")),
            C=float(params.get("C", 1.0)),
            gamma=params.get("gamma", "scale"),
            class_weight=class_weight,
            probability=True,
            random_state=int(seed),
        )

    if model_name == "rf":
        return RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 200)),
            max_depth=params.get("max_depth", None),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            max_features=params.get("max_features", "sqrt"),
            class_weight=class_weight,
            random_state=int(seed),
            n_jobs=1,
        )

    raise ValueError(f"Unknown model_name '{model_name}'. Expected 'logreg', 'svm', or 'rf'.")
