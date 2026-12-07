"""
Leak-free nested cross-validation, Monte Carlo random subset evaluation,
preprocessing ablation, and historical fixed-split benchmarking engine.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.config import EXPERIMENTS_DIR, K_GRID, K_GRID_SUBSET
from src.features.collapser import ProbeCollapser
from src.models.classifiers import build_classifier, get_compact_grid, suggest_hyperparams
from src.models.metrics import aggregate_fold_metrics, compute_binary_metrics
from src.models.transformers import (
    DeterministicMISelector,
    Log2Transform,
    OptionalStandardScaler,
    RandomGeneSelector,
    SafeANOVAFeatureSelector,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

DEFAULT_META_COLS = {
    "label",
    "subtype",
    "tissue",
    "disease",
    "stage",
    "patient_id",
    "sample_id",
    "title",
}


def separate_features_and_labels(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Extracts probe/gene feature DataFrame and integer binary label Series."""
    feature_cols = [c for c in df.columns if c not in DEFAULT_META_COLS]
    X = df[feature_cols].copy()
    y = df["label"].astype(int).copy()
    return X, y


def _safe_smote_resample(X: np.ndarray, y: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Applies SMOTE strictly on training fold arrays with safe k_neighbors capping."""
    counts = np.bincount(y)
    if len(counts) < 2 or counts.min() < 2 or counts[0] == counts[1]:
        return X, y
    k_nn = min(5, int(counts.min()) - 1)
    sm = SMOTE(k_neighbors=k_nn, random_state=int(seed))
    return sm.fit_resample(X, y)


def build_full_pipeline(
    model_name: str,
    selector_name: str,
    k: int,
    params: Dict[str, Any],
    mapping_df: Optional[pd.DataFrame] = None,
    target_genes: Optional[Sequence[str]] = None,
    is_linear: bool = True,
    seed: int = 42,
    collapse_strategy: str = "max_variance",
    use_scaling: bool = True,
    class_weight: Optional[str] = "balanced",
    use_smote: bool = False,
    smote_k_neighbors: int = 5,
    fast_solver: bool = False,
) -> Union[Pipeline, ImbPipeline]:
    """
    Constructs a genuine, zero-leakage scikit-learn / imblearn Pipeline:
    [ProbeCollapser ->] Log2Transform -> OptionalStandardScaler -> Selector [-> SMOTE] -> Classifier
    """
    steps: List[Tuple[str, Any]] = []
    if mapping_df is not None:
        steps.append(
            (
                "collapse",
                ProbeCollapser(
                    mapping_df=mapping_df,
                    strategy=collapse_strategy,
                    target_genes=target_genes,
                ),
            )
        )

    steps.append(("log2", Log2Transform(apply=is_linear)))
    steps.append(("scaler", OptionalStandardScaler(enabled=use_scaling)))

    if selector_name in ("anova", "all_features"):
        steps.append(("selector", SafeANOVAFeatureSelector(k=int(k))))
    elif selector_name == "mi":
        steps.append(("selector", DeterministicMISelector(k=int(k), random_state=int(seed))))
    elif selector_name == "random":
        steps.append(("selector", RandomGeneSelector(k=int(k), random_state=int(seed))))
    else:
        raise ValueError(f"Unknown selector_name '{selector_name}'.")

    clf = build_classifier(
        model_name=model_name,
        params=params,
        seed=seed,
        class_weight=None if use_smote else class_weight,
        fast_solver=fast_solver,
    )

    if use_smote:
        steps.append(("smote", SMOTE(k_neighbors=max(1, int(smote_k_neighbors)), random_state=int(seed))))
        steps.append(("clf", clf))
        return ImbPipeline(steps)

    steps.append(("clf", clf))
    return Pipeline(steps)


def _rank_features(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    selector_name: str,
    seed: int,
) -> np.ndarray:
    """Computes deterministic descending feature order strictly on training arrays."""
    p = X_arr.shape[1]
    if selector_name == "all_features":
        return np.arange(p, dtype=int)
    if selector_name == "anova":
        with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
            warnings.simplefilter("ignore", UserWarning)
            f_vals, _ = f_classif(X_arr, y_arr)
        scores = np.nan_to_num(f_vals, nan=0.0, posinf=0.0, neginf=0.0)
        return np.lexsort((np.arange(p), -scores))
    if selector_name == "mi":
        nn = max(1, min(3, len(y_arr) - 1))
        mi = mutual_info_classif(
            X_arr,
            y_arr,
            discrete_features=False,
            n_neighbors=nn,
            random_state=int(seed),
        )
        scores = np.nan_to_num(mi, nan=0.0, posinf=0.0, neginf=0.0)
        return np.lexsort((np.arange(p), -scores))
    if selector_name == "random":
        return np.random.RandomState(int(seed)).permutation(p)
    raise ValueError(f"Unknown selector_name '{selector_name}'.")


def _precompute_inner_folds(
    X_outer_train: pd.DataFrame,
    y_outer_train: np.ndarray,
    inner_cv_seed: int,
    selector_name: str,
    mapping_df: Optional[pd.DataFrame],
    target_genes: Optional[Sequence[str]],
    is_linear: bool,
    collapse_strategy: str,
    use_scaling: bool,
    n_inner_splits: int = 5,
    compute_rankings: bool = True,
    cache_dir: Optional[Path] = None,
    cache_prefix: str = "cohort",
    fold_id: int = 0,
    force_cache: bool = False,
) -> List[Dict[str, Any]]:
    """
    Precomputes zero-leakage inner-fold preprocessing (collapsing, log2, scaling,
    and optional selector ranking) strictly inside each inner training fold.
    Uses a shared selector-agnostic preprocessed cache plus lightweight per-selector rankings.
    """
    prep_cache_path: Optional[Path] = None
    rank_cache_path: Optional[Path] = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        genes_tag = len(target_genes) if target_genes is not None else "raw"
        map_tag = "mapped" if mapping_df is not None else "nomap"
        base_key = (
            f"{cache_prefix}_fold{fold_id}_{map_tag}_{collapse_strategy}"
            f"_scale{int(use_scaling)}_lin{int(is_linear)}_genes{genes_tag}"
            f"_n{X_outer_train.shape[0]}x{X_outer_train.shape[1]}_in{n_inner_splits}_seed{inner_cv_seed}"
        )
        prep_cache_path = cache_dir / f"prep_{base_key}.joblib"
        rank_cache_path = cache_dir / f"rank_{base_key}_{selector_name}.joblib"

    folds: Optional[List[Dict[str, Any]]] = None
    if prep_cache_path is not None and not force_cache and prep_cache_path.exists():
        try:
            folds = joblib.load(prep_cache_path)
        except Exception:
            folds = None

    if folds is None:
        skf = StratifiedKFold(n_splits=n_inner_splits, shuffle=True, random_state=int(inner_cv_seed))
        folds = []

        for in_idx, (tr_idx, val_idx) in enumerate(skf.split(X_outer_train, y_outer_train)):
            X_in_tr = X_outer_train.iloc[tr_idx]
            X_in_val = X_outer_train.iloc[val_idx]
            y_in_tr = y_outer_train[tr_idx]
            y_in_val = y_outer_train[val_idx]

            pre_steps: List[Tuple[str, Any]] = []
            if mapping_df is not None:
                pre_steps.append(
                    (
                        "collapse",
                        ProbeCollapser(
                            mapping_df=mapping_df,
                            strategy=collapse_strategy,
                            target_genes=target_genes,
                        ),
                    )
                )
            pre_steps.append(("log2", Log2Transform(apply=is_linear)))
            pre_steps.append(("scaler", OptionalStandardScaler(enabled=use_scaling)))
            pre_pipe = Pipeline(pre_steps)

            X_tr_df = pre_pipe.fit_transform(X_in_tr, y_in_tr)
            X_val_df = pre_pipe.transform(X_in_val)

            X_tr_arr = X_tr_df.to_numpy(dtype=float) if isinstance(X_tr_df, pd.DataFrame) else np.asarray(X_tr_df, dtype=float)
            X_val_arr = X_val_df.to_numpy(dtype=float) if isinstance(X_val_df, pd.DataFrame) else np.asarray(X_val_df, dtype=float)

            folds.append(
                {
                    "in_fold": in_idx,
                    "X_tr": X_tr_arr,
                    "y_tr": y_in_tr,
                    "X_val": X_val_arr,
                    "y_val": y_in_val,
                    "order": None,
                }
            )

        if prep_cache_path is not None:
            tmp_path = prep_cache_path.with_suffix(f".tmp.{os.getpid()}.joblib")
            try:
                joblib.dump(folds, tmp_path, compress=0)
                os.replace(tmp_path, prep_cache_path)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)

    if not compute_rankings:
        return [dict(inf, order=None) for inf in folds]

    orders: Optional[List[np.ndarray]] = None
    if rank_cache_path is not None and not force_cache and rank_cache_path.exists():
        try:
            orders = joblib.load(rank_cache_path)
        except Exception:
            orders = None

    if orders is None:
        orders = [
            _rank_features(inf["X_tr"], inf["y_tr"], selector_name=selector_name, seed=inner_cv_seed)
            for inf in folds
        ]
        if rank_cache_path is not None:
            tmp_rk = rank_cache_path.with_suffix(f".tmp.{os.getpid()}.joblib")
            try:
                joblib.dump(orders, tmp_rk, compress=0)
                os.replace(tmp_rk, rank_cache_path)
            finally:
                if tmp_rk.exists():
                    tmp_rk.unlink(missing_ok=True)

    return [dict(inf, order=ord_arr) for inf, ord_arr in zip(folds, orders)]


def _evaluate_inner_folds(
    inner_folds: List[Dict[str, Any]],
    model_name: str,
    params: Dict[str, Any],
    k: int,
    seed: int,
    class_weight: Optional[str],
    use_smote: bool,
    custom_order: Optional[np.ndarray] = None,
    fast_solver: bool = False,
) -> Tuple[float, float, float]:
    """
    Evaluates candidate (params, k) across precomputed inner folds.
    Returns (objective_score, mean_roc_auc, mean_log_loss).
    """
    aucs: List[float] = []
    losses: List[float] = []

    for inf in inner_folds:
        order = custom_order if custom_order is not None else inf["order"]
        p = inf["X_tr"].shape[1]
        k_eff = min(int(k), p)
        idx = np.arange(p, dtype=int) if k_eff >= p else np.sort(order[:k_eff])

        X_tr_k = inf["X_tr"][:, idx]
        y_tr = inf["y_tr"]
        X_val_k = inf["X_val"][:, idx]
        y_val = inf["y_val"]

        if use_smote:
            X_tr_k, y_tr = _safe_smote_resample(X_tr_k, y_tr, seed=seed)

        clf = build_classifier(
            model_name=model_name,
            params=params,
            seed=seed,
            class_weight=None if use_smote else class_weight,
            fast_solver=fast_solver,
        )
        clf.fit(X_tr_k, y_tr)
        probs = clf.predict_proba(X_val_k)[:, 1]
        preds = (probs >= 0.5).astype(int)
        m = compute_binary_metrics(y_val, preds, probs)
        aucs.append(m["roc_auc"])
        losses.append(m["log_loss"])

    mean_auc = float(np.mean(aucs))
    mean_ll = float(np.mean(losses))
    obj = mean_auc - 1e-4 * min(mean_ll, 10.0)
    return obj, mean_auc, mean_ll


def _tune_with_optuna(
    inner_folds: List[Dict[str, Any]],
    model_name: str,
    k_spec: Union[int, str],
    n_trials: int,
    sampler_seed: int,
    class_weight: Optional[str],
    use_smote: bool,
    k_candidates: Sequence[int] = K_GRID,
    fast_solver: bool = False,
) -> Tuple[Dict[str, Any], int, List[Dict[str, Any]]]:
    """Runs deterministic Optuna TPE search over inner folds."""
    p_dim = inner_folds[0]["X_tr"].shape[1]
    valid_k_candidates = [int(kv) for kv in k_candidates if kv <= p_dim]
    if not valid_k_candidates:
        valid_k_candidates = [p_dim]

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=int(sampler_seed)),
    )
    trial_history: List[Dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = suggest_hyperparams(trial, model_name=model_name)
        if k_spec == "auto":
            cand_k = int(trial.suggest_categorical("k", valid_k_candidates))
        else:
            cand_k = int(k_spec)
        obj, mean_auc, mean_ll = _evaluate_inner_folds(
            inner_folds=inner_folds,
            model_name=model_name,
            params=params,
            k=cand_k,
            seed=sampler_seed,
            class_weight=class_weight,
            use_smote=use_smote,
            fast_solver=fast_solver,
        )
        trial.set_user_attr("mean_roc_auc", mean_auc)
        trial.set_user_attr("mean_log_loss", mean_ll)
        trial.set_user_attr("resolved_params", params)
        trial.set_user_attr("resolved_k", cand_k)
        return obj

    study.optimize(objective, n_trials=int(n_trials), show_progress_bar=False)

    for tr in study.trials:
        trial_history.append(
            {
                "number": int(tr.number),
                "value": float(tr.value) if tr.value is not None else None,
                "mean_roc_auc": tr.user_attrs.get("mean_roc_auc"),
                "mean_log_loss": tr.user_attrs.get("mean_log_loss"),
                "k": tr.user_attrs.get("resolved_k"),
                "params": tr.user_attrs.get("resolved_params"),
            }
        )

    best_trial = study.best_trial
    best_params = dict(best_trial.user_attrs["resolved_params"])
    best_k = int(best_trial.user_attrs["resolved_k"])
    return best_params, best_k, trial_history


def _run_single_outer_fold(
    fold_spec: Dict[str, Any],
    X_full: pd.DataFrame,
    y_full: np.ndarray,
    sample_ids: Sequence[str],
    model_name: str,
    selector_name: str,
    k_spec: Union[int, str],
    mapping_df: Optional[pd.DataFrame],
    target_genes: Optional[Sequence[str]],
    is_linear: bool,
    collapse_strategy: str,
    use_scaling: bool,
    class_weight: Optional[str],
    use_smote: bool,
    n_trials: int,
    n_random_draws: int,
    n_inner_splits: int,
    cache_dir: Optional[Path] = None,
    cache_prefix: str = "cohort",
    force_cache: bool = False,
    compact_mode: str = "full",
    rf_outer_n_estimators: Optional[int] = None,
    fast_solver: bool = False,
) -> Dict[str, Any]:
    """Executes one outer CV fold end-to-end with zero test-fold leakage."""
    with threadpool_limits(limits=1):
        fold_id = int(fold_spec["fold_id"])
        outer_seed = int(fold_spec["seed"])
        outer_fold = int(fold_spec["fold"])
        tr_idx = np.asarray(fold_spec["train_idx"], dtype=int)
        te_idx = np.asarray(fold_spec["test_idx"], dtype=int)

        X_tr = X_full.iloc[tr_idx]
        y_tr = y_full[tr_idx]
        X_te = X_full.iloc[te_idx]
        y_te = y_full[te_idx]
        test_ids = [str(sample_ids[i]) for i in te_idx]

        inner_cv_seed = outer_seed * 100 + outer_fold
        sampler_seed = outer_seed * 1000 + outer_fold
        smote_k = max(1, min(5, int(np.bincount(y_tr).min()) - 1))

        if selector_name != "random":
            inner_folds = _precompute_inner_folds(
                X_outer_train=X_tr,
                y_outer_train=y_tr,
                inner_cv_seed=inner_cv_seed,
                selector_name=selector_name,
                mapping_df=mapping_df,
                target_genes=target_genes,
                is_linear=is_linear,
                collapse_strategy=collapse_strategy,
                use_scaling=use_scaling,
                n_inner_splits=n_inner_splits,
                compute_rankings=True,
                cache_dir=cache_dir,
                cache_prefix=cache_prefix,
                fold_id=fold_id,
                force_cache=force_cache,
            )
            k_cands = K_GRID
            best_params, best_k, trial_history = _tune_with_optuna(
                inner_folds=inner_folds,
                model_name=model_name,
                k_spec=k_spec,
                n_trials=n_trials,
                sampler_seed=sampler_seed,
                class_weight=class_weight,
                use_smote=use_smote,
                k_candidates=k_cands,
                fast_solver=fast_solver,
            )

            pipe = build_full_pipeline(
                model_name=model_name,
                selector_name=selector_name,
                k=best_k,
                params=best_params,
                mapping_df=mapping_df,
                target_genes=target_genes,
                is_linear=is_linear,
                seed=sampler_seed,
                collapse_strategy=collapse_strategy,
                use_scaling=use_scaling,
                class_weight=class_weight,
                use_smote=use_smote,
                smote_k_neighbors=smote_k,
                fast_solver=fast_solver,
            )

            t0 = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            fit_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            y_prob = pipe.predict_proba(X_te)[:, 1]
            pred_time = time.perf_counter() - t1
            y_pred = (y_prob >= 0.5).astype(int)

            metrics = compute_binary_metrics(y_te, y_pred, y_prob)
            metrics["fit_time_sec"] = float(fit_time)
            metrics["predict_time_sec"] = float(pred_time)
            selected_genes = list(pipe.named_steps["selector"].selected_genes_)

            return {
                "fold_id": fold_id,
                "seed": outer_seed,
                "fold": outer_fold,
                "test_sample_ids": test_ids,
                "y_true": [int(v) for v in y_te],
                "y_pred": [int(v) for v in y_pred],
                "y_prob": [float(v) for v in y_prob],
                "metrics": metrics,
                "best_params": best_params,
                "selected_k": int(best_k),
                "selected_genes": selected_genes,
                "trials": trial_history,
            }

        # --- Monte Carlo Random Subsets (M draws per outer fold, each inner-CV tuned) ---
        inner_folds = _precompute_inner_folds(
            X_outer_train=X_tr,
            y_outer_train=y_tr,
            inner_cv_seed=inner_cv_seed,
            selector_name="random",
            mapping_df=mapping_df,
            target_genes=target_genes,
            is_linear=is_linear,
            collapse_strategy=collapse_strategy,
            use_scaling=use_scaling,
            n_inner_splits=n_inner_splits,
            compute_rankings=False,
            cache_dir=cache_dir,
            cache_prefix=cache_prefix,
            fold_id=fold_id,
            force_cache=force_cache,
        )

        # Fit preprocessing once for outer train/test so draws only slice random indices (bit-for-bit identical)
        pre_steps: List[Tuple[str, Any]] = []
        if mapping_df is not None:
            pre_steps.append(
                (
                    "collapse",
                    ProbeCollapser(
                        mapping_df=mapping_df,
                        strategy=collapse_strategy,
                        target_genes=target_genes,
                    ),
                )
            )
        pre_steps.append(("log2", Log2Transform(apply=is_linear)))
        pre_steps.append(("scaler", OptionalStandardScaler(enabled=use_scaling)))
        outer_pre = Pipeline(pre_steps)

        X_tr_df = outer_pre.fit_transform(X_tr, y_tr)
        X_te_df = outer_pre.transform(X_te)
        gene_names = list(X_tr_df.columns) if isinstance(X_tr_df, pd.DataFrame) else [f"x{i}" for i in range(X_tr_df.shape[1])]
        X_tr_arr = X_tr_df.to_numpy(dtype=float) if isinstance(X_tr_df, pd.DataFrame) else np.asarray(X_tr_df, dtype=float)
        X_te_arr = X_te_df.to_numpy(dtype=float) if isinstance(X_te_df, pd.DataFrame) else np.asarray(X_te_df, dtype=float)
        p_dim = X_tr_arr.shape[1]

        compact_grid = get_compact_grid(model_name, compact_mode=compact_mode)
        k_choices = [kv for kv in K_GRID_SUBSET if kv <= p_dim] if k_spec == "auto" else [int(k_spec)]

        draw_metrics: List[Dict[str, Any]] = []
        draw_selected_ks: List[int] = []

        for draw_idx in range(int(n_random_draws)):
            draw_seed = outer_seed * 10000 + outer_fold * 100 + draw_idx
            perm = np.random.RandomState(draw_seed).permutation(p_dim)

            best_obj = -np.inf
            best_cfg: Tuple[Dict[str, Any], int] = (compact_grid[0], int(k_choices[0]))
            for cand_k in k_choices:
                for cand_params in compact_grid:
                    obj, _, _ = _evaluate_inner_folds(
                        inner_folds=inner_folds,
                        model_name=model_name,
                        params=cand_params,
                        k=int(cand_k),
                        seed=draw_seed,
                        class_weight=class_weight,
                        use_smote=use_smote,
                        custom_order=perm,
                        fast_solver=fast_solver,
                    )
                    if obj > best_obj:
                        best_obj = obj
                        best_cfg = (cand_params, int(cand_k))

            b_params = dict(best_cfg[0])
            b_k = int(best_cfg[1])
            if model_name == "rf" and rf_outer_n_estimators is not None:
                b_params["n_estimators"] = int(rf_outer_n_estimators)
            k_eff = min(b_k, p_dim)
            sel_idx = np.sort(perm[:k_eff])

            X_tr_k = X_tr_arr[:, sel_idx]
            y_tr_fit = y_tr
            t0 = time.perf_counter()
            if use_smote:
                X_tr_k, y_tr_fit = _safe_smote_resample(X_tr_k, y_tr_fit, seed=draw_seed)
            clf = build_classifier(
                model_name=model_name,
                params=b_params,
                seed=draw_seed,
                class_weight=None if use_smote else class_weight,
                fast_solver=fast_solver,
            )
            clf.fit(X_tr_k, y_tr_fit)
            fit_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            probs = clf.predict_proba(X_te_arr[:, sel_idx])[:, 1]
            pred_time = time.perf_counter() - t1
            preds = (probs >= 0.5).astype(int)

            dm = compute_binary_metrics(y_te, preds, probs)
            dm["fit_time_sec"] = float(fit_time)
            dm["predict_time_sec"] = float(pred_time)
            dm["selected_k"] = int(b_k)
            dm["draw_idx"] = draw_idx
            draw_metrics.append(dm)
            draw_selected_ks.append(int(b_k))

        # Fold-level paired summary across M random draws (for Nadeau-Bengio comparison)
        fold_mean_metrics: Dict[str, Any] = {}
        for m_key in (
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "roc_auc",
            "pr_auc",
            "log_loss",
            "fit_time_sec",
            "predict_time_sec",
        ):
            fold_mean_metrics[m_key] = float(np.mean([d[m_key] for d in draw_metrics]))
        for cm_key in ("tn", "fp", "fn", "tp"):
            fold_mean_metrics[cm_key] = int(round(np.mean([d[cm_key] for d in draw_metrics])))

        return {
            "fold_id": fold_id,
            "seed": outer_seed,
            "fold": outer_fold,
            "test_sample_ids": test_ids,
            "y_true": [int(v) for v in y_te],
            "metrics": fold_mean_metrics,
            "draw_metrics": draw_metrics,
            "selected_k_mean": float(np.mean(draw_selected_ks)),
            "selected_genes_draw0": [gene_names[i] for i in np.sort(np.random.RandomState(outer_seed * 10000 + outer_fold * 100).permutation(p_dim)[:min(draw_selected_ks[0], p_dim)])],
        }


def run_nested_cv_experiment(
    cohort: str,
    df_probes: pd.DataFrame,
    outer_splits: List[Dict[str, Any]],
    model_name: str,
    selector_name: str,
    k_spec: Union[int, str],
    mapping_df: Optional[pd.DataFrame],
    target_genes: Optional[Sequence[str]],
    is_linear: bool = True,
    collapse_strategy: str = "max_variance",
    use_scaling: bool = True,
    class_weight: Optional[str] = "balanced",
    use_smote: bool = False,
    n_trials: int = 30,
    n_random_draws: int = 30,
    n_inner_splits: int = 5,
    n_jobs: int = -1,
    experiment_tag: Optional[str] = None,
    checkpoint_dir: Optional[Path] = None,
    force: bool = False,
    compact_mode: str = "full",
    rf_outer_n_estimators: Optional[int] = None,
    fast_solver: bool = False,
) -> Dict[str, Any]:
    """
    Runs full repeated nested CV experiment with automatic disk checkpointing.
    """
    k_label = str(k_spec)
    exp_id = experiment_tag or f"{cohort}__{model_name}__{selector_name}__k_{k_label}"
    ckpt_base = checkpoint_dir or (EXPERIMENTS_DIR / cohort)
    ckpt_base.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_base / f"{exp_id}.json"

    if not force and ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if len(cached.get("folds", [])) == len(outer_splits):
            return cached

    X_full, y_series = separate_features_and_labels(df_probes)
    y_full = y_series.to_numpy(dtype=int)
    sample_ids = list(df_probes.index.astype(str))
    inner_cache_dir = ckpt_base / "_inner_cache"

    t_start = time.perf_counter()
    if n_jobs == 1 or len(outer_splits) == 1:
        fold_results = [
            _run_single_outer_fold(
                fold_spec=sp,
                X_full=X_full,
                y_full=y_full,
                sample_ids=sample_ids,
                model_name=model_name,
                selector_name=selector_name,
                k_spec=k_spec,
                mapping_df=mapping_df,
                target_genes=target_genes,
                is_linear=is_linear,
                collapse_strategy=collapse_strategy,
                use_scaling=use_scaling,
                class_weight=class_weight,
                use_smote=use_smote,
                n_trials=n_trials,
                n_random_draws=n_random_draws,
                n_inner_splits=n_inner_splits,
                cache_dir=inner_cache_dir,
                cache_prefix=cohort,
                force_cache=force,
                compact_mode=compact_mode,
                rf_outer_n_estimators=rf_outer_n_estimators,
                fast_solver=fast_solver,
            )
            for sp in outer_splits
        ]
    else:
        fold_results = Parallel(n_jobs=n_jobs)(
            delayed(_run_single_outer_fold)(
                fold_spec=sp,
                X_full=X_full,
                y_full=y_full,
                sample_ids=sample_ids,
                model_name=model_name,
                selector_name=selector_name,
                k_spec=k_spec,
                mapping_df=mapping_df,
                target_genes=target_genes,
                is_linear=is_linear,
                collapse_strategy=collapse_strategy,
                use_scaling=use_scaling,
                class_weight=class_weight,
                use_smote=use_smote,
                n_trials=n_trials,
                n_random_draws=n_random_draws,
                n_inner_splits=n_inner_splits,
                cache_dir=inner_cache_dir,
                cache_prefix=cohort,
                force_cache=force,
                compact_mode=compact_mode,
                rf_outer_n_estimators=rf_outer_n_estimators,
                fast_solver=fast_solver,
            )
            for sp in outer_splits
        )

    fold_results.sort(key=lambda d: int(d["fold_id"]))
    total_wall_sec = time.perf_counter() - t_start

    fold_metric_list = [f["metrics"] for f in fold_results]
    outer_summary = aggregate_fold_metrics(fold_metric_list)

    if selector_name == "random":
        all_draws = [dm for f in fold_results for dm in f["draw_metrics"]]
        outer_summary["random_draw_level"] = aggregate_fold_metrics(all_draws)

    result = {
        "exp_id": exp_id,
        "config": {
            "cohort": cohort,
            "model": model_name,
            "selector": selector_name,
            "k_spec": k_label,
            "is_linear": is_linear,
            "collapse_strategy": collapse_strategy,
            "use_scaling": use_scaling,
            "class_weight": class_weight,
            "use_smote": use_smote,
            "n_trials": n_trials,
            "n_random_draws": n_random_draws if selector_name == "random" else 0,
            "n_outer_folds": len(outer_splits),
            "n_inner_splits": n_inner_splits,
        },
        "total_wall_sec": float(total_wall_sec),
        "summary": outer_summary,
        "folds": fold_results,
    }

    with open(ckpt_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


def run_fixed_split_evaluation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_name: str,
    selector_name: str,
    k_spec: Union[int, str],
    mapping_df: Optional[pd.DataFrame],
    target_genes: Optional[Sequence[str]],
    is_linear: bool = True,
    seed: int = 42,
    n_trials: int = 30,
    n_random_draws: int = 30,
    n_inner_splits: int = 5,
    checkpoint_dir: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Tunes strictly on train_df (e.g. Golub n=38) via inner 5-fold CV and evaluates
    ONCE on independent test_df (e.g. Golub n=34).
    """
    exp_id = f"golub_fixed38_34__{model_name}__{selector_name}__k_{k_spec}"
    ckpt_base = checkpoint_dir or (EXPERIMENTS_DIR / "golub_fixed")
    ckpt_base.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_base / f"{exp_id}.json"

    if not force and ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            return json.load(f)

    X_tr, y_tr_s = separate_features_and_labels(train_df)
    X_te, y_te_s = separate_features_and_labels(test_df)
    y_tr = y_tr_s.to_numpy(dtype=int)
    y_te = y_te_s.to_numpy(dtype=int)

    with threadpool_limits(limits=1):
        if selector_name != "random":
            inner_folds = _precompute_inner_folds(
                X_outer_train=X_tr,
                y_outer_train=y_tr,
                inner_cv_seed=seed,
                selector_name=selector_name,
                mapping_df=mapping_df,
                target_genes=target_genes,
                is_linear=is_linear,
                collapse_strategy="max_variance",
                use_scaling=True,
                n_inner_splits=n_inner_splits,
                compute_rankings=True,
            )
            best_params, best_k, _ = _tune_with_optuna(
                inner_folds=inner_folds,
                model_name=model_name,
                k_spec=k_spec,
                n_trials=n_trials,
                sampler_seed=seed,
                class_weight="balanced",
                use_smote=False,
                k_candidates=K_GRID,
            )
            pipe = build_full_pipeline(
                model_name=model_name,
                selector_name=selector_name,
                k=best_k,
                params=best_params,
                mapping_df=mapping_df,
                target_genes=target_genes,
                is_linear=is_linear,
                seed=seed,
            )
            t0 = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            fit_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            y_prob = pipe.predict_proba(X_te)[:, 1]
            pred_time = time.perf_counter() - t1
            y_pred = (y_prob >= 0.5).astype(int)

            metrics = compute_binary_metrics(y_te, y_pred, y_prob)
            metrics["fit_time_sec"] = float(fit_time)
            metrics["predict_time_sec"] = float(pred_time)
            result = {
                "exp_id": exp_id,
                "model": model_name,
                "selector": selector_name,
                "k_spec": str(k_spec),
                "selected_k": int(best_k),
                "best_params": best_params,
                "selected_genes": list(pipe.named_steps["selector"].selected_genes_),
                "y_true": [int(v) for v in y_te],
                "y_pred": [int(v) for v in y_pred],
                "y_prob": [float(v) for v in y_prob],
                "metrics": metrics,
            }
        else:
            inner_folds = _precompute_inner_folds(
                X_outer_train=X_tr,
                y_outer_train=y_tr,
                inner_cv_seed=seed,
                selector_name="random",
                mapping_df=mapping_df,
                target_genes=target_genes,
                is_linear=is_linear,
                collapse_strategy="max_variance",
                use_scaling=True,
                n_inner_splits=n_inner_splits,
                compute_rankings=False,
            )
            pre_steps = []
            if mapping_df is not None:
                pre_steps.append(("collapse", ProbeCollapser(mapping_df=mapping_df, strategy="max_variance", target_genes=target_genes)))
            pre_steps.extend([("log2", Log2Transform(apply=is_linear)), ("scaler", OptionalStandardScaler(enabled=True))])
            outer_pre = Pipeline(pre_steps)
            X_tr_arr = outer_pre.fit_transform(X_tr, y_tr).to_numpy(dtype=float)
            X_te_arr = outer_pre.transform(X_te).to_numpy(dtype=float)
            p_dim = X_tr_arr.shape[1]

            compact_grid = get_compact_grid(model_name)
            k_choices = [kv for kv in K_GRID_SUBSET if kv <= p_dim] if k_spec == "auto" else [int(k_spec)]

            draw_metrics = []
            for draw_idx in range(int(n_random_draws)):
                draw_seed = seed * 1000 + draw_idx
                perm = np.random.RandomState(draw_seed).permutation(p_dim)
                best_obj = -np.inf
                best_cfg = (compact_grid[0], int(k_choices[0]))
                for cand_k in k_choices:
                    for cand_params in compact_grid:
                        obj, _, _ = _evaluate_inner_folds(
                            inner_folds=inner_folds,
                            model_name=model_name,
                            params=cand_params,
                            k=int(cand_k),
                            seed=draw_seed,
                            class_weight="balanced",
                            use_smote=False,
                            custom_order=perm,
                        )
                        if obj > best_obj:
                            best_obj = obj
                            best_cfg = (cand_params, int(cand_k))
                b_params, b_k = best_cfg
                sel_idx = np.sort(perm[: min(b_k, p_dim)])
                t0 = time.perf_counter()
                clf = build_classifier(model_name=model_name, params=b_params, seed=draw_seed, class_weight="balanced")
                clf.fit(X_tr_arr[:, sel_idx], y_tr)
                fit_time = time.perf_counter() - t0
                t1 = time.perf_counter()
                probs = clf.predict_proba(X_te_arr[:, sel_idx])[:, 1]
                pred_time = time.perf_counter() - t1
                preds = (probs >= 0.5).astype(int)
                dm = compute_binary_metrics(y_te, preds, probs)
                dm["fit_time_sec"] = float(fit_time)
                dm["predict_time_sec"] = float(pred_time)
                draw_metrics.append(dm)

            agg = aggregate_fold_metrics(draw_metrics)
            flat_metrics = {k: v["mean"] for k, v in agg.items() if isinstance(v, dict) and "mean" in v}
            flat_std = {f"{k}_std": v["std"] for k, v in agg.items() if isinstance(v, dict) and "std" in v}
            result = {
                "exp_id": exp_id,
                "model": model_name,
                "selector": selector_name,
                "k_spec": str(k_spec),
                "n_random_draws": int(n_random_draws),
                "metrics": flat_metrics,
                "metrics_std": flat_std,
                "draw_metrics": draw_metrics,
            }

    with open(ckpt_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result
