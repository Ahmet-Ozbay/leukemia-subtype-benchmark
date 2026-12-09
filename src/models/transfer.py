"""
Zero-shot bidirectional cross-platform transfer engine across Golub, GSE51082,
and MILE on the 5,428 shared HUGO gene vocabulary.

Strictly guarantees zero target-cohort leakage:
1. Patient-local probe collapsing via ProbeCollapser(strategy='mean', target_genes=shared_5428).
2. Cohort-native log transformation (log2 only on linear Golub; pass-through on RMA/DQN3).
3. Patient-level / source-only scaling before feature selection:
   - 'source_zscore': source-fitted gene StandardScaler projected onto target.
   - 'per_sample_zscore': row-wise patient z-score + source-fitted gene StandardScaler.
   - 'per_sample_rank': row-wise normal quantile rank + source-fitted gene StandardScaler.
4. Inner 5-fold CV hyperparameter / k tuning strictly on source cohort.
5. Target evaluation using 1,000-resample stratified bootstrap 95% CIs and paired tests.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src.config import EXPERIMENTS_DIR, K_GRID_SUBSET
from src.features.collapser import ProbeCollapser
from src.models.classifiers import build_classifier, get_compact_grid
from src.models.metrics import compute_binary_metrics
from src.models.nested_cv import (
    _evaluate_inner_folds,
    _precompute_inner_folds,
    _tune_with_optuna,
    separate_features_and_labels,
)
from src.models.transformers import (
    DeterministicMISelector,
    Log2Transform,
    OptionalStandardScaler,
    PerSampleRankTransformer,
    PerSampleStandardScaler,
    RandomGeneSelector,
    SafeANOVAFeatureSelector,
)

COHORT_SPECS: Dict[str, Dict[str, Any]] = {
    "golub": {"is_linear": True},
    "gse51082": {"is_linear": False},
    "mile": {"is_linear": False},
}

TRANSFER_SCALERS: Tuple[str, ...] = (
    "source_zscore",
    "per_sample_zscore",
    "per_sample_rank",
)

TRANSFER_K_GRID: Tuple[Union[int, str], ...] = (15, 50, 500, 5428, "auto")

DIRECTED_PAIRS: List[Tuple[str, str]] = [
    ("golub", "gse51082"),
    ("gse51082", "golub"),
    ("golub", "mile"),
    ("mile", "golub"),
    ("gse51082", "mile"),
    ("mile", "gse51082"),
]

TRANSFER_BOOTSTRAP_METRICS: Tuple[str, ...] = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "roc_auc",
    "pr_auc",
)


def prepare_cohort_genes(
    df_probes: pd.DataFrame,
    mapping_df: Optional[pd.DataFrame],
    target_genes: Optional[Sequence[str]],
    is_linear: bool,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Converts raw probe matrix to shared HUGO gene space using patient-local
    mean collapsing and cohort-native log2 transform (zero cohort-wide stats).
    """
    X_probes, y_series = separate_features_and_labels(df_probes)
    y_arr = y_series.to_numpy(dtype=int)

    steps: List[Tuple[str, Any]] = []
    if mapping_df is not None:
        steps.append(
            (
                "collapse",
                ProbeCollapser(
                    mapping_df=mapping_df,
                    strategy="mean",
                    target_genes=target_genes,
                ),
            )
        )
    steps.append(("log2", Log2Transform(apply=is_linear)))
    pre = Pipeline(steps)
    X_genes = pre.fit_transform(X_probes, y_arr)
    if not isinstance(X_genes, pd.DataFrame):
        cols = list(target_genes) if target_genes is not None else [f"g{i}" for i in range(X_genes.shape[1])]
        X_genes = pd.DataFrame(X_genes, index=X_probes.index, columns=cols)
    return X_genes, y_arr


def _make_sample_scaler_step(scaler_mode: str) -> Any:
    """Returns stateless sample-level scaling transformer (or pass-through)."""
    if scaler_mode == "source_zscore":
        return OptionalStandardScaler(enabled=False)
    if scaler_mode == "per_sample_zscore":
        return PerSampleStandardScaler()
    if scaler_mode == "per_sample_rank":
        return PerSampleRankTransformer(output_distribution="normal")
    raise ValueError(f"Unknown scaler_mode '{scaler_mode}'. Expected one of {TRANSFER_SCALERS}.")


def apply_sample_scaler(X_df: pd.DataFrame, scaler_mode: str) -> pd.DataFrame:
    """Applies patient-local row-wise scaling across the full shared gene vocabulary."""
    transformer = _make_sample_scaler_step(scaler_mode)
    return transformer.fit_transform(X_df)


def _stratified_bootstrap_indices(
    y_true: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Generates stratified bootstrap index matrix of shape (n_resamples, n_samples)."""
    y_arr = np.asarray(y_true, dtype=int)
    idx0 = np.where(y_arr == 0)[0]
    idx1 = np.where(y_arr == 1)[0]
    if len(idx0) == 0 or len(idx1) == 0:
        raise ValueError("Stratified bootstrap requires both classes 0 and 1.")

    rng = np.random.RandomState(int(seed))
    s0 = rng.choice(idx0, size=(int(n_resamples), len(idx0)), replace=True)
    s1 = rng.choice(idx1, size=(int(n_resamples), len(idx1)), replace=True)
    return np.concatenate([s0, s1], axis=1)


def bootstrap_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes exact point estimates and 1,000-resample stratified bootstrap
    95% percentile CIs on unseen target predictions.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    y_pr = np.asarray(y_prob, dtype=float)

    point = compute_binary_metrics(y_t, y_p, y_pr)
    boot_idx = _stratified_bootstrap_indices(y_t, n_resamples=n_resamples, seed=seed)

    samples: Dict[str, List[float]] = {m: [] for m in TRANSFER_BOOTSTRAP_METRICS}
    for row_idx in boot_idx:
        bm = compute_binary_metrics(y_t[row_idx], y_p[row_idx], y_pr[row_idx])
        for m in TRANSFER_BOOTSTRAP_METRICS:
            samples[m].append(float(bm[m]))

    out: Dict[str, Any] = {}
    for m, val in point.items():
        if m in samples:
            arr = np.asarray(samples[m], dtype=float)
            out[m] = {
                "point": float(val),
                "boot_mean": float(np.mean(arr)),
                "boot_std": float(np.std(arr, ddof=1)),
                "ci95_low": float(np.percentile(arr, 2.5)),
                "ci95_high": float(np.percentile(arr, 97.5)),
            }
        else:
            out[m] = val
    return out


def _fast_paired_boot_metrics(y_t: np.ndarray, y_p: np.ndarray, y_pr: np.ndarray) -> Dict[str, float]:
    """Exact NumPy/SciPy equivalent of compute_binary_metrics for balanced_accuracy, f1, roc_auc."""
    pos_mask = y_t == 1
    neg_mask = ~pos_mask
    n_pos = int(np.sum(pos_mask))
    n_neg = int(len(y_t) - n_pos)

    tp = int(np.sum(y_p[pos_mask] == 1)) if n_pos > 0 else 0
    fn = n_pos - tp
    tn = int(np.sum(y_p[neg_mask] == 0)) if n_neg > 0 else 0
    fp = n_neg - tn

    tpr = (tp / n_pos) if n_pos > 0 else 0.0
    tnr = (tn / n_neg) if n_neg > 0 else 0.0
    bal_acc = 0.5 * (tpr + tnr) if (n_pos > 0 and n_neg > 0) else (tpr or tnr)
    denom_f1 = 2 * tp + fp + fn
    f1 = (2.0 * tp / denom_f1) if denom_f1 > 0 else 0.0

    if n_pos > 0 and n_neg > 0:
        ranks = rankdata(y_pr, method="average")
        u1 = float(np.sum(ranks[pos_mask])) - 0.5 * n_pos * (n_pos + 1)
        auc = u1 / float(n_pos * n_neg)
    else:
        auc = 0.5

    return {"balanced_accuracy": float(bal_acc), "roc_auc": float(auc), "f1": float(f1)}


def paired_scaler_bootstrap_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    prob_a: np.ndarray,
    pred_b: np.ndarray,
    prob_b: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Paired stratified bootstrap hypothesis test comparing two transfer scalers
    (A - B) evaluated on the identical target cohort samples.
    """
    y_t = np.asarray(y_true, dtype=int)
    pa, pra = np.asarray(pred_a, dtype=int), np.asarray(prob_a, dtype=float)
    pb, prb = np.asarray(pred_b, dtype=int), np.asarray(prob_b, dtype=float)

    point_a = _fast_paired_boot_metrics(y_t, pa, pra)
    point_b = _fast_paired_boot_metrics(y_t, pb, prb)
    boot_idx = _stratified_bootstrap_indices(y_t, n_resamples=n_resamples, seed=seed)

    results: Dict[str, Dict[str, float]] = {}
    metrics_to_test = ("balanced_accuracy", "roc_auc", "f1")
    diffs: Dict[str, List[float]] = {m: [] for m in metrics_to_test}

    for row_idx in boot_idx:
        yb = y_t[row_idx]
        ma = _fast_paired_boot_metrics(yb, pa[row_idx], pra[row_idx])
        mb = _fast_paired_boot_metrics(yb, pb[row_idx], prb[row_idx])
        for m in metrics_to_test:
            diffs[m].append(float(ma[m] - mb[m]))

    for m in metrics_to_test:
        arr = np.asarray(diffs[m], dtype=float)
        point_diff = float(point_a[m] - point_b[m])
        if np.allclose(arr, 0.0):
            p_val = 1.0
        else:
            p_le = (np.sum(arr <= 0.0) + 1.0) / (len(arr) + 1.0)
            p_ge = (np.sum(arr >= 0.0) + 1.0) / (len(arr) + 1.0)
            p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))
        results[m] = {
            "mean_a": float(point_a[m]),
            "mean_b": float(point_b[m]),
            "diff_point": point_diff,
            "diff_boot_mean": float(np.mean(arr)),
            "ci95_low": float(np.percentile(arr, 2.5)),
            "ci95_high": float(np.percentile(arr, 97.5)),
            "p_value": p_val,
        }
    return results


def _build_transfer_gene_pipeline(
    scaler_mode: str,
    model_name: str,
    selector_name: str,
    k: int,
    params: Dict[str, Any],
    seed: int,
    fast_solver: bool = False,
) -> Pipeline:
    """
    Constructs leak-free sklearn Pipeline operating on shared HUGO gene DataFrame:
    SampleScaler -> SourceStandardScaler -> FeatureSelector -> Classifier
    """
    sample_step = _make_sample_scaler_step(scaler_mode)
    gene_scaler = OptionalStandardScaler(enabled=True)

    if selector_name in ("anova", "all_features"):
        sel = SafeANOVAFeatureSelector(k=int(k))
    elif selector_name == "mi":
        sel = DeterministicMISelector(k=int(k), random_state=int(seed))
    elif selector_name == "random":
        sel = RandomGeneSelector(k=int(k), random_state=int(seed))
    else:
        raise ValueError(f"Unknown selector_name '{selector_name}'.")

    clf = build_classifier(
        model_name=model_name,
        params=params,
        seed=seed,
        class_weight="balanced",
        fast_solver=fast_solver,
    )

    return Pipeline(
        [
            ("sample_scaler", sample_step),
            ("gene_scaler", gene_scaler),
            ("selector", sel),
            ("clf", clf),
        ]
    )


def fit_source_transfer_model(
    source_cohort: str,
    X_source_genes: pd.DataFrame,
    y_source: np.ndarray,
    scaler_mode: str,
    model_name: str,
    selector_name: str,
    k_spec: Union[int, str],
    seed: int = 42,
    n_trials: int = 30,
    n_random_draws: int = 30,
    n_inner_splits: int = 5,
    cache_dir: Optional[Path] = None,
    force_cache: bool = False,
    fast_solver: bool = False,
) -> Dict[str, Any]:
    """
    Tunes hyperparameters (and Auto-k) strictly via inner 5-fold CV on the
    source cohort under the requested transfer scaler, returning fitted pipeline(s).
    """
    X_scaled_src = apply_sample_scaler(X_source_genes, scaler_mode=scaler_mode)
    cache_prefix = f"xfer_{source_cohort}_{scaler_mode}"

    if selector_name != "random":
        inner_folds = _precompute_inner_folds(
            X_outer_train=X_scaled_src,
            y_outer_train=y_source,
            inner_cv_seed=seed,
            selector_name=selector_name,
            mapping_df=None,
            target_genes=None,
            is_linear=False,
            collapse_strategy="none",
            use_scaling=True,
            n_inner_splits=n_inner_splits,
            compute_rankings=True,
            cache_dir=cache_dir,
            cache_prefix=cache_prefix,
            fold_id=0,
            force_cache=force_cache,
        )
        best_params, best_k, trial_history = _tune_with_optuna(
            inner_folds=inner_folds,
            model_name=model_name,
            k_spec=k_spec,
            n_trials=n_trials,
            sampler_seed=seed,
            class_weight="balanced",
            use_smote=False,
            k_candidates=TRANSFER_K_GRID[:-1] if k_spec == "auto" else K_GRID_SUBSET,
            fast_solver=fast_solver,
        )
        pipe = _build_transfer_gene_pipeline(
            scaler_mode=scaler_mode,
            model_name=model_name,
            selector_name=selector_name,
            k=best_k,
            params=best_params,
            seed=seed,
            fast_solver=fast_solver,
        )
        t0 = time.perf_counter()
        pipe.fit(X_source_genes, y_source)
        fit_time = time.perf_counter() - t0
        selected_genes = list(pipe.named_steps["selector"].selected_genes_)

        return {
            "source_cohort": source_cohort,
            "scaler_mode": scaler_mode,
            "model_name": model_name,
            "selector_name": selector_name,
            "k_spec": str(k_spec),
            "pipelines": [pipe],
            "selected_k": int(best_k),
            "best_params": best_params,
            "selected_genes": selected_genes,
            "source_fit_sec": float(fit_time),
            "n_trials": len(trial_history),
        }

    # Monte Carlo random subset baseline on source cohort
    inner_folds = _precompute_inner_folds(
        X_outer_train=X_scaled_src,
        y_outer_train=y_source,
        inner_cv_seed=seed,
        selector_name="random",
        mapping_df=None,
        target_genes=None,
        is_linear=False,
        collapse_strategy="none",
        use_scaling=True,
        n_inner_splits=n_inner_splits,
        compute_rankings=False,
        cache_dir=cache_dir,
        cache_prefix=cache_prefix,
        fold_id=0,
        force_cache=force_cache,
    )
    compact_grid = get_compact_grid(model_name, compact_mode="streamlined")
    p_dim = X_source_genes.shape[1]
    k_val = min(int(k_spec), p_dim)
    pipelines: List[Pipeline] = []
    t0 = time.perf_counter()

    for draw_idx in range(int(n_random_draws)):
        draw_seed = seed * 1000 + draw_idx
        perm = np.random.RandomState(draw_seed).permutation(p_dim)

        best_obj = -np.inf
        best_params = compact_grid[0]
        for cand_params in compact_grid:
            obj, _, _ = _evaluate_inner_folds(
                inner_folds=inner_folds,
                model_name=model_name,
                params=cand_params,
                k=k_val,
                seed=draw_seed,
                class_weight="balanced",
                use_smote=False,
                custom_order=perm,
                fast_solver=fast_solver,
            )
            if obj > best_obj:
                best_obj = obj
                best_params = cand_params

        fit_params = dict(best_params)
        if model_name == "rf":
            fit_params["n_estimators"] = 200
        # Build RandomGeneSelector matched cleanly to draw_seed permutation
        pipe = _build_transfer_gene_pipeline(
            scaler_mode=scaler_mode,
            model_name=model_name,
            selector_name="random",
            k=k_val,
            params=fit_params,
            seed=draw_seed,
            fast_solver=fast_solver,
        )
        pipe.fit(X_source_genes, y_source)
        pipelines.append(pipe)

    fit_time = time.perf_counter() - t0
    return {
        "source_cohort": source_cohort,
        "scaler_mode": scaler_mode,
        "model_name": model_name,
        "selector_name": selector_name,
        "k_spec": str(k_spec),
        "pipelines": pipelines,
        "selected_k": int(k_val),
        "best_params": {},
        "selected_genes": [],
        "source_fit_sec": float(fit_time),
        "n_trials": len(compact_grid),
    }


def evaluate_zero_shot_target(
    fitted_bundle: Dict[str, Any],
    target_cohort: str,
    X_target_genes: pd.DataFrame,
    y_target: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
    checkpoint_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Evaluates a fitted source pipeline zero-shot on an unseen target cohort with
    1,000-resample stratified bootstrap 95% CIs and atomic checkpointing.
    """
    src = fitted_bundle["source_cohort"]
    scaler_mode = fitted_bundle["scaler_mode"]
    model_name = fitted_bundle["model_name"]
    selector_name = fitted_bundle["selector_name"]
    k_spec = fitted_bundle["k_spec"]
    pipelines: List[Pipeline] = fitted_bundle["pipelines"]

    exp_id = f"xfer__{src}_to_{target_cohort}__{scaler_mode}__{model_name}__{selector_name}__k_{k_spec}"
    ckpt_base = checkpoint_dir or (EXPERIMENTS_DIR / "transfer")
    ckpt_base.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_base / f"{exp_id}.json"

    t0 = time.perf_counter()
    if len(pipelines) == 1:
        y_prob = pipelines[0].predict_proba(X_target_genes)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        pred_time = time.perf_counter() - t0
        boot = bootstrap_binary_metrics(y_target, y_pred, y_prob, n_resamples=n_bootstrap, seed=seed)
        draw_bal_std = 0.0
        draw_auc_std = 0.0
    else:
        draw_probs = np.vstack([p.predict_proba(X_target_genes)[:, 1] for p in pipelines])
        draw_preds = (draw_probs >= 0.5).astype(int)
        pred_time = time.perf_counter() - t0

        draw_metrics = [
            compute_binary_metrics(y_target, draw_preds[i], draw_probs[i])
            for i in range(len(pipelines))
        ]
        draw_bal_std = float(np.std([dm["balanced_accuracy"] for dm in draw_metrics], ddof=1))
        draw_auc_std = float(np.std([dm["roc_auc"] for dm in draw_metrics], ddof=1))

        # Mean probability across M random draws for bootstrap CI & paired tests
        y_prob = np.mean(draw_probs, axis=0)
        y_pred = (y_prob >= 0.5).astype(int)
        boot = bootstrap_binary_metrics(y_target, y_pred, y_prob, n_resamples=n_bootstrap, seed=seed)
        # Keep point estimate as exact mean across the M individual random draws
        for m_key in TRANSFER_BOOTSTRAP_METRICS:
            boot[m_key]["point"] = float(np.mean([dm[m_key] for dm in draw_metrics]))

    record = {
        "exp_id": exp_id,
        "source_cohort": src,
        "target_cohort": target_cohort,
        "scaler_mode": scaler_mode,
        "model": model_name,
        "selector": selector_name,
        "k_spec": str(k_spec),
        "selected_k": int(fitted_bundle["selected_k"]),
        "n_source_fit_sec": float(fitted_bundle["source_fit_sec"]),
        "predict_time_sec": float(pred_time),
        "draw_bal_acc_std": draw_bal_std,
        "draw_roc_auc_std": draw_auc_std,
        "best_params": fitted_bundle["best_params"],
        "selected_genes": fitted_bundle["selected_genes"],
        "metrics": boot,
        "y_true": [int(v) for v in y_target],
        "y_pred": [int(v) for v in y_pred],
        "y_prob": [float(v) for v in y_prob],
    }

    tmp_path = ckpt_path.with_suffix(f".tmp.{os.getpid()}.json")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        os.replace(tmp_path, ckpt_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return record
