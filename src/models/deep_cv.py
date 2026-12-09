"""
Phase 4 Deep Learning (B1) & Transformer / Foundation Model (B2) Evaluation Engine.

Guarantees 100% outer-fold parity with Phases 2-3 (via outputs/experiments/splits/),
zero data leakage (fold-internal probe collapsing, log2, StandardScaler, feature ranking,
and inner-CV early stopping / k tuning), atomic per-experiment JSON checkpoints, and
head-to-head paired statistical testing against classical baselines.
"""

from __future__ import annotations

import copy
import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import EXPERIMENTS_DIR, K_GRID, K_GRID_SUBSET
from src.features.collapser import ProbeCollapser
from src.models.deep_mlp import (
    MLP_PARAM_GRID,
    fine_tune_mlp_fold,
    predict_mlp_proba,
    pretrain_mlp_backbone,
    refit_finetuned_mlp_full,
    refit_mlp_full,
    train_mlp_fold,
)
from src.models.ft_transformer import (
    FT_PARAM_GRID,
    predict_ft_proba,
    refit_ft_full,
    release_cuda_memory,
    train_ft_fold,
)
from src.models.interpretability import compute_biomarker_recovery, compute_jaccard_stability
from src.models.metrics import aggregate_fold_metrics, apply_holm_bonferroni, compute_binary_metrics, nadeau_bengio_ttest
from src.models.nested_cv import (
    _precompute_inner_folds,
    _rank_features,
    separate_features_and_labels,
)
from src.models.tabpfn_wrapper import fit_predict_tabpfn
from src.models.transfer import (
    COHORT_SPECS,
    DIRECTED_PAIRS,
    TRANSFER_SCALERS,
    apply_sample_scaler,
    bootstrap_binary_metrics,
    paired_scaler_bootstrap_test,
    prepare_cohort_genes,
)
from src.models.transformers import Log2Transform, OptionalStandardScaler


DEEP_MODELS = ("mlp", "ft_transformer", "tabpfn_v2", "tabpfn_v35")


def _atomic_json_dump(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.json")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _atomic_joblib_dump(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.joblib")
    try:
        joblib.dump(payload, tmp, compress=0)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _mean_curve_across_folds(fold_curves: List[List[Dict[str, float]]]) -> List[Dict[str, float]]:
    """Aggregates per-epoch loss curves (mean +- std across outer folds) cleanly."""
    if not fold_curves:
        return []
    max_ep = max((len(c) for c in fold_curves if c), default=0)
    if max_ep == 0:
        return []
    out: List[Dict[str, float]] = []
    for idx in range(max_ep):
        vals = [c[idx]["train_loss"] for c in fold_curves if idx < len(c) and "train_loss" in c[idx]]
        if vals:
            row: Dict[str, float] = {
                "epoch": float(idx + 1),
                "train_loss_mean": float(np.mean(vals)),
                "train_loss_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "n_folds_active": float(len(vals)),
            }
            val_losses = [c[idx]["val_loss"] for c in fold_curves if idx < len(c) and "val_loss" in c[idx]]
            if val_losses:
                row["val_loss_mean"] = float(np.mean(val_losses))
                row["val_loss_std"] = float(np.std(val_losses, ddof=1)) if len(val_losses) > 1 else 0.0
            out.append(row)
    return out


def _get_outer_fold_arrays(
    cohort: str,
    fold_spec: Dict[str, Any],
    X_full: pd.DataFrame,
    y_full: np.ndarray,
    mapping_df: Optional[pd.DataFrame],
    target_genes: Optional[Sequence[str]],
    is_linear: bool,
    cache_dir: Optional[Path],
    force_cache: bool = False,
) -> Dict[str, Any]:
    """
    Computes or loads fold-isolated outer preprocessing (ProbeCollapser, Log2Transform,
    StandardScaler, and ANOVA/MI rankings fitted strictly on X_outer_train).
    """
    fold_id = int(fold_spec["fold_id"])
    outer_seed = int(fold_spec["seed"])
    outer_fold = int(fold_spec["fold"])
    cpath = (cache_dir / "_outer_cache" / f"{cohort}_fold{fold_id}.joblib") if cache_dir else None

    if cpath is not None and not force_cache and cpath.exists():
        try:
            return joblib.load(cpath)
        except Exception:
            pass

    tr_idx = fold_spec["train_idx"]
    te_idx = fold_spec["test_idx"]
    X_tr = X_full.iloc[tr_idx]
    X_te = X_full.iloc[te_idx]
    y_tr = y_full[tr_idx]
    y_te = y_full[te_idx]

    pre_steps: List[Tuple[str, Any]] = []
    if mapping_df is not None:
        pre_steps.append(
            ("collapse", ProbeCollapser(mapping_df=mapping_df, strategy="max_variance", target_genes=target_genes))
        )
    pre_steps.append(("log2", Log2Transform(apply=is_linear)))
    pre_steps.append(("scaler", OptionalStandardScaler(enabled=True)))
    pipe = Pipeline(pre_steps)

    X_tr_df = pipe.fit_transform(X_tr, y_tr)
    X_te_df = pipe.transform(X_te)
    gene_names = list(X_tr_df.columns) if isinstance(X_tr_df, pd.DataFrame) else [f"g{i}" for i in range(X_tr_df.shape[1])]
    X_tr_arr = np.asarray(X_tr_df, dtype=np.float32)
    X_te_arr = np.asarray(X_te_df, dtype=np.float32)

    rank_seed = outer_seed * 100 + outer_fold
    orders = {
        "anova": _rank_features(X_tr_arr, y_tr, selector_name="anova", seed=rank_seed),
        "mi": _rank_features(X_tr_arr, y_tr, selector_name="mi", seed=rank_seed),
        "all_features": np.arange(X_tr_arr.shape[1], dtype=int),
    }

    payload = {
        "X_tr": X_tr_arr,
        "y_tr": np.asarray(y_tr, dtype=int),
        "X_te": X_te_arr,
        "y_te": np.asarray(y_te, dtype=int),
        "gene_names": gene_names,
        "orders": orders,
    }
    if cpath is not None:
        _atomic_joblib_dump(payload, cpath)
    return payload


def _select_inner_torch_config(
    inner_folds: List[Dict[str, Any]],
    model_name: str,
    k_choices: List[int],
    seed: int,
    device: str = "auto",
) -> Tuple[Dict[str, Any], int, int, List[Dict[str, float]]]:
    """
    Tunes neural architecture & (for Auto-k) feature cardinality strictly inside inner CV.
    Returns (best_params, best_k, median_best_epoch, mean_inner_train_val_curve).
    """
    if model_name == "mlp":
        grid = MLP_PARAM_GRID
        train_fn = train_mlp_fold
    elif model_name == "ft_transformer":
        grid = FT_PARAM_GRID[:2] if (max(k_choices) >= 400 and inner_folds[0]["X_tr"].shape[0] > 400) else FT_PARAM_GRID
        train_fn = train_ft_fold
    else:
        raise ValueError(f"Unsupported PyTorch inner-CV model '{model_name}'.")

    # On very heavy MILE high-k inner sweeps, use 3 inner folds cleanly to preserve tractability
    active_inner = inner_folds
    if len(inner_folds) > 3 and max(k_choices) >= 400 and inner_folds[0]["X_tr"].shape[0] > 400:
        if model_name == "ft_transformer" or len(k_choices) > 1:
            active_inner = inner_folds[:3]

    best_obj = -np.inf
    best_cfg: Tuple[Dict[str, Any], int, int, List[Dict[str, float]]] = (dict(grid[0]), int(k_choices[0]), 40, [])

    max_ep = 65 if (len(k_choices) > 1 or model_name == "ft_transformer") else 80
    patience = 10 if (len(k_choices) > 1 or model_name == "ft_transformer") else 12
    clean_per_cand = model_name == "ft_transformer" and max(k_choices) >= 100

    for cand_k in k_choices:
        for cfg_idx, cand_params in enumerate(grid):
            aucs: List[float] = []
            losses: List[float] = []
            epochs: List[int] = []
            fold_hists: List[List[Dict[str, float]]] = []
            for f_idx, inf in enumerate(active_inner):
                p = inf["X_tr"].shape[1]
                k_eff = min(int(cand_k), p)
                idx = inf["order"][:k_eff]
                fold_res = train_fn(
                    X_tr=inf["X_tr"][:, idx],
                    y_tr=inf["y_tr"],
                    X_val=inf["X_val"][:, idx],
                    y_val=inf["y_val"],
                    params=cand_params,
                    seed=seed + cfg_idx * 31 + f_idx,
                    max_epochs=max_ep,
                    patience=patience,
                    device=device,
                )
                vp = np.clip(fold_res["val_probs"], 1e-7, 1.0 - 1e-7)
                yv = np.asarray(inf["y_val"], dtype=int)
                auc = float(roc_auc_score(yv, vp)) if len(np.unique(yv)) == 2 else 0.5
                ll = float(log_loss(yv, vp, labels=[0, 1]))
                aucs.append(auc)
                losses.append(ll)
                epochs.append(int(fold_res["best_epoch"]))
                fold_hists.append(list(fold_res.get("history", [])))
                del fold_res
            if clean_per_cand:
                release_cuda_memory()

            obj = float(np.mean(aucs)) - 1e-4 * min(float(np.mean(losses)), 10.0)
            if obj > best_obj:
                best_obj = obj
                med_ep = max(12, int(round(float(np.median(epochs)))))
                best_curve = [
                    {"epoch": float(row["epoch"]), "train_loss": float(row["train_loss_mean"]), "val_loss": float(row["val_loss_mean"])}
                    for row in _mean_curve_across_folds(fold_hists)
                    if "val_loss_mean" in row
                ]
                best_cfg = (dict(cand_params), int(cand_k), med_ep, best_curve)

    release_cuda_memory()
    return best_cfg


def _select_inner_tabpfn_k(
    inner_folds: List[Dict[str, Any]],
    version: str,
    k_choices: List[int],
    seed: int,
    n_inner_estimators: int = 4,
    device: str = "auto",
) -> int:
    """Selects optimal feature budget k strictly inside inner CV for TabPFN."""
    best_obj = -np.inf
    best_k = int(k_choices[0])

    for cand_k in k_choices:
        aucs: List[float] = []
        losses: List[float] = []
        use_v35_large = version == "v3.5" and int(cand_k) >= 400 and inner_folds[0]["X_tr"].shape[0] > 400
        active_folds = inner_folds[:3] if (use_v35_large and len(inner_folds) > 3) else inner_folds
        for f_idx, inf in enumerate(active_folds):
            p = inf["X_tr"].shape[1]
            k_eff = min(int(cand_k), p)
            idx = inf["order"][:k_eff]
            n_est = 1 if (version == "v3.5" and k_eff >= 400 and inf["X_tr"].shape[0] > 400) else n_inner_estimators
            _, vp, _, _ = fit_predict_tabpfn(
                X_tr=inf["X_tr"][:, idx],
                y_tr=inf["y_tr"],
                X_te=inf["X_val"][:, idx],
                version=version,
                n_estimators=n_est,
                seed=seed + f_idx,
                device=device,
            )
            vp_c = np.clip(vp, 1e-7, 1.0 - 1e-7)
            yv = np.asarray(inf["y_val"], dtype=int)
            auc = float(roc_auc_score(yv, vp_c)) if len(np.unique(yv)) == 2 else 0.5
            ll = float(log_loss(yv, vp_c, labels=[0, 1]))
            aucs.append(auc)
            losses.append(ll)

        obj = float(np.mean(aucs)) - 1e-4 * min(float(np.mean(losses)), 10.0)
        if obj > best_obj:
            best_obj = obj
            best_k = int(cand_k)
    return best_k


def _serialize_params(params: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in params.items():
        out[k] = list(v) if isinstance(v, tuple) else v
    return out


def run_deep_nested_cv(
    cohort: str,
    df_probes: pd.DataFrame,
    outer_splits: List[Dict[str, Any]],
    model_name: str,
    selector_name: str,
    k_spec: Union[int, str],
    mapping_df: Optional[pd.DataFrame],
    target_genes: Optional[Sequence[str]],
    is_linear: bool = False,
    n_inner_splits: int = 5,
    tabpfn_n_estimators: int = 8,
    device: str = "auto",
    checkpoint_dir: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Runs 5x5 repeated stratified nested CV for one Phase 4 model on exact persisted outer splits.
    Saves atomic per-experiment JSON checkpoints matching Phase 2-3 schema.
    """
    if model_name not in DEEP_MODELS:
        raise ValueError(f"Unknown Phase 4 model '{model_name}'. Expected one of {DEEP_MODELS}.")

    k_label = str(k_spec)
    exp_id = f"{cohort}__{model_name}__{selector_name}__k_{k_label}"
    ckpt_base = checkpoint_dir or (EXPERIMENTS_DIR / "deep")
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
    inner_cache_dir = EXPERIMENTS_DIR / cohort / "_inner_cache"

    t_start = time.perf_counter()
    fold_results: List[Dict[str, Any]] = []

    for sp in outer_splits:
        fold_id = int(sp["fold_id"])
        outer_seed = int(sp["seed"])
        outer_fold = int(sp["fold"])
        inner_cv_seed = outer_seed * 100 + outer_fold
        test_ids = [sample_ids[i] for i in sp["test_idx"]]

        outer_arrs = _get_outer_fold_arrays(
            cohort=cohort,
            fold_spec=sp,
            X_full=X_full,
            y_full=y_full,
            mapping_df=mapping_df,
            target_genes=target_genes,
            is_linear=is_linear,
            cache_dir=ckpt_base,
            force_cache=force,
        )
        X_tr_full = outer_arrs["X_tr"]
        y_tr_full = outer_arrs["y_tr"]
        X_te_full = outer_arrs["X_te"]
        y_te_full = outer_arrs["y_te"]
        gene_names = outer_arrs["gene_names"]
        p_dim = X_tr_full.shape[1]

        if selector_name == "all_features":
            k_cands = [p_dim]
        elif k_spec == "auto":
            cand_src = K_GRID if model_name == "mlp" else K_GRID_SUBSET
            k_cands = [kv for kv in cand_src if kv <= p_dim]
        else:
            k_cands = [min(int(k_spec), p_dim)]

        needs_inner = (len(k_cands) > 1) or (model_name in ("mlp", "ft_transformer"))
        inner_folds = (
            _precompute_inner_folds(
                X_outer_train=X_full.iloc[sp["train_idx"]],
                y_outer_train=y_tr_full,
                inner_cv_seed=inner_cv_seed,
                selector_name=selector_name,
                mapping_df=mapping_df,
                target_genes=target_genes,
                is_linear=is_linear,
                collapse_strategy="max_variance",
                use_scaling=True,
                n_inner_splits=n_inner_splits,
                compute_rankings=(selector_name != "random"),
                cache_dir=inner_cache_dir,
                cache_prefix=cohort,
                fold_id=fold_id,
                force_cache=False,
            )
            if needs_inner
            else []
        )

        best_params: Dict[str, Any] = {}
        loss_curve: List[Dict[str, float]] = []

        if model_name in ("mlp", "ft_transformer"):
            best_params, best_k, best_ep, inner_curve = _select_inner_torch_config(
                inner_folds=inner_folds,
                model_name=model_name,
                k_choices=k_cands,
                seed=inner_cv_seed,
                device=device,
            )
            k_eff = min(best_k, p_dim)
            sel_idx = np.sort(outer_arrs["orders"][selector_name][:k_eff])
            X_tr_k = X_tr_full[:, sel_idx]
            X_te_k = X_te_full[:, sel_idx]

            t0 = time.perf_counter()
            if model_name == "mlp":
                fitted, _ = refit_mlp_full(X_tr_k, y_tr_full, best_params, n_epochs=best_ep, seed=inner_cv_seed, device=device)
                fit_time = time.perf_counter() - t0
                t1 = time.perf_counter()
                y_prob = predict_mlp_proba(fitted, X_te_k, device=device)
                pred_time = time.perf_counter() - t1
            else:
                fitted, _ = refit_ft_full(X_tr_k, y_tr_full, best_params, n_epochs=best_ep, seed=inner_cv_seed, device=device)
                fit_time = time.perf_counter() - t0
                t1 = time.perf_counter()
                y_prob = predict_ft_proba(fitted, X_te_k, device=device)
                pred_time = time.perf_counter() - t1
            loss_curve = inner_curve
            y_pred = (y_prob >= 0.5).astype(int)
            best_params["selected_epochs"] = int(best_ep)
            del fitted
            release_cuda_memory()
        else:
            version = "v2" if model_name == "tabpfn_v2" else "v3.5"
            if len(k_cands) > 1:
                best_k = _select_inner_tabpfn_k(
                    inner_folds=inner_folds,
                    version=version,
                    k_choices=k_cands,
                    seed=inner_cv_seed,
                    n_inner_estimators=min(4, tabpfn_n_estimators),
                    device=device,
                )
            else:
                best_k = k_cands[0]
            k_eff = min(best_k, p_dim)
            sel_idx = np.sort(outer_arrs["orders"][selector_name][:k_eff])
            n_est_outer = (
                min(4, tabpfn_n_estimators)
                if (version == "v3.5" and k_eff >= 400 and X_tr_full.shape[0] > 400)
                else tabpfn_n_estimators
            )
            y_pred, y_prob, fit_time, pred_time = fit_predict_tabpfn(
                X_tr=X_tr_full[:, sel_idx],
                y_tr=y_tr_full,
                X_te=X_te_full[:, sel_idx],
                version=version,
                n_estimators=n_est_outer,
                seed=inner_cv_seed,
                device=device,
            )
            best_params = {"version": version, "n_estimators": int(n_est_outer)}

        metrics = compute_binary_metrics(y_te_full, y_pred, y_prob)
        metrics["fit_time_sec"] = float(fit_time)
        metrics["predict_time_sec"] = float(pred_time)
        selected_genes = [gene_names[i] for i in sel_idx]

        fold_results.append(
            {
                "fold_id": fold_id,
                "seed": outer_seed,
                "fold": outer_fold,
                "test_sample_ids": test_ids,
                "y_true": [int(v) for v in y_te_full],
                "y_pred": [int(v) for v in y_pred],
                "y_prob": [float(v) for v in y_prob],
                "metrics": metrics,
                "best_params": _serialize_params(best_params),
                "selected_k": int(best_k),
                "selected_genes": selected_genes,
                "loss_history": loss_curve,
            }
        )

    fold_results.sort(key=lambda d: int(d["fold_id"]))
    total_wall_sec = time.perf_counter() - t_start
    summary = aggregate_fold_metrics([f["metrics"] for f in fold_results])

    result = {
        "exp_id": exp_id,
        "config": {
            "cohort": cohort,
            "model": model_name,
            "selector": selector_name,
            "k_spec": k_label,
            "is_linear": is_linear,
            "n_outer_folds": len(outer_splits),
            "n_inner_splits": n_inner_splits,
        },
        "total_wall_sec": float(total_wall_sec),
        "summary": summary,
        "folds": fold_results,
    }
    _atomic_json_dump(result, ckpt_path)
    return result


def run_deep_fixed_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_name: str,
    selector_name: str,
    k_spec: Union[int, str],
    mapping_df: Optional[pd.DataFrame],
    target_genes: Optional[Sequence[str]],
    is_linear: bool = True,
    seed: int = 42,
    n_inner_splits: int = 5,
    tabpfn_n_estimators: int = 8,
    device: str = "auto",
    checkpoint_dir: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Evaluates Phase 4 model on historical Golub 38 train / 34 test fixed split."""
    exp_id = f"golub_fixed38_34__{model_name}__{selector_name}__k_{k_spec}"
    ckpt_base = checkpoint_dir or (EXPERIMENTS_DIR / "deep_fixed")
    ckpt_base.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_base / f"{exp_id}.json"

    if not force and ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            return json.load(f)

    X_tr, y_tr_s = separate_features_and_labels(train_df)
    X_te, y_te_s = separate_features_and_labels(test_df)
    y_tr = y_tr_s.to_numpy(dtype=int)
    y_te = y_te_s.to_numpy(dtype=int)

    pre_steps: List[Tuple[str, Any]] = []
    if mapping_df is not None:
        pre_steps.append(("collapse", ProbeCollapser(mapping_df=mapping_df, strategy="max_variance", target_genes=target_genes)))
    pre_steps.append(("log2", Log2Transform(apply=is_linear)))
    pre_steps.append(("scaler", OptionalStandardScaler(enabled=True)))
    pipe = Pipeline(pre_steps)
    X_tr_df = pipe.fit_transform(X_tr, y_tr)
    X_te_df = pipe.transform(X_te)
    gene_names = list(X_tr_df.columns) if isinstance(X_tr_df, pd.DataFrame) else [f"g{i}" for i in range(X_tr_df.shape[1])]
    X_tr_arr = np.asarray(X_tr_df, dtype=np.float32)
    X_te_arr = np.asarray(X_te_df, dtype=np.float32)
    p_dim = X_tr_arr.shape[1]

    cand_src = K_GRID if model_name == "mlp" else K_GRID_SUBSET
    k_cands = [kv for kv in cand_src if kv <= p_dim] if k_spec == "auto" else [min(int(k_spec), p_dim)]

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
    outer_order = _rank_features(X_tr_arr, y_tr, selector_name=selector_name, seed=seed)

    if model_name in ("mlp", "ft_transformer"):
        best_params, best_k, best_ep, _ = _select_inner_torch_config(inner_folds, model_name, k_cands, seed=seed, device=device)
        sel_idx = np.sort(outer_order[: min(best_k, p_dim)])
        t0 = time.perf_counter()
        if model_name == "mlp":
            fitted, _ = refit_mlp_full(X_tr_arr[:, sel_idx], y_tr, best_params, n_epochs=best_ep, seed=seed, device=device)
            fit_time = time.perf_counter() - t0
            t1 = time.perf_counter()
            y_prob = predict_mlp_proba(fitted, X_te_arr[:, sel_idx], device=device)
            pred_time = time.perf_counter() - t1
        else:
            fitted, _ = refit_ft_full(X_tr_arr[:, sel_idx], y_tr, best_params, n_epochs=best_ep, seed=seed, device=device)
            fit_time = time.perf_counter() - t0
            t1 = time.perf_counter()
            y_prob = predict_ft_proba(fitted, X_te_arr[:, sel_idx], device=device)
            pred_time = time.perf_counter() - t1
        y_pred = (y_prob >= 0.5).astype(int)
        del fitted
        release_cuda_memory()
    else:
        version = "v2" if model_name == "tabpfn_v2" else "v3.5"
        best_k = _select_inner_tabpfn_k(inner_folds, version, k_cands, seed=seed, device=device) if len(k_cands) > 1 else k_cands[0]
        sel_idx = np.sort(outer_order[: min(best_k, p_dim)])
        y_pred, y_prob, fit_time, pred_time = fit_predict_tabpfn(
            X_tr_arr[:, sel_idx], y_tr, X_te_arr[:, sel_idx],
            version=version, n_estimators=tabpfn_n_estimators, seed=seed, device=device,
        )
        best_params = {"version": version, "n_estimators": tabpfn_n_estimators}

    metrics = compute_binary_metrics(y_te, y_pred, y_prob)
    metrics["fit_time_sec"] = float(fit_time)
    metrics["predict_time_sec"] = float(pred_time)
    res = {
        "exp_id": exp_id,
        "config": {"split": "fixed_38_34", "model": model_name, "selector": selector_name, "k_spec": str(k_spec)},
        "metrics": metrics,
        "selected_k": int(best_k),
        "best_params": _serialize_params(best_params),
        "selected_genes": [gene_names[i] for i in sel_idx],
        "y_true": [int(v) for v in y_te],
        "y_pred": [int(v) for v in y_pred],
        "y_prob": [float(v) for v in y_prob],
    }
    _atomic_json_dump(res, ckpt_path)
    return res


def run_mlp_transfer_ablation(
    df_mile: pd.DataFrame,
    map_mile: Optional[pd.DataFrame],
    df_golub: pd.DataFrame,
    map_golub: Optional[pd.DataFrame],
    golub_splits: List[Dict[str, Any]],
    shared_genes: Sequence[str],
    scaler_mode: str = "per_sample_rank",
    selector_name: str = "anova",
    k_spec: Union[int, str] = 50,
    seed: int = 42,
    device: str = "auto",
    checkpoint_dir: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Bonus B1 MILE -> Golub Neural Transfer Ablation across identical 25 Golub outer folds.
    Compares 3 modes on sample-normalized shared 5,428-gene space:
      - 'scratch': RegularizedMLP trained from scratch inside each Golub outer-train fold.
      - 'zero_shot': MILE-pretrained MLP evaluated directly on Golub outer-test folds.
      - 'finetuned': MILE-pretrained MLP fine-tuned (head warmup + low-LR unfreeze) inside each Golub outer-train fold.
    """
    k_label = str(k_spec)
    ckpt_base = checkpoint_dir or (EXPERIMENTS_DIR / "deep_mlp_transfer")
    ckpt_base.mkdir(parents=True, exist_ok=True)
    modes = ("scratch", "zero_shot", "finetuned")
    paths = {m: ckpt_base / f"mlp_transfer__{scaler_mode}__{selector_name}__k_{k_label}__{m}.json" for m in modes}

    if not force and all(p.exists() for p in paths.values()):
        loaded = {}
        ok = True
        for m, p in paths.items():
            with open(p, "r", encoding="utf-8") as f:
                loaded[m] = json.load(f)
            if len(loaded[m].get("folds", [])) != len(golub_splits):
                ok = False
        if ok:
            return loaded

    X_mile_genes, y_mile = prepare_cohort_genes(df_mile, map_mile, shared_genes, is_linear=False)
    X_golub_genes, y_golub = prepare_cohort_genes(df_golub, map_golub, shared_genes, is_linear=True)
    sample_ids_golub = list(df_golub.index.astype(str))

    X_mile_sc = apply_sample_scaler(X_mile_genes, scaler_mode=scaler_mode)
    X_golub_sc = apply_sample_scaler(X_golub_genes, scaler_mode=scaler_mode)

    # 1. Pretrain MILE backbone cleanly on source MILE cohort
    mile_gene_scaler = OptionalStandardScaler(enabled=True)
    X_mile_arr = np.asarray(mile_gene_scaler.fit_transform(X_mile_sc), dtype=np.float32)
    p_dim = X_mile_arr.shape[1]

    if selector_name == "all_features":
        k_cands_src = [p_dim]
    elif k_spec == "auto":
        k_cands_src = [kv for kv in (15, 50, 500, 5428) if kv <= p_dim]
    else:
        k_cands_src = [min(int(k_spec), p_dim)]

    src_inner = _precompute_inner_folds(
        X_outer_train=X_mile_sc,
        y_outer_train=y_mile,
        inner_cv_seed=seed,
        selector_name=selector_name,
        mapping_df=None,
        target_genes=None,
        is_linear=False,
        collapse_strategy="none",
        use_scaling=True,
        n_inner_splits=5,
        compute_rankings=True,
    )
    src_params, src_k, _, _ = _select_inner_torch_config(src_inner, "mlp", k_cands_src, seed=seed, device=device)

    src_order = _rank_features(X_mile_arr, y_mile, selector_name=selector_name, seed=seed)
    src_sel_idx = np.sort(src_order[: min(src_k, p_dim)])
    X_mile_sub = X_mile_arr[:, src_sel_idx]

    pre_bundle = pretrain_mlp_backbone(X_mile_sub, y_mile, src_params, seed=seed, device=device)
    pretrained_state = pre_bundle["state_dict"]
    pretrained_model = pre_bundle["model"]

    # Golub projected onto identical MILE scaler + feature indices for zero-shot / fine-tuning
    X_golub_proj = np.asarray(mile_gene_scaler.transform(X_golub_sc), dtype=np.float32)[:, src_sel_idx]

    folds_by_mode: Dict[str, List[Dict[str, Any]]] = {m: [] for m in modes}

    for sp in golub_splits:
        fold_id = int(sp["fold_id"])
        outer_seed = int(sp["seed"])
        outer_fold = int(sp["fold"])
        fold_seed = outer_seed * 100 + outer_fold
        tr_idx = sp["train_idx"]
        te_idx = sp["test_idx"]
        test_ids = [sample_ids_golub[i] for i in te_idx]
        y_tr = y_golub[tr_idx]
        y_te = y_golub[te_idx]

        # A) Zero-shot MILE -> Golub (target fold unseen)
        t0 = time.perf_counter()
        prob_zs = predict_mlp_proba(pretrained_model, X_golub_proj[te_idx], device=device)
        pred_t_zs = time.perf_counter() - t0
        m_zs = compute_binary_metrics(y_te, (prob_zs >= 0.5).astype(int), prob_zs)
        m_zs["fit_time_sec"] = 0.0
        m_zs["predict_time_sec"] = float(pred_t_zs)
        folds_by_mode["zero_shot"].append(
            {
                "fold_id": fold_id,
                "seed": outer_seed,
                "fold": outer_fold,
                "test_sample_ids": test_ids,
                "y_true": [int(v) for v in y_te],
                "y_pred": [int(v >= 0.5) for v in prob_zs],
                "y_prob": [float(v) for v in prob_zs],
                "metrics": m_zs,
                "selected_k": int(src_k),
            }
        )

        # B) Fine-tuned MILE -> Golub (inner CV strictly on Golub outer-train fold)
        X_g_tr = X_golub_proj[tr_idx]
        X_g_te = X_golub_proj[te_idx]
        skf_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=fold_seed)
        best_ft_obj = -np.inf
        best_ft_lr = 2e-4
        best_ft_ep = 35
        t_ft_start = time.perf_counter()
        for ft_lr in (1e-4, 3e-4):
            aucs_in, losses_in, eps_in = [], [], []
            for in_i, (itr, ival) in enumerate(skf_in.split(X_g_tr, y_tr)):
                fres = fine_tune_mlp_fold(
                    pretrained_state, src_params,
                    X_g_tr[itr], y_tr[itr], X_g_tr[ival], y_tr[ival],
                    ft_lr=ft_lr, warmup_epochs=8, max_epochs=70, patience=12,
                    seed=fold_seed + in_i, device=device,
                )
                vp = np.clip(fres["val_probs"], 1e-7, 1.0 - 1e-7)
                aucs_in.append(float(roc_auc_score(y_tr[ival], vp)) if len(np.unique(y_tr[ival])) == 2 else 0.5)
                losses_in.append(float(log_loss(y_tr[ival], vp, labels=[0, 1])))
                eps_in.append(int(fres["best_epoch"]))
            obj = float(np.mean(aucs_in)) - 1e-4 * min(float(np.mean(losses_in)), 10.0)
            if obj > best_ft_obj:
                best_ft_obj = obj
                best_ft_lr = ft_lr
                best_ft_ep = max(12, int(round(float(np.median(eps_in)))))

        ft_model = refit_finetuned_mlp_full(
            pretrained_state, src_params, X_g_tr, y_tr,
            ft_lr=best_ft_lr, warmup_epochs=8, n_epochs=best_ft_ep,
            seed=fold_seed, device=device,
        )
        fit_t_ft = time.perf_counter() - t_ft_start
        t1 = time.perf_counter()
        prob_ft = predict_mlp_proba(ft_model, X_g_te, device=device)
        pred_t_ft = time.perf_counter() - t1
        m_ft = compute_binary_metrics(y_te, (prob_ft >= 0.5).astype(int), prob_ft)
        m_ft["fit_time_sec"] = float(fit_t_ft)
        m_ft["predict_time_sec"] = float(pred_t_ft)
        folds_by_mode["finetuned"].append(
            {
                "fold_id": fold_id,
                "seed": outer_seed,
                "fold": outer_fold,
                "test_sample_ids": test_ids,
                "y_true": [int(v) for v in y_te],
                "y_pred": [int(v >= 0.5) for v in prob_ft],
                "y_prob": [float(v) for v in prob_ft],
                "metrics": m_ft,
                "selected_k": int(src_k),
                "best_params": {"ft_lr": best_ft_lr, "epochs": best_ft_ep},
            }
        )
        del ft_model

        # C) From-scratch Golub MLP on identical sample-normalized shared genes
        X_sc_tr_df = X_golub_sc.iloc[tr_idx]
        t_sc_start = time.perf_counter()
        sc_inner = _precompute_inner_folds(
            X_outer_train=X_sc_tr_df,
            y_outer_train=y_tr,
            inner_cv_seed=fold_seed,
            selector_name=selector_name,
            mapping_df=None,
            target_genes=None,
            is_linear=False,
            collapse_strategy="none",
            use_scaling=True,
            n_inner_splits=5,
            compute_rankings=True,
        )
        sc_cands = [kv for kv in (15, 50, 500, 5428) if kv <= p_dim] if k_spec == "auto" else [min(int(k_spec), p_dim)]
        sc_params, sc_k, sc_ep, _ = _select_inner_torch_config(sc_inner, "mlp", sc_cands, seed=fold_seed, device=device)

        g_scaler = OptionalStandardScaler(enabled=True)
        X_sc_tr_arr = np.asarray(g_scaler.fit_transform(X_sc_tr_df), dtype=np.float32)
        X_sc_te_arr = np.asarray(g_scaler.transform(X_golub_sc.iloc[te_idx]), dtype=np.float32)
        g_order = _rank_features(X_sc_tr_arr, y_tr, selector_name=selector_name, seed=fold_seed)
        g_sel_idx = np.sort(g_order[: min(sc_k, p_dim)])

        sc_model, _ = refit_mlp_full(X_sc_tr_arr[:, g_sel_idx], y_tr, sc_params, n_epochs=sc_ep, seed=fold_seed, device=device)
        fit_t_sc = time.perf_counter() - t_sc_start
        t2 = time.perf_counter()
        prob_sc = predict_mlp_proba(sc_model, X_sc_te_arr[:, g_sel_idx], device=device)
        pred_t_sc = time.perf_counter() - t2
        m_sc = compute_binary_metrics(y_te, (prob_sc >= 0.5).astype(int), prob_sc)
        m_sc["fit_time_sec"] = float(fit_t_sc)
        m_sc["predict_time_sec"] = float(pred_t_sc)
        folds_by_mode["scratch"].append(
            {
                "fold_id": fold_id,
                "seed": outer_seed,
                "fold": outer_fold,
                "test_sample_ids": test_ids,
                "y_true": [int(v) for v in y_te],
                "y_pred": [int(v >= 0.5) for v in prob_sc],
                "y_prob": [float(v) for v in prob_sc],
                "metrics": m_sc,
                "selected_k": int(sc_k),
            }
        )
        del sc_model
        release_cuda_memory()

    del pretrained_model
    release_cuda_memory()

    bundles: Dict[str, Dict[str, Any]] = {}
    for m in modes:
        folds_m = sorted(folds_by_mode[m], key=lambda d: int(d["fold_id"]))
        res_m = {
            "exp_id": f"mlp_transfer__{scaler_mode}__{selector_name}__k_{k_label}__{m}",
            "config": {
                "scaler_mode": scaler_mode,
                "selector": selector_name,
                "k_spec": k_label,
                "transfer_mode": m,
                "n_outer_folds": len(golub_splits),
            },
            "summary": aggregate_fold_metrics([f["metrics"] for f in folds_m]),
            "folds": folds_m,
        }
        _atomic_json_dump(res_m, paths[m])
        bundles[m] = res_m
    return bundles


def run_deep_cross_platform_transfer(
    cohort_genes: Dict[str, pd.DataFrame],
    cohort_labels: Dict[str, np.ndarray],
    device: str = "auto",
    seed: int = 42,
    n_bootstrap: int = 1000,
    checkpoint_dir: Optional[Path] = None,
    force: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Runs 6-direction zero-shot cross-platform transfer across all 4 Phase 4 architectures
    (MLP, FT-Transformer, TabPFN v2, TabPFN-3.5) x 3 leak-free scalers x 2 selectors (ANOVA, MI).
    """
    ckpt_base = checkpoint_dir or (EXPERIMENTS_DIR / "transfer_deep")
    ckpt_base.mkdir(parents=True, exist_ok=True)
    inner_cache = ckpt_base / "_inner_cache"

    targets_by_source: Dict[str, List[str]] = {"golub": [], "gse51082": [], "mile": []}
    for src, tar in DIRECTED_PAIRS:
        targets_by_source[src].append(tar)

    model_k_specs: Dict[str, Tuple[Union[int, str], ...]] = {
        "mlp": (15, 50, 500, 5428, "auto"),
        "ft_transformer": (15, 50, 100, "auto"),
        "tabpfn_v2": (15, 50, 500, "auto"),
        "tabpfn_v35": (15, 50, 100, 500, "auto"),
    }

    records: Dict[str, Dict[str, Any]] = {}
    pre_scaled: Dict[Tuple[str, str], pd.DataFrame] = {
        (coh, sc): apply_sample_scaler(cohort_genes[coh], scaler_mode=sc)
        for coh in COHORT_SPECS
        for sc in TRANSFER_SCALERS
    }

    for src, target_list in targets_by_source.items():
        for sc in TRANSFER_SCALERS:
            X_src_sc = pre_scaled[(src, sc)]
            y_src = cohort_labels[src]
            for sel in ("anova", "mi"):
                for mname, k_list in model_k_specs.items():
                    for k_spec in k_list:
                        need_targets = [
                            tar for tar in target_list
                            if force or not (ckpt_base / f"xfer__{src}_to_{tar}__{sc}__{mname}__{sel}__k_{k_spec}.json").exists()
                        ]
                        if not need_targets:
                            for tar in target_list:
                                p = ckpt_base / f"xfer__{src}_to_{tar}__{sc}__{mname}__{sel}__k_{k_spec}.json"
                                with open(p, "r", encoding="utf-8") as f:
                                    rec = json.load(f)
                                records[rec["exp_id"]] = rec
                            continue

                        # Fit source model strictly without target cohort statistics
                        t_fit_start = time.perf_counter()
                        g_scaler = OptionalStandardScaler(enabled=True)
                        X_src_arr = np.asarray(g_scaler.fit_transform(X_src_sc), dtype=np.float32)
                        p_dim = X_src_arr.shape[1]

                        if k_spec == "auto":
                            cands_map = {
                                "mlp": [15, 50, 500, 5428],
                                "ft_transformer": [15, 50, 100],
                                "tabpfn_v2": [15, 50, 500],
                                "tabpfn_v35": [15, 50, 100, 500],
                            }
                            k_cands = [kv for kv in cands_map[mname] if kv <= p_dim]
                        else:
                            k_cands = [min(int(k_spec), p_dim)]

                        needs_inner = (len(k_cands) > 1) or (mname in ("mlp", "ft_transformer"))
                        inner_folds = (
                            _precompute_inner_folds(
                                X_outer_train=X_src_sc,
                                y_outer_train=y_src,
                                inner_cv_seed=seed,
                                selector_name=sel,
                                mapping_df=None,
                                target_genes=None,
                                is_linear=False,
                                collapse_strategy="none",
                                use_scaling=True,
                                n_inner_splits=5,
                                compute_rankings=True,
                                cache_dir=inner_cache,
                                cache_prefix=f"dxfer_{src}_{sc}",
                                fold_id=0,
                                force_cache=False,
                            )
                            if needs_inner
                            else []
                        )

                        src_order = _rank_features(X_src_arr, y_src, selector_name=sel, seed=seed)

                        fitted_torch_model = None
                        if mname in ("mlp", "ft_transformer"):
                            best_params, best_k, best_ep, _ = _select_inner_torch_config(inner_folds, mname, k_cands, seed=seed, device=device)
                            sel_idx = np.sort(src_order[: min(best_k, p_dim)])
                            if mname == "mlp":
                                fitted_torch_model, _ = refit_mlp_full(X_src_arr[:, sel_idx], y_src, best_params, n_epochs=best_ep, seed=seed, device=device)
                            else:
                                fitted_torch_model, _ = refit_ft_full(X_src_arr[:, sel_idx], y_src, best_params, n_epochs=best_ep, seed=seed, device=device)
                        else:
                            version = "v2" if mname == "tabpfn_v2" else "v3.5"
                            best_k = _select_inner_tabpfn_k(inner_folds, version, k_cands, seed=seed, device=device) if len(k_cands) > 1 else k_cands[0]
                            sel_idx = np.sort(src_order[: min(best_k, p_dim)])

                        src_fit_sec = time.perf_counter() - t_fit_start

                        for tar in target_list:
                            cpath = ckpt_base / f"xfer__{src}_to_{tar}__{sc}__{mname}__{sel}__k_{k_spec}.json"
                            if not force and cpath.exists():
                                with open(cpath, "r", encoding="utf-8") as f:
                                    rec = json.load(f)
                                records[rec["exp_id"]] = rec
                                continue

                            X_tar_sc = pre_scaled[(tar, sc)]
                            y_tar = cohort_labels[tar]
                            X_tar_arr = np.asarray(g_scaler.transform(X_tar_sc), dtype=np.float32)[:, sel_idx]

                            t_pred0 = time.perf_counter()
                            if mname == "mlp":
                                y_prob = predict_mlp_proba(fitted_torch_model, X_tar_arr, device=device)
                                y_pred = (y_prob >= 0.5).astype(int)
                                pred_sec = time.perf_counter() - t_pred0
                            elif mname == "ft_transformer":
                                y_prob = predict_ft_proba(fitted_torch_model, X_tar_arr, device=device)
                                y_pred = (y_prob >= 0.5).astype(int)
                                pred_sec = time.perf_counter() - t_pred0
                            else:
                                version = "v2" if mname == "tabpfn_v2" else "v3.5"
                                n_est = 4 if (version == "v3.5" and X_src_arr.shape[0] > 400 and len(sel_idx) >= 400) else 8
                                y_pred, y_prob, _, pred_sec = fit_predict_tabpfn(
                                    X_src_arr[:, sel_idx], y_src, X_tar_arr,
                                    version=version, n_estimators=n_est, seed=seed, device=device,
                                )

                            boot = bootstrap_binary_metrics(y_tar, y_pred, y_prob, n_resamples=n_bootstrap, seed=seed)
                            rec = {
                                "exp_id": f"xfer__{src}_to_{tar}__{sc}__{mname}__{sel}__k_{k_spec}",
                                "source_cohort": src,
                                "target_cohort": tar,
                                "scaler_mode": sc,
                                "model": mname,
                                "selector": sel,
                                "k_spec": str(k_spec),
                                "selected_k": int(best_k),
                                "n_source_fit_sec": float(src_fit_sec),
                                "predict_time_sec": float(pred_sec),
                                "metrics": boot,
                                "y_true": [int(v) for v in y_tar],
                                "y_pred": [int(v) for v in y_pred],
                                "y_prob": [float(v) for v in y_prob],
                            }
                            _atomic_json_dump(rec, cpath)
                            records[rec["exp_id"]] = rec
                            print(
                                f"    {src:8s} -> {tar:8s} | {sc:17s} | {mname:14s} | {sel:5s} | k={str(k_spec):4s} | "
                                f"BalAcc={boot['balanced_accuracy']['point']:.3f} | AUC={boot['roc_auc']['point']:.3f}"
                            )

                        if fitted_torch_model is not None:
                            del fitted_torch_model
                        release_cuda_memory()

    # Paired bootstrap scaler significance tests across k=50 and k=auto
    scaler_pairs = [
        ("per_sample_rank", "source_zscore"),
        ("per_sample_zscore", "source_zscore"),
        ("per_sample_rank", "per_sample_zscore"),
    ]
    stat_rows: List[Dict[str, Any]] = []
    for src, tar in DIRECTED_PAIRS:
        for mname in DEEP_MODELS:
            for sel in ("anova", "mi"):
                for k_val in (50, "auto"):
                    sub = {sc: records[f"xfer__{src}_to_{tar}__{sc}__{mname}__{sel}__k_{k_val}"] for sc in TRANSFER_SCALERS}
                    yt = np.asarray(sub["source_zscore"]["y_true"], dtype=int)
                    for sc_a, sc_b in scaler_pairs:
                        res_d = paired_scaler_bootstrap_test(
                            y_true=yt,
                            pred_a=sub[sc_a]["y_pred"],
                            prob_a=sub[sc_a]["y_prob"],
                            pred_b=sub[sc_b]["y_pred"],
                            prob_b=sub[sc_b]["y_prob"],
                            n_resamples=n_bootstrap,
                            seed=seed,
                        )
                        for m_name, vals in res_d.items():
                            stat_rows.append(
                                {
                                    "source_cohort": src,
                                    "target_cohort": tar,
                                    "model": mname,
                                    "selector": sel,
                                    "k_spec": str(k_val),
                                    "scaler_a": sc_a,
                                    "scaler_b": sc_b,
                                    "metric": m_name,
                                    **vals,
                                }
                            )

    return list(records.values()), stat_rows


def compute_deep_permutation_interpretability(
    cohort: str,
    df_probes: pd.DataFrame,
    outer_splits: List[Dict[str, Any]],
    model_name: str,
    selector_name: str,
    mapping_df: Optional[pd.DataFrame],
    target_genes: Optional[Sequence[str]],
    is_linear: bool = False,
    k_val: int = 50,
    n_repeats: int = 20,
    device: str = "auto",
    checkpoint_dir: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Computes out-of-sample permutation importance (20 repeats across 25 outer test folds)
    plus cross-fold Jaccard stability and canonical biomarker recovery for neural models.
    """
    exp_id = f"{cohort}__{model_name}__{selector_name}__k_{k_val}__interp"
    ckpt_base = checkpoint_dir or (EXPERIMENTS_DIR / "deep_interp")
    ckpt_base.mkdir(parents=True, exist_ok=True)
    cpath = ckpt_base / f"{exp_id}.json"

    if not force and cpath.exists():
        with open(cpath, "r", encoding="utf-8") as f:
            return json.load(f)

    # Load fitted best params/epochs per fold from main deep CV checkpoint if present
    main_ckpt = EXPERIMENTS_DIR / "deep" / f"{cohort}__{model_name}__{selector_name}__k_{k_val}.json"
    fold_params_map: Dict[int, Dict[str, Any]] = {}
    if main_ckpt.exists():
        with open(main_ckpt, "r", encoding="utf-8") as f:
            mc = json.load(f)
        for fd in mc.get("folds", []):
            bp = dict(fd.get("best_params", {}))
            if "hidden_dims" in bp and isinstance(bp["hidden_dims"], list):
                bp["hidden_dims"] = tuple(bp["hidden_dims"])
            fold_params_map[int(fd["fold_id"])] = bp

    X_full, y_series = separate_features_and_labels(df_probes)
    y_full = y_series.to_numpy(dtype=int)

    selected_sets: List[List[str]] = []
    agg_perm: Dict[str, List[float]] = {}

    for sp in outer_splits:
        fold_id = int(sp["fold_id"])
        fold_seed = int(sp["seed"]) * 100 + int(sp["fold"])
        outer_arrs = _get_outer_fold_arrays(
            cohort=cohort,
            fold_spec=sp,
            X_full=X_full,
            y_full=y_full,
            mapping_df=mapping_df,
            target_genes=target_genes,
            is_linear=is_linear,
            cache_dir=EXPERIMENTS_DIR / "deep",
            force_cache=False,
        )
        X_tr = outer_arrs["X_tr"]
        y_tr = outer_arrs["y_tr"]
        X_te = outer_arrs["X_te"]
        y_te = outer_arrs["y_te"]
        gene_names = outer_arrs["gene_names"]
        sel_idx = np.sort(outer_arrs["orders"][selector_name][: min(k_val, X_tr.shape[1])])
        sel_genes = [gene_names[i] for i in sel_idx]
        selected_sets.append(sel_genes)

        X_tr_k = X_tr[:, sel_idx]
        X_te_k = X_te[:, sel_idx]
        bp = fold_params_map.get(
            fold_id,
            MLP_PARAM_GRID[0] if model_name == "mlp" else FT_PARAM_GRID[1],
        )
        ep = int(bp.get("selected_epochs", 40))

        if model_name == "mlp":
            model, _ = refit_mlp_full(X_tr_k, y_tr, bp, n_epochs=ep, seed=fold_seed, device=device)
            pred_fn: Callable[[np.ndarray], np.ndarray] = lambda arr: predict_mlp_proba(model, arr, device=device)
        else:
            model, _ = refit_ft_full(X_tr_k, y_tr, bp, n_epochs=ep, seed=fold_seed, device=device)
            pred_fn = lambda arr: predict_ft_proba(model, arr, device=device)

        base_probs = pred_fn(X_te_k)
        base_auc = float(roc_auc_score(y_te, base_probs)) if len(np.unique(y_te)) == 2 else 0.5
        rng = np.random.RandomState(fold_seed)

        for j, gname in enumerate(sel_genes):
            drops: List[float] = []
            X_perm = X_te_k.copy()
            col_orig = X_te_k[:, j].copy()
            for _ in range(int(n_repeats)):
                X_perm[:, j] = rng.permutation(col_orig)
                p_perm = pred_fn(X_perm)
                auc_p = float(roc_auc_score(y_te, p_perm)) if len(np.unique(y_te)) == 2 else 0.5
                drops.append(base_auc - auc_p)
            X_perm[:, j] = col_orig
            agg_perm.setdefault(gname, []).append(float(np.mean(drops)))

        del model
        release_cuda_memory()

    jacc = compute_jaccard_stability(selected_sets)
    bio = compute_biomarker_recovery(selected_sets)
    ranked_genes = sorted(
        ((g, float(np.mean(v))) for g, v in agg_perm.items()),
        key=lambda kv: kv[1],
        reverse=True,
    )
    top_genes = [{"gene": g, "mean_perm_auc_drop": s} for g, s in ranked_genes[:20]]

    res = {
        "exp_id": exp_id,
        "cohort": cohort,
        "model": model_name,
        "selector": selector_name,
        "k_spec": str(k_val),
        "jaccard_mean": float(jacc["mean_jaccard"]),
        "jaccard_std": float(jacc["std_jaccard"]),
        "mean_biomarkers_per_fold": float(bio["mean_biomarkers_per_fold"]),
        "biomarker_fold_rates": {
            bm: float(vals["recovery_rate"]) for bm, vals in bio["per_biomarker"].items()
        },
        "top_genes": top_genes,
    }
    _atomic_json_dump(res, cpath)
    return res
