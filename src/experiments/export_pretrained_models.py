"""
Exports and verifies a compact, curated bundle of 9 winning flagship models
under ``models/pretrained/`` plus ``models/pretrained/manifest.json``.

Uses cached hyperparameters and exact leak-free preprocessing pipelines so
external users and reviewers can load models and run deterministic inference on
held-out splits or external cohorts in seconds without multi-day CV reruns.

Note on PriorLabs TabPFN licensing:
  TabPFN v2 and TabPFN-3.5 are gated prior-data fitted foundation models whose
  weights are fetched at runtime via ``TABPFN_TOKEN`` under PriorLabs' license
  and are intentionally NOT redistributed in this repository.
"""

from __future__ import annotations

import torch  # noqa: F401 - ensure PyTorch DLL initialization precedes NumPy/SciPy on Windows

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import EXPERIMENTS_DIR, GLOBAL_SEED, PROJECT_ROOT
from src.data.annotations import load_annotation_mapping, load_shared_gene_vocabulary
from src.data.io import load_dataset
from src.features.collapser import ProbeCollapser
from src.models.deep_cv import _rank_features, _select_inner_torch_config
from src.models.deep_mlp import (
    RegularizedMLP,
    fine_tune_mlp_fold,
    predict_mlp_proba,
    pretrain_mlp_backbone,
    refit_finetuned_mlp_full,
    refit_mlp_full,
)
from src.models.ft_transformer import FTTransformer, predict_ft_proba, refit_ft_full, release_cuda_memory
from src.models.metrics import compute_binary_metrics
from src.models.nested_cv import _precompute_inner_folds, build_full_pipeline, separate_features_and_labels
from src.models.transfer import _build_transfer_gene_pipeline, apply_sample_scaler, prepare_cohort_genes
from src.models.transformers import Log2Transform, OptionalStandardScaler

PRETRAINED_DIR: Path = PROJECT_ROOT / "models" / "pretrained"
MANIFEST_PATH: Path = PRETRAINED_DIR / "manifest.json"

TABPFN_LICENSING_NOTE = (
    "TabPFN v2 and TabPFN-3.5 (Hollmann et al., Nature 2025) are gated tabular foundation models "
    "governed by the PriorLabs license. Their model weights are NOT redistributed in this repository; "
    "instead, users fetch them directly from PriorLabs at runtime using a personal TABPFN_TOKEN "
    "in `.env` (see README.md)."
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_cached_params(rel_path: str) -> Dict[str, Any]:
    path = EXPERIMENTS_DIR / rel_path
    if not path.exists():
        raise FileNotFoundError(f"Missing cached experiment JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _save_torch_bundle(bundle: Dict[str, Any], out_path: Path) -> None:
    """Moves state_dict tensors strictly to CPU before serializing for portable loading."""
    cpu_state = {k: v.detach().cpu() for k, v in bundle["state_dict"].items()}
    payload = dict(bundle)
    payload["state_dict"] = cpu_state
    torch.save(payload, out_path)


def _collapse_to_selected_genes(
    X_probes: pd.DataFrame,
    selected_genes: Sequence[str],
    mapping_df: Optional[pd.DataFrame],
    target_genes: Sequence[str],
    selected_probes: Optional[Dict[str, str]] = None,
    is_linear: bool = True,
) -> pd.DataFrame:
    """Deterministically projects a probe or gene DataFrame onto exact target columns."""
    cols = set(X_probes.columns)
    if all(g in cols for g in selected_genes):
        X_df = X_probes.loc[:, list(selected_genes)].copy()
        if is_linear:
            X_df = Log2Transform(apply=True).fit_transform(X_df)
        return X_df

    if selected_probes:
        # Fast exact projection using train-selected probe per gene (zero test leakage)
        data = {g: X_probes[selected_probes[g]].to_numpy(dtype=float) for g in selected_genes}
        X_df = pd.DataFrame(data, index=X_probes.index)
        if is_linear:
            X_df = Log2Transform(apply=True).fit_transform(X_df)
        return X_df

    # Mean aggregation over mapping_df into shared target_genes
    assert mapping_df is not None
    col = ProbeCollapser(mapping_df=mapping_df, strategy="mean", target_genes=target_genes)
    col.fit(X_probes)
    X_genes = col.transform(X_probes)
    if is_linear:
        X_genes = Log2Transform(apply=True).fit_transform(X_genes)
    return X_genes


def predict_from_checkpoint(
    entry: Dict[str, Any],
    df_target_probes: pd.DataFrame,
    mapping_df: Optional[pd.DataFrame],
    shared_genes: Sequence[str],
    is_linear_target: bool,
    pretrained_dir: Path = PRETRAINED_DIR,
) -> Tuple[np.ndarray, np.ndarray]:
    """Loads any saved flagship model (.joblib or .pt) and predicts (y_pred, y_prob AML)."""
    model_path = pretrained_dir / entry["filename"]
    X_raw, _ = separate_features_and_labels(df_target_probes)

    if entry["format"] == "joblib":
        pipe = joblib.load(model_path)
        if entry["scaler_mode"] == "none":
            # Full Golub probe pipeline already includes ProbeCollapser + Log2 + Scaler
            probs = pipe.predict_proba(X_raw)[:, 1]
        else:
            # Cross-platform pipeline expects shared 5,428-gene space after cohort-native log2
            X_genes, _ = prepare_cohort_genes(df_target_probes, mapping_df, shared_genes, is_linear=is_linear_target)
            probs = pipe.predict_proba(X_genes)[:, 1]
        return (probs >= 0.5).astype(int), np.asarray(probs, dtype=float)

    if entry["format"] == "pt":
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        sel_genes: List[str] = ckpt["selected_genes"]
        scaler_mode: str = ckpt["scaler_mode"]

        if scaler_mode == "none":
            X_sub = _collapse_to_selected_genes(
                X_probes=X_raw,
                selected_genes=sel_genes,
                mapping_df=mapping_df,
                target_genes=shared_genes,
                selected_probes=ckpt.get("selected_probes"),
                is_linear=is_linear_target,
            )
            X_arr = X_sub.to_numpy(dtype=np.float32)
        else:
            X_genes, _ = prepare_cohort_genes(df_target_probes, mapping_df, shared_genes, is_linear=is_linear_target)
            X_sc = apply_sample_scaler(X_genes, scaler_mode=scaler_mode)
            X_arr = X_sc.loc[:, sel_genes].to_numpy(dtype=np.float32)

        mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
        scale = np.asarray(ckpt["scaler_scale"], dtype=np.float32)
        X_norm = (X_arr - mean) / scale

        if ckpt["model_type"] == "mlp":
            model = RegularizedMLP(
                in_features=len(sel_genes),
                hidden_dims=tuple(ckpt["arch_kwargs"]["hidden_dims"]),
                dropout=float(ckpt["arch_kwargs"]["dropout"]),
            )
            model.load_state_dict(ckpt["state_dict"])
            probs = predict_mlp_proba(model, X_norm, device="cpu")
        elif ckpt["model_type"] == "ft_transformer":
            model = FTTransformer(
                in_features=len(sel_genes),
                d_token=int(ckpt["arch_kwargs"]["d_token"]),
                n_layers=int(ckpt["arch_kwargs"]["n_layers"]),
                n_heads=int(ckpt["arch_kwargs"]["n_heads"]),
                dropout=float(ckpt["arch_kwargs"]["dropout"]),
            )
            model.load_state_dict(ckpt["state_dict"])
            probs = predict_ft_proba(model, X_norm, device="cpu")
        else:
            raise ValueError(f"Unsupported checkpoint model_type '{ckpt['model_type']}'.")
        return (probs >= 0.5).astype(int), np.asarray(probs, dtype=float)

    raise ValueError(f"Unsupported format '{entry['format']}'.")


def _round_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    keys = ("accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc")
    return {k: round(float(metrics[k]), 5) for k in keys if k in metrics}


def export_all_pretrained_models(
    out_dir: Path = PRETRAINED_DIR,
    seed: int = GLOBAL_SEED,
    device: str = "auto",
) -> Path:
    """Refits and serializes all 9 curated flagship models using cached parameters."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    df_golub_tr = load_dataset("golub", level="probes", split="train")
    df_golub_te = load_dataset("golub", level="probes", split="test")
    df_golub_full = load_dataset("golub", level="probes", split="full")
    df_gse = load_dataset("gse51082", level="probes")
    df_mile = load_dataset("mile", level="probes")

    map_golub = load_annotation_mapping("golub")
    map_gse = load_annotation_mapping("gse51082")
    map_mile = load_annotation_mapping("mile")
    shared_genes = load_shared_gene_vocabulary()

    X_tr38, y_tr38_s = separate_features_and_labels(df_golub_tr)
    y_tr38 = y_tr38_s.to_numpy(dtype=int)
    _, y_te34_s = separate_features_and_labels(df_golub_te)
    y_te34 = y_te34_s.to_numpy(dtype=int)

    entries: List[Dict[str, Any]] = []

    def _register_file(meta: Dict[str, Any]) -> None:
        fpath = out_dir / meta["filename"]
        meta["size_bytes"] = int(fpath.stat().st_size)
        meta["sha256"] = _sha256_file(fpath)
        entries.append(meta)

    # ------------------------------------------------------------------
    # 1-3: Golub 38/34 Classical Flagships (LogReg, SVM, Random Forest)
    # ------------------------------------------------------------------
    classical_specs = [
        ("golub38_logreg_mi_k50", "logreg", "mi", 50, "golub_fixed/golub_fixed38_34__logreg__mi__k_50.json"),
        ("golub38_svm_mi_k50", "svm", "mi", 50, "golub_fixed/golub_fixed38_34__svm__mi__k_50.json"),
        ("golub38_rf_anova_k50", "rf", "anova", 50, "golub_fixed/golub_fixed38_34__rf__anova__k_50.json"),
    ]
    for model_id, mname, sel_name, k_val, cache_rel in classical_specs:
        cached = _load_cached_params(cache_rel)
        params = dict(cached["best_params"])
        pipe = build_full_pipeline(
            model_name=mname,
            selector_name=sel_name,
            k=k_val,
            params=params,
            mapping_df=map_golub,
            target_genes=shared_genes,
            is_linear=True,
            seed=seed,
        )
        pipe.fit(X_tr38, y_tr38)
        fname = f"{model_id}.joblib"
        joblib.dump(pipe, out_dir / fname, compress=3)

        meta = {
            "id": model_id,
            "filename": fname,
            "format": "joblib",
            "model": mname,
            "train_cohort": "golub_train_38",
            "eval_targets": ["golub_test_34"],
            "scaler_mode": "none",
            "selector": sel_name,
            "k": k_val,
            "best_params": params,
            "verified_metrics": {},
        }
        pred, prob = predict_from_checkpoint(meta, df_golub_te, map_golub, shared_genes, True, out_dir)
        meta["verified_metrics"]["golub_test_34"] = _round_metrics(compute_binary_metrics(y_te34, pred, prob))
        _register_file(meta)
        print(f"[+] Exported {fname} -> golub_test_34 BalAcc={meta['verified_metrics']['golub_test_34']['balanced_accuracy']:.4f}")

    # ------------------------------------------------------------------
    # 4-5: Golub 38/34 Deep & Transformer Flagships (MLP, FT-Transformer)
    # ------------------------------------------------------------------
    golub_pre = Pipeline(
        [
            ("collapse", ProbeCollapser(mapping_df=map_golub, strategy="max_variance", target_genes=shared_genes)),
            ("log2", Log2Transform(apply=True)),
            ("scaler", OptionalStandardScaler(enabled=True)),
        ]
    )
    X_tr38_df = golub_pre.fit_transform(X_tr38, y_tr38)
    X_tr38_arr = X_tr38_df.to_numpy(dtype=np.float32)
    gene_names_38 = list(X_tr38_df.columns)
    scaler_step = golub_pre.named_steps["scaler"].scaler_
    collapser_step = golub_pre.named_steps["collapse"]

    torch_fixed_specs = [
        ("golub38_mlp_mi_k50", "mlp", "mi", 50),
        ("golub38_ft_transformer_anova_k50", "ft_transformer", "anova", 50),
    ]
    for model_id, mname, sel_name, k_val in torch_fixed_specs:
        inner_folds = _precompute_inner_folds(
            X_outer_train=X_tr38,
            y_outer_train=y_tr38,
            inner_cv_seed=seed,
            selector_name=sel_name,
            mapping_df=map_golub,
            target_genes=shared_genes,
            is_linear=True,
            collapse_strategy="max_variance",
            use_scaling=True,
            n_inner_splits=5,
            compute_rankings=True,
        )
        best_params, best_k, best_ep, _ = _select_inner_torch_config(
            inner_folds, mname, [k_val], seed=seed, device=device
        )
        order = _rank_features(X_tr38_arr, y_tr38, selector_name=sel_name, seed=seed)
        sel_idx = np.sort(order[:best_k])
        sel_genes = [gene_names_38[i] for i in sel_idx]
        sel_probes = {g: str(collapser_step.selected_probes_[g]) for g in sel_genes}

        if mname == "mlp":
            fitted, _ = refit_mlp_full(X_tr38_arr[:, sel_idx], y_tr38, best_params, n_epochs=best_ep, seed=seed, device=device)
            arch_kwargs = {"hidden_dims": list(best_params["hidden_dims"]), "dropout": float(best_params["dropout"])}
        else:
            fitted, _ = refit_ft_full(X_tr38_arr[:, sel_idx], y_tr38, best_params, n_epochs=best_ep, seed=seed, device=device)
            arch_kwargs = {
                "d_token": int(best_params["d_token"]),
                "n_layers": int(best_params["n_layers"]),
                "n_heads": int(best_params.get("n_heads", 4)),
                "dropout": float(best_params["dropout"]),
            }

        fname = f"{model_id}.pt"
        _save_torch_bundle(
            {
                "model_type": mname,
                "state_dict": fitted.state_dict(),
                "arch_kwargs": arch_kwargs,
                "selected_genes": sel_genes,
                "selected_probes": sel_probes,
                "scaler_mode": "none",
                "scaler_mean": scaler_step.mean_[sel_idx].astype(np.float32),
                "scaler_scale": np.where(scaler_step.scale_[sel_idx] == 0, 1.0, scaler_step.scale_[sel_idx]).astype(np.float32),
                "best_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in best_params.items()},
                "selected_epochs": int(best_ep),
            },
            out_dir / fname,
        )
        del fitted
        release_cuda_memory()

        meta = {
            "id": model_id,
            "filename": fname,
            "format": "pt",
            "model": mname,
            "train_cohort": "golub_train_38",
            "eval_targets": ["golub_test_34"],
            "scaler_mode": "none",
            "selector": sel_name,
            "k": int(best_k),
            "best_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in best_params.items()},
            "selected_epochs": int(best_ep),
            "verified_metrics": {},
        }
        pred, prob = predict_from_checkpoint(meta, df_golub_te, map_golub, shared_genes, True, out_dir)
        meta["verified_metrics"]["golub_test_34"] = _round_metrics(compute_binary_metrics(y_te34, pred, prob))
        _register_file(meta)
        print(f"[+] Exported {fname} -> golub_test_34 BalAcc={meta['verified_metrics']['golub_test_34']['balanced_accuracy']:.4f}")

    # ------------------------------------------------------------------
    # Shared gene-space preparation for 4 Cross-Platform Flagships
    # ------------------------------------------------------------------
    X_mile_genes, y_mile = prepare_cohort_genes(df_mile, map_mile, shared_genes, is_linear=False)
    X_golub_genes, y_golub_full = prepare_cohort_genes(df_golub_full, map_golub, shared_genes, is_linear=True)
    X_gse_genes, y_gse = prepare_cohort_genes(df_gse, map_gse, shared_genes, is_linear=False)
    X_g38_genes, _ = prepare_cohort_genes(df_golub_tr, map_golub, shared_genes, is_linear=True)
    X_g34_genes, _ = prepare_cohort_genes(df_golub_te, map_golub, shared_genes, is_linear=True)

    # 6. MILE -> External SVM (per_sample_rank, mi, k_auto=5428)
    svm_cache = _load_cached_params("transfer/xfer__mile_to_golub__per_sample_rank__svm__mi__k_auto.json")
    svm_pipe = _build_transfer_gene_pipeline(
        scaler_mode="per_sample_rank",
        model_name="svm",
        selector_name="mi",
        k=int(svm_cache["selected_k"]),
        params=dict(svm_cache["best_params"]),
        seed=seed,
    )
    svm_pipe.fit(X_mile_genes, y_mile)
    fname6 = "mile_to_external_svm_mi_kauto_rank.joblib"
    joblib.dump(svm_pipe, out_dir / fname6, compress=3)
    meta6 = {
        "id": "mile_to_external_svm_mi_kauto_rank",
        "filename": fname6,
        "format": "joblib",
        "model": "svm",
        "train_cohort": "mile",
        "eval_targets": ["golub", "gse51082"],
        "scaler_mode": "per_sample_rank",
        "selector": "mi",
        "k": int(svm_cache["selected_k"]),
        "best_params": dict(svm_cache["best_params"]),
        "verified_metrics": {},
    }
    for tname, df_t, map_t, y_t, is_lin in [
        ("golub", df_golub_full, map_golub, y_golub_full, True),
        ("gse51082", df_gse, map_gse, y_gse, False),
    ]:
        p, pr = predict_from_checkpoint(meta6, df_t, map_t, shared_genes, is_lin, out_dir)
        meta6["verified_metrics"][tname] = _round_metrics(compute_binary_metrics(y_t, p, pr))
    _register_file(meta6)
    print(f"[+] Exported {fname6} -> Golub={meta6['verified_metrics']['golub']['balanced_accuracy']:.4f}, GSE={meta6['verified_metrics']['gse51082']['balanced_accuracy']:.4f}")

    # 7. Golub -> External LogReg (per_sample_rank, mi, k=500)
    lr_cache = _load_cached_params("transfer/xfer__golub_to_mile__per_sample_rank__logreg__mi__k_500.json")
    lr_pipe = _build_transfer_gene_pipeline(
        scaler_mode="per_sample_rank",
        model_name="logreg",
        selector_name="mi",
        k=int(lr_cache["selected_k"]),
        params=dict(lr_cache["best_params"]),
        seed=seed,
    )
    lr_pipe.fit(X_golub_genes, y_golub_full)
    fname7 = "golub_to_external_logreg_mi_k500_rank.joblib"
    joblib.dump(lr_pipe, out_dir / fname7, compress=3)
    meta7 = {
        "id": "golub_to_external_logreg_mi_k500_rank",
        "filename": fname7,
        "format": "joblib",
        "model": "logreg",
        "train_cohort": "golub",
        "eval_targets": ["gse51082", "mile"],
        "scaler_mode": "per_sample_rank",
        "selector": "mi",
        "k": int(lr_cache["selected_k"]),
        "best_params": dict(lr_cache["best_params"]),
        "verified_metrics": {},
    }
    for tname, df_t, map_t, y_t, is_lin in [
        ("gse51082", df_gse, map_gse, y_gse, False),
        ("mile", df_mile, map_mile, y_mile, False),
    ]:
        p, pr = predict_from_checkpoint(meta7, df_t, map_t, shared_genes, is_lin, out_dir)
        meta7["verified_metrics"][tname] = _round_metrics(compute_binary_metrics(y_t, p, pr))
    _register_file(meta7)
    print(f"[+] Exported {fname7} -> GSE={meta7['verified_metrics']['gse51082']['balanced_accuracy']:.4f}, MILE={meta7['verified_metrics']['mile']['balanced_accuracy']:.4f}")

    # 8. MILE -> External Zero-Shot MLP Backbone (per_sample_rank, anova, k=5428)
    X_mile_rank = apply_sample_scaler(X_mile_genes, scaler_mode="per_sample_rank")
    mile_gene_scaler = OptionalStandardScaler(enabled=True)
    X_mile_arr = np.asarray(mile_gene_scaler.fit_transform(X_mile_rank), dtype=np.float32)
    sc_mile = mile_gene_scaler.scaler_
    src_inner_5428 = _precompute_inner_folds(
        X_outer_train=X_mile_rank,
        y_outer_train=y_mile,
        inner_cv_seed=seed,
        selector_name="anova",
        mapping_df=None,
        target_genes=None,
        is_linear=False,
        collapse_strategy="none",
        use_scaling=True,
        n_inner_splits=5,
        compute_rankings=True,
    )
    mlp_src_params, mlp_src_k, _, _ = _select_inner_torch_config(src_inner_5428, "mlp", [5428], seed=seed, device=device)
    mile_order_5428 = _rank_features(X_mile_arr, y_mile, selector_name="anova", seed=seed)
    idx_5428 = np.sort(mile_order_5428[:mlp_src_k])
    genes_5428 = [list(X_mile_rank.columns)[i] for i in idx_5428]
    pre_5428 = pretrain_mlp_backbone(X_mile_arr[:, idx_5428], y_mile, mlp_src_params, seed=seed, device=device)
    fname8 = "mile_to_external_mlp_anova_k5428_rank.pt"
    _save_torch_bundle(
        {
            "model_type": "mlp",
            "state_dict": pre_5428["state_dict"],
            "arch_kwargs": {"hidden_dims": list(mlp_src_params["hidden_dims"]), "dropout": float(mlp_src_params["dropout"])},
            "selected_genes": genes_5428,
            "scaler_mode": "per_sample_rank",
            "scaler_mean": sc_mile.mean_[idx_5428].astype(np.float32),
            "scaler_scale": np.where(sc_mile.scale_[idx_5428] == 0, 1.0, sc_mile.scale_[idx_5428]).astype(np.float32),
            "best_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in mlp_src_params.items()},
        },
        out_dir / fname8,
    )
    del pre_5428
    release_cuda_memory()

    meta8 = {
        "id": "mile_to_external_mlp_anova_k5428_rank",
        "filename": fname8,
        "format": "pt",
        "model": "mlp",
        "train_cohort": "mile",
        "eval_targets": ["golub", "gse51082"],
        "scaler_mode": "per_sample_rank",
        "selector": "anova",
        "k": int(mlp_src_k),
        "best_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in mlp_src_params.items()},
        "verified_metrics": {},
    }
    for tname, df_t, map_t, y_t, is_lin in [
        ("golub", df_golub_full, map_golub, y_golub_full, True),
        ("gse51082", df_gse, map_gse, y_gse, False),
    ]:
        p, pr = predict_from_checkpoint(meta8, df_t, map_t, shared_genes, is_lin, out_dir)
        meta8["verified_metrics"][tname] = _round_metrics(compute_binary_metrics(y_t, p, pr))
    _register_file(meta8)
    print(f"[+] Exported {fname8} -> Golub={meta8['verified_metrics']['golub']['balanced_accuracy']:.4f}, GSE={meta8['verified_metrics']['gse51082']['balanced_accuracy']:.4f}")

    # 9. MILE-Pretrained -> Golub-Train-38 Fine-Tuned MLP (per_sample_rank, anova, k=50)
    src_inner_50 = _precompute_inner_folds(
        X_outer_train=X_mile_rank,
        y_outer_train=y_mile,
        inner_cv_seed=seed,
        selector_name="anova",
        mapping_df=None,
        target_genes=None,
        is_linear=False,
        collapse_strategy="none",
        use_scaling=True,
        n_inner_splits=5,
        compute_rankings=True,
    )
    ft_src_params, ft_src_k, _, _ = _select_inner_torch_config(src_inner_50, "mlp", [50], seed=seed, device=device)
    idx_50 = np.sort(_rank_features(X_mile_arr, y_mile, selector_name="anova", seed=seed)[:ft_src_k])
    genes_50 = [list(X_mile_rank.columns)[i] for i in idx_50]
    pre_50 = pretrain_mlp_backbone(X_mile_arr[:, idx_50], y_mile, ft_src_params, seed=seed, device=device)

    X_g38_sc = apply_sample_scaler(X_g38_genes, scaler_mode="per_sample_rank")
    X_g38_proj = np.asarray(mile_gene_scaler.transform(X_g38_sc), dtype=np.float32)[:, idx_50]
    skf_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    best_obj, best_ft_lr, best_ft_ep = -np.inf, 2e-4, 24
    for ft_lr in (1e-4, 3e-4):
        aucs_in, losses_in, eps_in = [], [], []
        for in_i, (itr, ival) in enumerate(skf_in.split(X_g38_proj, y_tr38)):
            fres = fine_tune_mlp_fold(
                pre_50["state_dict"], ft_src_params,
                X_g38_proj[itr], y_tr38[itr], X_g38_proj[ival], y_tr38[ival],
                ft_lr=ft_lr, warmup_epochs=8, max_epochs=70, patience=12,
                seed=seed + in_i, device=device,
            )
            vp = np.clip(fres["val_probs"], 1e-7, 1.0 - 1e-7)
            aucs_in.append(float(roc_auc_score(y_tr38[ival], vp)) if len(np.unique(y_tr38[ival])) == 2 else 0.5)
            losses_in.append(float(log_loss(y_tr38[ival], vp, labels=[0, 1])))
            eps_in.append(int(fres["best_epoch"]))
        obj = float(np.mean(aucs_in)) - 1e-4 * min(float(np.mean(losses_in)), 10.0)
        if obj > best_obj:
            best_obj, best_ft_lr, best_ft_ep = obj, ft_lr, max(12, int(round(float(np.median(eps_in)))))

    ft_model = refit_finetuned_mlp_full(
        pre_50["state_dict"], ft_src_params, X_g38_proj, y_tr38,
        ft_lr=best_ft_lr, warmup_epochs=8, n_epochs=best_ft_ep,
        seed=seed, device=device,
    )
    fname9 = "mile_to_golub_finetuned_mlp_anova_k50_rank.pt"
    _save_torch_bundle(
        {
            "model_type": "mlp",
            "state_dict": ft_model.state_dict(),
            "arch_kwargs": {"hidden_dims": list(ft_src_params["hidden_dims"]), "dropout": float(ft_src_params["dropout"])},
            "selected_genes": genes_50,
            "scaler_mode": "per_sample_rank",
            "scaler_mean": sc_mile.mean_[idx_50].astype(np.float32),
            "scaler_scale": np.where(sc_mile.scale_[idx_50] == 0, 1.0, sc_mile.scale_[idx_50]).astype(np.float32),
            "best_params": {
                "backbone": {k: (list(v) if isinstance(v, tuple) else v) for k, v in ft_src_params.items()},
                "ft_lr": best_ft_lr,
                "epochs": best_ft_ep,
            },
        },
        out_dir / fname9,
    )
    del ft_model, pre_50
    release_cuda_memory()

    meta9 = {
        "id": "mile_to_golub_finetuned_mlp_anova_k50_rank",
        "filename": fname9,
        "format": "pt",
        "model": "mlp_finetuned",
        "train_cohort": "mile -> golub_train_38",
        "eval_targets": ["golub_test_34"],
        "scaler_mode": "per_sample_rank",
        "selector": "anova",
        "k": int(ft_src_k),
        "best_params": {"ft_lr": best_ft_lr, "epochs": best_ft_ep},
        "verified_metrics": {},
    }
    p, pr = predict_from_checkpoint(meta9, df_golub_te, map_golub, shared_genes, True, out_dir)
    meta9["verified_metrics"]["golub_test_34"] = _round_metrics(compute_binary_metrics(y_te34, p, pr))
    _register_file(meta9)
    print(f"[+] Exported {fname9} -> golub_test_34 BalAcc={meta9['verified_metrics']['golub_test_34']['balanced_accuracy']:.4f}")

    manifest_path = out_dir / "manifest.json"
    total_mb = sum(e["size_bytes"] for e in entries) / (1024 * 1024)
    manifest = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "export_wall_sec": round(time.perf_counter() - t_all, 2),
        "total_size_mb": round(total_mb, 3),
        "tabpfn_licensing_note": TABPFN_LICENSING_NOTE,
        "models": entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {manifest_path} ({len(entries)} models, {total_mb:.2f} MB total)")
    return manifest_path


def verify_pretrained_models(
    pretrained_dir: Path = PRETRAINED_DIR,
    run_inference: bool = True,
    tol: float = 1e-3,
) -> Tuple[bool, List[str]]:
    """
    Verifies SHA-256 hashes of all manifest checkpoints and, when processed datasets are
    available, reloads each checkpoint and confirms held-out Balanced Accuracy & ROC-AUC.
    """
    manifest_path = pretrained_dir / "manifest.json"
    if not manifest_path.exists():
        return False, [f"Missing manifest: {manifest_path}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    msgs: List[str] = []

    for entry in manifest.get("models", []):
        fpath = pretrained_dir / entry["filename"]
        if not fpath.exists():
            return False, msgs + [f"MISSING checkpoint: {fpath}"]
        actual_sha = _sha256_file(fpath)
        if actual_sha != entry["sha256"]:
            return False, msgs + [f"SHA256 mismatch for {entry['filename']}"]

    if not run_inference:
        msgs.append(f"SHA-256 verified for {len(manifest['models'])} checkpoints (inference skipped).")
        return True, msgs

    # Check if processed data is available locally
    try:
        df_golub_te = load_dataset("golub", level="probes", split="test")
        df_golub_full = load_dataset("golub", level="probes", split="full")
        df_gse = load_dataset("gse51082", level="probes")
        df_mile = load_dataset("mile", level="probes")
        map_golub = load_annotation_mapping("golub")
        map_gse = load_annotation_mapping("gse51082")
        map_mile = load_annotation_mapping("mile")
        shared_genes = load_shared_gene_vocabulary()
    except FileNotFoundError:
        msgs.append(
            f"SHA-256 verified for all {len(manifest['models'])} checkpoints "
            "(processed datasets not present locally; live inference skipped)."
        )
        return True, msgs

    cohort_lookup = {
        "golub_test_34": (df_golub_te, map_golub, True),
        "golub": (df_golub_full, map_golub, True),
        "gse51082": (df_gse, map_gse, False),
        "mile": (df_mile, map_mile, False),
    }

    for entry in manifest["models"]:
        for tname, expected in entry["verified_metrics"].items():
            df_t, map_t, is_lin = cohort_lookup[tname]
            _, y_s = separate_features_and_labels(df_t)
            y_true = y_s.to_numpy(dtype=int)
            y_pred, y_prob = predict_from_checkpoint(entry, df_t, map_t, shared_genes, is_lin, pretrained_dir)
            m = compute_binary_metrics(y_true, y_pred, y_prob)
            diff_bal = abs(float(m["balanced_accuracy"]) - float(expected["balanced_accuracy"]))
            diff_auc = abs(float(m["roc_auc"]) - float(expected["roc_auc"]))
            if diff_bal > tol or diff_auc > tol:
                return False, msgs + [
                    f"Metric mismatch for {entry['id']} on {tname}: "
                    f"got BalAcc={m['balanced_accuracy']:.5f} AUC={m['roc_auc']:.5f}, "
                    f"expected {expected['balanced_accuracy']:.5f} / {expected['roc_auc']:.5f}"
                ]
            msgs.append(
                f"OK {entry['id']} [{tname}]: BalAcc={m['balanced_accuracy']:.4f}, ROC-AUC={m['roc_auc']:.4f}"
            )
    return True, msgs


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and verify curated flagship pretrained models.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify SHA-256 and held-out metrics.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    if not args.verify_only:
        export_all_pretrained_models(device=args.device)

    ok, messages = verify_pretrained_models(run_inference=True)
    for m in messages:
        print(" ", m)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
