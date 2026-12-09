"""
Bonus B2: TabPFN v2 & TabPFN-3.5 tabular foundation model wrapper (Hollmann et al., 2025).
Loads TABPFN_TOKEN from .env for gated v3.5 weights, runs in-context inference on CUDA
with bfloat16 precision and memory-saving mode, and handles 4 GB VRAM OOM fallbacks cleanly.
"""

from __future__ import annotations

import gc
import os
import time
import warnings
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from dotenv import load_dotenv

from src.config import PROJECT_ROOT
from src.models.deep_mlp import resolve_torch_device

load_dotenv(PROJECT_ROOT / ".env", override=False)


def fit_predict_tabpfn(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    version: str = "v2",
    n_estimators: int = 8,
    seed: int = 42,
    device: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Fits and evaluates TabPFNClassifier ('v2' or 'v3.5') cleanly on fold-isolated arrays.
    Returns (y_pred, y_prob_pos, fit_time_sec, predict_time_sec).
    """
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    ver_norm = version.lower().strip()
    if ver_norm in ("v2", "tabpfn_v2"):
        mv = ModelVersion.V2
    elif ver_norm in ("v3.5", "v35", "tabpfn_v35", "3.5"):
        mv = ModelVersion.V3_5
        if not os.environ.get("TABPFN_TOKEN"):
            raise RuntimeError("TABPFN_TOKEN not found in environment/.env for TabPFN-3.5.")
    else:
        raise ValueError(f"Unsupported TabPFN version '{version}'. Expected 'v2' or 'v3.5'.")

    dev = resolve_torch_device(device)
    dev_str = "cuda" if dev.type == "cuda" else "cpu"

    X_tr_f = np.asarray(X_tr, dtype=np.float32)
    y_tr_i = np.asarray(y_tr, dtype=int)
    X_te_f = np.asarray(X_te, dtype=np.float32)

    if len(np.unique(y_tr_i)) < 2:
        raise ValueError("TabPFN training fold requires both classes.")

    need_ignore = X_tr_f.shape[0] > 1000 or X_tr_f.shape[1] > 500
    precision = "autocast" if dev.type == "cuda" else "auto"

    # TabPFN-3.5 RoPE / stage_0_2 exceeds 4 GB VRAM when total context rows >= 500 and k >= 400;
    # route cleanly to CPU upfront so CUDA allocator context is never poisoned.
    v35_large_matrix = (
        mv == ModelVersion.V3_5
        and (X_tr_f.shape[0] + X_te_f.shape[0]) >= 500
        and X_tr_f.shape[1] >= 400
    )
    if v35_large_matrix:
        n_est_cpu = max(1, min(int(n_estimators), 2))
        attempts = [
            (n_est_cpu, "fit_preprocessors", "cpu"),
            (n_est_cpu, "low_memory", "cpu"),
        ]
    else:
        attempts = [
            (int(n_estimators), "fit_preprocessors", dev_str),
            (max(2, int(n_estimators) // 2), "low_memory", dev_str),
            (2, "low_memory", dev_str),
            (2, "low_memory", "cpu"),
        ]
    # Deduplicate consecutive identical attempts
    dedup_attempts = []
    for item in attempts:
        if item not in dedup_attempts:
            dedup_attempts.append(item)

    last_err: Exception | None = None
    for n_est_try, fit_mode_try, dev_try in dedup_attempts:
        clf = None
        try:
            clf = TabPFNClassifier.create_default_for_version(
                mv,
                device=dev_try,
                n_estimators=n_est_try,
                fit_mode=fit_mode_try,
                memory_saving_mode=True,
                inference_precision=precision if dev_try == "cuda" else "auto",
                ignore_pretraining_limits=need_ignore,
                random_state=int(seed),
                show_progress_bar=False,
            )
            t0 = time.perf_counter()
            clf.fit(X_tr_f, y_tr_i)
            fit_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            probs_2d = np.asarray(clf.predict_proba(X_te_f), dtype=float)
            pred_sec = time.perf_counter() - t1

            classes = list(clf.classes_)
            pos_col = classes.index(1) if 1 in classes else -1
            y_prob = np.asarray(probs_2d[:, pos_col], dtype=float)
            y_pred = (y_prob >= 0.5).astype(int)
            return y_pred, y_prob, float(fit_sec), float(pred_sec)
        except Exception as exc:
            last_err = exc
            msg = str(exc).lower()
            is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in msg or "cuda" in msg
            if is_oom and (n_est_try, fit_mode_try, dev_try) != dedup_attempts[-1]:
                warnings.warn(
                    f"TabPFN {mv.value} CUDA OOM at n_estimators={n_est_try}, fit_mode={fit_mode_try}; retrying fallback.",
                    RuntimeWarning,
                )
                continue
            raise
        finally:
            if clf is not None:
                del clf
            gc.collect()
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    if last_err is not None:
        raise last_err
    raise RuntimeError("TabPFN execution failed unexpectedly.")
