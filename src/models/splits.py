"""
Deterministic repeated stratified outer cross-validation split generator.
Persists exact outer fold indices and sample IDs so classical ML, deep learning,
and transformer models evaluate on identical test partitions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.config import CV_SEEDS, EXPERIMENTS_DIR


def get_repeated_stratified_splits(
    y: np.ndarray | Sequence[int],
    n_splits: int = 5,
    seeds: Sequence[int] = CV_SEEDS,
) -> List[Dict[str, Any]]:
    """
    Generates repeated stratified k-fold split indices.
    Default: 5 seeds x 5 folds = 25 outer test evaluations.
    """
    y_arr = np.asarray(y)
    indices = np.arange(len(y_arr))
    splits: List[Dict[str, Any]] = []
    fold_id = 0

    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(indices, y_arr)):
            splits.append(
                {
                    "fold_id": fold_id,
                    "seed": int(seed),
                    "fold": int(fold_idx),
                    "train_idx": [int(i) for i in train_idx],
                    "test_idx": [int(i) for i in test_idx],
                }
            )
            fold_id += 1

    return splits


def save_or_load_outer_splits(
    cohort: str,
    y: np.ndarray | Sequence[int],
    sample_ids: Sequence[str],
    n_splits: int = 5,
    seeds: Sequence[int] = CV_SEEDS,
    out_dir: Path = EXPERIMENTS_DIR / "splits",
    force: bool = False,
) -> List[Dict[str, Any]]:
    """
    Loads persisted outer CV splits if matching cohort/sample_ids/seeds,
    otherwise generates and persists deterministic splits to JSON.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    split_path = out_dir / f"{cohort}_outer_splits.json"
    sample_id_list = [str(s) for s in sample_ids]
    y_list = [int(v) for v in y]
    seed_list = [int(s) for s in seeds]

    if not force and split_path.exists():
        with open(split_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if (
            payload.get("sample_ids") == sample_id_list
            and payload.get("seeds") == seed_list
            and payload.get("n_splits") == n_splits
            and payload.get("y") == y_list
        ):
            return list(payload["splits"])

    splits = get_repeated_stratified_splits(y=y_list, n_splits=n_splits, seeds=seed_list)
    for sp in splits:
        sp["train_sample_ids"] = [sample_id_list[i] for i in sp["train_idx"]]
        sp["test_sample_ids"] = [sample_id_list[i] for i in sp["test_idx"]]

    payload = {
        "cohort": cohort,
        "n_samples": len(sample_id_list),
        "n_splits": n_splits,
        "seeds": seed_list,
        "sample_ids": sample_id_list,
        "y": y_list,
        "splits": splits,
    }
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return splits
