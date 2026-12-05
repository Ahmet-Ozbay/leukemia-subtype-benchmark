"""
Strictly scikit-learn compliant, zero-leakage preprocessing and feature selection
transformers for high-dimensional microarray pipelines.
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


def _extract_array_and_names(X: Union[pd.DataFrame, np.ndarray]) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Extracts float64 NumPy array and optional column names from DataFrame or ndarray."""
    if isinstance(X, pd.DataFrame):
        return X.to_numpy(dtype=float), np.asarray(X.columns, dtype=object)
    arr = np.asarray(X, dtype=float)
    return arr, None


def _wrap_output(
    arr: np.ndarray,
    X_in: Union[pd.DataFrame, np.ndarray],
    columns: Optional[Sequence[str]],
) -> Union[pd.DataFrame, np.ndarray]:
    """Preserves DataFrame wrapper (index + selected columns) when input was a DataFrame."""
    if isinstance(X_in, pd.DataFrame) and columns is not None:
        return pd.DataFrame(arr, index=X_in.index, columns=list(columns))
    return arr


class Log2Transform(BaseEstimator, TransformerMixin):
    """Applies log2(max(x, 0) + 1) transform when apply=True; pass-through when False."""

    def __init__(self, apply: bool = True):
        self.apply = apply

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: object = None) -> Log2Transform:
        arr, names = _extract_array_and_names(X)
        self.n_features_in_ = arr.shape[1]
        if names is not None:
            self.feature_names_in_ = names
        self.fitted_ = True
        return self

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        check_is_fitted(self, ["fitted_"])
        if not self.apply:
            return X.copy() if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float).copy()
        arr, names = _extract_array_and_names(X)
        out = np.log2(np.maximum(arr, 0.0) + 1.0)
        return _wrap_output(out, X, names)

    def get_feature_names_out(self, input_features: Optional[Sequence[str]] = None) -> np.ndarray:
        check_is_fitted(self, ["fitted_"])
        if input_features is not None:
            return np.asarray(list(input_features), dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class OptionalStandardScaler(BaseEstimator, TransformerMixin):
    """Fits StandardScaler inside training folds when enabled=True; pass-through when False."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: object = None) -> OptionalStandardScaler:
        arr, names = _extract_array_and_names(X)
        self.n_features_in_ = arr.shape[1]
        if names is not None:
            self.feature_names_in_ = names
        if self.enabled:
            self.scaler_ = StandardScaler()
            self.scaler_.fit(arr)
        else:
            self.scaler_ = None
        self.fitted_ = True
        return self

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        check_is_fitted(self, ["fitted_"])
        arr, names = _extract_array_and_names(X)
        out = self.scaler_.transform(arr) if self.scaler_ is not None else arr.copy()
        cols = names if names is not None else getattr(self, "feature_names_in_", None)
        return _wrap_output(out, X, cols)

    def get_feature_names_out(self, input_features: Optional[Sequence[str]] = None) -> np.ndarray:
        check_is_fitted(self, ["fitted_"])
        if input_features is not None:
            return np.asarray(list(input_features), dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class PerSampleStandardScaler(BaseEstimator, TransformerMixin):
    """
    Cohort-free row-wise z-score standardization: standardizes each patient vector
    independently without any cross-sample statistics (zero leakage for transfer).
    """

    def __init__(self, eps: float = 1e-8):
        self.eps = eps

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: object = None) -> PerSampleStandardScaler:
        arr, names = _extract_array_and_names(X)
        self.n_features_in_ = arr.shape[1]
        if names is not None:
            self.feature_names_in_ = names
        self.fitted_ = True
        return self

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        check_is_fitted(self, ["fitted_"])
        arr, names = _extract_array_and_names(X)
        means = np.mean(arr, axis=1, keepdims=True)
        stds = np.maximum(np.std(arr, axis=1, keepdims=True), self.eps)
        out = (arr - means) / stds
        cols = names if names is not None else getattr(self, "feature_names_in_", None)
        return _wrap_output(out, X, cols)

    def get_feature_names_out(self, input_features: Optional[Sequence[str]] = None) -> np.ndarray:
        check_is_fitted(self, ["fitted_"])
        if input_features is not None:
            return np.asarray(list(input_features), dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class PerSampleRankTransformer(BaseEstimator, TransformerMixin):
    """
    Cohort-free row-wise rank/quantile transformation: maps each patient's gene
    expression profile independently to within-sample uniform or normal quantiles.
    """

    def __init__(self, output_distribution: str = "normal"):
        self.output_distribution = output_distribution

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: object = None) -> PerSampleRankTransformer:
        if self.output_distribution not in ("normal", "uniform"):
            raise ValueError(
                f"Unknown output_distribution '{self.output_distribution}'. Allowed: ('normal', 'uniform')."
            )
        arr, names = _extract_array_and_names(X)
        self.n_features_in_ = arr.shape[1]
        if names is not None:
            self.feature_names_in_ = names
        self.fitted_ = True
        return self

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        check_is_fitted(self, ["fitted_"])
        arr, names = _extract_array_and_names(X)
        p = arr.shape[1]
        ranks = stats.rankdata(arr, method="average", axis=1)
        u = (ranks - 0.5) / float(p)
        out = stats.norm.ppf(u) if self.output_distribution == "normal" else u
        cols = names if names is not None else getattr(self, "feature_names_in_", None)
        return _wrap_output(out, X, cols)

    def get_feature_names_out(self, input_features: Optional[Sequence[str]] = None) -> np.ndarray:
        check_is_fitted(self, ["fitted_"])
        if input_features is not None:
            return np.asarray(list(input_features), dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class _BaseGeneSelector(BaseEstimator, TransformerMixin):
    """Shared selection slicing and metadata tracking for univariate/random selectors."""

    def _finalize_selection(
        self,
        scores: np.ndarray,
        names: Optional[np.ndarray],
        n_features: int,
        k: int,
    ) -> None:
        self.n_features_in_ = n_features
        if names is not None:
            self.feature_names_in_ = names
        self.scores_ = scores

        k_eff = min(int(k), n_features)
        if k_eff >= n_features:
            idx = np.arange(n_features, dtype=int)
        else:
            # Deterministic descending sort by score, tie-broken by original column index ascending
            order = np.lexsort((np.arange(n_features), -scores))
            idx = np.sort(order[:k_eff])

        self.selected_indices_ = idx
        if names is not None:
            self.selected_genes_ = [str(names[i]) for i in idx]
        else:
            self.selected_genes_ = [f"x{i}" for i in idx]

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        check_is_fitted(self, ["selected_indices_", "selected_genes_"])
        arr, names = _extract_array_and_names(X)
        out = arr[:, self.selected_indices_]
        if isinstance(X, pd.DataFrame):
            cols = [str(names[i]) for i in self.selected_indices_] if names is not None else self.selected_genes_
            return pd.DataFrame(out, index=X.index, columns=cols)
        return out

    def get_feature_names_out(self, input_features: Optional[Sequence[str]] = None) -> np.ndarray:
        check_is_fitted(self, ["selected_indices_", "selected_genes_"])
        if input_features is not None:
            feat_arr = np.asarray(list(input_features), dtype=object)
            return feat_arr[self.selected_indices_]
        return np.asarray(self.selected_genes_, dtype=object)


class SafeANOVAFeatureSelector(_BaseGeneSelector):
    """Parametric ANOVA F-test selector with safe constant-feature NaN guarding."""

    def __init__(self, k: int = 50):
        self.k = k

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]) -> SafeANOVAFeatureSelector:
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}.")
        arr, names = _extract_array_and_names(X)
        y_arr = np.asarray(y)
        n_features = arr.shape[1]

        if self.k >= n_features:
            scores = np.ones(n_features, dtype=float)
        else:
            with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
                warnings.simplefilter("ignore", UserWarning)
                f_vals, _ = f_classif(arr, y_arr)
            scores = np.nan_to_num(f_vals, nan=0.0, posinf=0.0, neginf=0.0)

        self._finalize_selection(scores=scores, names=names, n_features=n_features, k=self.k)
        return self


class DeterministicMISelector(_BaseGeneSelector):
    """Information-theoretic Mutual Information selector with fixed random_state."""

    def __init__(self, k: int = 50, n_neighbors: int = 3, random_state: int = 42):
        self.k = k
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]) -> DeterministicMISelector:
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}.")
        arr, names = _extract_array_and_names(X)
        y_arr = np.asarray(y)
        n_features = arr.shape[1]

        if self.k >= n_features:
            scores = np.ones(n_features, dtype=float)
        else:
            nn = max(1, min(int(self.n_neighbors), len(y_arr) - 1))
            mi = mutual_info_classif(
                arr,
                y_arr,
                discrete_features=False,
                n_neighbors=nn,
                random_state=self.random_state,
            )
            scores = np.nan_to_num(mi, nan=0.0, posinf=0.0, neginf=0.0)

        self._finalize_selection(scores=scores, names=names, n_features=n_features, k=self.k)
        return self


class RandomGeneSelector(_BaseGeneSelector):
    """
    Monte Carlo random feature subset selector (Neekhra et al. 2025 baseline).
    Draws a permutation-nested subset of size min(k, n_features) from random_state.
    """

    def __init__(self, k: int = 50, random_state: int = 42):
        self.k = k
        self.random_state = random_state

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: object = None) -> RandomGeneSelector:
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}.")
        arr, names = _extract_array_and_names(X)
        n_features = arr.shape[1]
        self.n_features_in_ = n_features
        if names is not None:
            self.feature_names_in_ = names

        rng = np.random.RandomState(self.random_state)
        perm = rng.permutation(n_features)
        k_eff = min(int(self.k), n_features)
        idx = np.sort(perm[:k_eff])

        # Assign synthetic scores reflecting permutation rank for consistency
        scores = np.zeros(n_features, dtype=float)
        scores[perm] = np.arange(n_features, 0, -1, dtype=float)
        self.scores_ = scores
        self.selected_indices_ = idx
        if names is not None:
            self.selected_genes_ = [str(names[i]) for i in idx]
        else:
            self.selected_genes_ = [f"x{i}" for i in idx]
        return self
