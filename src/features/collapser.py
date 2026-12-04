"""
Zero-leakage probe-to-gene collapsing transformer for scikit-learn pipelines.
Guarantees that sample-dependent aggregation (e.g. max_variance) fits probe selection
strictly on training folds/partitions, eliminating feature-selection test leakage.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

DEFAULT_META_COLS = (
    "label",
    "subtype",
    "tissue",
    "disease",
    "stage",
    "patient_id",
    "sample_id",
    "title",
)


class ProbeCollapser(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer that aggregates probe-level expression features
    into unique HUGO gene-level expression features.

    Parameters:
        mapping_df: DataFrame containing at least ['probe_id', 'gene_symbol', 'is_mapped'].
        strategy: Aggregation strategy: 'max_variance' (default), 'mean', or 'median'.
        drop_multi_mapped: If True, excludes probes mapping to multiple genes.
        target_genes: Optional sequence of HUGO gene symbols to restrict and order
            the collapsed output columns deterministically (e.g. shared cross-platform genes).
    """

    def __init__(
        self,
        mapping_df: pd.DataFrame,
        strategy: str = "max_variance",
        drop_multi_mapped: bool = False,
        target_genes: Optional[Sequence[str]] = None,
    ):
        self.mapping_df = mapping_df
        self.strategy = strategy
        self.drop_multi_mapped = drop_multi_mapped
        self.target_genes = target_genes

    def fit(self, X: pd.DataFrame, y: object = None) -> ProbeCollapser:
        """
        Fits probe selection strictly on training data X.

        For 'max_variance', computes probe variances strictly on X and selects the
        probe with highest sample variance for each gene symbol.
        """
        allowed_strategies = ("max_variance", "mean", "median")
        if self.strategy not in allowed_strategies:
            raise ValueError(f"Unknown strategy '{self.strategy}'. Allowed: {allowed_strategies}")

        if not isinstance(X, pd.DataFrame):
            raise TypeError("ProbeCollapser expects X to be a pandas DataFrame with probe IDs as column names.")

        feature_names = list(X.columns)
        self.feature_names_in_ = np.asarray(feature_names, dtype=object)
        self.n_features_in_ = len(feature_names)

        # Filter annotation mapping to valid, expressed probes
        valid_map = self.mapping_df[self.mapping_df["is_mapped"]].copy()
        if self.drop_multi_mapped and "is_multi_mapped" in valid_map.columns:
            valid_map = valid_map[~valid_map["is_multi_mapped"]]

        available_probes = set(feature_names)
        valid_map = valid_map[valid_map["probe_id"].isin(available_probes)]

        if self.target_genes is not None:
            target_list = list(self.target_genes)
            target_set = set(target_list)
            valid_map = valid_map[valid_map["gene_symbol"].isin(target_set)]
            found_genes = set(valid_map["gene_symbol"].unique())
            missing_genes = sorted(target_set - found_genes)
            if missing_genes:
                preview = ", ".join(missing_genes[:10])
                raise ValueError(
                    f"Missing {len(missing_genes)} requested target_genes in mapped probes "
                    f"(first up to 10: {preview})."
                )
            ordered_genes = target_list
        else:
            if valid_map.empty:
                raise ValueError("No mapped probes found in input DataFrame columns.")
            ordered_genes = sorted(valid_map["gene_symbol"].unique().tolist())

        self.gene_symbols_: List[str] = ordered_genes

        if self.strategy == "max_variance":
            probes_to_calc = valid_map["probe_id"].unique()
            variances = X[probes_to_calc].var(axis=0)

            scored_map = valid_map.copy()
            scored_map["variance"] = scored_map["probe_id"].map(variances)

            # Sort descending by variance, tie-breaking by probe_id for strict determinism
            scored_map = scored_map.sort_values(by=["variance", "probe_id"], ascending=[False, True])
            best_probes = scored_map.groupby("gene_symbol", sort=False).first()

            self.selected_probes_: Dict[str, str] = best_probes["probe_id"].to_dict()
            self.gene_to_probes_: Dict[str, List[str]] = {}
        else:
            grouped = valid_map.groupby("gene_symbol", sort=False)["probe_id"].unique().to_dict()
            self.gene_to_probes_ = {g: list(grouped[g]) for g in self.gene_symbols_}
            self.selected_probes_ = {}

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms probe-level DataFrame into gene-level DataFrame using fitted mappings.
        """
        check_is_fitted(self, ["gene_symbols_"])

        if not isinstance(X, pd.DataFrame):
            raise TypeError("ProbeCollapser expects X to be a pandas DataFrame.")

        if self.strategy == "max_variance":
            target_cols = [self.selected_probes_[g] for g in self.gene_symbols_]
            collapsed = X[target_cols].copy()
            collapsed.columns = self.gene_symbols_
            return collapsed

        # Vectorized aggregation for 'mean' and 'median'
        probe_list: List[str] = []
        gene_labels: List[str] = []
        for gene in self.gene_symbols_:
            probes = self.gene_to_probes_[gene]
            probe_list.extend(probes)
            gene_labels.extend([gene] * len(probes))

        sub_t = X[probe_list].T
        sub_t["_gene_symbol"] = gene_labels
        grouped = sub_t.groupby("_gene_symbol", sort=False)
        agg = grouped.mean() if self.strategy == "mean" else grouped.median()
        result = agg.T[self.gene_symbols_]
        result.index = X.index
        return result

    def get_feature_names_out(self, input_features: Optional[Sequence[str]] = None) -> np.ndarray:
        """Returns output HUGO gene symbol feature names for scikit-learn pipelines."""
        check_is_fitted(self, ["gene_symbols_"])
        return np.asarray(self.gene_symbols_, dtype=object)


def collapse_dataset(
    train_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    mapping_df: Optional[pd.DataFrame] = None,
    strategy: str = "max_variance",
    drop_multi_mapped: bool = False,
    target_genes: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Collapses probe-level datasets into gene-level datasets with provable zero leakage:
    Variance-based selection fits strictly on train_df, and the fitted mapping transforms test_df.
    Metadata columns are preserved intact.
    """
    if mapping_df is None:
        raise ValueError("mapping_df must be provided.")

    meta_cols = [c for c in DEFAULT_META_COLS if c in train_df.columns]
    feature_cols = [c for c in train_df.columns if c not in meta_cols]

    collapser = ProbeCollapser(
        mapping_df=mapping_df,
        strategy=strategy,
        drop_multi_mapped=drop_multi_mapped,
        target_genes=target_genes,
    )

    X_train = train_df[feature_cols]
    collapser.fit(X_train)
    collapsed_X_train = collapser.transform(X_train)

    collapsed_train = pd.concat([collapsed_X_train, train_df[meta_cols]], axis=1)

    collapsed_test = None
    if test_df is not None:
        test_meta_cols = [c for c in DEFAULT_META_COLS if c in test_df.columns]
        test_feature_cols = [c for c in test_df.columns if c not in test_meta_cols]
        X_test = test_df[test_feature_cols]
        collapsed_X_test = collapser.transform(X_test)
        collapsed_test = pd.concat([collapsed_X_test, test_df[test_meta_cols]], axis=1)

    return collapsed_train, collapsed_test
