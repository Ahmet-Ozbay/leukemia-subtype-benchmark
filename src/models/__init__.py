"""
Leak-free machine learning modeling, nested cross-validation, statistical testing,
and interpretability package for Leukemia Subtype Benchmark.
"""

from src.models.classifiers import (
    SEARCH_SPACE_SPECS,
    build_classifier,
    export_search_space_table,
    get_compact_grid,
    suggest_hyperparams,
)
from src.models.deep_cv import (
    DEEP_MODELS,
    compute_deep_permutation_interpretability,
    run_deep_cross_platform_transfer,
    run_deep_fixed_split,
    run_deep_nested_cv,
    run_mlp_transfer_ablation,
)
from src.models.deep_mlp import MLP_PARAM_GRID, RegularizedMLP
from src.models.ft_transformer import FT_PARAM_GRID, FTTransformer
from src.models.tabpfn_wrapper import fit_predict_tabpfn
from src.models.interpretability import (
    compute_biomarker_recovery,
    compute_cross_cohort_biomarker_stability,
    compute_jaccard_stability,
    compute_outer_fold_interpretability,
)
from src.models.transfer import (
    COHORT_SPECS,
    DIRECTED_PAIRS,
    TRANSFER_K_GRID,
    TRANSFER_SCALERS,
    bootstrap_binary_metrics,
    evaluate_zero_shot_target,
    fit_source_transfer_model,
    paired_scaler_bootstrap_test,
    prepare_cohort_genes,
)
from src.models.metrics import (
    PRIMARY_METRICS,
    aggregate_fold_metrics,
    apply_holm_bonferroni,
    compute_binary_metrics,
    nadeau_bengio_ttest,
)
from src.models.nested_cv import (
    build_full_pipeline,
    run_fixed_split_evaluation,
    run_nested_cv_experiment,
    separate_features_and_labels,
)
from src.models.splits import (
    get_repeated_stratified_splits,
    save_or_load_outer_splits,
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

__all__ = [
    "get_repeated_stratified_splits",
    "save_or_load_outer_splits",
    "Log2Transform",
    "OptionalStandardScaler",
    "PerSampleStandardScaler",
    "PerSampleRankTransformer",
    "SafeANOVAFeatureSelector",
    "DeterministicMISelector",
    "RandomGeneSelector",
    "SEARCH_SPACE_SPECS",
    "export_search_space_table",
    "suggest_hyperparams",
    "get_compact_grid",
    "build_classifier",
    "PRIMARY_METRICS",
    "compute_binary_metrics",
    "aggregate_fold_metrics",
    "nadeau_bengio_ttest",
    "apply_holm_bonferroni",
    "separate_features_and_labels",
    "build_full_pipeline",
    "run_nested_cv_experiment",
    "run_fixed_split_evaluation",
    "compute_jaccard_stability",
    "compute_biomarker_recovery",
    "compute_outer_fold_interpretability",
    "compute_cross_cohort_biomarker_stability",
    "COHORT_SPECS",
    "DIRECTED_PAIRS",
    "TRANSFER_K_GRID",
    "TRANSFER_SCALERS",
    "prepare_cohort_genes",
    "bootstrap_binary_metrics",
    "paired_scaler_bootstrap_test",
    "fit_source_transfer_model",
    "evaluate_zero_shot_target",
    "DEEP_MODELS",
    "MLP_PARAM_GRID",
    "RegularizedMLP",
    "FT_PARAM_GRID",
    "FTTransformer",
    "fit_predict_tabpfn",
    "run_deep_nested_cv",
    "run_deep_fixed_split",
    "run_mlp_transfer_ablation",
    "run_deep_cross_platform_transfer",
    "compute_deep_permutation_interpretability",
]
