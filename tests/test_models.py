"""
Unit, invariant, and zero-leakage proof tests for Phase 2 modeling engine (src/models/).

Verifies:
1. sklearn.base.clone() & get_feature_names_out() compliance for all custom transformers.
2. Ambroise & McLachlan (2002) / Varma & Simon (2006) null-data zero-leakage proof:
   running nested CV on pure Gaussian noise yields outer ROC-AUC near chance (~0.50).
3. Exact binary metrics (Specificity, Balanced Accuracy, Confusion Matrix),
   Nadeau-Bengio corrected t-test, and Holm-Bonferroni correction math.
4. Deterministic split generation & stratification invariants.
5. Checkpoint resumability and SMOTE safety on small folds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.config import TABLES_DIR
from src.models.classifiers import build_classifier, get_compact_grid
from src.models.metrics import (
    aggregate_fold_metrics,
    apply_holm_bonferroni,
    compute_binary_metrics,
    nadeau_bengio_ttest,
)
from src.models.nested_cv import run_nested_cv_experiment
from src.models.splits import get_repeated_stratified_splits, save_or_load_outer_splits
from src.models.transformers import (
    DeterministicMISelector,
    Log2Transform,
    OptionalStandardScaler,
    PerSampleRankTransformer,
    PerSampleStandardScaler,
    RandomGeneSelector,
    SafeANOVAFeatureSelector,
)


def test_transformers_sklearn_clone_and_feature_names():
    """Verifies sklearn.base.clone() and get_feature_names_out() across all transformers."""
    rng = np.random.RandomState(42)
    cols = [f"G_{i}" for i in range(12)]
    X = pd.DataFrame(rng.uniform(10.0, 500.0, size=(16, 12)), columns=cols)
    # Force one constant column to test NaN-safe F-test guarding
    X["G_0"] = 42.0
    y = np.array([0] * 10 + [1] * 6)

    transformers = [
        Log2Transform(apply=True),
        OptionalStandardScaler(enabled=True),
        OptionalStandardScaler(enabled=False),
        PerSampleStandardScaler(),
        PerSampleRankTransformer(output_distribution="normal"),
        SafeANOVAFeatureSelector(k=5),
        DeterministicMISelector(k=5, random_state=42),
        RandomGeneSelector(k=5, random_state=42),
    ]

    for est in transformers:
        cloned = clone(est)
        assert cloned is not est
        cloned.fit(X, y)
        Xt = cloned.transform(X)
        assert isinstance(Xt, pd.DataFrame)
        assert not np.isnan(Xt.to_numpy()).any()
        names_out = cloned.get_feature_names_out()
        assert list(names_out) == list(Xt.columns)

    # Check RandomGeneSelector prefix nestedness for identical random_state
    r3 = RandomGeneSelector(k=3, random_state=99).fit(X, y)
    r6 = RandomGeneSelector(k=6, random_state=99).fit(X, y)
    assert set(r3.selected_genes_).issubset(set(r6.selected_genes_))

    # Check PerSampleStandardScaler row-wise invariance (zero mean, unit population std)
    X_ps = PerSampleStandardScaler().fit_transform(X)
    assert np.allclose(X_ps.mean(axis=1), 0.0, atol=1e-6)
    assert np.allclose(X_ps.std(axis=1, ddof=0), 1.0, atol=1e-6)


def test_splits_determinism_and_stratification(tmp_path):
    """Verifies exact determinism, disjointness, and class ratio preservation in outer splits."""
    y = np.array([0] * 47 + [1] * 25)
    sample_ids = [f"P_{i}" for i in range(72)]

    s1 = save_or_load_outer_splits("synth", y, sample_ids, out_dir=tmp_path)
    s2 = save_or_load_outer_splits("synth", y, sample_ids, out_dir=tmp_path)
    assert s1 == s2
    assert len(s1) == 25

    for sp in s1:
        tr = set(sp["train_idx"])
        te = set(sp["test_idx"])
        assert tr.isdisjoint(te)
        assert len(tr) + len(te) == 72
        # Each fold preserves AML proportion ~25/72 (4 or 5 AML samples in test)
        assert 4 <= int(y[sp["test_idx"]].sum()) <= 6


def test_metrics_and_nadeau_bengio_math():
    """Verifies exact binary metric definitions, Nadeau-Bengio t-test, and Holm-Bonferroni."""
    y_true = [0, 0, 0, 0, 1, 1]
    y_pred = [0, 0, 0, 1, 1, 0]  # TN=3, FP=1, FN=1, TP=1
    y_prob = [0.1, 0.2, 0.3, 0.6, 0.9, 0.4]

    m = compute_binary_metrics(y_true, y_pred, y_prob)
    assert m["tn"] == 3 and m["fp"] == 1 and m["fn"] == 1 and m["tp"] == 1
    assert np.isclose(m["specificity"], 0.75)
    assert np.isclose(m["recall"], 0.50)
    assert np.isclose(m["precision"], 0.50)
    assert np.isclose(m["balanced_accuracy"], 0.625)
    assert np.isclose(m["accuracy"], 4.0 / 6.0)

    # Nadeau-Bengio exact formula verification
    a = np.array([0.90, 0.85, 0.95, 0.88, 0.92])
    b = np.array([0.80, 0.82, 0.85, 0.83, 0.85])
    st = nadeau_bengio_ttest(a, b, n_train=57, n_test=15)
    diffs = a - b
    expected_var = (1.0 / 5.0 + 15.0 / 57.0) * np.var(diffs, ddof=1)
    expected_t = np.mean(diffs) / np.sqrt(expected_var)
    assert np.isclose(st["t_stat_nb"], expected_t)
    assert 0.0 < st["p_value_nb"] < 1.0

    # Zero-difference edge case
    st_eq = nadeau_bengio_ttest(a, a, n_train=57, n_test=15)
    assert st_eq["t_stat_nb"] == 0.0
    assert st_eq["p_value_nb"] == 1.0
    assert st_eq["p_value_wilcoxon"] == 1.0

    # Holm-Bonferroni correction
    adj = apply_holm_bonferroni([0.005, 0.04, 0.02])
    # sorted: 0.005 * 3 = 0.015; 0.02 * 2 = 0.04; 0.04 * 1 = 0.04
    assert np.allclose(adj, [0.015, 0.04, 0.04])


def test_null_data_zero_leakage_proof(tmp_path):
    """
    Ambroise & McLachlan (2002) / Varma & Simon (2006) proof:
    On pure Gaussian noise (n=72, p=1000) with random binary labels, a truly
    leak-free nested CV pipeline with feature selection MUST yield outer ROC-AUC near 0.50.
    """
    rng = np.random.RandomState(1234)
    n_samples, n_features = 72, 1000
    X_noise = rng.normal(0.0, 1.0, size=(n_samples, n_features))
    y_noise = np.array([0] * 47 + [1] * 25)
    rng.shuffle(y_noise)

    cols = [f"NOISE_GENE_{i}" for i in range(n_features)]
    df_noise = pd.DataFrame(X_noise, columns=cols, index=[f"S_{i}" for i in range(n_samples)])
    df_noise["label"] = y_noise
    df_noise["subtype"] = ["ALL" if v == 0 else "AML" for v in y_noise]

    splits = get_repeated_stratified_splits(y_noise, n_splits=5, seeds=[42, 123])

    res = run_nested_cv_experiment(
        cohort="null_proof",
        df_probes=df_noise,
        outer_splits=splits,
        model_name="logreg",
        selector_name="anova",
        k_spec=50,
        mapping_df=None,
        target_genes=None,
        is_linear=False,
        n_trials=8,
        n_inner_splits=3,
        n_jobs=1,
        checkpoint_dir=tmp_path,
        force=True,
    )

    mean_auc = res["summary"]["roc_auc"]["mean"]
    assert 0.30 <= mean_auc <= 0.70, f"Suspected selection leakage on pure noise! ROC-AUC = {mean_auc:.3f}"

    # Verify checkpoint idempotency reload
    cached = run_nested_cv_experiment(
        cohort="null_proof",
        df_probes=df_noise,
        outer_splits=splits,
        model_name="logreg",
        selector_name="anova",
        k_spec=50,
        mapping_df=None,
        target_genes=None,
        is_linear=False,
        n_trials=8,
        n_inner_splits=3,
        n_jobs=1,
        checkpoint_dir=tmp_path,
        force=False,
    )
    assert cached["summary"]["roc_auc"]["mean"] == mean_auc


def test_smote_and_random_subset_pipeline(tmp_path):
    """Verifies fold-internal SMOTE and Monte Carlo random subset path run cleanly."""
    rng = np.random.RandomState(7)
    n_samples, n_features = 50, 60
    X = rng.normal(0.0, 1.0, size=(n_samples, n_features))
    y = np.array([0] * 35 + [1] * 15)
    X[y == 1, :5] += 2.5

    df = pd.DataFrame(X, columns=[f"G_{i}" for i in range(n_features)], index=[f"ID_{i}" for i in range(n_samples)])
    df["label"] = y
    df["subtype"] = ["ALL" if v == 0 else "AML" for v in y]
    splits = get_repeated_stratified_splits(y, n_splits=5, seeds=[42])

    res_smote = run_nested_cv_experiment(
        cohort="synth_smote",
        df_probes=df,
        outer_splits=splits,
        model_name="svm",
        selector_name="anova",
        k_spec=10,
        mapping_df=None,
        target_genes=None,
        is_linear=False,
        use_smote=True,
        class_weight=None,
        n_trials=5,
        n_inner_splits=3,
        n_jobs=1,
        checkpoint_dir=tmp_path,
        force=True,
    )
    assert res_smote["summary"]["roc_auc"]["mean"] > 0.85

    res_rand = run_nested_cv_experiment(
        cohort="synth_rand",
        df_probes=df,
        outer_splits=splits,
        model_name="rf",
        selector_name="random",
        k_spec=10,
        mapping_df=None,
        target_genes=None,
        is_linear=False,
        n_random_draws=3,
        n_inner_splits=3,
        n_jobs=1,
        checkpoint_dir=tmp_path,
        force=True,
    )
    assert len(res_rand["folds"]) == 5
    assert "random_draw_level" in res_rand["summary"]


def test_golub_benchmark_tables_exist_and_valid():
    """Verifies all 6 Phase 2 Golub benchmark CSV tables exist with expected counts and 0 NaNs in core columns."""
    files_spec = {
        "hyperparameter_search_spaces.csv": {
            "rows": 9,
            "cols": ["Model", "Key", "Parameter", "Range / Values", "Scale", "Fixed / Notes"],
        },
        "golub_nested_cv_summary.csv": {
            "rows": 66,
            "cols": [
                "accuracy_mean",
                "balanced_accuracy_mean",
                "precision_mean",
                "recall_mean",
                "specificity_mean",
                "f1_mean",
                "roc_auc_mean",
                "pr_auc_mean",
            ],
        },
        "golub_fixed_split_38_34.csv": {
            "rows": 18,
            "cols": [
                "accuracy",
                "balanced_accuracy",
                "precision",
                "recall",
                "specificity",
                "f1",
                "roc_auc",
            ],
        },
        "golub_preprocessing_ablation.csv": {
            "rows": 18,
            "cols": ["balanced_accuracy_mean", "roc_auc_mean", "f1_mean"],
        },
        "golub_statistical_tests.csv": {
            "rows": 225,
            "cols": [
                "mean_diff",
                "p_value_nb",
                "p_value_nb_holm",
                "p_value_wilcoxon",
                "p_value_wilcoxon_holm",
            ],
        },
        "golub_interpretability_summary.csv": {
            "rows": 18,
            "cols": ["jaccard_mean", "mean_biomarkers_per_fold"],
        },
    }

    for fname, spec in files_spec.items():
        path = TABLES_DIR / fname
        assert path.exists(), f"Missing output table: {path}"
        df = pd.read_csv(path)
        assert len(df) == spec["rows"], f"{fname}: expected {spec['rows']} rows, got {len(df)}"
        for col in spec["cols"]:
            assert col in df.columns, f"{fname}: missing column {col}"
            assert not df[col].isna().any(), f"{fname}: unexpected NaNs in column {col}"

    ncv = pd.read_csv(TABLES_DIR / "golub_nested_cv_summary.csv")
    auto_rows = ncv[ncv["k_spec"] == "auto"]
    assert len(auto_rows) == 9
    assert not auto_rows["selected_k_mean"].isna().any()

    st = pd.read_csv(TABLES_DIR / "golub_statistical_tests.csv")
    for pcol in ("p_value_nb", "p_value_nb_holm", "p_value_wilcoxon", "p_value_wilcoxon_holm"):
        assert ((st[pcol] >= 0.0) & (st[pcol] <= 1.0)).all(), f"{pcol} out of [0, 1] range"

