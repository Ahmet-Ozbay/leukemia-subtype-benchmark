"""
Unit, zero-leakage n=1 invariance, monotonic calibration invariance, and
statistical verification tests for Phase 3 transfer & external modeling.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TABLES_DIR

from src.models.classifiers import build_classifier, get_compact_grid
from src.models.interpretability import compute_cross_cohort_biomarker_stability
from src.models.transfer import (
    TRANSFER_SCALERS,
    bootstrap_binary_metrics,
    evaluate_zero_shot_target,
    fit_source_transfer_model,
    paired_scaler_bootstrap_test,
    prepare_cohort_genes,
)


def _make_synthetic_probe_cohort(
    seed: int,
    n_samples: int = 40,
    n_genes: int = 24,
    probes_per_gene: int = 2,
    shift: float = 0.0,
    scale: float = 1.0,
):
    rng = np.random.RandomState(seed)
    genes = [f"G_{i:02d}" for i in range(n_genes)]
    genes[0] = "CST3"
    genes[1] = "CD33"
    genes[2] = "CD19"

    probe_ids = []
    mapping_rows = []
    for g in genes:
        for p_idx in range(probes_per_gene):
            pid = f"PR_{g}_{p_idx}"
            probe_ids.append(pid)
            mapping_rows.append({"probe_id": pid, "gene_symbol": g, "is_mapped": True})

    y = np.array([0] * (n_samples // 2) + [1] * (n_samples - n_samples // 2), dtype=int)
    X_gene_latent = rng.normal(0.0, 1.0, size=(n_samples, n_genes))
    X_gene_latent[y == 1, 0] += 2.2  # CST3 high in AML
    X_gene_latent[y == 1, 1] += 2.0  # CD33 high in AML
    X_gene_latent[y == 0, 2] += 2.0  # CD19 high in ALL

    X_probes = np.zeros((n_samples, len(probe_ids)), dtype=float)
    for g_idx in range(n_genes):
        for p_idx in range(probes_per_gene):
            col = g_idx * probes_per_gene + p_idx
            X_probes[:, col] = shift + scale * (X_gene_latent[:, g_idx] + rng.normal(0.0, 0.15, size=n_samples))

    df = pd.DataFrame(X_probes, columns=probe_ids, index=[f"S_{seed}_{i}" for i in range(n_samples)])
    df["label"] = y
    df["subtype"] = ["ALL" if v == 0 else "AML" for v in y]
    mapping_df = pd.DataFrame(mapping_rows)
    return df, mapping_df, genes


def test_streamlined_compact_grid_and_solver_routing():
    """Verifies streamlined RF random grid & exact L1/L2/ElasticNet solver routing."""
    rf_full = get_compact_grid("rf", compact_mode="full")
    rf_stream = get_compact_grid("rf", compact_mode="streamlined")
    assert len(rf_full) == 8
    assert len(rf_stream) == 4
    assert all(cfg["n_estimators"] == 100 for cfg in rf_stream)

    lr_l2 = build_classifier("logreg", {"C": 1.0, "l1_ratio": 0.0})
    lr_l1 = build_classifier("logreg", {"C": 1.0, "l1_ratio": 1.0})
    lr_en = build_classifier("logreg", {"C": 1.0, "l1_ratio": 0.5}, fast_solver=True)
    assert lr_l2.solver == "lbfgs"
    assert lr_l1.solver == "liblinear"
    assert lr_en.solver == "saga"
    assert lr_en.max_iter == 2000


def test_transfer_single_patient_n1_invariance(tmp_path):
    """
    Proves strictly zero target-cohort leakage: predicting on 1 target patient alone
    (including raw multi-probe mean collapsing) produces identical probabilities to batch inference.
    """
    df_src, map_src, genes = _make_synthetic_probe_cohort(seed=11, n_samples=40, n_genes=24)
    df_tar, map_tar, _ = _make_synthetic_probe_cohort(seed=99, n_samples=20, n_genes=24, shift=3.0, scale=1.5)

    X_src_genes, y_src = prepare_cohort_genes(df_src, map_src, genes, is_linear=False)
    X_tar_genes_batch, _ = prepare_cohort_genes(df_tar, map_tar, genes, is_linear=False)

    for scaler_mode in TRANSFER_SCALERS:
        bundle = fit_source_transfer_model(
            source_cohort="synth_src",
            X_source_genes=X_src_genes,
            y_source=y_src,
            scaler_mode=scaler_mode,
            model_name="logreg",
            selector_name="anova",
            k_spec=10,
            seed=42,
            n_trials=5,
            n_inner_splits=3,
            cache_dir=tmp_path,
        )
        pipe = bundle["pipelines"][0]
        probs_batch = pipe.predict_proba(X_tar_genes_batch)[:, 1]

        probs_single = []
        for idx in range(len(df_tar)):
            # Collapse single-patient target DataFrame (n=1) completely independently
            df_one = df_tar.iloc[[idx]]
            X_one_genes, _ = prepare_cohort_genes(df_one, map_tar, genes, is_linear=False)
            p1 = float(pipe.predict_proba(X_one_genes)[:, 1][0])
            probs_single.append(p1)

        assert np.allclose(probs_batch, np.asarray(probs_single), atol=1e-12), (
            f"n=1 target invariance violated for scaler_mode={scaler_mode}"
        )


def test_per_sample_rank_monotonic_shift_invariance(tmp_path):
    """
    Proves PerSampleRankTransformer is strictly invariant to any strictly monotonic
    positive nonlinear cross-platform intensity calibration warp.
    """
    df_src, map_src, genes = _make_synthetic_probe_cohort(seed=21, n_samples=40, n_genes=24)
    df_tar, map_tar, _ = _make_synthetic_probe_cohort(seed=33, n_samples=24, n_genes=24, shift=5.0, scale=0.8)

    X_src_genes, y_src = prepare_cohort_genes(df_src, map_src, genes, is_linear=False)
    X_tar_genes, _ = prepare_cohort_genes(df_tar, map_tar, genes, is_linear=False)

    bundle = fit_source_transfer_model(
        source_cohort="synth_src",
        X_source_genes=X_src_genes,
        y_source=y_src,
        scaler_mode="per_sample_rank",
        model_name="svm",
        selector_name="anova",
        k_spec=12,
        seed=42,
        n_trials=5,
        n_inner_splits=3,
        cache_dir=tmp_path,
    )
    pipe = bundle["pipelines"][0]

    # Arbitrary strictly monotonic calibration warp per sample: exp(0.25 * x + 1.5)
    X_tar_warped = np.exp(0.25 * X_tar_genes + 1.5)
    probs_orig = pipe.predict_proba(X_tar_genes)[:, 1]
    probs_warp = pipe.predict_proba(X_tar_warped)[:, 1]
    assert np.allclose(probs_orig, probs_warp, atol=1e-10)


def test_bootstrap_and_paired_scaler_stats():
    """Verifies stratified bootstrap CIs and paired scaler bootstrap hypothesis tests."""
    y_true = np.array([0] * 25 + [1] * 25, dtype=int)
    prob_a = np.concatenate([np.full(25, 0.1), np.full(25, 0.9)])
    pred_a = (prob_a >= 0.5).astype(int)

    prob_b = np.concatenate([np.full(15, 0.2), np.full(10, 0.7), np.full(10, 0.3), np.full(15, 0.8)])
    pred_b = (prob_b >= 0.5).astype(int)

    boot = bootstrap_binary_metrics(y_true, pred_a, prob_a, n_resamples=200, seed=7)
    for m in ("balanced_accuracy", "roc_auc", "f1"):
        assert 0.0 <= boot[m]["ci95_low"] <= boot[m]["point"] <= boot[m]["ci95_high"] <= 1.0

    paired = paired_scaler_bootstrap_test(y_true, pred_a, prob_a, pred_b, prob_b, n_resamples=300, seed=7)
    assert paired["balanced_accuracy"]["diff_point"] > 0.3
    assert 0.0 < paired["balanced_accuracy"]["p_value"] < 0.05


def test_synthetic_zero_shot_transfer_and_checkpoint(tmp_path):
    """End-to-end check for supervised + random transfer checkpointing in tmp_path."""
    df_src, map_src, genes = _make_synthetic_probe_cohort(seed=5, n_samples=40, n_genes=24)
    df_tar, map_tar, _ = _make_synthetic_probe_cohort(seed=6, n_samples=20, n_genes=24)
    X_src, y_src = prepare_cohort_genes(df_src, map_src, genes, is_linear=False)
    X_tar, y_tar = prepare_cohort_genes(df_tar, map_tar, genes, is_linear=False)

    bundle_auto = fit_source_transfer_model(
        source_cohort="s",
        X_source_genes=X_src,
        y_source=y_src,
        scaler_mode="per_sample_zscore",
        model_name="rf",
        selector_name="anova",
        k_spec="auto",
        seed=42,
        n_trials=4,
        n_inner_splits=3,
        cache_dir=tmp_path,
    )
    rec = evaluate_zero_shot_target(
        fitted_bundle=bundle_auto,
        target_cohort="t",
        X_target_genes=X_tar,
        y_target=y_tar,
        n_bootstrap=100,
        checkpoint_dir=tmp_path,
    )
    assert (tmp_path / f"{rec['exp_id']}.json").exists()
    assert rec["metrics"]["roc_auc"]["point"] > 0.8

    bundle_rand = fit_source_transfer_model(
        source_cohort="s",
        X_source_genes=X_src,
        y_source=y_src,
        scaler_mode="source_zscore",
        model_name="rf",
        selector_name="random",
        k_spec=10,
        seed=42,
        n_random_draws=3,
        n_inner_splits=3,
        cache_dir=tmp_path,
    )
    rec_rand = evaluate_zero_shot_target(
        fitted_bundle=bundle_rand,
        target_cohort="t",
        X_target_genes=X_tar,
        y_target=y_tar,
        n_bootstrap=100,
        checkpoint_dir=tmp_path,
    )
    assert rec_rand["draw_bal_acc_std"] >= 0.0


def test_cross_cohort_biomarker_stability_math():
    """Verifies pairwise Jaccard overlap, consensus genes, and Spearman frequency correlation."""
    rec_a = {
        "top_genes": [{"gene": "CST3"}, {"gene": "CD33"}, {"gene": "G1"}, {"gene": "G2"}],
        "jaccard_stability": {"gene_frequencies": {"CST3": 25, "CD33": 24, "G1": 15, "G2": 10}},
    }
    rec_b = {
        "top_genes": [{"gene": "CST3"}, {"gene": "CD33"}, {"gene": "G1"}, {"gene": "G3"}],
        "jaccard_stability": {"gene_frequencies": {"CST3": 25, "CD33": 22, "G1": 14, "G3": 8}},
    }
    rec_c = {
        "top_genes": [{"gene": "CST3"}, {"gene": "MPO"}, {"gene": "G4"}, {"gene": "G5"}],
        "jaccard_stability": {"gene_frequencies": {"CST3": 25, "MPO": 20, "G4": 9, "G5": 3}},
    }
    res = compute_cross_cohort_biomarker_stability({"golub": rec_a, "gse51082": rec_b, "mile": rec_c}, top_n=4)
    assert res["consensus_genes"] == ["CST3"]
    assert res["consensus_canonical_biomarkers"] == ["CST3"]
    assert abs(res["pairwise"]["golub_vs_gse51082"]["jaccard_index"] - (3.0 / 5.0)) < 1e-12
    assert res["pairwise"]["golub_vs_gse51082"]["spearman_freq_rho"] > 0.0


def test_phase3_benchmark_tables_exist_and_valid():
    """Verifies all 9 Phase 3 output tables exist with exact row counts, zero core NaNs, and bounded p-values."""
    expected_rows = {
        "gse51082_nested_cv_summary.csv": 63,
        "gse51082_statistical_tests.csv": 207,
        "gse51082_interpretability_summary.csv": 15,
        "mile_nested_cv_summary.csv": 63,
        "mile_statistical_tests.csv": 207,
        "mile_interpretability_summary.csv": 15,
        "cross_platform_transfer_summary.csv": 594,
        "cross_platform_scaler_tests.csv": 648,
        "cross_cohort_biomarker_stability.csv": 36,
    }
    for fname, n_rows in expected_rows.items():
        path = TABLES_DIR / fname
        assert path.exists(), f"Missing Phase 3 table: {path}"
        df = pd.read_csv(path)
        assert len(df) == n_rows, f"{fname}: expected {n_rows} rows, got {len(df)}"

    for coh in ("gse51082", "mile"):
        ncv = pd.read_csv(TABLES_DIR / f"{coh}_nested_cv_summary.csv")
        core_cols = [c for c in ncv.columns if not c.startswith("selected_k_")]
        assert ncv[core_cols].isna().sum().sum() == 0
        auto_rows = ncv[ncv["k_spec"] == "auto"]
        assert len(auto_rows) == 6
        assert auto_rows["selected_k_mean"].isna().sum() == 0

        stats = pd.read_csv(TABLES_DIR / f"{coh}_statistical_tests.csv")
        assert stats.isna().sum().sum() == 0
        for pcol in ("p_value_nb", "p_value_wilcoxon", "p_value_nb_holm", "p_value_wilcoxon_holm"):
            assert ((stats[pcol] >= 0.0) & (stats[pcol] <= 1.0)).all()

    xfer = pd.read_csv(TABLES_DIR / "cross_platform_transfer_summary.csv")
    assert xfer.isna().sum().sum() == 0

    sc = pd.read_csv(TABLES_DIR / "cross_platform_scaler_tests.csv")
    assert sc.isna().sum().sum() == 0
    for pcol in ("p_value", "p_value_holm"):
        assert ((sc[pcol] >= 0.0) & (sc[pcol] <= 1.0)).all()
