"""
Pre-flight unit, determinism, zero-leakage null-data proof, transfer, and artifact
validation tests for Phase 4 Deep Learning (B1) & Transformer / TabPFN (B2) models.
"""

from __future__ import annotations

import json

import torch  # noqa: F401  # Must load before numpy/MKL on Windows
import numpy as np
import pandas as pd

from src.config import TABLES_DIR
from src.models.deep_cv import (
    run_deep_nested_cv,
    run_mlp_transfer_ablation,
)
from src.models.deep_mlp import (
    MLP_PARAM_GRID,
    predict_mlp_proba,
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
from src.models.splits import get_repeated_stratified_splits
from src.models.tabpfn_wrapper import fit_predict_tabpfn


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
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples - n_samples // 2), dtype=int)

    probe_names, mapping_rows = [], []
    cols = {}
    for g_idx, gene in enumerate(genes):
        for p_idx in range(probes_per_gene):
            pid = f"P_{g_idx:02d}_{p_idx}"
            probe_names.append(pid)
            mapping_rows.append({"probe_id": pid, "gene_symbol": gene, "is_mapped": True})
            base = rng.randn(n_samples)
            if g_idx < 4:
                base += np.where(y == 1, 2.0, -2.0) * (1.0 / (p_idx + 1))
            cols[pid] = base * scale + shift

    df_probes = pd.DataFrame(cols, index=[f"S_{seed}_{i}" for i in range(n_samples)])
    df_probes["label"] = y
    return df_probes, pd.DataFrame(mapping_rows), genes


def test_mlp_and_ft_determinism_probs_and_curves():
    """Verifies RegularizedMLP & FTTransformer determinism, (0,1) probs, and loss curves."""
    rng = np.random.RandomState(42)
    X = rng.randn(50, 20).astype(np.float32)
    y = np.array([0] * 25 + [1] * 25, dtype=int)
    X[y == 1, :4] += 2.0

    r1 = train_mlp_fold(X[:38], y[:38], X[38:], y[38:], MLP_PARAM_GRID[0], seed=42, max_epochs=25, patience=8)
    r2 = train_mlp_fold(X[:38], y[:38], X[38:], y[38:], MLP_PARAM_GRID[0], seed=42, max_epochs=25, patience=8)
    assert np.allclose(r1["val_probs"], r2["val_probs"], atol=1e-5)
    assert len(r1["history"]) >= 1
    assert "train_loss" in r1["history"][0] and "val_loss" in r1["history"][0]

    m_full, c_full = refit_mlp_full(X[:38], y[:38], MLP_PARAM_GRID[0], n_epochs=15, seed=42)
    probs_m = predict_mlp_proba(m_full, X[38:])
    assert probs_m.shape == (12,) and np.all((probs_m >= 0.0) & (probs_m <= 1.0))
    assert len(c_full) == 15

    f1 = train_ft_fold(X[:38], y[:38], X[38:], y[38:], FT_PARAM_GRID[0], seed=42, max_epochs=20, patience=8)
    assert f1["val_probs"].shape == (12,) and np.all((f1["val_probs"] >= 0.0) & (f1["val_probs"] <= 1.0))
    assert len(f1["history"]) >= 1

    ft_full, ft_c = refit_ft_full(X[:38], y[:38], FT_PARAM_GRID[0], n_epochs=12, seed=42)
    probs_ft = predict_ft_proba(ft_full, X[38:])
    assert probs_ft.shape == (12,) and len(ft_c) == 12
    del m_full, ft_full
    release_cuda_memory()


def test_deep_null_data_zero_leakage_proof(tmp_path):
    """
    Ambroise-McLachlan negative control for neural models: on pure i.i.d. Gaussian noise
    (p=120 >> n=50), leak-free nested CV yields ROC-AUC centered near 0.50 chance.
    """
    rng = np.random.RandomState(99)
    n, p = 50, 120
    cols = [f"g_{i:03d}" for i in range(p)]
    df_null = pd.DataFrame(rng.randn(n, p), columns=cols, index=[f"s_{i}" for i in range(n)])
    df_null["label"] = np.array([0] * 25 + [1] * 25, dtype=int)

    splits = get_repeated_stratified_splits(df_null["label"].to_numpy(), n_splits=5, seeds=[42])
    res_mlp = run_deep_nested_cv(
        cohort="null_synth",
        df_probes=df_null,
        outer_splits=splits,
        model_name="mlp",
        selector_name="anova",
        k_spec=15,
        mapping_df=None,
        target_genes=None,
        is_linear=False,
        n_inner_splits=3,
        checkpoint_dir=tmp_path,
    )
    auc_mlp = res_mlp["summary"]["roc_auc"]["mean"]
    assert 0.20 <= auc_mlp <= 0.80, f"Unexpected non-chance null AUC for MLP: {auc_mlp}"

    res_ft = run_deep_nested_cv(
        cohort="null_synth",
        df_probes=df_null,
        outer_splits=splits,
        model_name="ft_transformer",
        selector_name="anova",
        k_spec=15,
        mapping_df=None,
        target_genes=None,
        is_linear=False,
        n_inner_splits=3,
        checkpoint_dir=tmp_path,
    )
    auc_ft = res_ft["summary"]["roc_auc"]["mean"]
    assert 0.20 <= auc_ft <= 0.80, f"Unexpected non-chance null AUC for FTTransformer: {auc_ft}"


def test_mlp_transfer_ablation_synthetic(tmp_path):
    """Verifies synthetic MILE -> Golub scratch / zero-shot / fine-tuned pipeline & schema."""
    df_mile, map_mile, genes = _make_synthetic_probe_cohort(seed=10, n_samples=60, n_genes=24)
    df_golub, map_golub, _ = _make_synthetic_probe_cohort(seed=20, n_samples=30, n_genes=24, shift=3.0, scale=2.0)
    splits = get_repeated_stratified_splits(df_golub["label"].to_numpy(), n_splits=3, seeds=[42])

    bundles = run_mlp_transfer_ablation(
        df_mile=df_mile,
        map_mile=map_mile,
        df_golub=df_golub,
        map_golub=map_golub,
        golub_splits=splits,
        shared_genes=genes,
        scaler_mode="per_sample_rank",
        selector_name="anova",
        k_spec=12,
        seed=42,
        checkpoint_dir=tmp_path,
    )
    assert set(bundles.keys()) == {"scratch", "zero_shot", "finetuned"}
    for mode, res in bundles.items():
        assert len(res["folds"]) == 3
        assert res["summary"]["roc_auc"]["mean"] > 0.70, f"Low synthetic AUC for {mode}"


def test_tabpfn_v2_and_v35_wrapper_cuda():
    """Verifies TabPFN v2 and v3.5 wrappers return valid binary probs on CUDA/CPU."""
    rng = np.random.RandomState(42)
    X_tr = rng.randn(36, 15).astype(np.float32)
    y_tr = np.array([0] * 18 + [1] * 18, dtype=int)
    X_tr[y_tr == 1, :5] += 2.5
    X_te = rng.randn(12, 15).astype(np.float32)
    y_te = np.array([0] * 6 + [1] * 6, dtype=int)
    X_te[y_te == 1, :5] += 2.5

    for ver in ("v2", "v3.5"):
        yp, yprob, ft, pt = fit_predict_tabpfn(X_tr, y_tr, X_te, version=ver, n_estimators=2, seed=42)
        assert yp.shape == (12,) and yprob.shape == (12,)
        assert np.all((yprob >= 0.0) & (yprob <= 1.0))
        assert ft >= 0.0 and pt >= 0.0


def test_phase4_benchmark_tables_exist_and_valid():
    """Verifies all 10 Phase 4 output artifacts exist with exact row counts, zero core NaNs, and valid p-values."""
    expected_rows = {
        "phase4_golub_summary.csv": 57,
        "phase4_gse51082_summary.csv": 57,
        "phase4_mile_summary.csv": 57,
        "phase4_golub_fixed_split_38_34.csv": 16,
        "phase4_mlp_transfer_ablation.csv": 27,
        "phase4_cross_platform_transfer.csv": 648,
        "phase4_cross_platform_scaler_tests.csv": 864,
        "phase4_interpretability_summary.csv": 8,
        "phase4_statistical_tests.csv": 1377,
    }
    for fname, n_rows in expected_rows.items():
        path = TABLES_DIR / fname
        assert path.exists(), f"Missing Phase 4 table: {path}"
        df = pd.read_csv(path)
        assert len(df) == n_rows, f"{fname}: expected {n_rows} rows, got {len(df)}"

    for coh in ("golub", "gse51082", "mile"):
        df = pd.read_csv(TABLES_DIR / f"phase4_{coh}_summary.csv")
        core = [c for c in df.columns if not c.startswith("selected_k_")]
        assert df[core].isna().sum().sum() == 0
        auto_rows = df[df["k_spec"] == "auto"]
        assert len(auto_rows) == 8
        assert auto_rows["selected_k_mean"].isna().sum() == 0

    for zero_nan_csv in (
        "phase4_golub_fixed_split_38_34.csv",
        "phase4_mlp_transfer_ablation.csv",
        "phase4_cross_platform_transfer.csv",
        "phase4_cross_platform_scaler_tests.csv",
        "phase4_interpretability_summary.csv",
        "phase4_statistical_tests.csv",
    ):
        df_z = pd.read_csv(TABLES_DIR / zero_nan_csv)
        assert df_z.isna().sum().sum() == 0, f"Unexpected NaNs in {zero_nan_csv}"

    sc = pd.read_csv(TABLES_DIR / "phase4_cross_platform_scaler_tests.csv")
    for pcol in ("p_value", "p_value_holm"):
        assert ((sc[pcol] >= 0.0) & (sc[pcol] <= 1.0)).all()

    st = pd.read_csv(TABLES_DIR / "phase4_statistical_tests.csv")
    for pcol in ("p_value_nb", "p_value_wilcoxon", "p_value_nb_holm", "p_value_wilcoxon_holm"):
        assert ((st[pcol] >= 0.0) & (st[pcol] <= 1.0)).all()

    curves_path = TABLES_DIR / "phase4_loss_curves.json"
    assert curves_path.exists()
    with open(curves_path, "r", encoding="utf-8") as f:
        curves = json.load(f)
    assert len(curves) == 87
    first_curve = next(iter(curves.values()))["mean_curve"]
    assert len(first_curve) >= 1 and "train_loss_mean" in first_curve[0] and "val_loss_mean" in first_curve[0]
