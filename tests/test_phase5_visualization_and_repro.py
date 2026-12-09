"""
Phase 5 Automated Verification Suite:
  - Compact plot cache & unified/runtime summary tables
  - Publication visualization engine (Figures 7-15 in academic & grayscale styles)
  - Curated flagship pretrained models & manifest SHA-256 + held-out inference checks
  - Single-command reproducibility orchestrator (src.experiments.run_all)
"""

from __future__ import annotations

import torch  # noqa: F401 - ensure PyTorch DLL initialization precedes NumPy/SciPy on Windows

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import pytest

from src.config import PROBE_DATA_DIR, PROJECT_ROOT, TABLES_DIR
from src.experiments.export_pretrained_models import PRETRAINED_DIR, verify_pretrained_models
from src.experiments.run_all import build_parser, run_pipeline
from src.visualization.benchmark_plots import generate_all_benchmark_figures
from src.visualization.plot_cache import build_unified_tables

EXPECTED_FIGS = [
    ("fig7", "fig7_zero_leakage_pipeline"),
    ("fig8", "fig8_cv_score_boxplots"),
    ("fig9", "fig9_roc_pr_curves"),
    ("fig10", "fig10_confusion_matrices"),
    ("fig11", "fig11_k_ablation_and_random_paradox"),
    ("fig12", "fig12_hyperparameter_sensitivity"),
    ("fig13", "fig13_neural_loss_curves_and_transfer"),
    ("fig14", "fig14_cross_platform_transfer_heatmap"),
    ("fig15", "fig15_feature_importance_and_biomarkers"),
]


def test_plot_data_cache_schema_and_size() -> None:
    cache_path = TABLES_DIR / "plot_data_cache.json"
    assert cache_path.exists(), "Missing outputs/tables/plot_data_cache.json"
    assert cache_path.stat().st_size < 10 * 1024 * 1024, "Plot cache must remain compact (<10 MB)"

    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    for key in (
        "cv_fold_scores",
        "roc_pr_curves",
        "confusion_matrices",
        "hyperparam_trials",
        "k_ablation",
        "interpretability",
    ):
        assert key in cache

    for cohort in ("golub", "gse51082", "mile"):
        assert set(cache["cv_fold_scores"][cohort].keys()) >= {
            "logreg",
            "svm",
            "rf",
            "mlp",
            "ft_transformer",
            "tabpfn_v2",
            "tabpfn_v35",
        }
    assert "mlp_finetuned" in cache["cv_fold_scores"]["golub"]
    assert len(cache["confusion_matrices"]["golub_fixed_38_34"]) == 6
    assert all(len(cache["hyperparam_trials"][m]) > 0 for m in ("logreg", "svm", "rf"))


def test_unified_and_runtime_tables_clean(tmp_path: Path) -> None:
    s_csv, r_csv = build_unified_tables(tables_dir=TABLES_DIR, out_dir=tmp_path)
    df_u = pd.read_csv(s_csv)
    df_r = pd.read_csv(r_csv)

    assert len(df_u) == 22
    assert int(df_u.isna().sum().sum()) == 0
    assert set(df_u["cohort"].unique()) == {"golub", "gse51082", "mile"}

    assert len(df_r) == 21
    assert int(df_r.isna().sum().sum()) == 0
    assert (df_r["fit_time_sec_mean"] > 0).all()


@pytest.mark.parametrize("style", ["academic", "grayscale"])
def test_benchmark_figures_render_dual_formats(tmp_path: Path, style: str) -> None:
    out = generate_all_benchmark_figures(style=style, out_dir=tmp_path, tables_dir=TABLES_DIR)
    assert set(out.keys()) == {k for k, _ in EXPECTED_FIGS}
    for key, base_name in EXPECTED_FIGS:
        png_p, pdf_p = out[key]
        assert png_p == tmp_path / f"{base_name}.png"
        assert pdf_p == tmp_path / f"{base_name}.pdf"
        assert png_p.exists() and png_p.stat().st_size > 5_000
        assert pdf_p.exists() and pdf_p.stat().st_size > 5_000


def test_pretrained_manifest_and_verification() -> None:
    manifest_path = PRETRAINED_DIR / "manifest.json"
    assert manifest_path.exists(), "Missing models/pretrained/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = manifest["models"]
    assert len(models) == 9
    assert manifest["total_size_mb"] < 25.0
    assert "PriorLabs" in manifest["tabpfn_licensing_note"]

    has_processed = (PROBE_DATA_DIR / "golub_test_34.parquet").exists()
    ok, msgs = verify_pretrained_models(pretrained_dir=PRETRAINED_DIR, run_inference=has_processed)
    assert ok, f"Verification failed: {msgs}"
    if has_processed:
        assert any("golub38_logreg_mi_k50" in m and "BalAcc=0.9750" in m for m in msgs)


def test_run_all_cli_parser_and_smoke(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args([])
    assert args.mode == "reproduce"
    assert args.style == "academic"

    timings = run_pipeline(
        mode="reproduce",
        stages=["tables", "figures", "verify"],
        style="academic",
        out_dir=tmp_path,
    )
    assert set(timings.keys()) == {"tables", "figures", "verify"}
    assert (tmp_path / "fig7_zero_leakage_pipeline.png").exists()
    assert (tmp_path / "fig15_feature_importance_and_biomarkers.pdf").exists()
    assert (PROJECT_ROOT / "README.md").exists()
