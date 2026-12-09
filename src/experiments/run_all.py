"""
Single-Command Reproducibility & Benchmark Orchestrator (F9).

Modes:
  - ``reproduce`` (default, < 1 minute):
      1. Rebuilds unified summary & runtime cost tables from tracked CSVs.
      2. Regenerates all Phase 5 publication figures (``fig7``-``fig15``) from tracked
         ``outputs/tables/plot_data_cache.json`` and Phase 2-4 CSV/JSON tables, plus EDA
         ``fig1``-``fig6`` whenever processed datasets are present locally.
      3. Verifies SHA-256 checksums for all 9 curated checkpoints in
         ``models/pretrained/manifest.json`` and runs live held-out inference checks
         when processed datasets exist locally.

  - ``full`` (checkpoint-resumable end-to-end scratch execution):
      Runs Data Acquisition -> Dataset Preprocessing -> 3-Way HUGO Harmonization ->
      EDA (Figs 1-6) -> Phase 2 Classical Benchmark -> Phase 3 External & Transfer ->
      Phase 4 Deep Learning & TabPFN -> Plot Cache & Tables -> Flagship Export ->
      Publication Figures (Figs 7-15) -> Held-Out Verification.

  - ``--stages <comma-list>``:
      Selective execution from:
      ``{data,eda,phase2,phase3,phase4,cache,tables,export_models,figures,verify}``.

Usage:
    python -m src.experiments.run_all
    python -m src.experiments.run_all --mode full --skip-download
    python -m src.experiments.run_all --stages tables,figures,verify --style academic
"""

from __future__ import annotations

import torch  # noqa: F401 - ensure PyTorch DLL initialization precedes NumPy/SciPy on Windows

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, PROBE_DATA_DIR, TABLES_DIR
from src.experiments.export_pretrained_models import (
    export_all_pretrained_models,
    verify_pretrained_models,
)
from src.visualization.benchmark_plots import generate_all_benchmark_figures
from src.visualization.plot_cache import build_plot_data_cache, build_unified_tables

VALID_STAGES: Tuple[str, ...] = (
    "data",
    "eda",
    "phase2",
    "phase3",
    "phase4",
    "cache",
    "tables",
    "export_models",
    "figures",
    "verify",
)

REPRODUCE_STAGES: Tuple[str, ...] = ("tables", "figures", "verify")
FULL_STAGES: Tuple[str, ...] = (
    "data",
    "eda",
    "phase2",
    "phase3",
    "phase4",
    "cache",
    "tables",
    "export_models",
    "figures",
    "verify",
)


def _run_module(module: str, extra_args: Sequence[str] = ()) -> None:
    cmd = [sys.executable, "-m", module, *extra_args]
    print(f"[*] Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def _processed_data_available() -> bool:
    required = [
        PROBE_DATA_DIR / "golub_full_72.parquet",
        PROBE_DATA_DIR / "golub_train_38.parquet",
        PROBE_DATA_DIR / "golub_test_34.parquet",
        PROBE_DATA_DIR / "gse51082_all_aml.parquet",
        PROBE_DATA_DIR / "mile_all_aml.parquet",
    ]
    return all(p.exists() for p in required)


def run_pipeline(
    mode: str = "reproduce",
    stages: Optional[Sequence[str]] = None,
    style: str = "academic",
    skip_download: bool = False,
    force: bool = False,
    out_dir: Path = FIGURES_DIR,
) -> Dict[str, float]:
    """Executes selected stages of the reproducible leukemia subtype benchmark."""
    if stages is not None:
        stage_list = [s.strip().lower() for s in stages if s.strip()]
    elif mode == "reproduce":
        stage_list = list(REPRODUCE_STAGES)
    elif mode == "full":
        stage_list = list(FULL_STAGES)
    else:
        raise ValueError(f"Unknown mode '{mode}'. Expected 'reproduce' or 'full'.")

    invalid = [s for s in stage_list if s not in VALID_STAGES]
    if invalid:
        raise ValueError(f"Unknown stage(s) {invalid}. Valid stages: {VALID_STAGES}")

    timings: Dict[str, float] = {}
    t_total = time.perf_counter()

    print("=" * 72)
    print(f"  LEUKEMIA SUBTYPE BENCHMARK - RUNNER (mode={mode}, style={style})")
    print(f"  Stages: {', '.join(stage_list)}")
    print("=" * 72)

    for stage in stage_list:
        t0 = time.perf_counter()

        if stage == "data":
            if not skip_download:
                _run_module("src.data.download_data", ["--dataset", "all"])
            _run_module("src.data.make_dataset", ["--dataset", "all"])
            _run_module("src.data.map_genes", ["--dataset", "all", "--collapse", "--harmonize"])

        elif stage == "eda":
            if _processed_data_available():
                _run_module("src.visualization.eda", ["--style", style])
                _run_module("src.visualization.mile_eda", ["--style", style])
            else:
                print("[!] Processed datasets absent locally; skipping raw EDA regeneration.")

        elif stage == "phase2":
            args = ["--stage", "all"] + (["--force"] if force else [])
            _run_module("src.experiments.run_golub_benchmark", args)

        elif stage == "phase3":
            args = ["--cohort", "all", "--stage", "all"] + (["--force"] if force else [])
            _run_module("src.experiments.run_external_benchmarks", args)
            xfer_args = ["--stage", "all"] + (["--force"] if force else [])
            _run_module("src.experiments.run_cross_platform_transfer", xfer_args)

        elif stage == "phase4":
            args = ["--stage", "all"] + (["--force"] if force else [])
            _run_module("src.experiments.run_phase4_deep_and_transformers", args)

        elif stage == "cache":
            cache_path = build_plot_data_cache(tables_dir=TABLES_DIR)
            print(f"[+] Built plot cache: {cache_path}")

        elif stage == "tables":
            s_csv, r_csv = build_unified_tables(tables_dir=TABLES_DIR)
            print(f"[+] Rebuilt unified tables: {s_csv.name}, {r_csv.name}")

        elif stage == "export_models":
            manifest = export_all_pretrained_models()
            print(f"[+] Exported flagship pretrained models: {manifest}")

        elif stage == "figures":
            if _processed_data_available() and out_dir == FIGURES_DIR:
                _run_module("src.visualization.eda", ["--style", style])
                _run_module("src.visualization.mile_eda", ["--style", style])
            elif not _processed_data_available():
                print("[i] Processed cohorts absent; regenerating Benchmark Figures 7-15 from tracked plot cache.")
            out = generate_all_benchmark_figures(style=style, out_dir=out_dir, tables_dir=TABLES_DIR)
            print(f"[+] Generated {len(out)} publication benchmark figures in {out_dir}")

        elif stage == "verify":
            ok, msgs = verify_pretrained_models(run_inference=True)
            for msg in msgs:
                print("   ", msg)
            if not ok:
                raise RuntimeError("Pretrained model verification failed.")

        timings[stage] = round(time.perf_counter() - t0, 2)
        print(f"[OK] Stage '{stage}' completed in {timings[stage]:.2f}s")

    total_sec = round(time.perf_counter() - t_total, 2)
    print("-" * 72)
    print(f"[DONE] All {len(stage_list)} stage(s) succeeded in {total_sec:.2f}s.")
    return timings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Single-command reproducibility runner for Leukemia Subtype Benchmark."
    )
    parser.add_argument(
        "--mode",
        choices=["reproduce", "full"],
        default="reproduce",
        help="Execution mode: 'reproduce' (<1 min, default) or 'full' (scratch end-to-end).",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="",
        help=f"Optional comma-separated stages from {VALID_STAGES}.",
    )
    parser.add_argument(
        "--style",
        choices=["academic", "grayscale", "vibrant"],
        default="academic",
        help="Visualization palette preset (default: academic).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="In --mode full, skip dataset downloading if raw files are already staged.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="In --mode full, recompute completed CV checkpoints.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Target directory for generated figures (default: outputs/figures).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()] or None
    run_pipeline(
        mode=args.mode,
        stages=stages,
        style=args.style,
        skip_download=args.skip_download,
        force=args.force,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
