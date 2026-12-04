"""
CLI orchestrator for probe-to-gene symbol mapping and cross-platform cohort harmonization.

Executes:
1. Extraction and persistence of platform annotations (GPL80 for Golub, GPL96 for GSE51082, GPL570 for MILE).
2. Cross-platform overlap calculation, shared vocabulary persistence, and biomarker tracking tables (Rubric A3 & F5).
3. (Optional --collapse) Aggregation into gene-level matrices.
4. (Optional --harmonize) Alignment to the shared HUGO gene intersection across cohorts.

Usage:
    python -m src.data.map_genes
    python -m src.data.map_genes --target all --collapse --harmonize --strategy max_variance
    python -m src.data.map_genes --drop-multi-mapped
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Enable direct script execution: python src/data/map_genes.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.config import (
    ANNOTATIONS_DIR,
    GENE_DATA_DIR,
    HARMONIZED_DATA_DIR,
    PROBE_DATA_DIR,
    PROCESSED_DATA_DIR,
    TABLES_DIR,
)
from src.data.annotations import (
    collapse_dataset,
    extract_golub_annotations,
    extract_gse51082_annotations,
    extract_mile_annotations,
    generate_harmonization_report,
    get_shared_gene_symbols,
    harmonize_cohort_genes,
    save_shared_gene_vocabulary,
)


def run_mapping_pipeline(
    target: str = "all",
    strategy: str = "max_variance",
    drop_multi_mapped: bool = False,
    do_collapse: bool = False,
    do_harmonize: bool = False,
) -> None:
    print("\n" + "=" * 65)
    print("  LEUKEMIA SUBTYPE BENCHMARK - PROBE-TO-GENE MAPPING & HARMONIZATION")
    print("=" * 65)

    golub_mapping = None
    gse51082_mapping = None
    mile_mapping = None

    # 1. Extraction of annotations
    if target in ("golub", "all"):
        print("\n[*] Step 1A: Extracting Golub et al. (Hu6800 / GPL80) annotations...")
        golub_mapping = extract_golub_annotations(
            out_dir=ANNOTATIONS_DIR,
            drop_multi_mapped=drop_multi_mapped,
        )

    if target in ("gse51082", "all"):
        print("\n[*] Step 1B: Extracting GSE51082 / Agarwal et al. (HG-U133A / GPL96) annotations...")
        gse51082_mapping = extract_gse51082_annotations(
            out_dir=ANNOTATIONS_DIR,
            drop_multi_mapped=drop_multi_mapped,
        )

    if target in ("mile", "all"):
        print("\n[*] Step 1C: Extracting MILE / Haferlach et al. (HG-U133 Plus 2.0 / GPL570) annotations...")
        mile_mapping = extract_mile_annotations(
            out_dir=ANNOTATIONS_DIR,
            drop_multi_mapped=drop_multi_mapped,
        )

    # 2. Harmonization report, shared vocabulary, and biomarker tracking
    if golub_mapping is not None and gse51082_mapping is not None:
        print("\n[*] Step 2: Generating cross-platform harmonization & biomarker reports...")
        generate_harmonization_report(
            golub_mapping=golub_mapping,
            secondary_mapping=gse51082_mapping,
            secondary_name="Agarwal et al. (GSE51082)",
            mile_mapping=mile_mapping,
            out_dir=TABLES_DIR,
        )
        if mile_mapping is not None:
            shared_3way = get_shared_gene_symbols(golub_mapping, gse51082_mapping, mile_mapping)
            save_shared_gene_vocabulary(
                shared_genes=shared_3way,
                out_path=ANNOTATIONS_DIR / "shared_genes_3way.json",
            )

    def _locate_probe_file(name: str) -> Path:
        cand = PROBE_DATA_DIR / name
        if cand.exists():
            return cand
        return PROCESSED_DATA_DIR / name

    # 3. Optional Gene-level Collapsing
    if do_collapse:
        print(f"\n[*] Step 3: Collapsing probe-level matrices to gene level (Strategy: {strategy})...")
        if target in ("golub", "all") and golub_mapping is not None:
            train_p = _locate_probe_file("golub_train_38.parquet")
            test_p = _locate_probe_file("golub_test_34.parquet")
            full_p = _locate_probe_file("golub_full_72.parquet")

            if train_p.exists() and test_p.exists():
                print("    Collapsing Golub train/test splits with train-only variance fitting (Zero Leakage)...")
                train_df = pd.read_parquet(train_p)
                test_df = pd.read_parquet(test_p)
                c_train, c_test = collapse_dataset(
                    train_df=train_df,
                    test_df=test_df,
                    mapping_df=golub_mapping,
                    strategy=strategy,
                    drop_multi_mapped=drop_multi_mapped,
                )
                c_train.to_parquet(GENE_DATA_DIR / "golub_train_genes.parquet")
                c_test.to_parquet(GENE_DATA_DIR / "golub_test_genes.parquet")
                print(f"    [+] Saved: {GENE_DATA_DIR.name}/golub_train_genes.parquet (Shape: {c_train.shape})")
                print(f"    [+] Saved: {GENE_DATA_DIR.name}/golub_test_genes.parquet (Shape: {c_test.shape})")

            if full_p.exists():
                full_df = pd.read_parquet(full_p)
                c_full, _ = collapse_dataset(
                    train_df=full_df,
                    mapping_df=golub_mapping,
                    strategy=strategy,
                    drop_multi_mapped=drop_multi_mapped,
                )
                c_full.to_parquet(GENE_DATA_DIR / "golub_full_genes.parquet")
                print(f"    [+] Saved: {GENE_DATA_DIR.name}/golub_full_genes.parquet (Shape: {c_full.shape})")

        if target in ("gse51082", "all") and gse51082_mapping is not None:
            gse_aml_p = _locate_probe_file("gse51082_all_aml.parquet")
            if gse_aml_p.exists():
                gse_aml_df = pd.read_parquet(gse_aml_p)
                c_aml, _ = collapse_dataset(
                    train_df=gse_aml_df,
                    mapping_df=gse51082_mapping,
                    strategy=strategy,
                    drop_multi_mapped=drop_multi_mapped,
                )
                c_aml.to_parquet(GENE_DATA_DIR / "gse51082_all_aml_genes.parquet")
                print(f"    [+] Saved: {GENE_DATA_DIR.name}/gse51082_all_aml_genes.parquet (Shape: {c_aml.shape})")

            gse_eda_p = _locate_probe_file("gse51082_full_eda.parquet")
            if gse_eda_p.exists():
                gse_eda_df = pd.read_parquet(gse_eda_p)
                c_eda, _ = collapse_dataset(
                    train_df=gse_eda_df,
                    mapping_df=gse51082_mapping,
                    strategy=strategy,
                    drop_multi_mapped=drop_multi_mapped,
                )
                c_eda.to_parquet(GENE_DATA_DIR / "gse51082_full_eda_genes.parquet")
                print(f"    [+] Saved: {GENE_DATA_DIR.name}/gse51082_full_eda_genes.parquet (Shape: {c_eda.shape})")

        if target in ("mile", "all") and mile_mapping is not None:
            mile_p = _locate_probe_file("mile_all_aml.parquet")
            if mile_p.exists():
                mile_df = pd.read_parquet(mile_p)
                c_mile, _ = collapse_dataset(
                    train_df=mile_df,
                    mapping_df=mile_mapping,
                    strategy=strategy,
                    drop_multi_mapped=drop_multi_mapped,
                )
                c_mile.to_parquet(GENE_DATA_DIR / "mile_all_aml_genes.parquet")
                print(f"    [+] Saved: {GENE_DATA_DIR.name}/mile_all_aml_genes.parquet (Shape: {c_mile.shape})")

    # 4. Optional Cross-Platform Harmonization
    if do_harmonize:
        print("\n[*] Step 4: Harmonizing cohorts on shared HUGO gene symbols...")
        golub_full_p = _locate_probe_file("golub_full_72.parquet")
        gse_aml_p = _locate_probe_file("gse51082_all_aml.parquet")
        mile_p = _locate_probe_file("mile_all_aml.parquet")

        if golub_full_p.exists() and gse_aml_p.exists() and golub_mapping is not None and gse51082_mapping is not None:
            golub_df = pd.read_parquet(golub_full_p)
            gse_df = pd.read_parquet(gse_aml_p)
            mile_df = pd.read_parquet(mile_p) if (mile_p.exists() and mile_mapping is not None) else None
            harmonize_cohort_genes(
                golub_df=golub_df,
                secondary_df=gse_df,
                golub_mapping=golub_mapping,
                secondary_mapping=gse51082_mapping,
                secondary_name="gse51082",
                strategy=strategy,
                drop_multi_mapped=drop_multi_mapped,
                out_dir=HARMONIZED_DATA_DIR,
                mile_df=mile_df,
                mile_mapping=mile_mapping if mile_df is not None else None,
            )
        else:
            print("[!] Cannot harmonize: ensure required probe parquets and mappings are available.")

    print("\n[OK] Probe-to-gene mapping & harmonization pipeline finished successfully.")


def main():
    parser = argparse.ArgumentParser(
        description="Probe-to-Gene symbol mapping and cross-platform cohort harmonization."
    )
    parser.add_argument(
        "--dataset",
        "--target",
        dest="dataset",
        choices=["golub", "gse51082", "mile", "all"],
        default="all",
        help="Target cohort for annotation extraction: 'golub', 'gse51082', 'mile', or 'all' (default).",
    )
    parser.add_argument(
        "--strategy",
        choices=["max_variance", "mean", "median"],
        default="max_variance",
        help="Aggregation strategy for multi-probe genes: 'max_variance' (default), 'mean', or 'median'.",
    )
    parser.add_argument(
        "--drop-multi-mapped",
        action="store_true",
        help="Drop probes mapped to multiple genes (e.g. 'GENE1 /// GENE2') instead of taking the primary symbol.",
    )
    parser.add_argument(
        "--collapse",
        action="store_true",
        help="Collapse processed probe matrices into gene-level matrices.",
    )
    parser.add_argument(
        "--harmonize",
        action="store_true",
        help="Harmonize cohorts into identical shared-gene feature matrices.",
    )
    args = parser.parse_args()

    run_mapping_pipeline(
        target=args.dataset,
        strategy=args.strategy,
        drop_multi_mapped=args.drop_multi_mapped,
        do_collapse=args.collapse,
        do_harmonize=args.harmonize,
    )


if __name__ == "__main__":
    main()
