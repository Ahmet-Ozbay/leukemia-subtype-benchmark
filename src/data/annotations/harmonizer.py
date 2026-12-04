"""
Cross-platform gene harmonization and biomarker reporting across Golub, GSE51082, and MILE cohorts.
Aligns feature spaces to common HUGO gene symbols and outputs verification tables.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.config import ANNOTATIONS_DIR, HARMONIZED_DATA_DIR, TABLES_DIR
from src.features.collapser import collapse_dataset

KEY_BIOMARKERS = [
    {
        "gene_symbol": "CST3",
        "name": "Cystatin C",
        "clinical_role": "Classic AML-selective marker (Golub et al. 1999 top predictor)",
        "subtype_association": "AML",
    },
    {
        "gene_symbol": "CD33",
        "name": "Myeloid cell surface antigen CD33",
        "clinical_role": "Myeloid differentiation antigen, AML therapeutic target (Gemtuzumab)",
        "subtype_association": "AML",
    },
    {
        "gene_symbol": "CD19",
        "name": "B-lymphocyte antigen CD19",
        "clinical_role": "Definitive B-lineage surface marker, ALL diagnostic hallmark",
        "subtype_association": "ALL",
    },
    {
        "gene_symbol": "MPO",
        "name": "Myeloperoxidase",
        "clinical_role": "Specific enzyme marker of myeloid lineage, AML diagnostic standard",
        "subtype_association": "AML",
    },
    {
        "gene_symbol": "FAH",
        "name": "Fumarylacetoacetate hydrolase",
        "clinical_role": "AML discriminator identified in primary Golub predictor gene set",
        "subtype_association": "AML",
    },
    {
        "gene_symbol": "MME",
        "name": "Membrane metalloendopeptidase (CD10 / CALLA)",
        "clinical_role": "Common Acute Lymphoblastic Leukemia Antigen (CALLA), key ALL marker",
        "subtype_association": "ALL",
    },
    {
        "gene_symbol": "LYZ",
        "name": "Lysozyme",
        "clinical_role": "Monocytic/granulocytic marker elevated in AML subtype FAB M4/M5",
        "subtype_association": "AML",
    },
]


def df_to_markdown(df: pd.DataFrame) -> str:
    """Renders a pandas DataFrame as a GitHub-flavored Markdown table without tabulate dependency."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        row_str = [str(val).replace("|", "\\|") for val in row]
        lines.append("| " + " | ".join(row_str) + " |")
    return "\n".join(lines)


def get_shared_gene_symbols(*mappings: pd.DataFrame) -> List[str]:
    """Calculates the exact intersection of valid HUGO gene symbols across 2+ cohort mappings."""
    if len(mappings) < 2:
        raise ValueError("At least two annotation mapping DataFrames are required.")

    symbol_sets = []
    for mapping in mappings:
        syms = set(mapping[mapping["is_mapped"]]["gene_symbol"].dropna()) - {""}
        symbol_sets.append(syms)

    shared = set.intersection(*symbol_sets)
    return sorted(shared)


def save_shared_gene_vocabulary(
    shared_genes: Sequence[str],
    out_path: Path = ANNOTATIONS_DIR / "shared_genes_3way.json",
    cohorts: Sequence[str] = ("golub_GPL80", "gse51082_GPL96", "mile_GPL570"),
) -> Path:
    """Persists the static annotation-derived shared HUGO gene vocabulary to JSON (zero expression leakage)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cohorts": list(cohorts),
        "n_genes": len(shared_genes),
        "source": "Static NCBI GEO GPL annotation intersection (zero expression data used)",
        "genes": list(shared_genes),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"    [+] Saved shared gene vocabulary ({len(shared_genes)} genes) -> {out_path.name}")
    return out_path


def load_shared_gene_vocabulary(
    path: Path = ANNOTATIONS_DIR / "shared_genes_3way.json",
) -> List[str]:
    """Loads the static annotation-derived shared HUGO gene vocabulary."""
    if not path.exists():
        raise FileNotFoundError(
            f"Shared gene vocabulary not found at {path}. "
            "Run 'python -m src.data.map_genes --target all' first."
        )
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return list(payload["genes"])


def generate_harmonization_report(
    golub_mapping: pd.DataFrame,
    secondary_mapping: pd.DataFrame,
    secondary_name: str = "Agarwal et al. (GSE51082)",
    mile_mapping: Optional[pd.DataFrame] = None,
    out_dir: Path = TABLES_DIR,
) -> Dict[str, pd.DataFrame]:
    """
    Generates and persists side-by-side harmonization specification tables (Rubric A3 & F5)
    and canonical leukemia biomarker mapping tables for 2 or 3 platforms.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    mappings = [golub_mapping, secondary_mapping]
    if mile_mapping is not None:
        mappings.append(mile_mapping)

    shared_genes = get_shared_gene_symbols(*mappings)
    g_mapped = golub_mapping[golub_mapping["is_mapped"]]
    sec_mapped = secondary_mapping[secondary_mapping["is_mapped"]]

    g_syms_count = g_mapped["gene_symbol"].nunique()
    sec_syms_count = sec_mapped["gene_symbol"].nunique()
    g_cov = (len(shared_genes) / g_syms_count) * 100 if g_syms_count else 0.0
    sec_cov = (len(shared_genes) / sec_syms_count) * 100 if sec_syms_count else 0.0

    mile_col = "MILE (GSE13159)"
    if mile_mapping is not None:
        mile_mapped = mile_mapping[mile_mapping["is_mapped"]]
        mile_syms_count = mile_mapped["gene_symbol"].nunique()
        mile_cov = (len(shared_genes) / mile_syms_count) * 100 if mile_syms_count else 0.0

    def _row(metric: str, g_val: str, s_val: str, m_val: Optional[str] = None) -> Dict[str, str]:
        rec = {
            "Metric": metric,
            "Golub et al. (1999)": g_val,
            secondary_name: s_val,
        }
        if mile_mapping is not None and m_val is not None:
            rec[mile_col] = m_val
        return rec

    summary_data = [
        _row("Cohort / Publication", "Golub et al. (1999)", secondary_name, "Haferlach et al. (2010)"),
        _row("GEO Platform ID", "GPL80", "GPL96", "GPL570"),
        _row("Array Platform Name", "Affymetrix HuGeneFL (Hu6800)", "Affymetrix Human Genome U133A", "Affymetrix Human Genome U133 Plus 2.0"),
        _row("Total Probe Sets (p)", str(len(golub_mapping)), str(len(secondary_mapping)), str(len(mile_mapping)) if mile_mapping is not None else None),
        _row(
            "Mapped Probes to HUGO Symbols",
            f"{len(g_mapped)} ({len(g_mapped)/len(golub_mapping):.1%})",
            f"{len(sec_mapped)} ({len(sec_mapped)/len(secondary_mapping):.1%})",
            f"{len(mile_mapped)} ({len(mile_mapped)/len(mile_mapping):.1%})" if mile_mapping is not None else None,
        ),
        _row(
            "Control & Unmapped Probes",
            str(len(golub_mapping) - len(g_mapped)),
            str(len(secondary_mapping) - len(sec_mapped)),
            str(len(mile_mapping) - len(mile_mapped)) if mile_mapping is not None else None,
        ),
        _row("Unique HUGO Gene Symbols", str(g_syms_count), str(sec_syms_count), str(mile_syms_count) if mile_mapping is not None else None),
        _row(
            "Cross-Platform Overlapping Genes",
            f"{len(shared_genes)} ({g_cov:.1f}% of Golub genes)",
            f"{len(shared_genes)} ({sec_cov:.1f}% of {secondary_name} genes)",
            f"{len(shared_genes)} ({mile_cov:.1f}% of MILE genes)" if mile_mapping is not None else None,
        ),
    ]

    summary_df = pd.DataFrame(summary_data)
    summary_csv = out_dir / "gene_harmonization_summary.csv"
    summary_md = out_dir / "gene_harmonization_summary.md"
    summary_df.to_csv(summary_csv, index=False)
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write("# Cross-Platform Microarray Cohort Harmonization Summary\n\n")
        f.write(df_to_markdown(summary_df))
        f.write("\n")

    biomarker_rows = []
    for bm in KEY_BIOMARKERS:
        sym = bm["gene_symbol"]
        g_probes = golub_mapping[golub_mapping["gene_symbol"] == sym]["probe_id"].tolist()
        sec_probes = secondary_mapping[secondary_mapping["gene_symbol"] == sym]["probe_id"].tolist()

        row_dict = {
            "Gene Symbol": sym,
            "Full Name": bm["name"],
            "Diagnostic Role": bm["clinical_role"],
            "Subtype": bm["subtype_association"],
            "Golub (Hu6800 / GPL80) Probes": ", ".join(g_probes) if g_probes else "N/A",
            f"{secondary_name} (GPL96) Probes": ", ".join(sec_probes) if sec_probes else "N/A",
        }
        if mile_mapping is not None:
            m_probes = mile_mapping[mile_mapping["gene_symbol"] == sym]["probe_id"].tolist()
            row_dict["MILE (GPL570) Probes"] = ", ".join(m_probes) if m_probes else "N/A"
            row_dict["Cross-Platform Match"] = "Yes" if (g_probes and sec_probes and m_probes) else "No"
        else:
            row_dict["Cross-Platform Match"] = "Yes" if (g_probes and sec_probes) else "No"

        biomarker_rows.append(row_dict)

    biomarker_df = pd.DataFrame(biomarker_rows)
    biomarker_csv = out_dir / "biomarker_probe_mapping.csv"
    biomarker_md = out_dir / "biomarker_probe_mapping.md"
    biomarker_df.to_csv(biomarker_csv, index=False)
    with open(biomarker_md, "w", encoding="utf-8") as f:
        f.write("# Canonical Leukemia Subtype Biomarker Cross-Platform Mapping\n\n")
        f.write(df_to_markdown(biomarker_df))
        f.write("\n")

    print(f"    [+] Saved harmonization summary: {summary_csv.name} and {summary_md.name}")
    print(f"    [+] Saved biomarker validation:  {biomarker_csv.name} and {biomarker_md.name}")

    return {"summary": summary_df, "biomarkers": biomarker_df}


def harmonize_cohort_genes(
    golub_df: pd.DataFrame,
    secondary_df: pd.DataFrame,
    golub_mapping: pd.DataFrame,
    secondary_mapping: pd.DataFrame,
    secondary_name: str = "gse51082",
    strategy: str = "max_variance",
    drop_multi_mapped: bool = False,
    out_dir: Path = HARMONIZED_DATA_DIR,
    mile_df: Optional[pd.DataFrame] = None,
    mile_mapping: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, ...]:
    """
    Collapses cohorts to shared HUGO gene symbols for EDA and cross-platform diagnostics.
    Note: Supervised Phase 2+ modeling uses ProbeCollapser inside CV folds from probe-level data.
    """
    mappings = [golub_mapping, secondary_mapping]
    if mile_mapping is not None:
        mappings.append(mile_mapping)
    shared_genes = get_shared_gene_symbols(*mappings)

    print(f"[*] Harmonizing cohorts on {len(shared_genes)} shared HUGO gene symbols (Strategy: {strategy})...")

    golub_collapsed, _ = collapse_dataset(
        train_df=golub_df,
        mapping_df=golub_mapping,
        strategy=strategy,
        drop_multi_mapped=drop_multi_mapped,
        target_genes=shared_genes,
    )
    sec_collapsed, _ = collapse_dataset(
        train_df=secondary_df,
        mapping_df=secondary_mapping,
        strategy=strategy,
        drop_multi_mapped=drop_multi_mapped,
        target_genes=shared_genes,
    )

    meta_cols = ["label", "subtype"]
    golub_harmonized = pd.concat([golub_collapsed[shared_genes], golub_collapsed[meta_cols]], axis=1)
    sec_harmonized = pd.concat([sec_collapsed[shared_genes], sec_collapsed[meta_cols]], axis=1)

    assert list(golub_harmonized.columns) == list(sec_harmonized.columns), "Harmonized feature columns do not match!"
    assert not golub_harmonized.isna().any().any(), "Harmonized Golub matrix contains NaNs!"
    assert not sec_harmonized.isna().any().any(), f"Harmonized {secondary_name} matrix contains NaNs!"

    out_dir.mkdir(parents=True, exist_ok=True)
    golub_out = out_dir / "golub_harmonized_genes.parquet"
    sec_out = out_dir / f"{secondary_name}_harmonized_genes.parquet"
    golub_harmonized.to_parquet(golub_out)
    sec_harmonized.to_parquet(sec_out)
    print(f"    [+] Saved: {golub_out.name} (Shape: {golub_harmonized.shape})")
    print(f"    [+] Saved: {sec_out.name} (Shape: {sec_harmonized.shape})")

    if mile_df is not None and mile_mapping is not None:
        mile_collapsed, _ = collapse_dataset(
            train_df=mile_df,
            mapping_df=mile_mapping,
            strategy=strategy,
            drop_multi_mapped=drop_multi_mapped,
            target_genes=shared_genes,
        )
        mile_harmonized = pd.concat([mile_collapsed[shared_genes], mile_collapsed[meta_cols]], axis=1)
        assert list(golub_harmonized.columns) == list(mile_harmonized.columns), "MILE harmonized columns do not match!"
        assert not mile_harmonized.isna().any().any(), "Harmonized MILE matrix contains NaNs!"
        mile_out = out_dir / "mile_harmonized_genes.parquet"
        mile_harmonized.to_parquet(mile_out)
        print(f"    [+] Saved: {mile_out.name} (Shape: {mile_harmonized.shape})")
        return golub_harmonized, sec_harmonized, mile_harmonized

    return golub_harmonized, sec_harmonized
