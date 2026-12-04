"""
NCBI GEO Platform (GPL) annotation parser for Leukemia Subtype Benchmark.
Extracts, cleans, and standardizes probe-to-gene mappings for:
- Affymetrix HuGeneFL / Hu6800 (GEO GPL80) -> Golub et al. (1999)
- Affymetrix HG-U133A (GEO GPL96) -> Agarwal et al. (GSE51082)
- Affymetrix HG-U133 Plus 2.0 (GEO GPL570) -> MILE Study (GSE13159)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Tuple

import pandas as pd

from src.config import (
    ANNOTATIONS_DIR,
    EXTERNAL_DATA_DIR,
    PROBE_DATA_DIR,
    PROCESSED_DATA_DIR,
)

META_COLS = {"label", "subtype", "tissue", "disease", "stage", "patient_id", "sample_id", "title"}


def clean_symbol(val: object) -> str:
    """Sanitizes raw symbol string, removing whitespace and nan representations."""
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if s.lower() in ("nan", "none", "", "---"):
        return ""
    return s


def extract_primary_symbol_and_entrez(raw_sym: str, raw_entrez: str) -> tuple[str, str]:
    """
    Extracts primary gene symbol and corresponding Entrez ID.
    If multiple symbols are present (separated by '///'), prioritizes official
    HUGO symbols over uncharacterized LOC... identifiers.
    """
    if not raw_sym:
        return "", ""
    parts = [p.strip() for p in raw_sym.split("///") if p.strip()]
    entrez_parts = [p.strip() for p in raw_entrez.split("///") if p.strip()] if raw_entrez else []

    canonical_indices = [i for i, p in enumerate(parts) if not p.upper().startswith("LOC")]
    if canonical_indices:
        idx = canonical_indices[0]
        sym = parts[idx]
        eid = entrez_parts[idx] if idx < len(entrez_parts) else (entrez_parts[0] if entrez_parts else "")
    elif parts:
        sym = parts[0]
        eid = entrez_parts[0] if entrez_parts else ""
    else:
        sym = ""
        eid = ""
    return sym, eid


def _parse_gpl_table(
    table: pd.DataFrame,
    drop_multi_mapped: bool = False,
    extra_controls: Iterable[str] = (),
) -> pd.DataFrame:
    """Parses a GEOparse GPL table DataFrame into standardized probe-to-gene schema."""
    extra_ctrl_set = set(extra_controls)
    ids = table["ID"].tolist()
    syms = table["Gene Symbol"].tolist() if "Gene Symbol" in table.columns else [""] * len(table)
    entrezs = table["ENTREZ_GENE_ID"].tolist() if "ENTREZ_GENE_ID" in table.columns else [""] * len(table)
    titles = table["Gene Title"].tolist() if "Gene Title" in table.columns else [""] * len(table)

    records = []
    for raw_id, raw_s, raw_e, raw_t in zip(ids, syms, entrezs, titles):
        probe_id = str(raw_id).strip()
        raw_sym = clean_symbol(raw_s)
        is_multi = "///" in raw_sym
        is_ctrl = probe_id.startswith("AFFX-") or probe_id in extra_ctrl_set

        raw_entrez = clean_symbol(raw_e)
        gene_title = clean_symbol(raw_t)

        if drop_multi_mapped and is_multi:
            gene_symbol = ""
            entrez_id = ""
        else:
            gene_symbol, entrez_id = extract_primary_symbol_and_entrez(raw_sym, raw_entrez)

        is_mapped = bool(gene_symbol and not is_ctrl)

        records.append(
            {
                "probe_id": probe_id,
                "gene_symbol": gene_symbol,
                "entrez_id": entrez_id,
                "gene_title": gene_title,
                "raw_symbol": raw_sym,
                "is_multi_mapped": is_multi,
                "is_control": is_ctrl,
                "is_mapped": is_mapped,
            }
        )

    return pd.DataFrame(records)


def parse_gpl80_annotations(
    gpl_path: Optional[Path] = None,
    drop_multi_mapped: bool = False,
) -> pd.DataFrame:
    """
    Parses GPL80 (HuGeneFL / Hu6800) annotation table.
    Downloads from NCBI GEO if local file not found in data/external/.
    """
    import GEOparse

    if gpl_path is None:
        gpl_path = EXTERNAL_DATA_DIR / "GPL80.txt"

    if not gpl_path.exists():
        print(f"[*] GPL80 annotation not found at {gpl_path}. Fetching from NCBI GEO...")
        EXTERNAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
        GEOparse.get_GEO("GPL80", destdir=str(EXTERNAL_DATA_DIR), silent=True)

    table = GEOparse.parse_GPL(str(gpl_path)).table
    return _parse_gpl_table(table, drop_multi_mapped=drop_multi_mapped, extra_controls=("hum_alu_at",))


def parse_gpl96_annotations(
    soft_path: Optional[Path] = None,
    drop_multi_mapped: bool = False,
) -> pd.DataFrame:
    """
    Parses GPL96 (HG-U133A) annotation table from external cache or NCBI GEO.
    """
    import GEOparse

    cached_gpl = EXTERNAL_DATA_DIR / "GPL96.txt"
    if cached_gpl.exists():
        table = GEOparse.parse_GPL(str(cached_gpl)).table
    else:
        if soft_path is not None and soft_path.exists():
            print(f"[*] Extracting GPL96 from {soft_path.name}...")
            gse = GEOparse.get_GEO(filepath=str(soft_path), silent=True)
            if "GPL96" in gse.gpls:
                table = gse.gpls["GPL96"].table
            else:
                raise KeyError(f"GPL96 not found in {soft_path}. Available GPLs: {list(gse.gpls.keys())}")
        else:
            print("[*] Fetching GPL96 from NCBI GEO...")
            EXTERNAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
            gpl = GEOparse.get_GEO("GPL96", destdir=str(EXTERNAL_DATA_DIR), silent=True)
            table = gpl.table

    return _parse_gpl_table(table, drop_multi_mapped=drop_multi_mapped)


def parse_gpl570_annotations(
    gpl_path: Optional[Path] = None,
    drop_multi_mapped: bool = False,
) -> pd.DataFrame:
    """
    Parses GPL570 (HG-U133 Plus 2.0) annotation table from external cache or NCBI GEO.
    """
    import GEOparse

    if gpl_path is None:
        gpl_path = EXTERNAL_DATA_DIR / "GPL570.txt"

    if not gpl_path.exists():
        print(f"[*] GPL570 annotation not found at {gpl_path}. Fetching from NCBI GEO...")
        EXTERNAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
        GEOparse.get_GEO("GPL570", destdir=str(EXTERNAL_DATA_DIR), silent=True)

    table = GEOparse.parse_GPL(str(gpl_path)).table
    return _parse_gpl_table(table, drop_multi_mapped=drop_multi_mapped)


def _save_and_validate_mapping(
    df: pd.DataFrame,
    cohort: str,
    probe_candidates: Tuple[Path, ...],
    out_dir: Path,
    platform_label: str,
) -> pd.DataFrame:
    """Validates probe coverage against processed Parquet (if present) and writes CSV/Parquet."""
    out_dir.mkdir(parents=True, exist_ok=True)

    for cand in probe_candidates:
        if cand.exists():
            data_df = pd.read_parquet(cand)
            feature_probes = [c for c in data_df.columns if c not in META_COLS]
            annotated_probes = set(df["probe_id"])
            missing = set(feature_probes) - annotated_probes
            assert len(missing) == 0, f"{cohort} features missing from {platform_label} annotation: {len(missing)} probes"
            break

    parquet_path = out_dir / f"{cohort}_probe_to_gene.parquet"
    csv_path = out_dir / f"{cohort}_probe_to_gene.csv"
    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)

    print(f"    [+] Saved {cohort} annotations: {parquet_path.name} ({len(df)} probes, {df['is_mapped'].sum()} mapped)")
    return df


def extract_golub_annotations(
    out_dir: Path = ANNOTATIONS_DIR,
    drop_multi_mapped: bool = False,
) -> pd.DataFrame:
    """Extracts Golub (GPL80) probe mapping and persists to Parquet and CSV."""
    df = parse_gpl80_annotations(drop_multi_mapped=drop_multi_mapped)
    return _save_and_validate_mapping(
        df,
        cohort="golub",
        probe_candidates=(PROBE_DATA_DIR / "golub_full_72.parquet", PROCESSED_DATA_DIR / "golub_full_72.parquet"),
        out_dir=out_dir,
        platform_label="GPL80",
    )


def extract_gse51082_annotations(
    out_dir: Path = ANNOTATIONS_DIR,
    drop_multi_mapped: bool = False,
) -> pd.DataFrame:
    """Extracts GSE51082 (GPL96 / HG-U133A) probe mapping and persists to Parquet and CSV."""
    df = parse_gpl96_annotations(drop_multi_mapped=drop_multi_mapped)
    return _save_and_validate_mapping(
        df,
        cohort="gse51082",
        probe_candidates=(PROBE_DATA_DIR / "gse51082_all_aml.parquet", PROBE_DATA_DIR / "gse51082_full_eda.parquet"),
        out_dir=out_dir,
        platform_label="GPL96",
    )


def extract_mile_annotations(
    out_dir: Path = ANNOTATIONS_DIR,
    drop_multi_mapped: bool = False,
) -> pd.DataFrame:
    """Extracts MILE (GPL570 / HG-U133 Plus 2.0) probe mapping and persists to Parquet and CSV."""
    df = parse_gpl570_annotations(drop_multi_mapped=drop_multi_mapped)
    return _save_and_validate_mapping(
        df,
        cohort="mile",
        probe_candidates=(PROBE_DATA_DIR / "mile_all_aml.parquet", PROBE_DATA_DIR / "mile_full.parquet"),
        out_dir=out_dir,
        platform_label="GPL570",
    )


def load_annotation_mapping(
    cohort: str,
    annotations_dir: Path = ANNOTATIONS_DIR,
    drop_multi_mapped: bool = False,
) -> pd.DataFrame:
    """
    Loads cached probe-to-gene mapping table for a cohort, or parses it if not yet cached.
    """
    cohort = cohort.lower().strip()
    parquet_path = annotations_dir / f"{cohort}_probe_to_gene.parquet"
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
        if drop_multi_mapped:
            df = df.copy()
            df.loc[df["is_multi_mapped"], "gene_symbol"] = ""
            df.loc[df["is_multi_mapped"], "is_mapped"] = False
        return df

    if cohort == "golub":
        return extract_golub_annotations(out_dir=annotations_dir, drop_multi_mapped=drop_multi_mapped)
    if cohort == "gse51082":
        return extract_gse51082_annotations(out_dir=annotations_dir, drop_multi_mapped=drop_multi_mapped)
    if cohort == "mile":
        return extract_mile_annotations(out_dir=annotations_dir, drop_multi_mapped=drop_multi_mapped)
    raise ValueError(f"Unknown cohort '{cohort}'. Supported: 'golub', 'gse51082', 'mile'.")
