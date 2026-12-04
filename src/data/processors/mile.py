"""
MILE Study (GSE13159) cohort processor.
Single-pass streaming parser for NCBI GEO GSE13159 SOFT archive:
- Extracts embedded GPL570 annotation table to data/external/GPL570.txt (if missing).
- Maps all 18 official MILE clinical classes into binary ALL (0, n=750) vs. AML (1, n=542)
  and non-acute excluded classes (-1, n=804).
- Extracts official DQN3 beta-quantile normalized VALUE signal across biological probes
  (excluding AFFX- controls), persisting clean Parquet artifacts without OOM risk.
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import EXTERNAL_DATA_DIR, LABEL_MAP, PROBE_DATA_DIR, RAW_DATA_DIR
from src.data.processors.base import BaseDatasetProcessor
from src.data.processors.geo_utils import locate_geo_soft_file

# Explicit mapping for all 18 official MILE (GSE13159) leukemia classes
MILE_CLASS_MAP: Dict[str, Tuple[str, int]] = {
    # 8 ALL subtypes (total n = 750)
    "c-ALL/Pre-B-ALL without t(9;22)": ("ALL", LABEL_MAP["ALL"]),
    "T-ALL": ("ALL", LABEL_MAP["ALL"]),
    "c-ALL/Pre-B-ALL with t(9;22)": ("ALL", LABEL_MAP["ALL"]),
    "Pro-B-ALL with t(11q23)/MLL": ("ALL", LABEL_MAP["ALL"]),
    "ALL with t(12;21)": ("ALL", LABEL_MAP["ALL"]),
    "ALL with hyperdiploid karyotype": ("ALL", LABEL_MAP["ALL"]),
    "ALL with t(1;19)": ("ALL", LABEL_MAP["ALL"]),
    "mature B-ALL with t(8;14)": ("ALL", LABEL_MAP["ALL"]),
    # 6 AML subtypes (total n = 542)
    "AML with normal karyotype + other abnormalities": ("AML", LABEL_MAP["AML"]),
    "AML complex aberrant karyotype": ("AML", LABEL_MAP["AML"]),
    "AML with t(8;21)": ("AML", LABEL_MAP["AML"]),
    "AML with t(11q23)/MLL": ("AML", LABEL_MAP["AML"]),
    "AML with t(15;17)": ("AML", LABEL_MAP["AML"]),
    "AML with inv(16)/t(16;16)": ("AML", LABEL_MAP["AML"]),
    # 4 Excluded non-acute / healthy classes (total n = 804)
    "CLL": ("CLL", -1),
    "MDS": ("MDS", -1),
    "CML": ("CML", -1),
    "Non-leukemia and healthy bone marrow": ("Non-leukemia", -1),
}


def _normalize_tissue(raw_tissue: str) -> str:
    """Standardizes MILE tissue strings into canonical labels matching GSE51082."""
    t = raw_tissue.strip().lower()
    if t == "bone marrow":
        return "Bone marrow"
    if t == "peripheral blood":
        return "Peripheral blood"
    return raw_tissue.strip() or "Unknown"


def _extract_stage(title: str) -> str:
    """Extracts MILE study stage ('Stage 1' / 'Stage 2') from sample title."""
    m = re.search(r"stage\s*(\d+)", title, flags=re.IGNORECASE)
    if m:
        return f"Stage {m.group(1)}"
    return "Unknown"


class MileProcessor(BaseDatasetProcessor):
    """Streaming processor for MILE Study (GSE13159 / GPL570)."""

    def __init__(
        self,
        raw_dir: Path = RAW_DATA_DIR,
        out_dir: Path = PROBE_DATA_DIR,
        external_dir: Path = EXTERNAL_DATA_DIR,
    ):
        super().__init__(raw_dir=raw_dir, out_dir=out_dir)
        self.external_dir = external_dir

    def name(self) -> str:
        return "mile"

    def process(self) -> Dict[str, pd.DataFrame]:
        print("[*] Processing MILE Study (GSE13159 / GPL570) via single-pass streaming...")
        soft_path = locate_geo_soft_file(
            search_dirs=[self.raw_dir / "mile_study", self.raw_dir],
            pattern="GSE13159*.soft*",
            cohort_name="MILE GSE13159",
            download_arg="mile",
        )

        gpl_out = self.external_dir / "GPL570.txt"
        write_gpl = not gpl_out.exists() or gpl_out.stat().st_size < 10240
        gpl_lines: List[str] = []
        in_platform = False

        meta_records: List[Dict[str, object]] = []
        acute_ids: List[str] = []
        acute_rows: List[np.ndarray] = []

        probe_ids: Optional[List[str]] = None
        probe_to_idx: Optional[Dict[str, int]] = None

        current_id: Optional[str] = None
        current_title = ""
        current_tissue = "Unknown"
        current_disease = ""
        current_subtype = ""
        current_label = -1
        is_acute = False

        in_table = False
        value_col_idx: Optional[int] = None
        id_col_idx = 0
        sample_probes: List[str] = []
        sample_vals: List[float] = []
        sample_row_buf: Optional[np.ndarray] = None

        def _finalize_sample() -> None:
            nonlocal probe_ids, probe_to_idx
            if current_id is None:
                return
            if not current_disease:
                raise ValueError(f"MILE sample '{current_id}' missing 'leukemia class' characteristic.")

            meta_records.append(
                {
                    "patient_id": current_id,
                    "label": current_label,
                    "subtype": current_subtype,
                    "tissue": current_tissue,
                    "disease": current_disease,
                    "stage": _extract_stage(current_title),
                    "title": current_title,
                }
            )

            if is_acute:
                if probe_ids is None:
                    probe_ids = sample_probes.copy()
                    probe_to_idx = {p: i for i, p in enumerate(probe_ids)}
                    row = np.asarray(sample_vals, dtype=np.float32)
                elif sample_row_buf is not None:
                    row = sample_row_buf
                else:
                    row = np.asarray(sample_vals, dtype=np.float32)

                if np.isnan(row).any() or np.isinf(row).any():
                    n_nan = int(np.isnan(row).sum())
                    n_inf = int(np.isinf(row).sum())
                    raise ValueError(
                        f"Unexpected non-finite biological VALUE in MILE sample {current_id}: "
                        f"{n_nan} NaNs, {n_inf} Infs."
                    )

                acute_ids.append(current_id)
                acute_rows.append(row)

        with gzip.open(soft_path, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                # 1. Capture embedded GPL570 platform block
                if line.startswith("^PLATFORM = GPL570"):
                    if write_gpl:
                        in_platform = True
                        gpl_lines.append(line)
                    continue

                if in_platform:
                    gpl_lines.append(line)
                    if line.startswith("!platform_table_end"):
                        in_platform = False
                        self.external_dir.mkdir(parents=True, exist_ok=True)
                        with open(gpl_out, "w", encoding="utf-8") as gf:
                            gf.writelines(gpl_lines)
                        gpl_lines.clear()
                        print(f"    [+] Extracted GPL570 annotation table -> {gpl_out}")
                    continue

                # 2. Sample boundary
                if line.startswith("^SAMPLE ="):
                    _finalize_sample()

                    current_id = line.split("=", 1)[1].strip()
                    current_title = ""
                    current_tissue = "Unknown"
                    current_disease = ""
                    current_subtype = ""
                    current_label = -1
                    is_acute = False
                    in_table = False
                    value_col_idx = None
                    sample_probes = []
                    sample_vals = []
                    sample_row_buf = None
                    continue

                if current_id is None:
                    continue

                # 3. Sample metadata lines
                if not in_table:
                    if line.startswith("!Sample_title ="):
                        current_title = line.split("=", 1)[1].strip()
                    elif line.startswith("!Sample_characteristics_ch1 ="):
                        val = line.split("=", 1)[1].strip()
                        low = val.lower()
                        if low.startswith("sample type:"):
                            current_tissue = _normalize_tissue(val.split(":", 1)[1])
                        elif low.startswith("leukemia class:"):
                            current_disease = val.split(":", 1)[1].strip()
                            if current_disease not in MILE_CLASS_MAP:
                                raise ValueError(
                                    f"Unrecognized MILE leukemia class '{current_disease}' in {current_id}"
                                )
                            current_subtype, current_label = MILE_CLASS_MAP[current_disease]
                            is_acute = current_label in (0, 1)
                    elif line.startswith("!sample_table_begin"):
                        if is_acute:
                            in_table = True
                            value_col_idx = None
                    continue

                # 4. Sample expression table (acute ALL/AML samples only)
                if line.startswith("!sample_table_end"):
                    in_table = False
                    continue

                raw = line.rstrip("\r\n")
                if not raw:
                    continue
                parts = raw.split("\t")

                if value_col_idx is None:
                    # Header row: ID_REF  VALUE_DS  ABS_CALL  DETECTION P-VALUE  VALUE
                    id_col_idx = parts.index("ID_REF")
                    value_col_idx = parts.index("VALUE")
                    if probe_to_idx is not None:
                        sample_row_buf = np.full(len(probe_ids), np.nan, dtype=np.float32)
                    continue

                pid = parts[id_col_idx].strip()
                if pid.startswith("AFFX-"):
                    continue

                if len(parts) <= value_col_idx or not parts[value_col_idx].strip():
                    raise ValueError(
                        f"Missing DQN3 VALUE for biological probe '{pid}' in sample {current_id}."
                    )

                val = float(parts[value_col_idx])
                if probe_to_idx is None:
                    sample_probes.append(pid)
                    sample_vals.append(val)
                else:
                    idx = probe_to_idx.get(pid)
                    if idx is None:
                        raise ValueError(
                            f"Unexpected biological probe '{pid}' in {current_id} not present in reference sample."
                        )
                    sample_row_buf[idx] = val

            # Finalize last sample at EOF
            _finalize_sample()

        if probe_ids is None or not acute_rows:
            raise RuntimeError("No acute ALL/AML samples extracted from MILE SOFT archive.")

        # Build metadata DataFrame (all n=2,096 samples)
        meta_full = pd.DataFrame(meta_records).set_index("patient_id")
        meta_full["label"] = meta_full["label"].astype(np.int64)
        assert len(meta_full) == 2096, f"Expected 2,096 MILE samples, parsed {len(meta_full)}"

        # Build acute expression DataFrame (n=1,292)
        expr_matrix = np.vstack(acute_rows)
        expr_df = pd.DataFrame(expr_matrix, index=acute_ids, columns=probe_ids)
        expr_df.index.name = "patient_id"

        acute_meta = meta_full.loc[acute_ids, ["label", "subtype", "tissue", "disease", "stage"]]
        all_aml = pd.concat([expr_df, acute_meta], axis=1)

        counts = all_aml["subtype"].value_counts().to_dict()
        assert counts.get("ALL", 0) == 750, f"Expected 750 ALL samples, got {counts.get('ALL', 0)}"
        assert counts.get("AML", 0) == 542, f"Expected 542 AML samples, got {counts.get('AML', 0)}"

        self.validate_processed_matrix(all_aml, scale_mode="dqn")

        out_all_aml = self.out_dir / "mile_all_aml.parquet"
        out_meta = self.out_dir / "mile_metadata_full.parquet"
        all_aml.to_parquet(out_all_aml)
        meta_full.to_parquet(out_meta)

        print(f"    [+] Saved: {out_all_aml.name} (Shape: {all_aml.shape}, Subtypes: {counts})")
        print(f"    [+] Saved: {out_meta.name} (Shape: {meta_full.shape})")

        return {
            "mile_all_aml": all_aml,
            "mile_metadata_full": meta_full,
        }
