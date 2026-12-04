"""
Unit, invariant, and regression tests for probe-to-gene symbol mapping and harmonization.
Verifies:
1. Complete probe coverage for Golub (GPL80) and Armstrong (GPL96).
2. Ground-truth clinical biomarker alignment (CST3, CD33, CD19, MPO, MME/CD10, LYZ).
3. Zero-leakage invariant for ProbeCollapser transformer inside scikit-learn pipelines.
4. Correct aggregation behavior across max_variance, mean, and median strategies.
5. Schema and dimension invariants for harmonized cross-platform Parquet matrices.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    ANNOTATIONS_DIR,
    GENE_DATA_DIR,
    HARMONIZED_DATA_DIR,
    PROBE_DATA_DIR,
    PROCESSED_DATA_DIR,
    TABLES_DIR,
)
from src.data import load_dataset
from src.data.annotations import (
    KEY_BIOMARKERS,
    ProbeCollapser,
    collapse_dataset,
    extract_golub_annotations,
    generate_harmonization_report,
    get_shared_gene_symbols,
    harmonize_cohort_genes,
    load_annotation_mapping,
    load_shared_gene_vocabulary,
)


@pytest.fixture(scope="module")
def golub_mapping() -> pd.DataFrame:
    """Fixture providing Golub GPL80 annotation table."""
    return load_annotation_mapping("golub", annotations_dir=ANNOTATIONS_DIR)


@pytest.fixture(scope="module")
def gse51082_mapping() -> pd.DataFrame:
    """Fixture providing GSE51082 GPL96 annotation table."""
    return load_annotation_mapping("gse51082", annotations_dir=ANNOTATIONS_DIR)


@pytest.fixture(scope="module")
def mile_mapping() -> pd.DataFrame:
    """Fixture providing MILE GPL570 annotation table."""
    return load_annotation_mapping("mile", annotations_dir=ANNOTATIONS_DIR)


# ==============================================================================
# 1. Platform Annotation & Schema Invariants
# ==============================================================================
def test_golub_annotation_coverage_and_schema(golub_mapping):
    """
    Verifies that:
    - GPL80 table contains exactly 7,129 probe sets.
    - 100% of feature probes in processed Golub parquet are present.
    - Schema adheres to ['probe_id', 'gene_symbol', 'entrez_id', 'is_mapped', ...].
    - Affymetrix endogenous controls are flagged as control and unmapped.
    """
    assert len(golub_mapping) == 7129, f"Expected 7129 Golub probes, got {len(golub_mapping)}"

    expected_cols = {
        "probe_id",
        "gene_symbol",
        "entrez_id",
        "gene_title",
        "raw_symbol",
        "is_multi_mapped",
        "is_control",
        "is_mapped",
    }
    assert expected_cols.issubset(set(golub_mapping.columns))

    # Control probe validation
    controls = golub_mapping[golub_mapping["probe_id"].str.startswith("AFFX-")]
    assert len(controls) > 0
    assert controls["is_control"].all()
    assert not controls["is_mapped"].any()

    # Invariant with processed dataset if present
    golub_full_p = PROBE_DATA_DIR / "golub_full_72.parquet"
    if not golub_full_p.exists():
        golub_full_p = PROCESSED_DATA_DIR / "golub_full_72.parquet"
    if golub_full_p.exists():
        full_df = pd.read_parquet(golub_full_p)
        features = [c for c in full_df.columns if c not in ["label", "subtype"]]
        assert len(features) == 7129
        diff = set(features) - set(golub_mapping["probe_id"])
        assert len(diff) == 0, f"Unmapped feature probes found in Golub: {diff}"


def test_gse51082_annotation_coverage_and_schema(gse51082_mapping):
    """
    Verifies that:
    - GPL96 table contains exactly 22,283 probe sets.
    - 100% of feature probes in processed GSE51082 parquet are present.
    - Control probes are flagged as control and unmapped.
    """
    assert len(gse51082_mapping) == 22283, f"Expected 22283 GSE51082 probes, got {len(gse51082_mapping)}"

    controls = gse51082_mapping[gse51082_mapping["probe_id"].str.startswith("AFFX-")]
    assert len(controls) > 0
    assert controls["is_control"].all()
    assert not controls["is_mapped"].any()

    gse_aml_p = PROBE_DATA_DIR / "gse51082_all_aml.parquet"
    if not gse_aml_p.exists():
        gse_aml_p = PROCESSED_DATA_DIR / "gse51082_all_aml.parquet"
    if gse_aml_p.exists():
        aml_df = pd.read_parquet(gse_aml_p)
        meta_cols = {"label", "subtype", "tissue", "disease", "patient_id", "sample_id", "title"}
        features = [c for c in aml_df.columns if c not in meta_cols]
        assert len(features) == 22283
        diff = set(features) - set(gse51082_mapping["probe_id"])
        assert len(diff) == 0, f"Unmapped feature probes found in GSE51082: {diff}"


def test_mile_annotation_coverage_and_schema(mile_mapping):
    """Verifies GPL570 schema (54,675 probes) and 100% coverage of mile_all_aml.parquet probes."""
    assert len(mile_mapping) == 54675, f"Expected 54675 MILE probes, got {len(mile_mapping)}"

    controls = mile_mapping[mile_mapping["probe_id"].str.startswith("AFFX-")]
    assert len(controls) > 0
    assert controls["is_control"].all()
    assert not controls["is_mapped"].any()

    mile_p = PROBE_DATA_DIR / "mile_all_aml.parquet"
    if mile_p.exists():
        mile_df = pd.read_parquet(mile_p)
        meta_cols = {"label", "subtype", "tissue", "disease", "stage", "patient_id", "sample_id", "title"}
        features = [c for c in mile_df.columns if c not in meta_cols]
        assert len(features) >= 54000
        diff = set(features) - set(mile_mapping["probe_id"])
        assert len(diff) == 0, f"Unmapped feature probes found in MILE: {diff}"


# ==============================================================================
# 2. Canonical Leukemia Biomarker Cross-Platform Alignment
# ==============================================================================
def test_key_biomarkers_mapped_in_both_cohorts(golub_mapping, gse51082_mapping):
    """
    Validates that core clinical biomarkers (CST3, CD33, CD19, MPO, FAH, MME/CD10, LYZ)
    have valid probe mappings in both platforms.
    """
    for bm in KEY_BIOMARKERS:
        sym = bm["gene_symbol"]
        g_probes = golub_mapping[golub_mapping["gene_symbol"] == sym]["probe_id"].tolist()
        gse_probes = gse51082_mapping[gse51082_mapping["gene_symbol"] == sym]["probe_id"].tolist()

        assert len(g_probes) >= 1, f"Biomarker '{sym}' missing in Golub GPL80 mapping."
        assert len(gse_probes) >= 1, f"Biomarker '{sym}' missing in GSE51082 GPL96 mapping."

    # Verify specific known probe IDs from literature
    # Golub: CST3 is M27891_at, CD33 is M23197_at
    cst3_golub = golub_mapping[golub_mapping["gene_symbol"] == "CST3"]["probe_id"].tolist()
    assert "M27891_at" in cst3_golub

    cd33_golub = golub_mapping[golub_mapping["gene_symbol"] == "CD33"]["probe_id"].tolist()
    assert "M23197_at" in cd33_golub


def test_shared_gene_overlap(golub_mapping, gse51082_mapping):
    """
    Verifies that the shared HUGO gene intersection between Golub and GSE51082
    equals exactly 5,428 genes with primary symbol selection.
    """
    shared = get_shared_gene_symbols(golub_mapping, gse51082_mapping)
    assert len(shared) == 5428, f"Expected 5428 shared genes, got {len(shared)}"
    assert all(isinstance(s, str) and len(s) > 0 for s in shared)


def test_key_biomarkers_mapped_in_all_three_cohorts(golub_mapping, gse51082_mapping, mile_mapping):
    """Validates all 7 canonical biomarkers map across Golub (GPL80), GSE51082 (GPL96), and MILE (GPL570)."""
    for bm in KEY_BIOMARKERS:
        sym = bm["gene_symbol"]
        assert (golub_mapping["gene_symbol"] == sym).any(), f"{sym} missing in Golub"
        assert (gse51082_mapping["gene_symbol"] == sym).any(), f"{sym} missing in GSE51082"
        assert (mile_mapping["gene_symbol"] == sym).any(), f"{sym} missing in MILE"


def test_shared_gene_3way_overlap_and_vocab(golub_mapping, gse51082_mapping, mile_mapping):
    """Verifies 3-way shared HUGO gene intersection and persisted shared_genes_3way.json."""
    shared_3 = get_shared_gene_symbols(golub_mapping, gse51082_mapping, mile_mapping)
    assert len(shared_3) >= 5400, f"Expected >= 5400 3-way shared genes, got {len(shared_3)}"
    vocab_path = ANNOTATIONS_DIR / "shared_genes_3way.json"
    if vocab_path.exists():
        loaded = load_shared_gene_vocabulary(vocab_path)
        assert loaded == shared_3


# ==============================================================================
# 3. Zero-Leakage ProbeCollapser Transformer Tests
# ==============================================================================
def test_probe_collapser_zero_leakage_guarantee():
    """
    Mathematical leakage test:
    Constructs a synthetic dataset with two candidate probes for gene 'GENE_X':
    - In Train: Probe_A has variance 100.0, Probe_B has variance 0.1.
    - In Test:  Probe_B has variance 10000.0, Probe_A has variance 0.0.

    When ProbeCollapser.fit() is called strictly on Train, it MUST select Probe_A.
    When transform() is called on Test, it MUST use Probe_A (completely ignoring Test variances).
    """
    mapping = pd.DataFrame(
        {
            "probe_id": ["probe_A", "probe_B", "probe_C"],
            "gene_symbol": ["GENE_X", "GENE_X", "GENE_Y"],
            "is_mapped": [True, True, True],
            "is_multi_mapped": [False, False, False],
        }
    )

    X_train = pd.DataFrame(
        {
            "probe_A": [10.0, 30.0],  # var = 200.0
            "probe_B": [5.0, 5.1],   # var = 0.005
            "probe_C": [1.0, 2.0],
        },
        index=["train_1", "train_2"],
    )

    X_test = pd.DataFrame(
        {
            "probe_A": [20.0, 20.0],   # var in test = 0.0
            "probe_B": [100.0, 1000.0], # huge var in test
            "probe_C": [3.0, 4.0],
        },
        index=["test_1", "test_2"],
    )

    collapser = ProbeCollapser(mapping_df=mapping, strategy="max_variance")
    collapser.fit(X_train)

    assert collapser.selected_probes_["GENE_X"] == "probe_A"

    transformed_test = collapser.transform(X_test)
    assert "GENE_X" in transformed_test.columns
    # Transformed test GENE_X values must match probe_A, NOT probe_B
    assert np.allclose(transformed_test["GENE_X"].values, [20.0, 20.0])


def test_probe_collapser_strategies():
    """Verifies max_variance, mean, and median aggregation mechanics."""
    mapping = pd.DataFrame(
        {
            "probe_id": ["p1", "p2", "p3"],
            "gene_symbol": ["GENE_A", "GENE_A", "GENE_B"],
            "is_mapped": [True, True, True],
        }
    )

    X = pd.DataFrame(
        {
            "p1": [10.0, 30.0],
            "p2": [20.0, 20.0],
            "p3": [5.0, 15.0],
        },
        index=["s1", "s2"],
    )

    # Strategy: Mean
    c_mean = ProbeCollapser(mapping_df=mapping, strategy="mean").fit(X)
    res_mean = c_mean.transform(X)
    # GENE_A mean for s1: (10 + 20)/2 = 15; for s2: (30 + 20)/2 = 25
    assert np.allclose(res_mean["GENE_A"].values, [15.0, 25.0])
    assert np.allclose(res_mean["GENE_B"].values, [5.0, 15.0])

    # Strategy: Median
    c_median = ProbeCollapser(mapping_df=mapping, strategy="median").fit(X)
    res_median = c_median.transform(X)
    assert np.allclose(res_median["GENE_A"].values, [15.0, 25.0])


def test_probe_collapser_pipeline_integration():
    """Verifies that ProbeCollapser integrates seamlessly in an sklearn Pipeline."""
    mapping = pd.DataFrame(
        {
            "probe_id": [f"probe_{i}" for i in range(10)],
            "gene_symbol": [f"GENE_{i // 2}" for i in range(10)],
            "is_mapped": [True] * 10,
        }
    )

    np.random.seed(42)
    X_train = pd.DataFrame(np.random.randn(20, 10), columns=[f"probe_{i}" for i in range(10)])
    y_train = np.random.choice([0, 1], size=20)

    X_test = pd.DataFrame(np.random.randn(5, 10), columns=[f"probe_{i}" for i in range(10)])

    pipe = Pipeline(
        [
            ("collapse", ProbeCollapser(mapping_df=mapping, strategy="max_variance")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(random_state=42)),
        ]
    )

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    assert len(preds) == 5
    assert set(preds).issubset({0, 1})


def test_collapse_dataset_preserves_metadata():
    """Verifies collapse_dataset retains label and subtype columns intact."""
    mapping = pd.DataFrame(
        {
            "probe_id": ["p1", "p2"],
            "gene_symbol": ["G1", "G2"],
            "is_mapped": [True, True],
        }
    )

    train_df = pd.DataFrame(
        {
            "p1": [10.0, 20.0],
            "p2": [30.0, 40.0],
            "label": [0, 1],
            "subtype": ["ALL", "AML"],
        },
        index=["p_1", "p_2"],
    )

    c_train, _ = collapse_dataset(train_df=train_df, mapping_df=mapping)
    assert "label" in c_train.columns
    assert "subtype" in c_train.columns
    assert list(c_train["label"]) == [0, 1]
    assert list(c_train["subtype"]) == ["ALL", "AML"]


def test_probe_collapser_sklearn_clone_and_target_genes():
    """Verifies sklearn.base.clone compatibility, target_genes ordering, and get_feature_names_out."""
    mapping = pd.DataFrame(
        {
            "probe_id": ["p1", "p2", "p3", "p4"],
            "gene_symbol": ["GENE_B", "GENE_A", "GENE_A", "GENE_C"],
            "is_mapped": [True, True, True, True],
            "is_multi_mapped": [False, False, False, False],
        }
    )
    X = pd.DataFrame(
        {
            "p1": [1.0, 2.0, 3.0],
            "p2": [10.0, 20.0, 30.0],
            "p3": [5.0, 5.1, 5.2],
            "p4": [7.0, 8.0, 9.0],
        }
    )

    est = ProbeCollapser(mapping_df=mapping, strategy="max_variance", target_genes=["GENE_B", "GENE_A"])
    cloned = clone(est)
    assert cloned is not est
    assert cloned.target_genes == ["GENE_B", "GENE_A"]

    cloned.fit(X)
    out = cloned.transform(X)
    assert list(out.columns) == ["GENE_B", "GENE_A"]
    assert list(cloned.get_feature_names_out()) == ["GENE_B", "GENE_A"]

    bad_est = ProbeCollapser(mapping_df=mapping, target_genes=["GENE_B", "NON_EXISTENT"])
    with pytest.raises(ValueError, match="Missing 1 requested target_genes"):
        bad_est.fit(X)


# ==============================================================================
# 4. End-to-End Harmonization Invariants
# ==============================================================================
def test_harmonize_gse51082_live(golub_mapping, gse51082_mapping):
    """
    Tests end-to-end cohort harmonization between Golub and GSE51082.
    Verifies that harmonized matrices have identical columns in identical order.
    """
    g_path = PROBE_DATA_DIR / "golub_full_72.parquet"
    if not g_path.exists():
        g_path = PROCESSED_DATA_DIR / "golub_full_72.parquet"

    gse_path = PROBE_DATA_DIR / "gse51082_all_aml.parquet"
    if not gse_path.exists():
        gse_path = PROCESSED_DATA_DIR / "gse51082_all_aml.parquet"

    if not (g_path.exists() and gse_path.exists()):
        pytest.skip("Processed Golub or GSE51082 files not found on disk.")

    golub_df = pd.read_parquet(g_path)
    gse_df = pd.read_parquet(gse_path)

    g_harm, gse_harm = harmonize_cohort_genes(
        golub_df=golub_df,
        secondary_df=gse_df,
        golub_mapping=golub_mapping,
        secondary_mapping=gse51082_mapping,
        secondary_name="gse51082",
        strategy="max_variance",
    )

    # Identical columns in exact identical order
    assert list(g_harm.columns) == list(gse_harm.columns)

    # Sample counts preserved
    assert len(g_harm) == 72
    assert len(gse_harm) == 66

    # Feature counts
    feature_cols = [c for c in g_harm.columns if c not in ["label", "subtype"]]
    assert len(feature_cols) == 5428

    # No NaNs or Infs
    assert not g_harm[feature_cols].isna().any().any()
    assert not np.isinf(g_harm[feature_cols].to_numpy()).any()
    assert not gse_harm[feature_cols].isna().any().any()
    assert not np.isinf(gse_harm[feature_cols].to_numpy()).any()

    # Files must be written to HARMONIZED_DATA_DIR
    assert (HARMONIZED_DATA_DIR / "golub_harmonized_genes.parquet").exists()
    assert (HARMONIZED_DATA_DIR / "gse51082_harmonized_genes.parquet").exists()


def test_generate_harmonization_report_creates_tables(golub_mapping, gse51082_mapping, mile_mapping, tmp_path):
    """Verifies that harmonization and biomarker summary tables are created for all 3 cohorts."""
    tables = generate_harmonization_report(
        golub_mapping=golub_mapping,
        secondary_mapping=gse51082_mapping,
        secondary_name="Agarwal et al. (GSE51082)",
        mile_mapping=mile_mapping,
        out_dir=tmp_path,
    )

    assert "summary" in tables
    assert "biomarkers" in tables
    assert (tmp_path / "gene_harmonization_summary.csv").exists()
    assert (tmp_path / "gene_harmonization_summary.md").exists()
    assert (tmp_path / "biomarker_probe_mapping.csv").exists()
    assert (tmp_path / "biomarker_probe_mapping.md").exists()
    assert "Agarwal et al. (GSE51082)" in tables["summary"].columns
    assert "MILE (GSE13159)" in tables["summary"].columns


def test_load_dataset_api():
    """
    Verifies that the unified load_dataset accessor retrieves matrices
    across probe, gene, and harmonized levels correctly.
    """
    # Probe level
    g_probes = load_dataset("golub", level="probes", split="full")
    assert g_probes.shape == (72, 7131)
    g_train = load_dataset("golub", level="probes", split="train")
    assert g_train.shape == (38, 7131)

    gse_aml = load_dataset("gse51082", level="probes")
    assert gse_aml.shape == (66, 22286)
    gse_eda = load_dataset("gse51082", level="probes", split="eda")
    assert gse_eda.shape == (139, 22288)

    # Gene level
    g_genes = load_dataset("golub", level="genes", split="full")
    assert g_genes.shape[0] == 72
    assert "label" in g_genes.columns

    gse_genes = load_dataset("gse51082", level="genes")
    assert gse_genes.shape[0] == 66

    # Harmonized level (shared genes + 2 metadata columns: label, subtype)
    g_harm = load_dataset("golub", level="harmonized")
    gse_harm = load_dataset("gse51082", level="harmonized")
    assert list(g_harm.columns) == list(gse_harm.columns)
    assert g_harm.shape[0] == 72
    assert gse_harm.shape[0] == 66
    assert g_harm.shape[1] >= 5400

    # MILE dataset API
    if (PROBE_DATA_DIR / "mile_all_aml.parquet").exists():
        m_probes = load_dataset("mile", level="probes")
        assert m_probes.shape[0] == 1292
        m_meta = load_dataset("mile", level="probes", split="metadata")
        assert m_meta.shape[0] == 2096
        m_genes = load_dataset("mile", level="genes")
        assert m_genes.shape[0] == 1292
        m_harm = load_dataset("mile", level="harmonized")
        assert m_harm.shape[0] == 1292
        assert list(m_harm.columns) == list(g_harm.columns)

    # Invalid arguments raise ValueError
    with pytest.raises(ValueError, match="Unknown cohort"):
        load_dataset("unknown_cohort")
    with pytest.raises(ValueError, match="Unknown level"):
        load_dataset("golub", level="invalid_level")
