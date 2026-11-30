from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from scipy import sparse
from scipy.io import mmread

from scripts.differential_expression import run_differential_expression
from scripts.pseudobulk import run_analysis


def test_run_analysis_creates_donor_level_counts(cohort_factory, tmp_path: Path) -> None:
    samplesheet, _ = cohort_factory(tmp_path)
    output = tmp_path / "results"

    summary = run_analysis(samplesheet, tmp_path, "counts", 20, 3, output)

    assert summary["status"] == "complete"
    assert summary["pseudobulk_count"] == 12
    metadata = pd.read_csv(output / "pseudobulk_samples.tsv", sep="\t")
    assert metadata.groupby(["cell_type", "condition"])["donor_id"].nunique().eq(3).all()
    counts = mmread(output / "pseudobulk_counts.mtx", spmatrix=True).toarray()
    features = pd.read_csv(output / "pseudobulk_features.tsv", sep="\t")
    assert counts.shape == (len(features), len(metadata))
    first_gene_index = features.index[features["gene_id"] == "ENSG1"][0]
    disease_column = metadata.index[metadata["condition"] == "disease"][0]
    assert counts[first_gene_index, disease_column] == 8 * 24

    batch_condition = pd.read_csv(output / "batch_condition.csv")
    assert set(batch_condition.columns) == {"condition", "batch", "n_samples"}


def test_sample_cell_type_below_cell_gate_is_excluded(cohort_factory, tmp_path: Path) -> None:
    samplesheet, _ = cohort_factory(tmp_path, cells_per_type=19)
    output = tmp_path / "results"

    summary = run_analysis(samplesheet, tmp_path, "counts", 20, 3, output)

    assert summary["status"] == "no_eligible_pseudobulk_groups"
    qc = pd.read_csv(output / "sample_qc.csv")
    assert set(qc["status"]) == {"LOW_CELL_COUNT"}
    assert mmread(output / "pseudobulk_counts.mtx", spmatrix=True).shape == (4, 0)


def test_cell_type_with_too_few_donors_is_marked_and_skipped(
    cohort_factory, tmp_path: Path
) -> None:
    samplesheet, _ = cohort_factory(tmp_path, disease_donors=2)
    output = tmp_path / "results"

    summary = run_analysis(samplesheet, tmp_path, "counts", 20, 3, output)

    assert summary["status"] == "no_eligible_pseudobulk_groups"
    qc = pd.read_csv(output / "pseudobulk_qc.csv")
    assert set(qc["status"]) == {"INSUFFICIENT_DONORS"}

    summary = run_analysis(
        samplesheet, tmp_path, "counts", 20, 3, output,
        reference_condition="control", test_condition="disease",
    )
    assert summary["differential_expression"]["status"] == "no_eligible_cell_types"
    assert pd.read_csv(output / "differential_expression_designs.csv").empty


def test_missing_counts_layer_fails_with_sample_context(
    sample_factory, write_samplesheet, tmp_path: Path
) -> None:
    sample = sample_factory(
        tmp_path, "sample_01", "donor_01", "control", "batch_a", include_counts_layer=False
    )
    samplesheet = write_samplesheet(
        tmp_path / "samplesheet.csv",
        [
            {
                "sample_id": "sample_01",
                "donor_id": "donor_01",
                "condition": "control",
                "batch": "batch_a",
                "input": sample.name,
            }
        ],
    )

    with pytest.raises(ValueError, match="no AnnData layer named 'counts'"):
        run_analysis(samplesheet, tmp_path, "counts", 1, 1, tmp_path / "results")


def test_fractional_counts_are_rejected(sample_factory, write_samplesheet, tmp_path: Path) -> None:
    sample = sample_factory(
        tmp_path, "sample_01", "donor_01", "control", "batch_a", fractional=True
    )
    samplesheet = write_samplesheet(
        tmp_path / "samplesheet.csv",
        [
            {
                "sample_id": "sample_01",
                "donor_id": "donor_01",
                "condition": "control",
                "batch": "batch_a",
                "input": sample.name,
            }
        ],
    )

    with pytest.raises(ValueError, match="must contain integer raw counts"):
        run_analysis(samplesheet, tmp_path, "counts", 1, 1, tmp_path / "results")


def test_sample_sheet_rejects_duplicate_sample_ids(cohort_factory, tmp_path: Path) -> None:
    samplesheet, rows = cohort_factory(tmp_path)
    rows[1]["sample_id"] = rows[0]["sample_id"]
    with samplesheet.open("w", newline="", encoding="utf-8") as handle:
        import csv

        writer = csv.DictWriter(
            handle, fieldnames=["sample_id", "donor_id", "condition", "batch", "input"]
        )
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="sample_id values must be unique"):
        run_analysis(samplesheet, tmp_path, "counts", 20, 3, tmp_path / "results")


def test_mismatched_feature_sets_are_rejected(
    cohort_factory, sample_factory, tmp_path: Path
) -> None:
    samplesheet, rows = cohort_factory(tmp_path)
    sample_factory(
        tmp_path,
        rows[-1]["sample_id"],
        rows[-1]["donor_id"],
        rows[-1]["condition"],
        rows[-1]["batch"],
        gene_ids=("ENSG1", "ENSG2", "MT-CO1", "OTHER"),
    )

    with pytest.raises(ValueError, match="does not contain the same feature identifiers"):
        run_analysis(samplesheet, tmp_path, "counts", 20, 3, tmp_path / "results")


def test_reordered_features_are_aligned_by_identifier(
    cohort_factory, sample_factory, tmp_path: Path
) -> None:
    samplesheet, rows = cohort_factory(tmp_path)
    final_sample = rows[-1]
    sample_factory(
        tmp_path,
        final_sample["sample_id"],
        final_sample["donor_id"],
        final_sample["condition"],
        final_sample["batch"],
        gene_ids=("ENSG4", "MT-CO1", "ENSG2", "ENSG1"),
    )
    output = tmp_path / "results"

    run_analysis(samplesheet, tmp_path, "counts", 20, 3, output)

    metadata = pd.read_csv(output / "pseudobulk_samples.tsv", sep="\t")
    counts = mmread(output / "pseudobulk_counts.mtx", spmatrix=True).toarray()
    features = pd.read_csv(output / "pseudobulk_features.tsv", sep="\t")
    disease_column = metadata.index[
        (metadata["condition"] == "disease") & (metadata["donor_id"] == final_sample["donor_id"])
    ][0]
    gene_index = features.index[features["gene_id"] == "ENSG1"][0]
    assert counts[gene_index, disease_column] == 8 * 24


def test_repeated_samples_from_one_donor_are_aggregated(
    cohort_factory, sample_factory, tmp_path: Path
) -> None:
    samplesheet, rows = cohort_factory(tmp_path)
    first = rows[0]
    extra_path = sample_factory(
        tmp_path,
        "repeat_sample",
        first["donor_id"],
        first["condition"],
        "batch_b",
    )
    rows.append(
        {
            "sample_id": "repeat_sample",
            "donor_id": first["donor_id"],
            "condition": first["condition"],
            "batch": "batch_b",
            "input": extra_path.name,
        }
    )
    with samplesheet.open("w", newline="", encoding="utf-8") as handle:
        import csv

        writer = csv.DictWriter(
            handle, fieldnames=["sample_id", "donor_id", "condition", "batch", "input"]
        )
        writer.writeheader()
        writer.writerows(rows)
    output = tmp_path / "results"

    run_analysis(samplesheet, tmp_path, "counts", 20, 3, output)

    metadata = pd.read_csv(output / "pseudobulk_samples.tsv", sep="\t")
    group = metadata[
        (metadata["donor_id"] == first["donor_id"])
        & (metadata["condition"] == first["condition"])
        & (metadata["cell_type"] == "B cell")
    ].iloc[0]
    assert group["n_cells"] == 48
    assert set(group["sample_ids"].split(";")) == {first["sample_id"], "repeat_sample"}


def test_mitochondrial_qc_uses_gene_symbols_when_feature_ids_are_stable_ids(
    sample_factory, write_samplesheet, tmp_path: Path
) -> None:
    sample = sample_factory(
        tmp_path,
        "sample_01",
        "donor_01",
        "control",
        "batch_a",
        gene_ids=("ENSG1", "ENSG2", "ENSG3", "ENSG4"),
        gene_symbols=("MS4A1", "CD3D", "MT-CO1", "ACTB"),
    )
    samplesheet = write_samplesheet(
        tmp_path / "samplesheet.csv",
        [
            {
                "sample_id": "sample_01",
                "donor_id": "donor_01",
                "condition": "control",
                "batch": "batch_a",
                "input": sample.name,
            }
        ],
    )
    output = tmp_path / "results"

    run_analysis(samplesheet, tmp_path, "counts", 1, 1, output)

    qc = pd.read_csv(output / "sample_qc.csv")
    assert qc["median_pct_mito"].notna().all()
    assert qc["mitochondrial_feature_source"].eq("var.gene_symbols with feature-ID fallback").all()


def test_paired_differential_expression_detects_known_increase(
    cohort_factory, tmp_path: Path
) -> None:
    gene_ids = ("IFITM1",) + tuple(f"GENE{index:03d}" for index in range(1, 100))
    samplesheet, _ = cohort_factory(
        tmp_path,
        disease_donors=6,
        control_donors=6,
        paired=True,
        variable_counts=True,
        gene_ids=gene_ids,
    )
    output = tmp_path / "results"

    summary = run_analysis(
        samplesheet,
        tmp_path,
        "counts",
        20,
        3,
        output,
        reference_condition="control",
        test_condition="disease",
    )

    assert summary["differential_expression"]["status"] == "complete"
    designs = pd.read_csv(output / "differential_expression_designs.csv")
    assert set(designs["design"]) == {"~ donor_id + condition"}
    assert designs["n_paired_donors"].eq(6).all()
    results = pd.read_csv(output / "differential_expression.csv")
    signal = results[(results["gene_id"] == "IFITM1") & (results["cell_type"] == "B cell")].iloc[0]
    assert signal["log2FoldChange"] > 0
    assert signal["padj"] < 0.05


def test_independent_differential_expression_adjusts_for_balanced_batch(
    cohort_factory, tmp_path: Path
) -> None:
    gene_ids = ("IFITM1",) + tuple(f"GENE{index:03d}" for index in range(1, 100))
    samplesheet, _ = cohort_factory(
        tmp_path,
        disease_donors=6,
        control_donors=6,
        variable_counts=True,
        gene_ids=gene_ids,
    )
    output = tmp_path / "results"

    summary = run_analysis(
        samplesheet,
        tmp_path,
        "counts",
        20,
        3,
        output,
        reference_condition="control",
        test_condition="disease",
    )

    assert summary["differential_expression"]["status"] == "complete"
    designs = pd.read_csv(output / "differential_expression_designs.csv")
    assert set(designs["design"]) == {"~ batch + condition"}
    results = pd.read_csv(output / "differential_expression.csv")
    signal = results[(results["gene_id"] == "IFITM1") & (results["cell_type"] == "B cell")].iloc[0]
    assert signal["log2FoldChange"] > 0
    assert signal["padj"] < 0.05


def test_incomplete_pair_is_excluded_and_reported_per_cell_type(
    cohort_factory, write_samplesheet, tmp_path: Path
) -> None:
    gene_ids = ("IFITM1",) + tuple(f"GENE{index:03d}" for index in range(1, 80))
    samplesheet, rows = cohort_factory(
        tmp_path,
        disease_donors=4,
        control_donors=4,
        paired=True,
        variable_counts=True,
        gene_ids=gene_ids,
    )
    retained_rows = [
        row for row in rows if not (row["donor_id"] == "P04" and row["condition"] == "disease")
    ]
    write_samplesheet(samplesheet, retained_rows)
    output = tmp_path / "results"

    summary = run_analysis(
        samplesheet,
        tmp_path,
        "counts",
        20,
        3,
        output,
        reference_condition="control",
        test_condition="disease",
    )

    assert summary["differential_expression"]["status"] == "complete"
    designs = pd.read_csv(output / "differential_expression_designs.csv")
    assert designs["n_paired_donors"].eq(3).all()
    assert designs["n_excluded_incomplete_donors"].eq(1).all()
    assert designs["n_samples"].eq(6).all()


def test_differential_expression_skips_cell_type_missing_one_condition() -> None:
    metadata = pd.DataFrame(
        {
            "pseudobulk_id": ["PB000001", "PB000002", "PB000003"],
            "donor_id": ["D01", "D02", "D03"],
            "condition": ["control", "control", "control"],
            "cell_type": ["B cells", "B cells", "B cells"],
            "batch": ["batch_a", "batch_b", "batch_a"],
        }
    )

    results, designs = run_differential_expression(
        count_matrix=sparse.csr_matrix([[10, 5, 3], [12, 6, 4], [11, 4, 3]]),
        feature_ids=["GENE1", "GENE2", "GENE3"],
        sample_metadata=metadata,
        reference_condition="control",
        test_condition="disease",
        min_donors_per_condition=2,
    )

    assert results.empty
    assert designs.loc[0, "status"] == "INSUFFICIENT_DONORS"
    assert "disease=0" in designs.loc[0, "reason"]


def test_confounded_batch_and_condition_is_reported_as_not_estimable(
    cohort_factory, tmp_path: Path
) -> None:
    gene_ids = ("IFITM1",) + tuple(f"GENE{index:03d}" for index in range(1, 60))
    samplesheet, _ = cohort_factory(
        tmp_path,
        disease_donors=4,
        control_donors=4,
        variable_counts=True,
        gene_ids=gene_ids,
        confounded_batch=True,
    )
    output = tmp_path / "results"

    summary = run_analysis(
        samplesheet,
        tmp_path,
        "counts",
        20,
        3,
        output,
        reference_condition="control",
        test_condition="disease",
    )

    assert summary["differential_expression"]["status"] == "not_estimable"
    designs = pd.read_csv(output / "differential_expression_designs.csv")
    assert set(designs["status"]) == {"NOT_ESTIMABLE"}
    assert designs["reason"].str.contains("rank-deficient").all()
    assert pd.read_csv(output / "differential_expression.csv").empty
