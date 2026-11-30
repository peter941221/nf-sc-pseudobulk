from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from scipy.io import mmread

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
